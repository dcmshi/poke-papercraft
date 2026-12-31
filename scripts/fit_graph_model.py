"""Research: does a model that sees the whole mesh predict the designers' cuts better than the seam model?

    uv run --group graph python -I scripts/fit_graph_model.py ROOT [--folds 5] [--epochs 100] [--target cuts|pieces]
                                                               [--name graph_model] [--threads 8] [--blocks 4]
                                                               [--patience 30] [--trees]

A graph network whose nodes are a mesh's edges (the 32 measurements of unfold.py plus where the
edge is on the model), passing messages between edges that share a face or a corner. Nothing here
is used by the unfolder; the result is written up in docs/research.md.

Every archive model is in one of five folds by a hash of its id (eval_unfold.fold_of, the folds
the seam model's fold models use), and each fold's network is fitted without it. A tenth of the
models it is fitted on are set aside (again by a hash) to say when to stop: every --every passes
the network is scored on them, and the pass that scores best there is the one kept. One version
of each model is fitted on; every version is scored.

What a run leaves under ROOT/out/research/ (NAME is --name):
    NAME.log            progress, a line per scoring pass, written as it goes: the time one pass
                        takes and the time the whole run should take come first
    NAME_scores.pkl     {mesh id: score per edge} for every mesh of the folds run so far, each
                        from the network that never saw it, at its best pass so far; written at
                        every scoring pass, so a run that is stopped loses nothing
                        (scripts/eval_pieces.py --nets scores=FILE unfolds with them)
    NAME_scores_last.pkl  the same at the latest pass, whether or not it was the best
    NAME_fold{k}.npz    fold k's network at its best pass, as plain arrays: graph_scores() below
                        runs it with numpy alone
    NAME_state.pt       where the run is, written at every scoring pass: started again with the
                        same arguments, the run goes on from there (--fresh starts over)
On Windows the run asks the system not to go to sleep until it ends (a sleeping machine fits
nothing). To give the machine to something else for a while, make a file ROOT/out/research/PAUSE: the run
waits between passes until the file is deleted.

--target pieces learns "these two faces are in different pieces of the designer's net" instead of
"the designer cut this edge" (a slit inside a piece then counts as kept). --blocks N holds the
meshes fitted on as N graphs and adds their gradients up before each step: the same step as one
graph of them all, in about 1/N of the memory. --trees also fits boosted trees on the same folds
and keeps their scores in NAME_scores_trees.pkl.
"""

import argparse
import collections
import importlib
import io
import json
import os
import pickle
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_unfold as ev  # noqa: E402
import fit_seam_model as fs  # noqa: E402
import unfold as uf  # noqa: E402

LOG = None


def say(*parts):
    """Print now and add to the log file, so the run can be followed while it works."""
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    if LOG is not None:
        with LOG.open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {line}\n")


# ------------------------------------------------------------------ a mesh as the network sees it


def inputs(mesh: uf.Mesh, edges: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(measurements per edge, pairs of edges sharing a face, pairs sharing a corner) of one mesh.

    The measurements are unfold.edge_features() and seven of where the edge is: how far from the
    middle (x), how high, how far along, its direction and its length, all as shares of the
    model's size. A pair (i, j) says edge i hears from edge j.
    """
    v = mesh.verts
    lo, size = v.min(0), float(np.ptp(v, axis=0).max())
    mid = (lo[0] + v[:, 0].max()) / 2
    where = []
    at, of = collections.defaultdict(list), collections.defaultdict(list)
    for i, e in enumerate(edges):
        a, b = v[e.key[0]], v[e.key[1]]
        c = (a + b) / 2
        where.append([abs(c[0] - mid) / size, (c[1] - lo[1]) / size, (c[2] - lo[2]) / size,
                      *(np.abs(b - a) / max(e.length, 1e-12)), e.length / size])  # fmt: skip
        at[e.key[0]].append(i)
        at[e.key[1]].append(i)
        of[e.f].append(i)
        of[e.g].append(i)
    return (
        np.hstack([uf.edge_features(mesh, edges), np.array(where)]).astype(np.float32),
        np.array([(i, j) for g in of.values() for i in g for j in g if i != j], np.int64).T,
        np.array([(i, j) for g in at.values() for i in g for j in g if i != j], np.int64).T,
    )


def read_meshes(root: Path, most: int, seed: int = 5) -> list[dict]:
    """Every archive mesh: what inputs() gives, the designer's cuts, and "fit" on one version a model."""
    index = json.loads((root / "dataset" / "index.json").read_text("utf-8"))
    rows = [
        r
        for r in index["meshes"]
        if r["role"] == "model" and r["parts"] > 3 and 150 <= r["triangles"] <= 2000
    ]
    random.Random(seed).shuffle(rows)
    seen, data = set(), []
    for r in rows:
        if r["model_id"] not in seen and len(seen) >= most:
            continue
        m = json.loads((root / "dataset" / "meshes" / f"{r['mesh']}.json").read_text("utf-8"))
        mesh = uf.mesh_from_dataset(m, 1.0)
        edges, _ = uf.find_edges(mesh)
        if not edges:
            continue
        x, by_face, by_corner = inputs(mesh, edges)
        data.append({
            "id": r["model_id"],
            "mesh": r["mesh"],
            "fit": r["model_id"] not in seen,
            "x": x,
            "y": np.array([e.key not in mesh.designer_fold for e in edges], np.float32),
            "y pieces": fs.labels(mesh, edges, "pieces").astype(np.float32),
            "by face": by_face,
            "by corner": by_corner,
        })  # fmt: skip
        seen.add(r["model_id"])
        if len(data) % 50 == 0:
            say(f"read {len(data)} of {len(rows)} meshes")
    return data


# ------------------------------------------------------------------ the fitted network, run with numpy alone


def averaged(h: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """For each edge, the mean of h over the edges it hears from (zero where it hears from none)."""
    out = np.zeros_like(h)
    if pairs.size:
        order = np.argsort(pairs[0], kind="stable")
        rows, start, count = np.unique(pairs[0][order], return_index=True, return_counts=True)
        out[rows] = np.add.reduceat(h[pairs[1][order]], start) / count[:, None]
    return out


def forward(w: dict, x: np.ndarray, by_face: np.ndarray, by_corner: np.ndarray) -> np.ndarray:
    """The network's score for every edge of one mesh (higher = cut), from a NAME_fold{k}.npz as a dict."""

    def lin(name, h):
        return h @ w[f"{name}.weight"].T + w[f"{name}.bias"]

    h = lin("inp.2", np.maximum(lin("inp.0", (x - w["mean"]) / w["std"]), 0))
    r = 0
    while f"mix.{r}.0.weight" in w:
        z = np.hstack([h, averaged(h, by_face), averaged(h, by_corner)])
        h = h + lin(f"mix.{r}.3", np.maximum(lin(f"mix.{r}.0", z), 0))
        h = (h - h.mean(1, keepdims=True)) / np.sqrt(h.var(1, keepdims=True) + 1e-5)
        h = h * w[f"norm.{r}.weight"] + w[f"norm.{r}.bias"]
        r += 1
    return lin("out.2", np.maximum(lin("out.0", h), 0))[:, 0]


def read_weights(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def graph_scores(weights: list[dict], mesh: uf.Mesh, edges: list) -> np.ndarray:
    """Score per edge of any mesh, the mean over the given networks: unfold(seam_model={"given": scores})
    ranks by it once eval_pieces.rank_by_given_scores() has been called."""
    x, by_face, by_corner = inputs(mesh, edges)
    return np.mean([forward(w, x, by_face, by_corner) for w in weights], axis=0).astype(float)


# ------------------------------------------------------------------ fitting


def shared(data: list[dict], scores: dict[int, np.ndarray]) -> tuple[float, float]:
    """(cuts shared, AUC), mean over meshes: the top-scoring edges cut, as many as the designer cut."""
    prec, aucs = [], []
    for i, s in scores.items():
        y = data[i]["y"].astype(bool)
        prec.append(y[np.argsort(-s)[: int(y.sum())]].mean())
        rank = np.empty(len(s))
        rank[np.argsort(s)] = np.arange(len(s))
        aucs.append((rank[y].mean() - (y.sum() - 1) / 2) / max(int((~y).sum()), 1))
    return float(np.mean(prec)), float(np.mean(aucs))


def main():
    global LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--models", type=int, default=10**6, help="how many archive models to use (default all)")
    ap.add_argument("--folds", type=int, default=ev.FOLDS, help="how many of the five held-out fifths to run")
    ap.add_argument("--epochs", type=int, default=100, help="passes over the training meshes, per fold")
    ap.add_argument("--every", type=int, default=5, help="score every this many passes")
    ap.add_argument("--patience", type=int, default=30,
                    help="stop a fold after this many passes without a better score on the models set aside")  # fmt: skip
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--rounds", type=int, default=10, help="rounds of message passing")
    ap.add_argument("--target", choices=("cuts", "pieces"), default="cuts", help="what to learn")
    ap.add_argument("--name", default="graph_model", help="what the log and the files kept are called")
    ap.add_argument("--threads", type=int, default=8, help="processor threads to use (0 = all)")
    ap.add_argument("--blocks", type=int, default=4, help="hold the training meshes as this many graphs")
    ap.add_argument("--trees", action="store_true", help="fit boosted trees on the same folds too")
    ap.add_argument("--fresh", action="store_true", help="start over even if a run was left unfinished")
    a = ap.parse_args()
    out = a.root.resolve() / "out" / "research"
    out.mkdir(parents=True, exist_ok=True)
    LOG = out / f"{a.name}.log"
    hold = out / "PAUSE"  # make this file to pause between passes, delete it to go on
    state_file = out / f"{a.name}_state.pt"
    say(f"--- {' '.join(sys.argv[1:])}")
    # imported by name: torch and scikit-learn are only in the "graph" dependency group
    torch = importlib.import_module("torch")
    nn = importlib.import_module("torch.nn")
    torch.sparse.check_sparse_tensor_invariants.disable()  # said outright, or torch warns on every graph
    if a.threads:
        torch.set_num_threads(a.threads)
    if sys.platform == "win32":  # ask Windows not to go to sleep while this runs (it ends with the process)
        importlib.import_module("ctypes").windll.kernel32.SetThreadExecutionState(0x80000001)

    cache = out / ("graph_meshes_every.pkl" if a.models >= 10**6 else f"graph_meshes_every_{a.models}.pkl")
    if cache.exists():
        with cache.open("rb") as f:
            data = pickle.load(f)
    else:
        data = read_meshes(a.root.resolve(), a.models)
        with cache.open("wb") as f:
            pickle.dump(data, f)
    if a.target == "pieces":
        for d in data:
            d["y"] = d["y pieces"]
    of_fold = np.array([ev.fold_of(d["id"]) for d in data])
    aside = np.array([zlib.crc32(f"aside {d['id']}".encode()) % 10 == 0 for d in data])
    fit = np.array([d["fit"] for d in data])
    say(f"{len(data)} meshes of {len({d['id'] for d in data})} models, {int(fit.sum())} fitted on, "
        f"{sum(len(d['y']) for d in data)} edges, {torch.get_num_threads()} threads")  # fmt: skip

    def block(which):
        """Some meshes as one graph: measurements, labels, and the two averaging matrices."""
        off, xs, ys, pairs = 0, [], [], {"by face": [], "by corner": []}
        for i in which:
            d = data[i]
            xs.append(d["x"])
            ys.append(d["y"])
            for k in pairs:
                pairs[k].append(d[k] + off)
            off += len(d["y"])

        def average(p):
            p = torch.from_numpy(np.concatenate(p, 1))
            deg = torch.bincount(p[0], minlength=off).clamp(min=1).float()
            return torch.sparse_coo_tensor(p, 1.0 / deg[p[0]], (off, off)).coalesce().to_sparse_csr()

        return (torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys)),
                average(pairs["by face"]), average(pairs["by corner"]))  # fmt: skip

    class Net(nn.Module):
        def __init__(self, k):
            super().__init__()
            h = a.width
            self.inp = nn.Sequential(nn.Linear(k, h), nn.ReLU(), nn.Linear(h, h))
            self.mix = nn.ModuleList(
                [
                    nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Dropout(0.1), nn.Linear(h, h))
                    for _ in range(a.rounds)
                ]
            )
            self.norm = nn.ModuleList([nn.LayerNorm(h) for _ in range(a.rounds)])
            self.out = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

        def forward(self, x, face, corner):
            h = self.inp(x)
            for mix, norm in zip(self.mix, self.norm, strict=True):
                h = norm(h + mix(torch.cat([h, torch.sparse.mm(face, h), torch.sparse.mm(corner, h)], 1)))
            return self.out(h).squeeze(1)

    def split(scores, which):
        got, off = {}, 0
        for i in which:
            got[i] = scores[off : off + len(data[i]["y"])]
            off += len(data[i]["y"])
        return got

    def keep(path: Path, what, how) -> None:
        """Written beside and moved into place, so a run killed while writing leaves the last whole file."""
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as f:
            how(what, f)
        os.replace(tmp, path)

    signature = {k: v for k, v in vars(a).items() if k not in ("root", "fresh", "threads", "folds", "trees")}
    signature["root"] = str(a.root.resolve())
    # everything a stopped run needs to go on: which fold and pass, the network, the best so far, the scores kept
    st: dict = {"signature": signature, "fold": 0, "pass": 0, "kept": {"": {}, "_last": {}, "_trees": {}},
                "results": [], "spent": 0.0}  # fmt: skip
    if state_file.exists() and not a.fresh:
        was = torch.load(state_file, weights_only=False)
        if was["signature"] == signature:
            st = was
            say(f"going on from {state_file.name}: fold {st['fold'] + 1}, pass {st['pass']}, "
                f"{st['spent'] / 60:.0f} min spent before")  # fmt: skip
        else:
            say(f"{state_file.name} is of a run with other arguments: starting over")
    kept, began = st["kept"], time.time() - st["spent"]

    def keep_scores():
        for tail, scores in kept.items():
            if scores:
                keep(out / f"{a.name}_scores{tail}.pkl", scores, pickle.dump)

    while st["fold"] < a.folds:
        k = st["fold"]
        train = [i for i in range(len(data)) if of_fold[i] != k and fit[i] and not aside[i]]
        check = [i for i in range(len(data)) if of_fold[i] != k and fit[i] and aside[i]]
        test = [i for i in range(len(data)) if of_fold[i] == k]
        row = st.get("row", {})
        if a.trees and "trees" not in row:
            trees = importlib.import_module("sklearn.ensemble").HistGradientBoostingClassifier
            gb = trees(
                max_iter=200, learning_rate=0.1, max_leaf_nodes=31, early_stopping=False, random_state=0
            )
            gb.fit(np.concatenate([data[i]["x"][:, :32] for i in train + check]),
                   np.concatenate([data[i]["y"] for i in train + check]))  # fmt: skip
            got = {i: gb.decision_function(data[i]["x"][:, :32]) for i in test}
            row["trees"] = shared(data, got)
            kept["_trees"].update({data[i]["mesh"]: s for i, s in got.items()})
            say(
                f"fold {k + 1}/{a.folds}: trees: cuts shared {row['trees'][0]:.3f}, AUC {row['trees'][1]:.3f}"
            )
        torch.manual_seed(k)
        blocks = [block(train[b :: a.blocks]) for b in range(a.blocks)]
        edges = sum(len(b[1]) for b in blocks)
        xs = torch.cat([b[0] for b in blocks])
        mean, std = xs.mean(0), xs.std(0).clamp(min=1e-6)
        del xs
        blocks = [((x - mean) / std, y, face, corner) for x, y, face, corner in blocks]
        xc, _, facec, cornerc = block(check)
        xt, _, facet, cornert = block(test)
        net = Net(mean.shape[0])
        opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.epochs)
        if st["pass"]:
            net.load_state_dict(st["net"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
        else:
            st.update(best=-1.0, best_pass=0, best_net=None)
        say(f"fold {k + 1}/{a.folds}: fitted on {len(train)} meshes ({edges} edges), stopped by {len(check)}, "
            f"scored on {len(test)}")  # fmt: skip
        t0, first = time.time(), st["pass"]
        for ep in range(first, a.epochs):
            if hold.exists():
                say(f"paused: {hold} is there; delete it to go on")
                while hold.exists():
                    time.sleep(5)
                say("going on")
            net.train()
            opt.zero_grad()
            total = 0.0
            for x, y, face, corner in blocks:  # the blocks' gradients add up to the whole's
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(x, face, corner), y, reduction="sum"
                )
                (loss / edges).backward()
                total += loss.item() / edges
            opt.step()
            sched.step()
            if ep == first:
                one = time.time() - t0
                left = (one + 8 / a.every) * (a.epochs - ep - 1 + a.epochs * (a.folds - k - 1))
                say(f"fold {k + 1}/{a.folds}: one pass takes {one:.1f} s; at most {left / 60:.0f} min left "
                    f"in the run with the scoring (less where a fold stops early)")  # fmt: skip
            if (ep + 1) % a.every == 0 or ep == a.epochs - 1:
                net.eval()
                with torch.no_grad():
                    val = shared(data, split(net((xc - mean) / std, facec, cornerc).numpy(), check))
                    held = split(net((xt - mean) / std, facet, cornert).numpy(), test)
                row["graph network, last pass"] = shared(data, held)
                better = val[1] > st["best"]
                for i, got in held.items():
                    kept["_last"][data[i]["mesh"]] = got.astype(float)
                    if better:
                        kept[""][data[i]["mesh"]] = got.astype(float)
                if better:
                    st.update(best=val[1], best_pass=ep + 1)
                    st["best_net"] = {n: t.detach().clone() for n, t in net.state_dict().items()}
                    row["graph network"] = row["graph network, last pass"]
                    arrays = {n: t.numpy() for n, t in st["best_net"].items()}
                    np.savez(out / f"{a.name}_fold{k}.npz", mean=mean.numpy(), std=std.numpy(), **arrays)
                g = row["graph network, last pass"]
                say(f"fold {k + 1}/{a.folds} pass {ep + 1}/{a.epochs}: loss {total:.3f}, set aside: cuts shared "
                    f"{val[0]:.3f}, AUC {val[1]:.4f}{' (best so far)' if better else ''}; held out: cuts shared "
                    f"{g[0]:.3f}, AUC {g[1]:.3f} ({(time.time() - began) / 60:.0f} min so far)")  # fmt: skip
                keep_scores()
                st.update(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), row=row,
                          spent=time.time() - began)  # fmt: skip
                st["pass"] = ep + 1
                keep(state_file, st, torch.save)
                if ep + 1 - st["best_pass"] >= a.patience:
                    say(
                        f"fold {k + 1}/{a.folds}: no better on the models set aside since pass {st['best_pass']}: stopping"
                    )
                    break
        say(
            f"fold {k + 1}/{a.folds}: kept pass {st['best_pass']} (AUC {st['best']:.4f} on the models set aside)"
        )
        st["results"].append(row)
        st.update(
            fold=k + 1, row={}, net=None, opt=None, sched=None, best_net=None, spent=time.time() - began
        )
        st["pass"] = 0
        keep(state_file, st, torch.save)
        del blocks, net, opt, sched
    keep_scores()
    say("mean over the folds run, held out (cuts shared / AUC):")
    for name in st["results"][0]:
        r = np.array([row[name] for row in st["results"] if name in row]).mean(0)
        say(f"  {name:26} {r[0]:.3f} / {r[1]:.3f}")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
