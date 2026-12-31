"""Research: does a model that sees the whole mesh predict the designers' cuts better than the seam model?

    uv run --group graph python -I scripts/fit_graph_model.py ROOT [--models 500] [--folds 3] [--epochs 300]
                                                               [--target cuts|pieces] [--scores FILE] [--threads N]

A graph network whose nodes are a mesh's edges (the 32 measurements of unfold.py plus where the
edge is on the model), passing messages between edges that share a face or a corner, against
boosted trees on the same held-out models. Nothing here is used by the unfolder; the result is
written up in docs/research.md.

Progress is printed as it goes and appended to ROOT/out/research/graph_model.log: the time one
pass takes and the time the whole run should take come first, then a line every few passes with
the score on the held-out models, so a long run can be watched or stopped early. To give the
machine to something else for a while, make a file ROOT/out/research/PAUSE: the run waits between
passes until the file is deleted.

--target pieces learns "these two faces are in different pieces of the designer's net" instead of
"the designer cut this edge" (a slit inside a piece then counts as kept). --scores FILE keeps the
last pass's score for every edge of every held-out mesh, as a pickled {mesh id: scores}, with the
trees' scores for the same meshes in FILE_trees and the mean of the two in FILE_both;
scripts/eval_pieces.py --nets scores=FILE unfolds with them and measures the nets.
"""

import argparse
import collections
import importlib
import io
import json
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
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


def read_meshes(root: Path, most: int, seed: int = 5) -> list[dict]:
    """One mesh a model: its edges' measurements and position, the designer's cuts, and which edges touch."""
    index = json.loads((root / "dataset" / "index.json").read_text("utf-8"))
    rows = [
        r
        for r in index["meshes"]
        if r["role"] == "model" and r["parts"] > 3 and 150 <= r["triangles"] <= 2000
    ]
    random.Random(seed).shuffle(rows)
    seen, data = set(), []
    for r in rows:
        if r["model_id"] in seen or len(data) >= most:
            continue
        seen.add(r["model_id"])
        m = json.loads((root / "dataset" / "meshes" / f"{r['mesh']}.json").read_text("utf-8"))
        mesh = uf.mesh_from_dataset(m, 1.0)
        edges, _ = uf.find_edges(mesh)
        if not edges:
            continue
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
        data.append({
            "id": r["model_id"],
            "mesh": r["mesh"],
            "x": np.hstack([uf.edge_features(mesh, edges), np.array(where)]).astype(np.float32),
            "y": np.array([e.key not in mesh.designer_fold for e in edges], np.float32),
            "y pieces": fs.labels(mesh, edges, "pieces").astype(np.float32),
            "by face": np.array([(i, j) for g in of.values() for i in g for j in g if i != j], np.int64).T,
            "by corner": np.array([(i, j) for g in at.values() for i in g for j in g if i != j], np.int64).T,
        })  # fmt: skip
        if len(data) % 100 == 0:
            say(f"read {len(data)} meshes")
    return data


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
    ap.add_argument("--models", type=int, default=500, help="how many archive models to use")
    ap.add_argument("--folds", type=int, default=3, help="how many of the five held-out fifths to run")
    ap.add_argument("--epochs", type=int, default=300, help="passes over the training meshes, per fold")
    ap.add_argument("--every", type=int, default=10, help="score the held-out meshes every this many passes")
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--rounds", type=int, default=10, help="rounds of message passing")
    ap.add_argument("--target", choices=("cuts", "pieces"), default="cuts", help="what to learn")
    ap.add_argument("--scores", type=Path, help="keep the held-out meshes' scores in this file")
    ap.add_argument("--threads", type=int, default=0, help="processor threads to use (0 = all)")
    a = ap.parse_args()
    out = a.root.resolve() / "out" / "research"
    out.mkdir(parents=True, exist_ok=True)
    LOG = out / "graph_model.log"
    hold = out / "PAUSE"  # make this file to pause between passes, delete it to go on
    say(f"--- {' '.join(sys.argv[1:])}")
    # imported by name: torch and scikit-learn are only in the "graph" dependency group
    torch = importlib.import_module("torch")
    nn = importlib.import_module("torch.nn")
    trees = importlib.import_module("sklearn.ensemble").HistGradientBoostingClassifier
    torch.sparse.check_sparse_tensor_invariants.disable()  # said outright, or torch warns on every graph
    if a.threads:
        torch.set_num_threads(a.threads)

    cache = out / f"graph_meshes_{a.models}_named.pkl"  # "_named": with each mesh's id and both targets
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
    ids = sorted({d["id"] for d in data})
    random.Random(0).shuffle(ids)
    fold = {m: i % 5 for i, m in enumerate(ids)}
    of_fold = np.array([fold[d["id"]] for d in data])
    say(f"{len(data)} meshes, {sum(len(d['y']) for d in data)} edges, {torch.get_num_threads()} threads")

    def block(which):
        """The meshes as one graph: measurements, labels, and the two averaging matrices."""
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
            return torch.sparse_coo_tensor(p, 1.0 / deg[p[0]], (off, off)).coalesce()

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

    results, began = [], time.time()
    kept: dict[str, dict] = {"": {}, "_trees": {}, "_both": {}}
    for k in range(a.folds):
        train = [i for i in range(len(data)) if of_fold[i] != k]
        test = [i for i in range(len(data)) if of_fold[i] == k]
        ytrain = np.concatenate([data[i]["y"] for i in train])
        row = {}
        for name, cols in (("trees", 32), ("trees + position", None)):
            gb = trees(
                max_iter=200, learning_rate=0.1, max_leaf_nodes=31, early_stopping=False, random_state=0
            )
            gb.fit(np.concatenate([data[i]["x"][:, :cols] for i in train]), ytrain)
            row[name] = shared(data, {i: gb.predict_proba(data[i]["x"][:, :cols])[:, 1] for i in test})
            if cols:  # the trees the unfolder uses, as scores it can rank by
                kept["_trees"].update(
                    {data[i]["mesh"]: gb.decision_function(data[i]["x"][:, :cols]) for i in test}
                )
            say(f"fold {k + 1}/{a.folds}: {name}: cuts shared {row[name][0]:.3f}, AUC {row[name][1]:.3f}")
        torch.manual_seed(0)
        x, y, face, corner = block(train)
        xt, _, facet, cornert = block(test)
        mean, std = x.mean(0), x.std(0).clamp(min=1e-6)
        net = Net(x.shape[1])
        opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.epochs)
        t0 = time.time()
        held: dict[int, np.ndarray] = {}
        for ep in range(a.epochs):
            if hold.exists():
                say(f"paused: {hold} is there; delete it to go on")
                while hold.exists():
                    time.sleep(5)
                say("going on")
            net.train()
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(net((x - mean) / std, face, corner), y)
            loss.backward()
            opt.step()
            sched.step()
            if ep == 0:
                one = time.time() - t0
                left = one * (a.epochs * (a.folds - k) - 1)
                say(
                    f"fold {k + 1}/{a.folds}: one pass takes {one:.1f} s; about {left / 60:.0f} min of passes left in the run"
                )
            if (ep + 1) % a.every == 0 or ep == a.epochs - 1:
                net.eval()
                with torch.no_grad():
                    held = split(net((xt - mean) / std, facet, cornert).numpy(), test)
                    row["graph network"] = shared(data, held)
                    for i, got in held.items():  # kept at every scoring, so a run that is stopped leaves them
                        kept[""][data[i]["mesh"]] = got.astype(float)
                        kept["_both"][data[i]["mesh"]] = (got + kept["_trees"][data[i]["mesh"]]) / 2
                    for tail, scores in kept.items() if a.scores else ():
                        with a.scores.with_name(a.scores.stem + tail + a.scores.suffix).open("wb") as f:
                            pickle.dump(scores, f)
                g = row["graph network"]
                say(f"fold {k + 1}/{a.folds} pass {ep + 1}/{a.epochs}: loss {loss.item():.3f}, held-out cuts shared {g[0]:.3f}, "
                    f"AUC {g[1]:.3f} ({(time.time() - began) / 60:.0f} min so far)")  # fmt: skip
        results.append(row)
    say("mean over the folds run (cuts shared / AUC):")
    for name in results[0]:
        r = np.array([row[name] for row in results]).mean(0)
        say(f"  {name:18} {r[0]:.3f} / {r[1]:.3f}")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
