"""Fit the seam model: how likely a designer is to cut an edge, from local properties of the edge.

    uv run --group fit python -I scripts/fit_seam_model.py ROOT [--folds 5] [--nets 25] [--seed 0] [--no-trees]
                                                           [--colours] [--target cuts|pieces] [--out FILE]

Gradient-boosted trees (and a logistic regression, which --no-trees uses alone) on every interior
edge of every archive mesh (label: the designer cut it). Fitting the trees needs scikit-learn (the
"fit" dependency group); using them does not: they are written out as plain numbers.
Scored by cross-validation over whole models: the models are shuffled into --folds slices, each
slice is scored by a model fitted on the others, at the edge level (AUC) and on --nets nets per
slice unfolded with that model (cuts shared with the designer). The model written to
scripts/seam_model.json, which unfold.py uses to rank edges, is then fitted on everything.

--colours reads each face's colour from the designer's own textures (unfold.colour_groups, as the
unfolder does for any textured model) instead of taking a material for a colour; it needs the
packs under archive/ and keeps what it read in out/research/colour_groups.pkl.
--target pieces fits "these two faces are in different pieces of the designer's net" instead of
"the designer cut this edge": a slit, a cut between two faces of one piece, then counts as kept.
--out writes the model there instead of over scripts/seam_model.json, and beside it the model of
each slice (NAME_fold1.json ...) and which slice every archive model was in (NAME_folds.json), so
that a net can be scored with a model that never saw it (scripts/eval_pieces.py does).
"""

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
import eval_unfold as ev  # noqa: E402
import unfold as uf  # noqa: E402


def auc(score, y):
    order = np.argsort(score)
    rank = np.empty(len(score))
    rank[order] = np.arange(1, len(score) + 1)
    pos = y.sum()
    return float((rank[y == 1].sum() - pos * (pos + 1) / 2) / max(pos * (len(y) - pos), 1))


def fit(x, y):
    """Logistic regression by Newton's method. Returns the dict unfold.py reads."""
    mean, std = x.mean(0), np.maximum(x.std(0), 1e-9)
    z = np.column_stack([(x - mean) / std, np.ones(len(x))])
    w = np.zeros(z.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-z @ w))
        step = np.linalg.solve(
            (z * (p * (1 - p))[:, None]).T @ z + 1e-3 * np.eye(len(w)), z.T @ (p - y) + 1e-3 * w
        )
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return {"features": uf.FEATURES, "mean": mean.tolist(), "std": std.tolist(), "coef": w[:-1].tolist(),
            "intercept": float(w[-1]), "angle_scale": uf.ANGLE_SCALE}  # fmt: skip


def score(model, x):
    return uf.seam_scores(model, x, 1.0)


def fit_trees(x, y, rounds: int = 200, leaves: int = 31) -> dict:
    """Gradient-boosted trees (scikit-learn), written out as plain arrays that unfold.tree_scores reads."""
    # imported by name: scikit-learn is only in the "fit" dependency group
    HistGradientBoostingClassifier = importlib.import_module(
        "sklearn.ensemble"
    ).HistGradientBoostingClassifier

    gb = HistGradientBoostingClassifier(max_iter=rounds, learning_rate=0.1, max_leaf_nodes=leaves,
                                        early_stopping=False, random_state=0).fit(x, y)  # fmt: skip
    out = {"baseline": float(np.ravel(gb._baseline_prediction)[0]), "feature": [], "threshold": [], "left": [],
           "right": [], "value": []}  # fmt: skip
    for (pred,) in gb._predictors:
        n = pred.nodes
        leaf = n["is_leaf"].astype(bool)
        out["feature"].append(np.where(leaf, 0, n["feature_idx"].astype(int)).tolist())
        out["threshold"].append([float(t) for t in np.where(leaf, 0.0, n["num_threshold"])])
        out["left"].append(np.where(leaf, -1, n["left"].astype(int)).tolist())
        out["right"].append(np.where(leaf, -1, n["right"].astype(int)).tolist())
        out["value"].append([round(float(v), 5) for v in np.where(leaf, n["value"], 0.0)])
    return out


def fit_model(x, y, trees: bool) -> dict:
    model = fit(x, y)
    if trees:
        model["trees"] = fit_trees(x, y)
    return model


def designer_pieces(mesh: uf.Mesh, edges: list) -> np.ndarray:
    """Which piece of the designer's net each face is in: faces joined by the folds the designer kept."""
    root = list(range(len(mesh.faces)))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for e in edges:
        if e.key in mesh.designer_fold and e.consistent:
            root[find(e.f)] = find(e.g)
    return np.array([find(i) for i in range(len(root))])


def labels(mesh: uf.Mesh, edges: list, target: str) -> np.ndarray:
    """1 for each edge the designer cut, or (target "pieces") each edge between two of the designer's pieces."""
    if target == "pieces":
        piece = designer_pieces(mesh, edges)
        return np.array([piece[e.f] != piece[e.g] for e in edges], float)
    return np.array([e.key not in mesh.designer_fold for e in edges], float)


def texture_colours(root: Path, rows: list[dict], say=print) -> dict[str, np.ndarray]:
    """Mesh id -> which colour each triangle mostly is, read from the textures in the designer's own file.

    The dataset keeps no pictures, so each pack is opened again. What is read is kept in
    ROOT/out/research/colour_groups.pkl; a mesh whose file cannot be found again gets an empty array.
    """
    cache = root / "out" / "research" / "colour_groups.pkl"
    got: dict[str, np.ndarray] = {}
    if cache.exists():
        with cache.open("rb") as f:
            got = pickle.load(f)
    todo = collections.defaultdict(list)
    for r in rows:
        if r["mesh"] not in got:
            todo[r["pack"]].append(r)
    if not todo:
        return got
    extract = importlib.import_module("extract_models")
    pdo = importlib.import_module("pdo")
    where: dict[str, Path] = {}
    for p in sorted((root / "archive" / "packs").rglob("*")):
        if p.is_file():
            where.setdefault(p.name, p)
    began = time.time()
    for n, (pack, rs) in enumerate(todo.items(), 1):
        try:
            for name, data in extract.pdos_in(where[pack]) if pack in where else ():
                named = [r for r in rs if r["pdo"] == Path(name).name and r["mesh"] not in got]
                if not named:
                    continue
                mesh = uf.mesh_from_pdo(pdo.parse(data))
                if not any(t is not None for t in mesh.textures):
                    continue
                groups = uf.colour_groups(mesh).astype(np.int16)
                for r in named:
                    m = json.loads((root / "dataset" / "meshes" / f"{r['mesh']}.json").read_text("utf-8"))
                    if np.array_equal(uf.mesh_from_dataset(m, 1.0).faces, mesh.faces):
                        got[r["mesh"]] = groups
        except Exception as ex:
            say(f"  {pack}: {str(ex)[:80]}")
        for r in rs:
            got.setdefault(r["mesh"], np.zeros(0, np.int16))
        if n == 3 or n % 50 == 0 or n == len(todo):
            took = time.time() - began
            say(f"[{n}/{len(todo)}] packs read for their colours, {took / 60:.1f} min so far, "
                f"about {took / n * (len(todo) - n) / 60:.0f} min left")  # fmt: skip
            cache.parent.mkdir(parents=True, exist_ok=True)
            with cache.open("wb") as f:
                pickle.dump(got, f)
    return got


def paint(mesh: uf.Mesh, colours: dict, mesh_id: str) -> uf.Mesh:
    """Give the mesh its colours as read from the textures, where they were read."""
    c = colours.get(mesh_id)
    if c is not None and len(c) == len(mesh.faces):
        mesh.colour = c.astype(int)
    return mesh


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def main():
    root = Path(sys.argv[1]).resolve()
    folds, nets, seed = arg("--folds", 5), arg("--nets", 25), arg("--seed", 0)
    trees = "--no-trees" not in sys.argv
    target, out = arg("--target", "cuts"), Path(arg("--out", str(uf.SEAM_MODEL))).resolve()
    index = json.loads((root / "dataset" / "index.json").read_text("utf-8"))
    rows = [
        r for r in index["meshes"] if r["role"] == "model" and r["parts"] > 3 and 60 <= r["triangles"] <= 4000
    ]
    colours = texture_colours(root, rows) if "--colours" in sys.argv else {}
    if colours:
        read = sum(1 for r in rows if len(colours.get(r["mesh"], ())))
        print(
            f"colours read from the textures of {read} of {len(rows)} meshes; the rest keep their materials"
        )
    xs, ys = {}, {}
    for i, r in enumerate(rows, 1):
        m = json.loads((root / "dataset" / "meshes" / f"{r['mesh']}.json").read_text("utf-8"))
        mesh = paint(uf.mesh_from_dataset(m, 1.0), colours, r["mesh"])
        edges, _ = uf.find_edges(mesh)
        if edges:
            xs[r["mesh"]] = uf.edge_features(mesh, edges)
            ys[r["mesh"]] = labels(mesh, edges, target)
        if i % 200 == 0:
            print(f"[{i}/{len(rows)}] meshes read", flush=True)
    rows = [r for r in rows if r["mesh"] in xs]
    model_ids = sorted({r["model_id"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(model_ids)
    fold_of = {mid: i % folds for i, mid in enumerate(model_ids)}  # every version of a model stays together
    n_edges = sum(len(v) for v in ys.values())
    what = "are between two of the designers' pieces" if target == "pieces" else "were cut by the designers"
    print(f"\n{len(rows)} meshes of {len(model_ids)} models, {n_edges} edges; "
          f"{100 * np.concatenate(list(ys.values())).mean():.1f}% {what}")  # fmt: skip
    if out != uf.SEAM_MODEL:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_name(out.stem + "_folds.json").write_text(
            json.dumps({"folds": folds, "seed": seed, "fold_of": fold_of}), "utf-8"
        )
    print(
        f"\n{folds}-fold cross-validation over models (seed {seed}); every number is on models the fit never saw"
    )
    print(f"{'fold':>5}{'models':>8}{'edges':>9}{'AUC':>7}{'angle only':>12} | nets{'precision':>11}{'recall':>8}"
          f"{'hand rules':>12}{'pieces x':>10}")  # fmt: skip
    totals = []
    for k in range(folds):
        train = [r["mesh"] for r in rows if fold_of[r["model_id"]] != k]
        test = [r for r in rows if fold_of[r["model_id"]] == k]
        model = fit_model(
            np.concatenate([xs[m] for m in train]), np.concatenate([ys[m] for m in train]), trees
        )
        if out != uf.SEAM_MODEL:
            out.with_name(f"{out.stem}_fold{k + 1}.json").write_text(
                json.dumps(model, separators=(",", ":")), "utf-8"
            )
        xt, yt = np.concatenate([xs[r["mesh"]] for r in test]), np.concatenate([ys[r["mesh"]] for r in test])
        a, a0 = auc(score(model, xt), yt), auc(xt[:, 0], yt)
        sample = [r for r in test if 150 <= r["triangles"] <= 2000]
        rng.shuffle(sample)
        pr, rc, hand, ratio = [], [], [], []
        for r in sample[:nets]:
            m = json.loads((root / "dataset" / "meshes" / f"{r['mesh']}.json").read_text("utf-8"))
            mesh = paint(uf.mesh_from_dataset(m, r.get("scale") or 1.0), colours, r["mesh"])
            page = tuple(m["page_size"])
            t, u, p, c = ev.compare(mesh, page, seam_model=model)
            pr.append(p)
            rc.append(c)
            ratio.append(u["pieces"] / t["pieces"])
            hand.append(ev.compare(mesh, page, weights=uf.HAND_WEIGHTS)[2])
        unfolded = len(pr)
        if not pr:  # --nets 0: the ranking alone
            pr = rc = hand = ratio = [float("nan")]
        totals.append((a, a0, np.mean(pr), np.mean(rc), np.mean(hand), np.median(ratio)))
        print(f"{k + 1:>5}{len({r['model_id'] for r in test}):>8}{len(yt):>9}{a:>7.3f}{a0:>12.3f} | {unfolded:>4}"
              f"{np.mean(pr):>11.2f}{np.mean(rc):>8.2f}{np.mean(hand):>12.2f}{np.median(ratio):>10.2f}")  # fmt: skip
    t = np.array(totals)
    print(f"{'mean':>5}{'':>17}{t[:, 0].mean():>7.3f}{t[:, 1].mean():>12.3f} |     {t[:, 2].mean():>11.2f}"
          f"{t[:, 3].mean():>8.2f}{t[:, 4].mean():>12.2f}{t[:, 5].mean():>10.2f}")  # fmt: skip
    print(f"spread across folds (std): AUC {t[:, 0].std():.3f}, precision {t[:, 2].std():.3f}")

    final = fit_model(np.concatenate(list(xs.values())), np.concatenate(list(ys.values())), trees)
    final["cross_validation"] = {"folds": folds, "seed": seed, "auc": round(float(t[:, 0].mean()), 4),
                                 "cut_precision": round(float(t[:, 2].mean()), 4),
                                 "cut_recall": round(float(t[:, 3].mean()), 4)}  # fmt: skip
    final["fitted_to"] = {"target": target, "colours": "textures" if colours else "materials"}
    print(
        "\nFinal model, fitted on all models. Logistic weights per standard deviation (positive = more likely cut):"
    )
    for name, c in sorted(zip(uf.FEATURES, final["coef"], strict=True), key=lambda p: -abs(p[1])):
        print(f"  {name:28}{c:+.2f}")
    out.write_text(json.dumps(final, separators=(",", ":")), "utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
