"""Fit the seam model: how likely a designer is to cut an edge, from local properties of the edge.

    uv run python -I scripts/fit_seam_model.py ROOT [--folds 5] [--nets 25] [--seed 0]

Logistic regression on every interior edge of every archive mesh (label: the designer cut it).
Scored by cross-validation over whole models: the models are shuffled into --folds slices, each
slice is scored by a model fitted on the others, at the edge level (AUC) and on --nets nets per
slice unfolded with that model (cuts shared with the designer). The model written to
scripts/seam_model.json, which unfold.py uses to rank edges, is then fitted on everything.
"""

import io
import json
import random
import sys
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
    return ((x - np.array(model["mean"])) / np.array(model["std"])) @ np.array(model["coef"])


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def main():
    root = Path(sys.argv[1]).resolve()
    folds, nets, seed = arg("--folds", 5), arg("--nets", 25), arg("--seed", 0)
    index = json.loads((root / "dataset" / "index.json").read_text("utf-8"))
    rows = [
        r for r in index["meshes"] if r["role"] == "model" and r["parts"] > 3 and 60 <= r["triangles"] <= 4000
    ]
    xs, ys = {}, {}
    for i, r in enumerate(rows, 1):
        m = json.loads((root / "dataset" / "meshes" / f"{r['mesh']}.json").read_text("utf-8"))
        mesh = uf.mesh_from_dataset(m, 1.0)
        edges, _ = uf.find_edges(mesh)
        if edges:
            xs[r["mesh"]] = uf.edge_features(mesh, edges)
            ys[r["mesh"]] = np.array([e.key not in mesh.designer_fold for e in edges], float)
        if i % 200 == 0:
            print(f"[{i}/{len(rows)}] meshes read", flush=True)
    rows = [r for r in rows if r["mesh"] in xs]
    model_ids = sorted({r["model_id"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(model_ids)
    fold_of = {mid: i % folds for i, mid in enumerate(model_ids)}  # every version of a model stays together
    n_edges = sum(len(v) for v in ys.values())
    print(f"\n{len(rows)} meshes of {len(model_ids)} models, {n_edges} edges; "
          f"designers cut {100 * np.concatenate(list(ys.values())).mean():.1f}%")  # fmt: skip
    print(
        f"\n{folds}-fold cross-validation over models (seed {seed}); every number is on models the fit never saw"
    )
    print(f"{'fold':>5}{'models':>8}{'edges':>9}{'AUC':>7}{'angle only':>12} | nets{'precision':>11}{'recall':>8}"
          f"{'hand rules':>12}{'pieces x':>10}")  # fmt: skip
    totals = []
    for k in range(folds):
        train = [r["mesh"] for r in rows if fold_of[r["model_id"]] != k]
        test = [r for r in rows if fold_of[r["model_id"]] == k]
        model = fit(np.concatenate([xs[m] for m in train]), np.concatenate([ys[m] for m in train]))
        xt, yt = np.concatenate([xs[r["mesh"]] for r in test]), np.concatenate([ys[r["mesh"]] for r in test])
        a, a0 = auc(score(model, xt), yt), auc(xt[:, 0], yt)
        sample = [r for r in test if 150 <= r["triangles"] <= 2000]
        rng.shuffle(sample)
        pr, rc, hand, ratio = [], [], [], []
        for r in sample[:nets]:
            m = json.loads((root / "dataset" / "meshes" / f"{r['mesh']}.json").read_text("utf-8"))
            mesh = uf.mesh_from_dataset(m, r.get("scale") or 1.0)
            page = tuple(m["page_size"])
            t, u, p, c = ev.compare(mesh, page, seam_model=model)
            pr.append(p)
            rc.append(c)
            ratio.append(u["pieces"] / t["pieces"])
            hand.append(ev.compare(mesh, page, weights=uf.HAND_WEIGHTS)[2])
        totals.append((a, a0, np.mean(pr), np.mean(rc), np.mean(hand), np.median(ratio)))
        print(f"{k + 1:>5}{len({r['model_id'] for r in test}):>8}{len(yt):>9}{a:>7.3f}{a0:>12.3f} | {len(pr):>4}"
              f"{np.mean(pr):>11.2f}{np.mean(rc):>8.2f}{np.mean(hand):>12.2f}{np.median(ratio):>10.2f}")  # fmt: skip
    t = np.array(totals)
    print(f"{'mean':>5}{'':>17}{t[:, 0].mean():>7.3f}{t[:, 1].mean():>12.3f} |     {t[:, 2].mean():>11.2f}"
          f"{t[:, 3].mean():>8.2f}{t[:, 4].mean():>12.2f}{t[:, 5].mean():>10.2f}")  # fmt: skip
    print(f"spread across folds (std): AUC {t[:, 0].std():.3f}, precision {t[:, 2].std():.3f}")

    final = fit(np.concatenate(list(xs.values())), np.concatenate(list(ys.values())))
    final["cross_validation"] = {"folds": folds, "seed": seed, "auc": round(float(t[:, 0].mean()), 4),
                                 "cut_precision": round(float(t[:, 2].mean()), 4),
                                 "cut_recall": round(float(t[:, 3].mean()), 4)}  # fmt: skip
    print("\nFinal model, fitted on all models. Weights per standard deviation (positive = more likely cut):")
    for name, c in sorted(zip(uf.FEATURES, final["coef"], strict=True), key=lambda p: -abs(p[1])):
        print(f"  {name:28}{c:+.2f}")
    uf.SEAM_MODEL.write_text(json.dumps(final, indent=1), "utf-8")
    print(f"\nwrote {uf.SEAM_MODEL}")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
