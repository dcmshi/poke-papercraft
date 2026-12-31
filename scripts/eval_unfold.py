"""Compare the rule-based unfolder with the designers' own nets, mesh by mesh.

    uv run python -I scripts/eval_unfold.py ROOT [--n 60] [--seed 7]

For a sample of archive meshes, measures the designer's net and the automatic net of the same mesh
on the same properties and prints the medians side by side, plus how many of the automatic cuts are
cuts the designer also made.
"""

import io
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assemble  # noqa: E402
import unfold as uf  # noqa: E402

ANGLE_BINS = [(0, 10), (10, 30), (30, 60), (60, 181)]


def net_metrics(mesh: uf.Mesh, pos, island, folded, edges, tabs=False) -> dict:
    """Properties of one net (pieces as flattened by unfold())."""
    a, b, c = pos[:, 0], pos[:, 1], pos[:, 2]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    sizes, fills, elong, pure = [], [], [], []
    colour = mesh.mats if mesh.colour is None else mesh.colour
    for isl in np.unique(island):
        idx = np.nonzero(island == isl)[0]
        sizes.append(len(idx))
        pure.append(len(set(colour[idx].tolist())) == 1)
        if len(idx) >= 4:
            w, h, _ = uf.min_box(pos[idx].reshape(-1, 2))
            fills.append(area[idx].sum() / max(w * h, 1e-9))
            elong.append(max(w, h) / max(min(w, h), 1e-9))
    cuts = [e for e in edges if e.key not in folded]
    total_len = sum(e.length for e in edges) or 1.0
    out = {
        "pieces": len(sizes),
        "tri per piece (median)": float(np.median(sizes)),
        "largest piece (tri)": float(max(sizes)),
        "pieces of 1-2 triangles %": 100 * float(np.mean(np.array(sizes) <= 2)),
        "single-colour pieces %": 100 * float(np.mean(pure)),
        "piece fill of its box %": 100 * float(np.median(fills)) if fills else math.nan,
        "piece length / width": float(np.median(elong)) if elong else math.nan,
        "cuts closing a piece on itself %": 100 * float(np.mean([island[e.f] == island[e.g] for e in cuts]))
        if cuts
        else math.nan,
        "cut length, % of all edge length": 100 * sum(e.length for e in cuts) / total_len,
        "valley folds kept %": 100
        * float(
            np.mean(
                [e.key in folded for e in edges if not e.convex and e.angle > math.radians(5)] or [math.nan]
            )
        ),
    }
    sim = assemble.simulate(
        uf.net_dict(
            mesh,
            pos,
            island,
            folded,
            edges,
            uf.make_flaps(mesh, pos, island, folded, edges, 5.0) if tabs else None,
        )
    )
    out["closure gap mm (simulated assembly)"] = sim["closure gap max mm"]
    for k in (
        "plugs",
        "largest plug (edges)",
        "last piece height (0 bottom, 1 top)",
        "most edges glued in one step",
    ):
        out["build: " + k] = float(sim[k])
    if tabs:
        out["cuts without a tab %"] = sim["cuts without a tab %"]
        out["cuts with a loose strip %"] = sim["cuts with a loose strip %"]
    for lo, hi in ANGLE_BINS:
        sel = [e for e in edges if lo <= math.degrees(e.angle) < hi]
        label = f"cut rate at {lo}-{min(hi, 180)} deg %"
        out[label] = 100 * float(np.mean([e.key not in folded for e in sel])) if sel else math.nan
    return out


def compare(mesh: uf.Mesh, page, **kw) -> tuple[dict, dict, float, float]:
    """(designer net metrics, automatic net metrics, cut precision, cut recall) for one archive mesh."""
    area = (page[0] - 30, page[1] - 30)
    d = uf.unfold(mesh, area, 10**9, True)
    a = uf.unfold(mesh, area, uf.MAX_FACES, False, **kw)
    keys = {e.key for e in a[3]}
    mine, theirs = keys - a[2], keys - mesh.designer_fold
    both = len(mine & theirs)
    return (
        net_metrics(mesh, *d),
        net_metrics(mesh, *a, tabs=True),
        both / max(len(mine), 1),
        both / max(len(theirs), 1),
    )


def main():
    root = Path(sys.argv[1]).resolve()
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 60
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 7
    kw = {"weights": uf.HAND_WEIGHTS} if "--hand" in sys.argv else {}
    index = json.loads((root / "dataset" / "index.json").read_text("utf-8"))
    rows = [
        r
        for r in index["meshes"]
        if r["role"] == "model" and r["parts"] > 3 and 150 <= r["triangles"] <= 2000
    ]
    random.Random(seed).shuffle(rows)
    theirs, mine, agree = [], [], []
    for r in rows[:n]:
        m = json.loads((root / "dataset" / "meshes" / f"{r['mesh']}.json").read_text("utf-8"))
        mesh = uf.mesh_from_dataset(m, r.get("scale") or 1.0)
        t, u, pr, rc = compare(mesh, tuple(m["page_size"]), **kw)
        theirs.append(t)
        mine.append(u)
        agree.append((pr, rc))
    which = (
        "hand weights"
        if kw
        else "seam model (fitted on all models: see fit_seam_model.py for held-out scores)"
    )
    print(f"{len(mine)} models (seed {seed}), rules = {which}\n")
    print(f"{'median over models':44}{'designer':>10}{'rules':>10}")
    for k in mine[0]:
        t = np.nanmedian([x[k] for x in theirs]) if k in theirs[0] else math.nan
        u = np.nanmedian([x[k] for x in mine])
        print(f"{k:44}{t:>10.2f}{u:>10.2f}")
    ratio = np.median([u["pieces"] / t["pieces"] for t, u in zip(theirs, mine, strict=True)])
    print(f"\npieces, rules / designer (median): {ratio:.2f}x")
    print(f"cuts shared with the designer: precision {np.mean([x[0] for x in agree]):.2f}, "
          f"recall {np.mean([x[1] for x in agree]):.2f}")  # fmt: skip


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
