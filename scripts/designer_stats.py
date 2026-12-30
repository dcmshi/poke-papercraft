"""Measure the designers' modelling and unfolding choices across the extracted meshes.

    uv run python -I scripts/designer_stats.py ROOT

Reads dataset/index.json and dataset/meshes/*.json (from extract_models.py) and prints the numbers the
rule-based unfolder is tuned against. Also writes dataset/designer_stats.json.
"""

import io
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def pct(values, q):
    return float(np.percentile(values, q)) if len(values) else float("nan")


def newell(pts):
    n = np.zeros(3)
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        n += np.cross(a, b)
    return n / max(np.linalg.norm(n), 1e-12)


def main():
    root = Path(sys.argv[1]).resolve()
    index = json.loads((root / "dataset" / "index.json").read_text("utf-8"))
    rows = [r for r in index["meshes"] if r["role"] == "model" and r["parts"] > 0 and r["triangles"] >= 20]
    by_diff = defaultdict(list)
    angle_bins = np.array([0, 5, 10, 20, 30, 45, 60, 90, 181])
    cut_by_angle = np.zeros((len(angle_bins) - 1, 2))  # [fold, cut]
    cut_by_len = np.zeros((5, 2))
    len_bins = np.array([0, 0.5, 0.8, 1.25, 2.0, 1e9])
    mat_edge, convex_edge = np.zeros((2, 2)), np.zeros((2, 2))
    faces_per_part, edge_mm, min_edge_mm, self_cut, pure_parts, sym = [], [], [], [], [], []
    mesh_rows = []
    for r in rows:
        m = json.loads((root / "dataset" / "meshes" / f"{r['mesh']}.json").read_text("utf-8"))
        scale = r.get("scale") or 1.0
        part_sizes, part_mats = Counter(), defaultdict(set)
        n_cut = n_self = 0
        lens_all = []
        for o in m["objects"]:
            v = np.array(o["vertices"], float).reshape(-1, 3)
            if not len(v):
                continue
            normals = [newell(v[f["v"]]) for f in o["faces"]]
            cent = [v[f["v"]].mean(0) for f in o["faces"]]
            for f in o["faces"]:
                part_sizes[f["part"]] += len(f["v"]) - 2
                part_mats[f["part"]].add(f["mat"])
            inner = [e for e in o["edges"] if e[4] != "boundary"]
            if not inner:
                continue
            lens = np.array([np.linalg.norm(v[e[0]] - v[e[1]]) for e in inner])
            mean_len = max(lens.mean(), 1e-9)
            lens_all += list(lens * scale)
            for e, ln in zip(inner, lens, strict=True):
                f1, f2, cut = e[2], e[3], int(e[4] == "cut")
                ang = math.degrees(math.acos(float(np.clip(normals[f1] @ normals[f2], -1, 1))))
                cut_by_angle[np.searchsorted(angle_bins, ang, side="right") - 1, cut] += 1
                cut_by_len[np.searchsorted(len_bins, ln / mean_len, side="right") - 1, cut] += 1
                mat_edge[int(o["faces"][f1]["mat"] != o["faces"][f2]["mat"]), cut] += 1
                convex_edge[int(normals[f1] @ (cent[f2] - cent[f1]) <= 0), cut] += 1
                if cut:
                    n_cut += 1
                    n_self += o["faces"][f1]["part"] == o["faces"][f2]["part"]
            # mirror symmetry across x: share of vertices with a mirrored partner
            size = np.ptp(v, axis=0).max() or 1.0
            mid = (v[:, 0].max() + v[:, 0].min()) / 2
            mir = v * [-1, 1, 1] + [2 * mid, 0, 0]
            d = np.linalg.norm(v[:, None, :] - mir[None, :, :], axis=2).min(1) if len(v) < 3000 else None
            if d is not None:
                sym.append(float((d < 0.01 * size).mean()))
        sizes = list(part_sizes.values())
        faces_per_part += sizes
        pure_parts.append(np.mean([len(s) == 1 for s in part_mats.values()]))
        if n_cut:
            self_cut.append(n_self / n_cut)
        if lens_all:
            edge_mm.append(pct(lens_all, 50))
            min_edge_mm.append(pct(lens_all, 5))
        row = {"tri": r["triangles"], "parts": r["parts"], "pages": r["pages"]}
        mesh_rows.append(row)
        for d in r["difficulty"] if len(r["difficulty"]) == 1 else []:
            by_diff[d].append(row)

    out: dict = {"meshes": len(rows)}
    print(f"meshes analysed: {len(rows)} (models only, bases excluded)\n")
    print("By difficulty (posts tagged with exactly one level):")
    print(f"  {'':8}{'n':>5}{'triangles p25/50/75':>24}{'pieces p25/50/75':>22}{'tri per piece':>15}")
    out["difficulty"] = {}
    for d in ("Easy", "Medium", "Hard"):
        g = by_diff[d]
        tri, parts = [x["tri"] for x in g], [x["parts"] for x in g]
        ratio = [x["tri"] / x["parts"] for x in g]
        q = lambda a: "/".join(f"{pct(a, p):.0f}" for p in (25, 50, 75))  # noqa: E731
        print(f"  {d:8}{len(g):>5}{q(tri):>24}{q(parts):>22}{pct(ratio, 50):>15.1f}")
        out["difficulty"][d] = {"n": len(g), "triangles": [pct(tri, p) for p in (25, 50, 75)],
                                "pieces": [pct(parts, p) for p in (25, 50, 75)]}  # fmt: skip
    fp = np.array(faces_per_part)
    print(f"\nTriangles per piece: median {pct(fp, 50):.0f}, p25 {pct(fp, 25):.0f}, p75 {pct(fp, 75):.0f}, "
          f"p95 {pct(fp, 95):.0f}, max {fp.max()}; single-triangle pieces {100 * (fp == 1).mean():.1f}%")  # fmt: skip
    print(f"Edge length on paper: median of medians {pct(edge_mm, 50):.1f} mm; "
          f"shortest 5% of edges in a model are under {pct(min_edge_mm, 50):.1f} mm (median model)")  # fmt: skip
    print(f"Pieces made of a single material: {100 * np.mean(pure_parts):.0f}%")
    print(
        f"Cuts that glue a piece to itself (closing a tube or cone): {100 * np.mean(self_cut):.0f}% of cuts"
    )
    print(f"Mirror-symmetric vertices (median model): {100 * pct(sym, 50):.0f}%")
    print("\nShare of edges the designer CUT, by fold angle between the two faces:")
    out["cut_rate_by_angle"] = {}
    for i in range(len(angle_bins) - 1):
        f, c = cut_by_angle[i]
        label = f"{angle_bins[i]}-{angle_bins[i + 1] if angle_bins[i + 1] < 181 else 180} deg"
        print(f"  {label:>12}: {100 * c / max(f + c, 1):5.1f}%   ({int(f + c)} edges)")
        out["cut_rate_by_angle"][label] = c / max(f + c, 1)
    print("By edge length relative to the model's mean edge:")
    for i, label in enumerate(["<0.5x", "0.5-0.8x", "0.8-1.25x", "1.25-2x", ">2x"]):
        f, c = cut_by_len[i]
        print(f"  {label:>12}: {100 * c / max(f + c, 1):5.1f}%   ({int(f + c)} edges)")
    for name, t in (("material", mat_edge), ("shape", convex_edge)):
        a, b = ("same", "different") if name == "material" else ("valley (concave)", "mountain (convex)")
        print(
            f"By {name}: {a} {100 * t[0, 1] / max(t[0].sum(), 1):.1f}% cut, {b} {100 * t[1, 1] / max(t[1].sum(), 1):.1f}% cut"
        )
    flap = [r["flap_width"] for r in rows if r.get("flap_width")]
    hide = Counter(r.get("hide_fold_angle") for r in rows)
    print(
        f"\nGlue tab width: median {pct(flap, 50):.1f} mm (p10 {pct(flap, 10):.1f}, p90 {pct(flap, 90):.1f})"
    )
    print("Hide-near-flat-folds setting (degrees, 180 = flat):", hide.most_common(5))
    print("Format versions:", Counter(r["version"] for r in rows).most_common(), " locked:",
          sum(1 for r in rows if r["locked"]))  # fmt: skip
    out["flap_width_mm"] = pct(flap, 50)
    (root / "dataset" / "designer_stats.json").write_text(json.dumps(out, indent=1), "utf-8")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
