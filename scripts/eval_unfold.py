"""Score the rule-based unfolder against the designers' own unfolds.

    uv run python -I scripts/eval_unfold.py ROOT [--n 40]

Re-unfolds a sample of archive meshes with the rules and reports piece counts and how many of the
chosen cuts are cuts the designer also made.
"""

import io
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unfold as uf  # noqa: E402


def main():
    root = Path(sys.argv[1]).resolve()
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 40
    index = json.loads((root / "dataset" / "index.json").read_text("utf-8"))
    rows = [
        r
        for r in index["meshes"]
        if r["role"] == "model" and r["parts"] > 3 and 150 <= r["triangles"] <= 2000
    ]
    random.Random(7).shuffle(rows)
    variants = {
        "rules (designer-calibrated)": {},
        "angle + length only": {"weights": (2.6, 0.0, 0.0, 1.1)},
        "random order": {"weights": (0.0, 0.0, 0.0, 0.0)},
    }
    res = {k: [] for k in variants}
    for r in rows[:n]:
        m = json.loads((root / "dataset" / "meshes" / f"{r['mesh']}.json").read_text("utf-8"))
        mesh = uf.mesh_from_dataset(m, r.get("scale") or 1.0)
        page = tuple(m["page_size"])
        for name, kw in variants.items():
            if name == "random order":
                rng = np.random.default_rng(1)
                mesh.verts = mesh.verts  # same geometry; the order is shuffled through the faces
                perm = rng.permutation(len(mesh.faces))
                shuffled = uf.Mesh(mesh.verts, mesh.faces[perm], mesh.uvs[perm], mesh.mats[perm], mesh.textures,
                                   mesh.colors, mesh.designer_fold, mesh.scale)  # fmt: skip
                s = uf.run(shuffled, None, r["title"], page, 10.0, 40, 5.0, 200, False, **kw)
            else:
                s = uf.run(mesh, None, r["title"], page, 10.0, 40, 5.0, 200, False, **kw)
            s["designer_pieces"] = r["parts"]
            res[name].append(s)
    print(f"{len(res[next(iter(res))])} models\n")
    print(
        f"{'':30}{'pieces vs designer':>20}{'1-tri pieces':>14}{'precision':>11}{'recall':>8}{'no-tab cuts':>13}"
    )
    for name, rs in res.items():
        ratio = np.median([s["pieces"] / s["designer_pieces"] for s in rs])
        single = np.mean([s["single_triangle_pieces"] for s in rs])
        pr = np.mean([s["designer_cut_precision"] for s in rs])
        rc = np.mean([s["designer_cut_recall"] for s in rs])
        nt = np.mean([s["cuts_without_room_for_a_tab"] / max(s["cut_edges"], 1) for s in rs])
        print(f"{name:30}{ratio:>19.2f}x{single:>14.1f}{pr:>11.2f}{rc:>8.2f}{100 * nt:>12.1f}%")
    base = np.mean([r["cut_edges"] / max(r["cut_edges"] + r["fold_edges"], 1) for r in rows[:n]])
    print(f"\n(chance level for precision is the designers' overall cut rate, {base:.2f})")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
