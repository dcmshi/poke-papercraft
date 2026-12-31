"""Compare the rule-based unfolder with the designers' own nets, mesh by mesh.

    uv run python -I scripts/eval_unfold.py ROOT [--n 60] [--seed 7] [--in-sample] [--hand]

For a sample of archive meshes, measures the designer's net and the automatic net of the same mesh
on the same properties and prints the medians side by side, plus how many of the automatic cuts are
cuts the designer also made.

Held out by default: the seam model in use (scripts/seam_model.json) was fitted on these very
meshes, which flatters "cuts shared" by about two points, so each mesh is ranked here by a model
fitted without it. fit_seam_model.py writes those beside the model (scripts/seam_model_folds.json.gz:
one model per fold, a model's fold being a hash of its id, see fold_of). --in-sample ranks every
mesh by the seam model in use, as the unfolder itself does; --hand uses the hand rules.
"""

import gzip
import io
import json
import math
import random
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assemble  # noqa: E402
import unfold as uf  # noqa: E402

ANGLE_BINS = [(0, 10), (10, 30), (30, 60), (60, 181)]
FOLDS = 5


# ------------------------------------------------------------------ models that never saw the mesh they rank


def fold_of(model_id: str, folds: int = FOLDS) -> int:
    """The fold an archive model is held out in: a hash of its id, so that no list has to be kept.

    A model's id is its post's, so every version of a model (A4 and Letter, shiny, lineless) is in
    one fold and is ranked by a seam model fitted without any of them.
    """
    return zlib.crc32(str(model_id).encode()) % folds


def folds_file(model: Path) -> Path:
    """Where fit_seam_model.py writes the fold models of the seam model at `model` (JSON, gzipped)."""
    return model.with_name(model.stem + "_folds.json.gz")


def write_fold_models(model: Path, held: dict) -> Path:
    """Write the fold models of the seam model at `model`; the same models always give the same bytes."""
    path = folds_file(model)
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
        f.write(json.dumps(held, separators=(",", ":")).encode())
    return path


def model_key(model: dict) -> str:
    """A short name for a seam model's fitted numbers: the same for two files holding the same model."""
    held = model["trees"] if model.get("trees") else [model["mean"], model["std"], model["coef"]]
    return f"{zlib.crc32(json.dumps(held, sort_keys=True, separators=(',', ':')).encode()):08x}"


_FOLD_MODELS: dict[Path, list[dict]] = {}


def fold_models(model: Path | None = None) -> list[dict]:
    """The fold models of a seam model (default: the one in use), read once.

    Raises FileNotFoundError when there are none and ValueError when they are another model's.
    """
    model = (model or uf.SEAM_MODEL).resolve()
    if model not in _FOLD_MODELS:
        path = folds_file(model)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: fit_seam_model.py writes it beside {model.name}")
        held = json.loads(gzip.decompress(path.read_bytes()))
        if "models" not in held or len(held["models"]) != held.get("folds"):
            raise ValueError(f"{path} was written by an older fit_seam_model.py: fit the model again")
        if model.exists() and held.get("of") != model_key(json.loads(model.read_text("utf-8"))):
            raise ValueError(f"{path} belongs to another model than {model.name}: fit the model again")
        _FOLD_MODELS[model] = held["models"]
    return _FOLD_MODELS[model]


def held_out_model(model_id: str, model: Path | None = None) -> dict:
    """The seam model to rank an archive model with: the fold model fitted without it."""
    models = fold_models(model)
    return models[fold_of(model_id, len(models))]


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
    # a thin sheet folded over: its rim is glued face to face and its fold is given, so neither is a
    # cut the unfolder chose or a fold it kept
    rim = uf.rim_edges(mesh, island, folded, edges)
    given = rim | {e.key for e in uf.fold_lines(mesh, folded, edges)}
    cuts = [e for e in edges if e.key not in folded and e.key not in rim]
    total_len = sum(e.length for e in edges) or 1.0
    out = {
        "pieces": len(sizes),
        "fold-over pieces": len({int(island[e.f]) for e in uf.fold_lines(mesh, folded, edges)}),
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
        sel = [e for e in edges if lo <= math.degrees(e.angle) < hi and e.key not in given]
        label = f"cut rate at {lo}-{min(hi, 180)} deg %"
        out[label] = 100 * float(np.mean([e.key not in folded for e in sel])) if sel else math.nan
    return out


def designer_rules(mesh: uf.Mesh, pos, island, folded, edges) -> dict:
    """What papercraft designers and builders say a good template does, measured on one net.

    Each is a rule found in designers' own guidance or in the unfolding literature (see
    docs/research.md for who says what); the comment gives the direction that is better.
    """
    v = mesh.verts * mesh.scale
    f = mesh.faces
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area3 = np.maximum(np.linalg.norm(n, axis=1) / 2, 1e-12)
    n /= 2 * area3[:, None]
    rim = uf.rim_edges(mesh, island, folded, edges)  # round a fold-over piece: glued flat, not a cut to make
    given = rim | {e.key for e in uf.fold_lines(mesh, folded, edges)}
    cut = {e.key: e.key not in folded and e.key not in rim for e in edges}
    cuts = [e for e in edges if cut[e.key]]
    out = {}

    # the two halves of a model are cut alike (higher)
    twin = uf.mirror_edges(mesh, edges)
    paired = [e for e in edges if e.key in twin]
    if len(paired) > 0.5 * len(edges):
        length = sum(e.length for e in paired)
        out["mirror edges cut alike %"] = (
            100 * sum(e.length for e in paired if cut[e.key] == cut[twin[e.key]]) / length
        )
    else:
        out["mirror edges cut alike %"] = math.nan

    # seams are kept off what is looked at: cut length on faces turned down, as a share of all cut length,
    # against the same share of all edge length (above 1 = seams pushed underneath)
    def down(e):
        return max(0.0, -(n[e.f, 1] + n[e.g, 1]) / 2)

    every = sum(e.length * down(e) for e in edges) / max(sum(e.length for e in edges), 1e-12)
    ours = sum(e.length * down(e) for e in cuts) / max(sum(e.length for e in cuts), 1e-12)
    out["seams underneath, against chance (x)"] = ours / every if every > 1e-9 else math.nan

    # sharp edges are cut and flat ones folded; among sharp ones, valleys before ridges
    sharp = [e for e in edges if e.angle > math.radians(30) and e.key not in given]
    valley = [cut[e.key] for e in sharp if not e.convex]
    ridge = [cut[e.key] for e in sharp if e.convex]
    out["valleys cut / ridges cut (over 30 deg)"] = (
        float(np.mean(valley)) / max(float(np.mean(ridge)), 1e-9) if valley and ridge else math.nan
    )
    flat = [cut[e.key] for e in edges if e.angle < math.radians(10)]
    out["flat edges cut % (under 10 deg)"] = 100 * float(np.mean(flat)) if flat else math.nan

    # a tab needs an edge to sit on: cuts along edges shorter than two tab heights (lower)
    out["cuts on edges under 10 mm %"] = (
        100 * float(np.mean([e.length * mesh.scale < 10 for e in cuts])) if cuts else math.nan
    )

    # two pieces meet along one run of edges, not here and there (nearer 1)
    between: dict[tuple, list] = {}
    for e in cuts:
        a, b = int(island[e.f]), int(island[e.g])
        if a != b:
            between.setdefault((min(a, b), max(a, b)), []).append(e)
    runs = []
    for es in between.values():
        ends: dict[int, int] = {}
        for e in es:
            for k in e.key:
                ends[k] = ends.get(k, 0) + 1
        loose = sum(1 for c in ends.values() if c == 1)
        runs.append(max(1, loose // 2))
    out["runs of edges where two pieces meet"] = float(np.mean(runs)) if runs else math.nan

    # cut lines run smoothly: triangles sticking out of a piece with two of their edges cut (lower)
    cut_sides = np.zeros(len(f), int)
    for e in cuts:
        cut_sides[e.f] += 1
        cut_sides[e.g] += 1
    # (both of these over the triangles the unfolder cut up: a sheet folded over is given whole)
    free = np.ones(len(f), bool) if mesh.sheet is None or (mesh.sheet >= 0).all() else mesh.sheet < 0
    out["triangles with two or more cut edges %"] = 100 * float(np.mean(cut_sides[free] >= 2))

    # pieces are strips, not branching blobs: triangles folded to three others (lower)
    fold_sides = np.zeros(len(f), int)
    for e in edges:
        if not cut[e.key] and e.key not in given:
            fold_sides[e.f] += 1
            fold_sides[e.g] += 1
    out["triangles where a piece branches %"] = 100 * float(np.mean(fold_sides[free] == 3))

    # no piece too small or too narrow to handle (lower)
    a2, b2, c2 = pos[:, 0], pos[:, 1], pos[:, 2]
    area2 = 0.5 * np.abs(
        (b2[:, 0] - a2[:, 0]) * (c2[:, 1] - a2[:, 1]) - (b2[:, 1] - a2[:, 1]) * (c2[:, 0] - a2[:, 0])
    )
    small = []
    for isl in np.unique(island):
        idx = np.nonzero(island == isl)[0]
        w, h, _ = uf.min_box(pos[idx].reshape(-1, 2))
        small.append(area2[idx].sum() < 400 or min(w, h) < 8)
    out["pieces under 4 cm2 or 8 mm wide %"] = 100 * float(np.mean(small))

    # pieces are logical parts: a head, a limb (higher); only where the mesh knows its body parts
    if mesh.part is not None:
        whole = [len(set(mesh.part[island == isl].tolist())) == 1 for isl in np.unique(island)]
        out["pieces within one body part %"] = 100 * float(np.mean(whole))

    # the last piece goes somewhere flat and out of sight: underneath (higher), with little folding in it (lower)
    order = assemble.build_order(uf.net_dict(mesh, pos, island, folded, edges))["order"]
    ids = np.unique(island)
    last = np.nonzero(island == ids[order[-1]])[0]
    out["last piece: share facing down %"] = 100 * float(
        (area3[last] * np.maximum(0, -n[last, 1])).sum() / area3[last].sum()
    )
    inside = [e.angle for e in edges if not cut[e.key] and island[e.f] == ids[order[-1]]]
    out["last piece: sharpest fold in it (deg)"] = math.degrees(max(inside)) if inside else 0.0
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
        {**net_metrics(mesh, *d), **designer_rules(mesh, *d)},
        {**net_metrics(mesh, *a, tabs=True), **designer_rules(mesh, *a)},
        both / max(len(mine), 1),
        both / max(len(theirs), 1),
    )


def main():
    root = Path(sys.argv[1]).resolve()
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 60
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 7
    hand, in_sample = "--hand" in sys.argv, "--in-sample" in sys.argv
    kw = {"weights": uf.HAND_WEIGHTS} if hand else {}
    held_out = not hand and not in_sample
    if held_out:
        try:
            fold_models()
        except (FileNotFoundError, ValueError) as ex:
            sys.exit(f"{ex}\n(or pass --in-sample to rank every mesh by the model fitted on it)")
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
        if held_out:
            kw = {"seam_model": held_out_model(r["model_id"])}
        t, u, pr, rc = compare(mesh, tuple(m["page_size"]), **kw)
        theirs.append(t)
        mine.append(u)
        agree.append((pr, rc))
    which = (
        "hand weights"
        if hand
        else "seam model, IN SAMPLE: fitted on these meshes, which flatters cuts shared by about two points"
        if in_sample
        else f"seam model, HELD OUT: each mesh ranked by one of {len(fold_models())} fold models, the one "
        "fitted without it (--in-sample for the old figures)"
    )
    print(f"{len(mine)} models (seed {seed}), rules = {which}\n")
    print(f"{'median over models':44}{'designer':>10}{'rules':>10}")
    for k in mine[0]:
        if k == "mirror edges cut alike %":
            print("\nwhat designers say a good template does (docs/research.md)")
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
