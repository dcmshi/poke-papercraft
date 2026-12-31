"""Compare nets with the designers' as groupings of faces into pieces, not as sets of cut edges.

    uv run python -I scripts/eval_pieces.py ROOT [--n 60] [--seed 7] [--nets current,hand,flat,random]
                                                 [--within FILE] [--jobs 4] [--name NAME]

How hard a net is to build depends only on which faces share a piece, and about a third of a
designer's cuts are slits inside a piece, placed more or less arbitrarily. So "cuts shared with the
designer" (eval_unfold.py) understates how alike two nets are. This scores the pieces themselves,
each automatic net against the designer's net of the same mesh:

- adjusted Rand index: over all pairs of faces, how often the two nets agree that the pair is or
  is not in one piece, rescaled so that 0 is what shuffled pieces of the same sizes score and 1
  is the same pieces;
- variation of information, in bits (lower is closer, 0 = the same pieces): what you still have
  to be told about a face's piece in one net when you know its piece in the other, both ways,
  faces weighted by area;
- matched piece overlap: each designer's piece is paired with one of ours, no piece used twice,
  so that the overlaps add up to the most; the score is the pairs' intersection over union by
  area, averaged over the designer's pieces by their area (an unpaired piece scores 0);
- piece outlines on a designer piece outline: of our edges between two pieces, the share that
  the designer also has between two pieces.

--nets is a list of nets to score, separated by commas:
    current       the unfolder as it is, each mesh ranked by a model that never saw it (the fold
                  models of scripts/seam_model.json, as eval_unfold.py does)
    insample      the unfolder as it is, every mesh ranked by scripts/seam_model.json itself,
                  which was fitted on these meshes
    hand          the hand rules (unfold.HAND_WEIGHTS)
    flat, long    fold the flattest / the longest edges first, nothing else
    random        the same merging and the same steering, the edges ranked at random
    model=FILE    another seam model
    folds=FILE    a seam model written by fit_seam_model.py --out FILE, each mesh ranked by the
                  fold model that never saw it (FILE's NAME_folds.json.gz)
    scores=FILE   a pickled {mesh id: score per edge}, as fit_graph_model.py --scores writes
    pepakura      Pepakura's own default unfold, read back from ROOT/out/pepakura*/ (only for
                  the meshes there: use it with --within pepakura)
"+tex" after current, insample, model= or folds= gives the mesh its colours as read from the designer's
textures (fit_seam_model.texture_colours) and not from its materials. "@slit=0.2", "@branch=1.0"
or "@short=2" after a net unfolds it with that slit, branching or short-edge penalty instead of
unfold.py's own (folds=FILE@slit=0.2@branch=1.0); "@wait=inf" and "@valley=2" set unfold()'s
mirror_wait and valley_bias, and "@fold=FILE" (after folds=) gives it FILE's fold models as its
fold_model, which chooses the edge to fold between two pieces being joined. "@tri=14" sets
tri_per_piece (how many triangles a piece is aimed at), and "@pieces=current" makes the net again
with other values of it until it has as many pieces as the "current" net of the same mesh (or as
near as it gets), so that two rankings are compared at one number of pieces.
--within FILE scores only meshes that FILE (a scores file) covers; --within pepakura only the
meshes that have a Pepakura unfold. Progress goes to ROOT/out/research/NAME.log, results to NAME.json.
"""

import argparse
import io
import json
import math
import multiprocessing
import pickle
import random
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_unfold as ev  # noqa: E402
import fit_seam_model as fs  # noqa: E402
import unfold as uf  # noqa: E402

PIECE_ROWS = [
    "adjusted Rand index",
    "variation of information (bits)",
    "matched piece overlap",
    "piece outlines on a designer piece outline %",
]
ROWS = [
    "pieces",
    "tri per piece (median)",
    "build: plugs",
    "build: largest plug (edges)",
    "build: most edges glued in one step",
    "mirror edges cut alike %",
    "pieces under 4 cm2 or 8 mm wide %",
    "triangles where a piece branches %",
    "triangles with two or more cut edges %",
    "cuts on edges under 10 mm %",
    "runs of edges where two pieces meet",
    "valleys cut / ridges cut (over 30 deg)",
    "flat edges cut % (under 10 deg)",
    "last piece: share facing down %",
    "last piece: sharpest fold in it (deg)",
    "seams underneath, against chance (x)",
    "cuts closing a piece on itself %",
    "pieces of one colour, by the texture %",
]


# ------------------------------------------------------------------ the measures


def best_pairs(gain: np.ndarray) -> list[tuple[int, int]]:
    """Pairs (row, column), no row or column twice, whose gains add up to the most (Hungarian method)."""
    flip = gain.shape[0] > gain.shape[1]
    cost = -(gain.T if flip else gain)
    n, m = cost.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p, way = np.zeros(m + 1, int), np.zeros(m + 1, int)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        least, used = np.full(m + 1, math.inf), np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            free = ~used[1:]
            cur = cost[p[j0] - 1] - u[p[j0]] - v[1:]
            better = free & (cur < least[1:])
            least[1:][better] = cur[better]
            way[1:][better] = j0
            j1 = 1 + int(np.argmin(np.where(free, least[1:], math.inf)))
            delta = least[j1]
            u[p[used]] += delta
            v[used] -= delta
            least[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            p[j0] = p[way[j0]]
            j0 = way[j0]
    pairs = [(int(p[j]) - 1, j - 1) for j in range(1, m + 1) if p[j]]
    return [(c, r) for r, c in pairs] if flip else pairs


def table(a: np.ndarray, b: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Weight shared by each piece of grouping a (rows) and each piece of grouping b (columns)."""
    ia, ib = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    out = np.zeros((ia.max() + 1, ib.max() + 1))
    np.add.at(out, (ia, ib), weight)
    return out


def adjusted_rand(a: np.ndarray, b: np.ndarray) -> float:
    """Agreement of two groupings over pairs of faces: 1 = the same, 0 = what chance gives, can go below."""
    t = table(a, b, np.ones(len(a)))

    def pairs(x):
        return float((x * (x - 1) / 2).sum())

    both, rows, cols, every = pairs(t), pairs(t.sum(1)), pairs(t.sum(0)), len(a) * (len(a) - 1) / 2
    chance = rows * cols / max(every, 1)
    most = (rows + cols) / 2
    return (both - chance) / (most - chance) if most > chance else 1.0


def variation_of_information(a: np.ndarray, b: np.ndarray, weight: np.ndarray) -> float:
    """Bits needed to tell a face's piece in one grouping from its piece in the other, both ways."""
    p = table(a, b, weight)
    p /= p.sum()
    pa, pb = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    on = p > 0
    return float(-(p[on] * (np.log2((p / pa)[on]) + np.log2((p / pb)[on]))).sum())


def matched_overlap(theirs: np.ndarray, ours: np.ndarray, weight: np.ndarray) -> float:
    """Intersection over union of each of their pieces with the piece of ours paired with it, by area."""
    t = table(theirs, ours, weight)
    size_t, size_o = t.sum(1), t.sum(0)
    iou = t / np.maximum(size_t[:, None] + size_o[None, :] - t, 1e-12)
    return float(sum(size_t[i] * iou[i, j] for i, j in best_pairs(iou)) / size_t.sum())


def piece_measures(mesh: uf.Mesh, theirs: np.ndarray, ours: np.ndarray, edges: list) -> dict:
    """How alike two groupings of one mesh's faces into pieces are (see the top of this file)."""
    v = mesh.verts[mesh.faces]
    area = np.maximum(np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1) / 2, 1e-12)
    outline = [theirs[e.f] != theirs[e.g] for e in edges if ours[e.f] != ours[e.g]]
    return {
        "adjusted Rand index": adjusted_rand(theirs, ours),
        "variation of information (bits)": variation_of_information(theirs, ours, area),
        "matched piece overlap": matched_overlap(theirs, ours, area),
        "piece outlines on a designer piece outline %": 100 * float(np.mean(outline))
        if outline
        else math.nan,
    }


# ------------------------------------------------------------------ Pepakura's unfold, read back from its print


def printed_pattern(pdf: Path) -> tuple[np.ndarray, float]:
    """(the whole printed pattern as one picture, mm a pixel) from a PDF made by pepakura-cli.

    Each page is a grid of pictures; the pages are the rows and columns of one large sheet.
    """
    data = pdf.read_bytes()
    objs = {int(n): b for n, b in re.findall(rb"(\d+) 0 obj(.*?)endobj", data, re.S)}

    def stream(n: int) -> bytes:
        return zlib.decompress(objs[n].split(b"stream", 1)[1].lstrip(b"\r\n").rsplit(b"endstream", 1)[0])

    def number(name: bytes, of: bytes) -> int:
        found = re.search(rb"/" + name + rb" (\d+)", of)
        return int(found.group(1)) if found else 0

    sheets = []
    for n in sorted(objs):
        if b"/Type /Page\n" not in objs[n]:
            continue
        names = {k.decode(): int(x) for k, x in re.findall(rb"/(X\d+) (\d+) 0 R", objs[n])}
        text = stream(number(b"Contents", objs[n])).decode("latin-1")
        at = re.search(r"row(\d+) col(\d+)", text)
        tiles = []
        for a, d, e, f, name in re.findall(r"([\d.]+) 0 0 ([\d.]+) ([\d.]+) ([\d.]+) cm\n/(X\d+) Do", text):
            ob = objs[names[name]]
            w, h = number(b"Width", ob), number(b"Height", ob)
            img = np.frombuffer(stream(names[name]), np.uint8).reshape(h, w, 3)
            tiles.append((float(a), float(d), float(e), float(f), img))
        if not tiles:
            continue
        per = tiles[0][4].shape[1] / tiles[0][0]  # pixels a point
        left, top = min(t[2] for t in tiles), max(t[3] + t[1] for t in tiles)
        wide = round((max(t[2] + t[0] for t in tiles) - left) * per)
        high = round((top - min(t[3] for t in tiles)) * per)
        sheet = np.full((high + 2, wide + 2, 3), 255, np.uint8)
        for _, d, e, f, img in tiles:
            x, y = round((e - left) * per), round((top - f - d) * per)
            sheet[y : y + img.shape[0], x : x + img.shape[1]] = img
        row, col = (int(at.group(1)) - 1, int(at.group(2)) - 1) if at else (len(sheets), 0)
        sheets.append((row, col, sheet[:high, :wide], 25.4 / 72 / per))
    high, wide = max(s[2].shape[0] for s in sheets), max(s[2].shape[1] for s in sheets)
    whole = np.full(
        ((max(s[0] for s in sheets) + 1) * high, (max(s[1] for s in sheets) + 1) * wide, 3), 255, np.uint8
    )
    for row, col, sheet, _ in sheets:
        whole[row * high : row * high + sheet.shape[0], col * wide : col * wide + sheet.shape[1]] = sheet
    return whole, sheets[0][3]


def pepakura_folds(stem: Path, mesh: uf.Mesh) -> set | None:
    """The edges Pepakura's default unfold kept as folds, read back from its printed pattern.

    STEM.obj is the mesh as it was given to Pepakura, every face in a colour of its own
    (STEM.png); STEM.pdf is what Pepakura printed. Two faces sharing an edge count as folded
    there when their printed patches touch along it and their centres are as far apart as they
    would be laid flat across the edge. Faces printed under other pieces shift the centres, so the
    answer is approximate. None when the files are not all there or are of another mesh.
    """
    if not all(stem.with_suffix(s).exists() for s in (".obj", ".png", ".pdf")):
        return None
    verts, vt, faces, face_vt = [], [], [], []
    for line in stem.with_suffix(".obj").read_text("utf-8").splitlines():
        s = line.split()
        if s and s[0] == "v":
            verts.append([float(x) for x in s[1:4]])
        elif s and s[0] == "vt":
            vt.append([float(x) for x in s[1:3]])
        elif s and s[0] == "f":
            faces.append([int(x.split("/")[0]) - 1 for x in s[1:]])
            face_vt.append([int(x.split("/")[1]) - 1 for x in s[1:]])
    if not np.array_equal(np.array(faces), mesh.faces):
        return None
    palette = np.asarray(Image.open(stem.with_suffix(".png")).convert("RGB")).astype(np.int64)
    uv = np.array(vt)[np.array(face_vt)].mean(1)
    rgb = palette[
        np.clip(((1 - uv[:, 1]) * palette.shape[0]).astype(int), 0, palette.shape[0] - 1),
        np.clip((uv[:, 0] * palette.shape[1]).astype(int), 0, palette.shape[1] - 1),
    ]
    code = rgb[:, 0] << 16 | rgb[:, 1] << 8 | rgb[:, 2]
    order = np.argsort(code)
    sheet, mm = printed_pattern(stem.with_suffix(".pdf"))
    seen = sheet[..., 0].astype(np.int64) << 16 | sheet[..., 1].astype(np.int64) << 8 | sheet[..., 2]
    at = np.clip(np.searchsorted(code[order], seen), 0, len(code) - 1)
    face = np.where(code[order][at] == seen, order[at], -1)  # which face each pixel shows
    ys, xs = np.nonzero(face >= 0)
    which = face[ys, xs]
    count = np.bincount(which, minlength=len(faces)).astype(float)
    centre = np.stack([np.bincount(which, xs, len(faces)), np.bincount(which, ys, len(faces))], 1)
    centre = centre / np.maximum(count, 1)[:, None] * mm
    touch: dict[tuple[int, int], float] = {}
    for dy, dx in ((0, 1), (0, 2), (0, 3), (1, 0), (2, 0), (3, 0)):
        a, b = face[: face.shape[0] - dy, : face.shape[1] - dx], face[dy:, dx:]
        on = (a >= 0) & (b >= 0) & (a != b)
        pair, n = np.unique(
            np.minimum(a[on], b[on]) * len(faces) + np.maximum(a[on], b[on]), return_counts=True
        )
        for k, c in zip(pair.tolist(), n.tolist(), strict=True):
            touch[divmod(k, len(faces))] = touch.get(divmod(k, len(faces)), 0.0) + c / 3
    v = np.array(verts)
    tri = v[mesh.faces]
    size = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    shown = count > 0.5 * np.median(count[count > 0])
    scale = float(
        np.median(np.sqrt(count[shown] * mm * mm / np.maximum(size[shown], 1e-12)))
    )  # printed mm a unit
    solid = uf.Mesh(v, mesh.faces, mesh.uvs, mesh.mats, mesh.textures, mesh.colors)
    folded = set()
    for e in uf.find_edges(solid)[0]:
        if not count[e.f] or not count[e.g]:
            continue
        p, q = v[e.key[0]], v[e.key[1]]
        along = (q - p) / max(e.length, 1e-12)
        flat = []
        for f, side in ((e.f, 1.0), (e.g, -1.0)):  # both triangles laid flat, the edge along x
            apex = v[[k for k in mesh.faces[f] if k not in e.key][0]] - p
            x = float(apex @ along)
            flat.append(
                np.array([(e.length + x) / 3, side * math.sqrt(max(float(apex @ apex) - x * x, 0.0)) / 3])
            )
        want = float(np.linalg.norm(flat[0] - flat[1])) * scale
        got = float(np.linalg.norm(centre[e.f] - centre[e.g]))
        meet = touch.get((min(e.f, e.g), max(e.f, e.g)), 0.0) * mm
        if abs(got - want) <= 0.1 * want + 0.3 and meet >= 0.3 * e.length * scale:
            folded.add(e.key)
    return folded


def pepakura_stems(root: Path) -> dict[str, Path]:
    """Mesh id -> the files of its Pepakura unfold under ROOT/out/pepakura*/ (those with a printed pattern)."""
    out = {}
    for info in sorted((root / "out").glob("pepakura*/*.json")):
        pdf = info.with_suffix(".pdf")
        if pdf.exists() and b"Haru" in pdf.read_bytes()[:400]:  # as pepakura-cli writes it, not a printer's
            out.setdefault(json.loads(info.read_text("utf-8"))["mesh"], info.with_suffix(""))
    return out


# ------------------------------------------------------------------ the nets


def rank_by_given_scores() -> None:
    """Let unfold() take {"given": score per edge} as a seam model (higher = cut)."""
    if uf.seam_scores.__module__ != uf.__name__:  # done already
        return
    fitted = uf.seam_scores

    def seam_scores(model: dict, feats: np.ndarray, angle_scale: float | None = None) -> np.ndarray:
        if "given" in model:
            return np.asarray(model["given"], float)
        return fitted(model, feats, angle_scale)

    setattr(uf, "seam_scores", seam_scores)  # noqa: B010


STATE: dict = {}
STEERS = {"slit": "slit_penalty", "branch": "branch_penalty", "short": "short_penalty",
          "wait": "mirror_wait", "valley": "valley_bias", "tri": "tri_per_piece"}  # fmt: skip


def spelled(net: str) -> tuple[str, str, bool, dict]:
    """(kind, file, colours from the textures, changed steering) of a net as written in --nets."""
    base, *steers = net.split("@")
    kind, _, path = base.removesuffix("+tex").partition("=")
    given = [t.partition("=") for t in steers]
    kw: dict = {STEERS[k]: float(x) for k, _, x in given if k not in ("fold", "pieces")}
    for k, _, x in given:
        if k == "fold":
            kw["fold_model"] = x  # a file here; make_net() reads the fold model for the mesh from it
        elif k == "pieces":
            kw["pieces"] = x  # the net to have as many pieces as; make_net() sees to it
    return kind, path, base.endswith("+tex"), kw


def start(root: str, nets: list[str]) -> None:
    """Read once, in each worker, what the nets need."""
    rank_by_given_scores()
    STATE.update(root=Path(root), nets=nets, models={}, scores={}, colours={})
    cache = Path(root) / "out" / "research" / "colour_groups.pkl"
    if cache.exists():
        with cache.open("rb") as f:
            STATE["colours"] = pickle.load(f)
    for net in nets:
        kind, path, _, _ = spelled(net)
        if kind == "scores":
            with Path(path).open("rb") as f:
                STATE["scores"][path] = pickle.load(f)
        elif kind == "folds":
            ev.fold_models(Path(path))  # read here so that a missing or stale file stops the run at once
        elif kind == "current":
            ev.fold_models()
        if kind == "pepakura":
            STATE["pepakura"] = pepakura_stems(Path(root))


def seam_model(path: Path) -> dict:
    if path not in STATE["models"]:
        STATE["models"][path] = json.loads(path.read_text("utf-8"))
    return STATE["models"][path]


def matched(make, want: int, tri: float, tries: int = 8):
    """The net make(tri_per_piece) gives with `want` pieces, or the nearest to it found in a few tries."""
    best, seen = None, {}
    lo, hi = 0.0, math.inf  # tri_per_piece known to give too many / too few pieces
    for _ in range(tries):
        if round(tri, 3) in seen:
            break
        net = make(tri)
        got = len(np.unique(net[1]))
        seen[round(tri, 3)] = got
        if best is None or abs(got - want) < abs(best[0] - want):
            best = (got, net)
        if got == want:
            break
        lo, hi = (max(lo, tri), hi) if got > want else (lo, min(hi, tri))
        step = tri * got / want  # pieces go as 1 / tri_per_piece
        tri = step if lo < step < hi else (lo + hi) / 2 if math.isfinite(hi) else tri * 1.15
    assert best is not None
    return best[1]


def make_net(net: str, mesh: uf.Mesh, row: dict, area):
    """(pos, island, folded, edges) of one kind of net of a mesh, or None where that kind has none for it."""
    kind, path, tex, kw = spelled(net)
    if kw.pop("pieces", None):
        now = uf.unfold(mesh, area, uf.MAX_FACES, False, seam_model=ev.held_out_model(row["model_id"]))
        rest = "@".join(t for t in net.split("@") if not t.startswith(("pieces=", "tri=")))
        return matched(
            lambda tri: make_net(f"{rest}@tri={tri}", mesh, row, area),
            len(np.unique(now[1])),
            kw.get("tri_per_piece", uf.TRI_PER_PIECE),
        )
    mesh.colour = None
    if tex:
        fs.paint(mesh, STATE["colours"], row["mesh"])
    if kind == "current":
        model = ev.held_out_model(row["model_id"])
        return uf.unfold(mesh, area, uf.MAX_FACES, False, seam_model=model, **kw)
    if kind == "insample":
        return uf.unfold(mesh, area, uf.MAX_FACES, False, **kw)
    if kind in ("hand", "flat", "long"):
        weights = {"hand": uf.HAND_WEIGHTS, "flat": (1.0, 0.0, 0.0, 0.0), "long": (0.0, 0.0, 0.0, 1.0)}[kind]
        return uf.unfold(mesh, area, uf.MAX_FACES, False, weights=weights, **kw)
    if kind == "random":
        n = len(uf.find_edges(mesh)[0])
        given = np.random.default_rng(zlib.crc32(row["mesh"].encode())).normal(0.0, 2.0, n)
        return uf.unfold(mesh, area, uf.MAX_FACES, False, seam_model={"given": given}, **kw)
    if kind == "model":
        return uf.unfold(mesh, area, uf.MAX_FACES, False, seam_model=seam_model(Path(path)), **kw)
    if kind == "folds":
        model = ev.held_out_model(row["model_id"], Path(path))
        if "fold_model" in kw:
            kw["fold_model"] = ev.held_out_model(row["model_id"], Path(kw["fold_model"]))
        return uf.unfold(mesh, area, uf.MAX_FACES, False, seam_model=model, **kw)
    if kind == "scores":
        given = STATE["scores"][path].get(row["mesh"])
        if given is None or len(given) != len(uf.find_edges(mesh)[0]):
            return None
        return uf.unfold(mesh, area, uf.MAX_FACES, False, seam_model={"given": given}, **kw)
    if kind == "pepakura":
        stem = STATE["pepakura"].get(row["mesh"])
        folds = pepakura_folds(stem, mesh) if stem else None
        if folds is None:
            return None
        kept, mesh.designer_fold = mesh.designer_fold, folds
        try:
            return uf.unfold(mesh, area, 10**9, True)  # Pepakura's folds, flattened by us
        finally:
            mesh.designer_fold = kept
    raise ValueError(f"no such net: {net}")


def one_colour(mesh: uf.Mesh, island: np.ndarray, colour) -> float:
    if colour is None or len(colour) != len(island):
        return math.nan
    return 100 * float(np.mean([len(set(colour[island == p].tolist())) == 1 for p in np.unique(island)]))


def score_mesh(row: dict) -> dict:
    """Every measure of the designer's net and of each kind of net, for one archive mesh."""
    root = STATE["root"]
    m = json.loads((root / "dataset" / "meshes" / f"{row['mesh']}.json").read_text("utf-8"))
    mesh = uf.mesh_from_dataset(m, row.get("scale") or 1.0)
    area = (m["page_size"][0] - 30, m["page_size"][1] - 30)
    colour = STATE["colours"].get(row["mesh"])
    d = uf.unfold(mesh, area, 10**9, True)
    theirs, edges = d[1], d[3]
    keys = {e.key for e in edges}
    their_cuts = keys - mesh.designer_fold
    out = {
        "mesh": row["mesh"],
        "title": row["title"],
        "designer": {**ev.net_metrics(mesh, *d), **ev.designer_rules(mesh, *d)},
    }
    out["designer"]["pieces of one colour, by the texture %"] = one_colour(mesh, theirs, colour)
    for net in STATE["nets"]:
        a = make_net(net, mesh, row, area)
        if a is None:
            continue
        got = {**ev.net_metrics(mesh, *a, tabs=net != "pepakura"), **ev.designer_rules(mesh, *a)}
        mesh.colour = None
        got.update(piece_measures(mesh, theirs, a[1], edges))
        cuts = keys - a[2]
        got["cuts shared with the designer %"] = 100 * len(cuts & their_cuts) / max(len(cuts), 1)
        got["edges cut %"] = 100 * len(cuts) / max(len(keys), 1)
        got["pieces of one colour, by the texture %"] = one_colour(mesh, a[1], colour)
        out[net] = got
    out["designer"]["edges cut %"] = 100 * len(their_cuts) / max(len(keys), 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--nets", default="current,hand,flat,random")
    ap.add_argument("--within", default="")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--name", default="eval_pieces")
    a = ap.parse_args()
    root = a.root.resolve()
    nets = [n for n in a.nets.split(",") if n]
    out = root / "out" / "research"
    out.mkdir(parents=True, exist_ok=True)
    log = out / f"{a.name}.log"

    def say(line: str) -> None:
        print(line, flush=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {line}\n")

    say(f"--- {' '.join(sys.argv[1:])}")
    index = json.loads((root / "dataset" / "index.json").read_text("utf-8"))
    rows = [
        r
        for r in index["meshes"]
        if r["role"] == "model" and r["parts"] > 3 and 150 <= r["triangles"] <= 2000
    ]
    if a.within == "pepakura":
        have = set(pepakura_stems(root))
        rows = [r for r in index["meshes"] if r["mesh"] in have]
    elif a.within:
        with Path(a.within).open("rb") as f:
            have = set(pickle.load(f))
        rows = [r for r in rows if r["mesh"] in have]
    random.Random(a.seed).shuffle(rows)
    rows = rows[: a.n]
    results, began = [], time.time()
    with multiprocessing.Pool(max(1, a.jobs), start, (str(root), nets)) as pool:
        for i, r in enumerate(pool.imap(score_mesh, rows), 1):
            results.append(r)
            if i == 1 or i % 10 == 0 or i == len(rows):
                took = time.time() - began
                say(
                    f"[{i}/{len(rows)}] {r['title']}: {took:.0f} s so far, about {took / i * (len(rows) - i):.0f} s left"
                )
    (out / f"{a.name}.json").write_text(json.dumps(results), "utf-8")

    cols = ["designer", *nets]

    def short(net: str) -> str:  # "folds=out/research/seam_model_refit.json+tex" -> "folds=refit+tex"
        kind, path, tex, _ = spelled(net)
        name = kind + ("=" + Path(path).stem.removeprefix("seam_model_") if path else "")
        return name + ("+tex" if tex else "") + "".join("@" + t for t in net.split("@")[1:])

    width = max(12, *(len(short(c)) + 2 for c in cols))
    say(f"\n{len(results)} models (seed {a.seed})" + (f", within {a.within}" if a.within else ""))
    say(f"{'':46}" + "".join(f"{short(c):>{width}}" for c in cols))

    def line(label: str, key: str, mean: bool) -> None:
        cells = []
        for c in cols:
            vals = [r[c][key] for r in results if c in r and key in r[c]]
            good = [x for x in vals if not math.isnan(x)]
            cells.append(
                f"{(np.mean(good) if mean else np.median(good)):>{width}.2f}" if good else f"{'':>{width}}"
            )
        say(f"{label:46}" + "".join(cells))

    say("the pieces against the designer's (mean over models)")
    for key in PIECE_ROWS:
        line(key, key, True)
    line("cuts shared with the designer %", "cuts shared with the designer %", True)
    line("edges cut %", "edges cut %", True)
    say("the nets (median over models)")
    for key in ROWS:
        line(key, key, False)
    say(f"{'models scored':46}" + "".join(f"{sum(1 for r in results if c in r):>{width}}" for c in cols))


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
