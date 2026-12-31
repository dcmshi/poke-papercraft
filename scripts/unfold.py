"""Rule-based papercraft unfolder: 3D mesh -> flat pieces with glue tabs -> printable pages.

    uv run python -I scripts/unfold.py MODEL.pdo OUT_DIR [--keep-seams] [--height-mm 170]
    uv run python -I scripts/unfold.py MODEL.obj OUT_DIR --height-mm 150 [--texture tex.png]

A .pdo input uses the designer's mesh and scale; by default the seams are chosen again by the rules
here (so the result can be compared with the designer's), --keep-seams keeps the designer's cuts.

How the seams are chosen: every triangle starts as its own piece. Shared edges are visited from
most to least foldable (flat, long, same material first) and the two pieces are joined across the
edge unless the joined piece would overlap itself, outgrow the page, or exceed --max-faces.
Whatever is not joined becomes a cut and gets a glue tab and a matching edge number on both sides.
"""

import argparse
import heapq
import io
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script folder from the path
import assemble  # noqa: E402
import instructions  # noqa: E402
import pdfpage  # noqa: E402
import pdo as pdo_format  # noqa: E402
import viewer  # noqa: E402

PAGES = {"a4": (210.0, 297.0), "letter": (215.9, 279.4)}
SEAM_MODEL = Path(__file__).resolve().parent / "seam_model.json"
HAND_WEIGHTS = (2.6, 1.0, 1.7, 1.1)
FEATURES = ["angle", "angle squared", "valley", "valley angle", "log length", "colour boundary", "horizontal",
            "on mirror plane", "curvature", "shortest edge of its faces", "faces down", "height", "valence",
            "log face area ratio"]  # fmt: skip
# What surrounds the edge. For each end: the other edges meeting there (sharpest, mean, how many
# are sharp) and the one that carries straight on (its angle, how straight, its signed angle);
# "more"/"less" = the larger/smaller of the two ends. Then the other edges of its two faces, its
# rank among all the mesh's edges, the size of the mesh and its own signed angle.
END_FEATURES = ["sharpest neighbour", "mean neighbour angle", "sharp neighbours", "continuation angle",
                "continuation straightness", "continuation signed angle"]  # fmt: skip
FEATURES += [f"{name}, {which} end" for which in ("more", "less") for name in END_FEATURES]
FEATURES += ["sharpest edge of its faces", "mean angle of its faces' edges", "sharpest of its faces",
             "angle rank in the mesh", "log edge count", "signed angle"]  # fmt: skip
ANGLE_FEATURES = [0, 1, 3]  # columns of FEATURES that carry the fold angle
# Share of the logistic fold-angle term left in the ranking (1 = the model's ranking as fitted).
# Lower values moved cuts from sharp edges to flat ones with the 14-measurement model; with the
# neighbourhood measurements they cost six points of the cuts shared with the designers, so off.
ANGLE_SCALE = 1.0
SHORT_EDGE_MM = 10.0  # a tab needs an edge to sit on: two tab heights
# See unfold(). The short-edge penalty takes cuts on short edges from 5.9% to 5.4% (designers 5.0%).
# The slit penalty is kept light: at 0.2 slits fell to 26% of cuts where the designers leave 34%,
# and the pieces that close a hole got harder (largest 12 edges against their 10). At 0.05, on 60
# archive models, slits are 34% and the largest closing piece 11 edges, with the same share of cuts
# shared with the designers. A model cut up where its parts met (Mesh.source) unfolds to larger
# pieces than the designers make for the same species, so its pieces are aimed smaller.
SHORT_PENALTY = 2.0
SLIT_PENALTY = 0.05
CUT_UP_PIECES = (0.8, 0.7)  # for such a model: triangles a piece and largest piece, as shares of the usual
TRI_PER_PIECE = 13.0
MIN_TAB_MM = 1.0  # a tab lower than this is not worth cutting out
MAX_OUTLINE = (
    26  # most outline edges a piece may have to glue to others (the designers' median largest is 26)
)
# Three rules designers state and follow in their own nets (docs/research.md, section 6), tuned on 40
# archive models to land on the designers' figures: a piece is a strip more than a branching blob
# (a join that gives a triangle its third fold waits as if its edge scored this much higher); a
# model with two like halves is cut alike on both; and a piece too small or too narrow to handle
# (under this many mm2, or this many mm across) is joined to a neighbour.
BRANCH_PENALTY = 0.7
MIRROR = True
# How much longer a fold waits when its twin on the other half cannot follow it (see unfold()); 0 =
# it is made all the same. At math.inf, over 777 archive models ranked by a model that never saw
# them, mirror edges cut alike go from 97.6% to 99.2% (designers 98.0%; medians 98.2, 99.4, 98.8)
# with pieces +0.10, plugs -0.02 and the largest plug unchanged, and over 25 game models from 97.1%
# to 98.5%. Off: it was measured while trying another ranking (docs/research.md) and not switched in.
MIRROR_WAIT = math.inf
SMALL_PIECE = (200.0, 8.0)
# A fourth rule, the one designers state most: a piece is one logical part (a head, a limb). Where the
# mesh knows its body parts (Mesh.part: models read from a game), a join across two parts waits as
# if its edge scored this much higher.
PART_PENALTY = 2.0
# Where a limb joins a piece of another part, the limb's name is printed there ("Head goes here"), as
# the designers do: letters this high (mm), no further than this from the seam (mm), and only for a
# seam at least this long (mm).
GOES_HERE = (2.2, 40.0, 15.0)
# The designers' own page settings (read from their Pepakura files, docs/research.md): a 15 mm margin
# on A4 and on Letter alike, and, in the files that hide near-flat folds at all, no fold line where
# the fold is under 5 degrees.
MARGIN_MM = 15.0
HIDE_FOLD_DEG = 5.0
TEXT_RIM_MM = (
    0.3  # the white rim round every word and number written on a piece, so that it shows on any colour
)
BLEED_MM = 1.2  # how far colour runs past a piece's outline on the page
MAX_PLUG = 9  # most edges a piece that closes a hole may have to glue (the designers' mean largest is 9)
MAX_FACES = 40  # most triangles in one piece (the designers' 95th percentile is 36)


@dataclass
class Mesh:
    verts: np.ndarray  # (n, 3)
    faces: np.ndarray  # (m, 3) vertex indices, counter-clockwise seen from outside
    uvs: np.ndarray  # (m, 3, 2) texture coordinates, v pointing down the image
    mats: np.ndarray  # (m,) material index
    textures: list  # per material: PIL image or None
    colors: list  # per material: (r, g, b) 0-255
    designer_fold: set = field(default_factory=set)  # edges (v1, v2) the designer kept as folds
    scale: float = 1.0  # mesh units -> mm
    source: np.ndarray | None = None  # (m,) the triangle each was cut from, where a model was cut up
    colour: np.ndarray | None = None  # (m,) which colour each face mostly is, where that is not its material
    part: np.ndarray | None = None  # (m,) which body part each face belongs to, where that is known
    part_names: list | None = None  # the name of each body part ("Head", "Left arm")
    # (m,) the thin sheet each face is a side of (a leaf, a fin, a feather): 2 * sheet for its front,
    # 2 * sheet + 1 for its back, -1 for none. A sheet is made as one piece, folded over.
    sheet: np.ndarray | None = None
    sheet_root: set = field(default_factory=set)  # edges (v1, v2) of a loose sheet where it meets the body
    # for each of those edges, where its two ends lie on the body: [(face, (three weights of its corners))] * 2
    sheet_seat: dict = field(default_factory=dict)
    # slots to cut where two sheets pass through each other, so that they slide into one another:
    # {front face of a sheet: [(end, end)]}, each end a point in space on that face, in the mesh's units
    sheet_slot: dict = field(default_factory=dict)


def mesh_from_pdo(model) -> Mesh:
    verts, faces, uvs, mats, fold = [], [], [], [], set()
    base = 0
    for o in model["objects"]:
        verts += o["vertices"]
        for f in o["faces"]:
            c = f["verts"]
            for i in range(1, len(c) - 1):  # fan triangulation
                faces.append([c[0]["v"] + base, c[i]["v"] + base, c[i + 1]["v"] + base])
                uvs.append([c[0]["uv"], c[i]["uv"], c[i + 1]["uv"]])
                mats.append(f["mat"])
                if i > 1:  # the diagonal of a polygon the designer left whole
                    fold.add(tuple(sorted((c[0]["v"] + base, c[i]["v"] + base))))
        for e in o["edges"]:
            if e["connected"]:
                fold.add(tuple(sorted((e["v1"] + base, e["v2"] + base))))
        base += len(o["vertices"])
    textures, colors = [], []
    for m in model["materials"]:
        t = m["texture"]
        textures.append(
            Image.frombytes("RGB", (t["width"], t["height"]), t["rgb"]) if t and t["rgb"] else None
        )
        colors.append(tuple(int(max(0.0, min(1.0, c)) * 255) for c in m["color"][:3]))
    mats = [m if m < len(textures) else len(textures) for m in mats]  # 0xFFFFFFFF = no material
    nm = max(mats, default=0) + 1
    textures += [None] * (nm - len(textures))
    colors += [(255, 255, 255)] * (nm - len(colors))
    scale = model["unfold"]["scale"] if model["unfold"] else 1.0
    return Mesh(np.array(verts, float), np.array(faces, int), np.array(uvs, float), np.array(mats, int),
                textures, colors, fold, scale)  # fmt: skip


def mesh_from_obj(path: Path, texture: Path | None) -> Mesh:
    v, vt, faces, uvs = [], [], [], []
    for line in path.read_text("utf-8", errors="replace").splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            v.append([float(x) for x in p[1:4]])
        elif p[0] == "vt":
            vt.append([float(p[1]), 1.0 - float(p[2])])
        elif p[0] == "f":
            c = [x.split("/") for x in p[1:]]
            vi = [int(x[0]) - 1 if int(x[0]) > 0 else len(v) + int(x[0]) for x in c]
            ti = [int(x[1]) - 1 if len(x) > 1 and x[1] else None for x in c]
            for i in range(1, len(c) - 1):
                faces.append([vi[0], vi[i], vi[i + 1]])
                uvs.append([vt[t] if t is not None else [0.0, 0.0] for t in (ti[0], ti[i], ti[i + 1])])
    tex = Image.open(texture).convert("RGB") if texture else None
    return Mesh(np.array(v, float), np.array(faces, int), np.array(uvs, float), np.zeros(len(faces), int),
                [tex], [(235, 235, 235)])  # fmt: skip


# ------------------------------------------------------------------ geometry


def tri_overlap(a: np.ndarray, b: np.ndarray, eps: float) -> bool:
    """True if any triangle of a (na,3,2) overlaps any of b (nb,3,2) by more than eps."""
    if not len(a) or not len(b):
        return False
    amin, amax, bmin, bmax = a.min(1), a.max(1), b.min(1), b.max(1)
    near = (
        (amin[:, None, 0] < bmax[None, :, 0] - eps)
        & (bmin[None, :, 0] < amax[:, None, 0] - eps)
        & (amin[:, None, 1] < bmax[None, :, 1] - eps)
        & (bmin[None, :, 1] < amax[:, None, 1] - eps)
    )
    ia, ib = np.nonzero(near)
    if not len(ia):
        return False
    ta, tb = a[ia], b[ib]
    separated = np.zeros(len(ia), bool)
    for t in (ta, tb):
        for k in range(3):
            d = t[:, (k + 1) % 3] - t[:, k]
            axis = np.stack([-d[:, 1], d[:, 0]], 1)
            axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-12)
            pa = np.einsum("nkj,nj->nk", ta, axis)
            pb = np.einsum("nkj,nj->nk", tb, axis)
            separated |= (pa.max(1) <= pb.min(1) + eps) | (pb.max(1) <= pa.min(1) + eps)
    return bool((~separated).any())


def min_box(pts: np.ndarray):
    """Smallest bounding box over rotations: (width, height, angle)."""
    best = (math.inf, 0.0, 0.0, 0.0)
    for deg in range(0, 90, 5):
        a = math.radians(deg)
        r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        q = pts @ r.T
        w, h = q.max(0) - q.min(0)
        if w * h < best[0]:
            best = (w * h, w, h, a)
    return best[1], best[2], best[3]


def fits(pts: np.ndarray, area) -> bool:
    for deg in range(0, 90, 5):
        a = math.radians(deg)
        q = pts @ np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]).T
        w, h = q.max(0) - q.min(0)
        if (w <= area[0] and h <= area[1]) or (w <= area[1] and h <= area[0]):
            return True
    return False


# ------------------------------------------------------------------ unfolding


@dataclass
class Edge:
    f: int
    kf: int
    g: int
    kg: int
    length: float
    angle: float  # 0 = flat, pi = folded right back
    convex: bool
    consistent: bool  # the two faces wind the same way round
    key: tuple


def find_edges(mesh: Mesh):
    v, f = mesh.verts, mesh.faces
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    users: dict[tuple, list] = {}
    for i, tri in enumerate(f):
        for k in range(3):
            users.setdefault(tuple(sorted((int(tri[k]), int(tri[(k + 1) % 3])))), []).append((i, k))
    inner, other = [], 0
    for key, u in users.items():
        if len(u) != 2:
            other += 1
            continue
        (fa, ka), (fb, kb) = u
        length = float(np.linalg.norm(v[key[0]] - v[key[1]]))
        angle = float(np.arccos(np.clip(n[fa] @ n[fb], -1, 1)))
        opp = v[f[fb, (kb + 2) % 3]]
        convex = bool(n[fa] @ (opp - v[key[0]]) <= 0)
        consistent = f[fa, ka] == f[fb, (kb + 1) % 3]
        inner.append(Edge(fa, ka, fb, kb, length, angle, convex, bool(consistent), key))
    return inner, other


def edge_features(mesh: Mesh, edges: list) -> np.ndarray:
    """One row per edge, columns as FEATURES. Assumes y is up and the model faces along z."""
    v, f = mesh.verts, mesh.faces
    size = max(float(np.ptp(v, axis=0).max()), 1e-9)
    lo, hi = v.min(0), v.max(0)
    mid_x = (lo[0] + hi[0]) / 2
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.maximum(np.linalg.norm(n, axis=1) / 2, 1e-12)
    n /= 2 * area[:, None]
    # angle deficit (curvature) and valence per vertex
    deficit = np.full(len(v), 2 * math.pi)
    valence = np.zeros(len(v))
    for k in range(3):
        p, a, b = v[f[:, k]], v[f[:, (k + 1) % 3]], v[f[:, (k + 2) % 3]]
        u, w = a - p, b - p
        ang = np.arctan2(np.linalg.norm(np.cross(u, w), axis=1), np.einsum("ij,ij->i", u, w))
        np.subtract.at(deficit, f[:, k], ang)
        np.add.at(valence, f[:, k], 1)
    elen = np.stack([np.linalg.norm(v[f[:, (k + 1) % 3]] - v[f[:, k]], axis=1) for k in range(3)], 1)
    mean_len = np.mean([e.length for e in edges])
    colour = mesh.mats if mesh.colour is None else mesh.colour
    rows = []
    for e in edges:
        a, b = v[e.key[0]], v[e.key[1]]
        valley = float(not e.convex and e.angle > math.radians(5))
        t = e.angle / math.pi
        d = b - a
        rows.append([
            t, t * t, valley, valley * t,
            math.log(min(max(e.length / mean_len, 0.05), 20.0)),
            float(colour[e.f] != colour[e.g]),
            1.0 - abs(d[1]) / max(e.length, 1e-12),
            float(abs(a[0] - mid_x) < 0.01 * size and abs(b[0] - mid_x) < 0.01 * size),
            (abs(deficit[e.key[0]]) + abs(deficit[e.key[1]])) / (2 * math.pi),
            float(e.length <= 1.0001 * min(elen[e.f].min(), elen[e.g].min())),
            -(n[e.f, 1] + n[e.g, 1]) / 2,
            ((a[1] + b[1]) / 2 - lo[1]) / max(hi[1] - lo[1], 1e-9),
            (valence[e.key[0]] + valence[e.key[1]]) / 12,
            abs(math.log(area[e.f] / area[e.g])),
        ])  # fmt: skip
    own = np.array(rows, float).reshape(-1, len(FEATURES) - 18)
    return np.hstack([own, edge_context(mesh, edges)]) if len(edges) else np.zeros((0, len(FEATURES)))


def edge_context(mesh: Mesh, edges: list) -> np.ndarray:
    """The 18 neighbourhood columns of FEATURES, one row per edge."""
    v = mesh.verts
    at: dict[int, list[int]] = {}
    of_face: dict[int, list[int]] = {}
    for i, e in enumerate(edges):
        at.setdefault(e.key[0], []).append(i)
        at.setdefault(e.key[1], []).append(i)
        of_face.setdefault(e.f, []).append(i)
        of_face.setdefault(e.g, []).append(i)
    ang = np.array([e.angle for e in edges]) / math.pi
    signed = np.array([(1 if e.convex else -1) * e.angle for e in edges]) / math.pi
    rank = np.argsort(np.argsort(ang)) / max(len(edges) - 1, 1)
    rows = []
    for i, e in enumerate(edges):
        ends = []
        for a, b in ((e.key[0], e.key[1]), (e.key[1], e.key[0])):
            others = [j for j in at[a] if j != i]
            if not others:
                ends.append([0.0] * 6)
                continue
            d = v[a] - v[b]  # the direction that carries on past this end
            d = d / max(float(np.linalg.norm(d)), 1e-12)
            best, straight = others[0], -2.0
            for j in others:
                o = edges[j].key[0] if edges[j].key[1] == a else edges[j].key[1]
                u = v[o] - v[a]
                c = float(u @ d) / max(float(np.linalg.norm(u)), 1e-12)
                if c > straight:
                    best, straight = j, c
            oa = ang[others]
            ends.append(
                [oa.max(), oa.mean(), float((oa > 30 / 180).sum()), ang[best], straight, signed[best]]
            )
        ends = np.array(ends)
        fo = [j for j in of_face[e.f] + of_face[e.g] if j != i]
        fa = ang[fo] if fo else np.zeros(1)
        rows.append(np.concatenate([
            ends.max(0), ends.min(0),
            [fa.max(), fa.mean(), float(ang[i] >= fa.max()), rank[i], math.log(len(edges)), signed[i]],
        ]))  # fmt: skip
    return np.array(rows, float).reshape(-1, 18)


def tree_scores(trees: dict, x: np.ndarray) -> np.ndarray:
    """Sum of the boosted trees' leaf values for each row of x (trees as written by fit_seam_model.py)."""
    out = np.full(len(x), float(trees["baseline"]))
    rows = np.arange(len(x))
    for feat, thr, left, right, value in zip(
        trees["feature"], trees["threshold"], trees["left"], trees["right"], trees["value"], strict=True
    ):
        feat, thr, left, right = np.array(feat), np.array(thr), np.array(left), np.array(right)
        node = np.zeros(len(x), int)
        while True:
            inner = left[node] >= 0
            if not inner.any():
                break
            go_left = x[rows, feat[node]] <= thr[node]
            node = np.where(inner, np.where(go_left, left[node], right[node]), node)
        out += np.array(value)[node]
    return out


def seam_scores(model: dict, feats: np.ndarray, angle_scale: float | None = None) -> np.ndarray:
    """How likely each edge is to be cut (higher = cut), from a seam model and edge_features() rows.

    Boosted trees when the model has them, else its logistic fit. Either way (1 - angle_scale) of
    the logistic fit's fold-angle term is taken off, so that cuts spread over flat and sharp edges
    the way the designers' do (a strict ranking spends nearly all of them on sharp ones).
    """
    x = (feats - np.array(model["mean"])) / np.array(model["std"])
    coef = np.array(model["coef"], float)
    scale = model.get("angle_scale", 1.0) if angle_scale is None else angle_scale
    angle_term = x[:, ANGLE_FEATURES] @ coef[ANGLE_FEATURES]
    base = tree_scores(model["trees"], feats) if model.get("trees") else x @ coef
    return base - (1.0 - scale) * angle_term


def colour_groups(mesh: Mesh, apart: float = 48.0) -> np.ndarray:
    """Which colour each face mostly is, as a group number, read from its texture.

    A game model has a texture per body part, so two materials can be one colour and one material
    two. Each face's colour is sampled at seven points; a face joins the first group within `apart`
    (distance in RGB) of its colour, larger faces choosing first.
    """
    spots = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [3, 3, 0], [3, 0, 3], [0, 3, 3]], float)
    spots /= spots.sum(1, keepdims=True)
    rgb = np.zeros((len(mesh.faces), 3))
    for m in np.unique(mesh.mats):
        sel = mesh.mats == m
        tex = mesh.textures[m] if m < len(mesh.textures) else None
        if tex is None:
            rgb[sel] = mesh.colors[m][:3] if m < len(mesh.colors) and mesh.colors[m] else (200, 200, 200)
            continue
        a = np.asarray(tex.convert("RGB") if isinstance(tex, Image.Image) else tex)[..., :3].astype(float)
        uv = np.einsum("sk,fkc->fsc", spots, mesh.uvs[sel])
        got = a[np.mod((uv[..., 1] * a.shape[0]).astype(int), a.shape[0]),
                np.mod((uv[..., 0] * a.shape[1]).astype(int), a.shape[1])]  # fmt: skip
        rgb[sel] = np.median(got, axis=1)
    v = mesh.verts[mesh.faces]
    size = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
    centres: list[np.ndarray] = []
    out = np.zeros(len(mesh.faces), int)
    for i in np.argsort(-size):
        near = [float(np.linalg.norm(c - rgb[i])) for c in centres]
        if near and min(near) < apart:
            out[i] = int(np.argmin(near))
        else:
            out[i] = len(centres)
            centres.append(rgb[i])
    return out


def mirror_edges(mesh: Mesh, edges) -> dict[tuple, tuple]:
    """Edge -> its twin across the model's middle (x), for the edges that have one."""
    v = mesh.verts
    size = max(float(np.ptp(v, axis=0).max()), 1e-9)
    mid = (v[:, 0].min() + v[:, 0].max()) / 2

    def cell(p):
        return tuple(np.round(p / (size * 4e-3)).astype(int).tolist())

    where: dict[tuple, int] = {}
    for i, p in enumerate(v):
        where.setdefault(cell(p - [mid, 0, 0]), i)
    keys = {e.key for e in edges}
    twin = {}
    for e in edges:
        m = [where.get(cell((v[k] - [mid, 0, 0]) * [-1, 1, 1]), -1) for k in e.key]
        other = (min(m), max(m))
        if min(m) >= 0 and other != e.key and other in keys:
            twin[e.key] = other
    return twin


def unfold(mesh: Mesh, area, max_faces: int, keep_seams: bool, tri_per_piece: float = TRI_PER_PIECE, min_faces: int = 3,
           weights=None, min_fill: float = 0.0, seam_model="auto", angle_scale: float | None = None,
           short_penalty: float | None = None, slit_penalty: float | None = None,
           max_outline: int | None = None, max_plug: int | None = None, branch_penalty: float | None = None,
           mirror: bool | None = None, small: tuple | None = None, part_penalty: float | None = None,
           mirror_wait: float | None = None, valley_bias: float = 0.0,
           fold_model: dict | None = None, graph_model: list | None = None):  # fmt: skip
    """Returns (pos, island, folded, edges): pos (m,3,2) in mm, island id per face, folded edge keys.

    Edges are ranked by how likely a designer would cut them: by scripts/seam_model.json when it
    exists (fitted to the Paperpokes designers' unfolds by fit_seam_model.py), otherwise by weights =
    (fold angle, valley fold, colour boundary, edge length), default HAND_WEIGHTS. Joining stops at about one piece per tri_per_piece triangles (their
    median is 12; see TRI_PER_PIECE), then pieces smaller than min_faces are joined to a neighbour where possible.
    angle_scale overrides the model's own (ANGLE_SCALE when it was fitted).

    Two things a builder dislikes are steered away from: cutting an edge shorter than SHORT_EDGE_MM
    (short_penalty is taken off its score, in full at zero length), and slits inside a piece
    (joining two pieces that touch along n other edges would leave n slits, so that join waits
    as if its edge scored slit_penalty * n higher). A piece's outline is also kept to max_outline
    edges glued to other pieces (0 = no limit): the longer it is, the more has to be lined up and
    glued at once, and how hard a net is to build depends on its pieces, not on its folds.
    Where the mesh knows its body parts (mesh.part), a join across two of them waits as if its edge
    scored part_penalty higher, so that pieces keep to one part where they can.

    Three further steers are off unless asked for (docs/research.md says what each measured).
    mirror_wait (MIRROR_WAIT): where the model has two like halves, a fold whose twin on the other
    half cannot follow it is taken back and waits as if its edge scored that much higher (inf: it
    is never made, so the halves are folded alike or not at all). valley_bias is taken off the
    score of a valley fold, in full from 30 degrees. fold_model is a second seam model that says,
    once the ranking has chosen two pieces to join, which of the edges between them is folded.
    graph_model is a list of graph networks (graph_rank.read()) whose mean score ranks the edges
    in place of the seam model's; graph_rank.STEERS is the steering measured with it.
    """
    v, f = mesh.verts * mesh.scale, mesh.faces
    if mesh.colour is None and not keep_seams and any(t is not None for t in mesh.textures):
        mesh.colour = colour_groups(mesh)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    ab = np.maximum(np.linalg.norm(b - a, axis=1), 1e-9)
    x = np.einsum("ij,ij->i", c - a, b - a) / ab
    y = np.sqrt(np.maximum(np.einsum("ij,ij->i", c - a, c - a) - x * x, 0))
    pos = np.zeros((len(f), 3, 2))
    pos[:, 1, 0] = ab
    pos[:, 2, 0], pos[:, 2, 1] = x, y

    tri_area = 0.5 * ab * y
    edges, _ = find_edges(mesh)
    mean_len = np.mean([e.length for e in edges]) if edges else 1.0
    model = seam_model if isinstance(seam_model, dict) else None
    if seam_model == "auto" and weights is None and SEAM_MODEL.exists():
        model = json.loads(SEAM_MODEL.read_text("utf-8"))
        if len(model["mean"]) != len(FEATURES):  # fitted to another set of measurements: refit it
            model = None
    given = None
    if graph_model and edges and not keep_seams:  # research, off unless asked for (docs/research.md)
        import graph_rank  # here, as it imports this file

        given, model = graph_rank.graph_scores(graph_model, mesh, edges), {"graph": True}
    if model and edges:
        got = given if given is not None else seam_scores(model, edge_features(mesh, edges), angle_scale)
        score = dict(zip((id(e) for e in edges), got, strict=True))

        def rank(e: Edge):
            return score[id(e)]
    else:
        w_angle, w_valley, w_mat, w_len = weights or HAND_WEIGHTS

        def rank(e: Edge):
            return (
                w_angle * min(math.degrees(e.angle) / 90.0, 1.0)
                + (w_valley if not e.convex and e.angle > math.radians(5) else 0.0)
                + (w_mat if mesh.mats[e.f] != mesh.mats[e.g] else 0.0)
                - w_len * math.log(max(e.length / mean_len, 0.05))
            )

    twin: dict[tuple, Edge] = {}
    if (MIRROR if mirror is None else mirror) and not keep_seams and edges:
        by_key = {e.key: e for e in edges}
        pairs = mirror_edges(mesh, edges)
        if len(pairs) > 0.5 * len(edges):  # a model with two like halves: both are cut alike
            twin = {k: by_key[o] for k, o in pairs.items()}
            if model:
                score = {
                    id(e): (score[id(e)] + score[id(twin[e.key])]) / 2 if e.key in twin else score[id(e)]
                    for e in edges
                }
    fold_score: dict[int, float] = {}  # which of the edges between two pieces to fold when they are joined
    if fold_model and edges and not keep_seams:
        got = seam_scores(fold_model, edge_features(mesh, edges), angle_scale)
        fold_score = dict(zip((id(e) for e in edges), got.tolist(), strict=True))
        fold_score = {
            id(e): (fold_score[id(e)] + fold_score[id(twin[e.key])]) / 2
            if e.key in twin
            else fold_score[id(e)]
            for e in edges
        }
    branch_penalty = BRANCH_PENALTY if branch_penalty is None else branch_penalty
    mirror_wait = MIRROR_WAIT if mirror_wait is None else mirror_wait
    folds_of = np.zeros(len(f), int)  # how many of each face's edges are folds so far
    short_penalty = SHORT_PENALTY if short_penalty is None else short_penalty
    slit_penalty = SLIT_PENALTY if slit_penalty is None else slit_penalty
    max_outline = MAX_OUTLINE if max_outline is None else max_outline

    part = None if keep_seams else mesh.part
    part_penalty = (PART_PENALTY if part_penalty is None else part_penalty) if part is not None else 0.0

    def cost(e: Edge):
        c = rank(e) - short_penalty * max(0.0, 1.0 - e.length * mesh.scale / SHORT_EDGE_MM)
        if valley_bias and not e.convex:
            c -= valley_bias * min(e.angle / math.radians(30), 1.0)
        if part_penalty and part is not None and part[e.f] != part[e.g]:
            c += part_penalty
        return c

    touching: dict[int, dict[int, int]] = {i: {} for i in range(len(f))}  # piece -> piece -> shared edges
    for e in edges:
        touching[e.f][e.g] = touching[e.f].get(e.g, 0) + 1
        touching[e.g][e.f] = touching[e.g].get(e.f, 0) + 1

    if keep_seams:
        order = [e for e in edges if e.key in mesh.designer_fold]
        max_faces, area = 10**9, (1e9, 1e9)
    else:
        order = sorted(edges, key=cost)

    island = np.arange(len(f))
    members: dict[int, list[int]] = {i: [i] for i in range(len(f))}
    folded: set[tuple] = set()
    eps = 1e-6 * max(1.0, float(np.ptp(v, axis=0).max()))

    lock: np.ndarray | None = None  # faces of fold-over pieces, which are finished before the rest starts

    def join(e: Edge, limit: int | None = None, capped: bool = False, undo: list | None = None) -> bool:
        ia, ib = int(island[e.f]), int(island[e.g])
        if ia == ib or not e.consistent:
            return False
        if lock is not None and (lock[e.f] or lock[e.g]):
            return False
        fa, ka, fb, kb = e.f, e.kf, e.g, e.kg
        if len(members[ia]) < len(members[ib]):  # move the smaller piece
            ia, ib, fa, ka, fb, kb = ib, ia, fb, kb, fa, ka
        ma, mb = members[ia], members[ib]
        if len(ma) + len(mb) > (limit or max_faces):
            return False
        if max_outline and not keep_seams and (limit is None or capped) and len(ma) + len(mb) > 4:
            outline = sum(touching[ia].values()) + sum(touching[ib].values()) - 2 * touching[ia].get(ib, 0)
            if outline > max_outline:
                return False
        p0, p1 = pos[fa, ka], pos[fa, (ka + 1) % 3]
        q0, q1 = pos[fb, kb], pos[fb, (kb + 1) % 3]  # q0 meets p1, q1 meets p0
        da, db = p0 - p1, q1 - q0
        rot = math.atan2(da[1], da[0]) - math.atan2(db[1], db[0])
        r = np.array([[math.cos(rot), -math.sin(rot)], [math.sin(rot), math.cos(rot)]])
        moved = (pos[mb] - q0) @ r.T + p1
        if not keep_seams:
            if tri_overlap(pos[ma], moved, eps):
                return False
            pts = np.concatenate([pos[ma].reshape(-1, 2), moved.reshape(-1, 2)])
            if not fits(pts, area):
                return False
            if min_fill and len(ma) + len(mb) > 6:  # keep pieces compact: paper used / bounding box
                w, h, _ = min_box(pts)
                if (tri_area[ma].sum() + tri_area[mb].sum()) / max(w * h, 1e-9) < min_fill:
                    return False
        if undo is not None:  # what unjoin() needs to take this join back
            undo.append(
                (e, ia, ib, len(ma), list(mb), pos[mb].copy(), dict(touching[ia]), dict(touching[ib]))
            )
        folds_of[e.f] += 1
        folds_of[e.g] += 1
        pos[mb] = moved
        island[mb] = ia
        ma.extend(mb)
        del members[ib]
        folded.add(e.key)
        for other, n in touching.pop(ib).items():  # ib's neighbours are now ia's
            del touching[other][ib]
            if other != ia:
                touching[ia][other] = touching[ia].get(other, 0) + n
                touching[other][ia] = touching[ia][other]
        return True

    def unjoin(record: tuple) -> None:
        """Take back the join that left this record (the last one made)."""
        e, ia, ib, kept, mb, was, ta, tb = record
        folds_of[e.f] -= 1
        folds_of[e.g] -= 1
        folded.discard(e.key)
        del members[ia][kept:]
        members[ib] = mb
        pos[mb] = was
        island[mb] = ib
        for other, n in tb.items():
            if other != ia:
                if other in ta:
                    touching[other][ia] = ta[other]
                else:
                    del touching[other][ia]
                touching[other][ib] = n
        touching[ia], touching[ib] = ta, tb

    sheet_pieces = 0
    if mesh.sheet is not None and not keep_seams and (mesh.sheet >= 0).any():
        fold_over(mesh, edges, pos, island, folded, folds_of, join)
        lock = mesh.sheet >= 0
        sheet_pieces = len(np.unique(island[lock]))
    if mesh.source is not None and not keep_seams:  # triangles cut from one triangle stay together
        for e in edges:
            if mesh.source[e.f] == mesh.source[e.g]:
                join(e, 10**9)
        whole = len(f) / len(np.unique(mesh.source))  # and sizes are counted in triangles as they were
        tri_per_piece, max_faces = (
            tri_per_piece * whole * CUT_UP_PIECES[0],
            round(max_faces * whole * CUT_UP_PIECES[1]),
        )
    target = 1 if keep_seams else max(1, round(len(f) / tri_per_piece))
    if lock is not None:  # the fold-over pieces are made already: the aim is for the rest
        target = max(1, round(int((~lock).sum()) / tri_per_piece)) + sheet_pieces
    if keep_seams or not slit_penalty:
        for e in order:
            if len(members) <= target:
                break
            join(e)
        if keep_seams and mesh.sheet is not None:  # the folds of a fold-over piece that lie on themselves
            for e in order:
                if e.key not in folded and island[e.f] == island[e.g] and e.consistent:
                    gap = max(np.linalg.norm(pos[e.f, e.kf] - pos[e.g, (e.kg + 1) % 3]),
                              np.linalg.norm(pos[e.f, (e.kf + 1) % 3] - pos[e.g, e.kg]))  # fmt: skip
                    if gap < FOLD_FLAT_MM:
                        folded.add(e.key)
    else:
        heap = [(cost(e), n, e) for n, e in enumerate(order)]  # sorted already, so a valid heap

        def fold_cost(x: Edge) -> float:  # steered as the ranking is: off short edges, away from a third fold
            c = fold_score[id(x)] - short_penalty * max(0.0, 1.0 - x.length * mesh.scale / SHORT_EDGE_MM)
            return c + (branch_penalty if folds_of[x.f] >= 2 or folds_of[x.g] >= 2 else 0.0)

        waited: dict[int, float] = {}  # joins put off because the other half could not follow
        edges_of: dict[int, list[Edge]] = {}
        for e in edges if fold_score else ():
            edges_of.setdefault(e.f, []).append(e)
            edges_of.setdefault(e.g, []).append(e)
        while heap and len(members) > target:
            c, n, e = heapq.heappop(heap)
            ia, ib = int(island[e.f]), int(island[e.g])
            if ia == ib:
                continue
            now = cost(e) + slit_penalty * (touching[ia].get(ib, 1) - 1)
            if folds_of[e.f] >= 2 or folds_of[e.g] >= 2:  # a third fold on a triangle: the piece would branch
                now += branch_penalty
            now += waited.get(n, 0.0)
            if now > c + 1e-9:  # the two pieces have grown together since: this join now leaves slits
                heapq.heappush(heap, (now, n, e))
                continue
            between = [e]
            if fold_score:  # the two pieces are to be joined: fold the edge between them best kept as a fold
                fewer = ia if len(members[ia]) <= len(members[ib]) else ib
                found = {
                    id(x): x
                    for face in members[fewer]
                    for x in edges_of[face]
                    if {int(island[x.f]), int(island[x.g])} == {ia, ib}
                }
                between = sorted(found.values(), key=fold_cost)
            held_back = False
            for x in between:
                other = twin.get(x.key)
                if other is None or not mirror_wait or n in waited:
                    if join(x):
                        if other is not None and len(members) > target:
                            join(other)  # and the same fold on the other half
                        break
                    continue
                # both halves or neither: a fold whose twin cannot follow it is taken back and waits
                record: list = []
                if not join(x, undo=record):
                    continue
                if other.key in folded or len(members) <= target or join(other):
                    break
                unjoin(record[0])
                held_back = True
            else:
                if held_back:
                    waited[n] = mirror_wait
                    if math.isfinite(mirror_wait):
                        heapq.heappush(heap, (now + mirror_wait, n, e))
    if not keep_seams and min_faces > 1:
        by_face: dict[int, list[Edge]] = {}
        for e in order:  # already sorted, so each face's list is cheapest first
            by_face.setdefault(e.f, []).append(e)
            by_face.setdefault(e.g, []).append(e)
        changed = True
        while changed:
            changed = False
            for isl in [i for i, m in members.items() if len(m) < min_faces]:
                if isl not in members:
                    continue
                cands = sorted(
                    {id(e): e for face in members[isl] for e in by_face.get(face, [])}.values(), key=cost
                )
                if any(
                    join(e, max_faces + 2 * min_faces) for e in cands
                ):  # a scrap may push a piece just over
                    changed = True
    min_area, min_width = SMALL_PIECE if small is None else small
    if not keep_seams and (min_area or min_width):  # too small or too narrow to handle: on to a neighbour
        by_face = {}
        for e in order:
            by_face.setdefault(e.f, []).append(e)
            by_face.setdefault(e.g, []).append(e)
        for isl in list(members):
            if isl not in members or len(members) <= 1:
                continue
            m = members[isl]
            w, h, _ = min_box(pos[m].reshape(-1, 2))
            if tri_area[m].sum() >= min_area and min(w, h) >= min_width:
                continue
            cands = sorted({id(e): e for face in m for e in by_face.get(face, [])}.values(), key=cost)
            any(join(e, max_faces + 2 * max(min_faces, 3), capped=True) for e in cands)
    if not keep_seams:
        split_closing_pieces(mesh, island, folded, edges, MAX_PLUG if max_plug is None else max_plug)
    return pos, island, folded, edges


FOLD_OVER_COLOUR = (20, 110, 220)  # the line a sheet is folded over along, and the words on it
FOLD_OVER_TEXT = ("fold over, glue back to back", "fold over + glue", "fold over")  # the longest that fits
# the same on a curved sheet (fold_over_kinds: "darts"), whose two sides are cut differently
FOLD_DARTS_TEXT = ("close the darts, glue back to back", "close darts + glue", "fold over")
FOLD_MIRROR_MM = (
    1.5  # a rim edge and its other copy mirrored in the fold: this close, the halves are mirror images
)
FOLD_STRAIGHT_DEG = 3.0  # rim edges that carry on within this many degrees are one straight fold line
FOLD_FLAT_MM = 0.05  # two copies of an edge this close on the sheet are one line: nothing to cut


def sheet_edges(mesh: Mesh, edges: list) -> dict[int, tuple[list, list]]:
    """Per thin sheet (Mesh.sheet): (the edges inside its front or its back, the rim edges between the two)."""
    out: dict[int, tuple[list, list]] = {}
    if mesh.sheet is None:
        return out
    for e in edges:
        a, b = int(mesh.sheet[e.f]), int(mesh.sheet[e.g])
        if a >= 0 and b >= 0 and a // 2 == b // 2:
            out.setdefault(a // 2, ([], []))[0 if a == b else 1].append(e)
    return out


def rim_edges(mesh: Mesh, island, folded, edges: list) -> set[tuple]:
    """The edges round a fold-over piece that are not the fold: the outline of its front lying on the
    outline of its back. They are cut, but glued face to face and not edge to edge: no tab, no number."""
    return {
        e.key
        for _, rim in sheet_edges(mesh, edges).values()
        for e in rim
        if e.key not in folded and island[e.f] == island[e.g]
    }


def fold_lines(mesh: Mesh, folded, edges: list) -> list:
    """The folds a sheet is folded over along: folded edges between its front and its back."""
    return [e for _, rim in sheet_edges(mesh, edges).values() for e in rim if e.key in folded]


def fold_over_kinds(mesh: Mesh, pos, island, folded, edges: list) -> dict[int, str]:
    """What each fold-over piece is, from the net: {piece: "halves", "darts" or "sides"}.

    "halves": a flat sheet (a feather, a fin, a fan of feathers), its back the mirror image of its
    front across the fold: every cut edge of its rim lies, mirrored in the fold line, within
    FOLD_MIRROR_MM of its other copy, and neither side is cut inside. "darts": a curved sheet, each
    side cut to its own shape with cuts inside it that are closed first. "sides": the two sides
    differ in outline but have nothing to close first. A sheet in several pieces is judged piece
    by piece, by the edges that lie wholly in each."""
    out: dict[int, str] = {}
    longest: dict[int, Edge] = {}
    side = mesh.sheet if mesh.sheet is not None else np.zeros(0, int)
    for e in fold_lines(mesh, folded, edges):
        isl = int(island[e.f])
        if isl not in longest or e.length > longest[isl].length:
            longest[isl] = e
    for inner, rim in sheet_edges(mesh, edges).values():
        for isl in {int(island[e.f]) for e in rim if e.key in folded} & set(longest):
            e = longest[isl]
            a, b = pos[e.f, e.kf], pos[e.f, (e.kf + 1) % 3]
            d = (b - a) / max(float(np.linalg.norm(b - a)), 1e-12)

            def mirrored(p, a=a, d=d):
                return a + 2 * ((p - a) @ d)[:, None] * d - (p - a)

            kind = out.get(isl, "halves")
            for x in inner + rim:
                if x.key in folded:
                    continue
                mine = (int(island[x.f]) == isl) + (int(island[x.g]) == isl)
                if mine == 2 and side[x.f] == side[x.g]:  # a cut inside one side, glued to itself
                    kind = "darts"
                elif mine == 2:
                    p = mirrored(pos[x.f, [x.kf, (x.kf + 1) % 3]])
                    q = pos[x.g, [x.kg, (x.kg + 1) % 3]]
                    apart = min(
                        np.linalg.norm(p - q, axis=1).max(), np.linalg.norm(p - q[::-1], axis=1).max()
                    )
                    if apart > FOLD_MIRROR_MM and kind == "halves":
                        kind = "sides"
            out[isl] = kind
    return out


def fold_over(mesh: Mesh, edges: list, pos, island, folded: set, folds_of, join) -> None:
    """Make each thin sheet one piece: its front and its back side by side, mirrored across a fold.

    The front is laid flat (flattest folds first), then the back; the two are then joined across the
    rim edge that is part of the longest straight stretch of rim, the next longest if that would lay
    the back over the front, and never (while another will do) where a loose sheet meets the body.
    Folded right over along that line, the back lies on the back of the front. A side too creased
    to lie flat in one stays in several parts, each folded over with what lies behind it where the
    two share an edge. Edges that come to lie on themselves on the page are folds as well.
    """
    v = mesh.verts
    for inner, rim in sheet_edges(mesh, edges).values():
        for e in sorted(inner, key=lambda e: e.angle):
            join(e, 10**9)
        at: dict[int, list] = {}
        for e in rim:
            for k in e.key:
                at.setdefault(k, []).append(e)

        def stretch(e, at=at):
            total = e.length
            for end, start in ((e.key[1], e.key[0]), (e.key[0], e.key[1])):
                last, seen = (start, end), {e.key}
                while True:
                    d = v[last[1]] - v[last[0]]
                    nxt = None
                    for o in at[last[1]]:
                        far = o.key[0] if o.key[1] == last[1] else o.key[1]
                        u = v[far] - v[last[1]]
                        cos = float(d @ u) / max(float(np.linalg.norm(d) * np.linalg.norm(u)), 1e-18)
                        if o.key not in seen and cos > math.cos(math.radians(FOLD_STRAIGHT_DEG)):
                            nxt = o
                            last = (last[1], far)
                            break
                    if nxt is None:
                        break
                    seen.add(nxt.key)
                    total += nxt.length
            return total

        done: set[int] = set()  # faces of a front part and a back part already folded together
        order = sorted(rim, key=lambda e: (e.key in mesh.sheet_root, -stretch(e), -e.length))
        for e in order:
            if e.f in done or e.g in done:
                continue
            if join(e, 10**9):
                done.update(np.nonzero(island == island[e.f])[0].tolist())
        for e in inner + rim:
            if e.key in folded or island[e.f] != island[e.g] or not e.consistent:
                continue
            p0, p1 = pos[e.f, e.kf], pos[e.f, (e.kf + 1) % 3]
            q0, q1 = pos[e.g, e.kg], pos[e.g, (e.kg + 1) % 3]
            if max(np.linalg.norm(p0 - q1), np.linalg.norm(p1 - q0)) < FOLD_FLAT_MM:
                folded.add(e.key)
                folds_of[e.f] += 1
                folds_of[e.g] += 1


def split_closing_pieces(mesh: Mesh, island: np.ndarray, folded: set, edges: list, most: int, tries: int = 8):
    """Cut the largest piece that has to close a hole in two, while it has more than `most` edges to glue.

    The last piece into a hole is glued along its whole outline with nothing left open to reach
    through, so a long outline there is the hardest step of a build. Cutting one fold of such a
    piece (the one that shares its outline most evenly) makes two shorter closings of it. The
    pieces stay as they are on the page; island and folded are changed in place.
    """
    import assemble

    def closing():
        ids = {p: i for i, p in enumerate(np.unique(island).tolist())}
        net = {
            "faces": mesh.faces,
            "piece": [ids[int(p)] for p in island],
            "verts3d_mm": mesh.verts * mesh.scale,
            "edges": [
                {"folded": e.key in folded, "f": e.f, "g": e.g, "length_mm": e.length * mesh.scale}
                for e in edges
            ],
        }
        if mesh.sheet is not None:
            net["sheet"] = mesh.sheet
        back = {i: p for p, i in ids.items()}
        return [(k, back[p]) for p, k in assemble.build_order(net)["plug pieces"]]

    for _ in range(tries if most else 0):
        plugs = closing()
        if not plugs or max(plugs)[0] <= most:
            return
        worst, p = max(plugs)
        faces = np.nonzero(island == p)[0].tolist()
        inner = [e for e in edges if e.key in folded and island[e.f] == p and island[e.g] == p]
        outline: dict[int, int] = {}
        for e in edges:
            if island[e.f] != island[e.g]:
                for f in (e.f, e.g):
                    if island[f] == p:
                        outline[f] = outline.get(f, 0) + 1
        joined: dict[int, list[int]] = {}
        for e in inner:
            joined.setdefault(e.f, []).append(e.g)
            joined.setdefault(e.g, []).append(e.f)
        best = None
        for e in inner:
            if mesh.source is not None and mesh.source[e.f] == mesh.source[e.g]:
                continue  # two parts of one triangle of the model stay together
            side, todo = {e.g}, [e.g]  # the faces behind e.g once e is cut
            while todo:
                x = todo.pop()
                for y in joined[x]:
                    if y not in side and not (x == e.g and y == e.f):
                        side.add(y)
                        todo.append(y)
            if min(len(side), len(faces) - len(side)) < 3:
                continue
            share = sum(outline.get(f, 0) for f in side)
            even = min(share, sum(outline.values()) - share)
            if best is None or even > best[0]:
                best = (even, e, side)
        if best is None:
            return
        _, e, side = best
        if p in side:  # the piece keeps its name; the other part gets one of its own faces'
            side = set(faces) - side
        was = island.copy()
        folded.discard(e.key)
        island[list(side)] = min(side)
        after = closing()
        if not after or max(after)[0] >= worst:  # no easier: put it back and stop
            island[:] = was
            folded.add(e.key)
            return


def mesh_from_dataset(m: dict, scale: float) -> Mesh:
    """Mesh from a dataset/meshes/*.json file (no textures): used to score seams against the designer's."""
    m_all = m.get("materials", [])
    verts, faces, uvs, mats, fold = [], [], [], [], set()
    base = 0
    for o in m["objects"]:
        verts += o["vertices"]
        for face in o["faces"]:
            c, uv = face["v"], face["uv"]
            for i in range(1, len(c) - 1):
                faces.append([c[0] + base, c[i] + base, c[i + 1] + base])
                uvs.append([uv[0], uv[i], uv[i + 1]])
                mats.append(face["mat"])
                if i > 1:
                    fold.add(tuple(sorted((c[0] + base, c[i] + base))))
        for e in o["edges"]:
            if e[4] == "fold":
                fold.add(tuple(sorted((e[0] + base, e[1] + base))))
        base += len(o["vertices"])
    mats = [m if m < len(m_all) else len(m_all) for m in mats]  # 0xFFFFFFFF = no material
    nm = max(mats, default=0) + 1
    return Mesh(np.array(verts, float).reshape(-1, 3), np.array(faces, int).reshape(-1, 3),
                np.array(uvs, float).reshape(-1, 3, 2), np.array(mats, int), [None] * nm,
                [(235, 235, 235)] * nm, fold, scale)  # fmt: skip


def make_flaps(mesh: Mesh, pos, island, folded, edges, width: float):
    """One glue tab per cut edge. Returns [{id, face, k, poly (4,2), mate (face, k)}]."""
    flaps = []
    extra: dict[int, list] = {}  # tab triangles already placed, per island
    faces_of: dict[int, list[int]] = {}
    for i, isl in enumerate(island):
        faces_of.setdefault(int(isl), []).append(i)
    eps = 1e-6

    def corner_angle(face, k):
        p, a, b = pos[face, k], pos[face, (k + 1) % 3], pos[face, (k + 2) % 3]
        u, w = a - p, b - p
        return math.atan2(abs(u[0] * w[1] - u[1] * w[0]), float(u @ w))

    def wedge(face, k, mate, km):
        """(end, angle) when this edge and its mate meet at a point on the page (a slit in one piece)."""
        p0, p1 = pos[face, k], pos[face, (k + 1) % 3]
        q0, q1 = pos[mate, km], pos[mate, (km + 1) % 3]  # glued: p0 on q1, p1 on q0
        for end, s, a, b, q in ((0, p0, p1, q0, q1), (1, p1, p0, q1, q0)):
            if np.linalg.norm(s - q) < 1e-4:
                u, w = a - s, b - s
                return end, math.atan2(abs(u[0] * w[1] - u[1] * w[0]), float(u @ w))
        return None

    def build(face, k, mate, km, h, cap=45.0, slit=None):
        p0, p1, opp = pos[face, k], pos[face, (k + 1) % 3], pos[face, (k + 2) % 3]
        d = p1 - p0
        length = float(np.linalg.norm(d))
        if length < 1e-6:
            return None
        d = d / length
        nrm = np.array([d[1], -d[0]])
        if nrm @ (opp - p0) > 0:
            nrm = -nrm
        # the tab hides under the mating face, so it may not be wider than that face's corners
        a0 = min(math.radians(cap), 0.9 * corner_angle(mate, (km + 1) % 3))
        a1 = min(math.radians(cap), 0.9 * corner_angle(mate, km))
        if slit:  # stay inside the slit: no wider at its closed end than the slit itself
            end, angle = slit
            a0, a1 = (min(a0, angle), a1) if end == 0 else (a0, min(a1, angle))
        cot = 1 / math.tan(max(a0, 0.05)) + 1 / math.tan(max(a1, 0.05))
        h = min(h, 0.98 * length / cot)
        t0 = p0 + d * (h / math.tan(max(a0, 0.05))) + nrm * h
        t1 = p1 - d * (h / math.tan(max(a1, 0.05))) + nrm * h
        return np.array([p0, p1, t1, t0])

    n = 0
    rim = rim_edges(mesh, island, folded, edges)
    for e in edges:
        if e.key in folded or e.key in rim:  # the rim of a fold-over piece is glued face to face
            continue
        n += 1
        placed = False
        # full tab first, then smaller and more tapered ones that keep clear of the neighbouring faces
        for h, cap in (
            (width, 45.0),
            (width, 25.0),
            (width * 0.6, 45.0),
            (width * 0.6, 20.0),
            (width * 0.35, 15.0),
        ):
            for face, k, mate, km in ((e.f, e.kf, e.g, e.kg), (e.g, e.kg, e.f, e.kf)):
                poly = build(face, k, mate, km, h, cap)
                if poly is None:
                    continue
                tris = np.array([[poly[0], poly[1], poly[2]], [poly[0], poly[2], poly[3]]])
                isl = int(island[face])
                others = [x for x in faces_of[isl] if x != face]
                if tri_overlap(tris, pos[others], eps):
                    continue
                if extra.get(isl) and tri_overlap(tris, np.array(extra[isl]), eps):
                    continue
                extra.setdefault(isl, []).extend(tris)
                flaps.append({"id": n, "face": face, "k": k, "poly": poly, "mate": (mate, km)})
                placed = True
                break
            if placed:
                break
        if not placed and island[e.f] == island[e.g]:
            # a slit inside one piece: a tab tapered to the slit's own angle, slim but better than none
            for share in (0.9, 0.6, 0.35):
                for face, k, mate, km in ((e.f, e.kf, e.g, e.kg), (e.g, e.kg, e.f, e.kf)):
                    found = wedge(face, k, mate, km)
                    if not found:
                        continue
                    poly = build(face, k, mate, km, width, 45.0, (found[0], share * found[1]))
                    if poly is None:
                        continue
                    d = poly[1] - poly[0]
                    t = poly[3] - poly[0]
                    if abs(float(d[0] * t[1] - d[1] * t[0])) / float(np.linalg.norm(d)) < MIN_TAB_MM:
                        continue
                    tris = np.array([[poly[0], poly[1], poly[2]], [poly[0], poly[2], poly[3]]])
                    isl = int(island[face])
                    others = [x for x in faces_of[isl] if x != face]
                    if tri_overlap(tris, pos[others], eps) or (
                        extra.get(isl) and tri_overlap(tris, np.array(extra[isl]), eps)
                    ):
                        continue
                    extra.setdefault(isl, []).extend(tris)
                    flaps.append({"id": n, "face": face, "k": k, "poly": poly, "mate": (mate, km)})
                    placed = True
                    break
                if placed:
                    break
        if not placed:  # no room on either side: a loose strip, printed apart, is glued behind both edges
            flaps.append({"id": n, "face": e.f, "k": e.kf, "poly": None, "mate": (e.g, e.kg)})
    for e in edges:  # where a loose sheet meets the body: a tab on its front and one on its back, folded out
        if e.key not in rim or e.key not in mesh.sheet_root:
            continue
        n += 1
        for face, k, mate, km in ((e.f, e.kf, e.g, e.kg), (e.g, e.kg, e.f, e.kf)):
            for h, cap in ((width, 45.0), (width, 25.0), (width * 0.6, 45.0), (width * 0.6, 20.0)):
                poly = build(face, k, mate, km, h, cap)
                if poly is None:
                    continue
                tris = np.array([[poly[0], poly[1], poly[2]], [poly[0], poly[2], poly[3]]])
                isl = int(island[face])
                if tri_overlap(tris, pos[[x for x in faces_of[isl] if x != face]], eps) or (
                    extra.get(isl) and tri_overlap(tris, np.array(extra[isl]), eps)
                ):
                    continue
                extra.setdefault(isl, []).extend(tris)
                flaps.append(
                    {"id": n, "face": face, "k": k, "poly": poly, "mate": None, "root": True, "other": mate}
                )
                break
    return flaps


def loose_strips(pos, flaps, width: float) -> dict[int, np.ndarray]:
    """{-tab id: rectangle (4,2)} for every cut that got no tab: as long as the edge, folded along its middle."""
    out = {}
    for fl in flaps:
        if fl["poly"] is None:
            f, k = fl["face"], fl["k"]
            length = max(float(np.linalg.norm(pos[f, (k + 1) % 3] - pos[f, k])), 6.0)
            h = 2 * min(width, 4.0)
            out[-fl["id"]] = np.array([[0, 0], [length, 0], [length, h], [0, h]], float)
    return out


# ------------------------------------------------------------------ layout and drawing


def layout(pos, island, flaps, page, margin: float, gap: float = 3.0, loose: dict | None = None):
    """Place each piece (and each loose strip, keyed by its negative id) on a page.

    Returns ({island: (R, t, page index)}, page count).
    """
    pts: dict[int, list] = {k: [v] for k, v in (loose or {}).items()}
    for i, isl in enumerate(island):
        pts.setdefault(int(isl), []).append(pos[i])
    for fl in flaps:
        if fl["poly"] is not None:
            pts[int(island[fl["face"]])].append(fl["poly"])
    area = (page[0] - 2 * margin, page[1] - 2 * margin)
    boxes = []
    for isl, chunks in pts.items():
        p = np.concatenate([np.asarray(c).reshape(-1, 2) for c in chunks])
        w, h, ang = min_box(p)
        ways = []  # as it lies in its smallest box, and turned a quarter
        for turn in (0.0, math.pi / 2):
            r = np.array(
                [[math.cos(ang + turn), -math.sin(ang + turn)], [math.sin(ang + turn), math.cos(ang + turn)]]
            )
            q = p @ r.T
            ways.append((r, q.min(0), float(np.ptp(q[:, 0])), float(np.ptp(q[:, 1]))))
        boxes.append((isl, ways))
    boxes.sort(key=lambda b: -max(b[1][0][2], b[1][0][3]))  # the longest first
    # each page is a list of free rectangles (x, y, w, h); a piece goes where it leaves the narrowest strip
    place, free = {}, []
    for isl, ways in boxes:
        best = None
        for page_i in range(len(free) + 1):
            if page_i == len(free):
                if best is not None:
                    break
                free.append([(0.0, 0.0, area[0], area[1])])
            for x, y, fw, fh in free[page_i]:
                for r, lo, w, h in ways:
                    if w <= fw + 1e-9 and h <= fh + 1e-9:
                        waste = min(fw - w, fh - h)
                        if best is None or (page_i, waste) < best[:2]:
                            best = (page_i, waste, x, y, w, h, r, lo)
        if best is None:  # larger than a page: on a page of its own, as it lies
            r, lo, w, h = ways[0]
            free.append([])
            best = (len(free) - 1, 0.0, 0.0, 0.0, w, h, r, lo)
        page_i, _, x, y, w, h, r, lo = best
        place[isl] = (r, np.array([margin + x, margin + y]) - lo, page_i)
        bw, bh = w + gap, h + gap  # the room it takes, with the gap to its right and below
        rest = []
        for fx, fy, fw, fh in free[page_i]:
            if x >= fx + fw or x + bw <= fx or y >= fy + fh or y + bh <= fy:
                rest.append((fx, fy, fw, fh))
                continue
            if x > fx:
                rest.append((fx, fy, x - fx, fh))
            if x + bw < fx + fw:
                rest.append((x + bw, fy, fx + fw - x - bw, fh))
            if y > fy:
                rest.append((fx, fy, fw, y - fy))
            if y + bh < fy + fh:
                rest.append((fx, y + bh, fw, fy + fh - y - bh))
        rest = list(dict.fromkeys(rest))
        free[page_i] = [
            a for a in rest
            if a[2] > 1 and a[3] > 1 and not any(
                b is not a and b[0] <= a[0] and b[1] <= a[1] and b[0] + b[2] >= a[0] + a[2] and b[1] + b[3] >= a[1] + a[3]
                for b in rest
            )
        ]  # fmt: skip
    pages = len(free)
    return place, pages


def fill_triangle(img: np.ndarray, p: np.ndarray, tex: np.ndarray | None, t: np.ndarray, color):
    x0, y0 = np.floor(p.min(0)).astype(int) - 1
    x1, y1 = np.ceil(p.max(0)).astype(int) + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, img.shape[1] - 1), min(y1, img.shape[0] - 1)
    if x1 < x0 or y1 < y0:
        return
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
    d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
    if abs(d) < 1e-9:
        return
    l0 = ((p[1, 1] - p[2, 1]) * (xs - p[2, 0]) + (p[2, 0] - p[1, 0]) * (ys - p[2, 1])) / d
    l1 = ((p[2, 1] - p[0, 1]) * (xs - p[2, 0]) + (p[0, 0] - p[2, 0]) * (ys - p[2, 1])) / d
    l2 = 1 - l0 - l1
    tol = 0.75 / max(math.sqrt(abs(d)), 1.0)  # bleed about a pixel so neighbours leave no gap
    inside = (l0 >= -tol) & (l1 >= -tol) & (l2 >= -tol)
    if not inside.any():
        return
    view = img[y0 : y1 + 1, x0 : x1 + 1]
    if tex is None:
        view[inside] = color
        return
    uv = l0[inside, None] * t[0] + l1[inside, None] * t[1] + l2[inside, None] * t[2]
    tx = np.mod(np.floor(uv[:, 0]).astype(int), tex.shape[1])
    ty = np.mod(np.floor(uv[:, 1]).astype(int), tex.shape[0])
    view[inside] = tex[ty, tx]


def dashed(draw, a, b, pattern, width, fill=(0, 0, 0)):
    """A dashed line on an ImageDraw or a pdfpage.Pen: one stroke with a dash pattern on a vector page."""
    length = math.dist(a, b)
    if length < 1e-6:
        return
    if isinstance(draw, pdfpage.Pen):
        draw.dash(a, b, pattern, width, fill)
        draw = draw.d
        if draw is None:
            return
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    s, i = 0.0, 0
    while s < length:
        e = min(s + pattern[i % len(pattern)], length)
        if i % 2 == 0:
            draw.line(
                [(a[0] + ux * s, a[1] + uy * s), (a[0] + ux * e, a[1] + uy * e)], fill=fill, width=width
            )
        s, i = e, i + 1


def render(
    mesh: Mesh,
    pos,
    island,
    folded,
    edges,
    flaps,
    place,
    pages,
    page,
    dpi: int,
    lines=True,
    labels: dict | None = None,
    loose: dict | None = None,
    names: dict | None = None,
    marks: list | None = None,
    hide_fold_deg: float | None = None,
    seats: list | None = None,
    written: list | None = None,
    doc: pdfpage.Document | None = None,
    raster: bool = True,
):
    """Page images. labels = {island id: build step}, drawn as a circled number on each piece;
    names = {island id: body part}, written under the number as the designers name their pieces;
    marks = limb_joins(): "Head goes here" where a limb joins a piece. A fold flatter than
    hide_fold_deg (HIDE_FOLD_DEG) gets no line. seats, a list, is given write_seats()'s rows: how
    the number of each line a thin sheet is glued along was written; written, a list, is given
    write_marks()'s rows: the "goes here" marks that had room.

    doc: the pages are also added to this PDF as vectors (textured triangles under real lines and
    text), laid out exactly as the pictures; with raster=False only that is done and no picture is
    made (the list returned is empty). dpi is then only the unit the page is laid out in."""
    hide = math.radians(HIDE_FOLD_DEG if hide_fold_deg is None else hide_fold_deg)
    k = dpi / 25.4
    w_px, h_px = round(page[0] * k), round(page[1] * k)

    def to_px(isl, pts):
        r, t, _ = place[isl]
        q = (np.asarray(pts) @ r.T + t) * k
        q[..., 1] = h_px - q[..., 1]  # y up on paper, so pieces are not mirrored
        return q

    imgs = [np.full((h_px, w_px, 3), 255, np.uint8) for _ in range(pages if raster else 0)]
    # the pixels that were coloured, exactly: one counted as coloured that was not would run white outwards
    inked = [np.zeros((h_px, w_px), np.uint8) for _ in imgs]
    texs = [np.asarray(t) if t is not None else None for t in mesh.textures]
    for i in range(len(mesh.faces) if raster else 0):
        isl = int(island[i])
        tex = texs[mesh.mats[i]] if mesh.mats[i] < len(texs) else None
        t = mesh.uvs[i] * (tex.shape[1], tex.shape[0]) if tex is not None else mesh.uvs[i]
        fill_triangle(imgs[place[isl][2]], to_px(isl, pos[i]), tex, t, mesh.colors[mesh.mats[i]])
        fill_triangle(inked[place[isl][2]], to_px(isl, pos[i]), None, t, 255)

    # colour runs a little past every outline, so a cut that wanders shows colour and not white paper
    for a, ink in zip(imgs, inked, strict=True):
        done = ink > 0
        for _ in range(round(BLEED_MM * k)):
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                take = np.roll(done, (dy, dx), (0, 1)) & ~done
                a[take] = np.roll(a, (dy, dx), (0, 1))[take]
                done |= take

    out = [Image.fromarray(a) for a in imgs]
    sheets = [doc.canvas() for _ in range(pages)] if doc is not None else [None] * pages
    if doc is not None:  # the same triangles as vectors: each texture once, shown through each triangle
        pics = [doc.image(t) if t is not None else None for t in mesh.textures]
        for i, tri in enumerate(mesh.faces):
            isl = int(island[i])
            pic = pics[mesh.mats[i]] if mesh.mats[i] < len(pics) else None
            t = mesh.uvs[i] * (pic.width, pic.height) if pic is not None else mesh.uvs[i]
            edge = [tuple(sorted((int(tri[j]), int(tri[(j + 1) % 3])))) not in folded for j in range(3)]
            sheets[place[isl][2]].triangle(
                to_px(isl, pos[i]), pic, t, mesh.colors[mesh.mats[i]], edge, BLEED_MM
            )
    # what draws the lines and words: on the picture, on the vector page, or on both
    draws = [pdfpage.Pen(out[n] if raster else None, sheets[n]) for n in range(pages)]
    font = ImageFont.load_default(size=max(8, round(1.9 * k)))
    halo = max(1, round(TEXT_RIM_MM * k))
    lw = max(1, round(0.18 * k))
    edge_of = {e.key: e for e in edges}
    over = {e.key for e in fold_lines(mesh, folded, edges)}
    drawn: dict[int, list] = {}  # per piece: the fold lines drawn on it, which words keep off
    for i, tri in enumerate(mesh.faces):
        isl = int(island[i])
        d = draws[place[isl][2]]
        p = to_px(isl, pos[i])
        for j in range(3):
            key = tuple(sorted((int(tri[j]), int(tri[(j + 1) % 3]))))
            a, b = tuple(p[j]), tuple(p[(j + 1) % 3])
            if key not in folded:
                d.line([a, b], fill=(0, 0, 0), width=lw)
            elif key in over:  # where a sheet is folded over: drawn on every kind of page, in its own colour
                if edge_of[key].f == i:
                    dashed(d, a, b, (3.5 * k, 1.0 * k), max(2, round(0.45 * k)), FOLD_OVER_COLOUR)
                    drawn.setdefault(isl, []).append((a, b))
            elif lines and edge_of[key].f == i and edge_of[key].angle >= hide:
                pat = (2.0 * k, 1.0 * k) if edge_of[key].convex else (2.5 * k, 0.8 * k, 0.5 * k, 0.8 * k)
                dashed(d, a, b, pat, lw)
                drawn.setdefault(isl, []).append((a, b))
    taken: dict[int, list] = {}  # per piece: boxes (x0, y0, x1, y1) of what is already written on it
    longest: dict[int, Edge] = {}
    for e in fold_lines(mesh, folded, edges):  # and says so, along the longest stretch of the fold
        isl = int(island[e.f])
        if isl not in longest or e.length > longest[isl].length:
            longest[isl] = e
    kinds = fold_over_kinds(mesh, pos, island, folded, edges) if longest else {}
    for isl, e in longest.items():
        a, b = to_px(isl, pos[e.f, e.kf]), to_px(isl, pos[e.f, (e.kf + 1) % 3])
        inward = to_px(isl, pos[e.f, (e.kf + 2) % 3]) - (a + b) / 2
        inward /= max(float(np.linalg.norm(inward)), 1e-9)
        room = float(np.linalg.norm(b - a))
        for text in FOLD_DARTS_TEXT if kinds.get(isl) == "darts" else FOLD_OVER_TEXT:
            left, top, right, bottom = font.getbbox(text, anchor="mm", stroke_width=halo)
            if right - left > room:
                continue
            turn = math.degrees(math.atan2(-(b[1] - a[1]), b[0] - a[0]))
            turn = turn - 180 if turn > 90 else turn + 180 if turn <= -90 else turn  # never upside down
            c = (a + b) / 2 + inward * ((bottom - top) / 2 + 0.9 * k)
            draws[place[isl][2]].words(
                c,
                text,
                font,
                FOLD_OVER_COLOUR,
                halo,
                (round(right - left) + 6, round(bottom - top) + 6),
                turn,
                True,
            )
            break
    for fl in flaps:
        isl = int(island[fl["face"]])
        d = draws[place[isl][2]]
        label = str(fl["id"])
        if fl["poly"] is not None:
            q = to_px(isl, fl["poly"])
            d.polygon([tuple(x) for x in q], outline=(0, 0, 0), width=lw)  # not filled: the bleed shows on it
            c = q.mean(0)
        else:
            c = to_px(isl, pos[fl["face"]]).mean(0)
            taken.setdefault(isl, []).append((c[0] - 2.0 * k, c[1] - 1.4 * k, c[0] + 2.0 * k, c[1] + 1.4 * k))
        d.text(tuple(c), label, fill=(60, 60, 60), font=font, anchor="mm",
               stroke_width=halo, stroke_fill=(255, 255, 255))  # fmt: skip
        if fl["mate"] is None:  # a loose sheet's root tab is glued onto the body, not under an edge
            continue
        mf, mk = fl["mate"]
        misl = int(island[mf])
        mp = to_px(misl, pos[mf])
        mid = (mp[mk] + mp[(mk + 1) % 3]) / 2
        inward = mp[(mk + 2) % 3] - mid
        inward = inward / max(np.linalg.norm(inward), 1e-9) * min(2.2 * k, np.linalg.norm(inward) * 0.4)
        draws[place[misl][2]].text(tuple(mid + inward), label, fill=(60, 60, 60), font=font, anchor="mm",
                                   stroke_width=halo, stroke_fill=(255, 255, 255))  # fmt: skip
        c = mid + inward
        taken.setdefault(misl, []).append((c[0] - 2.0 * k, c[1] - 1.4 * k, c[0] + 2.0 * k, c[1] + 1.4 * k))
    for key, rect in (loose or {}).items():  # backing strips for the cuts that have no tab
        d = draws[place[key][2]]
        q = to_px(key, rect)
        d.polygon([tuple(x) for x in q], fill=(255, 255, 255), outline=(0, 0, 0), width=lw)
        dashed(d, tuple((q[0] + q[3]) / 2), tuple((q[1] + q[2]) / 2), (1.2 * k, 0.8 * k), lw)
        for a, b in ((0.25, 0.75), (0.75, 0.25)):
            c = (q[0] + q[1]) / 2 * a + (q[2] + q[3]) / 2 * b
            d.text(tuple(c), str(-key), fill=(60, 60, 60), font=font, anchor="mm")
    # where a loose sheet's root tabs are glued onto the body: a line, white round it so that it shows on
    # any colour; its number is written once the piece's own number and name have their place
    strokes = seat_strokes(mesh, pos, island, flaps, to_px, k)
    wide, rim = max(2, round(0.45 * k)), max(1, round(0.25 * k))
    for colour, width in (((255, 255, 255), wide + 2 * rim), (FOLD_OVER_COLOUR, wide)):
        for s in strokes:
            d = draws[place[s["piece"]][2]]
            for a, b, open_end in s["segs"]:
                if open_end and width == wide:  # it carries on off this piece: the far end is broken
                    mid = a + (b - a) * 0.6
                    d.line([tuple(a), tuple(mid)], fill=colour, width=width)
                    dashed(d, tuple(mid), tuple(b), (0.8 * k, 0.6 * k), width, colour)
                else:
                    d.line([tuple(a), tuple(b)], fill=colour, width=width)
    # where another card passes through this one: a slit to cut, as mesh.sheet_slot gives them
    # ({face: [(a, b)]}, or a list with one such list a face: the two ends of each slit as points
    # in space on that face, in the mesh's units). Solid and red, white round it, on every kind of page.
    slots = getattr(mesh, "sheet_slot", None)
    if slots:
        cut = []
        for i, segs in slots.items() if isinstance(slots, dict) else enumerate(slots):
            if not segs or not 0 <= int(i) < len(mesh.faces):
                continue
            i, isl = int(i), int(island[int(i)])
            c = mesh.verts[mesh.faces[i]]
            for a, b in segs:  # each end as weights of the face's corners, then on the sheet with them
                w = np.linalg.lstsq(np.stack([c[0] - c[2], c[1] - c[2]], 1),
                                    np.stack([np.asarray(a, float) - c[2], np.asarray(b, float) - c[2]], 1),
                                    rcond=None)[0]  # fmt: skip
                ends = to_px(isl, np.stack([w[0], w[1], 1 - w[0] - w[1]], 1) @ pos[i])
                cut.append((isl, tuple(ends[0]), tuple(ends[1])))
                taken.setdefault(isl, []).append((*(ends.min(0) - 0.5 * k), *(ends.max(0) + 0.5 * k)))
        for colour, width in (((255, 255, 255), wide + 2 * rim), (SLOT_COLOUR, wide)):
            for isl, a, b in cut:
                draws[place[isl][2]].line([a, b], fill=colour, width=width)
    if labels:
        big = ImageFont.load_default(size=max(12, round(3.4 * k)))
        best: dict[int, tuple[float, np.ndarray]] = {}
        for i in range(len(mesh.faces)):  # the roomiest triangle of each piece: largest inscribed circle
            p = pos[i]
            side = [float(np.linalg.norm(p[(j + 1) % 3] - p[(j + 2) % 3])) for j in range(3)]
            u, w = p[1] - p[0], p[2] - p[0]
            twice_area = abs(float(u[0] * w[1] - u[1] * w[0]))
            radius = twice_area / max(sum(side), 1e-9)
            isl = int(island[i])
            if radius > best.get(isl, (0.0, None))[0]:
                best[isl] = (radius, (side[0] * p[0] + side[1] * p[1] + side[2] * p[2]) / sum(side))
        for isl, (radius, centre) in best.items():
            c = to_px(isl, centre)
            r = min(max(radius * k * 0.8, 1.3 * k), 3.2 * k)
            d = draws[place[isl][2]]
            d.ellipse(
                [c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=(255, 255, 255), outline=(0, 0, 0), width=lw
            )
            small = ImageFont.load_default(size=max(8, round(r * 1.1)))
            d.text(
                tuple(c), str(labels[isl]), fill=(0, 0, 0), font=small if r < 2.4 * k else big, anchor="mm"
            )
            taken.setdefault(isl, []).append((c[0] - r, c[1] - r, c[0] + r, c[1] + r))
            if names and names.get(isl):
                d.text((c[0], c[1] + r + 1.6 * k), names[isl], fill=(20, 110, 220), font=font, anchor="mm",
                       stroke_width=halo, stroke_fill=(255, 255, 255))  # fmt: skip
                half = d.textlength(names[isl], font=font) / 2
                taken[isl].append((c[0] - half, c[1] + r + 0.4 * k, c[0] + half, c[1] + r + 2.8 * k))
    if strokes:
        rows = write_seats(draws, strokes, pos, island, to_px, place, taken, k)
        if seats is not None:
            seats.extend(rows)
    if marks:
        rows = write_marks(draws, marks, pos, island, to_px, place, taken, k, drawn)
        if written is not None:
            written.extend(rows)
    return out


def limb_joins(mesh: Mesh, pos, island, folded, edges, min_len: float = GOES_HERE[2]) -> list[dict]:
    """Where a limb joins a piece of another body part: [{piece, part, pieces, at}].

    piece is the island the mark goes on, part the limb's name, pieces the islands of that limb
    glued to it and at the (face, corner) of each of its edges along the seam. A piece counts as the
    part most of it belongs to. Only a named limb is marked (not the body, not a part nobody could
    name), on the body or on a part larger than itself, and only along a seam of min_len mm or more.
    """
    if mesh.part is None or not mesh.part_names:
        return []
    a, b, c = pos[:, 0], pos[:, 1], pos[:, 2]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    n = len(mesh.part_names)
    total = np.bincount(mesh.part, weights=area, minlength=n)
    main = {}
    for isl in np.unique(island):
        idx = np.nonzero(island == isl)[0]
        main[int(isl)] = int(np.argmax(np.bincount(mesh.part[idx], weights=area[idx], minlength=n)))
    found: dict[tuple, dict] = {}
    for e in edges:
        if e.key in folded:
            continue
        for fa, ka, fb in ((e.f, e.kf, e.g), (e.g, e.kg, e.f)):
            pa, pb = int(island[fa]), int(island[fb])
            on, limb = main[pa], main[pb]
            name = mesh.part_names[limb]
            if pa == pb or on == limb or name == "Body" or name.startswith(("Part at", "Body segment")):
                continue
            if mesh.part_names[on] != "Body" and total[on] <= total[limb]:
                continue
            row = found.setdefault(
                (pa, limb), {"piece": pa, "part": name, "pieces": set(), "at": [], "mm": 0.0}
            )
            row["pieces"].add(pb)
            row["at"].append((fa, ka))
            row["mm"] += e.length * mesh.scale
    return [
        {"piece": r["piece"], "part": r["part"], "pieces": sorted(r["pieces"]), "at": r["at"]}
        for r in found.values()
        if r["mm"] >= min_len
    ]


SLOT_COLOUR = (215, 30, 30)  # a slit to cut where another card passes through (mesh.sheet_slot)
GOES_HERE_FOLD_MM = 4.0  # "goes here" is written this much further from its seam to cross one fold line fewer


def _crossed(box, lines: np.ndarray) -> int:
    """How many of the lines (n, 2, 2) pass through the box (x0, y0, x1, y1)."""
    if not len(lines):
        return 0
    a, d = lines[:, 0], lines[:, 1] - lines[:, 0]
    t0, t1 = np.zeros(len(lines)), np.ones(len(lines))
    for axis, lo, hi in ((0, box[0], box[2]), (1, box[1], box[3])):
        flat = np.abs(d[:, axis]) < 1e-9
        step = np.where(flat, 1.0, d[:, axis])
        u, v = (lo - a[:, axis]) / step, (hi - a[:, axis]) / step
        t0 = np.where(flat, t0, np.maximum(t0, np.minimum(u, v)))
        t1 = np.where(flat, t1, np.minimum(t1, np.maximum(u, v)))
        t1 = np.where(flat & ((a[:, axis] <= lo) | (a[:, axis] >= hi)), -1.0, t1)
    return int((t0 < t1).sum())


def write_marks(
    out: list, marks: list, pos, island, to_px, place, taken: dict, k: float, folds: dict | None = None
) -> list[dict]:
    """Write "<limb> goes here" on each marked piece, as near the seam as there is room for it.

    The words go along the page or up it, wholly inside the piece, clear of the piece's number, the
    glue numbers and each other; where a piece has no such room it gets no mark. folds = {piece:
    [(a, b)]}, the fold lines drawn on each piece in pixels: the words keep off them where a spot
    not much further from the seam lets them. Returns the marks written: {piece, part, box (x0, y0,
    x1, y1) in pixels, page, turned (written up the page)}. out: the page pictures, or the
    pdfpage.Pen of each page.
    """
    out = [o if isinstance(o, pdfpage.Pen) else pdfpage.Pen(o) for o in out]
    font = ImageFont.load_default(size=max(8, round(GOES_HERE[0] * k)))
    halo = max(1, round(TEXT_RIM_MM * k))
    faces_of: dict[int, list[int]] = {}
    for i, isl in enumerate(island):
        faces_of.setdefault(int(isl), []).append(i)
    grid = np.stack(np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 3)), -1).reshape(-1, 2)
    written = []
    for m in marks:
        isl, text = m["piece"], f"{m['part']} goes here"
        im = out[place[isl][2]]
        tri = to_px(isl, pos[faces_of[isl]])
        seam = np.array([to_px(isl, (pos[f, j] + pos[f, (j + 1) % 3]) / 2) for f, j in m["at"]])
        side = np.linalg.norm(tri[:, [1, 2, 0]] - tri[:, [2, 0, 1]], axis=2)  # the side facing each corner
        spots = np.concatenate([
            (tri * side[..., None]).sum(1) / np.maximum(side.sum(1), 1e-9)[:, None],  # the middle of each triangle
            ((tri + tri[:, [1, 2, 0]]) / 2).reshape(-1, 2),  # of each edge
            tri.reshape(-1, 2),  # and each corner, where triangles fan out
        ])  # fmt: skip
        far = np.linalg.norm(spots[:, None] - seam[None], axis=2).min(1)
        left, top, right, bottom = font.getbbox(text, anchor="mm", stroke_width=halo)
        half = np.array([(right - left) / 2 + 0.3 * k, (bottom - top) / 2 + 0.3 * k])
        d0 = (tri[:, 1, 1] - tri[:, 2, 1]) * (tri[:, 0, 0] - tri[:, 2, 0]) + (tri[:, 2, 0] - tri[:, 1, 0]) * (
            tri[:, 0, 1] - tri[:, 2, 1]
        )
        ok = np.abs(d0) > 1e-9
        tri, d0 = tri[ok], d0[ok]

        def inside(pts, tri=tri, d0=d0):
            x, y = pts[:, None, 0], pts[:, None, 1]
            l0 = (
                (tri[:, 1, 1] - tri[:, 2, 1]) * (x - tri[:, 2, 0])
                + (tri[:, 2, 0] - tri[:, 1, 0]) * (y - tri[:, 2, 1])
            ) / d0
            l1 = (
                (tri[:, 2, 1] - tri[:, 0, 1]) * (x - tri[:, 2, 0])
                + (tri[:, 0, 0] - tri[:, 2, 0]) * (y - tri[:, 2, 1])
            ) / d0
            return bool(((l0 >= -1e-6) & (l1 >= -1e-6) & (l0 + l1 <= 1 + 1e-6)).any(1).all())  # fmt: skip

        lines = np.array((folds or {}).get(isl, []), float).reshape(-1, 2, 2)
        best = None  # (how far from the seam, counting each fold line written across as GOES_HERE[3] mm; ...)
        for i in np.argsort(far):
            if far[i] > GOES_HERE[1] * k or (best is not None and far[i] >= best[0]):
                break
            for turned in (False, True):
                h = half[::-1] if turned else half
                box = (spots[i, 0] - h[0], spots[i, 1] - h[1], spots[i, 0] + h[0], spots[i, 1] + h[1])
                if any(
                    box[0] < t[2] and t[0] < box[2] and box[1] < t[3] and t[1] < box[3]
                    for t in taken.get(isl, [])
                ):
                    continue
                if not inside(spots[i] + (grid[:, ::-1] if turned else grid) * h):
                    continue
                cost = far[i] + GOES_HERE_FOLD_MM * k * _crossed(box, lines)
                if best is None or cost < best[0]:
                    best = (cost, i, turned, box)
        if best is not None:
            _, i, turned, box = best
            im.words(spots[i], text, font, (85, 85, 85), halo, (round(2 * half[0]) + 4, round(2 * half[1]) + 4),
                     90.0 if turned else 0.0)  # fmt: skip
            taken.setdefault(isl, []).append(box)
            written.append(
                {"piece": isl, "part": m["part"], "box": box, "page": place[isl][2], "turned": turned}
            )
    return written


# The line a thin sheet's root tabs are glued along, in mm: the shortest stroke drawn; how close
# two strokes of one sheet are one line with one number; how close lines with no room for a number
# of their own share one; and how far from its line a number may be led away.
SEAT_MM = (3.0, 4.0, 7.0, 45.0)


def _inside(pts, tri) -> np.ndarray:
    """Which of the points (n, 2) lie in one of the triangles (m, 3, 2)."""
    d0 = (tri[:, 1, 1] - tri[:, 2, 1]) * (tri[:, 0, 0] - tri[:, 2, 0]) + (tri[:, 2, 0] - tri[:, 1, 0]) * (
        tri[:, 0, 1] - tri[:, 2, 1]
    )
    tri, d0 = tri[np.abs(d0) > 1e-9], d0[np.abs(d0) > 1e-9]
    x, y = pts[:, None, 0], pts[:, None, 1]
    l0 = (
        (tri[:, 1, 1] - tri[:, 2, 1]) * (x - tri[:, 2, 0])
        + (tri[:, 2, 0] - tri[:, 1, 0]) * (y - tri[:, 2, 1])
    ) / d0
    l1 = (
        (tri[:, 2, 1] - tri[:, 0, 1]) * (x - tri[:, 2, 0])
        + (tri[:, 0, 0] - tri[:, 2, 0]) * (y - tri[:, 2, 1])
    ) / d0
    return ((l0 >= -1e-3) & (l1 >= -1e-3) & (l0 + l1 <= 1 + 1e-3)).any(1)


def seat_strokes(mesh: Mesh, pos, island, flaps, to_px, k: float) -> list[dict]:
    """The lines on the body where the root tabs of loose sheets are glued, in page pixels:
    [{id, piece, sheet, segs [(a, b, open)], pts}].

    id is the tabs' number, piece the island the line is drawn on, sheet the fold-over piece glued
    there, pts points along the line. A line is kept to the piece it is on. Where the root's two
    ends lie on two pieces, or on one piece further apart than the root is long (a cut runs
    between them), each end gets a stroke of its own that sets off towards the other, as long as
    the root at most; open says that it stops short of the piece's edge, and is drawn broken there.
    """
    faces_of: dict[int, list[int]] = {}
    for i, isl in enumerate(island):
        faces_of.setdefault(int(isl), []).append(i)
    short, step = SEAT_MM[0] * k, 0.3 * k
    raw, seen = [], set()  # (id, piece, sheet, a, b, whether it is one end of two)
    for fl in flaps:
        if not fl.get("root") or fl["id"] in seen:
            continue
        seen.add(fl["id"])
        tri = mesh.faces[fl["face"]]
        ends = mesh.sheet_seat.get(tuple(sorted((int(tri[fl["k"]]), int(tri[(fl["k"] + 1) % 3])))))
        if not ends:
            continue
        on = [int(island[f]) for f, _ in ends]
        at = [to_px(isl, np.asarray(w) @ pos[f]) for isl, (f, w) in zip(on, ends, strict=True)]
        x3 = [np.asarray(w) @ mesh.verts[mesh.faces[f]] for f, w in ends]
        chord = float(np.linalg.norm(x3[0] - x3[1])) * mesh.scale * k
        sheet = int(island[fl["face"]])
        if on[0] == on[1] and float(np.linalg.norm(at[0] - at[1])) <= 2 * chord + 2 * k:
            raw.append((fl["id"], on[0], sheet, at[0], at[1], False))
            continue
        for i in (0, 1):  # the other end as this end's triangle sees it, laid flat with that triangle
            f = ends[i][0]
            c = mesh.verts[mesh.faces[f]]
            w = np.linalg.lstsq(np.stack([c[0] - c[2], c[1] - c[2]], 1), x3[1 - i] - c[2], rcond=None)[0]
            way = to_px(on[i], np.array([w[0], w[1], 1 - w[0] - w[1]]) @ pos[f]) - at[i]
            far = float(np.linalg.norm(way))
            way = way / far if far > 1e-6 else np.array([1.0, 0.0])
            raw.append((fl["id"], on[i], sheet, at[i], at[i] + way * max(chord, short), True))
    length: dict[tuple, float] = {}
    for _, isl, sheet, a, b, _ in raw:
        length[isl, sheet] = length.get((isl, sheet), 0.0) + float(np.linalg.norm(b - a))
    out = []
    for at_row, (n, isl, sheet, a, b, half) in enumerate(raw):
        span = float(np.linalg.norm(b - a))
        if span < short and length[isl, sheet] < short:  # a root with next to no length: a stroke to see
            way = (b - a) / span if span > 1e-6 else np.array([1.0, 0.0])
            a, b = (a + b) / 2 - way * short / 2, (a + b) / 2 + way * short / 2
            span = short
        ts = np.linspace(0, 1, max(2, math.ceil(span / step) + 1))
        pts = a + ts[:, None] * (b - a)
        ok = _inside(pts, to_px(isl, pos[faces_of[isl]]))
        runs, start = [], None
        for i, good in enumerate([*ok, False]):
            if good and start is None:
                start = i
            elif not good and start is not None:
                runs.append((start, i - 1))
                start = None
        runs = [r for r in runs if r[1] > r[0]]
        if half and (
            not runs or runs[0][0] > 1
        ):  # it leaves this piece at once: the other end's stroke will do
            if n in {o["id"] for o in out} or any(m == n for m, *_ in raw[at_row + 1 :]):
                continue
            runs = [(0, min(len(ts) - 1, math.ceil(short / step)))]  # neither end has room: a stub here
        elif not runs:  # both ends on the very edge of the piece: the line as it is
            runs = [(0, len(ts) - 1)]
        if half:
            runs = runs[:1]
        segs = [(pts[i], pts[j], half and j == len(ts) - 1) for i, j in runs]
        out.append({
            "id": n, "piece": isl, "sheet": sheet, "segs": segs,
            "pts": np.concatenate([pts[i : j + 1] for i, j in runs]),
        })  # fmt: skip
    return out


def _runs(ids) -> str:
    """Numbers as written: 322-324, 330."""
    out: list[list[int]] = []
    for n in sorted(set(ids)):
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def write_seats(out: list, strokes: list, pos, island, to_px, place, taken: dict, k: float) -> list[dict]:
    """Number the lines of seat_strokes(), no number on another, on the piece's own number or name
    or on a glue number, each wholly inside its piece.

    The strokes of one sheet that lie together are one line with one number ("322-324"). A number
    goes beside its line where there is room clear of the other lines. Lines left over that crowd
    one spot are ringed and share one list of numbers, led to the ring by a thin line; a single line
    left over has its number led to it. A number with no room anywhere on its piece is not written
    (the instructions then say so). The boxes written are added to taken. Returns, for each stroke,
    {id, piece, sheet, how ("beside", "led", "grouped" or "none"), box in pixels or None, text (the
    lines written in that box)}. out: the page pictures, or the pdfpage.Pen of each page.
    """
    out = [o if isinstance(o, pdfpage.Pen) else pdfpage.Pen(o) for o in out]
    font = ImageFont.load_default(size=max(8, round(1.9 * k)))
    halo, thin = max(1, round(TEXT_RIM_MM * k)), max(1, round(0.2 * k))
    high = font.getbbox("0123456789", anchor="mm", stroke_width=halo)
    high = high[3] - high[1]
    faces_of: dict[int, list[int]] = {}
    for i, isl in enumerate(island):
        faces_of.setdefault(int(isl), []).append(i)
    grid = np.stack(np.meshgrid(np.linspace(-1, 1, 7), np.linspace(-1, 1, 5)), -1).reshape(-1, 2)
    by_piece: dict[int, list] = {}
    for s in sorted(strokes, key=lambda s: s["id"]):
        by_piece.setdefault(s["piece"], []).append(s)
    rows, leads, words = [], [], []
    said: dict[tuple, list] = {}  # the lines written in each box
    for isl, some in by_piece.items():
        tri = to_px(isl, pos[faces_of[isl]])
        boxes = taken.setdefault(isl, [])
        ink = np.concatenate([s["pts"] for s in some])
        groups: list[dict] = []  # the strokes of one sheet that lie together
        for s in some:
            for g in groups:
                gap = np.linalg.norm(g["pts"][:, None] - s["pts"][None], axis=2).min()
                if g["sheet"] == s["sheet"] and gap < SEAT_MM[1] * k:
                    g["ids"].append(s["id"])
                    g["pts"] = np.concatenate([g["pts"], s["pts"]])
                    g["segs"] += s["segs"]
                    break
            else:
                groups.append(
                    {"sheet": s["sheet"], "ids": [s["id"]], "pts": s["pts"], "segs": list(s["segs"])}
                )

        def size(lines):
            wide = max(font.getbbox(t, anchor="mm", stroke_width=halo)[2] for t in lines)
            return np.array([wide + 0.5 * k, high * len(lines) / 2 + 0.4 * k])

        def free(c, half, tri=tri, boxes=boxes):
            box = (c[0] - half[0], c[1] - half[1], c[0] + half[0], c[1] + half[1])
            if any(box[0] < t[2] and t[0] < box[2] and box[1] < t[3] and t[1] < box[3] for t in boxes):
                return False
            return bool(_inside(c + grid * half, tri).all())

        def on_lines(c, half, ink=ink):
            return bool((np.abs(ink - c) < half + thin).all(1).any())

        def write(lines, c, half, boxes=boxes, isl=isl):
            box = (c[0] - half[0], c[1] - half[1], c[0] + half[0], c[1] + half[1])
            boxes.append(box)
            words.append((isl, lines, c))
            said[box] = lines
            return box

        left = []
        for g in groups:  # beside its own line: either side of it, at its middle first, or past an end
            text = [_runs(g["ids"])]
            half = size(text)
            spots = []
            for a, b, _ in sorted(g["segs"], key=lambda s: -float(np.linalg.norm(s[1] - s[0]))):
                way = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
                across = np.array([-way[1], way[0]]) * (1 if way[0] >= 0 else -1)  # down the page first
                off = abs(across[0]) * half[0] + abs(across[1]) * half[1] + 0.4 * k
                spots += [a + (b - a) * t + across * off * side for t in (0.5, 0.25, 0.75, 0.0, 1.0) for side in (1, -1)]  # fmt: skip
                along = abs(way[0]) * half[0] + abs(way[1]) * half[1] + 0.6 * k
                spots += [b + way * along, a - way * along]
            c = next((c for c in spots if free(c, half) and not on_lines(c, half)), None)
            if c is None:
                left.append(g)
                continue
            box = write(text, c, half)
            rows += [
                {"id": n, "piece": isl, "sheet": g["sheet"], "how": "beside", "box": box} for n in g["ids"]
            ]

        crowds: list[list[dict]] = []  # the lines left over, those close together as one
        for g in left:
            near = [
                c for c in crowds
                if any(np.linalg.norm(o["pts"][:, None] - g["pts"][None], axis=2).min() < SEAT_MM[2] * k for o in c)
            ]  # fmt: skip
            crowds = [c for c in crowds if not any(c is n for n in near)] + [
                [g, *(o for c in near for o in c)]
            ]
        side = np.linalg.norm(tri[:, [1, 2, 0]] - tri[:, [2, 0, 1]], axis=2)
        rooms = np.concatenate([
            (tri * side[..., None]).sum(1) / np.maximum(side.sum(1), 1e-9)[:, None],  # the middle of each triangle
            ((tri + tri[:, [1, 2, 0]]) / 2).reshape(-1, 2),  # and of each edge
        ])  # fmt: skip
        turns = np.linspace(0, 2 * math.pi, 16, endpoint=False)
        ring = np.stack([np.cos(turns), np.sin(turns)], 1)

        def lead(crowd, rooms=rooms, ring=ring, boxes=boxes, isl=isl):
            """Write the numbers of these lines where there is room and lead them there."""
            pts = np.concatenate([g["pts"] for g in crowd])
            lo, hi = pts.min(0) - 0.8 * k, pts.max(0) + 0.8 * k
            parts = _runs([n for g in crowd for n in g["ids"]]).split(", ")
            ringed = len(crowd) > 1
            mid = (lo + hi) / 2
            spots = np.concatenate([rooms, *[mid + ring * r * k for r in np.arange(2.0, SEAT_MM[3], 1.5)]])
            gap = np.linalg.norm(
                np.maximum(np.maximum(lo - spots, spots - hi), 0), axis=1
            )  # to the ring round them
            best = None
            for row in (
                (14, 9, 5, 24) if len(parts) > 1 else (0,)
            ):  # a long list in short rows: the shape with room
                text, line = [], ""
                for part in parts:
                    if line and len(line) + len(part) > row:
                        text.append(line + ",")
                        line = part
                    else:
                        line = f"{line}, {part}" if line else part
                text.append(line)
                half = size(text)
                for i in np.argsort(gap):
                    if gap[i] > SEAT_MM[3] * k or (best is not None and gap[i] >= best[0]):
                        break
                    if not free(spots[i], half):
                        continue
                    if not on_lines(spots[i], half):
                        best = (gap[i], spots[i], text, half)
                    elif not ringed and best is None:  # one number may lie on another line, if nowhere else
                        best = (gap[i] + SEAT_MM[3] * k, spots[i], text, half)
            if best is None:
                return None
            _, at, text, half = best
            box = write(text, at, half)
            best = (0.0, at)
            to = np.clip(best[1], lo, hi) if ringed else pts[np.argmin(np.linalg.norm(pts - best[1], axis=1))]
            leads.append((isl, np.clip(to, box[:2], box[2:]), to, (lo, hi) if ringed else None))
            return box

        for crowd in crowds:
            box = lead(crowd)
            how = "grouped" if len(crowd) > 1 else "led"
            for g in crowd:
                if box is None and len(crowd) > 1:  # no room for the list: each line's number on its own
                    mine = lead([g])
                    rows += [
                        {
                            "id": n,
                            "piece": isl,
                            "sheet": g["sheet"],
                            "how": "led" if mine else "none",
                            "box": mine,
                        }
                        for n in g["ids"]
                    ]
                else:
                    rows += [
                        {
                            "id": n,
                            "piece": isl,
                            "sheet": g["sheet"],
                            "how": how if box else "none",
                            "box": box,
                        }
                        for n in g["ids"]
                    ]
    for colour, width in (((255, 255, 255), thin + 2 * halo), (FOLD_OVER_COLOUR, thin)):
        for isl, a, b, around in leads:
            d = out[place[isl][2]]
            if float(np.linalg.norm(b - a)) > 0.5 * k:
                d.line([tuple(a), tuple(b)], fill=colour, width=width)
            if around is not None:
                d.rounded_rectangle([*around[0], *around[1]], radius=0.8 * k, outline=colour, width=width)
            else:  # a dot on the line the number is led to
                r = width / 2 + 0.3 * k
                d.ellipse([b[0] - r, b[1] - r, b[0] + r, b[1] + r], fill=colour)
    for isl, lines, c in words:
        d = out[place[isl][2]]
        for i, text in enumerate(lines):
            d.text((c[0], c[1] + (i - (len(lines) - 1) / 2) * high), text, fill=FOLD_OVER_COLOUR, font=font,
                   anchor="mm", stroke_width=halo, stroke_fill=(255, 255, 255))  # fmt: skip
    for r in rows:
        r["text"] = said.get(r["box"]) if r["box"] else None
    return rows


def net_dict(mesh: Mesh, pos, island, folded, edges, flaps=None) -> dict:
    """The net as plain data: what assemble.py folds up and what <name>_unfold.json holds."""
    ids = sorted(set(int(i) for i in island))
    remap = {isl: n for n, isl in enumerate(ids)}
    tab = {}
    for fl in flaps or []:
        f, k = fl["face"], fl["k"]
        key = tuple(sorted((int(mesh.faces[f, k]), int(mesh.faces[f, (k + 1) % 3]))))
        tab[key] = (fl["id"], 1 if fl["poly"] is not None else 2, f)  # 2: a loose strip
    rows = []
    rim = rim_edges(mesh, island, folded, edges)
    over = {e.key for e in fold_lines(mesh, folded, edges)}
    for e in edges:
        gid, has_tab, tab_face = tab.get(e.key, (0, 0, -1))
        rows.append({
            "v": [int(e.key[0]), int(e.key[1])], "f": int(e.f), "g": int(e.g),
            "length_mm": round(e.length * mesh.scale, 3), "angle_deg": round(math.degrees(e.angle), 5),
            "convex": bool(e.convex), "consistent": bool(e.consistent), "folded": e.key in folded,
            "glue_id": gid, "tab": has_tab, "tab_face": int(tab_face),
        })  # fmt: skip
        if e.key in rim:  # round a fold-over piece: glued face to face, no tab and no number
            rows[-1]["rim"] = True
            if e.key in mesh.sheet_root:  # but for where a loose sheet meets the body: a tab on each side
                rows[-1]["root"] = True
        elif e.key in over:
            rows[-1]["fold_over"] = True  # the line a sheet is folded over along
    out = {
        "verts3d_mm": np.round(mesh.verts * mesh.scale, 5).tolist(),
        "faces": mesh.faces.tolist(),
        "piece": [remap[int(i)] for i in island],
        "pos2d_mm": np.round(pos, 5).tolist(),
        "edges": rows,
    }
    slots = getattr(mesh, "sheet_slot", None) or {}
    slotted = {  # the pieces with a slot to cut (render() draws them in red; one slot may be several strokes)
        remap[int(island[int(i)])]
        for i, segs in (slots.items() if isinstance(slots, dict) else enumerate(slots))
        if segs and 0 <= int(i) < len(mesh.faces)
    }
    if slotted:
        out["slots"] = sorted(slotted)
    if mesh.sheet is not None and (mesh.sheet >= 0).any():
        out["sheet"] = [int(x) for x in mesh.sheet]  # per face: 2 * sheet (+ 1 for its back), -1 for none
        out["fold_over"] = sorted({remap[int(island[e.f])] for e in fold_lines(mesh, folded, edges)})
        # of those, the ones that are not two mirrored halves (fold_over_kinds): {"darts": [...], "sides": [...]}
        kinds = fold_over_kinds(mesh, pos, island, folded, edges)
        odd = {kind: sorted(remap[i] for i, k in kinds.items() if k == kind) for kind in ("darts", "sides")}
        if any(odd.values()):
            out["fold_over_kind"] = {kind: ps for kind, ps in odd.items() if ps}
    return out


def piece_parts(mesh: Mesh, pos, island) -> dict[int, str]:
    """The body part each piece mostly belongs to (by area on the sheet), where the mesh knows its parts."""
    if mesh.part is None or not mesh.part_names:
        return {}
    a, b, c = pos[:, 0], pos[:, 1], pos[:, 2]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    out = {}
    for isl in np.unique(island):
        idx = np.nonzero(island == isl)[0]
        share = np.bincount(mesh.part[idx], weights=area[idx], minlength=len(mesh.part_names))
        out[int(isl)] = mesh.part_names[int(np.argmax(share))]
    return out


def cover_page(
    page, dpi: int, title: str, by: str, picture: Image.Image | None, notes: list[str],
    doc: pdfpage.Document | None = None,
) -> Image.Image:  # fmt: skip
    """A first page as the designers' packs have: what the model is, who made it, and a picture of it built.
    doc: the page is also added to this PDF, its words as text and its picture as it is."""
    k = dpi / 25.4
    w, h = round(page[0] * k), round(page[1] * k)
    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = pdfpage.Pen(im, doc.canvas() if doc is not None else None)
    plain = str.maketrans("éèêáàíóúñü", "eeeaaiounu")  # the built-in font has no accented letters
    title, by = title.translate(plain), by.translate(plain)
    d.text(
        (w / 2, 32 * k),
        title,
        fill=(20, 110, 220),
        font=ImageFont.load_default(size=round(16 * k)),
        anchor="mm",
    )
    d.text((w / 2, 47 * k), by, fill=(0, 0, 0), font=ImageFont.load_default(size=round(5 * k)), anchor="mm")
    y = 60 * k
    if picture is not None:
        room = (w - 30 * k, h - y - (25 + 8 * len(notes)) * k)
        scale = min(room[0] / picture.width, room[1] / picture.height)
        shown = picture.convert("RGB").resize((round(picture.width * scale), round(picture.height * scale)))
        im.paste(shown, (round((w - shown.width) / 2), round(y)))
        if d.canvas is not None:  # the picture itself, not this page's smaller copy of it
            left = round((w - shown.width) / 2)
            d.canvas.picture(
                picture.convert("RGB"), (left, round(y), left + shown.width, round(y) + shown.height)
            )
        y += shown.height + 10 * k
    small = ImageFont.load_default(size=round(3.6 * k))
    for line in notes:
        d.text((w / 2, y), line, fill=(60, 60, 60), font=small, anchor="mm")
        y += 6 * k
    return im


def run(mesh: Mesh, out_dir: Path | None, name: str, page, margin, max_faces, flap, dpi, keep_seams, lines=True,
        tri_per_piece=TRI_PER_PIECE, cover: dict | None = None, variants: dict | None = None,
        hide_fold_deg: float | None = None, raster: bool = False, **kw):  # fmt: skip
    """Unfold and write the pages. cover = {"title", "by", "picture"} adds a first page with them.
    variants = {"shiny": textures} also writes the pages with those textures in place of the mesh's own.
    margin is in mm (the designers' is MARGIN_MM); folds flatter than hide_fold_deg get no line.

    The PDFs are vector pages (pdfpage.py): sharp at any zoom, their words real text. raster=True
    writes each page as one picture of dpi dots an inch instead, as <name>_page1.png always is."""
    area = (page[0] - 2 * margin - 2 * flap, page[1] - 2 * margin - 2 * flap)
    pos, island, folded, edges = unfold(mesh, area, max_faces, keep_seams, tri_per_piece, **kw)
    flaps = make_flaps(mesh, pos, island, folded, edges, flap)
    loose = loose_strips(pos, flaps, flap)
    place, pages = layout(pos, island, flaps, page, margin, loose=loose)
    ids = sorted(set(int(i) for i in island))
    stats = {
        "name": name,
        "triangles": len(mesh.faces),
        "pieces": len(ids),
        "single_triangle_pieces": sum(1 for i in ids if int((island == i).sum()) == 1),
        "pages": pages,
        "fold_edges": len(folded),
        "cut_edges": len(edges) - len(folded),
        "tabs": sum(1 for f in flaps if f["poly"] is not None),
        "loose_tabs": len(loose),
    }
    if mesh.sheet is not None:
        stats["fold_over_pieces"] = len({int(island[e.f]) for e in fold_lines(mesh, folded, edges)})
    if mesh.designer_fold:  # how closely the cuts match the designer's
        keys = {e.key for e in edges}
        mine, theirs = keys - folded, keys - mesh.designer_fold
        both = len(mine & theirs)
        stats["designer_cut_precision"] = round(both / max(len(mine), 1), 3)
        stats["designer_cut_recall"] = round(both / max(len(theirs), 1), 3)
    net = net_dict(mesh, pos, island, folded, edges, flaps)
    sim = assemble.simulate(net)
    stats["closure_gap_mm"] = round(sim["closure gap max mm"], 4)
    stats["build_warnings"] = assemble.warnings(sim)
    stats["largest_plug_edges"] = sim.get("largest plug (edges)", 0)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        # building instructions: pieces are numbered in the order to build them
        first = 1 if cover else 0  # the pieces start after the cover page
        piece_page = {n: int(place[isl][2]) + first for n, isl in enumerate(ids)}
        net["piece_page"] = piece_page
        named = piece_parts(mesh, pos, island)
        if named:
            net["piece_part"] = [named[isl] for isl in ids]
        marks = [] if keep_seams else limb_joins(mesh, pos, island, folded, edges)
        if marks:  # which limb is marked on which piece, for the instructions
            at = {isl: n for n, isl in enumerate(ids)}
            net["goes_here"] = [
                {"piece": at[m["piece"]], "part": m["part"], "pieces": [at[p] for p in m["pieces"]]}
                for m in marks
            ]
        steps = instructions.build_steps(net)
        step_of = {ids[r["piece"]]: r["step"] for r in steps}
        seat_rows: list[dict] = []  # how each page set numbered the lines thin sheets are glued along
        (out_dir / f"{name}_viewer.html").write_text(viewer.viewer_html(mesh, net, steps, name), "utf-8")
        notes = [f"{stats['pieces']} pieces on the {pages} pages that follow. Solid lines are cuts, dashed are mountain folds,",
                 "dash-dot are valley folds. A tab and the edge it glues to carry the same number.",
                 f"Build in the order of the circled numbers; {name}_instructions.txt says where each piece goes."]  # fmt: skip
        # what the coloured lines mean, where this net has them
        if stats.get("fold_over_pieces"):
            notes.append("Blue dashed line: a thin piece printed with both sides; fold it over there and glue it back to back.")  # fmt: skip
        if mesh.sheet_seat:
            notes.append(
                "Solid blue line with a number: glue on the thin piece whose tabs carry that number."
            )
        if net.get("slots"):
            notes.append("Solid red line: a slot to cut, where another thin piece slides in.")
        mark_rows: list[list] = []  # the "goes here" marks each page set had room for
        seat_from: list[int] = []  # where each page set's rows start in seat_rows

        def print_pages(m: Mesh, with_lines: bool, names: dict | None = None, pictures: bool = False):
            """One set of pages: the PDF, and the pictures of its pages where they were made."""
            got: list[dict] = []
            mark_rows.append(got)
            seat_from.append(len(seat_rows))
            doc = None if raster else pdfpage.Document(page, dpi, name)
            front = (
                [cover_page(page, dpi, cover["title"], cover.get("by", ""), cover.get("picture"), notes, doc)]
                if cover
                else []
            )
            imgs = render(
                m, pos, island, folded, edges, flaps, place, pages, page, dpi, with_lines, step_of, loose, names,
                marks=marks, hide_fold_deg=hide_fold_deg, seats=seat_rows, written=got, doc=doc,
                raster=raster or pictures,
            )  # fmt: skip
            if doc is not None:
                return doc.write(), imgs
            buf = io.BytesIO()
            (front + imgs)[0].save(
                buf, "PDF", save_all=True, append_images=(front + imgs)[1:], resolution=dpi
            )
            return buf.getvalue(), imgs

        data, imgs = print_pages(mesh, lines, pictures=True)
        (out_dir / f"{name}.pdf").write_bytes(data)
        imgs[0].save(out_dir / f"{name}_page1.png")
        if lines:  # and the same pages without fold lines, as the Paperpokes packs give both
            (out_dir / f"{name}_lineless.pdf").write_bytes(print_pages(mesh, False, named)[0])
        import pdo  # the net as a Pepakura file too, which the designers' packs use as 3D instructions

        typed = dict(named)  # a fold-over piece says so in the Pepakura file as well, beside its name
        kinds = fold_over_kinds(mesh, pos, island, folded, edges)
        for isl in {int(island[e.f]) for e in fold_lines(mesh, folded, edges)}:
            said = FOLD_DARTS_TEXT[1] if kinds.get(isl) == "darts" else FOLD_OVER_TEXT[2]
            typed[isl] = (
                typed.get(isl, "") + "\n" + said
            ).strip()  # two short lines: a long one runs over its neighbours
        # what the pages say beyond that, typed where the last set of pages (the one that names its
        # pieces, as the file does) has it: "Head goes here", and the number of each line a thin
        # sheet is glued along (a file cannot hold the line)
        k = dpi / 25.4
        said = {
            (m["page"], m["box"]): [m["part"], "goes here"] if m["turned"] else [f"{m['part']} goes here"]
            for m in mark_rows[-1]
        }
        for r in seat_rows[seat_from[-1] :]:
            if r["box"] and r["text"]:
                said[(place[r["piece"]][2], r["box"])] = list(r["text"])
        typed_notes = [
            {"page": n, "at": ((b[0] + b[2]) / 2 / k, (b[1] + b[3]) / 2 / k), "lines": text}
            for (n, b), text in said.items()
        ]
        (out_dir / f"{name}.pdo").write_bytes(
            pdo.write(mesh, pos, island, folded, edges, flaps, place, page, margin, flap, labels=step_of, names=typed,
                      hide_fold_deg=HIDE_FOLD_DEG if hide_fold_deg is None else hide_fold_deg, notes=typed_notes)
        )  # fmt: skip
        for label, textures in (variants or {}).items():  # the same net in other colours (a shiny)
            other = Mesh(mesh.verts, mesh.faces, mesh.uvs, mesh.mats, list(textures), mesh.colors,
                         scale=mesh.scale, sheet=mesh.sheet, sheet_seat=mesh.sheet_seat)  # fmt: skip
            for extra in ("sheet_slot",):  # what a newer mesh may carry that the pages draw
                if getattr(mesh, extra, None) is not None:
                    setattr(other, extra, getattr(mesh, extra))
            for kind, with_lines in (("", True), ("_lineless", False)):
                if with_lines and not lines:
                    continue
                (out_dir / f"{name}_{label}{kind}.pdf").write_bytes(print_pages(other, with_lines)[0])
        if marks:  # a mark counts as printed where every set of pages had room for it
            for row, m in zip(net["goes_here"], marks, strict=True):
                row["printed"] = all(
                    any(w["piece"] == m["piece"] and w["part"] == m["part"] for w in got) for got in mark_rows
                )
        if seat_rows:  # which lines are on which piece, and the numbers some page had no room for
            at = {isl: n for n, isl in enumerate(ids)}
            shown: dict[tuple, bool] = {}
            for r in seat_rows:
                key = (r["id"], at[r["piece"]], at[r["sheet"]])
                shown[key] = shown.get(key, True) and r["how"] != "none"
            net["seats"] = [
                {"id": n, "piece": p, "sheet": s, "printed": ok} for (n, p, s), ok in sorted(shown.items())
            ]
        instructions.write(out_dir, name, net, piece_page, stats["build_warnings"])
        (out_dir / f"{name}_unfold.json").write_text(
            json.dumps({"stats": stats, "page_mm": page, **net}), "utf-8"
        )
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--page", choices=PAGES, default="a4")
    ap.add_argument(
        "--margin", type=float, default=MARGIN_MM, help="page margin in mm (the designers use 15)"
    )
    ap.add_argument("--hide-fold-deg", type=float, default=HIDE_FOLD_DEG,
                    help="draw no fold line where the fold is flatter than this many degrees")  # fmt: skip
    ap.add_argument("--part-penalty", type=float, default=PART_PENALTY,
                    help="how strongly pieces keep to one body part, where the model knows its parts")  # fmt: skip
    ap.add_argument("--height-mm", type=float, help="height of the built model (default: designer's scale)")
    ap.add_argument("--max-faces", type=int, default=MAX_FACES, help="most triangles in one piece")
    ap.add_argument("--flap", type=float, default=5.0, help="glue tab width in mm")
    ap.add_argument(
        "--tri-per-piece", type=float, default=TRI_PER_PIECE, help="aim for this many triangles a piece"
    )
    ap.add_argument("--dpi", type=int, default=200, help="dots an inch of the page pictures")
    ap.add_argument("--raster", action="store_true",
                    help="write each PDF page as one picture, not as vector lines and text")  # fmt: skip
    ap.add_argument("--graph-model", help="research: rank the edges by these graph networks (scripts/graph_rank.py), "
                    "NAME_fold*.npz files separated by commas or a folder of them")  # fmt: skip
    ap.add_argument("--texture", type=Path, help="texture image for an OBJ")
    ap.add_argument("--keep-seams", action="store_true", help="PDO only: keep the designer's cuts")
    ap.add_argument("--lineless", action="store_true", help="write only the pages without fold lines")
    a = ap.parse_args()
    if a.model.suffix.lower() == ".pdo":
        mesh = mesh_from_pdo(pdo_format.parse(a.model.read_bytes()))
    else:
        mesh = mesh_from_obj(a.model, a.texture)
    if a.height_mm or mesh.scale == 1.0:
        mesh.scale = (a.height_mm or 150.0) / float(np.ptp(mesh.verts[:, 1]))
    nets, steers = None, {}
    if a.graph_model:
        import graph_rank

        nets, steers = graph_rank.read(a.graph_model), graph_rank.STEERS
    stats = run(mesh, a.out_dir, a.model.stem, PAGES[a.page], a.margin, a.max_faces, a.flap, a.dpi,
                a.keep_seams, not a.lineless, a.tri_per_piece, hide_fold_deg=a.hide_fold_deg,
                raster=a.raster, part_penalty=a.part_penalty, graph_model=nets,
                slit_penalty=steers.get("slit_penalty"), branch_penalty=steers.get("branch_penalty"),
                valley_bias=steers.get("valley_bias", 0.0))  # fmt: skip
    for k, v in stats.items():
        if k != "build_warnings":
            print(f"{k:>30}: {v}")
    print(
        "\nSimulated assembly: "
        + ("closes" if stats["closure_gap_mm"] <= assemble.CLOSURE_OK_MM else "DOES NOT CLOSE")
    )
    for w in stats["build_warnings"]:
        print("  - " + w)


if __name__ == "__main__":
    main()
