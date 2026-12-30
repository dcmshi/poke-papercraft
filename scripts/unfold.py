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
import io
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script folder from the path
import pdo as pdo_format  # noqa: E402

PAGES = {"a4": (210.0, 297.0), "letter": (215.9, 279.4)}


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


def unfold(mesh: Mesh, area, max_faces: int, keep_seams: bool, tri_per_piece: float = 12.0, min_faces: int = 3,
           weights=(2.6, 1.0, 1.7, 1.1), min_fill: float = 0.0):  # fmt: skip
    """Returns (pos, island, folded, edges): pos (m,3,2) in mm, island id per face, folded edge keys.

    weights = (fold angle, valley fold, colour boundary, edge length): how strongly each argues for a
    cut. The defaults are the log-odds measured on the Paperpokes designers' own unfolds
    (scripts/designer_stats.py). Joining stops at about one piece per tri_per_piece triangles (their
    median is 12), then pieces smaller than min_faces are joined to a neighbour where possible.
    """
    v, f = mesh.verts * mesh.scale, mesh.faces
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
    w_angle, w_valley, w_mat, w_len = weights

    def cost(e: Edge):
        return (
            w_angle * min(math.degrees(e.angle) / 90.0, 1.0)
            + (w_valley if not e.convex and e.angle > math.radians(5) else 0.0)
            + (w_mat if mesh.mats[e.f] != mesh.mats[e.g] else 0.0)
            - w_len * math.log(max(e.length / mean_len, 0.05))
        )

    if keep_seams:
        order = [e for e in edges if e.key in mesh.designer_fold]
        max_faces, area = 10**9, (1e9, 1e9)
    else:
        order = sorted(edges, key=cost)

    island = np.arange(len(f))
    members: dict[int, list[int]] = {i: [i] for i in range(len(f))}
    folded: set[tuple] = set()
    eps = 1e-6 * max(1.0, float(np.ptp(v, axis=0).max()))

    def join(e: Edge) -> bool:
        ia, ib = int(island[e.f]), int(island[e.g])
        if ia == ib or not e.consistent:
            return False
        fa, ka, fb, kb = e.f, e.kf, e.g, e.kg
        if len(members[ia]) < len(members[ib]):  # move the smaller piece
            ia, ib, fa, ka, fb, kb = ib, ia, fb, kb, fa, ka
        ma, mb = members[ia], members[ib]
        if len(ma) + len(mb) > max_faces:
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
        pos[mb] = moved
        island[mb] = ia
        ma.extend(mb)
        del members[ib]
        folded.add(e.key)
        return True

    target = 1 if keep_seams else max(1, round(len(f) / tri_per_piece))
    for e in order:
        if len(members) <= target:
            break
        join(e)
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
                if any(join(e) for e in cands):
                    changed = True
    return pos, island, folded, edges


def mesh_from_dataset(m: dict, scale: float) -> Mesh:
    """Mesh from a dataset/meshes/*.json file (no textures): used to score seams against the designer's."""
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

    def build(face, k, mate, km, h):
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
        a0 = min(math.radians(45), 0.9 * corner_angle(mate, (km + 1) % 3))
        a1 = min(math.radians(45), 0.9 * corner_angle(mate, km))
        cot = 1 / math.tan(max(a0, 0.05)) + 1 / math.tan(max(a1, 0.05))
        h = min(h, 0.98 * length / cot)
        t0 = p0 + d * (h / math.tan(max(a0, 0.05))) + nrm * h
        t1 = p1 - d * (h / math.tan(max(a1, 0.05))) + nrm * h
        return np.array([p0, p1, t1, t0])

    n = 0
    for e in edges:
        if e.key in folded:
            continue
        n += 1
        placed = False
        for h in (width, width * 0.6):
            for face, k, mate, km in ((e.f, e.kf, e.g, e.kg), (e.g, e.kg, e.f, e.kf)):
                poly = build(face, k, mate, km, h)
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
        if not placed:  # no room on either side: glue edge to edge, still numbered
            flaps.append({"id": n, "face": e.f, "k": e.kf, "poly": None, "mate": (e.g, e.kg)})
    return flaps


# ------------------------------------------------------------------ layout and drawing


def layout(pos, island, flaps, page, margin: float, gap: float = 3.0):
    """Place each piece on a page. Returns ({island: (R, t, page index)}, page count)."""
    pts: dict[int, list] = {}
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
        if w > area[0] or (h > w and h <= area[0]):  # lay pieces on their side when that fits
            ang += math.pi / 2
            w, h = h, w
        r = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        boxes.append((isl, r, (p @ r.T).min(0), float(w), float(h)))
    boxes.sort(key=lambda b: -b[4])
    place, shelves = {}, []  # shelves: [page, y, height, x used]
    pages = 0
    for isl, r, lo, w, h in boxes:
        for s in shelves:
            if s[3] + w <= area[0] and h <= s[2]:
                break
        else:
            page_i = pages - 1
            y = max([s[1] + s[2] + gap for s in shelves if s[0] == page_i], default=0.0)
            if pages == 0 or y + h > area[1]:
                pages += 1
                page_i, y = pages - 1, 0.0
            s = [page_i, y, h, 0.0]
            shelves.append(s)
        place[isl] = (r, np.array([margin + s[3], margin + s[1]]) - lo, s[0])
        s[3] += w + gap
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


def dashed(draw: ImageDraw.ImageDraw, a, b, pattern, width):
    length = math.dist(a, b)
    if length < 1e-6:
        return
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    s, i = 0.0, 0
    while s < length:
        e = min(s + pattern[i % len(pattern)], length)
        if i % 2 == 0:
            draw.line(
                [(a[0] + ux * s, a[1] + uy * s), (a[0] + ux * e, a[1] + uy * e)], fill=(0, 0, 0), width=width
            )
        s, i = e, i + 1


def render(mesh: Mesh, pos, island, folded, edges, flaps, place, pages, page, dpi: int, lines=True):
    k = dpi / 25.4
    w_px, h_px = round(page[0] * k), round(page[1] * k)

    def to_px(isl, pts):
        r, t, _ = place[isl]
        q = (np.asarray(pts) @ r.T + t) * k
        q[..., 1] = h_px - q[..., 1]  # y up on paper, so pieces are not mirrored
        return q

    imgs = [np.full((h_px, w_px, 3), 255, np.uint8) for _ in range(pages)]
    texs = [np.asarray(t) if t is not None else None for t in mesh.textures]
    for i in range(len(mesh.faces)):
        isl = int(island[i])
        tex = texs[mesh.mats[i]] if mesh.mats[i] < len(texs) else None
        t = mesh.uvs[i] * (tex.shape[1], tex.shape[0]) if tex is not None else mesh.uvs[i]
        fill_triangle(imgs[place[isl][2]], to_px(isl, pos[i]), tex, t, mesh.colors[mesh.mats[i]])

    out = [Image.fromarray(a) for a in imgs]
    draws = [ImageDraw.Draw(im) for im in out]
    font = ImageFont.load_default(size=max(8, round(1.9 * k)))
    lw = max(1, round(0.18 * k))
    edge_of = {e.key: e for e in edges}
    for i, tri in enumerate(mesh.faces):
        isl = int(island[i])
        d = draws[place[isl][2]]
        p = to_px(isl, pos[i])
        for j in range(3):
            key = tuple(sorted((int(tri[j]), int(tri[(j + 1) % 3]))))
            a, b = tuple(p[j]), tuple(p[(j + 1) % 3])
            if key not in folded:
                d.line([a, b], fill=(0, 0, 0), width=lw)
            elif lines and edge_of[key].f == i and edge_of[key].angle > math.radians(4):
                pat = (2.0 * k, 1.0 * k) if edge_of[key].convex else (2.5 * k, 0.8 * k, 0.5 * k, 0.8 * k)
                dashed(d, a, b, pat, lw)
    for fl in flaps:
        isl = int(island[fl["face"]])
        d = draws[place[isl][2]]
        label = str(fl["id"])
        if fl["poly"] is not None:
            q = to_px(isl, fl["poly"])
            d.polygon([tuple(x) for x in q], fill=(255, 255, 255), outline=(0, 0, 0), width=lw)
            c = q.mean(0)
        else:
            c = to_px(isl, pos[fl["face"]]).mean(0)
        d.text(tuple(c), label, fill=(60, 60, 60), font=font, anchor="mm")
        mf, mk = fl["mate"]
        misl = int(island[mf])
        mp = to_px(misl, pos[mf])
        mid = (mp[mk] + mp[(mk + 1) % 3]) / 2
        inward = mp[(mk + 2) % 3] - mid
        inward = inward / max(np.linalg.norm(inward), 1e-9) * min(2.2 * k, np.linalg.norm(inward) * 0.4)
        draws[place[misl][2]].text(tuple(mid + inward), label, fill=(60, 60, 60), font=font, anchor="mm")
    return out


def run(mesh: Mesh, out_dir: Path | None, name: str, page, margin, max_faces, flap, dpi, keep_seams, lines=True,
        tri_per_piece=12.0, **kw):  # fmt: skip
    area = (page[0] - 2 * margin - 2 * flap, page[1] - 2 * margin - 2 * flap)
    pos, island, folded, edges = unfold(mesh, area, max_faces, keep_seams, tri_per_piece, **kw)
    flaps = make_flaps(mesh, pos, island, folded, edges, flap)
    place, pages = layout(pos, island, flaps, page, margin)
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
        "cuts_without_room_for_a_tab": sum(1 for f in flaps if f["poly"] is None),
    }
    if mesh.designer_fold:  # how closely the cuts match the designer's
        keys = {e.key for e in edges}
        mine, theirs = keys - folded, keys - mesh.designer_fold
        both = len(mine & theirs)
        stats["designer_cut_precision"] = round(both / max(len(mine), 1), 3)
        stats["designer_cut_recall"] = round(both / max(len(theirs), 1), 3)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        imgs = render(mesh, pos, island, folded, edges, flaps, place, pages, page, dpi, lines)
        buf = io.BytesIO()
        imgs[0].save(buf, "PDF", save_all=True, append_images=imgs[1:], resolution=dpi)
        (out_dir / f"{name}.pdf").write_bytes(buf.getvalue())
        imgs[0].save(out_dir / f"{name}_page1.png")
        remap = {isl: n for n, isl in enumerate(ids)}
        (out_dir / f"{name}_unfold.json").write_text(
            json.dumps(
                {
                    "stats": stats,
                    "page_mm": page,
                    "faces": mesh.faces.tolist(),
                    "piece": [remap[int(i)] for i in island],
                    "pos2d_mm": np.round(pos, 3).tolist(),
                    "folded_edges": sorted(folded),
                }
            ),
            "utf-8",
        )
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--page", choices=PAGES, default="a4")
    ap.add_argument("--margin", type=float, default=10.0, help="page margin in mm")
    ap.add_argument("--height-mm", type=float, help="height of the built model (default: designer's scale)")
    ap.add_argument("--max-faces", type=int, default=40, help="most triangles in one piece")
    ap.add_argument("--flap", type=float, default=5.0, help="glue tab width in mm")
    ap.add_argument("--tri-per-piece", type=float, default=12.0, help="aim for this many triangles a piece")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--texture", type=Path, help="texture image for an OBJ")
    ap.add_argument("--keep-seams", action="store_true", help="PDO only: keep the designer's cuts")
    ap.add_argument("--lineless", action="store_true", help="do not draw fold lines")
    a = ap.parse_args()
    if a.model.suffix.lower() == ".pdo":
        mesh = mesh_from_pdo(pdo_format.parse(a.model.read_bytes()))
    else:
        mesh = mesh_from_obj(a.model, a.texture)
    if a.height_mm or mesh.scale == 1.0:
        mesh.scale = (a.height_mm or 150.0) / float(np.ptp(mesh.verts[:, 1]))
    stats = run(mesh, a.out_dir, a.model.stem, PAGES[a.page], a.margin, a.max_faces, a.flap, a.dpi,
                a.keep_seams, not a.lineless, a.tri_per_piece)  # fmt: skip
    for k, v in stats.items():
        print(f"{k:>30}: {v}")


if __name__ == "__main__":
    main()
