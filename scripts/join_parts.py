"""Make one surface out of a model built from parts that pass through each other.

    uv run python -I scripts/join_parts.py IN.obj OUT_DIR --blender EXE [--texture PNG]

A game model is often several closed parts pushed into each other: a limb is a capped tube sunk
into the body, a mouth is a pocket inside the head. Unfolded as it stands, that gives pieces for
surface nobody will ever see and no hint of where a limb meets the body. Here the parts are

  1. cut along every line where two surfaces cross (Blender does this, scripts/blender_cut.py),
  2. stripped of the triangles that cannot be seen from outside,
  3. welded, so the line where a limb enters the body becomes an ordinary edge of one surface,
  4. closed: a slit such as a shut mouth is zipped up, and any hole left is filled in.

The unfolder then treats that line like any other edge: a fold, or a cut with a glue tab.
"""

import argparse
import dataclasses
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unfold as uf  # noqa: E402

HERE = Path(__file__).resolve().parent
DIRECTIONS = 256
SEEN_FROM = 3  # directions a triangle must be seen from to count as outside


def sphere(n: int) -> np.ndarray:
    """n directions spread evenly over the sphere."""
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    r = np.sqrt(1 - z * z)
    a = k * np.pi * (3 - np.sqrt(5))
    return np.stack([r * np.cos(a), r * np.sin(a), z], 1)


def visible(mesh: uf.Mesh, directions: int = DIRECTIONS, seen_from: int = SEEN_FROM) -> np.ndarray:
    """Per triangle: can its outer side be seen from outside the model?

    From a point just above the middle of each triangle, look along many directions; the triangle
    counts as seen when at least `seen_from` of them reach open space without meeting the model.
    """
    tri = mesh.verts[mesh.faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1)
    n /= np.maximum(area, 1e-12)[:, None]
    size = float(np.ptp(mesh.verts, axis=0).max())
    start = tri.mean(1) + n * size * 1e-4
    seen = np.zeros(len(tri), int)
    for d in sphere(directions):
        todo = np.nonzero((seen < seen_from) & (n @ d > 0.08) & (area > 0))[0]
        if not len(todo):
            continue
        u = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        w = np.cross(d, u)
        flat = np.stack([tri @ u, tri @ w], -1)  # (m, 3, 2) the triangles seen along d
        depth = tri @ d
        e1, e2 = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        p = np.stack([start[todo] @ u, start[todo] @ w], -1)
        q = p[:, None, :] - flat[None, :, 0, :]  # (k, m, 2)
        b1 = (q[..., 0] * e2[:, 1] - q[..., 1] * e2[:, 0]) * inv
        b2 = (e1[:, 0] * q[..., 1] - e1[:, 1] * q[..., 0]) * inv
        inside = ok & (b1 >= -1e-7) & (b2 >= -1e-7) & (b1 + b2 <= 1 + 1e-7)
        at = depth[:, 0] + b1 * (depth[:, 1] - depth[:, 0]) + b2 * (depth[:, 2] - depth[:, 0])
        blocked = (inside & (at > (start[todo] @ d)[:, None] + size * 1e-6)).any(1)
        seen[todo[~blocked]] += 1
    return seen >= seen_from


def pick(mesh: uf.Mesh, keep, verts=None, faces=None) -> uf.Mesh:
    """The mesh with only the triangles in keep (and perhaps other vertices and corner numbers)."""
    return uf.Mesh(mesh.verts if verts is None else verts, (mesh.faces if faces is None else faces)[keep],
                   mesh.uvs[keep], mesh.mats[keep], mesh.textures, mesh.colors, scale=mesh.scale,
                   source=None if mesh.source is None else mesh.source[keep])  # fmt: skip


def edge_users(faces: np.ndarray) -> dict[tuple, list]:
    """Edge (low vertex, high vertex) -> [(triangle, corner the edge starts at)]."""
    users: dict[tuple, list] = {}
    for i, f in enumerate(faces):
        for k in range(3):
            users.setdefault(tuple(sorted((int(f[k]), int(f[(k + 1) % 3])))), []).append((i, k))
    return users


def weld(mesh: uf.Mesh, tol: float, only: np.ndarray | None = None, apart=()) -> uf.Mesh:
    """Vertices closer than tol made one; collapsed and repeated triangles go, and so do flaps.

    only: a mark per vertex, to weld just those. apart: vertex pairs (low, high) never to be welded.
    """
    v = mesh.verts
    parent = np.arange(len(v))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    cell = [tuple(c) for c in np.floor(v / max(tol, 1e-12)).astype(np.int64).tolist()]
    grid: dict[tuple, list] = {}
    for i, c in enumerate(cell):
        if only is None or only[i]:
            grid.setdefault(c, []).append(i)
    near = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]
    for i, c in enumerate(cell):
        if only is not None and not only[i]:
            continue
        for o in near:
            for j in grid.get((c[0] + o[0], c[1] + o[1], c[2] + o[2]), ()):
                if j > i and np.linalg.norm(v[i] - v[j]) <= tol and (i, j) not in apart:
                    a, b = find(i), find(j)
                    if a != b:
                        parent[max(a, b)] = min(a, b)
    root = np.array([find(i) for i in range(len(v))])
    used, new = np.unique(root, return_inverse=True)
    faces = new[mesh.faces]
    keep, done = [], {}
    for i, f in enumerate(faces.tolist()):
        k = f.index(min(f))
        key = (f[k], f[(k + 1) % 3], f[(k + 2) % 3])
        if len(set(key)) == 3 and key not in done:
            done[key] = i
            keep.append(i)
    # the same three corners wound both ways is a flap with nothing inside: neither is kept
    flap = {i for key, i in done.items() if (key[0], key[2], key[1]) in done}
    keep = [i for i in keep if i not in flap]
    return pick(mesh, keep, v[used], faces)


def thicken(mesh: uf.Mesh, gap: float) -> uf.Mesh:
    """Paper-thin sheets (a leaf, a fin, a flame) given a back of their own.

    A game draws such a sheet as two triangles on the same three corners, one facing each way.
    As a surface that is no thickness at all, and every edge has four triangles. Here the
    triangles of one side get their own corners, moved `gap` away behind the other side, and a
    narrow wall round the rim makes the sheet a thin closed pocket.
    """
    faces = mesh.faces.tolist()

    def turn(f):
        k = f.index(min(f))
        return (f[k], f[(k + 1) % 3], f[(k + 2) % 3])

    at = {turn(f): i for i, f in enumerate(faces)}
    twin = {i: at[turn(f[::-1])] for i, f in enumerate(faces) if turn(f[::-1]) in at}
    if not twin:
        return mesh
    going: dict[tuple, list] = {}  # directed edge -> the sheet triangles that run along it
    for i in twin:
        for k in range(3):
            going.setdefault((faces[i][k], faces[i][(k + 1) % 3]), []).append(i)
    side: dict[int, int] = {}
    for seed in twin:
        if seed in side:
            continue
        side[seed], side[twin[seed]] = 0, 1
        stack = [seed]
        while stack:
            i = stack.pop()
            for k in range(3):
                for j in going.get((faces[i][(k + 1) % 3], faces[i][k]), ()):  # runs the other way: same side
                    if j != twin[i] and j not in side:
                        side[j], side[twin[j]] = side[i], 1 - side[i]
                        stack.append(j)
                        stack.append(twin[j])
    v = mesh.verts
    back = [i for i in twin if side[i] == 1]
    normal = np.zeros_like(v)
    for i in back:
        a, b, c = v[faces[i]]
        normal[faces[i]] += np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    own: dict[int, int] = {}
    extra = []
    out = mesh.faces.copy()
    for i in back:
        for k in range(3):
            old = faces[i][k]
            if old not in own:
                own[old] = len(v) + len(extra)
                extra.append(v[old] + gap * normal[old])
            out[i, k] = own[old]
    # close the rim: a narrow wall from each edge the front has to itself to the back's copy of it
    front = {i for i in twin if side[i] == 0}
    walls, wall_uv, wall_mat = [], [], []
    for i in front:
        for k in range(3):
            a, b = faces[i][k], faces[i][(k + 1) % 3]
            if any(j in front for j in going.get((b, a), ())):
                continue
            ua, ub = mesh.uvs[i, k], mesh.uvs[i, (k + 1) % 3]
            walls += [(b, a, own[a]), (b, own[a], own[b])]
            wall_uv += [(ub, ua, ua), (ub, ua, ub)]
            wall_mat += [mesh.mats[i]] * 2
    source = mesh.source
    if source is not None and walls:
        source = np.concatenate([source, source.max() + 1 + np.arange(len(walls))])
    if walls:
        out = np.vstack([out, walls])
    return uf.Mesh(np.vstack([v, extra]), out, np.concatenate([mesh.uvs, np.array(wall_uv).reshape(-1, 3, 2)]),
                   np.concatenate([mesh.mats, np.array(wall_mat, int)]), mesh.textures, mesh.colors, scale=mesh.scale,
                   source=source)  # fmt: skip


def mend_slivers(mesh: uf.Mesh, tol: float) -> uf.Mesh:
    """Triangles with no width removed: the corner lying on the long edge is given to the neighbour instead."""
    v = mesh.verts
    faces, uvs = [list(map(int, f)) for f in mesh.faces], [u.copy() for u in mesh.uvs]
    mats = list(mesh.mats)
    source = None if mesh.source is None else list(mesh.source)
    most = 2 * len(faces)  # a knot of slivers can keep splitting each other: stop there
    for _ in range(8):
        if len(faces) > most:
            break
        users = edge_users(np.array(faces))
        gone: set[int] = set()
        for i in range(len(faces)):
            if i in gone:
                continue
            f = faces[i]
            lens = [np.linalg.norm(v[f[(k + 1) % 3]] - v[f[k]]) for k in range(3)]
            k = int(np.argmax(lens))
            a, b, m = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
            t = float((v[m] - v[a]) @ (v[b] - v[a])) / max(lens[k] ** 2, 1e-18)
            others = [(j, kj) for j, kj in users[tuple(sorted((a, b)))] if j != i]
            if not (np.linalg.norm(v[a] + t * (v[b] - v[a]) - v[m]) < tol and 0 < t < 1):
                continue
            if any(j in gone for j, _ in others):
                continue  # next round
            gone.add(i)
            for j, kj in others:
                g, u = faces[j], uvs[j]
                c, tj = g[(kj + 2) % 3], t if g[kj] == a else 1 - t
                um = u[kj] + tj * (u[(kj + 1) % 3] - u[kj])
                for tri, tuv in (([g[kj], m, c], [u[kj], um, u[(kj + 2) % 3]]),
                                 ([m, g[(kj + 1) % 3], c], [um, u[(kj + 1) % 3], u[(kj + 2) % 3]])):  # fmt: skip
                    faces.append(tri)
                    uvs.append(np.array(tuv))
                    mats.append(mats[j])
                    if source is not None:
                        source.append(source[j])
                gone.add(j)
        if not gone:
            break
        keep = [n for n in range(len(faces)) if n not in gone]
        faces, uvs, mats = [faces[n] for n in keep], [uvs[n] for n in keep], [mats[n] for n in keep]
        if source is not None:
            source = [source[n] for n in keep]
    whole = [
        n for n, t in enumerate(faces) if len({int(c) for c in t}) == 3
    ]  # a split can pinch a triangle shut
    faces, uvs, mats = [faces[n] for n in whole], [uvs[n] for n in whole], [mats[n] for n in whole]
    if source is not None:
        source = [source[n] for n in whole]
    return uf.Mesh(v, np.array(faces), np.array(uvs), np.array(mats), mesh.textures, mesh.colors, scale=mesh.scale,
                   source=None if source is None else np.array(source))  # fmt: skip


def simplify_joins(mesh: uf.Mesh, made: np.ndarray, shortest: float) -> uf.Mesh:
    """The lines where parts were cut into each other, with their short segments taken out.

    Cutting leaves a corner wherever an edge of one part pierces a triangle of the other, so a join
    line is many short segments and each would be its own fold or tab. Edges shorter than
    `shortest` that end on such a corner (made: a mark per vertex) are collapsed, shortest first:
    onto the model's own vertex where there is one, otherwise to the middle. A collapse that would
    turn a triangle over is left alone.
    """
    v, faces, made = mesh.verts.copy(), mesh.faces.copy(), made.copy()
    barred: set[tuple] = set()
    for _ in range(len(v)):
        e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], axis=1), axis=0)
        e = e[made[e].any(1)]
        length = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
        done = True
        for n in np.argsort(length):
            if length[n] >= shortest:
                break
            a, b = int(e[n, 0]), int(e[n, 1])
            if (a, b) in barred:
                continue
            to = (v[a] + v[b]) / 2 if made[a] and made[b] else v[b] if made[a] else v[a]
            near = (faces == a).any(1) | (faces == b).any(1)
            stay = near & ~((faces == a).any(1) & (faces == b).any(1))
            was = v[faces[stay]]
            now = was.copy()
            now[(faces[stay] == a) | (faces[stay] == b)] = to
            n0 = np.cross(was[:, 1] - was[:, 0], was[:, 2] - was[:, 0])
            n1 = np.cross(now[:, 1] - now[:, 0], now[:, 2] - now[:, 0])
            cos = (n0 * n1).sum(1) / np.maximum(
                np.linalg.norm(n0, axis=1) * np.linalg.norm(n1, axis=1), 1e-18
            )
            if (cos < 0.3).any():
                barred.add((a, b))
                continue
            v[a] = to
            made[a] = made[a] and made[b]
            faces[faces == b] = a
            done = False
            break
        if done:
            break
    keep = np.array([len(set(f)) == 3 for f in faces.tolist()])
    return weld(pick(mesh, keep, v, faces), 1e-9)


def tidy(mesh: uf.Mesh, short: float, thin: float, reach: float) -> uf.Mesh:
    """The joined surface without its fiddly bits: edges under `short`, and triangles lower than
    `thin` over their longest edge (their shortest edge goes, if it is under `reach`).

    Cutting, zipping and filling leave these all along the lines where parts meet; each would be a
    fold or a tab too small to make. An edge is collapsed to its middle, shortest first, unless
    that would turn a neighbouring triangle over or pinch the surface (the two ends may share no
    neighbour but the corners of the edge's own two triangles).
    """
    v, faces = mesh.verts.copy(), mesh.faces.copy()
    barred: set[tuple] = set()
    for _ in range(4 * len(v)):
        live = np.array([len(set(t)) == 3 for t in faces.tolist()])
        tri = v[faces]
        side = np.stack([np.linalg.norm(tri[:, (k + 1) % 3] - tri[:, k], axis=1) for k in range(3)], 1)
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        low = live & (area / np.maximum(side.max(1), 1e-18) < thin) & (side.min(1) < reach)
        cands = {}
        for i in np.nonzero(live)[0]:
            for k in range(3):
                if side[i, k] < short or (low[i] and k == int(np.argmin(side[i]))):
                    a, b = sorted((int(faces[i, k]), int(faces[i, (k + 1) % 3])))
                    cands[(a, b)] = float(side[i, k])
        done = True
        for (a, b), _length in sorted(cands.items(), key=lambda c: c[1]):
            if (a, b) in barred:
                continue
            has_a, has_b = (faces == a).any(1) & live, (faces == b).any(1) & live
            both = has_a & has_b
            around_a = set(faces[has_a].ravel().tolist()) - {a, b}
            around_b = set(faces[has_b].ravel().tolist()) - {a, b}
            across = set(faces[both].ravel().tolist()) - {a, b}
            stay = (has_a | has_b) & ~both
            to = (v[a] + v[b]) / 2
            was = v[faces[stay]]
            now = was.copy()
            now[(faces[stay] == a) | (faces[stay] == b)] = to
            n0 = np.cross(was[:, 1] - was[:, 0], was[:, 2] - was[:, 0])
            n1 = np.cross(now[:, 1] - now[:, 0], now[:, 2] - now[:, 0])
            cos = (n0 * n1).sum(1) / np.maximum(
                np.linalg.norm(n0, axis=1) * np.linalg.norm(n1, axis=1), 1e-18
            )
            if int(both.sum()) != 2 or (around_a & around_b) != across or (cos < 0.5).any():
                barred.add((a, b))
                continue
            v[a] = to
            faces[faces == b] = a
            done = False
            break
        if done:
            break
    keep = np.array([len(set(t)) == 3 for t in faces.tolist()])
    return weld(pick(mesh, keep, v, faces), 1e-9)


def prune(mesh: uf.Mesh) -> uf.Mesh:
    """Without the stray triangles that hang off an edge two others already share, their far side open."""
    for _ in range(50):
        count = {key: len(u) for key, u in edge_users(mesh.faces).items()}
        keep = []
        for f in mesh.faces:
            c = [count[tuple(sorted((int(f[k]), int(f[(k + 1) % 3]))))] for k in range(3)]
            keep.append(not (min(c) == 1 and max(c) > 2))
        if all(keep):
            break
        mesh = pick(mesh, np.array(keep))
    return mesh


def open_loops(faces: np.ndarray) -> list[list[tuple]]:
    """The open rims as closed loops of (vertex, triangle, corner), each following its triangles' winding."""
    out_of: dict[int, list] = {}
    for u in edge_users(faces).values():
        if len(u) == 1:
            i, k = u[0]
            out_of.setdefault(int(faces[i, k]), []).append((int(faces[i, (k + 1) % 3]), i, k))
    loops = []
    for start in list(out_of):
        while out_of[start]:
            path, where = [], {}
            at = start
            while out_of.get(at):
                nxt, i, k = out_of[at].pop()
                where[at] = len(path)
                path.append((at, i, k))
                if nxt in where:  # came back round: that stretch of the path is a loop
                    loops.append(path[where[nxt] :])
                    for vert, _, _ in path[where[nxt] + 1 :]:
                        del where[vert]
                    del path[where[nxt] :]
                    del where[nxt]
                at = nxt
    return loops


def fill_holes(mesh: uf.Mesh) -> tuple[uf.Mesh, int]:
    """Every open loop closed with triangles coloured like the surface round it. Returns (mesh, loops closed)."""
    v = mesh.verts
    taken = set(edge_users(mesh.faces))
    faces, uvs, mats, count = [], [], [], 0
    for loop in open_loops(mesh.faces):
        if len(loop) < 3:
            continue
        count += 1
        while len(loop) >= 3:  # clip the corner with the shortest way across, until a triangle is left
            n = len(loop)

            def across(k, n=n, loop=loop):
                a, b = loop[k - 1][0], loop[(k + 1) % n][0]
                used = n > 3 and tuple(sorted((a, b))) in taken  # an edge there already: a third sheet
                return (used, np.linalg.norm(v[a] - v[b]))

            k = min(range(n), key=across)
            tri = [loop[(k + 1) % n], loop[k], loop[k - 1]]  # the other way round from the triangles outside
            taken.add(tuple(sorted((tri[0][0], tri[2][0]))))
            if len({int(mesh.mats[i]) for _, i, _ in tri}) == 1:
                uv = [mesh.uvs[i, c] for _, i, c in tri]
            else:  # corners in different textures: one flat colour
                uv = [mesh.uvs[tri[1][1], tri[1][2]]] * 3
            faces.append([c[0] for c in tri])
            uvs.append(uv)
            mats.append(int(mesh.mats[tri[1][1]]))
            del loop[k]
    if not faces:
        return mesh, 0
    source = None
    if mesh.source is not None:  # each filled triangle counts as one of its own
        source = np.concatenate([mesh.source, mesh.source.max() + 1 + np.arange(len(faces))])
    return uf.Mesh(v, np.vstack([mesh.faces, faces]), np.concatenate([mesh.uvs, np.array(uvs)]),
                   np.concatenate([mesh.mats, mats]), mesh.textures, mesh.colors, scale=mesh.scale, source=source), count  # fmt: skip


def parts(faces: np.ndarray) -> np.ndarray:
    """Per triangle, the number of the connected part it belongs to (largest part first)."""
    parent: dict[int, int] = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for f in faces:
        a = find(int(f[0]))
        for k in (1, 2):
            parent[find(int(f[k]))] = a
            a = find(a)
    root = np.array([find(int(f[0])) for f in faces])
    names, inv, count = np.unique(root, return_inverse=True, return_counts=True)
    rank = np.empty(len(names), int)
    rank[np.argsort(-count, kind="stable")] = np.arange(len(names))
    return rank[inv]


def open_edges(faces: np.ndarray) -> tuple[int, int]:
    """(edges with one triangle, edges with more than two)."""
    count = [len(u) for u in edge_users(faces).values()]
    return sum(1 for c in count if c == 1), sum(1 for c in count if c > 2)


SHEET_MM = 1.8  # a part thinner than this from front to back is a sheet of paper, not a volume
SHEET_SIDE_DEG = 60.0  # one side of a sheet runs on across folds flatter than this
SHEET_MIN_MM2 = 100.0  # a side smaller than this is too small to fold over
# How flat a side must be to fold over: the length of its triangles' summed normals over its area
# (1 = flat; a half pipe is 0.64, a skirt round the legs near 0). A panel of a dress (0.70 and 0.74 on
# Gardevoir) is a sheet: its two sides are each cut and closed to their curve, then glued rim to rim.
SHEET_FLAT = 0.65


def flatness(verts: np.ndarray, faces: np.ndarray) -> float:
    """How nearly the triangles face one way: |sum of area normals| / sum of areas (1 = flat)."""
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return float(np.linalg.norm(n.sum(0)) / max(np.linalg.norm(n, axis=1).sum(), 1e-30))


SHEET_SAMPLES = np.array([[1, 1, 1], [3, 1, 1], [1, 3, 1], [1, 1, 3]], float) / np.array([[3], [5], [5], [5]])


def backing(verts: np.ndarray, faces: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """What lies straight behind each triangle within `reach`: (depth (m, 4), triangle (m, 4)).

    From four points of each triangle, looking in through the surface: how far the next surface is
    that faces the other way (within 60 degrees), and which triangle it is; inf and -1 where there
    is none that near.
    """
    tri = verts[faces]
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    n = np.cross(e1, e2)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)
    depth = np.full((len(tri), len(SHEET_SAMPLES)), np.inf)
    who = np.full((len(tri), len(SHEET_SAMPLES)), -1)
    lo, hi = tri.min(1), tri.max(1)
    for i in range(len(tri)):
        d = -n[i]
        near = np.nonzero(((lo <= hi[i] + reach) & (hi >= lo[i] - reach)).all(1) & (n @ d > 0.5))[0]
        near = near[near != i]
        if not len(near):
            continue
        h = np.cross(d, e2[near])
        det = np.einsum("fc,fc->f", e1[near], h)
        ok = np.abs(det) > 1e-18
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        for s, w in enumerate(SHEET_SAMPLES):
            t0 = w @ tri[i] - tri[near, 0]
            u = np.einsum("fc,fc->f", t0, h) * inv
            q = np.cross(t0, e1[near])
            v = (q @ d) * inv
            t = np.einsum("fc,fc->f", e2[near], q) * inv
            hit = ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t > -1e-9) & (t <= reach)
            if hit.any():
                j = np.nonzero(hit)[0][np.argmin(t[hit])]
                depth[i, s], who[i, s] = max(float(t[j]), 0.0), near[j]
    return depth, who


def only_faces(
    mesh: uf.Mesh, keep, faces: np.ndarray | None = None, verts: np.ndarray | None = None
) -> uf.Mesh:
    """The mesh with only the triangles in keep, each keeping its body part and its sheet."""
    return dataclasses.replace(
        mesh,
        verts=mesh.verts if verts is None else verts,
        faces=(mesh.faces if faces is None else faces)[keep],
        uvs=mesh.uvs[keep],
        mats=mesh.mats[keep],
        source=None if mesh.source is None else mesh.source[keep],
        colour=None if mesh.colour is None else mesh.colour[keep],
        part=None if mesh.part is None else np.asarray(mesh.part)[keep],
        sheet=None if mesh.sheet is None else mesh.sheet[keep],
    )


def split_shared(mesh: uf.Mesh) -> uf.Mesh:
    """A sheet's back given edges of its own wherever it runs along an edge of the front.

    A front and a back on the same corners share every edge between two rim corners, and an edge
    can belong to two triangles only. Each such edge of the back is cut at its middle.
    """
    if mesh.sheet is None:
        return mesh
    for _ in range(4 * len(mesh.faces)):
        users = edge_users(mesh.faces)
        found = None
        for key, u in users.items():
            if len(u) > 2 and sum(1 for i, _ in u if mesh.sheet[i] >= 0 and mesh.sheet[i] % 2 == 1) == 2:
                found = (key, [(i, k) for i, k in u if mesh.sheet[i] >= 0 and mesh.sheet[i] % 2 == 1])
                break
        if found is None:
            break
        (a, b), backs = found
        mid = len(mesh.verts)
        verts = np.vstack([mesh.verts, (mesh.verts[a] + mesh.verts[b]) / 2])
        faces, uvs, rows = mesh.faces.copy(), mesh.uvs.copy(), []
        add_f, add_uv = [], []
        for i, k in backs:
            p, q, r = (int(x) for x in np.roll(mesh.faces[i], -k))  # the edge runs p -> q
            up, uq, ur = np.roll(mesh.uvs[i], -k, axis=0)
            faces[i], uvs[i] = [p, mid, r], [up, (up + uq) / 2, ur]
            add_f.append([mid, q, r])
            add_uv.append([(up + uq) / 2, uq, ur])
            rows.append(i)
        extra = np.array(rows)

        def more(x, extra=extra):
            return None if x is None else np.concatenate([np.asarray(x), np.asarray(x)[extra]])

        mesh = dataclasses.replace(mesh, verts=verts, faces=np.vstack([faces, add_f]),
                                   uvs=np.concatenate([uvs, np.array(add_uv)]), mats=more(mesh.mats),
                                   source=more(mesh.source), colour=more(mesh.colour), part=more(mesh.part),
                                   sheet=more(mesh.sheet))  # fmt: skip
    return mesh


def seal_sheets(mesh: uf.Mesh, thick_mm: float = SHEET_MM, min_mm2: float = SHEET_MIN_MM2) -> uf.Mesh:
    """The mesh with its thin sheets marked (mesh.sheet, see thin_sheets) and their rims closed.

    A thin part has a narrow wall round its rim, between the edge of its front and the edge of its
    back. Paper has no such wall: the two sides are one sheet folded over, glued face to face. Each
    wall is closed by moving the back's rim corner onto the front's, so that front and back share
    their outline; where they then share an edge between two rim corners, the back's is split.
    """
    sheet = thin_sheets(mesh, thick_mm, min_mm2)
    if (sheet < 0).all():
        return dataclasses.replace(mesh, sheet=None)
    v = mesh.verts * mesh.scale
    onto = np.arange(len(v))
    for s in range((int(sheet.max()) + 1) // 2):
        front = set(mesh.faces[sheet == 2 * s].ravel().tolist())
        back = set(mesh.faces[sheet == 2 * s + 1].ravel().tolist())
        both = front | back
        for i in np.nonzero(sheet < 0)[0]:
            tri = [int(x) for x in mesh.faces[i]]
            if not (set(tri) <= both and set(tri) & front and set(tri) & back):
                continue  # a wall has corners on the two rims and nowhere else
            for k in range(3):
                a, b = tri[k], tri[(k + 1) % 3]
                if a in back and b in front:
                    a, b = b, a
                crosses = a in front and b in back and a != b and not (a in back and b in front)
                if crosses and np.linalg.norm(v[a] - v[b]) <= 2 * thick_mm:
                    onto[b] = a
    for i in range(len(onto)):  # a corner moved onto one that itself moves
        while onto[onto[i]] != onto[i]:
            onto[i] = onto[onto[i]]
    faces = onto[mesh.faces]
    keep = np.array([len(set(t)) == 3 for t in faces.tolist()])
    return split_shared(only_faces(dataclasses.replace(mesh, sheet=sheet), keep, faces))


def thin_sheets(mesh: uf.Mesh, thick_mm: float = SHEET_MM, min_mm2: float = SHEET_MIN_MM2) -> np.ndarray:
    """Per triangle, the thin sheet it is a side of: 2 * sheet for its front, 2 * sheet + 1 for its
    back, -1 for a triangle of no sheet.

    A leaf, a fin, a feather or a flame is a front and a back lying on each other. A triangle is
    thin where, behind at least three of four points of it, the surface comes back within thick_mm
    facing the other way. Thin triangles joined by folds flatter than SHEET_SIDE_DEG are one side;
    two sides that are each mostly the other's backing, meet round their rim, are each min_mm2
    or more and flat enough (SHEET_FLAT) make a sheet (the larger side is the front). A sheet creased more sharply
    than that comes out as a sheet either side of the crease; a limb with real volume has no
    triangle thin enough, and the thin tip of one has no side large enough.
    """
    out = np.full(len(mesh.faces), -1)
    if not len(mesh.faces):
        return out
    v = mesh.verts * mesh.scale
    depth, who = backing(v, mesh.faces, thick_mm)
    thin = (depth <= thick_mm).sum(1) >= 3
    if not thin.any():
        return out
    edges, _ = uf.find_edges(mesh)
    parent = np.arange(len(mesh.faces))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for e in edges:
        if thin[e.f] and thin[e.g] and e.consistent and e.angle < np.radians(SHEET_SIDE_DEG):
            parent[find(e.f)] = find(e.g)
    side = np.array([find(i) if thin[i] else -1 for i in range(len(parent))])
    tri = v[mesh.faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    behind: dict[int, dict[int, float]] = {}  # side -> the side behind it -> how much of it
    for i in np.nonzero(thin)[0]:
        for j in who[i]:
            if j >= 0 and side[j] >= 0 and side[j] != side[i]:
                votes = behind.setdefault(int(side[i]), {})
                votes[int(side[j])] = votes.get(int(side[j]), 0.0) + area[i] / who.shape[1]
    total = {int(s): float(area[side == s].sum()) for s in np.unique(side[side >= 0])}
    mate = {s: max(votes, key=lambda k: votes[k]) for s, votes in behind.items()}
    # two sides touch where they share a corner, or a triangle of the wall round the rim has a corner on each
    at_corner: dict[int, set] = {}
    for i in np.nonzero(thin)[0]:
        for c in mesh.faces[i]:
            at_corner.setdefault(int(c), set()).add(int(side[i]))
    touching = set()
    for tri3 in mesh.faces.tolist():
        near = set().union(*(at_corner.get(c, set()) for c in tri3))
        touching |= {(a, b) for a in near for b in near if a != b}
    count = 0
    for a in sorted(mate):
        b = mate[a]
        if b <= a or mate.get(b) != a or (a, b) not in touching:
            continue
        if (
            behind[a][b] < 0.5 * total[a]
            or behind[b][a] < 0.5 * total[b]
            or min(total[a], total[b]) < min_mm2
        ):
            continue
        if min(flatness(v, mesh.faces[side == a]), flatness(v, mesh.faces[side == b])) < SHEET_FLAT:
            continue
        front, back = (a, b) if total[a] >= total[b] else (b, a)
        out[side == front] = 2 * count
        out[side == back] = 2 * count + 1
        count += 1
    return out


ROOT_MIN_MM = 4.0  # a card is glued on by the edges this long where it meets the body, or by its longest
CARD_SHELL = 12  # a separate shell of no more triangles than this is a card all over if most of it is
BACK_SEEN_FROM = (
    16  # directions a triangle's back must be seen from to count as a sheet drawn once for both sides
)


def lift_cards(mesh: uf.Mesh, min_area: float) -> tuple[uf.Mesh, list[dict], int]:
    """(the mesh without its flat cards, the cards, triangles turned round).

    A game draws a feather, a wing or a flame as a card with nothing behind it: one layer of
    triangles seen from both sides, or two layers on the same corners facing opposite ways. Cut
    into the rest and closed up, a card becomes a pocket of scraps wherever another card crosses
    it. So cards are taken out here, the rest is joined without them, and add_cards() puts each
    back whole as a sheet to fold over. A card is a connected patch of triangles whose backs can be
    seen from outside (from BACK_SEEN_FROM directions or more) and whose fronts can too, or that
    have a twin on their own corners; patches under min_area (in the mesh's units) stay where they
    are. A triangle whose back is seen but whose front is not faces the wrong way and is turned
    round. Each card: {"verts": (k, 3), "faces": (n, 3) into verts, "uvs": (n, 3, 2), "back_uvs",
    "mats", "back_mats", "part": (n,) or None, "held": edges (a, b) into verts it shares with the rest}.
    """
    faces = mesh.faces.tolist()

    def turn(f):
        k = f.index(min(f))
        return (f[k], f[(k + 1) % 3], f[(k + 2) % 3])

    at = {turn(f): i for i, f in enumerate(faces)}
    twin = {i: at[turn(f[::-1])] for i, f in enumerate(faces) if turn(f[::-1]) in at}
    front = visible(mesh)
    turned = dataclasses.replace(mesh, faces=mesh.faces[:, ::-1].copy())
    back = visible(turned, DIRECTIONS, BACK_SEEN_FROM)
    wrong = back & ~front & np.array([i not in twin for i in range(len(faces))])
    if wrong.any():  # facing the wrong way: turned round, corners and all
        flipped, uvs = mesh.faces.copy(), mesh.uvs.copy()
        flipped[wrong], uvs[wrong] = mesh.faces[wrong][:, ::-1], mesh.uvs[wrong][:, ::-1]
        mesh = dataclasses.replace(mesh, faces=flipped, uvs=uvs)
        faces = mesh.faces.tolist()
    single = back & front & ~wrong & np.array([i not in twin for i in range(len(faces))])
    tri = mesh.verts[mesh.faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    shell = parts(mesh.faces)
    for s in np.unique(shell[single]):  # a small shell mostly seen from behind is a card all over
        if (shell == s).sum() <= CARD_SHELL and area[single & (shell == s)].sum() >= 0.5 * area[
            shell == s
        ].sum():
            single |= (shell == s) & ~wrong & np.array([i not in twin for i in range(len(faces))])
    going: dict[tuple, list] = {}  # directed edge -> the card triangles that run along it
    is_card = np.array([bool(single[i]) or i in twin for i in range(len(faces))])
    for i in np.nonzero(is_card)[0]:
        for k in range(3):
            going.setdefault((faces[i][k], faces[i][(k + 1) % 3]), []).append(int(i))
    side: dict[int, int] = {}  # 0: a card's front; 1: the twin behind it
    group: dict[int, int] = {}
    for seed in np.nonzero(is_card)[0].tolist():
        if seed in side:
            continue
        side[seed], group[seed] = 0, seed
        if seed in twin:
            side[twin[seed]], group[twin[seed]] = 1, seed
        stack = [seed]
        while stack:
            i = stack.pop()
            for k in range(3):
                for j in going.get((faces[i][(k + 1) % 3], faces[i][k]), ()):  # runs the other way: same side
                    if j not in side and j != twin.get(i):
                        side[j], group[j] = side[i], seed
                        if j in twin:
                            side[twin[j]], group[twin[j]] = 1 - side[i], seed
                            stack.append(twin[j])
                        stack.append(j)
    users = edge_users(mesh.faces)
    cards, gone = [], np.zeros(len(faces), bool)
    for seed in sorted(set(group.values())):
        fronts = [i for i, g in group.items() if g == seed and side[i] == 0]
        if (
            not fronts
            or area[fronts].sum() < min_area
            or flatness(mesh.verts, mesh.faces[fronts]) < SHEET_FLAT
        ):
            continue
        if max(len(u) for u in edge_users(mesh.faces[fronts]).values()) > 2:
            continue  # three layers meet along an edge: not one sheet of paper
        ids = sorted({c for i in fronts for c in faces[i]})
        local = {c: n for n, c in enumerate(ids)}
        back_uvs, back_mats = [], []
        for i in fronts:
            j = twin.get(i)
            if j is None:
                back_uvs.append(mesh.uvs[i])
                back_mats.append(mesh.mats[i])
            else:  # the twin's own picture, corner for corner
                back_uvs.append([mesh.uvs[j][faces[j].index(c)] for c in faces[i]])
                back_mats.append(mesh.mats[j])
        mine = set(fronts) | {twin[i] for i in fronts if i in twin}
        held = set()
        for i in fronts:
            for k in range(3):
                a, b = faces[i][k], faces[i][(k + 1) % 3]
                if any(j not in mine for j, _ in users[tuple(sorted((a, b)))]):
                    held.add(tuple(sorted((local[a], local[b]))))
        cards.append({
            "verts": mesh.verts[ids], "faces": np.array([[local[c] for c in faces[i]] for i in fronts]),
            "uvs": mesh.uvs[fronts], "back_uvs": np.array(back_uvs), "mats": mesh.mats[fronts],
            "back_mats": np.array(back_mats), "part": None if mesh.part is None else np.asarray(mesh.part)[fronts],
            "held": held,
        })  # fmt: skip
        gone[sorted(mine)] = True
    if gone.all():  # nothing but cards: leave the model as it is
        return mesh, [], int(wrong.sum())
    return only_faces(mesh, ~gone), cards, int(wrong.sum())


def ray_hits(tri: np.ndarray, origin: np.ndarray, d: np.ndarray) -> np.ndarray:
    """How far along d from origin each triangle (m, 3, 3) is met; inf where it is not."""
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    h = np.cross(d, e2)
    det = np.einsum("fc,fc->f", e1, h)
    ok = np.abs(det) > 1e-18
    inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
    t0 = origin - tri[:, 0]
    u = np.einsum("fc,fc->f", t0, h) * inv
    q = np.cross(t0, e1)
    w = (q @ d) * inv
    t = np.einsum("fc,fc->f", e2, q) * inv
    return np.where(ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 0), t, np.inf)


def inside(tri: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Per point: is it inside the closed surface tri (m, 3, 3)? Two of three looks have to say so."""
    looks = np.array([[0.3, 0.9, 0.31], [-0.82, 0.21, 0.53], [0.11, -0.4, -0.91]])
    looks /= np.linalg.norm(looks, axis=1, keepdims=True)
    votes = np.zeros(len(points), int)
    for d in looks:
        votes += np.array([int(np.isfinite(ray_hits(tri, p, d)).sum()) % 2 for p in points])
    return votes >= 2


FAN_CARDS = 3  # so many cards that pass through each other and start from one spot are a fan
FAN_ROOT_MM = 6.0  # how near that spot the middle line of each has to pass
FAN_REACH = 0.5  # two feathers of one piece lie far enough apart to be clear of each other beyond this share of their length
FAN_SPAN_DEG = 60.0  # the most one piece of a fan opens to: its back fits beside it on a page
FAN_GAP_DEG = 45.0  # neighbours in a piece are no further apart than this
FAN_TURN_DEG = 60.0  # nor is a feather creased along its middle more sharply than this
FAN_HUB_MM = 2.0  # a fan starts this far from the spot its feathers start from


def clip_convex(pts: np.ndarray, attrs: np.ndarray, normal: np.ndarray, offset: float):
    """The part of a convex polygon (k, 2) where normal . p <= offset, its corners' attributes (k, m) with it."""
    side = pts @ normal - offset
    side[np.abs(side) < 1e-12 * max(1.0, float(np.abs(pts).max()))] = 0.0
    out_p, out_a = [], []
    for k in range(len(pts)):
        j = (k + 1) % len(pts)
        if side[k] <= 0:
            out_p.append(pts[k])
            out_a.append(attrs[k])
        if side[k] * side[j] < 0:
            t = side[k] / (side[k] - side[j])
            out_p.append(pts[k] + t * (pts[j] - pts[k]))
            out_a.append(attrs[k] + t * (attrs[j] - attrs[k]))
    return np.array(out_p).reshape(-1, 2), np.array(out_a).reshape(len(out_p), -1)


def ears(pts: np.ndarray, tiny: float) -> list[tuple]:
    """Triangles of a convex polygon that may have corners along its sides, none of them flat."""
    ring, out = list(range(len(pts))), []
    while len(ring) >= 3:
        p = pts[ring]
        q = np.roll(p, -1, axis=0)
        whole = float((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum())  # twice the area still to cut up
        best, most = None, tiny
        for n in range(len(ring)):
            a, b, c = pts[ring[n - 1]], pts[ring[n]], pts[ring[(n + 1) % len(ring)]]
            area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if area > most and (len(ring) == 3 or area < whole - tiny):  # never leaving corners in a line
                best, most = n, area
        if best is None:
            break
        out.append((ring[best - 1], ring[best], ring[(best + 1) % len(ring)]))
        del ring[best]
    return out


def fan_cards(cards: list[dict], mm: float) -> tuple[list[dict], int]:
    """(the cards, with each fan of cards that cross made into a few pieces; how many such pieces).

    A tail drawn as a spray of feathers from one spot (Ho-Oh's: 25 from a space 10 mm across)
    cannot be built from whole cards: each passes through a dozen others near the root. It is made
    as a paper modeller makes a tassel. Feathers whose middle lines lie FAN_REACH apart or more
    (far enough to clear each other beyond that share of their length) are strung into a chain,
    nearest first, no wider than FAN_SPAN_DEG; a chain is one piece (fan_piece): a flat fan with
    the feathers as lobes, neighbours joined from the root out to where they clear each other and
    each trimmed there to its own side of the line half-way between them, which is where the
    other hid it anyway. Feathers too close together to share a piece go to different pieces, which lie
    over each other as the feathers did. Every feather keeps its middle line (moved onto the
    common spot), its length and its picture, and is turned about its middle line to lie in the fan.
    Lengths in the cards' own units, mm of them to a millimetre.
    """
    if len(cards) < FAN_CARDS:
        return cards, 0
    frames = []
    for card in cards:
        v, f = card["verts"], card["faces"]
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]).sum(0)
        n /= max(float(np.linalg.norm(n)), 1e-30)
        centre = v.mean(0)
        axis = np.linalg.svd(v - centre)[2][0]
        axis = axis - (axis @ n) * n
        frames.append((centre, axis / max(float(np.linalg.norm(axis)), 1e-30), n))
    tris = [card["verts"][card["faces"]] for card in cards]
    lo = np.array([t.min((0, 1)) for t in tris])
    hi = np.array([t.max((0, 1)) for t in tris])

    def through(a, b):  # does an edge of card a pass through card b?
        return any(
            (ray_hits(tris[b], t[k], t[(k + 1) % 3] - t[k]) < 1).any() for t in tris[a] for k in range(3)
        )

    group = list(range(len(cards)))

    def find(a):
        while group[a] != a:
            group[a] = group[group[a]]
            a = group[a]
        return a

    for a in range(len(cards)):
        for b in range(a + 1, len(cards)):
            if (lo[a] <= hi[b]).all() and (lo[b] <= hi[a]).all() and (through(a, b) or through(b, a)):
                group[find(a)] = find(b)
    out, gone = [], set()
    for g in sorted(set(find(a) for a in range(len(cards)))):
        fan = [a for a in range(len(cards)) if find(a) == g]
        apex = None
        for _ in range(2):  # the spot nearest every middle line, then again without those that miss it
            if len(fan) < FAN_CARDS:
                break
            m, rhs = np.zeros((3, 3)), np.zeros(3)
            for a in fan:
                q = np.eye(3) - np.outer(frames[a][1], frames[a][1])
                m += q
                rhs += q @ frames[a][0]
            if np.linalg.cond(m) > 1e6:
                fan = []
                break
            apex = np.linalg.solve(m, rhs)
            kept = []
            for a in fan:
                centre, axis, _ = frames[a]
                along = (cards[a]["verts"] - apex) @ axis
                if abs(along.min()) > abs(along.max()):
                    along = -along
                miss = np.linalg.norm((centre - apex) - ((centre - apex) @ axis) * axis)
                if miss <= FAN_ROOT_MM * mm and along.min() < 0.25 * along.max():
                    kept.append(a)
            fan = kept
        if len(fan) < FAN_CARDS or apex is None:
            continue
        lobes: dict[int, dict[str, Any]] = {}
        for a in fan:  # each feather's middle line from the spot outwards, its length and its width
            centre, axis, n = frames[a]
            if (centre - apex) @ axis < 0:
                axis = -axis
            x = (cards[a]["verts"] - apex) @ axis
            y = (cards[a]["verts"] - centre) @ np.cross(n, axis)
            room = float(np.arctan(np.ptp(y) / 2 / max(FAN_REACH * x.max(), 1e-30)))
            lobes[a] = {"axis": axis, "n": n, "x": x, "y": y, "room": room}
        middle = np.sum([lb["axis"] for lb in lobes.values()], axis=0)

        def apart(a, b, lobes=lobes):
            return float(np.arccos(np.clip(lobes[a]["axis"] @ lobes[b]["axis"], -1, 1)))

        def bend(
            a, b, c, lobes=lobes
        ):  # how sharply a chain through a, b and c would crease b along its middle
            p, q = np.cross(lobes[a]["axis"], lobes[b]["axis"]), np.cross(lobes[b]["axis"], lobes[c]["axis"])
            size = float(np.linalg.norm(p) * np.linalg.norm(q))
            return float(np.arccos(np.clip(p @ q / size, -1, 1))) if size > 1e-12 else np.pi

        left = set(lobes)
        while left:
            slope = {a: float(lobes[a]["axis"] @ middle) for a in left}
            chain = [min(sorted(left), key=lambda a: slope[a])]  # the outermost left
            left.discard(chain[0])
            span = 0.0
            for end, before in ((-1, -2), (0, 1)):  # grown at its tail, then at its head
                while True:
                    tip = chain[end]
                    fit = [
                        b for b in sorted(left)
                        if lobes[tip]["room"] + lobes[b]["room"] <= apart(tip, b) <= np.radians(FAN_GAP_DEG)
                        and span + apart(tip, b) <= np.radians(FAN_SPAN_DEG)
                        and (len(chain) < 2 or bend(chain[before], tip, b) <= np.radians(FAN_TURN_DEG))
                    ]  # fmt: skip
                    if not fit:
                        break
                    b = min(fit, key=lambda b: apart(tip, b))  # noqa: B023
                    span += apart(tip, b)
                    left.discard(b)
                    chain.insert(len(chain) if end else 0, b)
            if len(chain) >= 2:
                out.append(fan_piece(cards, lobes, chain, apex, mm))
                gone |= set(chain)
    return [card for a, card in enumerate(cards) if a not in gone] + out, len(out)


def fan_piece(
    cards: list[dict], lobes: dict[int, Any], chain: list[int], apex: np.ndarray, mm: float
) -> dict:
    """One card from a chain of feathers of a fan (see fan_cards), which start at apex.

    Laid flat, the feathers' middle lines leave the apex as far apart as they are on the model;
    each feather is cut off along the line half-way to its neighbour, where the two are joined, and
    FAN_HUB_MM from the apex. On the model the piece is the cone of flat faces through the middle
    lines, so a feather between two others is creased along its middle and one at an end is flat.
    """
    tiny = 1e-4 * mm
    # cut off where the last of its feathers begins, so that all begin on one line
    hub = max(
        FAN_HUB_MM * mm,
        max(float(lobes[a]["x"][lobes[a]["x"] < 0.25 * lobes[a]["x"].max()].max()) for a in chain),
    )
    side: list[
        Any
    ] = []  # per feather: (half the angle to the one before, to the one after; the way to each, square to its middle)
    for n, a in enumerate(chain):
        axis = lobes[a]["axis"]
        half: list[Any] = [None, None]
        way: list[Any] = [None, None]
        for k, m in enumerate((n - 1, n + 1)):
            if 0 <= m < len(chain):
                other = lobes[chain[m]]["axis"]
                half[k] = float(np.arccos(np.clip(axis @ other, -1, 1))) / 2
                way[k] = other - (other @ axis) * axis
                way[k] /= np.linalg.norm(way[k])
        way = [-way[1] if way[0] is None else way[0], -way[0] if way[1] is None else way[1]]
        side.append((half, way))
    polys: list[
        Any
    ] = []  # [feather, corners (k, 2), their pictures front and back (k, 4), the triangle they came from, crease per corner]
    for n, a in enumerate(chain):
        lb, card = lobes[a], cards[a]
        half, way = side[n]
        turn = (
            1.0 if lb["n"] @ np.cross(lb["axis"], way[1]) >= 0 else -1.0
        )  # which way round it lies nearest as it was
        flat = np.column_stack([lb["x"], lb["y"] * turn])
        for k, f in enumerate(card["faces"].tolist()):
            pts, attrs = flat[f], np.column_stack([card["uvs"][k], card["back_uvs"][k]])
            if turn < 0:  # seen from the other side: the back's picture is in front
                pts, attrs = pts[::-1], attrs[::-1][:, [2, 3, 0, 1]]
            pts, attrs = clip_convex(pts, attrs, np.array([-1.0, 0.0]), -hub)
            for angle, sign in ((half[0], -1.0), (half[1], 1.0)):
                if angle is not None and len(pts) >= 3:
                    pts, attrs = clip_convex(
                        pts, attrs, np.array([-np.sin(angle), sign * np.cos(angle)]), 0.0
                    )
            halves = [(pts, attrs)]
            if half[0] is not None and half[1] is not None and len(pts) >= 3:  # creased along its middle
                halves = [clip_convex(pts, attrs, np.array([0.0, s]), 0.0) for s in (1.0, -1.0)]
            for pts, attrs in halves:
                if len(pts) < 3:
                    continue
                on = np.full(
                    len(pts), -1
                )  # the join each corner lies on: n - 1 before this feather, n after it
                for angle, sign, which in ((half[0], -1.0, n - 1), (half[1], 1.0, n)):
                    if angle is not None:
                        on[np.abs(pts @ np.array([-np.sin(angle), sign * np.cos(angle)])) < tiny] = which
                polys.append([n, pts, attrs, k, on])

    radii: dict[int, list] = {}  # along each join, how far out its corners are, in steps of tiny

    def reach(p, c):  # how far along join c this corner is: as one already there, if as good as there
        r = round(float(np.linalg.norm(p)) / tiny)
        near = [x for x in radii.setdefault(c, []) if abs(x - r) <= 500]
        if not near:
            radii[c].append(r)
        return near[0] if near else r

    for _, pts, _, _, on in polys:
        for p, c in zip(pts, on, strict=True):
            if c >= 0:
                reach(p, int(c))
    verts, ids, faces, uvs, back_uvs, mats, back_mats, part, held = [], {}, [], [], [], [], [], [], set()
    for n, pts, attrs, k, on in polys:
        lb, card = lobes[chain[n]], cards[chain[n]]
        half, way = side[n]
        ring_p, ring_a, ring_on, ring_r = [], [], [], []
        for i in range(len(pts)):  # a corner on a join wherever the neighbouring feather has one there
            j = (i + 1) % len(pts)
            ring_p.append(pts[i])
            ring_a.append(attrs[i])
            ring_on.append(int(on[i]))
            ring_r.append(reach(pts[i], int(on[i])) if on[i] >= 0 else 0)
            if on[i] >= 0 and on[i] == on[j]:
                r0, r1 = reach(pts[i], int(on[i])), reach(pts[j], int(on[i]))
                for r in sorted(
                    (r for r in radii[int(on[i])] if min(r0, r1) < r < max(r0, r1)), reverse=r0 > r1
                ):
                    t = (r - r0) / (r1 - r0)
                    ring_p.append(pts[i] + t * (pts[j] - pts[i]))
                    ring_a.append(attrs[i] + t * (attrs[j] - attrs[i]))
                    ring_on.append(int(on[i]))
                    ring_r.append(r)
        ring_p, ring_a = np.array(ring_p), np.array(ring_a)
        corner = []
        for p, c, r in zip(ring_p, ring_on, ring_r, strict=True):
            if c >= 0:
                key = ("join", c, r)
                angle = half[1] if c == n else half[0]
                where = apex + key[2] * tiny * (
                    np.cos(angle) * lb["axis"] + np.sin(angle) * way[1 if c == n else 0]
                )
            else:
                key = (n, round(float(p[0]) / tiny), round(float(p[1]) / tiny))
                where = apex + p[0] * lb["axis"] + abs(p[1]) * way[1 if p[1] >= 0 else 0]
            if key not in ids:
                ids[key] = len(verts)
                verts.append(where)
            corner.append(ids[key])
        for tri in ears(ring_p, tiny * tiny):
            if len({corner[i] for i in tri}) < 3:
                continue
            faces.append([corner[i] for i in tri])
            uvs.append(ring_a[list(tri), :2])
            back_uvs.append(ring_a[list(tri), 2:])
            flipped = lb["n"] @ np.cross(lb["axis"], way[1]) < 0
            mats.append(card["back_mats"][k] if flipped else card["mats"][k])
            back_mats.append(card["mats"][k] if flipped else card["back_mats"][k])
            part.append(-1 if card["part"] is None else int(card["part"][k]))
            for i in range(3):
                p, q = tri[i], tri[(i + 1) % 3]
                if abs(ring_p[p][0] - hub) < tiny and abs(ring_p[q][0] - hub) < tiny:
                    held.add(tuple(sorted((corner[p], corner[q]))))
    if held:  # glued on by the longest edge of its narrow end: tabs on the rest would only be in the way
        held = {max(sorted(held), key=lambda e: float(np.linalg.norm(verts[e[0]] - verts[e[1]])))}
    return {
        "verts": np.array(verts), "faces": np.array(faces), "uvs": np.array(uvs), "back_uvs": np.array(back_uvs),
        "mats": np.array(mats), "back_mats": np.array(back_mats),
        "part": None if any(cards[a]["part"] is None for a in chain) else np.array(part), "held": held,
    }  # fmt: skip


def add_cards(mesh: uf.Mesh, cards: list[dict], min_area: float) -> tuple[uf.Mesh, int]:
    """(the joined surface with each card of lift_cards() put back as a sheet to fold over, how many).

    A card is trimmed where it enters the body: a corner inside the surface goes, and each edge
    from a corner outside to one inside ends where it first meets the surface. What is left gets a
    back on the same corners (the twin's picture, or its own again), so front and back share their
    whole outline and nothing else; mesh.sheet numbers them and mesh.sheet_root holds the edges
    along which the card met the body: where it was trimmed, or an edge it shared with the rest.
    Cards do not trim each other: where two cross, the builder has two sheets of paper. A card left
    with less than min_area is dropped. The card's body part is that of its own triangles when
    the mesh's names cover it, otherwise that of the body triangle nearest its root.
    """
    if not cards:
        return mesh, 0
    body = mesh.verts[mesh.faces]
    mid = body.mean(1)
    verts, faces, uvs, mats = [mesh.verts], [mesh.faces], [mesh.uvs], [mesh.mats]
    sheet = [np.full(len(mesh.faces), -1) if mesh.sheet is None else mesh.sheet]
    part = [] if mesh.part is None else [np.asarray(mesh.part)]
    count = 0 if mesh.sheet is None else (int(mesh.sheet.max()) + 1) // 2
    first, base, roots = count, len(mesh.verts), set(mesh.sheet_root)
    for card in cards:
        v, into = [p for p in card["verts"]], inside(body, card["verts"])
        for _ in range(
            len(v)
        ):  # a corner counted inside with no surface between it and one outside is outside
            moved = False
            for f in card["faces"].tolist():
                for a, b in (
                    (f[0], f[1]),
                    (f[1], f[2]),
                    (f[2], f[0]),
                    (f[1], f[0]),
                    (f[2], f[1]),
                    (f[0], f[2]),
                ):
                    if not into[a] and into[b] and not (ray_hits(body, v[a], v[b] - v[a]) < 1).any():
                        into[b], moved = False, True
            if not moved:
                break
        made: dict[tuple, tuple[int, float]] = {}
        chord: set[tuple] = set()
        f2, uv2, buv2, m2, bm2, own = [], [], [], [], [], []

        def cross(
            a, b, v=v, made=made
        ):  # the corner where the edge from a (outside) to b (inside) meets the body
            if (a, b) not in made:
                d = v[b] - v[a]
                t = ray_hits(body, v[a], d)
                t = float(t.min()) if np.isfinite(t.min()) and t.min() < 1 else 0.5
                made[a, b] = (len(v), t)
                v.append(v[a] + t * d)
            return made[a, b]

        for n, f in enumerate(card["faces"].tolist()):
            poly = []  # (corner, its place in the front's picture, in the back's)
            for k in range(3):
                a, b = f[k], f[(k + 1) % 3]
                if not into[a]:
                    poly.append((a, card["uvs"][n][k], card["back_uvs"][n][k]))
                if into[a] != into[b]:
                    lo, hi = (k, (k + 1) % 3) if not into[a] else ((k + 1) % 3, k)
                    c, t = cross(f[lo], f[hi])
                    poly.append((c, card["uvs"][n][lo] + t * (card["uvs"][n][hi] - card["uvs"][n][lo]),
                                 card["back_uvs"][n][lo] + t * (card["back_uvs"][n][hi] - card["back_uvs"][n][lo])))  # fmt: skip
            new = [c for c, _, _ in poly if c >= len(card["verts"])]
            if len(new) == 2:
                chord.add(tuple(sorted(new)))
            for k in range(1, len(poly) - 1):
                f2.append([poly[0][0], poly[k][0], poly[k + 1][0]])
                uv2.append([poly[0][1], poly[k][1], poly[k + 1][1]])
                buv2.append([poly[0][2], poly[k][2], poly[k + 1][2]])
                m2.append(card["mats"][n])
                bm2.append(card["back_mats"][n])
                own.append(-1 if card["part"] is None else int(card["part"][n]))
        if not f2:
            continue
        v, f2 = np.array(v), np.array(f2)
        t3 = v[f2]
        if (
            np.linalg.norm(np.cross(t3[:, 1] - t3[:, 0], t3[:, 2] - t3[:, 0]), axis=1) < 1e-9 * min_area
        ).any():
            continue  # trimmed to a sliver somewhere: not a card worth having
        held = {key for key in card["held"] if not into[key[0]] and not into[key[1]]}
        for piece in np.unique(pieces := parts(f2)):  # trimming can leave a card in two
            sel = np.nonzero(pieces == piece)[0]
            t3 = v[f2[sel]]
            if (
                np.linalg.norm(np.cross(t3[:, 1] - t3[:, 0], t3[:, 2] - t3[:, 0]), axis=1).sum() / 2
                < min_area
            ):
                continue
            ids = sorted(set(f2[sel].ravel().tolist()))
            local = {c: base + n for n, c in enumerate(ids)}
            fr = np.array([[local[c] for c in f] for f in f2[sel].tolist()])
            verts.append(v[ids])
            faces += [fr, fr[:, ::-1]]
            uvs += [np.array(uv2)[sel], np.array(buv2)[sel][:, ::-1]]
            mats += [np.array(m2)[sel], np.array(bm2)[sel]]
            sheet += [np.full(len(sel), 2 * count), np.full(len(sel), 2 * count + 1)]
            root = {tuple(sorted((local[a], local[b]))) for a, b in chord | held if a in local and b in local}
            if root:  # edges too short to carry a tab are no help where a longer one holds the card
                length = {
                    key: float(np.linalg.norm(v[ids[key[0] - base]] - v[ids[key[1] - base]])) for key in root
                }
                enough = min(ROOT_MIN_MM * float(np.sqrt(min_area / SHEET_MIN_MM2)), max(length.values()))
                root = {key for key in root if length[key] >= enough}
            roots |= root
            if mesh.part is not None:
                p = np.bincount([own[i] for i in sel if own[i] >= 0] or [0]).argmax()
                if card["part"] is None or (mesh.part_names is not None and p >= len(mesh.part_names)):
                    ends = np.array([v[c] for key in chord | held for c in key if c in local] or v[ids])
                    p = np.asarray(mesh.part)[np.argmin(np.linalg.norm(mid - ends.mean(0), axis=1))]
                part += [np.full(2 * len(sel), int(p))]
            base += len(ids)
            count += 1
    if count == first:
        return mesh, 0
    n_new = sum(len(f) for f in faces[1:])
    source = (
        None
        if mesh.source is None
        else np.concatenate([mesh.source, mesh.source.max() + 1 + np.arange(n_new)])
    )
    out = dataclasses.replace(
        mesh, verts=np.vstack(verts), faces=np.vstack(faces), uvs=np.concatenate(uvs), mats=np.concatenate(mats),
        source=source, part=np.concatenate(part) if part else None, sheet=np.concatenate(sheet), sheet_root=roots,
        colour=None,
    )  # fmt: skip
    return split_shared(out), count - first


SLOT_MIN_MM = 3.0  # two sheets that cross for less than this are left to the builder


def tri_cross(a: np.ndarray, b: np.ndarray):
    """The stretch along which two triangles (3, 3) pass through each other: (end, end), or None."""
    na, nb = np.cross(a[1] - a[0], a[2] - a[0]), np.cross(b[1] - b[0], b[2] - b[0])
    along = np.cross(na, nb)
    size = float(np.linalg.norm(along))
    if size <= 1e-9 * float(np.linalg.norm(na) * np.linalg.norm(nb)):
        return None
    along /= size
    spans = []
    for tri, normal, at in ((a, nb, b[0]), (b, na, a[0])):
        side = (tri - at) @ normal
        pts = []
        for k in range(3):
            j = (k + 1) % 3
            if side[k] == 0:
                pts.append(tri[k])
            elif side[k] * side[j] < 0:
                pts.append(tri[k] + side[k] / (side[k] - side[j]) * (tri[j] - tri[k]))
        if len(pts) < 2:
            return None
        spans.append((pts[0], sorted(float(p @ along) for p in pts)))
    origin = spans[0][0]
    lo, hi = max(spans[0][1][0], spans[1][1][0]), min(spans[0][1][-1], spans[1][1][-1])
    if hi <= lo:
        return None
    base = origin - (origin @ along) * along
    return base + lo * along, base + hi * along


def sheet_slots(mesh: uf.Mesh) -> uf.Mesh:
    """Slots where two sheets pass through each other: mesh.sheet_slot filled in.

    Two cards of paper that cross are each cut along the line where they cross, one from one end
    of it to the middle and the other from the other end, and slid into each other. The end a
    sheet is cut from is the one where its own outline is; a sheet that stops short of both ends
    (it passes right through the other) is not cut and the other gets a slit the whole way. Only
    the fronts are looked at and marked: the slot is cut through both layers once the piece is
    folded over. Crossings shorter than SLOT_MIN_MM are left out. mesh.sheet_slot is
    {front triangle: [(end, end)]}, the ends points in space on that triangle in the mesh's units.
    """
    if mesh.sheet is None or (mesh.sheet < 0).all():
        return mesh
    v = mesh.verts * mesh.scale
    fronts = {s: np.nonzero(mesh.sheet == 2 * s)[0] for s in range((int(mesh.sheet.max()) + 1) // 2)}
    fronts = {s: f for s, f in fronts.items() if len(f)}
    box = {s: (v[mesh.faces[f]].min((0, 1)), v[mesh.faces[f]].max((0, 1))) for s, f in fronts.items()}
    corners = {s: set(mesh.faces[f].ravel().tolist()) for s, f in fronts.items()}
    slots: dict[int, list] = {}
    order = sorted(fronts)
    for n, a in enumerate(order):
        for b in order[n + 1 :]:
            if (box[a][0] > box[b][1]).any() or (box[b][0] > box[a][1]).any() or corners[a] & corners[b]:
                continue
            found = []  # (face of a, face of b, end, end)
            for i in fronts[a]:
                for j in fronts[b]:
                    got = tri_cross(v[mesh.faces[i]], v[mesh.faces[j]])
                    if got is not None:
                        found.append((int(i), int(j), got[0], got[1]))
            if not found:
                continue
            ends = np.array([p for _, _, p, _ in found] + [q for _, _, _, q in found])
            centre = ends.mean(0)
            along = np.linalg.svd(ends - centre)[2][0]
            t = (ends - centre) @ along
            lo, hi = float(t.min()), float(t.max())
            if hi - lo < SLOT_MIN_MM:
                continue

            def stops(s, where):  # does sheet s stop short of this point of the line?
                tri = v[mesh.faces[fronts[s]]]
                normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).sum(0)
                normal /= max(float(np.linalg.norm(normal)), 1e-30)
                return not np.isfinite(ray_hits(tri, where - normal, 2 * normal)).any()

            step = min(1.0, 0.25 * (hi - lo))
            beyond = [centre + (lo - step) * along, centre + (hi + step) * along]
            a_ends, b_ends = [stops(a, p) for p in beyond], [stops(b, p) for p in beyond]
            mid = (lo + hi) / 2
            if all(a_ends) and not all(b_ends):
                cut = {a: None, b: (lo, hi)}  # a passes right through b
            elif all(b_ends) and not all(a_ends):
                cut = {a: (lo, hi), b: None}
            elif (a_ends[0] and not b_ends[0]) or (b_ends[1] and not a_ends[1]):
                cut = {a: (lo, mid), b: (mid, hi)}
            else:
                cut = {a: (mid, hi), b: (lo, mid)}
            for i, j, p, q in found:
                tp, tq = sorted((float((p - centre) @ along), float((q - centre) @ along)))
                for face, s in ((i, a), (j, b)):
                    part = cut[s]
                    if part is None or min(tq, part[1]) - max(tp, part[0]) <= 1e-6:
                        continue
                    two = [
                        p + (x - float((p - centre) @ along)) * along
                        for x in (max(tp, part[0]), min(tq, part[1]))
                    ]
                    slots.setdefault(face, []).append((two[0] / mesh.scale, two[1] / mesh.scale))
    return dataclasses.replace(mesh, sheet_slot=slots)


def merge_sheets(mesh: uf.Mesh) -> uf.Mesh:
    """Thin sheets that carry on into each other made one sheet, so one piece to fold over.

    A game draws a long feather as a row of thin boxes, some of them inside out; each comes out of
    thin_sheets() as a sheet of its own. Two sheets are one where a side of one runs on into a
    side of the other across an edge only those two triangles share, flatter than SHEET_SIDE_DEG
    once both face the same way. The second is turned to face as the first does, and its front is
    the side that carries on from the first's front.
    """
    if mesh.sheet is None or (mesh.sheet < 0).all():
        return mesh
    faces, uvs, sheet = mesh.faces.copy(), mesh.uvs.copy(), mesh.sheet.copy()
    tri = mesh.verts[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    links: dict[
        tuple, dict
    ] = {}  # (sheet, sheet) -> (turned round?, sides swapped?) -> length of edge saying so
    for key, u in edge_users(faces).items():
        if len(u) != 2:
            continue
        (i, ki), (j, kj) = u
        if sheet[i] < 0 or sheet[j] < 0 or sheet[i] // 2 == sheet[j] // 2:
            continue
        same_way = faces[i][ki] == faces[j][(kj + 1) % 3]
        cos = float(normal[i] @ normal[j]) * (1 if same_way else -1)
        if cos < np.cos(np.radians(SHEET_SIDE_DEG)):
            continue
        how = (not same_way, bool(sheet[i] % 2 != sheet[j] % 2))
        length = float(np.linalg.norm(mesh.verts[key[0]] - mesh.verts[key[1]]))
        for pair in ((int(sheet[i]) // 2, int(sheet[j]) // 2), (int(sheet[j]) // 2, int(sheet[i]) // 2)):
            votes = links.setdefault(pair, {})
            votes[how] = votes.get(how, 0.0) + length
    if not links:
        return mesh
    state: dict[int, tuple] = {}  # sheet -> (the merged sheet it is part of, turned round?, sides swapped?)
    merged = 0
    for first in range((int(sheet.max()) + 1) // 2):
        if first in state or not (sheet // 2 == first).any():
            continue
        state[first] = (merged, False, False)
        stack = [first]
        while stack:
            a = stack.pop()
            for (x, b), votes in sorted(links.items()):
                if x != a or b in state:
                    continue
                turned, swapped = max(votes, key=lambda k: votes[k])
                state[b] = (merged, state[a][1] ^ turned, state[a][2] ^ swapped)
                stack.append(b)
        merged += 1
    old = sheet.copy()
    for s, (into, turned, swapped) in state.items():
        for side in (0, 1):
            mine = old == 2 * s + side
            sheet[mine] = 2 * into + (side ^ int(swapped))
            if turned:
                faces[mine], uvs[mine] = faces[mine][:, ::-1], uvs[mine][:, ::-1]
    return dataclasses.replace(mesh, faces=faces, uvs=uvs, sheet=sheet)


def sheet_roots(mesh: uf.Mesh) -> uf.Mesh:
    """Every sheet given somewhere to be glued on by: mesh.sheet_root filled in where it is empty.

    A sheet that is part of the surface is held by the edges it shares with the rest, and a card by
    the edges it was trimmed along. One with neither (a feather that hangs off an edge three
    surfaces share, a card that only touches the body) is held along the rim edges whose two ends
    are corners of the rest of the model too, or failing that along the rim edge nearest the rest.
    """
    if mesh.sheet is None or (mesh.sheet < 0).all():
        return mesh
    edges, _ = uf.find_edges(mesh)
    roots = set(mesh.sheet_root)
    v = mesh.verts
    for s in range((int(mesh.sheet.max()) + 1) // 2):
        mine = mesh.sheet // 2 == s
        rim = [e for e in edges if mine[e.f] and mine[e.g] and mesh.sheet[e.f] != mesh.sheet[e.g]]
        held = any(mine[e.f] != mine[e.g] for e in edges) or any(e.key in roots for e in rim)
        if held or not rim or mine.all():
            continue
        rest = mesh.faces[~mine]
        shared = set(rest.ravel().tolist())
        found = [e.key for e in rim if e.key[0] in shared and e.key[1] in shared]
        if not found:
            near = v[rest].mean(1)
            far = [np.linalg.norm(near - (v[e.key[0]] + v[e.key[1]]) / 2, axis=1).min() for e in rim]
            found = [rim[int(np.argmin(far))].key]
        roots |= set(found)
    body = np.nonzero(mesh.sheet < 0)[0]
    seat = {}
    if len(body):  # where on the body each end of a root lies: the nearest point of the nearest triangle
        tri = v[mesh.faces[body]]
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
        det = np.maximum(d11 * d22 - d12 * d12, 1e-30)
        for key in roots:
            ends = []
            for c in key:
                r = v[c] - tri[:, 0]
                r1, r2 = (r * e1).sum(1), (r * e2).sum(1)
                b = np.stack([(d22 * r1 - d12 * r2) / det, (d11 * r2 - d12 * r1) / det], 1)
                b = np.clip(np.column_stack([1 - b.sum(1), b]), 0, None)
                b /= b.sum(1, keepdims=True)
                i = int(np.argmin(np.linalg.norm(np.einsum("fk,fkc->fc", b, tri) - v[c], axis=1)))
                ends.append((int(body[i]), tuple(float(x) for x in b[i])))
            seat[key] = ends
    return dataclasses.replace(mesh, sheet_root=roots, sheet_seat=seat)


def cut(mesh: uf.Mesh, blender: str) -> uf.Mesh:
    """The mesh with every triangle split where another passes through it."""
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.npz", Path(tmp) / "out.npz"
        np.savez(src, verts=mesh.verts, faces=mesh.faces, uvs=mesh.uvs, mats=mesh.mats)
        cmd = [
            blender,
            "-b",
            "--factory-startup",
            "-P",
            str(HERE / "blender_cut.py"),
            "--",
            str(src),
            str(dst),
        ]
        done = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        if not dst.exists():
            raise RuntimeError("Blender did not cut the mesh:\n" + done.stdout[-2000:] + done.stderr[-2000:])
        with np.load(dst) as d:
            verts, faces, uvs, mats, source = (d[k] for k in ("verts", "faces", "uvs", "mats", "source"))
    return uf.Mesh(verts, faces, uvs, mats, mesh.textures, mesh.colors, scale=mesh.scale, source=source)


TWIN_ALIKE = 1.5  # two limbs are a left and a right one when neither carries more than this times the other
BODY_SHARE = 0.2  # a joint with this share of the model hanging off it, and twice its own surface, is body
LIMB_SHARE = 0.01  # a pair of limbs this large (each, as a share of the model) can show its joint is body
EAR_SHARE = 0.007  # a pair this large on a head is a pair of parts of its own (ears)
HEAD_ON_CHEST = 0.3  # a lump with arms below is a chest when a branch this large (of the lump) rises from it


def skeleton_limbs(parent: list[int], joint: np.ndarray, area: np.ndarray, tri: np.ndarray) -> dict:
    """The skeleton read as a body with limbs: {"limb": the limb of each joint (0 = the body), "limbs": ...}.

    The skeleton's own tree says more than where things are. Two branches off one joint that carry
    the same surface on as many joints, one on each side, are a left and a right limb ("twin"). A
    joint is body when a fifth of the model hangs off it (twice its own surface, and half of that
    fifth by one branch), or when a pair of limbs hangs below it (legs under hips, arms under a chest) - which a head with ears on
    top, or with a jaw and fins, is not. The body is the root with every such joint and the joints
    between. A branch off the body is one limb whole: an upper arm, forearm, hand and fingers; a
    neck, head and jaw. Only a pair on a limb with no twin of its own (ears on a head) is split off
    as parts of their own. A branch that ends in a lump with something on it (a neck that ends in a
    head) gives the stretch before the lump to the body.

    parent: each joint's parent (-1 for a root); joint: (m,) the joint of each triangle, -1 for
    none; area: (m,); tri: (m, 3, 3) the triangles' corners, y up and x across. "limbs" maps a
    limb's number to {"root": its first joint, "on": the limb it hangs from (0 = the body),
    "twin": its twin's number or -1, "joints": how many of its joints carry surface, "forks":
    whether it divides in two at its first joint, "direct": for one of a pair on another limb,
    whether it sits on that limb's largest joint (an ear on the head, not a feather of a crest),
    "lump": the share of its surface on its largest joint, "tips": how many of its joints end a
    chain (one for a tail or a wing, several for a hand with fingers), "hub": the joint its
    branch leaves (the same for every tail of nine, though a neck's worth of one went to the body)}.
    """
    n = len(parent)
    ok = (joint >= 0) & (joint < n)
    own = np.bincount(joint[ok], weights=area[ok], minlength=n)
    cent = tri.mean(1)
    moment = np.zeros((n, 3))
    np.add.at(moment, joint[ok], cent[ok] * area[ok, None])
    low = np.full(n, np.inf)
    np.minimum.at(low, joint[ok], tri[ok][:, :, 1].min(1))
    own_centre = moment / np.maximum(own, 1e-12)[:, None]
    kids: list[list[int]] = [[] for _ in range(n)]
    roots = []
    for j, p in enumerate(parent):
        (kids[p] if 0 <= p < n and p != j else roots).append(j)
    order, seen = [], set()
    stack = roots[::-1]
    while stack:
        j = stack.pop()
        if j not in seen:
            seen.add(j)
            order.append(j)
            stack += kids[j][::-1]
    mass, count = own.copy(), (own > 0).astype(int)
    for j in reversed(order):
        p = parent[j]
        if 0 <= p < n and p != j:
            mass[p] += mass[j]
            moment[p] += moment[j]
            count[p] += count[j]
            low[p] = min(low[p], low[j])
    centre = moment / np.maximum(mass, 1e-12)[:, None]
    total = max(float(own.sum()), 1e-12)
    used = tri[ok][:, :, 1] if ok.any() else np.zeros((1, 3))
    floor, height = float(used.min()), max(float(np.ptp(used)), 1e-12)

    def live(j: int) -> list[int]:
        return [c for c in (roots if j < 0 else kids[j]) if mass[c] > 0 and c in seen]

    shapes: dict[int, tuple] = {}

    def shape(j: int) -> tuple:
        """The branch at j as a tree of which joints carry surface: the same for a left and a right limb."""
        if j not in shapes:
            shapes[j] = (bool(own[j] > 0), *sorted(shape(c) for c in live(j)))
        return shapes[j]

    middle = float(tri[ok][:, :, 0].min() + tri[ok][:, :, 0].max()) / 2 if ok.any() else 0.0
    twin: dict[int, int] = {}
    for j in [-1, *order]:
        cs = live(j)
        pairs = []
        for i, a in enumerate(cs):
            for b in cs[i + 1 :]:
                ratio = max(mass[a], mass[b]) / min(mass[a], mass[b])
                d = np.abs(centre[a] - centre[b])
                if not (ratio <= TWIN_ALIKE and d[0] > 0
                        and abs(count[a] - count[b]) <= max(1, 0.15 * max(count[a], count[b]))):  # fmt: skip
                    continue
                # mostly apart across the model; or, caught mid-stride, the same bones on either side of the middle
                stride = (count[a] >= 3 and ratio <= 1.25 and shape(a) == shape(b)
                          and (centre[a, 0] - middle) * (centre[b, 0] - middle) < 0)  # fmt: skip
                if d[0] >= 0.7 * max(d[1], d[2]) or stride:
                    # of several that could pair, the two most alike and most evenly either side of what carries them
                    over = centre[a, 0] + centre[b, 0] - 2 * (centre[j, 0] if j >= 0 else middle)
                    pairs.append((ratio + min(abs(over) / d[0], 2.0), a, b))
        for _, a, b in sorted(pairs):
            if a not in twin and b not in twin:
                twin[a], twin[b] = b, a

    def bodylike(h: int) -> bool:
        hanging = mass[h] - own[h]
        if (hanging >= BODY_SHARE * total and hanging >= 2 * own[h]
                and max(mass[c] for c in live(h)) >= 0.5 * BODY_SHARE * total):  # fmt: skip
            return True  # (a crest of many feathers is a fifth of a bird, and no one of them a tenth)
        for a in live(h):
            b = twin.get(a, -1)
            if b < a or min(mass[a], mass[b]) < LIMB_SHARE * total:
                continue
            if (own[h] > 0 and max(centre[a, 1], centre[b, 1]) < own_centre[h, 1]
                    and (min(mass[a], mass[b]) >= 0.25 * own[h]
                         or max(low[a], low[b]) < floor + 0.15 * height
                         or any(c not in twin and count[c] >= 2 and centre[c, 1] > own_centre[h, 1]
                                and mass[c] >= max(HEAD_ON_CHEST * own[h], 0.05 * total) for c in live(h)))):  # fmt: skip
                return True  # (a joint with no surface of its own has nothing to hang below)
        # (the last of those: arms below and a neck and head above make it a chest, however small the arms)
        return False

    top = -1
    while (top < 0 or own[top] <= 0) and len(live(top)) == 1:
        top = live(top)[0]
    trunk: set[int] = set()
    j = top
    while j >= 0 and j not in trunk:
        trunk.add(j)
        j = parent[j]
    starts: list[tuple[int, int]] = []  # (a limb's first joint, its twin's or -1), all on the body
    stem: dict[int, int] = {}  # a limb's first joint -> where its branch left the body, if before that
    queue = [top]
    while queue:
        t = queue.pop()
        for c in live(t):
            if c in twin:
                starts.append((c, twin[c]))
                continue
            path = [c]
            while len(live(path[-1])) == 1:
                path.append(live(path[-1])[0])
            h = path[-1]
            pair = len(live(h)) == 2 and twin.get(live(h)[0], -1) == live(h)[1]
            # (a joint that carries nothing, with two legs off it, is no limb of its own)
            if len(live(h)) >= 2 and (bodylike(h) or (pair and not own[path].any())):
                trunk.update(path)
                queue.append(h)
                continue
            lump = int(np.argmax(own[path]))
            if lump > 0 and live(path[lump]) and own[path[lump]] >= 2 * own[path[:lump]].mean():
                trunk.update(path[:lump])  # a neck
                stem[path[lump]] = c
                c = path[lump]
            starts.append((c, -1))
    if not any(own[j] > 0 for j in trunk):
        starts = [(c, -1) for c, _ in starts]  # no body to be the left and right of (three Magnemite)
    limb = [0] * n
    limbs: dict[int, dict] = {}
    number: dict[int, int] = {}  # a limb's first joint -> its number
    todo = [(c, 0, t, -1) for c, t in sorted(starts)]
    while todo:
        root, on, other, hangs = todo.pop(0)
        me = number[root] = len(limbs) + 1
        sub = sorted((float(mass[c]) for c in live(root)), reverse=True)
        limbs[me] = {"root": root, "on": on, "twin": number.get(other, -1), "joints": 0, "hangs": hangs,
                     "forks": len(sub) > 1 and sub[1] >= 0.5 * sub[0]}  # fmt: skip
        if other in number:
            limbs[number[other]]["twin"] = me
        stack = [root]
        while stack:
            j = stack.pop()
            limb[j] = me
            limbs[me]["joints"] += int(own[j] > 0)
            for c in live(j):
                b = twin.get(c, -1)
                if other < 0 and b >= 0 and min(mass[c], mass[b]) >= EAR_SHARE * total and own[j] > mass[c]:
                    todo.append((c, me, b, j))  # a pair on a limb that has no twin itself: ears on a head
                else:
                    stack.append(c)
        todo.sort(key=lambda s: s[0])
    for me, one in limbs.items():  # is it on the largest joint of what it hangs from?
        on = [j for j in range(n) if limb[j] == one["on"]] if one["on"] else []
        one["direct"] = bool(on) and one.pop("hangs") == max(on, key=lambda j: own[j])
        one.pop("hangs", None)
        mine = own[[j for j in range(n) if limb[j] == me]]
        one["lump"] = float(mine.max() / max(mine.sum(), 1e-12))
        one["tips"] = sum(1 for j in range(n) if limb[j] == me and own[j] > 0 and not live(j))
        one["hub"] = parent[stem.get(one["root"], one["root"])]
    return {"limb": limb, "limbs": limbs}


def limb_groups(
    parent: list[int], joint: np.ndarray, area: np.ndarray, tri: np.ndarray | None = None
) -> np.ndarray:
    """Per triangle, which limb of the skeleton it belongs to (0 = the body), from the joint it hangs from.

    With the triangles' corners (tri), the limbs are skeleton_limbs()'s. Without them only the tree
    is known: the body is the joint carrying most surface, with the joints above it up to the root
    (hips under a chest, say), and every other joint belongs to the limb it hangs off that line by:
    an upper arm, forearm and hand are one limb, as are a neck and head. parent: each joint's
    parent (-1 for the root); joint: (m,) the joint of each triangle, -1 for none; area: (m,) its area.
    """
    if tri is not None:
        of = np.array(skeleton_limbs(parent, joint, area, tri)["limb"] + [0])
        number = {0: 0}
        return np.array(
            [number.setdefault(int(q), len(number)) for q in of[np.where(joint < len(parent), joint, -1)]]
        )
    n = len(parent)
    carried = np.bincount(
        np.clip(joint, 0, max(n - 1, 0)), weights=np.where(joint >= 0, area, 0.0), minlength=max(n, 1)
    )
    body = int(np.argmax(carried))
    spine, j = set(), body
    while j >= 0 and j not in spine:
        spine.add(j)
        j = parent[j]
    limb_of: dict[int, int] = {}
    for j in range(n):
        root, seen = j, set()
        while root >= 0 and root not in spine and parent[root] not in spine and root not in seen:
            seen.add(root)
            root = parent[root]
        limb_of[j] = -1 if root in spine or root < 0 else root  # -1: part of the body
    number: dict[int, int] = {-1: 0}
    out = np.zeros(len(joint), int)
    for i, j in enumerate(joint.tolist()):
        out[i] = number.setdefault(limb_of.get(j, -1), len(number))
    return out


def spread_parts(faces: np.ndarray, part: np.ndarray, n_verts: int) -> np.ndarray:
    """part with its unknowns (-1) filled from a triangle sharing a corner, a ring at a time."""
    part = part.copy()
    for _ in range(8):
        if (part >= 0).all():
            break
        at_corner = np.full(n_verts, -1)
        for tri, q in zip(faces[part >= 0], part[part >= 0], strict=True):
            at_corner[tri] = q
        for i in np.nonzero(part < 0)[0]:
            near = at_corner[faces[i]]
            if (near >= 0).any():
                part[i] = near[near >= 0][0]
    part[part < 0] = int(np.argmax(np.bincount(part[part >= 0]))) if (part >= 0).any() else 0
    return part


PART_NAMER = HERE / "part_namer.json"  # trees fitted on the designers' typed part names (part_names.py)
PART_FEATURES = [
    "off the middle", "height", "front to back", "share of surface", "width", "tallness", "depth",
    "elongation", "flatness", "long axis across", "long axis up", "long axis forward", "lowest", "highest",
    "rearmost", "foremost", "has a mirrored twin", "astride the middle", "model tall for its width",
    "model deep for its height", "surface above it", "surface behind it",
]  # fmt: skip


def part_features(verts: np.ndarray, faces: np.ndarray, shell: np.ndarray) -> np.ndarray:
    """A row of PART_FEATURES for each group of triangles 0..shell.max(): where it sits and how it is shaped.

    Everything is a share of the model's own bounding box and surface, so size and units drop out,
    and nothing depends on how the rest of the model is divided up. Triangles of no group (-1)
    count towards the whole. The model stands y up, faces +z, and its left is +x. A group with no
    triangles gets zeros.
    """
    n = int(shell.max()) + 1 if len(shell) else 0
    tri = verts[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    cent = tri.mean(1)
    used = verts[np.unique(faces)] if len(faces) else np.zeros((1, 3))
    lo, hi = used.min(0), used.max(0)
    size = np.maximum(hi - lo, 1e-9)
    mid = (lo[0] + hi[0]) / 2
    whole = max(area.sum(), 1e-12)
    total = np.array([area[shell == i].sum() for i in range(n)])
    centre = np.zeros((n, 3))
    for i in range(n):
        if total[i] > 0:
            centre[i] = (cent[shell == i] * area[shell == i, None]).sum(0) / total[i]
    out = np.zeros((n, len(PART_FEATURES)))
    for i in range(n):
        sel = shell == i
        if total[i] <= 0:
            continue
        pts = verts[np.unique(faces[sel])]
        a, b = pts.min(0), pts.max(0)
        d = cent[sel] - centre[i]
        cov = (d * area[sel, None]).T @ d / total[i] + 1e-12 * np.eye(3)
        w, v = np.linalg.eigh(cov)  # ascending
        axis = np.abs(v[:, 2])
        twin = any(
            j != i and total[j] > 0
            and max(total[i], total[j]) / min(total[i], total[j]) < 1.4
            and abs(centre[i, 0] - mid) > 0.04 * size[0]
            and abs(centre[i, 0] + centre[j, 0] - 2 * mid) < 0.08 * size[0]
            and np.abs(centre[i, 1:] - centre[j, 1:]).max() < 0.08 * size[1:].max()
            for j in range(n)
        )  # fmt: skip
        f = (centre[i] - lo) / size
        out[i] = [
            abs(centre[i, 0] - mid) / size[0], f[1], f[2], total[i] / whole,
            (b[0] - a[0]) / size[0], (b[1] - a[1]) / size[1], (b[2] - a[2]) / size[2],
            float(np.sqrt(w[2] / max(w[1], 1e-12))), float(np.sqrt(max(w[0], 0) / max(w[2], 1e-12))),
            axis[0], axis[1], axis[2], (a[1] - lo[1]) / size[1], (b[1] - lo[1]) / size[1],
            (a[2] - lo[2]) / size[2], (b[2] - lo[2]) / size[2], float(twin),
            float(a[0] < mid < b[0]) * (1 - abs(centre[i, 0] - mid) / max(b[0] - a[0], 1e-9)),
            size[1] / size[0], size[2] / size[1],
            area[cent[:, 1] > centre[i, 1]].sum() / whole, area[cent[:, 2] < centre[i, 2]].sum() / whole,
        ]  # fmt: skip
    return out


def namer_scores(model: dict, x: np.ndarray) -> np.ndarray:
    """(rows, classes) how likely each row of part_features() is each of model["classes"], summing to 1."""
    raw = np.column_stack([uf.tree_scores({**t, "baseline": b}, x)
                           for t, b in zip(model["trees"], model["baseline"], strict=True)])  # fmt: skip
    raw = np.exp(raw - raw.max(1, keepdims=True))
    return raw / raw.sum(1, keepdims=True)


def namer_classes(model: dict, x: np.ndarray) -> list[str]:
    """The likeliest part class of each row of part_features()."""
    return [model["classes"][i] for i in namer_scores(model, x).argmax(1)] if len(x) else []


NAMER_SURE = 0.7  # how sure the fitted namer must be to overrule a name the hand rules gave
NAMER_FILL = 0.4  # and to name a part the hand rules could not
SKELETON_SURE = 0.8  # how sure it must be to settle what the skeleton and the shape leave open
FAN_ALIKE = 1.5  # branches off one joint are alike when each carries no more than this times the next smaller
STAR_GAP = 120.0  # a fan is the points of a star when no two neighbours are further apart, in degrees
LEGS_ALIKE = 3.0  # of two pairs of legs, a pair of single bones carries no less than the other over this
SEGMENT_SHARE = 0.05  # a single lump this large, on a model with no legs, is a segment of its body
ARM_SHARE = 0.15  # one of a pair this large (as a share of the model) is no arm unless it ends in a hand
HEAD_OF_BODY = 0.25  # a head carries at least this share of what the body does
FIN_OF_BODY = 0.08  # and each of a pair of legs this much, on a model whose tail is a fin
BODY_CHAIN = 1.5  # on a model with no legs a chain carrying this many times what the body does is the body
_namer: list = []  # the fitted namer once read (None where there is no file)


def fitted_namer() -> dict | None:
    """The trees in scripts/part_namer.json, or None where that file is missing."""
    if not _namer:
        _namer.append(json.loads(PART_NAMER.read_text("utf-8")) if PART_NAMER.exists() else None)
    return _namer[0]


def skeleton_names(
    verts: np.ndarray, faces: np.ndarray, shell: np.ndarray, skeleton: dict, model: dict | None
) -> list[str]:
    """A name for each part from what the skeleton says it is, "" where that is not enough to say.

    skeleton: {"parent": each joint's parent, "joint": the joint of each triangle (-1 for none; it
    may be shorter than faces)}. The body is what skeleton_limbs() calls the body. A pair of twins
    on the body is a pair of legs where both reach the ground, of wings where both are large and
    flat, otherwise of arms. Of the limbs with no twin, the head is the one that carries a pair
    (ears) or is the large one above or before the body, and the tail is a single chain behind it.
    A pair on the head itself and above its middle is a pair of ears. Nothing else is named, and nothing
    at all is an arm or a leg on a model whose skeleton has no body to hang them on. model: the
    fitted namer, asked only whether a flat pair on the ground is a pair of legs after all.

    Body plans with no ordinary body are told from the skeleton first. Five or more like branches
    off one joint, in pairs with one on the middle line, are a fan: all round and one shape, the
    points of a star ("Point", and nothing else on the model is named); all behind the body, so many
    tails ("Tail", "Tail 2" ...). A model with no legs whose tail is a sheet on edge is a fish, and
    its flat pairs are fins ("Left fin"). One with no legs and a chain of lumps, or a chain far
    larger than what the skeleton calls the body, is a serpent: the chain is "Body" or "Body
    segment", and what everything hangs from is the head where it is the front or top end. A wing
    must start on the upper back or rise above it, and is no wing beside a third blade like itself
    (a flame) or on a model with neither legs nor arms; three like pairs or more off one joint are
    its feathers. An arm is not a card, a whisker, a ribbon of many joints, nor larger than the
    body. Several pairs on a head are a "Crest". Where the evidence is short a part gets no name.
    """
    n = int(shell.max()) + 1
    joint = np.full(len(faces), -1)
    given = np.asarray(skeleton["joint"])[: len(faces)]
    joint[: len(given)] = given
    tri = verts[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    read = skeleton_limbs(list(skeleton["parent"]), joint, area, tri)
    limbs = read["limbs"]
    of = np.array(read["limb"] + [-1])[np.where(joint < len(read["limb"]), joint, -1)]
    f = dict(zip(PART_FEATURES, part_features(verts, faces, shell).T, strict=True))
    share = f["share of surface"]
    total = np.array([area[shell == i].sum() for i in range(n)])
    centre = np.array(
        [(tri[shell == i].mean(1) * area[shell == i, None]).sum(0) / max(total[i], 1e-12) for i in range(n)]
    )
    width = np.array([np.ptp(tri[shell == i][:, :, 0]) if total[i] > 0 else 0.0 for i in range(n)])
    tall = np.array([np.ptp(tri[shell == i][:, :, 1]) if total[i] > 0 else 0.0 for i in range(n)])
    thin = np.ones(n)  # thickness over breadth: a sheet (a wing, a skirt) is thin, a tube (a leg) is not
    for i in range(n):
        if total[i] > 0:
            d = tri[shell == i].mean(1) - centre[i]
            w = np.linalg.eigvalsh((d * area[shell == i, None]).T @ d / total[i] + 1e-12 * np.eye(3))
            thin[i] = float(np.sqrt(max(w[0], 0) / max(w[1], 1e-12)))
    size_y = max(float(np.ptp(verts[np.unique(faces)][:, 1])), 1e-12)
    limb = [-1] * n  # the limb each part is, and the part each limb is
    at: dict[int, int] = {}
    for i in np.argsort(-total):
        sel = (shell == i) & (of >= 0)
        if sel.any():
            q = int(np.argmax(np.bincount(of[sel], weights=area[sel])))
            if q not in at:
                limb[i], at[q] = q, int(i)
    names = [""] * n
    trunk = at.get(0)
    solid = trunk is not None and share[trunk] >= 0.05
    body = trunk if solid and trunk is not None else int(np.argmax(total))
    names[body] = "Body"
    lump = [limb[i] > 0 and limbs[limb[i]]["joints"] == 1 and limbs[limb[i]]["on"] == 0 and thin[i] >= 0.5
            for i in range(n)]  # fmt: skip
    on = [at.get(limbs[q]["on"], -1) if q > 0 else -1 for q in limb]
    twin = [at.get(limbs[q]["twin"], -1) if q > 0 else -1 for q in limb]
    if not solid:  # no body to hang a name on; but a chain of single lumps is a body in segments
        chain = [i for i in range(n) if lump[i] and share[i] >= 0.01]
        box = {i: (tri[shell == i].min((0, 1)), tri[shell == i].max((0, 1))) for i in chain}
        reach = 0.02 * float(np.linalg.norm(np.ptp(verts[np.unique(faces)], axis=0)))
        group, grown = {body} & set(chain), True
        while grown:  # the lumps that touch the body's, each by way of the last
            near = [i for i in chain if i not in group and any(
                (box[i][0] <= box[k][1] + reach).all() and (box[k][0] <= box[i][1] + reach).all() for k in group)]  # fmt: skip
            grown = bool(near)
            group.update(near)
        chain = [i for i in chain if i in group]
        # four large ones or more in a row: three balls, or six eggs lying apart, are no serpent
        if sum(1 for i in chain if share[i] >= SEGMENT_SHARE) < 4:
            return names
        for i in chain:
            if i != body:
                names[i] = "Body segment"
        # its head is the one lump with something on it (a jaw), at the top or the front of the chain
        heads = [i for i in range(n) if limb[i] > 0 and limbs[limb[i]]["on"] == 0 and twin[i] < 0 and i != body
                 and limbs[limb[i]]["joints"] >= 2 and limbs[limb[i]]["lump"] >= 0.8 and share[i] >= 0.1
                 and thin[i] >= 0.35]  # fmt: skip
        if len(heads) == 1 and any(all(centre[heads[0], k] > centre[i, k] for i in chain) for k in (1, 2)):
            names[heads[0]] = "Head"
        arms = [i for i in range(n) if twin[i] > i and on[i] in chain and min(share[i], share[twin[i]]) >= 0.01
                and all(thin[k] >= 0.2 and f["elongation"][k] < 10 for k in (i, twin[i]))]  # fmt: skip
        if len(arms) == 1:
            i, t = arms[0], twin[arms[0]]
            for k, other in ((i, t), (t, i)):
                names[k] = ("Left " if centre[k, 0] > centre[other, 0] else "Right ") + "arm"
        return names
    root = [limbs[q]["root"] if q > 0 else -1 for q in limb]
    long = f["elongation"]
    top = np.array([tri[shell == i][:, :, 1].max() if total[i] > 0 else -np.inf for i in range(n)])

    def sheet(j: int) -> tuple[float, float, float]:
        """(share of the surface, height of the centre, thickness over breadth) of one joint's own triangles."""
        sel = joint == j
        if not sel.any() or area[sel].sum() <= 0:
            return 0.0, -np.inf, 1.0
        a = area[sel]
        c = (tri[sel].mean(1) * a[:, None]).sum(0) / a.sum()
        d = tri[sel].mean(1) - c
        w = np.linalg.eigvalsh((d * a[:, None]).T @ d / a.sum() + 1e-12 * np.eye(3))
        flatness = float(np.sqrt(max(w[0], 0) / max(w[1], 1e-12)))
        return float(a.sum() / max(area.sum(), 1e-12)), float(c[1]), flatness

    # fans: three or more like branches off one joint, a pair or more with one on the middle line between
    # them (a star's points, nine tails). No limb comes in threes, so none of them is an arm, a leg or a wing.
    fan: dict[int, int] = {}
    fans: list[list[int]] = []
    hubs: dict[tuple[int, int], list[int]] = {}
    for i in range(n):
        if limb[i] > 0 and on[i] >= 0 and total[i] > 0:
            hubs.setdefault((on[i], limbs[limb[i]]["hub"]), []).append(i)
    for members in hubs.values():
        members.sort(key=lambda i: total[i])
        runs = [[members[0]]]
        for i in members[1:]:
            if total[i] <= FAN_ALIKE * total[runs[-1][-1]]:
                runs[-1].append(i)
            else:
                runs.append([i])
        for run in runs:
            if len(run) < 3:
                continue
            joints = float(np.median([limbs[limb[i]]["joints"] for i in run]))
            el, th = float(np.median(long[run])), float(np.median(thin[run]))
            keep = [i for i in run if abs(limbs[limb[i]]["joints"] - joints) <= 1
                    and el / 1.6 <= long[i] <= 1.6 * el and abs(thin[i] - th) <= 0.25]  # fmt: skip
            paired = [i for i in keep if twin[i] in keep]
            if not paired:
                continue
            mid, wide = float(np.mean(centre[paired, 0])), float(np.ptp(centre[paired, 0]))
            odd = [i for i in keep if twin[i] not in keep and abs(centre[i, 0] - mid) <= 0.15 * wide]
            if odd and len(paired) >= 4:  # (two legs and a tail can be as alike as that)
                fans.append(paired + odd)

    def gap(members: list[int]) -> float:
        """The widest angle, in degrees, between neighbours of a fan seen from the middle of what carries it."""
        d = centre[members] - centre[on[members[0]]]
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        vt = np.linalg.svd(d)[2]
        ang = np.sort(np.degrees(np.arctan2(d @ vt[1], d @ vt[0])))
        return float(max(np.diff(ang).max(), ang[0] + 360 - ang[-1]))

    rear = f["rearmost"][body] + 0.25 * (f["foremost"][body] - f["rearmost"][body])
    star = False
    for members in fans:
        # the points of a star stand all round and are one shape: as many joints each, and near the same size
        # (a turtle's arms, legs, cannons and tail stand all round it too, the legs twice the arms)
        regular = (len({limbs[limb[i]]["joints"] for i in members}) == 1
                   and max(total[i] for i in members) <= FAN_ALIKE * min(total[i] for i in members))  # fmt: skip
        if regular and gap(members) <= STAR_GAP:
            star = star or on[members[0]] == body
            word = "Point"
        elif on[members[0]] == body and all(f["front to back"][i] < rear for i in members):
            word = "Tail"
        else:
            continue  # not a fan after all: each is looked at as a limb
        for i in members:
            names[i] = word
            fan[i] = len(fan)
    if star:
        return names  # a star has no head, tail, arms or legs
    pairs = [(i, twin[i]) for i in range(n) if twin[i] > i and i not in fan]
    score = None if model is None else namer_scores(model, np.column_stack([f[k] for k in PART_FEATURES]))

    def says(i: int, t: int, word: str) -> float:
        """How sure the fitted namer is that the pair i, t is that kind of part."""
        if model is None or score is None or word not in model["classes"]:
            return 0.0
        return float(score[[i, t], model["classes"].index(word)].mean())

    def blade(i: int) -> bool:
        """Whether a pair hangs either side of a flat sheet like itself (three blades of a flame, not wings)."""
        j = limbs[limb[i]]["hub"]
        if j < 0 or sum(1 for k in range(n) if limb[k] > 0 and limbs[limb[k]]["hub"] == j) != 2:
            return False
        part, _, flatness = sheet(j)
        return part >= 0.25 * share[i] and flatness < 0.5

    def sideways(i: int) -> float:
        """How far a flat part faces left and right (1) and not up, down, forward or back (0)."""
        d = tri[shell == i].mean(1) - centre[i]
        v = np.linalg.eigh((d * area[shell == i, None]).T @ d + 1e-12 * np.eye(3))[1]
        return float(abs(v[0, 0]))

    def flat(i: int) -> bool:
        # (wings and skirts measure 0.04 to 0.39, arms and legs 0.6 up)
        return bool(thin[i] + thin[twin[i]] < 0.9)

    def grounded(i: int) -> bool:
        return all(f["lowest"][k] < 0.12 and centre[k, 1] < centre[body, 1] for k in (i, twin[i]))

    # a fish: its tail is a sheet on edge, one or in two lobes, and what reaches the ground under it is
    # far too small to stand on (a goldfish's fins carry a twentieth of what its body does, the shortest legs a tenth)
    walks = any(on[i] == body and grounded(i) and min(share[i], share[t]) >= FIN_OF_BODY * share[body]
                for i, t in pairs)  # fmt: skip
    lobes = [i for i in range(n) if limb[i] > 0 and on[i] == body and i not in fan and f["front to back"][i] < rear
             and thin[i] < 0.45 and sideways(i) >= 0.6
             and share[i] >= (0.03 if twin[i] >= 0 and f["front to back"][twin[i]] < rear else 0.05)]  # fmt: skip
    fish = not walks and bool(lobes)
    kind: dict[int, str] = {}
    sheets = []  # flat pairs on the body that are not wings
    for i, t in pairs:
        both = (i, t)
        if on[i] != body:
            continue
        high = all(centre[k, 1] > centre[body, 1] - 0.05 * size_y for k in both)
        # a wing starts on the upper back or rises above it; a fin or a tail fin does neither
        up = all(sheet(root[k])[1] > centre[body, 1] or top[k] > top[body] for k in both)
        # most wings are sheets; one that is not is far larger than an arm, and a single chain with no hand
        great = all(share[k] >= ARM_SHARE and limbs[limb[k]]["tips"] == 1 for k in both)
        if fish:
            if flat(i):
                sheets.append(i)
        elif high and up and not blade(i) and (great or (flat(i) and all(share[k] >= 0.05 for k in both))):
            kind[i] = "wing"
        elif flat(i) and says(i, t, "leg") < SKELETON_SURE:
            # fins, flippers, the panels of a skirt; but short legs are half shells and measure flat
            sheets.append(i)
        elif grounded(i):
            if not all(limbs[limb[k]]["forks"] and limbs[limb[k]]["tips"] >= 3 for k in both):
                # (fingers from its first joint on would be a hand resting on the ground, with no leg to it)
                kind[i] = "leg"
        elif all(thin[k] >= 0.2 and long[k] < 10 and (f["lowest"][k] >= 0.12 or centre[k, 1] > centre[body, 1])
                 and centre[k, 1] <= top[body] and share[k] <= share[body]
                 and (limbs[limb[k]]["joints"] <= 6 if limbs[limb[k]]["tips"] == 1 else True)
                 and (share[k] <= ARM_SHARE or limbs[limb[k]]["tips"] >= 3) for k in both):  # fmt: skip
            # (not a card of fur, nor a whisker, nor a ribbon of many joints; not above the body, as ears
            # and antennae on a body that is its own head are; and nothing that large without a hand)
            kind[i] = "arm"
    # three or more like pairs off one joint are feathers of a wing, or nothing with a name: not arms
    sets: dict[int, list[int]] = {}
    for i, _ in pairs:
        if on[i] == body:
            sets.setdefault(limbs[limb[i]]["hub"], []).append(i)
    for members in sets.values():
        members.sort(key=lambda i: total[i])
        runs = [[members[0]]]
        for i in members[1:]:
            near = abs(limbs[limb[i]]["joints"] - limbs[limb[runs[-1][-1]]]["joints"]) <= 1
            if total[i] <= FAN_ALIKE * total[runs[-1][-1]] and near:
                runs[-1].append(i)
            else:
                runs.append([i])
        for run in runs:
            if len(run) < 3 or all(kind.get(i) == "leg" for i in run):
                continue
            feathers = (not fish and float(np.median([thin[k] for i in run for k in (i, twin[i])])) < 0.55
                        and all(f["lowest"][k] >= 0.12 for i in run for k in (i, twin[i])))  # fmt: skip
            for i in run:
                kind.pop(i, None)
                if i in sheets:
                    sheets.remove(i)
                if feathers:
                    kind[i] = "wing"
    # a second pair like the wings, off the same joint, is wings
    for w in [i for i in kind if kind[i] == "wing"]:
        for i, _ in pairs:
            if (on[i] == body and kind.get(i) != "wing" and limbs[limb[i]]["hub"] == limbs[limb[w]]["hub"]
                    and abs(limbs[limb[i]]["joints"] - limbs[limb[w]]["joints"]) <= 1
                    and long[w] / 1.3 <= long[i] <= 1.3 * long[w] and abs(thin[i] - thin[w]) <= 0.15
                    and total[i] >= 0.25 * total[w]):  # fmt: skip
                kind[i] = "wing"
                if i in sheets:
                    sheets.remove(i)
    legs = [i for i in kind if kind[i] == "leg"]
    if len(legs) > 1:
        most = max(total[i] for i in legs)
        for i in [i for i in legs if total[i] < most / LEGS_ALIKE and limbs[limb[i]]["joints"] == 1]:
            del kind[i]  # spikes beside the feet: one bone each, and far smaller than the legs
            legs.remove(i)
    arms = sorted((i for i in kind if kind[i] == "arm"), key=lambda i: -total[i])
    for i in arms[1:]:
        del kind[i]  # one pair of arms: a second pair is shoulders, fins, anything
    depth = max(float(np.ptp(verts[np.unique(faces)][:, 2])), 1e-12)
    back = [(centre[k, 2] + centre[twin[k], 2]) / 2 for k in legs]
    if arms and legs and (centre[arms[0], 2] + centre[twin[arms[0]], 2]) / 2 < min(back) - 0.1 * depth:
        del kind[arms[0]]  # arms are not behind the legs: a second pair of flippers
        arms = []
    # no limbs at all: what looked like wings may as well be fins, so they get no name
    if not legs and not arms:
        for i in [i for i in kind if kind[i] == "wing"]:
            del kind[i]
            if flat(i):
                sheets.append(i)
    if fish:
        for i in sheets:
            if long[i] < 8 and long[twin[i]] < 8:
                kind[i] = "fin"
    single = [i for i in range(n) if limb[i] > 0 and on[i] == body and twin[i] < 0 and i != body and i not in fan]  # fmt: skip
    eared = {on[i] for i in range(n) if twin[i] >= 0 and i not in fan}
    # a head is no small thing on a large body, less still below it (a jaw, a lip), and nothing behind it;
    # and without legs under the body it must show more than its place: something on it, or its size
    heads = [i for i in single if share[i] >= 0.04 and limbs[limb[i]]["lump"] >= 0.3 and thin[i] >= 0.35
             and (share[i] >= HEAD_OF_BODY * share[body] or all(centre[i, k] > centre[body, k] for k in (1, 2)))
             and (centre[i, 1] > centre[body, 1] - 0.03 * size_y or share[i] >= 2 * HEAD_OF_BODY * share[body])
             and centre[i, 2] > centre[body, 2] - 0.05 * depth
             and (legs or i in eared or limbs[limb[i]]["joints"] >= 2 or share[i] >= 0.15)]  # fmt: skip
    head = -1
    if heads:
        largest = max(heads, key=lambda i: total[i])

        def headlike(i):
            return (2 * (i in eared) + (i == largest) + (centre[i, 1] > centre[body, 1])
                    + (centre[i, 2] > centre[body, 2]) - 2 * (long[i] > 2.5 and i not in eared))  # fmt: skip

        best = max(heads, key=headlike)
        if headlike(best) >= 2:
            head = best
            names[head] = "Head"
    tails = [i for i in single if i != head and share[i] >= 0.01 and i not in eared
             and not limbs[limb[i]]["forks"] and f["front to back"][i] < rear
             and sheet(root[i])[1] <= top[body]  # (a vine from the top of the head starts above the body)
             and (legs or limbs[limb[i]]["joints"] >= 2)]  # fmt: skip
    if tails and "Tail" not in names:
        names[min(tails, key=lambda i: centre[i, 2])] = "Tail"
    for i, t in pairs:
        if (
            on[i] == head
            and head >= 0
            and limbs[limb[i]]["direct"]
            and all(
                centre[k, 1] > centre[head, 1] + 0.15 * tall[head]
                and abs(centre[k, 0] - centre[head, 0]) > 0.2 * width[head]
                and limbs[limb[k]]["joints"] <= 4  # (a long feather or an antenna has more)
                for k in (i, t)
            )
        ):
            kind[i] = "ear"
    ears = [i for i in kind if kind[i] == "ear"]
    for i in ears if len(ears) > 1 else ():
        kind[i] = "crest"  # several pairs on a head are a crest
    if not legs:  # a body in segments: a serpent, a chain of boulders. Its rear half is body, not a tail
        chain = [i for i in single if i != head and thin[i] >= 0.5 and not limbs[limb[i]]["forks"]
                 and share[i] >= max(SEGMENT_SHARE, 0.25 * share[body])
                 and (not names[i] or (names[i] == "Tail" and share[i] > BODY_CHAIN * share[body]))]  # fmt: skip
        most = max(chain, key=lambda i: share[i]) if chain else -1
        # only where it shows: a chain far larger than what the skeleton calls the body, or two single lumps or more
        lumps = sum(1 for i in chain if lump[i])
        serpent = most >= 0 and (share[most] > BODY_CHAIN * share[body] or lumps >= 2)
        for i in chain if serpent else ():
            names[i] = "Body segment"
        if serpent and share[most] > BODY_CHAIN * share[body]:
            names[most], names[body] = "Body", "Body segment"
            # what the skeleton hangs everything from is the head, where it is the top or the front end of
            # the chain and nothing jointed lies beyond it
            if (head < 0 and any(all(centre[body, k] > centre[i, k] for i in chain) for k in (1, 2))
                    and not any(limbs[limb[i]]["joints"] >= 2 and centre[i, 2] > centre[body, 2]
                                for i in single if i not in chain)):  # fmt: skip
                names[body] = "Head"
                for i in chain:
                    if lump[i] and i != most:
                        names[i] = ""  # (a jaw)
                for i in [i for i in kind if kind[i] == "fin"]:
                    del kind[i]
    for i, t in pairs:
        if i in kind:
            word = kind[i]
            # (two pairs one above the other are legs and their feet, not front and back legs)
            if word == "leg" and len(legs) == 2 and abs(back[0] - back[1]) > 0.15 * depth:
                word = "front leg" if centre[i, 2] >= max(centre[k, 2] for k in legs) else "back leg"
            for k, other in ((i, t), (t, i)):
                side = "Left " if centre[k, 0] > centre[other, 0] else "Right "
                names[k] = "Crest" if word == "crest" else side + word
    return names


def finish_names(names: list[str], centre: np.ndarray, lo: np.ndarray, size: np.ndarray) -> list[str]:
    """names with each "" turned into "Part at the ..." from where the part is, and no name used twice."""
    names = list(names)
    for i in range(len(names)):
        if not names[i]:
            f = (centre[i] - lo) / size
            words = ["top" if f[1] > 0.67 else "bottom" if f[1] < 0.33 else "middle"]
            if abs(f[2] - 0.5) > 0.15:
                words.append("front" if f[2] > 0.5 else "back")
            if abs(f[0] - 0.5) > 0.15:
                words.append("left" if f[0] > 0.5 else "right")
            names[i] = "Part at the " + " ".join(words)
    seen: dict[str, int] = {}
    for i, name in enumerate(names):  # two parts may not share a name
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            names[i] = f"{name} {seen[name]}"
    return names


def skeleton_parts(verts: np.ndarray, faces: np.ndarray, skeleton: dict) -> tuple[np.ndarray, list[str]]:
    """(the body part of each triangle, the parts' names) for a model whose reader knows its skeleton.

    skeleton: {"parent": each joint's parent (-1 for a root), "joint": (m,) the joint each triangle
    hangs from, -1 for none}. A triangle of no joint (a flame card) takes a neighbour's part.
    """
    joint = np.asarray(skeleton["joint"])
    tri = verts[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    part = limb_groups(list(skeleton["parent"]), joint, area, tri)
    part[joint < 0] = -1
    part = spread_parts(faces, part, len(verts))
    return part, name_parts(verts, faces, part, skeleton=skeleton)


def name_parts(
    verts: np.ndarray, faces: np.ndarray, shell: np.ndarray, namer: dict | bool | None = True,
    skeleton: dict | None = None,
) -> list[str]:  # fmt: skip
    """A name for each shell of a game's model, from where it sits: Body, Head, Tail, Left arm, Right leg ...

    namer: the trees fitted on the designers' typed names (True: scripts/part_namer.json, if it is
    there; None: hand rules alone). The hand rules below name every part first. The namer then
    overrules a name where it is NAMER_SURE of another, and names a part the rules left as "Part at
    the ..." where it is NAMER_FILL sure. The largest part stays the Body either way.

    skeleton: where the model's reader knows its joints ({"parent", "joint"}, see skeleton_names),
    the names are what the skeleton says and none of the rules below is used: they guess from
    position alone, and a wrong name on a sheet is worse than "Part at the top".

    The games build a model from closed shells sunk into each other, one a body part. The largest
    is the body. A shell with a twin mirrored across the middle is one of a pair: ears above the
    head, legs at the bottom (front and back legs where there are two pairs), arms between. Of the
    rest, the highest sizeable one is the head and one behind the body is the tail; what is left is
    named by where it is. The model stands with y up, faces +z, and its left is +x. These are
    guesses from position, good for the common body plans and nothing more.
    """
    n = int(shell.max()) + 1
    tri = verts[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    lo, hi = verts.min(0), verts.max(0)
    size = np.maximum(hi - lo, 1e-9)
    mid = (lo[0] + hi[0]) / 2
    total = np.array([area[shell == i].sum() for i in range(n)])
    centre = np.array(
        [(tri[shell == i].mean(1) * area[shell == i, None]).sum(0) / max(total[i], 1e-12) for i in range(n)]
    )
    if skeleton is not None:
        model = fitted_namer() if namer is True else (namer or None)
        return finish_names(skeleton_names(verts, faces, shell, skeleton, model), centre, lo, size)
    body = int(np.argmax(total))
    names = [""] * n
    names[body] = "Body"
    pair: dict[int, int] = {}
    for i in range(n):
        for j in range(i + 1, n):
            if body in (i, j) or i in pair or j in pair:
                continue
            alike = max(total[i], total[j]) / max(min(total[i], total[j]), 1e-12) < 1.4
            apart = abs(centre[i, 0] - mid) > 0.04 * size[0]
            mirrored = (abs(centre[i, 0] + centre[j, 0] - 2 * mid) < 0.08 * size[0]
                        and np.abs(centre[i, 1:] - centre[j, 1:]).max() < 0.08 * size[1:].max())  # fmt: skip
            if alike and apart and mirrored:
                pair[i], pair[j] = j, i
    single = [i for i in range(n) if i != body and i not in pair]
    head = None
    high = [
        i for i in single if total[i] > 0.12 * total[body] and centre[i, 1] > centre[body, 1] + 0.08 * size[1]
    ]
    if high:
        head = max(high, key=lambda i: centre[i, 1])
        names[head] = "Head"
    behind = [i for i in single if i != head and centre[i, 2] < centre[body, 2] - 0.15 * size[2]]
    if behind:
        names[min(behind, key=lambda i: centre[i, 2])] = "Tail"
    top = centre[head, 1] if head is not None else centre[body, 1] + 0.25 * size[1]
    low = [i for i in pair if i < pair[i] and centre[i, 1] < lo[1] + 0.35 * size[1]]
    for i in sorted(pair):
        if i > pair[i]:
            continue
        if centre[i, 1] > top:
            kind = "ear"
        elif i in low:
            kind = (
                "leg"
                if len(low) < 2
                else ("front leg" if centre[i, 2] >= np.median([centre[k, 2] for k in low]) else "back leg")
            )
        else:
            kind = "arm"
        for k in (i, pair[i]):
            names[k] = ("Left " if centre[k, 0] > mid else "Right ") + kind
    model = fitted_namer() if namer is True else (namer or None)
    if model is not None and n > 1:
        score = namer_scores(model, part_features(verts, faces, shell))
        for i, j in pair.items():  # twins are one kind of part
            if i < j:
                score[i] = score[j] = (score[i] + score[j]) / 2
        zs = [centre[k, 2] for k in range(n) if names[k].endswith(("front leg", "back leg"))]
        ruled = [bool(s) for s in names]
        middle = float(
            (centre[:, 0] * total).sum() / max(total.sum(), 1e-12)
        )  # the bounding box's can be a tail's
        order = sorted(range(n), key=lambda k: -score[k].max())
        for i in [k for k in order if ruled[k]] + [
            k for k in order if not ruled[k]
        ]:  # overrule, then fill in
            k = int(score[i].argmax())
            kind, sure = model["classes"][k], score[i, k]
            if (
                i == body
                or total[i] <= 0
                or sure < (NAMER_SURE if ruled[i] or kind == "wing" else NAMER_FILL)
            ):
                continue  # (a wing is the class it gets right least often on the designers' models)
            off = centre[i, 0] - middle
            if kind == "mouth" and total[i] > 0.12 * total[body]:
                kind = "head"  # too large for a mouth: a head carried low and forward
            if kind in ("head", "tail"):
                new = kind.capitalize()
                if new in names:
                    continue  # one head, one tail
            elif kind == "mouth":
                new = "Mouth"
            elif kind in ("arm", "leg", "ear", "wing") and abs(off) > 0.04 * size[0]:
                if names[i].endswith(kind):
                    continue  # the rules said so already, and which leg
                if kind == "leg" and zs:
                    kind = "front leg" if centre[i, 2] >= np.median(zs) else "back leg"
                new = ("Left " if off > 0 else "Right ") + kind
            else:
                continue  # the body is the largest part; an arm, leg, ear or wing is not on the middle line
            names[i] = new
        for side in ("Left leg", "Right leg"):  # two legs on one side are a front and a back one
            two = [k for k in range(n) if names[k] == side]
            if len(two) == 2:
                two.sort(key=lambda k: centre[k, 2])
                names[two[0]], names[two[1]] = (
                    side.replace("leg", "back leg"),
                    side.replace("leg", "front leg"),
                )
    return finish_names(names, centre, lo, size)


def apply_part_names(mesh: uf.Mesh, path: Path | str | None) -> list[str]:
    """Part names typed by hand, from a small JSON file, put over the automatic ones. Returns what changed.

    The file is one object. A key is a part's automatic name ("Head", "Part at the bottom front";
    case does not matter) or its number in mesh.part_names; the value is the name it should have:

        {"Head": "Tail", "Part at the bottom front": "Head", "6": "Bulb"}

    Every key is looked up among the automatic names, so two names can be swapped. A part given
    the name of another becomes part of it (Gengar's "Part at the middle": "Body"). A missing file,
    or a mesh that does not know its parts, changes nothing; a key that matches no part is an error.
    """
    if path is None or not Path(path).exists() or mesh.part is None or not mesh.part_names:
        return []
    typed = json.loads(Path(path).read_text("utf-8"))
    was = list(mesh.part_names)
    lower = [s.lower() for s in was]
    names, changed = list(was), []
    for key, new in typed.items():
        key, new = str(key).strip(), str(new).strip()
        if key.lower() in lower:
            i = lower.index(key.lower())
        elif key.isdigit() and int(key) < len(was):
            i = int(key)
        else:
            raise ValueError(f"{path}: no part is called {key!r}; the parts are {was}")
        if new and new != was[i]:
            names[i] = new
            changed.append(f"{was[i]} -> {new}")
    part = np.asarray(mesh.part).copy()
    for i, name in enumerate(names):  # a part given another's name joins it
        first = names.index(name)
        if first != i:
            part[part == i] = first
    mesh.part, mesh.part_names = part, names
    return changed


def join(mesh: uf.Mesh, blender: str, tol_mm: float = 0.4, zip_mm: float = 2.0, height_mm: float = 170.0,
         shortest_mm: float = 4.0, tidy_mm: float = 3.5):  # fmt: skip
    """(one surface from intersecting parts, what was done to get it). Lengths in mm on a model height_mm tall."""
    mm = float(np.ptp(mesh.verts[:, 1])) / height_mm
    info = {"triangles before": len(mesh.faces), "parts before": int(parts(mesh.faces).max()) + 1}
    # flat cards (feathers, wings, flames) are joined on afterwards, each whole: see lift_cards()
    mesh, cards, info["triangles turned round"] = lift_cards(mesh, SHEET_MIN_MM2 * mm * mm)
    cards, info["pieces made of fans of cards"] = fan_cards(cards, mm)
    given, told = mesh.part, mesh.part_names  # told: the reader named the parts from the skeleton
    mesh = thicken(mesh, 2 * tol_mm * mm)  # wider than the weld below, narrower than the zip
    if given is None:
        shell = parts(mesh.faces)  # no skeleton to go by: the model's separate shells are its parts
    else:  # the reader's limbs; the walls thicken() added take their neighbours'
        shell = np.concatenate([given, np.full(len(mesh.faces) - len(given), -1)])
        shell = spread_parts(mesh.faces, shell, len(mesh.verts))
    whole = mend_slivers(weld(cut(mesh, blender), tol_mm * mm * 0.01), tol_mm * mm * 0.05)
    info["triangles after cutting"] = len(whole.faces)
    seen = visible(whole)
    info["hidden triangles dropped"] = int((~seen).sum())
    out = weld(pick(whole, seen), tol_mm * mm)
    far = np.array([np.linalg.norm(mesh.verts - p, axis=1).min() for p in out.verts])
    before = len(out.faces)
    out = simplify_joins(out, far > tol_mm * mm, shortest_mm * mm)
    info["triangles taken out of join lines"] = before - len(out.faces)
    info["open edges before closing"] = open_edges(out.faces)[0]
    users = edge_users(out.faces)
    rim = np.zeros(len(out.verts), bool)
    for key, u in users.items():
        if len(u) == 1:
            rim[list(key)] = True
    # zip slits shut: rim vertices facing each other across a gap, but never two ends of one edge
    out = prune(weld(prune(out), zip_mm * mm, rim, users))
    info["holes filled"] = 0
    for _ in range(3):
        out, n = fill_holes(out)
        out = prune(out)
        info["holes filled"] += n
        if not n:
            break
    out = mend_slivers(out, 0.15 * mm)  # closing can leave three corners in a line
    before = len(out.faces)
    if tidy_mm:
        out = mend_slivers(tidy(out, tidy_mm * mm, 0.5 * tidy_mm * mm, 3 * tidy_mm * mm), 0.15 * mm)
    info["fiddly triangles taken out"] = before - len(out.faces)
    if out.source is not None and len(out.source) == len(out.faces):
        # the shell of the game's model each triangle came from: a body part. A triangle made while
        # closing a gap came from none: it takes the part of a triangle it shares a corner with.
        known = out.source < len(shell)
        part = np.where(known, shell[np.minimum(out.source, len(shell) - 1)], -1)
        part = spread_parts(out.faces, part, len(out.verts))
        out.part = part
        if told is not None and len(told) > int(shell.max()):
            out.part_names = list(told)
        else:
            out.part_names = name_parts(mesh.verts, mesh.faces, shell)
        info["body parts"] = sorted(set(out.part_names[int(p)] for p in set(out.part.tolist())))
        info["part names"] = list(out.part_names)  # by number, for whoever corrects them
    unit = mm / out.scale  # thin parts of the surface and the cards lifted out: sheets to fold over
    out = merge_sheets(seal_sheets(out, SHEET_MM * unit, SHEET_MIN_MM2 * unit * unit))
    info["thin parts made sheets"] = 0 if out.sheet is None else (int(out.sheet.max()) + 1) // 2
    out, info["cards made sheets"] = add_cards(out, cards, SHEET_MIN_MM2 * mm * mm)
    out = sheet_slots(sheet_roots(out))
    info["triangles with a slot where sheets cross"] = len(out.sheet_slot)
    info["triangles"] = len(out.faces)
    info["triangles as modelled"] = len(set(np.asarray(out.source).tolist()))
    info["parts"] = int(parts(out.faces).max()) + 1
    info["open edges"], info["edges with three sheets"] = open_edges(out.faces)
    return out, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--texture", type=Path)
    ap.add_argument("--blender", default="blender")
    a = ap.parse_args()
    mesh, info = join(uf.mesh_from_obj(a.model, a.texture), a.blender)
    print(info)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(a.out_dir / f"{a.model.stem}_joined.npz", verts=mesh.verts, faces=mesh.faces, uvs=mesh.uvs,
             mats=mesh.mats)  # fmt: skip


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()


LONGEST_MM = 240.0  # a model is made no longer than this, however tall it was asked to be


def fit_height(mesh, height_mm: float, longest_mm: float = LONGEST_MM) -> float:
    """The height to make a model at: the one asked for, or less where it would be too long.

    A model is sized by its height, which suits one that stands. One that lies along the ground
    (Zigzagoon: 294 mm long at 170 mm tall, ten pages) is held to longest_mm on its longest side.
    """
    size = np.ptp(np.asarray(mesh.verts, float), axis=0)
    return float(min(height_mm, longest_mm * size[1] / max(float(size.max()), 1e-9)))
