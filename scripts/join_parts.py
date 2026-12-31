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
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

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


def limb_groups(parent: list[int], joint: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Per triangle, which limb of the skeleton it belongs to (0 = the body), from the joint it hangs from.

    The body is the joint carrying most surface, with the joints above it up to the root (hips
    under a chest, say). Every other joint belongs to the limb it hangs off that line by: an upper
    arm, forearm and hand are one limb, as are a neck and head. parent: each joint's parent (-1 for
    the root); joint: (m,) the joint of each triangle, -1 for none; area: (m,) its area.
    """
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
_namer: list = []  # the fitted namer once read (None where there is no file)


def fitted_namer() -> dict | None:
    """The trees in scripts/part_namer.json, or None where that file is missing."""
    if not _namer:
        _namer.append(json.loads(PART_NAMER.read_text("utf-8")) if PART_NAMER.exists() else None)
    return _namer[0]


def name_parts(
    verts: np.ndarray, faces: np.ndarray, shell: np.ndarray, namer: dict | bool | None = True
) -> list[str]:
    """A name for each shell of a game's model, from where it sits: Body, Head, Tail, Left arm, Right leg ...

    namer: the trees fitted on the designers' typed names (True: scripts/part_namer.json, if it is
    there; None: hand rules alone). The hand rules below name every part first. The namer then
    overrules a name where it is NAMER_SURE of another, and names a part the rules left as "Part at
    the ..." where it is NAMER_FILL sure. The largest part stays the Body either way.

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
    for i in range(n):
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
    given = mesh.part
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
        out.part_names = name_parts(mesh.verts, mesh.faces, shell)
        info["body parts"] = sorted(set(out.part_names[int(p)] for p in set(out.part.tolist())))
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
