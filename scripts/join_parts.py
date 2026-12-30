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
    """Vertices closer than tol made one; collapsed and repeated triangles go.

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
    keep, done = [], set()
    for i, f in enumerate(faces):
        key = tuple(sorted(f))
        if len(set(key)) == 3 and key not in done:
            done.add(key)
            keep.append(i)
    return pick(mesh, keep, v[used], faces)


def mend_slivers(mesh: uf.Mesh, tol: float) -> uf.Mesh:
    """Triangles with no width removed: the corner lying on the long edge is given to the neighbour instead."""
    v = mesh.verts
    faces, uvs = [list(map(int, f)) for f in mesh.faces], [u.copy() for u in mesh.uvs]
    mats = list(mesh.mats)
    source = None if mesh.source is None else list(mesh.source)
    for _ in range(30):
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


def join(mesh: uf.Mesh, blender: str, tol_mm: float = 0.4, zip_mm: float = 2.0, height_mm: float = 110.0,
         shortest_mm: float = 4.0):  # fmt: skip
    """(one surface from intersecting parts, what was done to get it). Lengths in mm on a model height_mm tall."""
    mm = float(np.ptp(mesh.verts[:, 1])) / height_mm
    info = {"triangles before": len(mesh.faces), "parts before": int(parts(mesh.faces).max()) + 1}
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
