"""Reduce a dense 3D model (e.g. a TRELLIS.2 / Pixal3D GLB) to a papercraft-level low-poly mesh.

Run with Blender, not Python:
    blender -b -P scripts/blender_lowpoly.py -- IN.glb OUT_DIR [--faces 700] [--height-mm 170]
                                                 [--min-edge-mm 5] [--texture 2048] [--symmetry]

Steps: join everything, voxel-remesh to one clean outer shell, collapse to the triangle budget,
unwrap, bake the original colours onto the new mesh. Reports how many edges would be shorter than
--min-edge-mm at the built size (the designers keep that share small; use fewer faces or a taller build).
Writes OUT_DIR/<name>_lowpoly.obj and <name>_lowpoly.png for scripts/unfold.py.

Triangle budgets from the Paperpokes archive (median): Easy 410, Medium 630, Hard 1090.
"""

import argparse
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np


def drop_small_islands(mesh, min_share: float) -> int:
    """Delete connected pieces holding less than min_share of the faces (floating debris, inner shells)."""
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    seen, islands = set(), []
    for f in bm.faces:
        if f.index in seen:
            continue
        stack, group = [f], []
        seen.add(f.index)
        while stack:
            g = stack.pop()
            group.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if h.index not in seen:
                        seen.add(h.index)
                        stack.append(h)
        islands.append(group)
    small = [g for g in islands if len(g) < min_share * len(bm.faces)]
    if len(small) < len(islands):
        bmesh.ops.delete(bm, geom=[f for g in small for f in g], context="FACES")
        bm.to_mesh(mesh)
    bm.free()
    return len(small) if len(small) < len(islands) else 0


def _grow(a: np.ndarray, rounds: int) -> np.ndarray:
    """Each round, every True cell spreads to its six neighbours."""
    for _ in range(rounds):
        b = a.copy()
        for axis in range(3):
            b[tuple(slice(1, None) if i == axis else slice(None) for i in range(3))] |= a[
                tuple(slice(None, -1) if i == axis else slice(None) for i in range(3))
            ]
            b[tuple(slice(None, -1) if i == axis else slice(None) for i in range(3))] |= a[
                tuple(slice(1, None) if i == axis else slice(None) for i in range(3))
            ]
        a = b
    return a


def solid_blocks(high, low_obj, res: int = 220, close: int = 2) -> float:
    """Replace low_obj's mesh with a solid block model of the dense mesh `high`. Returns the block size.

    The dense mesh's vertices mark the surface in a grid; the marks are thickened by `close` cells
    to seal pinholes; everything the outside cannot reach is solid; the solid is thinned back.
    """
    co = np.empty(len(high.vertices) * 3, np.float32)
    high.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    lo = co.min(0)
    cell = float((co.max(0) - lo).max()) / res
    pad = close + 2
    dims = np.ceil((co.max(0) - lo) / cell).astype(int) + 1 + 2 * pad
    idx = ((co - lo) / cell).astype(np.int64) + pad
    occ = np.zeros(dims, bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    wall = _grow(occ, close)
    outside = np.zeros(dims, bool)
    for axis in range(3):  # whatever can be seen from outside along an axis, from either end
        seen = np.maximum.accumulate(wall, axis)
        outside |= ~seen
        flipped = np.flip(np.maximum.accumulate(np.flip(wall, axis), axis), axis)
        outside |= ~flipped
    for _ in range(400):  # then round corners: the outside spreads through free cells
        more = _grow(outside, 1) & ~wall
        if more.sum() == outside.sum():
            break
        outside = more
    solid = ~_grow(outside, close)  # thin back by what the walls were thickened
    solid |= occ

    # the faces between solid and empty cells, as quads on a shared grid of corners
    quads = []
    corner = np.array([[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]])
    for axis in range(3):
        for side in (0, 1):
            other = np.roll(solid, -1 if side else 1, axis)
            cells = np.argwhere(solid & ~other)
            if not len(cells):
                continue
            c = np.roll(corner, axis, 1)  # the quad lies across `axis`
            if side == 0:
                c = c[::-1]
            pts = cells[:, None, :] + c[None]
            pts[..., axis] += side
            quads.append(pts)
    quads = np.concatenate(quads).reshape(-1, 3)
    key = (quads[:, 0] * (dims[1] + 1) + quads[:, 1]) * (dims[2] + 1) + quads[:, 2]
    uniq, inv = np.unique(key, return_inverse=True)
    grid = np.stack([uniq // ((dims[1] + 1) * (dims[2] + 1)), uniq // (dims[2] + 1) % (dims[1] + 1),
                     uniq % (dims[2] + 1)], 1)  # fmt: skip
    verts = ((grid - pad) * cell + lo).astype(np.float32)
    mesh = bpy.data.meshes.new("solid")
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.ravel())
    n = len(inv) // 4
    mesh.loops.add(len(inv))
    mesh.loops.foreach_set("vertex_index", inv.astype(np.int32))
    mesh.polygons.add(n)
    mesh.polygons.foreach_set("loop_start", np.arange(n, dtype=np.int32) * 4)
    mesh.polygons.foreach_set("loop_total", np.full(n, 4, np.int32))
    mesh.update(calc_edges=True)
    mesh.validate()
    low_obj.data = mesh
    return cell


def outer_shell(mesh) -> int:
    """Keep only the connected piece with the largest bounding box. Returns how many tunnels it has."""
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    seen, islands = set(), []
    for f in bm.faces:
        if f.index in seen:
            continue
        stack, group = [f], []
        seen.add(f.index)
        while stack:
            g = stack.pop()
            group.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if h.index not in seen:
                        seen.add(h.index)
                        stack.append(h)
        islands.append(group)

    def extent(group):
        pts = np.array([v.co[:] for f in group[:: max(1, len(group) // 5000)] for v in f.verts])
        return float(np.linalg.norm(np.ptp(pts, axis=0)))

    keep = max(islands, key=extent)
    bmesh.ops.delete(bm, geom=[f for g in islands if g is not keep for f in g], context="FACES")
    euler = len(bm.verts) - len(bm.edges) + len(bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    return max(0, (2 - euler) // 2)


def paint_from_vertex_colours(high, attr, low, img, res: int = 256, reach: int = 6, smooth: int = 2):
    """Fill img (the low mesh's UV atlas) from the high mesh's vertex colours.

    The colours are averaged into a res^3 grid over the model, leaving out unpainted (black)
    vertices. Each texel takes the first filled cell met along its face normal from outside inwards
    (the low surface sits a little off the high one, which may have inner walls), or failing that
    the same place in a coarser copy of the grid. smooth = rounds of averaging with neighbouring
    cells (the texture model paints blotchy; papercraft wants flat colour).
    """
    nv = len(high.vertices)
    co = np.empty(nv * 3, np.float32)
    high.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    n = len(attr.data)
    col = np.empty(n * 4, np.float32)
    attr.data.foreach_get("color", col)  # linear
    col = col.reshape(-1, 4)[:, :3]
    if attr.domain == "CORNER":
        owner = np.empty(n, np.int32)
        high.loops.foreach_get("vertex_index", owner)
        pts = co[owner]
    else:
        pts = co
    lo = co.min(0)
    cell = float((co.max(0) - lo).max()) / res * 1.0001
    painted = col.max(1) > 0
    if painted.any():
        pts, col = pts[painted], col[painted]
    idx = np.minimum((pts - lo) / cell, res - 1).astype(np.int64)
    flat = (idx[:, 0] * res + idx[:, 1]) * res + idx[:, 2]
    count = np.bincount(flat, minlength=res**3).astype(np.float32)
    total = np.stack([np.bincount(flat, weights=col[:, c], minlength=res**3) for c in range(3)], 1)
    levels = []  # (cells per side, count, colour sum), finest first
    cnt, tot, r = count.reshape(res, res, res), total.reshape(res, res, res, 3).astype(np.float32), res
    filled = cnt > 0
    for _ in range(smooth):  # even out blotches: each filled cell averages with its filled neighbours
        for axis in range(3):
            cnt = cnt + np.roll(cnt, 1, axis) + np.roll(cnt, -1, axis)
            tot = tot + np.roll(tot, 1, axis) + np.roll(tot, -1, axis)
        cnt, tot = cnt * filled, tot * filled[..., None]
    while r >= 4:
        levels.append((r, cnt, tot))
        r //= 2
        cnt = cnt.reshape(r, 2, r, 2, r, 2).sum((1, 3, 5))
        tot = tot.reshape(r, 2, r, 2, r, 2, 3).sum((1, 3, 5))

    def lookup(p, level):
        r, cnt, tot = levels[level]
        q = np.clip(((p - lo) / (cell * res / r)).astype(np.int64), 0, r - 1)
        c = cnt[q[:, 0], q[:, 1], q[:, 2]]
        return c > 0, tot[q[:, 0], q[:, 1], q[:, 2]] / np.maximum(c, 1)[:, None]

    w, h = img.size
    px = np.zeros((h, w, 4), np.float32)
    px[..., 3] = 1.0
    done = np.zeros((h, w), bool)
    uv = np.empty(len(low.loops) * 2, np.float32)
    low.uv_layers.active.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2) * (w, h)
    lco = np.empty(len(low.vertices) * 3, np.float32)
    low.vertices.foreach_get("co", lco)
    lco = lco.reshape(-1, 3)
    for poly in low.polygons:
        loops = list(poly.loop_indices)
        t, p3 = uv[loops], lco[[low.loops[i].vertex_index for i in loops]]
        x0, y0 = np.maximum(np.floor(t.min(0)).astype(int) - 2, 0)
        x1, y1 = np.minimum(np.ceil(t.max(0)).astype(int) + 2, (w - 1, h - 1))
        d = (t[1, 1] - t[2, 1]) * (t[0, 0] - t[2, 0]) + (t[2, 0] - t[1, 0]) * (t[0, 1] - t[2, 1])
        if abs(d) < 1e-9 or x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        b0 = ((t[1, 1] - t[2, 1]) * (xs - t[2, 0]) + (t[2, 0] - t[1, 0]) * (ys - t[2, 1])) / d
        b1 = ((t[2, 1] - t[0, 1]) * (xs - t[2, 0]) + (t[0, 0] - t[2, 0]) * (ys - t[2, 1])) / d
        b2 = 1 - b0 - b1
        tol = 2.0 / max(math.sqrt(abs(d)), 1.0)  # a margin of about two texels around each island
        inside = (b0 >= -tol) & (b1 >= -tol) & (b2 >= -tol) & ~done[y0 : y1 + 1, x0 : x1 + 1]
        if not inside.any():
            continue
        bc = np.clip(np.stack([b0[inside], b1[inside], b2[inside]], 1), 0, 1)
        bc /= bc.sum(1, keepdims=True)
        p = bc @ p3
        nrm = np.array(poly.normal, np.float32)
        out = np.zeros((len(p), 3), np.float32)
        todo = np.ones(len(p), bool)
        for k in range(reach, -reach - 1, -1):  # from outside inwards: the outer wall, not an inner one
            ok, c = lookup(p[todo] + nrm * (k * cell), 0)
            where = np.nonzero(todo)[0][ok]
            out[where] = c[ok]
            todo[where] = False
            if not todo.any():
                break
        for level in range(1, len(levels)):
            if not todo.any():
                break
            ok, c = lookup(p[todo], level)
            where = np.nonzero(todo)[0][ok]
            out[where] = c[ok]
            todo[where] = False
        view = px[y0 : y1 + 1, x0 : x1 + 1]
        view[inside, :3] = out
        done[y0 : y1 + 1, x0 : x1 + 1] |= inside
    # vertex colours are linear light; an 8-bit image holds sRGB values
    rgb = np.clip(px[..., :3], 0, 1)
    px[..., :3] = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)
    img.pixels.foreach_set(px.ravel())


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--faces", type=int, default=700)
    ap.add_argument("--height-mm", type=float, default=170.0)
    ap.add_argument("--min-edge-mm", type=float, default=5.0)
    ap.add_argument("--texture", type=int, default=2048)
    ap.add_argument(
        "--colour-from", type=Path, help="take the colours from this textured GLB of the same model"
    )
    ap.add_argument("--shell-out", type=Path, help="also write the dense solid shell here (OBJ)")
    ap.add_argument("--symmetry", action="store_true", help="force left/right symmetry while reducing")
    ap.add_argument("--no-remesh", action="store_true", help="skip the voxel remesh (input is already clean)")
    a = ap.parse_args(argv)
    a.out_dir = a.out_dir.resolve()  # Blender does not save an image to a relative path
    a.out_dir.mkdir(parents=True, exist_ok=True)
    name = a.src.stem

    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext = a.src.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(a.src))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(a.src))
    else:
        raise SystemExit(f"unsupported input: {ext}")
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit("no mesh in the file")
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    high = bpy.context.view_layer.objects.active
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    high.name = "high"
    height = high.dimensions.z
    mm = a.height_mm / height  # mm on paper per Blender unit
    print(f"[lowpoly] input: {len(high.data.polygons)} faces, height {height:.3f} units")

    bpy.ops.object.duplicate()
    low = bpy.context.view_layer.objects.active
    low.name = "low"
    low.data.materials.clear()

    def apply(mod):
        bpy.ops.object.modifier_apply(modifier=mod.name)

    if not a.no_remesh and len(high.data.vertices) >= 500_000:
        # A generated surface is a hollow shell with pinholes: remeshed as it is, its outer and
        # inner walls stay joined through the holes and the result is riddled with tunnels that no
        # paper model can have. So make it solid first, then let Blender smooth the blocks away.
        cell = solid_blocks(high.data, low)
        m = low.modifiers.new("remesh", "REMESH")
        m.mode = "VOXEL"
        m.voxel_size = cell
        apply(m)
        m = low.modifiers.new("smooth", "SMOOTH")
        m.factor = 0.5
        m.iterations = 12
        apply(m)
        tunnels = outer_shell(low.data)
        print(f"[lowpoly] solid shell: {len(low.data.polygons)} faces, {tunnels} tunnels")
    elif not a.no_remesh:
        size = max(high.dimensions)
        best = None
        for div in (340, 220, 150, 100, 70):  # the finest voxel size whose outer shell has no tunnels
            trial = high.data.copy()
            low.data = trial
            m = low.modifiers.new("remesh", "REMESH")
            m.mode = "VOXEL"
            m.voxel_size = size / div
            apply(m)
            tunnels = outer_shell(low.data)
            print(f"[lowpoly] shell at 1/{div} of the model's size: {tunnels} tunnels")
            if best is None or tunnels < best[0]:
                best = (tunnels, low.data)
            if tunnels == 0:
                break
        low.data = best[1]
        if best[0]:
            print(
                f"[lowpoly] WARNING: the shell still has {best[0]} tunnels; the net may not reduce or close"
            )
    else:
        dropped = drop_small_islands(low.data, 0.02)
        if dropped:
            print(f"[lowpoly] removed {dropped} loose fragments (each under 2% of the surface)")
    m = low.modifiers.new("tri", "TRIANGULATE")
    apply(m)
    if a.shell_out:  # the clean dense shell, for trying other reducers on
        bpy.ops.object.select_all(action="DESELECT")
        low.select_set(True)
        bpy.ops.wm.obj_export(filepath=str(a.shell_out.resolve()), export_selected_objects=True,
                              export_materials=False, export_uv=False, export_normals=False)  # fmt: skip
    # collapse to the budget (welding short edges afterwards tears the surface, so it is not done)
    n = len(low.data.polygons)
    if n > a.faces:
        m = low.modifiers.new("decimate", "DECIMATE")
        m.ratio = a.faces / n
        m.use_collapse_triangulate = True
        if a.symmetry:
            m.use_symmetry = True
            m.symmetry_axis = "X"
        apply(m)
    m = low.modifiers.new("tri", "TRIANGULATE")
    apply(m)
    lengths = [(low.data.vertices[e.vertices[0]].co - low.data.vertices[e.vertices[1]].co).length * mm
               for e in low.data.edges]  # fmt: skip
    short = sum(1 for x in lengths if x < a.min_edge_mm)
    print(f"[lowpoly] edges under {a.min_edge_mm:g} mm at {a.height_mm:g} mm tall: {short} of {len(lengths)} "
          f"({100 * short / max(len(lengths), 1):.0f}%); median edge {sorted(lengths)[len(lengths) // 2]:.1f} mm")  # fmt: skip
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.delete_loose()
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.01)
    bpy.ops.object.mode_set(mode="OBJECT")
    for p in low.data.polygons:
        p.use_smooth = False
    print(f"[lowpoly] reduced: {len(low.data.polygons)} triangles")

    # bake the original colours onto the low-poly mesh
    img = bpy.data.images.new(f"{name}_lowpoly", a.texture, a.texture, alpha=False)
    mat = bpy.data.materials.new("paper")
    nodes = mat.node_tree.nodes
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = img
    nodes.active = tex
    low.data.materials.append(mat)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    bake = scene.render.bake
    bake.use_selected_to_active = True
    bake.use_pass_direct = False
    bake.use_pass_indirect = False
    bake.use_pass_color = True
    bake.cage_extrusion = height * 0.03
    bake.max_ray_distance = height * 0.08
    bake.margin = 8
    if a.colour_from:
        # colours from another file of the same model (a textured copy made by a texturing model):
        # brought to the same place and size as the shape, then baked across
        before = set(bpy.context.scene.objects)
        bpy.ops.import_scene.gltf(filepath=str(a.colour_from))
        parts = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
        bpy.ops.object.select_all(action="DESELECT")
        for o in parts:
            o.select_set(True)
        bpy.context.view_layer.objects.active = parts[0]
        if len(parts) > 1:
            bpy.ops.object.join()
        src = bpy.context.view_layer.objects.active
        bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

        def box(o):
            co = np.empty(len(o.data.vertices) * 3, np.float32)
            o.data.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            return co.min(0), co.max(0)

        (lo_s, hi_s), (lo_h, hi_h) = box(src), box(high)
        k = float((hi_h - lo_h).max() / max((hi_s - lo_s).max(), 1e-9))
        src.scale = (k, k, k)
        src.location = tuple(float(x) for x in (lo_h + hi_h) / 2 - k * (lo_s + hi_s) / 2)
        bpy.ops.object.transform_apply(location=True, rotation=False, scale=True)
        print(f"[lowpoly] colour from {a.colour_from.name} (scaled x{k:.3f} to fit the shape)")
        high = src
    bpy.ops.object.select_all(action="DESELECT")
    high.select_set(True)
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    textured = any(
        n.type == "TEX_IMAGE" for m in high.data.materials if m and m.node_tree for n in m.node_tree.nodes
    )
    if high.data.color_attributes and not textured:
        # vertex colours only (TRELLIS.2 PaintMesh): looked up directly. Baking them by ray tracing
        # came out almost black on a 59 million face mesh.
        attr = high.data.color_attributes.active_color or high.data.color_attributes[0]
        paint_from_vertex_colours(high.data, attr, low.data, img)
        print(f"[lowpoly] colour taken from the vertex colours ({attr.name})")
    elif high.data.materials:
        bpy.ops.object.bake(type="DIFFUSE")
    else:
        print("[lowpoly] input has no colour; texture left blank")
    img.filepath_raw = str(a.out_dir / f"{name}_lowpoly.png")
    img.file_format = "PNG"
    img.save()

    bpy.ops.object.select_all(action="DESELECT")
    low.select_set(True)
    bpy.ops.wm.obj_export(
        filepath=str(a.out_dir / f"{name}_lowpoly.obj"),
        export_selected_objects=True,
        export_materials=False,
        export_uv=True,
        export_normals=False,
        export_triangulated_mesh=True,
    )
    print(f"[lowpoly] wrote {a.out_dir / (name + '_lowpoly.obj')}")


main()
