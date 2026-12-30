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
import sys
from pathlib import Path

import bmesh
import bpy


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


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--faces", type=int, default=700)
    ap.add_argument("--height-mm", type=float, default=170.0)
    ap.add_argument("--min-edge-mm", type=float, default=5.0)
    ap.add_argument("--texture", type=int, default=2048)
    ap.add_argument("--symmetry", action="store_true", help="force left/right symmetry while reducing")
    ap.add_argument("--no-remesh", action="store_true", help="skip the voxel remesh (input is already clean)")
    a = ap.parse_args(argv)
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

    if not a.no_remesh:
        m = low.modifiers.new("remesh", "REMESH")
        m.mode = "VOXEL"
        m.voxel_size = height / 160
        apply(m)
    dropped = drop_small_islands(low.data, 0.02)
    if dropped:
        print(f"[lowpoly] removed {dropped} loose fragments (each under 2% of the surface)")
    m = low.modifiers.new("tri", "TRIANGULATE")
    apply(m)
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
    bpy.ops.object.select_all(action="DESELECT")
    high.select_set(True)
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    has_color = bool(high.data.materials) or bool(high.data.color_attributes)
    if has_color:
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
