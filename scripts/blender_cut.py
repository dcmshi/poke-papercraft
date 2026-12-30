"""Cut a mesh along every line where its surfaces pass through each other (run inside Blender).

    blender -b -P scripts/blender_cut.py -- IN.npz OUT.npz

IN.npz holds verts (n, 3), faces (m, 3), uvs (m, 3, 2) and mats (m,). OUT.npz holds the same
arrays for the cut mesh, plus source (which input triangle each came from). No triangle crosses
another any more, so each is wholly outside or wholly
inside the rest. Texture coordinates are carried across the cuts. join_parts.py calls this.
"""

import sys

import bmesh
import bpy
import numpy as np


def main():
    src, dst = sys.argv[sys.argv.index("--") + 1 :][:2]
    data = np.load(src)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("uv")
    origin_layer = bm.faces.layers.int.new("src")
    verts = [bm.verts.new(p) for p in data["verts"].tolist()]
    rows = zip(data["faces"].tolist(), data["uvs"].tolist(), data["mats"].tolist(), strict=True)
    for n, (tri, tuv, mat) in enumerate(rows):
        try:
            face = bm.faces.new([verts[i] for i in tri])
        except ValueError:  # the same triangle twice
            continue
        face.material_index = mat
        face[origin_layer] = n
        for loop, t in zip(face.loops, tuv, strict=True):
            loop[uv].uv = t
    mesh = bpy.data.meshes.new("model")
    bm.to_mesh(mesh)
    bm.free()
    for _ in range(int(data["mats"].max()) + 1):
        mesh.materials.append(bpy.data.materials.new("m"))
    obj = bpy.data.objects.new("model", mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.intersect(mode="SELECT", separate_mode="NONE", solver="EXACT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.quads_convert_to_tris(quad_method="BEAUTY", ngon_method="BEAUTY")
    bpy.ops.object.mode_set(mode="OBJECT")
    layer = mesh.uv_layers.active.data
    origin = mesh.attributes["src"].data
    faces, uvs, mats, source = [], [], [], []
    for p in mesh.polygons:
        if p.loop_total != 3:
            continue
        faces.append(list(p.vertices))
        uvs.append([list(layer[i].uv) for i in p.loop_indices])
        mats.append(p.material_index)
        source.append(origin[p.index].value)
    np.savez(
        dst,
        verts=np.array([list(v.co) for v in mesh.vertices], float),
        faces=np.array(faces, int),
        uvs=np.array(uvs, float),
        mats=np.array(mats, int),
        source=np.array(source, int),
    )
    print("cut:", len(data["faces"]), "->", len(faces), "triangles")


if __name__ == "__main__":
    main()
