"""Reader for Pepakura Designer .pdo files (format versions 3-6).

Ported from the reader in rodrigorc/papercraft (src/paper/model/formats/pepakura/data.rs),
which follows dpethes/pdo-tools' reverse-engineered spec.

    python -I scripts/pdo.py FILE.pdo            # print a summary
    python -I scripts/pdo.py FILE.pdo OUT.obj    # also write the 3D mesh as OBJ

parse(bytes) returns a dict:
  objects:   [{name, visible, vertices[[x,y,z]], faces[{mat, part, verts[{v, pos2d, uv, flap}]}],
               edges[{f1, f2, v1, v2, connected}]}]
  materials: [{name, texture: None | {width, height, rgb(bytes)}}]
  unfold:    None | {scale, parts[{obj, bbox, name, lines[{hidden, type, first, second}]}]}
  settings:  {page_size, margin_side, margin_top}
An edge with connected=True is a fold inside a piece; connected=False with two faces is a cut
the designer chose (glue tab); an edge with one face is a mesh boundary.
"""

import struct
import sys
import zlib
from pathlib import Path

PAGE = {
    0: (210, 297),
    1: (297, 420),
    2: (420, 594),
    3: (594, 841),
    4: (176, 250),
    5: (250, 353),
    6: (353, 500),
    7: (500, 707),
    8: (707, 1000),
    9: (215.9, 279.4),
    10: (215.9, 355.6),
}


class PdoError(Exception):
    pass


class R:
    def __init__(self, b):
        self.b, self.p, self.shift, self.version = b, 0, 0, 0

    def take(self, n):
        if n < 0 or self.p + n > len(self.b):
            raise PdoError("unexpected end of file")
        s = self.b[self.p : self.p + n]
        self.p += n
        return s

    def u8(self):
        return self.take(1)[0]

    def flag(self):
        return self.take(1)[0] != 0

    def u16(self):
        return struct.unpack("<H", self.take(2))[0]

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def f32(self):
        return struct.unpack("<f", self.take(4))[0]

    def f64(self):
        return struct.unpack("<d", self.take(8))[0]

    def vec(self, n):
        return list(struct.unpack(f"<{n}d", self.take(8 * n)))

    def string(self):
        raw = self.take(self.u32())[:-1]
        return bytes((c - self.shift) & 0xFF for c in raw).decode("utf-8", "replace")

    def texture(self, keep=True):
        w, h, size = self.u32(), self.u32(), self.u32()
        z = self.take(size)
        return {"width": w, "height": h, "rgb": zlib.decompress(z) if keep else None}

    def bbox(self):
        return self.vec(4)


def parse(data, textures=True):
    r = R(data)
    if r.take(10) != b"version 3\n":
        raise PdoError("not a Pepakura file")
    r.version = ver = r.u32()
    r.u32()  # mbcs
    r.u32()
    locked = False
    if ver >= 5:
        r.string()  # creator program
        r.shift = r.u32()
    r.string()  # locale
    r.string()  # codepage
    r.u32()  # texlock
    if ver >= 6:
        r.flag()
        locked = r.flag()
    r.string()  # key
    if ver >= 6:
        for _ in range(r.u32()):
            r.take(8)
    elif ver == 5:
        r.flag()
        locked = r.flag()
    height = r.f64()
    r.vec(3)  # origin

    objects = []
    for _ in range(r.u32()):
        name, visible = r.string(), r.flag()
        verts = [r.vec(3) for _ in range(r.u32())]
        faces = []
        for _ in range(r.u32()):
            mat, part = r.u32(), r.u32()
            r.vec(3)  # normal
            r.f64()
            fv = []
            for _ in range(r.u32()):
                iv = r.u32()
                pos2d, uv = r.vec(2), r.vec(2)
                has_flap = r.flag()
                fw, a1, a2 = r.vec(3)
                r.take(24)
                fv.append(
                    {
                        "v": iv,
                        "pos2d": pos2d,
                        "uv": uv,
                        "flap": {"width": fw, "a1": a1, "a2": a2} if has_flap else None,
                    }
                )
            faces.append({"mat": mat, "part": part, "verts": fv})
        edges = []
        for _ in range(r.u32()):
            f1, f2, v1, v2 = r.u32(), r.u32(), r.u32(), r.u32()
            connected = r.u16() != 0
            r.u32()
            edges.append(
                {"f1": f1, "f2": None if f2 == 0xFFFFFFFF else f2, "v1": v1, "v2": v2, "connected": connected}
            )
        objects.append({"name": name, "visible": visible, "vertices": verts, "faces": faces, "edges": edges})

    materials = []
    for _ in range(r.u32()):
        name = r.string()
        r.take(4 * 16)
        color = list(struct.unpack("<4f", r.take(16)))  # RGBA used on the 2D pattern
        tex = r.texture(textures) if r.flag() else None
        materials.append({"name": name, "color": color, "texture": tex})

    unfold = None
    if r.flag():
        scale = r.f64()
        r.flag()  # padding
        r.bbox()
        parts = []
        for _ in range(r.u32()):
            obj, bb = r.u32(), r.bbox()
            pname = r.string() if ver >= 5 else ""
            lines = []
            for _ in range(r.u32()):
                hidden, typ = r.flag(), r.u32()
                r.u8()
                first = (r.u32(), r.u32())
                second = (r.u32(), r.u32()) if r.flag() else None
                lines.append({"hidden": hidden, "type": typ, "first": first, "second": second})
            parts.append({"obj": obj, "bbox": bb, "name": pname, "lines": lines})
        for _ in range(r.u32()):  # text boxes
            r.bbox()
            r.f64()
            r.u32()
            r.u32()
            r.string()
            for _ in range(r.u32()):
                r.string()
        for _ in range(2):  # two image lists
            for _ in range(r.u32()):
                r.bbox()
                r.texture(False)
        unfold = {"scale": scale, "parts": parts}
    if ver >= 6 and unfold and unfold["parts"]:
        for _ in range(r.u32()):
            r.take(4 * r.u32())

    r.take(4)
    hide_flat = r.flag()
    hide_angle = r.u32()  # folds flatter than this many degrees (180 = flat) are not drawn
    r.flag()
    r.take(16)
    ptype = r.u32()
    page = tuple(r.vec(2)) if ptype == 11 else PAGE.get(ptype, PAGE[0])
    if r.u32() != 0 and page[1] > page[0]:
        page = (page[1], page[0])
    margin_side, margin_top = r.u32(), r.u32()
    return {
        "version": ver,
        "locked": locked,
        "assembled_height": height,
        "objects": objects,
        "materials": materials,
        "unfold": unfold,
        "settings": {
            "page_size": page,
            "margin_side": margin_side,
            "margin_top": margin_top,
            "hide_fold_angle": hide_angle if hide_flat else None,
        },
    }


def _median(values):
    values = sorted(values)
    return values[len(values) // 2] if values else None


def stats(pdo):
    nv = sum(len(o["vertices"]) for o in pdo["objects"])
    faces = [f for o in pdo["objects"] for f in o["faces"]]
    edges = [e for o in pdo["objects"] for e in o["edges"]]
    two = [e for e in edges if e["f2"] is not None]
    return {
        "version": pdo["version"],
        "locked": pdo["locked"],
        "objects": len(pdo["objects"]),
        "vertices": nv,
        "faces": len(faces),
        "triangles": sum(len(f["verts"]) - 2 for f in faces),
        "edges": len(edges),
        "fold_edges": sum(1 for e in two if e["connected"]),
        "cut_edges": sum(1 for e in two if not e["connected"]),
        "boundary_edges": len(edges) - len(two),
        "parts": len(pdo["unfold"]["parts"]) if pdo["unfold"] else 0,
        "materials": len(pdo["materials"]),
        "textures": sum(1 for m in pdo["materials"] if m["texture"]),
        "page_size": pdo["settings"]["page_size"],
        "hide_fold_angle": pdo["settings"]["hide_fold_angle"],
        "scale": pdo["unfold"]["scale"] if pdo["unfold"] else None,
        "flap_width": _median([fv["flap"]["width"] for f in faces for fv in f["verts"] if fv["flap"]]),
    }


def to_obj(pdo):
    out, base = [], 1
    vt = 1
    for o in pdo["objects"]:
        out.append(f"o {o['name'] or 'object'}")
        out += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in o["vertices"]]
        for f in o["faces"]:
            for fv in f["verts"]:
                out.append(f"vt {fv['uv'][0]:.6f} {1 - fv['uv'][1]:.6f}")
        mat = None
        for f in o["faces"]:
            if f["mat"] != mat and f["mat"] < len(pdo["materials"]):
                mat = f["mat"]
                out.append(f"usemtl {pdo['materials'][mat]['name'] or 'mat' + str(mat)}")
            idx = []
            for fv in f["verts"]:
                idx.append(f"{fv['v'] + base}/{vt}")
                vt += 1
            out.append("f " + " ".join(idx))
        base += len(o["vertices"])
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    pdo = parse(Path(sys.argv[1]).read_bytes())
    for k, v in stats(pdo).items():
        print(f"{k:>15}: {v}")
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(to_obj(pdo), "utf-8")
        print("wrote", sys.argv[2])
