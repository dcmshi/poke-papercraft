"""Reader and writer for Pepakura Designer .pdo files (reads format versions 3-6, writes 5).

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

import math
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
        texts = []
        for _ in range(
            r.u32()
        ):  # text boxes: what the designer wrote on the sheets ("Left Gill", "Head goes here")
            box = r.bbox()
            spacing, colour, size, font = r.f64(), r.u32(), r.u32(), r.string()
            texts.append(
                {
                    "bbox": box,
                    "lines": [r.string() for _ in range(r.u32())],
                    "line_spacing": spacing,
                    "colour": colour,
                    "font_size": size,
                    "font": font,
                }
            )
        for _ in range(2):  # two image lists
            for _ in range(r.u32()):
                r.bbox()
                r.texture(False)
        unfold = {"scale": scale, "parts": parts, "texts": texts}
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


class W:
    """Writes the pieces of a .pdo file; the counterpart of R."""

    def __init__(self):
        self.b = bytearray()

    def u8(self, v):
        self.b += struct.pack("<B", int(v))

    def u16(self, v):
        self.b += struct.pack("<H", v)

    def u32(self, v):
        self.b += struct.pack("<I", v & 0xFFFFFFFF)

    def f32(self, *v):
        self.b += struct.pack(f"<{len(v)}f", *v)

    def f64(self, *v):
        self.b += struct.pack(f"<{len(v)}d", *(float(x) for x in v))

    def string(self, text):
        raw = text.encode("ascii", "replace") + b"\0"
        self.u32(len(raw))
        self.b += raw


PAGE_TYPE = {(210.0, 297.0): 0, (215.9, 279.4): 9}  # the two this project lays out on
# Pepakura steps from sheet to sheet by its own size for a named page, in whole millimetres: Letter
# is 216 x 279 to it, so pages stepped by 279.4 drift 0.4 mm a row and the third row spills over.
PAGE_STEP = {9: (216.0, 279.0)}


TEXT_COLOUR = 0xFF8000  # the blue the designers type their part names in (blue, green, red bytes)
TEXT_DARK, TEXT_LIGHT = 0x202020, 0xFFFFFF  # what a label is typed in where the blue would not show
TEXT_CONTRAST = (
    2.5  # the least contrast (as WCAG counts it, 1 to 21) at which the blue is kept; on white it has 3.8
)
TEXT_FONT = "Arial"
NOTE_SIZE = 6  # points: "Head goes here" and the numbers of glue lines, about as large as the PDF has them
NOTE_EDGE_MM = 3.0  # such a note stays this far inside its sheet's printable area


def contrast(a, b) -> float:
    """The contrast of two colours (r, g, b of 0 to 255) as WCAG 2 counts it: 1 (alike) to 21."""

    def light(c):
        x = [v / 255 for v in c[:3]]
        x = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in x]
        return 0.2126 * x[0] + 0.7152 * x[1] + 0.0722 * x[2]

    hi, lo = sorted((light(a), light(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _rgb(colour: int) -> tuple[int, int, int]:
    return colour & 0xFF, (colour >> 8) & 0xFF, (colour >> 16) & 0xFF  # stored as blue, green, red bytes


def text_colour(under: list) -> int:
    """The colour to type a label in, given the colours (r, g, b) it lies on: the designers' blue
    where that shows (a mean contrast of TEXT_CONTRAST or more), otherwise near-black or white,
    whichever shows better."""
    if not under:
        return TEXT_COLOUR

    def mean(colour):
        return sum(contrast(_rgb(colour), u) for u in under) / len(under)

    if mean(TEXT_COLOUR) >= TEXT_CONTRAST:
        return TEXT_COLOUR
    return max((TEXT_DARK, TEXT_LIGHT), key=mean)


def colours_under(bbox, corners, mesh, pictures: dict) -> list:
    """The colours of the sheet under a text box (x, y, w, h in the sheet's mm): at nine points
    of it, the texture or the material colour of the triangle there, white where there is none.
    corners = (m, 3, 2), each triangle on the sheet; pictures caches each texture as an array."""
    import numpy as np

    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    den = np.where(np.abs(den) < 1e-12, np.inf, den)
    out = []
    for fx in (0.15, 0.5, 0.85):
        for fy in (0.15, 0.5, 0.85):
            x, y = bbox[0] + fx * bbox[2], bbox[1] + fy * bbox[3]
            w0 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / den
            w1 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / den
            hit = np.nonzero((w0 >= 0) & (w1 >= 0) & (w0 + w1 <= 1))[0]
            if not len(hit):
                out.append((255, 255, 255))
                continue
            i = int(hit[0])
            m = int(mesh.mats[i])
            tex = mesh.textures[m] if m < len(mesh.textures) else None
            if tex is None:
                col = mesh.colors[m] if m < len(mesh.colors) and mesh.colors[m] else (255, 255, 255)
                out.append(tuple(int(v) for v in col[:3]))
                continue
            if m not in pictures:
                pictures[m] = np.asarray(tex.convert("RGB"))
            pic = pictures[m]
            uv = np.asarray(mesh.uvs[i], float)
            u, v = w0[i] * uv[0] + w1[i] * uv[1] + (1 - w0[i] - w1[i]) * uv[2]
            px = pic[
                int(np.floor(v * pic.shape[0])) % pic.shape[0], int(np.floor(u * pic.shape[1])) % pic.shape[1]
            ]
            out.append(tuple(int(t) for t in px))
    return out


def text_box(centre, lines: list[str], size: int = 10) -> dict:
    """A text box as parse() gives them, centred on a point of the sheet (mm, y down)."""
    high = size * 0.47625  # a line of 10-point text is 4.7625 mm high in the designers' files
    wide = max(len(line) for line in lines) * size * 0.19
    return {
        "bbox": [
            float(centre[0]) - wide / 2,
            float(centre[1]) - high * len(lines) / 2,
            wide,
            high * len(lines),
        ],
        "lines": lines,
        "line_spacing": 1.0,
        "colour": TEXT_COLOUR,
        "font_size": size,
        "font": TEXT_FONT,
    }


def tab_shape(poly) -> tuple[float, float, float]:
    """(height, angle at the edge's second corner, angle at its first) of a glue tab (p0, p1, t1, t0).

    That is the order a file keeps them in: Pepakura Designer 6 draws the first angle at the far
    end of the edge (seen by opening a file whose tabs were all 20 degrees at one end and 70 at
    the other and printing it)."""
    p0, p1, t1, t0 = ((float(q[0]), float(q[1])) for q in poly)

    def angle(at, along, tip):
        u, w = (along[0] - at[0], along[1] - at[1]), (tip[0] - at[0], tip[1] - at[1])
        return math.atan2(abs(u[0] * w[1] - u[1] * w[0]), u[0] * w[0] + u[1] * w[1])

    length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    height = abs((p1[0] - p0[0]) * (t0[1] - p0[1]) - (p1[1] - p0[1]) * (t0[0] - p0[0])) / max(length, 1e-12)
    return height, angle(p1, p0, t1), angle(p0, p1, t0)


def two_faces_an_edge(v, f, edges, folded, island):
    """The corners and triangles again with no edge on more than two triangles, and the folds.

    Pepakura Designer stops (an access violation) on a file where three triangles meet on an edge,
    as they do where a game model's shells were joined along a line (Ho-Oh's wing roots, a leaf on
    a stalk), or where two triangles on an edge face opposite ways (a card's back against a body). Corners are told apart and put back together only across the pairs of sides the net
    knows (its folds first, then one cut a side); where an edge still has more than two triangles
    the cut pairs of the extra ones are let go, then those of their whole pieces, so the extra
    triangles get corners of their own there. A let-go cut is an open edge in the file: its tab
    is kept but Pepakura no longer knows which edge it glues to. A model with no such edge comes
    back as it was. Returns (verts, faces, {(face, side): (face, side) across each fold}).
    """
    import numpy as np

    sides: dict[tuple, tuple] = {}
    fold_pair: dict[tuple, tuple] = {}
    for e in sorted(edges, key=lambda e: e.key not in folded):  # folds first
        a, b = (int(e.f), int(e.kf)), (int(e.g), int(e.kg))
        if a in sides or b in sides or f[a[0], a[1]] == f[b[0], b[1]]:  # taken, or the two face the same way
            continue
        if e.key in folded and island[e.f] == island[e.g]:
            fold_pair[a], fold_pair[b] = b, a
        sides[a], sides[b] = b, a
    by_key: dict[tuple, list] = {}
    for i, tri in enumerate(f):
        for k in range(3):
            by_key.setdefault(tuple(sorted((int(tri[k]), int(tri[(k + 1) % 3])))), []).append((i, k))

    def alike(a, b, faces=f) -> bool:  # both walk the edge the same way: one of them faces inwards
        return faces[a[0], a[1]] == faces[b[0], b[1]]

    if all(len(u) == 1 or (len(u) == 2 and not alike(*u)) for u in by_key.values()):
        return v, f, fold_pair
    for u in by_key.values():  # two triangles on an edge that the net did not pair are still neighbours
        if len(u) == 2 and u[0] not in sides and u[1] not in sides and not alike(*u):
            sides[u[0]], sides[u[1]] = u[1], u[0]

    def build():
        parent = list(range(3 * len(f)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for (i, k), (j, kj) in sides.items():
            for c in (k, (k + 1) % 3):
                for d in (kj, (kj + 1) % 3):
                    if f[i, c] == f[j, d]:
                        parent[find(3 * i + c)] = find(3 * j + d)
        return np.array([find(x) for x in range(3 * len(f))]).reshape(-1, 3)

    def let_go(faces) -> bool:
        gone = [a for a in sides if a[0] in faces and a not in fold_pair]
        for a in gone:
            sides.pop(sides.pop(a), None)
        return bool(gone)

    for _ in range(2 * len(f)):
        g = build()
        again: dict[tuple, list] = {}
        for i in range(len(f)):
            for k in range(3):
                again.setdefault(tuple(sorted((int(g[i, k]), int(g[i, (k + 1) % 3])))), []).append((i, k))
        extra = set()
        for u in again.values():
            if len(u) == 2 and alike(u[0], u[1], g):
                extra.add(u[1][0] if u[0] in fold_pair else u[0][0])
            elif len(u) > 2:
                keep = next((a for a in u if a in fold_pair and fold_pair[a] in u), u[0])
                kept = {keep, sides.get(keep, keep)}
                extra |= {a[0] for a in u if a not in kept}
        if not extra:
            break
        if not let_go(extra) and not let_go(
            {i for i in range(len(f)) if island[i] in {island[j] for j in extra}}
        ):
            break  # only folds hold them together: leave it
    ids, flat = np.unique(g, return_inverse=True)
    first = np.zeros(len(ids), int)
    first[flat.reshape(-1)] = f.reshape(-1)
    return v[first], flat.reshape(-1, 3), fold_pair


def write(
    mesh, pos, island, folded, edges, flaps, place, page, margin, flap_mm=5.0, author="poke-papercraft",
    labels: dict | None = None, names: dict | None = None, hide_fold_deg: float = 4.0, notes: list | None = None,
) -> bytes:  # fmt: skip
    """A net as a Pepakura Designer file (the layout Designer 3 writes, which later versions open).

    mesh: verts (n,3), faces (m,3) triangles, uvs (m,3,2) with v down the image, mats (m,),
    textures (PIL images or None), colors, scale (mesh units to mm). pos, island, folded, edges,
    flaps and place are what unfold() and layout() give: each triangle's corners on its piece,
    its piece, the folded edges, every inner edge, the glue tabs, and where each piece lies on
    which page. The pieces keep their places: Pepakura shows the pages two across, and prints one
    sheet for each of ours (its margin is written three millimetres narrower than ours, see below).

    labels = {piece: its number in the build order} and names = {piece: its body part} are typed
    on the sheet as text boxes, the number in the piece's roomiest triangle and the name under it,
    where the PDF has them and as the designers' files carry their part names. Every glue tab is
    on the side of its cut that the PDF has it on, as high and as tapered as there; a cut whose
    tab had no room (a loose strip in the PDF) gets a plain tab, since a file has no loose strips.
    Folds flatter than hide_fold_deg degrees are left undrawn, as on the pages.

    notes = [{"page": which of our pages, "at": (x, y) in mm from that page's top left corner,
    "lines": [...]}] are typed as they are, centred there: "Head goes here" where a limb joins a
    piece and the number of each line a thin sheet is glued along (NOTE_SIZE points). Each is kept
    NOTE_EDGE_MM inside the printable area of its own sheet, since Pepakura prints what reaches
    over it on the next sheet. Every text box is typed in the designers' blue where that shows on
    the colours under it, and in near-black or white where it would not (text_colour).

    Follows the format notes in dpethes/pdo-tools and what the designers' own files hold.
    """
    import hashlib

    import numpy as np

    v, f = np.asarray(mesh.verts, float), np.asarray(mesh.faces, int)
    v, f, fold_pair = two_faces_an_edge(v, f, edges, folded, island)
    ids = sorted({int(i) for i in island})
    piece = {isl: n for n, isl in enumerate(ids)}
    # Pepakura prints what lies inside the margins and puts the rest on the next sheet over, so a
    # tab laid on our margin line would cost a sheet for half its outline. The file's margin is a
    # three millimetres less than ours (with one or two, a piece lying on our line still cost Pepakura a sheet):
    # every piece is where we put it and nothing touches the line.
    inset = max(math.floor(margin) - 3, 0)
    step = PAGE_STEP.get(PAGE_TYPE.get((float(page[0]), float(page[1])), 11), page)
    room = (step[0] - 2 * inset, step[1] - 2 * inset)

    def sheet_origin(page_i):  # where a page's printable area starts on the sheet: two pages across
        return np.array([(page_i % 2) * room[0], (page_i // 2) * room[1]])

    def on_sheet(isl, pts):  # mm from the top left of the first page's printable area, y down
        r, t, page_i = place[isl]
        q = np.asarray(pts, float) @ r.T + t
        return np.stack([q[..., 0] - inset, page[1] - q[..., 1] - inset], -1) + sheet_origin(page_i)

    corners = np.array([on_sheet(int(island[i]), pos[i]) for i in range(len(f))])
    lo = {isl: np.full(2, np.inf) for isl in ids}
    hi = {isl: np.full(2, -np.inf) for isl in ids}
    for i in range(len(f)):
        isl = int(island[i])
        lo[isl], hi[isl] = np.minimum(lo[isl], corners[i].min(0)), np.maximum(hi[isl], corners[i].max(0))
    tab_on = {}  # (face, side) that carries a tab -> its height and two angles, see tab_shape
    for fl in flaps:
        i, k = fl["face"], fl["k"]
        isl = int(island[i])
        if fl["poly"] is not None:
            tab_on[(i, k)] = tab_shape(fl["poly"])
            q = on_sheet(isl, fl["poly"])
        else:  # a loose strip in the PDF: a plain tab here, unless it would reach over the sheet's
            # margin, where Pepakura would print a whole sheet more for it
            p0, p1, far = (np.asarray(pos[i][j], float) for j in (k, (k + 1) % 3, (k + 2) % 3))
            along = (p1 - p0) / max(float(np.linalg.norm(p1 - p0)), 1e-9)
            out = np.array([along[1], -along[0]])
            out = -out if float(out @ (far - p0)) > 0 else out
            q = on_sheet(isl, [p0, p1, p1 + out * flap_mm, p0 + out * flap_mm])
            first = sheet_origin(place[isl][2])
            if (q < first + 0.5).any() or (q > first + room - 0.5).any():
                continue
            tab_on[(i, k)] = (flap_mm, math.pi / 4, math.pi / 4)
        lo[isl], hi[isl] = np.minimum(lo[isl], q.min(0)), np.maximum(hi[isl], q.max(0))
    fold_side = {(e.f, e.kf) for e in edges if (e.f, e.kf) in fold_pair}  # a fold is marked on one side too

    users: dict[tuple, list] = {}
    for i, tri in enumerate(f):
        for k in range(3):
            users.setdefault(tuple(sorted((int(tri[k]), int(tri[(k + 1) % 3])))), []).append((i, k))

    w = W()
    w.b += b"version 3\n"
    w.u32(5)
    w.u32(0)  # one byte a character
    w.u32(300)
    w.string("Pepakura Designer 3")
    w.u32(0)  # strings are stored as they are
    w.string("en-US")
    w.string("us-ascii")
    w.u32(0)  # not locked
    w.string(hashlib.md5(f"{len(users) + len(f)}0".encode()).hexdigest())
    w.u8(0)
    w.u8(0)
    w.f64(float(np.ptp(v, axis=0).max()))
    w.f64(*((v.min(0) + v.max(0)) / 2))

    w.u32(1)  # one object
    w.string("model")
    w.u8(1)
    w.u32(len(v))
    for x in v:
        w.f64(*x)
    w.u32(len(f))
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    for i, tri in enumerate(f):
        isl = int(island[i])
        w.u32(int(mesh.mats[i]))
        w.u32(piece[isl])
        w.f64(*n[i], -float(n[i] @ v[tri[0]]))
        w.u32(3)
        for k in range(3):
            w.u32(int(tri[k]))
            w.f64(*(corners[i, k] - lo[isl]))
            w.f64(
                float(mesh.uvs[i][k][0]), float(mesh.uvs[i][k][1]) - 1.0
            )  # Pepakura counts v up from the bottom
            w.u8((i, k) in tab_on or (i, k) in fold_side)
            w.f64(*tab_on.get((i, k), (flap_mm, math.pi / 4, math.pi / 4)))
            w.b += bytes(24)
    w.u32(len(users))
    for u in users.values():
        (fa, ka) = u[0]
        w.u32(fa)
        w.u32(u[1][0] if len(u) > 1 else 0xFFFFFFFF)
        w.u32(int(f[fa, ka]))
        w.u32(int(f[fa, (ka + 1) % 3]))
        w.u16(1 if len(u) > 1 and fold_pair.get(u[0]) == u[1] else 0)
        w.u32(0)

    w.u32(len(mesh.textures))
    for m, tex in enumerate(mesh.textures):
        w.string(f"material {m + 1}")
        c = mesh.colors[m] if m < len(mesh.colors) and mesh.colors[m] else (255, 255, 255)
        r_, g_, b_ = (1.0, 1.0, 1.0) if tex is not None else tuple(x / 255 for x in c[:3])
        w.f32(r_, g_, b_, 1.0, r_, g_, b_, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, r_, g_, b_)
        w.u8(tex is not None)
        if tex is not None:
            rgb = tex.convert("RGB")
            z = zlib.compress(rgb.tobytes(), 9)
            w.u32(rgb.width)
            w.u32(rgb.height)
            w.u32(len(z))
            w.b += z

    w.u8(1)  # the model is unfolded
    w.f64(float(mesh.scale))
    w.u8(0)
    every_lo, every_hi = np.min(list(lo.values()), axis=0), np.max(list(hi.values()), axis=0)
    w.f64(*every_lo, *(every_hi - every_lo))
    w.u32(len(ids))
    faces_of: dict[int, list] = {isl: [] for isl in ids}
    for i in range(len(f)):
        faces_of[int(island[i])].append(i)
    for isl in ids:
        w.u32(0)
        w.f64(*lo[isl], *(hi[isl] - lo[isl]))
        w.string(f"piece {piece[isl] + 1}")
        lines = []
        for i in faces_of[isl]:
            for k in range(3):
                other = fold_pair.get((i, k))
                if other is not None:
                    if i < other[0]:  # a fold is listed once, with both its faces
                        lines.append(((i, int(f[i, k])), (other[0], int(f[other[0], other[1]]))))
                else:
                    lines.append(((i, int(f[i, k])), None))
        w.u32(len(lines))
        for first, second in lines:
            w.u8(0)
            w.u32(0)
            w.u8(1)
            w.u32(first[0])
            w.u32(first[1])
            w.u8(second is not None)
            if second is not None:
                w.u32(second[0])
                w.u32(second[1])
    texts = []
    if labels or names:
        roomiest: dict[int, tuple[float, np.ndarray]] = {}  # the largest inscribed circle of each piece
        for i in range(len(f)):  # found on the piece as unfolded, so that it is the triangle the PDF marks
            p = np.asarray(pos[i], float)
            side = [float(np.linalg.norm(p[(j + 1) % 3] - p[(j + 2) % 3])) for j in range(3)]
            u, t = p[1] - p[0], p[2] - p[0]
            radius = abs(float(u[0] * t[1] - u[1] * t[0])) / max(sum(side), 1e-9)
            if radius > roomiest.get(int(island[i]), (0.0, None))[0]:
                centre = (side[0] * p[0] + side[1] * p[1] + side[2] * p[2]) / sum(side)
                roomiest[int(island[i])] = (radius, centre)
        for isl in ids:
            if isl not in roomiest:
                continue
            c = on_sheet(isl, roomiest[isl][1])
            if labels and isl in labels:
                texts.append(text_box(c, [str(labels[isl])]))
            if names and names.get(isl):
                texts.append(text_box((c[0], c[1] + 5.0), str(names[isl]).split("\n"), 8))
            for t in texts[
                -2:
            ]:  # a name near the edge is moved in: over the edge it would be on the next sheet
                first = sheet_origin(place[isl][2])
                for axis in (0, 1):
                    most = first[axis] + room[axis] - 1.0 - t["bbox"][2 + axis]
                    t["bbox"][axis] = float(max(first[axis] + 1.0, min(t["bbox"][axis], most)))
    for note in notes or []:
        lines = [str(x) for x in note["lines"] if str(x)]
        if not lines:
            continue
        first = sheet_origin(int(note["page"]))
        at = np.asarray(note["at"], float) - inset + first
        t = text_box(at, lines, NOTE_SIZE)
        for axis in (0, 1):
            most = first[axis] + room[axis] - NOTE_EDGE_MM - t["bbox"][2 + axis]
            t["bbox"][axis] = float(max(first[axis] + NOTE_EDGE_MM, min(t["bbox"][axis], most)))
        texts.append(t)
    pictures: dict = {}
    for t in texts:  # each in a colour that shows on what it lies on: the piece's own colours there
        t["colour"] = text_colour(colours_under(t["bbox"], corners, mesh, pictures))
    w.u32(len(texts))
    for t in texts:
        w.f64(*t["bbox"], t["line_spacing"])
        w.u32(t["colour"])
        w.u32(t["font_size"])
        w.string(t["font"])
        w.u32(len(t["lines"]))
        for line in t["lines"]:
            w.string(line)
    w.u32(0)  # no pictures over the pieces
    w.u32(0)  # nor under them

    w.b += bytes([1, 0, 0, 1])  # show flaps, no edge numbers, numbers outside, use the materials
    w.u8(1)
    w.u32(round(180 - hide_fold_deg))  # folds flatter than this are not drawn (180 is flat)
    w.u8(0)
    for x in (3, 2, 0, 5):  # line styles for mountain, valley and cut; size of the edge numbers
        w.u32(x)
    kind = PAGE_TYPE.get((float(page[0]), float(page[1])), 11)
    w.u32(kind)
    if kind == 11:
        w.f64(page[0], page[1])
    w.u32(0)  # upright
    w.u32(inset)
    w.u32(inset)
    w.f64(1.0, 1.0, -1.0, -1.0, -1.0, -1.0)
    w.f64(2.0, 1.0, 0.5, 1.0, -1.0, -1.0)
    w.u8(1)
    w.f64(4.0)
    w.string(author)
    w.string("")
    w.u32(0x270F)
    return bytes(w.b)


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
