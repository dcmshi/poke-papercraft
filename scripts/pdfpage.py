"""A small PDF writer for the pages of a net: vector lines and real text over textured triangles.

unfold.render() draws a page with the calls of PIL's ImageDraw. A Pen takes those calls and passes
them on to the page picture, to a Canvas, or to both; a Canvas keeps them as the operators of a
PDF page, and a Document writes the pages out. Everything is given in the pixels of the page
picture (y down), so the picture and the PDF page are laid out by the same code and agree.

What a page holds:
- each texture once, as an image; every triangle draws it through a clipping path, placed by the
  affine map that takes the triangle's corners in the texture to its corners on the page (a
  texture's pixels are blended where the reader enlarges them; the page picture shows them as
  squares);
- colour past each outline (the bleed): the texture next to the edge, mirrored outwards and
  squeezed, so that it is the edge's own colours and not whatever lies beside it in the texture;
- lines, dashes, circles and polygons as paths, and words as text in an embedded font (the one
  PIL draws the page picture with, so that the words are as wide in both).

No dependency beyond PIL and numpy. Check a file with PyMuPDF, which is not a dependency:

    uv run --with pymupdf python -I -c "import fitz; d = fitz.open('x.pdf'); print(d.is_repaired, d[0].get_text())"
"""

from __future__ import annotations

import hashlib
import io
import math
import zlib

import numpy as np
from PIL import Image, ImageDraw, ImageFont

GROW_MM = 0.1  # a triangle is drawn this much larger than it is, so that neighbours leave no white hairline
BLEED_SQUEEZE = (
    0.08,
    0.08,
)  # the bleed shows the strip this deep (mm, then a share of the bleed) inside the edge
MAX_TILES = 16  # a triangle that runs over more repeats of its texture than this is drawn in one colour
SMOOTH = True  # ask the reader to blend a texture's pixels when it enlarges them, as Pepakura prints them
KAPPA = 0.5522847498  # a quarter circle as one Bezier curve


def _f(x: float, places: int = 3) -> str:
    s = f"{x:.{places}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _pts(*xy) -> str:
    return " ".join(_f(float(v)) for v in xy)


def _rgb(colour) -> str:
    return " ".join(_f(c / 255) for c in colour[:3])


def _escape(text: str) -> bytes:
    out = bytearray()
    for b in text.encode("cp1252", "replace"):
        if b in b"\\()":
            out += b"\\" + bytes([b])
        elif 32 <= b < 127:
            out.append(b)
        else:
            out += b"\\%03o" % b
    return bytes(out)


class Picture:
    """An image of a Document: its name on a page, its size and its pixels (to read one colour from)."""

    def __init__(self, name: str, im: Image.Image):
        self.name, self.width, self.height = name, im.width, im.height
        self.rgb = np.asarray(im.convert("RGB"))


class Canvas:
    """One page as PDF operators. Coordinates are pixels of the page picture, y down."""

    def __init__(self, doc: Document):
        self.doc = doc
        self.k = doc.dpi / 25.4
        self.round: list[str] = []  # the bleed round each corner of an outline, beneath everything
        self.under: list[str] = []  # the bleed along each side, beneath every piece
        self.fill: list[str] = []  # the triangles
        self.over: list[str] = []  # lines and words
        self.used: dict[str, int] = {}  # images drawn on this page -> their object
        self.caps: set[tuple] = set()
        self.state: dict[str, object] = {}

    # ---- colour

    def triangle(
        self, p, tex: Picture | None, t, colour, outline=(False, False, False), bleed_mm: float = 0.0
    ):
        """A triangle with corners p (3, 2) on the page, showing the texture between t (3, 2), its
        corners in the texture's pixels (repeating as a texture does), or the colour where there is
        no texture. outline says which sides (corner j to j + 1) are on the piece's outline: colour
        runs bleed_mm past those."""
        p = np.asarray(p, float)
        u, w = p[1] - p[0], p[2] - p[0]
        if abs(float(u[0] * w[1] - u[1] * w[0])) < 1e-9:
            return
        tiles, colour = self._tiles(tex, np.asarray(t, float), colour)
        paint = self._paint(tex, tiles, p, colour)
        self.fill.append(f"q {self._path(_grown(p, GROW_MM * self.k))} W n {paint} Q")
        if bleed_mm <= 0:
            return
        far = bleed_mm * self.k
        deep, share = BLEED_SQUEEZE[0] * self.k, BLEED_SQUEEZE[1]
        centre = p.mean(0)
        for j in range(3):
            if not outline[j]:
                continue
            a, b = p[j], p[(j + 1) % 3]
            along = b - a
            length = float(np.linalg.norm(along))
            if length < 1e-6:
                continue
            along = along / length
            out = np.array([along[1], -along[0]])
            if float(out @ (centre - a)) > 0:
                out = -out
            for at, uv in ((a, j), (b, (j + 1) % 3)):  # round each corner of the outline: its own colour
                key = (round(float(at[0]), 1), round(float(at[1]), 1))
                if key not in self.caps:
                    self.caps.add(key)
                    shade = colour
                    if tiles is not None and tex is not None:
                        c = np.asarray(t, float)[uv] * 0.85 + np.asarray(t, float).mean(0) * 0.15
                        shade = tex.rgb[int(math.floor(c[1])) % tex.height, int(math.floor(c[0])) % tex.width]
                    ring = [
                        at + far * np.array([math.cos(x), math.sin(x)]) for x in np.arange(8) * math.pi / 4
                    ]
                    self.round.append(f"{_rgb(shade)} rg {self._path(ring)} f")
            lap = GROW_MM * self.k
            quad = [a - out * lap, b - out * lap, b + out * far, a + out * far]
            # the strip just inside the edge, turned over the edge and stretched to the bleed's width
            depth = (p - a) @ out
            ghost = p - np.outer(depth, out) - np.outer((depth + deep) / share, out)
            self.under.append(f"q {self._path(quad)} W n {self._paint(tex, tiles, ghost, colour)} Q")

    def _tiles(self, tex: Picture | None, t: np.ndarray, colour):
        """The corners in the image's own square for each repeat of the texture the triangle runs
        over, or None with the one colour to use where it has no texture to show."""
        if tex is None:
            return None, colour
        q = t / (tex.width, tex.height)
        u, w = t[1] - t[0], t[2] - t[0]
        lo, hi = np.floor(q.min(0) + 1e-9).astype(int), np.ceil(q.max(0) - 1e-9).astype(int)
        hi = np.maximum(hi, lo + 1)
        count = int((hi - lo).prod())
        if (
            abs(float(u[0] * w[1] - u[1] * w[0])) < 1e-3 or count > MAX_TILES
        ):  # a point or a line of the texture
            c = t.mean(0)
            return None, tuple(int(x) for x in tex.rgb[int(math.floor(c[1])) % tex.height, int(math.floor(c[0])) % tex.width])  # fmt: skip
        tiles = []
        for i in range(int(lo[0]), int(hi[0])):
            for j in range(int(lo[1]), int(hi[1])):
                tiles.append(np.stack([q[:, 0] - i, 1.0 - (q[:, 1] - j)], 1))
        return tiles, colour

    def _paint(self, tex: Picture | None, tiles, p: np.ndarray, colour) -> str:
        if tiles is None or tex is None:
            box = np.concatenate([p.min(0) - 4 * self.k, p.max(0) - p.min(0) + 8 * self.k])
            return f"{_rgb(colour)} rg {_pts(*box)} re f"
        self.used[tex.name] = self.doc.number[tex.name]
        out = []
        for q in tiles:
            m = np.linalg.solve(np.column_stack([q, np.ones(3)]), p)  # [x y 1] of the image -> the page
            out.append(f"q {' '.join(_f(v, 5) for v in m.reshape(-1))} cm /{tex.name} Do Q")
        return " ".join(out)

    def picture(self, im: Image.Image, box, photo: bool = True):
        """An image in the box (x0, y0, x1, y1)."""
        pic = self.doc.image(im, photo)
        self.used[pic.name] = self.doc.number[pic.name]
        x0, y0, x1, y1 = (float(v) for v in box)
        self.over.append(f"q {_pts(x1 - x0, 0, 0, y0 - y1, x0, y1)} cm /{pic.name} Do Q")

    # ---- lines

    def _path(self, pts, close: bool = True) -> str:
        pts = [(float(q[0]), float(q[1])) for q in pts]
        return f"{_pts(*pts[0])} m " + " ".join(f"{_pts(*q)} l" for q in pts[1:]) + (" h" if close else "")

    def _set(self, **want):
        ops = {"stroke": "{} RG", "paint": "{} rg", "width": "{} w", "dash": "{} d", "cap": "{} J"}
        for key, value in want.items():
            if self.state.get(key) != value:
                self.state[key] = value
                self.over.append(ops[key].format(value))

    def _stroke(self, colour, width, dash=None):
        self._set(
            stroke=_rgb(colour),
            width=_f(float(width)),
            dash=f"[{_pts(*dash)}] 0" if dash else "[] 0",
            cap="0" if dash else "1",
        )

    def line(self, a, b, colour=(0, 0, 0), width: float = 1.0, dash=None):
        """A line; dash = lengths drawn and left out in turn."""
        self._stroke(colour, width, dash)
        self.over.append(f"{_pts(*a)} m {_pts(*b)} l S")

    def shape(self, path: str, fill, outline, width: float):
        if fill is not None:
            self._set(paint=_rgb(fill))
        if outline is not None:
            self._stroke(outline, width)
        self.over.append(f"{path} {'B' if fill is not None and outline is not None else 'f' if fill is not None else 'S'}")  # fmt: skip

    def polygon(self, pts, fill=None, outline=None, width: float = 1.0):
        self.shape(self._path(pts), fill, outline, width)

    def ellipse(self, box, fill=None, outline=None, width: float = 1.0):
        """As PIL draws it: the outline lies inside the box."""
        x0, y0, x1, y1 = (float(v) for v in box)
        inset = width / 2 if outline is not None else 0.0
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 - inset, (y1 - y0) / 2 - inset
        if rx <= 0 or ry <= 0:
            return
        kx, ky = rx * KAPPA, ry * KAPPA
        path = (
            f"{_pts(cx + rx, cy)} m {_pts(cx + rx, cy + ky, cx + kx, cy + ry, cx, cy + ry)} c "
            f"{_pts(cx - kx, cy + ry, cx - rx, cy + ky, cx - rx, cy)} c "
            f"{_pts(cx - rx, cy - ky, cx - kx, cy - ry, cx, cy - ry)} c "
            f"{_pts(cx + kx, cy - ry, cx + rx, cy - ky, cx + rx, cy)} c h"
        )
        self.shape(path, fill, outline, width)

    def rounded(self, box, radius: float, fill=None, outline=None, width: float = 1.0):
        x0, y0, x1, y1 = (float(v) for v in box)
        inset = width / 2 if outline is not None else 0.0
        x0, y0, x1, y1 = x0 + inset, y0 + inset, x1 - inset, y1 - inset
        if x1 <= x0 or y1 <= y0:
            return
        r = max(min(float(radius) - inset, (x1 - x0) / 2, (y1 - y0) / 2), 0.0)
        c = r * (1 - KAPPA)
        path = (
            f"{_pts(x0 + r, y0)} m {_pts(x1 - r, y0)} l {_pts(x1 - c, y0, x1, y0 + c, x1, y0 + r)} c "
            f"{_pts(x1, y1 - r)} l {_pts(x1, y1 - c, x1 - c, y1, x1 - r, y1)} c "
            f"{_pts(x0 + r, y1)} l {_pts(x0 + c, y1, x0, y1 - c, x0, y1 - r)} c "
            f"{_pts(x0, y0 + r)} l {_pts(x0, y0 + c, x0 + c, y0, x0 + r, y0)} c h"
        )
        self.shape(path, fill, outline, width)

    # ---- words

    def text(self, centre, text: str, font, colour=(0, 0, 0), halo: float = 0.0, halo_colour=(255, 255, 255),
             turn: float = 0.0):  # fmt: skip
        """Words centred on a point as PIL centres them (anchor "mm"), turned by turn degrees
        anticlockwise, with a rim of halo pixels round the letters."""
        if not text:
            return
        size = float(getattr(font, "size", 10))
        try:
            up, down = font.getmetrics()
            wide = float(font.getlength(text))
        except AttributeError:  # PIL without FreeType: its small bitmap font
            up, down, wide = size * 0.8, size * 0.2, self.doc.width(text) * size
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        dx, dy = -wide / 2, (up - down) / 2  # from the centre to where the baseline starts, y down
        x = float(centre[0]) + dx * c + dy * s
        y = float(centre[1]) - dx * s + dy * c
        self.doc.font_used = True
        place = f"/F1 {_f(size)} Tf {_pts(c, -s, -s, -c, x, y)} Tm ({_escape(text).decode('latin-1')}) Tj"
        if halo > 0:  # the rim is not text of its own to whoever reads the page
            self.over.append(
                f"/Span <</ActualText ()>> BDC q 1 j {_rgb(halo_colour)} RG {_f(2 * float(halo))} w "
                f"BT 1 Tr {place} ET Q EMC"
            )
        self.over.append(f"q {_rgb(colour)} rg BT {place} ET Q")

    def content(self) -> bytes:
        s = 72.0 / self.doc.dpi
        head = f"{_pts(s, 0, 0, -s, 0, self.doc.size[1])} cm 1 J 1 j"
        return "\n".join([head, *self.round, *self.under, *self.fill, *self.over]).encode("latin-1")


def _grown(p: np.ndarray, by: float) -> list:
    """The triangle's outline moved outwards by so much; a sharp corner is cut off, not drawn to a point."""
    centre = p.mean(0)
    out, way = [], []
    for j in range(3):
        d = p[(j + 1) % 3] - p[j]
        d = d / max(float(np.linalg.norm(d)), 1e-12)
        n = np.array([d[1], -d[0]])
        way.append(d)
        out.append(-n if float(n @ (centre - p[j])) > 0 else n)
    pts = []
    for j in range(3):  # the corner between the side that arrives (j - 1) and the side that leaves (j)
        n1, n2, d1, d2 = out[j - 1], out[j], way[j - 1], way[j]
        if float(d1 @ -d2) > 0.5:  # sharper than 60 degrees
            pts += [p[j] + by * (n1 + d1), p[j] + by * (n2 - d2)]
        else:
            m = n1 + n2
            pts.append(p[j] + by * m / max(1.0 + float(n1 @ n2), 1e-6))
    return pts


class Document:
    """The pages of one PDF file. page is its size in mm; dpi is that of the page pictures, whose
    pixels every coordinate is given in."""

    def __init__(self, page, dpi: float, title: str = ""):
        self.page_mm, self.dpi, self.title = (float(page[0]), float(page[1])), float(dpi), title
        self.size = (self.page_mm[0] * 72 / 25.4, self.page_mm[1] * 72 / 25.4)  # in points
        self.pages: list[Canvas] = []
        self.objects: list[bytes] = [b"", b""]  # the catalogue and the page list, written last
        self.number: dict[str, int] = {}  # image name -> object
        self.known: dict[tuple, Picture] = {}
        self.font_used = False
        self._widths: list[int] | None = None

    def canvas(self) -> Canvas:
        self.pages.append(Canvas(self))
        return self.pages[-1]

    def _add(self, body: bytes) -> int:
        self.objects.append(body)
        return len(self.objects)

    def _stream(self, head: str, data: bytes, packed: bool = False) -> int:
        if not packed:
            data = zlib.compress(data, 9)
            head += " /Filter /FlateDecode"
        return self._add(
            f"<< {head} /Length {len(data)} >>\nstream\n".encode("latin-1") + data + b"\nendstream"
        )

    def image(self, im: Image.Image, photo: bool = False) -> Picture:
        """The image as part of this file, once however often it is asked for. photo: a picture
        that may be stored as a JPEG; a texture is kept exactly."""
        if im.mode not in ("RGB", "RGBA", "L"):
            im = im.convert("RGBA" if "A" in im.mode or "transparency" in im.info else "RGB")
        key = (im.size, im.mode, photo, hashlib.md5(im.tobytes()).digest())
        if key in self.known:
            return self.known[key]
        head = f"/Type /XObject /Subtype /Image /Width {im.width} /Height {im.height} /BitsPerComponent 8"
        if im.mode == "RGBA":
            alpha = im.getchannel("A")
            if int(np.asarray(alpha).min()) < 255:
                mask = self._stream(head + " /ColorSpace /DeviceGray", alpha.tobytes())
                head += f" /SMask {mask} 0 R"
            im = im.convert("RGB")
        head += " /ColorSpace " + ("/DeviceGray" if im.mode == "L" else "/DeviceRGB")
        if SMOOTH:
            head += " /Interpolate true"
        if photo and im.width * im.height > 256 * 256 and "SMask" not in head:
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=90)
            number = self._stream(head + " /Filter /DCTDecode", buf.getvalue(), packed=True)
        else:
            number = self._stream(head, im.tobytes())
        pic = Picture(f"Im{len(self.known) + 1}", im)
        self.number[pic.name] = number
        self.known[key] = pic
        return pic

    def width(self, text: str) -> float:
        """How wide the words are in the file's font, in ems."""
        return sum(self._font_widths()[b - 32] for b in text.encode("cp1252", "replace") if b >= 32) / 1000

    def _font_widths(self) -> list[int]:
        if self._widths is None:
            font = ImageFont.load_default(size=1000) if _font_file() else None
            if font is None:
                self._widths = [HELVETICA[c - 32] if c < 127 else 556 for c in range(32, 256)]
            else:
                self._widths = [
                    round(font.getlength(bytes([c]).decode("cp1252", "replace"))) for c in range(32, 256)
                ]
        return self._widths

    def _font(self) -> int:
        data = _font_file()
        if data is None:  # one of the fonts every reader has
            return self._add(
                b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            )
        font = ImageFont.load_default(size=1000)
        if not isinstance(font, ImageFont.FreeTypeFont):
            raise TypeError("a font file without FreeType")
        up, down = font.getmetrics()
        file = self._stream(f"/Length1 {len(data)}", data)
        name = "".join(str(x) for x in font.getname() if x).replace(" ", "") or "PagesFont"
        about = self._add(
            f"<< /Type /FontDescriptor /FontName /{name} /Flags 32 /FontBBox [-300 {-down} 1300 {up}] "
            f"/ItalicAngle 0 /Ascent {up} /Descent {-down} /CapHeight {round(up * 0.72)} /StemV 80 "
            f"/FontFile2 {file} 0 R >>".encode("latin-1")
        )
        widths = " ".join(str(w) for w in self._font_widths())
        return self._add(
            f"<< /Type /Font /Subtype /TrueType /BaseFont /{name} /FirstChar 32 /LastChar 255 "
            f"/Widths [{widths}] /FontDescriptor {about} 0 R /Encoding /WinAnsiEncoding >>".encode("latin-1")
        )

    def write(self) -> bytes:
        """The file. A Document is written once."""
        font = self._font() if self.font_used else None
        kids = []
        for page in self.pages:
            content = self._stream("", page.content())
            res = (f"/Font << /F1 {font} 0 R >> " if font else "") + (
                "/XObject << " + " ".join(f"/{n} {o} 0 R" for n, o in sorted(page.used.items())) + " >>"
                if page.used
                else ""
            )
            kids.append(
                self._add(
                    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {_pts(*self.size)}] "
                    f"/Resources << {res} >> /Contents {content} 0 R >>".encode("latin-1")
                )
            )
        self.objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
        self.objects[1] = (
            f"<< /Type /Pages /Count {len(kids)} /Kids [{' '.join(f'{k} 0 R' for k in kids)}] >>".encode(
                "latin-1"
            )
        )
        info = self._add(b"<< /Producer (poke-papercraft) /Title (" + _escape(self.title) + b") >>")
        out = bytearray(b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n")
        starts = []
        for n, body in enumerate(self.objects, 1):
            starts.append(len(out))
            out += f"{n} 0 obj\n".encode("latin-1") + body + b"\nendobj\n"
        xref = len(out)
        out += f"xref\n0 {len(starts) + 1}\n".encode("latin-1") + b"0000000000 65535 f \n"
        out += b"".join(f"{s:010d} 00000 n \n".encode("latin-1") for s in starts)
        out += (
            f"trailer\n<< /Size {len(starts) + 1} /Root 1 0 R /Info {info} 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        ).encode("latin-1")
        return bytes(out)


def _font_file() -> bytes | None:
    """The TrueType file of the font PIL draws with, where it has one."""
    data = getattr(ImageFont.load_default(size=10), "font_bytes", None)
    return data if isinstance(data, bytes) and data[:4] == b"\x00\x01\x00\x00" else None


# Helvetica's widths for the characters 32 to 126, for a PIL that has no font file to embed
HELVETICA = [
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556,
    556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667,
    556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556,
    556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722,
    500, 500, 500, 334, 260, 334, 584,
]  # fmt: skip


class Pen:
    """Draws with ImageDraw's calls on a page picture, on a Canvas, or on both."""

    def __init__(self, im: Image.Image | None = None, canvas: Canvas | None = None):
        self.im, self.canvas = im, canvas
        self.d = ImageDraw.Draw(im) if im is not None else None

    def line(self, xy, fill=(0, 0, 0), width: int = 1):
        if self.d is not None:
            self.d.line(xy, fill=fill, width=width)
        if self.canvas is not None:
            self.canvas.line(xy[0], xy[1], fill, width)

    def dash(self, a, b, pattern, width, fill=(0, 0, 0)):
        """Only on the canvas: unfold.dashed() draws the dashes of the picture one by one."""
        if self.canvas is not None:
            self.canvas.line(a, b, fill, width, pattern)

    def polygon(self, xy, fill=None, outline=None, width: int = 1):
        if self.d is not None:
            self.d.polygon(xy, fill=fill, outline=outline, width=width)
        if self.canvas is not None:
            self.canvas.polygon(xy, fill, outline, width)

    def ellipse(self, xy, fill=None, outline=None, width: int = 1):
        if self.d is not None:
            self.d.ellipse(xy, fill=fill, outline=outline, width=width)
        if self.canvas is not None:
            self.canvas.ellipse(xy, fill, outline, width)

    def rounded_rectangle(self, xy, radius: float = 0, fill=None, outline=None, width: int = 1):
        if self.d is not None:
            self.d.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)
        if self.canvas is not None:
            self.canvas.rounded(xy, radius, fill, outline, width)

    def text(
        self, xy, text, fill=(0, 0, 0), font=None, anchor: str = "mm", stroke_width: int = 0, stroke_fill=None
    ):
        if anchor != "mm":
            raise ValueError("words are placed by their middle")
        if self.d is not None:
            self.d.text(xy, text, fill=fill, font=font, anchor=anchor, stroke_width=stroke_width,
                        stroke_fill=stroke_fill)  # fmt: skip
        if self.canvas is not None:
            self.canvas.text(xy, text, font, fill, stroke_width, stroke_fill or (255, 255, 255))

    def textlength(self, text, font) -> float:
        return float(font.getlength(text))

    def words(self, centre, text, font, fill, halo: int, size, turn: float = 0.0, smooth: bool = False):
        """Words with a white rim, turned by turn degrees: pasted onto the picture as a tile of
        size (w, h) pixels, written on the canvas as turned text."""
        if self.im is not None:
            tile = Image.new("RGBA", (int(size[0]), int(size[1])), (255, 255, 255, 0))
            ImageDraw.Draw(tile).text((tile.width / 2, tile.height / 2), text, fill=(*fill[:3], 255), font=font,
                                      anchor="mm", stroke_width=halo, stroke_fill=(255, 255, 255, 255))  # fmt: skip
            if turn:
                tile = tile.rotate(
                    turn,
                    expand=True,
                    resample=Image.Resampling.BICUBIC if smooth else Image.Resampling.NEAREST,
                )
            self.im.paste(tile, (round(centre[0] - tile.width / 2), round(centre[1] - tile.height / 2)), tile)
        if self.canvas is not None:
            self.canvas.text(centre, text, font, fill, halo, (255, 255, 255), turn)
