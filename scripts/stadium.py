"""Read the 3D Pokémon models out of a Pokémon Stadium 2 (N64) ROM image you own.

    uv run python -I scripts/stadium.py ROM.z64 OUT_DIR --dex 1 4 7 25        # OBJ + MTL + PNG per species,
                                                                              # and a picture from four sides
    uv run python -I scripts/stadium.py ROM.z64 OUT_DIR --dex 7 --unfold      # and unfold it straight away
    uv run python -I scripts/stadium.py ROM.z64 OUT_DIR --dex 7 --unfold --blender EXE   # parts joined first
    uv run python -I scripts/stadium.py ROM.z64 OUT_DIR --dex 4 --pose-sheet             # six frames of its idle
    uv run python -I scripts/stadium.py ROM.z64 OUT_DIR --dex 4 --pose idle --frame 24 --unfold --blender EXE

The game builds a model from parts sunk into each other (limbs into the body, a mouth inside the
head). With --blender the parts are made one surface first (join_parts.py): nothing hidden is
printed, and the line where a limb meets the body is an edge with a fold or a glue tab.

The game's own models are low-poly (about 700 triangles), deliberately built and textured all the
way round, which is what a papercraft model wants. Nothing from the ROM is stored in this
repository: give your own ROM image and an output folder (out/ is ignored by git).

Format (Stadium 2 USA, model archive at 0x27ED000, record N = Pokédex number N):
  archive    16-byte header (tag, 0, size, count), then 16-byte records (offset, size, 0, 0)
  record     "PERS-SZP" wrapper around a Yay0-compressed FRAGMENT module
  FRAGMENT   a relocatable module linked at a fixed address; pointers inside are absolute
  module     root struct -> geo layout (byte-coded: joints, materials, draws) -> F3DEX2 display
             lists over standard 16-byte N64 vertices, plus a texture table and palettes
Parts are stored in their joint's own space; the joints' translation / rotation / scale give the
rest pose.

Animation (pose archive at 0x2D7D000, record N = species N, a nested archive of clips; which clip
is the idle, the faint and so on comes from the per-species table at 0x1718000): a clip holds, per
joint channel and axis, a translation, rotation and scale track, either one bit-packed value per
frame or Hermite keyframes, and a posed joint takes the clip's values in place of its own.
A flame the game draws at run time (Charmander's tail) is a callback on a joint with eight flame
pictures; it is added as a flat two-sided shape cut to the first picture's outline.

Shiny colours (--unfold also writes NAME_shiny.pdf): the game has one model per species and recolours
it after loading. A table at 0x3FED000 (16 bytes a species) gives the shiny's shift: hue in 64ths of a
degree, saturation and lightness in steps of -8..8 (lightness through curves at 0x95D20); every
RGBA picture and palette goes through it texel by texel. Where the table holds FFFFFFFF instead
(eight species), the pictures are replaced whole from the archive at 0x3FD5000. The arithmetic
follows pret/pokestadium (src/F420.c, src/19840.c); the Stadium 2 code is the same.

This is a Python port of the Stadium 2 parser in TooTallNate/switch-tools
(packages/pokestadium, MIT licence), which in turn follows Deftones565's
gen1recomp-mod-stadium2-importer and the pret/pokestadium decompilation. The animation reader
follows the sampler in pret/pokestadium (src/17300.c, src/F420.c), the loader in
team-hippodrome/pokestadiumgs and the importer's notes.
"""

import argparse
import io
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unfold as uf  # noqa: E402

MODEL_ARCHIVE = 0x27ED000  # Stadium 2 (USA)
POSE_ARCHIVE = 0x2D7D000  # per species, a nested archive of animation clips
MOVE_ARCHIVE = 0x1718000  # per species (record N-1), which clip plays for each move and situation
SPECIES_TABLE = 0x3FED000  # 16 bytes a species: at +4 its shiny's colour shift, at +8 a nickname's hues
SHINY_ARCHIVE = 0x3FD5000  # record N = species N: the painted pictures of a shiny that is not a shift
LIGHTNESS_CURVES = 0x95D20  # sixteen curves of 256 u16: a shift's lightness steps -8..-1 and 1..8
CLIPS = {
    "idle": 251,
    "entrance": 252,
    "faint": 253,
    "hit": 254,
    "asleep": 261,
}  # rows of a MOVE_ARCHIVE record
FLAME = 0x81000038  # the callback that draws a flame at a joint
CMD_SIZES = {
    0x00: 8, 0x01: 4, 0x02: 8, 0x03: 8, 0x04: 4, 0x05: 4, 0x06: 4, 0x07: 8,
    0x08: 12, 0x09: 4, 0x0A: 8, 0x0B: 0x18, 0x0C: 4, 0x0D: 4, 0x0E: 4, 0x0F: 4,
    0x10: 4, 0x11: 4, 0x12: 4, 0x13: 8, 0x14: 12, 0x15: 12, 0x16: 4, 0x17: 0x14,
    0x18: 8, 0x19: 8, 0x1A: 4, 0x1B: 0x10, 0x1C: 0x10, 0x1D: 0x1C, 0x1E: 8, 0x1F: 0x18,
    0x20: 0x14, 0x21: 0x10, 0x22: 8, 0x23: 0x10, 0x24: 4, 0x25: 4, 0x26: 0x14,
    0x28: 4, 0x29: 4,
}  # fmt: skip


def yay0(d: bytes, off: int = 0) -> bytes:
    """Decompress a Yay0 stream starting at off."""
    if d[off : off + 4] != b"Yay0":
        raise ValueError("not a Yay0 stream")
    size, link, chunk = struct.unpack_from(">III", d, off + 4)
    out = bytearray()
    mask_p, link_p, chunk_p = off + 16, off + link, off + chunk
    mask = bits = 0
    while len(out) < size:
        if bits == 0:
            mask = struct.unpack_from(">I", d, mask_p)[0]
            mask_p += 4
            bits = 32
        if mask & 0x80000000:
            out.append(d[chunk_p])
            chunk_p += 1
        else:
            v = struct.unpack_from(">H", d, link_p)[0]
            link_p += 2
            dist, n = (v & 0xFFF) + 1, v >> 12
            if n == 0:
                n = d[chunk_p] + 18
                chunk_p += 1
            else:
                n += 2
            for _ in range(n):
                out.append(out[-dist])
        mask = (mask << 1) & 0xFFFFFFFF
        bits -= 1
    return bytes(out)


def to_z64(rom: bytes) -> bytes:
    """Any of the three N64 ROM byte orders, as big-endian."""
    magic = rom[:4]
    if magic == b"\x80\x37\x12\x40":
        return rom
    if magic == b"\x37\x80\x40\x12":
        a = np.frombuffer(rom, np.uint8).reshape(-1, 2)[:, ::-1]
        return a.tobytes()
    if magic == b"\x40\x12\x37\x80":
        a = np.frombuffer(rom, np.uint8).reshape(-1, 4)[:, ::-1]
        return a.tobytes()
    raise ValueError("not an N64 ROM image")


def record(rom: bytes, index: int, archive: int = MODEL_ARCHIVE, raw: bool = False) -> bytes:
    """Record `index` of an archive, decompressed (raw: as stored)."""
    _, _, _, count = struct.unpack_from(">IIII", rom, archive)
    if not 0 <= index < count:
        raise IndexError(f"the archive has {count} records")
    off, size = struct.unpack_from(">II", rom, archive + 16 + 16 * index)
    if size == 0:
        raise ValueError(f"record {index} is empty")
    data = rom[archive + off : archive + off + size]
    if raw:
        return data
    if data[:8] == b"PERS-SZP":
        return yay0(data, struct.unpack_from(">I", data, 8)[0])
    return yay0(data) if data[:4] == b"Yay0" else data


def fragment_image(b: bytes) -> tuple[bytes, int]:
    """(the module as loaded in memory, the address it is linked at)."""
    if b[8:16] != b"FRAGMENT":
        raise ValueError("not a FRAGMENT module")
    reloc, file_end, mem_end = struct.unpack_from(">III", b, 0x14)
    if file_end == len(b) and reloc <= file_end and reloc <= mem_end <= reloc + (16 << 20):
        b = b[:reloc] + bytes(mem_end - reloc)  # the loader drops the relocations and zero-fills
    for o in range(0x20, 0x80, 4):  # the entry code builds the root address: lui rN / addiu rN, rN
        a, c = struct.unpack_from(">II", b, o)
        reg = (a >> 16) & 31
        if a >> 26 == 0x0F and c >> 26 == 0x09 and (c >> 21) & 31 == reg and (c >> 16) & 31 == reg:
            root = ((a & 0xFFFF) << 16) + struct.unpack_from(">h", b, o + 6)[0]
            return b, root & 0xFFFFFFFF
    raise ValueError("could not find the model's root")


def decode_texture(
    d: bytes, fmt: int, siz: int, w: int, h: int, addr: int | None, tlut: int | None, bank: int
):
    """An N64 texture as an RGBA array (rows top-down)."""
    n = max(0, w * h)
    if addr is None or n == 0:
        return np.full((max(h, 1), max(w, 1), 4), (255, 0, 255, 255), np.uint8)
    raw = np.frombuffer(d[addr : addr + n * 4].ljust(n * 4, b"\0"), np.uint8)

    def rgba5551(p):
        p = p.astype(np.uint32)
        return np.stack([((p >> 11) & 31) * 255 // 31, ((p >> 6) & 31) * 255 // 31, ((p >> 1) & 31) * 255 // 31,
                         (p & 1) * 255], -1).astype(np.uint8)  # fmt: skip

    def nibbles():
        return np.stack([raw[: (n + 1) // 2] >> 4, raw[: (n + 1) // 2] & 15], 1).ravel()[:n]

    if fmt == 0 and siz == 2:
        out = rgba5551(raw[: n * 2].reshape(-1, 2).astype(np.uint32) @ np.array([256, 1], np.uint32))
    elif fmt == 0 and siz == 3:
        out = raw[: n * 4].reshape(-1, 4)
    elif fmt == 2:
        entries = 16 if siz == 0 else 256
        if tlut is None:
            pal = np.full((entries, 4), (255, 0, 255, 255), np.uint8)
        else:
            base = tlut + (bank * 32 if siz == 0 else 0)
            p = np.frombuffer(d[base : base + entries * 2].ljust(entries * 2, b"\0"), np.uint8).reshape(-1, 2)
            pal = rgba5551(p.astype(np.uint32) @ np.array([256, 1], np.uint32))
        out = pal[nibbles() if siz == 0 else raw[:n]]  # 4 or 8 bits: never past the palette
    elif fmt == 3:
        if siz == 2:
            lum, a = raw[: n * 2 : 2], raw[1 : n * 2 : 2]
        elif siz == 1:
            lum, a = (raw[:n] >> 4) * 17, (raw[:n] & 15) * 17
        else:
            v = nibbles()
            lum, a = (v >> 1) * 255 // 7, (v & 1) * 255
        out = np.stack([lum, lum, lum, a], -1).astype(np.uint8)
    elif fmt == 4:
        lum = raw[:n] if siz == 1 else nibbles() * 17
        out = np.stack([lum, lum, lum, np.full(n, 255)], -1).astype(np.uint8)
    else:
        out = np.full((n, 4), (255, 0, 255, 255), np.uint8)
    return out.reshape(h, w, 4)


def opaque(img: np.ndarray) -> np.ndarray:
    """The texture with its see-through texels (black underneath) given their nearest solid colour.

    The game cuts those texels out and shows what is behind; on paper they would print black.
    """
    solid = img[..., 3] > 0
    if solid.all() or not solid.any():
        return img
    out = img.copy()
    for _ in range(max(img.shape[:2])):
        if solid.all():
            break
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            take = np.roll(solid, (dy, dx), (0, 1)) & ~solid
            out[take] = np.roll(out, (dy, dx), (0, 1))[take]
            solid = solid | take
    out[..., 3] = 255
    return out


def _s16(d: bytes, o: int) -> int:
    return struct.unpack_from(">h", d, o)[0] if o >= 0 and o + 2 <= len(d) else 0


def _bits(d: bytes, base: int, i: int, n: int) -> int:
    """The i-th signed n-bit value of the big-endian bit stream starting at byte `base`."""
    at = base * 8 + i * n
    word = int.from_bytes(d[at // 8 : at // 8 + 4].ljust(4, b"\0"), "big")
    v = (word >> (32 - n - at % 8)) & ((1 << n) - 1)
    return v - (1 << n) if v >> (n - 1) else v


def _hermite(d: bytes, at: int, n: int, wide: bool, f: float) -> float:
    """A keyframed track at frame f: keys of (time, value, tangent) or (time, value, tangent in, tangent out)."""
    step = 8 if wide else 6
    key = [[_s16(d, at + step * i + 2 * k) for k in range(step // 2)] for i in range(n)]
    if key[0][0] >= f:
        return key[0][1]
    if f >= key[-1][0]:
        return key[-1][1]
    i = next((i for i in range(n - 1) if f < key[i + 1][0]), n - 2)
    a, b = key[i], key[i + 1]
    x, y = (f - a[0]) / 30, 30 / max(b[0] - a[0], 1)
    out, into = a[-1], b[2]
    return (a[1] * (2 * x**3 * y**3 - 3 * x**2 * y**2 + 1) + b[1] * (-2 * x**3 * y**3 + 3 * x**2 * y**2)
            + out * (x**3 * y**2 - 2 * x**2 * y + x) + into * (x**3 * y**2 - x**2 * y))  # fmt: skip


class Clip:
    """One animation clip: for each joint channel and frame, a translation, rotation and scale."""

    def __init__(self, blob: bytes):
        if blob[:8] == b"PERS-SZP":
            blob = yay0(blob, struct.unpack_from(">I", blob, 8)[0])
        self.d = blob
        h = struct.unpack_from(">I", blob, 0)[0]
        self.flags = blob[h + 1]
        self.start, self.loop = struct.unpack_from(">hh", blob, h + 4)
        self.channels, self.frames = struct.unpack_from(">HH", blob, h + 8)
        self.table, self.scale, self.rot, self.trans = struct.unpack_from(">IIII", blob, h + 0xC)

    def sample(self, channel: int, frame: int):
        """(translation, rotation in binary angles, scale), each three numbers or None to keep the joint's own."""
        if channel < 0 or channel * 3 + 2 >= self.channels:
            return None, None, None
        d, f = self.d, max(0, min(frame, self.frames - 1))
        t, r, s = [], [], []
        for axis in range(3):
            row = self.table + (channel * 3 + axis) * 10
            ns, nr, nt, interp = d[row : row + 4]
            os_, or_, ot = struct.unpack_from(">HHH", d, row + 4)
            if self.flags & 8:  # keyframes
                s.append(
                    (
                        _s16(d, row + 4)
                        if ns < 2
                        else _hermite(d, self.scale + os_ * 2, ns, bool(interp & 4), f)
                    )
                    / 100
                )
                deg = (
                    _s16(d, row + 6) if nr < 2 else _hermite(d, self.rot + or_ * 2, nr, bool(interp & 2), f)
                ) / 10
                r.append(deg % 360 / 360 * 65536)
                t.append(
                    _s16(d, row + 8) if nt < 2 else _hermite(d, self.trans + ot * 2, nt, bool(interp & 1), f)
                )
            else:  # a value per frame, bit-packed
                wide = bool(self.flags & 4)
                s.append((os_ if ns <= 1 else _s16(d, self.scale + 2 * (os_ + min(f, ns - 1)))) / 1000)
                r.append(
                    ((or_ if nr <= 1 else _bits(d, self.rot, or_ + min(f, nr - 1), 12)) * 16 + 32768) % 65536
                    - 32768
                )
                if nt <= 1:
                    t.append(_s16(d, row + 8) if wide else (ot & 0xFFF) - (0x1000 if ot & 0x800 else 0))
                else:
                    t.append(_bits(d, self.trans, ot + min(f, nt - 1), 16 if wide else 12))
        return t, r, s


def hold_edges(tex: Image.Image, uv: np.ndarray, axes, most: int = 4):
    """A texture the game holds at its edge colour outside 0-1, widened to cover the triangles.

    The game clamps per pixel: a triangle may reach well past the picture and shows the edge
    colour there. Squeezing its corners into 0-1 instead would stretch the picture across it.
    Returns (the widened texture, the coordinates to match).
    """
    img, uv = np.asarray(tex), uv.copy()
    if not len(uv):
        return tex, uv
    for axis, on in enumerate(axes):  # 0: across (image axis 1), 1: down (image axis 0)
        if not on:
            continue
        n = img.shape[1 - axis]
        lo = int(np.clip(np.ceil(-uv[..., axis].min() * n), 0, most * n))
        hi = int(np.clip(np.ceil((uv[..., axis].max() - 1) * n), 0, most * n))
        pad = [(0, 0)] * 3
        pad[1 - axis] = (lo, hi)
        img = np.pad(img, pad, mode="edge")
        uv[..., axis] = np.clip(
            (uv[..., axis] * n + lo) / (n + lo + hi), 0.5 / (n + lo + hi), 1 - 0.5 / (n + lo + hi)
        )
    return Image.fromarray(img), uv


def flame_card(ia: np.ndarray, bands: int = 8, sink: float = 12.0):
    """A flame picture (intensity, alpha) as a flat two-sided shape following its outline.

    The game draws the flame on a card 100 wide and 200 tall standing on its joint (x -50..50,
    y 0..200) and tints it as it flickers. Returns (the picture in flame colours on white,
    vertices in the joint's space, triangles, their texture coordinates). The two sides share
    their corners (join_parts.thicken gives the back its own), and the foot is sunk below the
    joint so that it stands in whatever it is attached to.
    """
    lum, alpha = ia[..., 0:1] / 255.0, ia[..., 3:4] / 255.0
    rgb = np.array([235.0, 70, 10]) * (1 - lum) + np.array([255.0, 235, 120]) * lum
    img = Image.fromarray((rgb * alpha + 255 * (1 - alpha)).astype(np.uint8))
    h, w = ia.shape[:2]
    solid = ia[..., 3] > 48
    rows = np.nonzero(solid.any(1))[0]
    top, bottom = (int(rows[0]), int(rows[-1]) + 1) if len(rows) else (0, h)
    cuts = np.linspace(top, bottom, bands + 1)
    rim = []  # (row, left, right) down the picture
    for y in cuts:
        near = solid[max(0, int(y) - 4) : min(h, int(y) + 5)]
        cols = np.nonzero(near.any(0))[0]
        left, right = (cols[0] - 1, cols[-1] + 2) if len(cols) else (w / 2 - 1, w / 2 + 1)
        rim.append((y, max(left, 0), min(right, w)))
    verts, uv_of, tri, uv = [], [], [], []
    for n, (y, left, right) in enumerate(rim):
        for x in (left, right):
            verts.append(((x / w - 0.5) * 100, -sink if n == bands else (1 - y / h) * 200, 0.0))
            uv_of.append((x / w, y / h))
    for side in (1, -1):
        for k in range(bands):
            a, b, c, d = (2 * k + n for n in range(4))  # left, right of this row; left, right of the next
            for t in ((a, c, b), (b, c, d)) if side > 0 else ((a, b, c), (b, d, c)):
                tri.append(t)
                uv.append([uv_of[i] for i in t])
    return img, np.array(verts), np.array(tri), np.array(uv)


def rotation_basis(r) -> np.ndarray:
    """Rz . Ry . Rx from s16 binary angles (65536 = a full turn)."""
    (sx, cx), (sy, cy), (sz, cz) = ((math.sin(v / 32768 * math.pi), math.cos(v / 32768 * math.pi)) for v in r)
    return np.array([
        [cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz],
        [cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz],
        [-sy, sx * cy, cx * cy],
    ])  # fmt: skip


class Model:
    """One Pokémon module, walked: bones, textures, and triangles grouped by material."""

    def __init__(self, module: bytes, clip: "Clip | None" = None, frame: int | None = None):
        self.clip = clip
        self.frame = (clip.start if frame is None else frame) if clip else 0
        self.callbacks: list[tuple] = []  # (handler, argument, joint)
        self.skeleton: dict | None = None  # set by mesh(): what join_parts.name_parts wants of the joints
        self.d, root = fragment_image(module)
        self.base = root & 0xFFF00000
        self.tex_recs: list[tuple] = []
        self.tluts: list[int | None] = []
        self.palettes: list[tuple[int, int]] = []  # (where, how many colours) of each palette as stored
        self.bones: list[dict] = []
        self.bone_by_id: dict[int, int] = {}
        self.future: dict[int, int] = {}
        self.stack = [-1]
        self.vbuf: list = [None] * 64
        self.mode = 0x20400  # G_LIGHTING | G_CULL_BACK
        self.scale_s = self.scale_t = 1.0
        self.cur = (-1, -1, None)  # texture, TLUT, material display list
        self.root_scale = (1.0, 1.0, 1.0)
        self.prims: dict[tuple, dict] = {}
        self.steps = 0
        r = root - self.base
        self.species = self.u16(r)
        tracks = self.ptr(r + 0xC)  # per animation, the clip's number in the species' pose record
        self.clip_files = [
            self.u16(tracks + 4 * i + 2) for i in range(self.u8(r + 4) if tracks is not None else 0)
        ]
        lst = self.ptr(r + 8)
        layout = None if lst is None else self.ptr(lst)
        if layout is None:
            raise ValueError("the module has no geo layout")
        self.prescan(layout, 0, [0])
        self.walk(layout, 0)

    def u8(self, o):
        return self.d[o] if 0 <= o < len(self.d) else 0

    def u16(self, o):
        return (self.u8(o) << 8) | self.u8(o + 1)

    def s16(self, o):
        v = self.u16(o)
        return v - 65536 if v & 0x8000 else v

    def u32(self, o):
        return (self.u16(o) << 16) | self.u16(o + 2)

    def s32(self, o):
        v = self.u32(o)
        return v - (1 << 32) if v & 0x80000000 else v

    def off(self, ptr):
        o = ptr - self.base
        return o if ptr and 0 <= o < len(self.d) else None

    def ptr(self, o):
        return self.off(self.u32(o))

    def cur_bone(self):
        return self.stack[-2] if len(self.stack) >= 2 else -1

    def prescan(self, at, depth, count):
        """Number every joint first: a draw may name a joint the layout defines later."""
        while at is not None and depth <= 32:
            cmd = self.u8(at)
            size = CMD_SIZES.get(cmd)
            if size is None or cmd in (0x01, 0x04):
                return
            if cmd in (0x00, 0x03):
                self.prescan(self.ptr(at + 4), depth + 1, count)
            elif cmd == 0x02:
                at = self.ptr(at + 4)
                continue
            elif cmd == 0x1D:
                self.future.setdefault(self.u8(at + 1), count[0])
                count[0] += 1
            at += size

    def walk(self, o, depth):
        while o is not None and depth <= 32:
            cmd = self.u8(o)
            size = CMD_SIZES.get(cmd)
            if size is None or cmd in (0x01, 0x04):
                return
            if cmd in (0x00, 0x03):
                self.walk(self.ptr(o + 4), depth + 1)
            elif cmd == 0x02:
                o = self.ptr(o + 4)
                continue
            elif cmd == 0x05:
                self.stack.append(self.stack[-1])
            elif cmd == 0x06:
                self.stack.pop()
            elif cmd == 0x17:
                t = self.ptr(o + 8)
                for i in range(self.s16(o + 2) if t is not None else 0):
                    a = t + 12 * i
                    self.tex_recs.append(
                        (self.u8(a), self.u8(a + 1), self.s16(a + 2), self.u16(a + 4), self.ptr(a + 8))
                    )
                t = self.ptr(o + 0xC)
                for i in range(self.s16(o + 4) if t is not None else 0):
                    a = t + 12 * i
                    data, dl = self.ptr(a + 4), self.ptr(a + 8)
                    if data is not None:
                        self.palettes.append((data, self.u32(a)))
                    for _ in range(16 if dl is not None else 0):  # its loader list may name the real palette
                        op = self.u8(dl)
                        if op == 0xFD:
                            data = self.off(self.u32(dl + 4))
                        elif op == 0xDF:
                            break
                        dl += 8
                    self.tluts.append(data)
            elif cmd == 0x1C:
                self.root_scale = tuple(self.s32(o + k) / 65536 for k in (4, 8, 0xC))
            elif cmd == 0x1D:
                idx = len(self.bones)
                self.bones.append({
                    "parent": self.cur_bone(), "id": self.u8(o + 1), "channel": self.u8(o + 3),
                    "t": [self.s16(o + k) for k in (4, 6, 8)],
                    "r": [self.s16(o + k) for k in (0xA, 0xC, 0xE)],
                    "s": [self.s32(o + k) / 65536 for k in (0x10, 0x14, 0x18)],
                })  # fmt: skip
                self.bone_by_id[self.u8(o + 1)] = idx
                self.stack[-1] = idx
            elif cmd == 0x08:
                self.callbacks.append((self.u32(o + 4), self.u32(o + 8), self.cur_bone()))
            elif cmd == 0x23:
                self.cur = (self.s16(o + 8), self.s16(o + 0xA), self.ptr(o + 4))
            elif cmd == 0x22:
                self.run(self.ptr(o + 4), self.cur_bone(), 0)
            elif cmd == 0x1E:
                jid = self.s16(o + 2)
                named = self.bone_by_id.get(jid, self.future.get(jid))
                self.run(self.ptr(o + 4), self.cur_bone() if named is None else named, 0)
            elif cmd in (0x20, 0x21):
                self.run(self.ptr(o + (0x10 if cmd == 0x20 else 0xC)), self.cur_bone(), 0)
            o += size

    def run(self, o, bone, depth):
        """An F3DEX2 display list. The vertex cache and modes carry over between lists and joints."""
        for _ in range(4096):
            if o is None or depth > 8 or o + 8 > len(self.d):
                return
            self.steps += 1
            if self.steps > 2_000_000:
                return
            w0, w1 = self.u32(o), self.u32(o + 4)
            op = w0 >> 24
            o += 8
            if op == 0xDF:
                return
            if op == 0xDE:
                self.run(self.off(w1), bone, depth + 1)
                if (w0 >> 16) & 0xFF:
                    return
            elif op == 0x01:
                n = (w0 >> 12) & 0xFF
                v0 = ((w0 & 0xFFF) >> 1) - n
                a = self.off(w1)
                for i in range(n if a is not None else 0):
                    p, slot = a + 16 * i, v0 + i
                    if 0 <= slot < 64 and p + 16 <= len(self.d):
                        x, y, z, _, s, t = struct.unpack_from(">hhhHhh", self.d, p)
                        self.vbuf[slot] = (x, y, z, s, t, bone, self.d[p + 12 : p + 16])
            elif op == 0xD9:
                self.mode = (self.mode & (w0 & 0xFFFFFF)) | (w1 & 0xFFFFFF)
            elif op == 0xD7:
                self.scale_s, self.scale_t = (w1 >> 16) / 65536, (w1 & 0xFFFF) / 65536
            elif op in (0x05, 0x06):
                flip = bool(self.mode & 0x200) and not self.mode & 0x400  # culls front faces only
                key = (*self.cur, self.scale_s, self.scale_t)
                prim = self.prims.setdefault(key, {"tris": []})
                for w in (w0,) if op == 0x05 else (w0, w1):
                    tri = [self.vbuf[((w >> sh) & 0xFF) >> 1] for sh in (16, 8, 0)]
                    if all(v is not None for v in tri):
                        prim["tris"].append(tri[::-1] if flip else tri)

    def sampler(self, mat):
        """Wrap modes, shifts and palette bank of the render tile, from a material display list."""
        s = {"wrap_s": 0, "wrap_t": 0, "shift_s": 0, "shift_t": 0, "bank": 0}
        o = mat
        for _ in range(16 if mat is not None else 0):
            w0, w1 = self.u32(o), self.u32(o + 4)
            if w0 >> 24 == 0xF5 and (w1 >> 24) & 7 == 0:
                s = {"bank": (w1 >> 20) & 15, "wrap_t": (w1 >> 18) & 3, "wrap_s": (w1 >> 8) & 3,
                     "shift_t": (w1 >> 10) & 15, "shift_s": w1 & 15}  # fmt: skip
            elif w0 >> 24 == 0xDF:
                break
            o += 8
        return s

    def draw_matrices(self) -> list[np.ndarray]:
        """Rest-pose 3x4 matrix per joint. Scale is kept out of the chain and applied at the end."""
        pivot, acc, draw = [], [], []
        for b in self.bones:
            if self.clip is not None:  # the clip's values replace the joint's own
                t, r, s = self.clip.sample(b["channel"] if b["channel"] != 0xFF else -1, self.frame)
                b = {**b, "t": t or b["t"], "r": r or b["r"], "s": s or b["s"]}
            pa = acc[b["parent"]] if b["parent"] >= 0 else np.ones(3)
            pm = pivot[b["parent"]] if b["parent"] >= 0 else np.hstack([np.eye(3), np.zeros((3, 1))])
            local = np.hstack([rotation_basis(b["r"]), (np.array(b["t"]) * pa)[:, None]])
            m = np.hstack([pm[:, :3] @ local[:, :3], (pm[:, :3] @ local[:, 3] + pm[:, 3])[:, None]])
            a = pa * np.array(b["s"])
            pivot.append(m)
            acc.append(a)
            draw.append(np.hstack([m[:, :3] * a, m[:, 3:]]))
        return draw

    def mesh(self, flames: bool = True, weld: bool = True) -> uf.Mesh:
        """The model in its pose as an unfold.Mesh: positions welded, one texture per material.

        weld=False keeps every corner of every triangle, so each frame of a clip has the same
        triangles in the same order (for playing a clip back).

        flames: a flame the game draws at a joint while it runs (Charmander's tail) is added as a
        flat two-sided shape cut to the flame's outline.
        """
        draw = self.draw_matrices()
        shift = lambda v: 1 / 2**v if v <= 10 else 2 ** (16 - v)  # noqa: E731
        pos, faces, uvs, mats, textures, colors = [], [], [], [], [], []
        index: dict[tuple, int] = {}
        slots: dict[tuple, tuple] = {}
        held: dict[int, tuple] = {}  # texture slot -> which axes hold their edge colour
        joints: list[int] = []  # the joint each triangle hangs from
        for (tex, tlut, mat, scale_s, scale_t), prim in self.prims.items():
            if not prim["tris"]:
                continue
            smp = self.sampler(mat)
            rec = self.tex_recs[tex] if 0 <= tex < len(self.tex_recs) else None
            if rec is not None and rec[2] > 0 and rec[3] > 0:
                key = (tex, tlut, smp["bank"], smp["wrap_s"], smp["wrap_t"])
                if key not in slots:
                    pal = self.tluts[tlut] if 0 <= tlut < len(self.tluts) else None
                    img = opaque(decode_texture(self.d, *rec, pal, smp["bank"]))
                    mul = [1.0, 1.0]
                    for axis, wrap in ((1, smp["wrap_s"]), (0, smp["wrap_t"])):
                        if wrap & 1:  # mirrored: put the mirror image beside it and sample half as fast
                            img = np.concatenate([img, np.flip(img, axis)], axis)
                            mul[1 - axis] = 0.5
                    slots[key] = (len(textures), mul)
                    textures.append(Image.fromarray(img[..., :3].copy()))
                    colors.append(tuple(int(c) for c in img[..., :3].reshape(-1, 3).mean(0)))
                slot, mul = slots[key]
                held[slot] = (smp["wrap_s"] == 2, smp["wrap_t"] == 2)
                us = scale_s * shift(smp["shift_s"]) * mul[0] / 32 / rec[2]
                vs = scale_t * shift(smp["shift_t"]) * mul[1] / 32 / rec[3]
            else:  # untextured: the vertices' own colour
                rgb = np.array([list(v[6][:3]) for tri in prim["tris"] for v in tri], float).mean(0)
                slot, us, vs = len(textures), 0.0, 0.0
                textures.append(None)
                colors.append(tuple(int(c) for c in rgb))
            for tri in prim["tris"]:
                face = []
                for x, y, z, _, _, bone, _ in tri:
                    p = np.array([x, y, z], float)
                    if bone >= 0:
                        p = draw[bone][:, :3] @ p + draw[bone][:, 3]
                    p = p * self.root_scale
                    k = tuple(np.round(p, 3)) if weld else (len(pos),)
                    face.append(index.setdefault(k, len(pos)))
                    if face[-1] == len(pos):
                        pos.append(p)
                if len(set(face)) == 3 or not weld:
                    faces.append(face)
                    joints.append(max(v[5] for v in tri))
                    uvs.append(np.array([(v[3] * us, v[4] * vs) for v in tri]))
                    mats.append(slot)
        uvs, mats = np.array(uvs), np.array(mats)
        for slot, axes in held.items():
            textures[slot], uvs[mats == slot] = hold_edges(textures[slot], uvs[mats == slot], axes)
        for handler, arg, bone in self.callbacks if flames else ():
            a = self.off(arg)
            if handler != FLAME or a is None or bone < 0 or self.ptr(a + 8) is None:
                continue
            img, card, tri, uv = flame_card(decode_texture(self.d, 3, 1, 32, 64, self.ptr(a + 8), None, 0))
            card = (card @ draw[bone][:, :3].T + draw[bone][:, 3]) * self.root_scale
            faces += (tri + len(pos)).tolist()
            joints += [bone] * len(tri)  # the flame is part of what it burns on
            pos += list(card)
            uvs = np.concatenate([uvs, uv])
            mats = np.concatenate([mats, np.full(len(tri), len(textures))])
            textures.append(img)
            colors.append((250, 150, 40))
        out = uf.Mesh(np.array(pos), np.array(faces), uvs, mats, textures, colors)
        if self.bones and len(joints) <= len(out.faces):  # which limb each triangle is part of
            import join_parts

            joint = np.array(joints + [-1] * (len(out.faces) - len(joints)))
            parent = [b["parent"] if b["parent"] is not None else -1 for b in self.bones]
            self.skeleton = {"parent": parent, "joint": joint}
            out.part, out.part_names = join_parts.skeleton_parts(out.verts, out.faces, self.skeleton)
        return out


def clip_number(rom: bytes, dex: int, name: str) -> int:
    """Which of the species' animations plays for `name` (see CLIPS)."""
    rows = record(rom, dex - 1, MOVE_ARCHIVE)
    return rows[CLIPS[name] * 0x14]


def clip_uses(rom: bytes, dex: int) -> dict[int, list[str]]:
    """Animation number -> what the game plays it for: situations by name, moves by their number."""
    rows = record(rom, dex - 1, MOVE_ARCHIVE)
    names = {row: name for name, row in CLIPS.items()}
    uses: dict[int, list[str]] = {}
    for row in range(len(rows) // 0x14):
        label = f"move {row + 1}" if row < 251 else names.get(row, f"situation {row}")
        uses.setdefault(rows[row * 0x14], []).append(label)
    return uses


def load(rom: bytes, dex: int, pose: str | int | None = None, frame: int | None = None) -> Model:
    """The species' model: as stored (pose None), or at a frame of a clip ("idle", ... or an animation number)."""
    rom = to_z64(rom)
    module = record(rom, dex)
    if pose is None:
        return Model(module)
    number = clip_number(rom, dex, pose) if isinstance(pose, str) else pose
    files = Model(module).clip_files
    if not 0 <= number < len(files):
        raise IndexError(f"species {dex} has {len(files)} animations")
    return Model(
        module, Clip(record(record(rom, dex, POSE_ARCHIVE, raw=True), files[number], 0, raw=True)), frame
    )


def shift_colours(rgb: np.ndarray, hue: int, sat: int, light: int, curves: np.ndarray | None) -> np.ndarray:
    """Colours (n x 3, 0..1) under the game's colour shift, as the game works it out.

    The game turns a colour into hue, saturation and lightness, moves the hue by hue/64 degrees,
    the saturation an eighth of the way to full (or to none) per step of sat, puts the lightness
    through curve number light (curves: 16 x 256 of u16, steps -8..-1 then 1..8), and turns it back.
    """
    f = np.float32
    r, g, b = (rgb[:, k].astype(f) for k in range(3))
    top, low = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    span, both = top - low, top + low
    grey = span == 0
    safe = np.where(grey, f(1), span)
    z = both - f(1)  # lightness, -1..1
    s = np.where(grey, f(0), span / np.where(grey, f(1), np.where(z <= 0, both, f(2) - both)))
    h = np.where(g <= r, (g - b) / safe, (b - r) / safe + f(2))  # from the strongest of red, green, blue
    h = np.where(np.maximum(r, g) < b, (r - g) / safe + f(4), h)
    h = np.where(grey, f(0), h * f(60))
    h = np.where(h < 0, h + f(360), h) + f(hue / 64)
    if sat > 0:
        s = s + (f(1) - s) * f(sat / 8)
    elif sat < 0:
        s = s + s * f(sat / 8)
    if light and curves is not None:
        at = np.clip(((z + f(1)) * f(0.5) * f(255)).astype(int), 0, 255)
        z = f(2) * (curves[light + 7 if light > 0 else light + 8][at].astype(f) / f(65535)) - f(1)
    z, s = np.clip(z, -1, 1), np.clip(s, 0, 1)
    t = z + f(1)
    dark = t * f(0.5) * (f(1) - s)
    lo = np.where(z <= 0, dark, t - (dark + s))
    hi = t - lo

    def channel(a):
        a = np.where(a < 0, a + f(360), a % f(360))
        up, down = (hi - lo) * a / f(60) + lo, lo + (hi - lo) * (f(240) - a) / f(60)
        return np.where(a < 60, up, np.where(a < 180, hi, np.where(a < 240, down, lo)))

    return np.stack([channel(h + f(120)), channel(h), channel(h - f(120))], -1)


def shiny_rule(rom: bytes, species: int) -> tuple[int, int, int] | str | None:
    """How the game colours a species' shiny: (hue, saturation, lightness) for shift_colours,
    "painted" where it swaps in other pictures (SHINY_ARCHIVE), None where it has no shiny."""
    if 1 <= species <= 253:
        row = species
    elif 254 <= species <= 278:  # the other shapes of Unown
        row = 201
    elif species == 279:  # the Pikachu that surfs
        row = 25
    else:
        return None
    at = SPECIES_TABLE + 16 * (row - 1) + 4
    if rom[at : at + 4] == b"\xff\xff\xff\xff":
        return "painted"
    hue, sat, light = struct.unpack_from(">hbb", rom, at)
    return (hue, sat, light) if (hue, sat, light) != (0, 0, 0) and -8 <= light <= 8 else None


def shiny_image(rom: bytes, dex: int, model: Model) -> bytes | None:
    """The model's module in memory with its pictures in the shiny's colours; None if it has no shiny.

    As the game does after loading a model: every RGBA16 and RGBA32 picture and every palette is put
    through the species' shift, texel by texel (see-through texels are left alone; pictures that are only
    light and dark, which a material tints, are not touched). Eight species (Gyarados, the
    Clefairy and Jigglypuff families, Noctowl) have their pictures replaced by a painted set.
    """
    rule = shiny_rule(rom, model.species)
    recs = [r for r in model.tex_recs if r[4] is not None and r[2] > 0 and r[3] > 0]
    if rule is None or not recs:
        return None
    d = bytearray(model.d)
    if rule == "painted":
        start = min(r[4] for r in recs)
        try:
            block = record(rom, dex, SHINY_ARCHIVE)
        except (IndexError, ValueError):
            return None
        if len(block) < 32 or start + len(block) > len(d):  # an empty record is a few bytes
            return None
        d[start : start + len(block)] = block
        return bytes(d)
    assert isinstance(rule, tuple)
    curves = np.frombuffer(rom, ">u2", 16 * 256, LIGHTNESS_CURVES).reshape(16, 256)
    p = np.arange(1, 65536, 2)  # every solid RGBA16 texel
    was = np.stack([(p >> 11) & 31, (p >> 6) & 31, (p >> 1) & 31], -1) / 31
    now = np.minimum((shift_colours(was, *rule, curves) * np.float32(31) + np.float32(0.5)).astype(int), 31)
    table = np.arange(65536)
    table[1::2] = (now[:, 0] << 11) | (now[:, 1] << 6) | (now[:, 2] << 1) | 1
    for fmt, siz, w, h, addr in recs:
        if fmt != 0 or siz not in (2, 3):
            continue
        n = min(w * h, (len(d) - addr) // (2 if siz == 2 else 4))
        if siz == 2:
            texels = np.frombuffer(d, ">u2", n, addr)
            d[addr : addr + 2 * n] = table[texels].astype(">u2").tobytes()
        else:
            texels = np.frombuffer(d, np.uint8, 4 * n, addr).reshape(-1, 4).copy()
            solid = texels[:, 3] > 0
            rgb = shift_colours(texels[solid, :3] / 255, *rule, curves)
            texels[solid, :3] = np.minimum((rgb * np.float32(255) + np.float32(0.5)).astype(int), 255)
            d[addr : addr + 4 * n] = texels.tobytes()
    for addr, count in model.palettes:  # and every palette
        n = min(count, (len(d) - addr) // 2)
        d[addr : addr + 2 * n] = table[np.frombuffer(d, ">u2", n, addr)].astype(">u2").tobytes()
    return bytes(d)


def shiny_textures(rom: bytes, dex: int, mesh: uf.Mesh) -> list | None:
    """The textures of the species' shiny, in the order of the mesh's own; None if the game has none
    (or the mesh's pictures are not the model's own)."""
    rom = to_z64(rom)
    model = load(rom, dex)
    image = shiny_image(rom, dex, model)
    if image is None:
        return None
    model.d = image
    other = model.mesh()
    same = len(other.textures) == len(mesh.textures) and all(
        (a is None) == (b is None) and (a is None or a.size == b.size)
        for a, b in zip(other.textures, mesh.textures, strict=True)
    )
    return list(other.textures) if same else None


def pose_sheet(
    rom: bytes, dex: int, pose: str | int = "idle", count: int = 6, size: int = 260
) -> Image.Image:
    """The model at `count` frames spread over a clip, each labelled with its frame number, to pick a pose from."""
    from PIL import ImageDraw

    import project_view

    clip = load(rom, dex, pose).clip
    frames = clip.frames if clip else 1
    sheet = Image.new("RGB", (size * count, size), (235, 235, 235))
    for n in range(count):
        frame = round(n * (frames - 1) / max(count - 1, 1))
        view = project_view.render(
            load(rom, dex, pose, frame).mesh(), math.radians(330), math.radians(12), size
        )
        sheet.paste(view, (n * size, 0))
        ImageDraw.Draw(sheet).text((n * size + 6, 4), f"frame {frame}", fill=(40, 40, 40))
    return sheet


def write_obj(mesh: uf.Mesh, out_dir: Path, name: str):
    """OBJ + MTL + one PNG per texture."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mtl, obj = [], [f"mtllib {name}.mtl"]
    for i, tex in enumerate(mesh.textures):
        mtl.append(f"newmtl m{i}")
        r, g, b = (c / 255 for c in mesh.colors[i][:3])
        mtl.append(f"Kd {r:.3f} {g:.3f} {b:.3f}")
        if tex is not None:
            tex.save(out_dir / f"{name}_{i}.png")
            mtl.append(f"map_Kd {name}_{i}.png")
    obj += [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in mesh.verts]
    obj += [f"vt {u:.5f} {1 - v:.5f}" for tri in mesh.uvs for u, v in tri]
    for m in np.unique(mesh.mats):
        obj.append(f"usemtl m{m}")
        for i in np.nonzero(mesh.mats == m)[0]:
            a, b, c = mesh.faces[i] + 1
            obj.append(f"f {a}/{3 * i + 1} {b}/{3 * i + 2} {c}/{3 * i + 3}")
    (out_dir / f"{name}.obj").write_text("\n".join(obj) + "\n", "utf-8")
    (out_dir / f"{name}.mtl").write_text("\n".join(mtl) + "\n", "utf-8")


def species_name(dex: int) -> str:
    """The species' name from the archive catalogue, where this folder has one; else its number."""
    catalog = Path(__file__).resolve().parent.parent / "data" / "catalog.json"
    if catalog.exists():
        for row in json.loads(catalog.read_text("utf-8")).get("species", []):
            if row.get("dex") == dex:
                return row["name"]
    return f"#{dex:03d}"


def cover(title: str, game: str, picture) -> dict:
    """What goes on the first page of a net made from a game's model."""
    return {"title": title, "by": f"The model from {game}, unfolded by poke-papercraft", "picture": picture}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rom", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--dex", type=int, nargs="+", required=True, help="Pokédex numbers (1-251)")
    ap.add_argument(
        "--unfold", action="store_true", help="also unfold each model (PDF, instructions, viewer)"
    )
    ap.add_argument("--page", choices=uf.PAGES, default="a4", help="paper size for the net")
    ap.add_argument(
        "--height-mm",
        type=float,
        default=170.0,
        help="how tall to build (the designers' models of these species are 150 to 200 mm)",
    )
    ap.add_argument("--blender", help="Blender, to join the model's parts into one surface first")
    ap.add_argument(
        "--pose", help="pose the model from an animation: " + ", ".join(CLIPS) + ", or its number"
    )
    ap.add_argument("--frame", type=int, help="which frame of that animation (default: its first)")
    ap.add_argument("--pose-sheet", action="store_true", help="also a picture of six frames of the animation")
    a = ap.parse_args()
    rom = a.rom.read_bytes()
    for d in a.dex:
        pose = int(a.pose) if a.pose and a.pose.isdigit() else a.pose
        model = load(rom, d, pose, a.frame)
        mesh = model.mesh()
        if a.blender:
            import join_parts

            tall = join_parts.fit_height(mesh, a.height_mm)
            mesh, info = join_parts.join(mesh, a.blender, height_mm=tall)
            print("    joined:", info)
            typed = join_parts.apply_part_names(mesh, a.out_dir / f"{d:03d}" / "parts.json")
            if typed:
                print("    part names typed by hand:", "; ".join(typed))
        name = f"{d:03d}"
        write_obj(mesh, a.out_dir / name, name)
        import project_view

        project_view.turnaround([mesh]).save(a.out_dir / name / f"{name}_sides.png")
        if a.pose_sheet:
            pose_sheet(rom, d, pose or "idle").save(a.out_dir / name / f"{name}_poses.png")
        print(f"{d}: species {model.species}, {len(mesh.faces)} triangles, {len(model.bones)} joints, "
              f"{sum(t is not None for t in mesh.textures)} textures")  # fmt: skip
        if a.unfold:
            import join_parts

            mesh.scale = join_parts.fit_height(mesh, a.height_mm) / float(np.ptp(mesh.verts[:, 1]))
            front = cover(species_name(d), "Pokémon Stadium 2", project_view.turnaround([mesh], 500))
            shiny = shiny_textures(rom, d, mesh)
            stats = uf.run(mesh, a.out_dir / name, name, uf.PAGES[a.page], uf.MARGIN_MM, uf.MAX_FACES, 5.0, 200, False,
                           cover=front, variants={"shiny": shiny} if shiny else None)  # fmt: skip
            if shiny:
                print("    also in its shiny colours")
            print("   ", {k: stats[k] for k in ("pieces", "pages", "tabs", "loose_tabs", "closure_gap_mm")})


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
