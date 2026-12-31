"""Read the 3D Pokémon models out of a Pokémon XD: Gale of Darkness (GameCube) disc image you own.

    uv run python -I scripts/xd.py DISC OUT_DIR --list                    # Pokédex number -> model archive
    uv run python -I scripts/xd.py DISC OUT_DIR --dex 25 94 258           # OBJ + MTL + PNG, and a picture from four sides
    uv run python -I scripts/xd.py DISC OUT_DIR --name pkx_achamo --pose idle --frame 12 --unfold --blender EXE

A model is posed from its idle animation unless told otherwise (--pose none for the pose it is
stored in, which for many is not a standing one). Its Gen 1 and 2 models are the Stadium ones.
--dex takes national Pokédex numbers (258 is Mudkip): the game numbers its Gen 3 species its own
way and leaves the number out of some archives, and dex_table() sorts both out.

Nothing from the disc is stored in this repository: give your own image (.iso, .gcm or .ciso) and
an output folder (out/ is ignored by git).

Layers (all big-endian):
  disc      gamecube.py: the file table; every battle model is its own archive, pkx_<name>.fsys
  .fsys     header ("FSYS", entry count at 0xC, pointer to the entries' pointers at 0x40), entries of
            (identifier, start, size, flags, ..., stored size at 0x14); the identifier's third
            byte is the file type (0x1E = a battle model); data is LZSS-compressed
  .pkx      a preamble (model size at 0, particle data size at 8, animation slots at 0x10,
            species number at 0x18), 0xD0 bytes per animation slot from 0x84, particle data,
            then the model
  model     HAL's "sysdolphin" archive, as in Super Smash Bros. Melee: a 0x20 header, a data
            block that every pointer is relative to, a relocation table (which words are
            pointers) and named roots. scene_data -> model set -> a tree of joints; a joint has
            display objects (material + polygon lists); polygons are GX display lists over
            indexed vertex arrays, placed by their joint or skinned by weighted joint lists
  textures  GX tiled formats (I4 ... CMPR), palettes for the indexed ones

The layouts follow StarsMmd's Blender add-on for these files, PekanMmd's Pokemon-XD-Code, Ploaj's
HSDLib and the doldecomp/melee decompilation of the same library (jobj.c, mtx.c, pobj.c).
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
import gamecube  # noqa: E402
import stadium  # noqa: E402
import unfold as uf  # noqa: E402

PKX_TYPE = 0x1E
HIDDEN, SKELETON, SKELETON_ROOT, CLASSICAL_SCALING, PARTICLE, SPLINE = 1 << 4, 1, 2, 1 << 3, 1 << 5, 1 << 14
POS, TEX0, PNMTXIDX = 9, 13, 0


def lzss(d: bytes, limit: int | None = None) -> bytes:
    """An "LZSS" stream decompressed (limit: stop once that many bytes are out)."""
    if d[:4] != b"LZSS":
        return d
    size = struct.unpack_from(">I", d, 4)[0]
    size = size if limit is None else min(size, limit)
    out = bytearray()
    win = bytearray(4096)
    r, pos, flags = 0xFEE, 16, 0
    n = len(d)
    while len(out) < size and pos < n:
        flags >>= 1
        if not flags & 0x100:
            flags = d[pos] | 0xFF00
            pos += 1
        if flags & 1:
            c = d[pos]
            pos += 1
            out.append(c)
            win[r] = c
            r = (r + 1) & 0xFFF
        else:
            if pos + 1 >= n:
                break
            i, j = d[pos], d[pos + 1]
            pos += 2
            i |= (j & 0xF0) << 4
            for k in range((j & 0x0F) + 3):
                c = win[(i + k) & 0xFFF]
                out.append(c)
                win[r] = c
                r = (r + 1) & 0xFFF
    return bytes(out[:size])


def fsys_entries(d: bytes) -> list[dict]:
    """The files in an .fsys archive: type, where the stored bytes are, sizes."""
    if d[:4] != b"FSYS":
        raise ValueError("not an FSYS archive")
    count = struct.unpack_from(">I", d, 0x0C)[0]
    table = struct.unpack_from(">I", d, 0x40)[0]
    out = []
    for i in range(count):
        e = struct.unpack_from(">I", d, table + 4 * i)[0]
        ident, start, size, flags = struct.unpack_from(">IIII", d, e)
        stored = struct.unpack_from(">I", d, e + 0x14)[0]
        out.append(
            {"type": (ident >> 8) & 0xFF, "start": start, "size": size, "stored": stored, "flags": flags}
        )
    return out


def pkx_from_fsys(d: bytes, limit: int | None = None) -> bytes | None:
    """The battle model file inside an archive, decompressed (or None if it has none)."""
    for e in fsys_entries(d):
        if e["type"] == PKX_TYPE:
            return lzss(d[e["start"] : e["start"] + e["stored"]], limit)
    return None


# The Gen 3 games number their species their own way: 1-251 are the national Pokédex numbers,
# 252-276 are empty slots, and 277-411 are the Hoenn species in the order they were made. This is
# the national number of each of those, from 277 (Treecko, 252) to 411 (Chimecho, 358).
HOENN = [
    252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271,
    272, 273, 274, 275, 290, 291, 292, 276, 277, 285, 286, 327, 278, 279, 283, 284, 320, 321, 300, 301,
    352, 343, 344, 299, 324, 302, 339, 340, 370, 341, 342, 349, 350, 318, 319, 328, 329, 330, 296, 297,
    309, 310, 322, 323, 363, 364, 365, 331, 332, 361, 362, 337, 338, 298, 325, 326, 311, 312, 303, 307,
    308, 333, 334, 360, 355, 356, 315, 287, 288, 289, 316, 317, 357, 293, 294, 295, 366, 367, 368, 359,
    353, 354, 336, 335, 369, 304, 305, 306, 351, 313, 314, 345, 346, 347, 348, 280, 281, 282, 371, 372,
    373, 374, 375, 376, 377, 378, 379, 382, 383, 384, 380, 381, 385, 386, 358,
]  # fmt: skip
FIRST_HOENN = 277
BONSLY = (413, 438)  # the one Gen 4 species in XD: the game's number, the national one

# Archives whose battle model carries no species number (the field is left at 0 in 63 Pokémon
# archives, Gen 1 to 3 alike): national number by the archive's name, which is the species'
# Japanese name. A name's first word is enough for the forms (pkx_unknown_a ... _z, pkx_powalen_f).
UNNUMBERED = {
    "hitokage": 4, "lizardo": 5, "lizardon": 6, "kameil": 8, "kamex": 9, "raichu": 26, "sandpan": 28,
    "nidoking": 34, "nyarth": 52, "golduck": 55, "mankey": 56, "nyorobon": 62, "wanriky": 66, "kairiky": 68,
    "utsubot": 71, "ghos": 92, "gangar": 94, "dogars": 109, "lucky": 113, "garura": 115, "hitodeman": 120,
    "thunders": 135, "kabutops": 141, "thunder": 145, "py": 173, "naty": 177, "kireihana": 182, "marilli": 184,
    "upah": 194, "unknown": 201, "haganeil": 208, "urimoo": 220, "buby": 240, "darklugia": 249, "kemusso": 265,
    "agehunt": 267, "dokucale": 269, "taneboh": 273, "kirlia": 281, "amemoth": 284, "bossgodora": 306,
    "asanan": 307, "gokulin": 316, "whaloh": 321, "boopig": 326, "powalen": 351, "lovecus": 370, "dumbber": 374,
    "regirock": 377,
}  # fmt: skip


def national(species: int) -> int | None:
    """The national Pokédex number for the species number a battle model carries (None if it has none)."""
    if 1 <= species <= 251:
        return species
    if FIRST_HOENN <= species < FIRST_HOENN + len(HOENN):
        return HOENN[species - FIRST_HOENN]
    return BONSLY[1] if species == BONSLY[0] else None


def dex_of(name: str, species: int = 0) -> int | None:
    """The national Pokédex number of a battle model archive, from the species number in it or, where
    that is 0, from its name. None for what is not a Pokémon (trainers, the egg, the substitute doll)."""
    stem = name.removesuffix(".fsys").removeprefix("pkx_").removeprefix("rare_")
    return national(species) or UNNUMBERED.get(stem) or UNNUMBERED.get(stem.split("_")[0])


def archive_dex(disc: gamecube.Disc) -> dict[str, int | None]:
    """Every battle model archive on the disc -> its national Pokédex number (None: not a Pokémon)."""
    out: dict[str, int | None] = {}
    known: dict[str, int] = {}
    for name in sorted(disc.files):
        if not name.startswith("pkx_") or not name.endswith(".fsys"):
            continue
        try:
            head = pkx_from_fsys(disc.file(name), 0x20)
        except (ValueError, struct.error, IndexError):
            continue
        if head is None or len(head) < 0x1A:
            continue
        dex = out[name] = dex_of(name, struct.unpack_from(">H", head, 0x18)[0])
        if dex:
            known[name] = dex
    for name in out:  # a shiny (pkx_rare_...) with no number of its own is the species of its plain archive
        plain = name.replace("pkx_rare_", "pkx_", 1)
        if out[name] is None and plain in known:
            out[name] = known[plain]
    return out


def species_table(disc: gamecube.Disc) -> dict[int, str]:
    """National Pokédex number -> archive name. Of a species' several archives (its shiny, Unown's
    letters, the forms of Deoxys and Castform, the shadow Lugia) this is the plain one: the
    shortest name, then the first in the alphabet."""
    out: dict[int, str] = {}
    for name, dex in archive_dex(disc).items():
        if dex and (dex not in out or (len(name), name) < (len(out[dex]), out[dex])):
            out[dex] = name
    return out


def species_names(disc: gamecube.Disc, folder: Path) -> dict[int, str]:
    """species_table, kept in folder/dex.json so the disc is only searched once. (species.json, which
    older versions wrote, is keyed by the game's own numbers and is no longer read.)"""
    cache = folder / "dex.json"
    if cache.exists():
        return {int(k): v for k, v in json.loads(cache.read_text("utf-8")).items()}
    table = species_table(disc)
    folder.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(table, indent=1), "utf-8")
    return table


def title(name: str, dex: int | None = None) -> str:
    """What to call an archive's model on a cover: the species' name where it is known, else the archive's."""
    dex = dex or dex_of(name)
    known = stadium.species_name(dex) if dex else ""
    return known if known and not known.startswith("#") else name.removesuffix(".fsys").removeprefix("pkx_").replace("_", " ").title()  # fmt: skip


def model_in_pkx(pkx: bytes) -> bytes:
    """The model archive inside an XD battle model file."""

    def up(n):
        return (n + 0x1F) & ~0x1F

    size, particles, slots = (struct.unpack_from(">I", pkx, o)[0] for o in (0, 8, 0x10))
    for start in (up(0x84 + slots * 0xD0) + up(particles), 0x40):  # XD, then Colosseum's layout
        if start + 4 <= len(pkx) and struct.unpack_from(">I", pkx, start)[0] == size:
            return pkx[start : start + size]
    raise ValueError("could not find the model inside the battle model file")


# ------------------------------------------------------------------ textures


def _tiles(a: np.ndarray, w: int, h: int, tw: int, th: int) -> np.ndarray:
    """Values stored tile by tile (each tile row-major), as an image (h, w, ...)."""
    tx, ty = -(-w // tw), -(-h // th)
    rest = a.shape[1:]
    need = tx * ty * tw * th
    if len(a) < need:
        a = np.concatenate([a, np.zeros((need - len(a), *rest), a.dtype)])
    a = a[:need].reshape(ty, tx, th, tw, *rest)
    a = a.transpose(0, 2, 1, 3, *range(4, 4 + len(rest))).reshape(ty * th, tx * tw, *rest)
    return a[:h, :w]


def _rgb565(v):
    r, g, b = (v >> 11) & 31, (v >> 5) & 63, v & 31
    return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2), np.full_like(v, 255)], -1)


def _rgb5a3(v):
    r5, g5, b5 = (v >> 10) & 31, (v >> 5) & 31, v & 31
    solid = np.stack(
        [(r5 << 3) | (r5 >> 2), (g5 << 3) | (g5 >> 2), (b5 << 3) | (b5 >> 2), np.full_like(v, 255)], -1
    )
    a3, r4, g4, b4 = (v >> 12) & 7, (v >> 8) & 15, (v >> 4) & 15, v & 15
    clear = np.stack([r4 * 17, g4 * 17, b4 * 17, (a3 << 5) | (a3 << 2) | (a3 >> 1)], -1)
    return np.where((v >> 15)[..., None] == 1, solid, clear)


def _palette(d: bytes, at: int, fmt: int, count: int) -> np.ndarray:
    v = np.frombuffer(d[at : at + 2 * count].ljust(2 * count, b"\0"), ">u2").astype(np.uint32)
    if fmt == 0:
        return np.stack([v & 255, v & 255, v & 255, v >> 8], -1)
    return _rgb565(v) if fmt == 1 else _rgb5a3(v)


def decode_gx(d: bytes, at: int, w: int, h: int, fmt: int, palette: np.ndarray | None = None) -> np.ndarray:
    """A GX texture as RGBA (rows top-down)."""
    raw = np.frombuffer(d, np.uint8, offset=at) if at < len(d) else np.zeros(0, np.uint8)

    def take(n):
        return raw[:n] if len(raw) >= n else np.concatenate([raw, np.zeros(n - len(raw), np.uint8)])

    def words(tw=4, th=4):
        n = -(-w // tw) * -(-h // th) * tw * th
        return take(2 * n).reshape(-1, 2).astype(np.uint32) @ np.array([256, 1], np.uint32)

    def nibbles():
        n = -(-w // 8) * -(-h // 8) * 64
        b = take(n // 2)
        return np.stack([b >> 4, b & 15], 1).ravel()

    def grey(v, a=None):
        return np.stack([v, v, v, np.full_like(v, 255) if a is None else a], -1)

    def indexed(i):
        pal = palette if palette is not None and len(palette) else np.full((1, 4), 255)
        return pal[np.minimum(i, len(pal) - 1)]

    if fmt == 0:
        out = grey(_tiles(nibbles(), w, h, 8, 8).astype(np.uint32) * 17)
    elif fmt == 1:
        out = grey(_tiles(take(-(-w // 8) * -(-h // 4) * 32), w, h, 8, 4).astype(np.uint32))
    elif fmt == 2:
        v = _tiles(take(-(-w // 8) * -(-h // 4) * 32), w, h, 8, 4).astype(np.uint32)
        out = grey((v & 15) * 17, (v >> 4) * 17)
    elif fmt == 3:
        v = _tiles(words(), w, h, 4, 4)
        out = grey(v & 255, v >> 8)
    elif fmt == 4:
        out = _rgb565(_tiles(words(), w, h, 4, 4))
    elif fmt == 5:
        out = _rgb5a3(_tiles(words(), w, h, 4, 4))
    elif fmt == 6:
        n = -(-w // 4) * -(-h // 4)
        t = take(n * 64).reshape(n, 2, 16, 2).astype(np.uint32)  # per tile: 16 x (A, R), then 16 x (G, B)
        px = np.stack([t[:, 0, :, 1], t[:, 1, :, 0], t[:, 1, :, 1], t[:, 0, :, 0]], -1).reshape(-1, 4)
        out = _tiles(px, w, h, 4, 4)
    elif fmt == 8:
        out = indexed(_tiles(nibbles(), w, h, 8, 8))
    elif fmt == 9:
        out = indexed(_tiles(take(-(-w // 8) * -(-h // 4) * 32), w, h, 8, 4))
    elif fmt == 10:
        out = indexed(_tiles(words(), w, h, 4, 4) & 0x3FFF)
    elif fmt == 14:
        n = -(-w // 8) * -(-h // 8) * 4  # 4x4 blocks, four to an 8x8 tile
        blk = take(n * 8).reshape(n, 8)
        c = blk[:, :4].reshape(n, 2, 2).astype(np.uint32) @ np.array([256, 1], np.uint32)
        c0, c1 = _rgb565(c[:, 0]).astype(np.int32), _rgb565(c[:, 1]).astype(np.int32)
        more = (c[:, 0] > c[:, 1])[:, None]
        c2 = np.where(more, (c0 * 5 + c1 * 3) >> 3, (c0 + c1) >> 1)
        c3 = np.where(more, (c1 * 5 + c0 * 3) >> 3, (c0 + c1) >> 1)
        c3[:, 3] = np.where(more[:, 0], 255, 0)
        colours = np.stack([c0, c1, c2, c3], 1)  # (n, 4, 4)
        rows = blk[:, 4:]  # four bytes, a row each, two bits a pixel, first pixel in the top bits
        idx = np.stack([(rows >> s) & 3 for s in (6, 4, 2, 0)], -1)  # (n, 4 rows, 4 pixels)
        px = colours[np.arange(n)[:, None, None], idx]  # (n, 4, 4, 4)
        tx, ty = -(-w // 8), -(-h // 8)
        px = px.reshape(ty, tx, 2, 2, 4, 4, 4).transpose(0, 2, 4, 1, 3, 5, 6).reshape(ty * 8, tx * 8, 4)
        out = px[:h, :w]
    else:
        out = np.full((h, w, 4), (255, 0, 255, 255))
    return np.asarray(out, np.uint8)


# ------------------------------------------------------------------ the model archive


class Dat:
    """A sysdolphin archive: the data block, which of its words are pointers, and its roots."""

    def __init__(self, b: bytes):
        size, data, relocs, roots, refs = struct.unpack_from(">IIIII", b, 0)
        if size > len(b) or data + 0x20 > len(b):
            raise ValueError("not a model archive")
        self.d = b[0x20 : 0x20 + data]
        at = 0x20 + data
        self.is_ptr = set(struct.unpack_from(f">{relocs}I", b, at))
        at += 4 * relocs
        strings = at + 8 * (roots + refs)
        self.roots = {}
        for i in range(roots):
            where, name = struct.unpack_from(">II", b, at + 8 * i)
            self.roots[b[strings + name : b.index(b"\0", strings + name)].decode("ascii", "replace")] = where

    def u8(self, o):
        return self.d[o]

    def u16(self, o):
        return struct.unpack_from(">H", self.d, o)[0]

    def u32(self, o):
        return struct.unpack_from(">I", self.d, o)[0]

    def f32(self, o, n=1):
        v = struct.unpack_from(f">{n}f", self.d, o)
        return v[0] if n == 1 else np.array(v)

    def ptr(self, o):
        return self.u32(o) if o in self.is_ptr else None

    def ptrs(self, o) -> list[int]:
        """A pointer to a zero-terminated array of pointers."""
        out = []
        while o is not None and o in self.is_ptr and len(out) < 4096:
            out.append(self.u32(o))
            o += 4
        return out


SLOTS = ["idle", "status 1", "physical 1", "physical 2", "physical 3", "physical 4", "status 2", "physical 5",
         "damage", "damage 2", "faint", "idle 2", "special", "idle 3", "idle 4", "idle 5", "take flight"]  # fmt: skip


def track_keys(d: bytes, at: int, length: int, start: float, frac_value: int, frac_slope: int) -> list[list]:
    """A keyframe stream as [frame, value, slope in, slope out, how to get to the next key].

    The stream is little-endian, unlike the rest of the file. Each group is an opcode (1 hold,
    2 straight line, 3 and 4 curve, 5 a slope on its own, 6 key) with a count, then per key a
    value, a slope for opcode 4, and how many frames until the next key.
    """
    end = at + length

    def read(frac):
        nonlocal at
        kind, bits = frac & 0xE0, frac & 0x1F
        code, size = {0x00: ("<f", 4), 0x20: ("<h", 2), 0x40: ("<H", 2), 0x60: ("<b", 1), 0x80: ("<B", 1)}[
            kind
        ]
        v = struct.unpack_from(code, d, at)[0]
        at += size
        return v if kind == 0 else v / (1 << bits)

    keys: list[list] = []
    frame = -start
    while at < end:
        b = d[at]
        at += 1
        op, count, shift = b & 0x0F, ((b >> 4) & 7) + 1, 3
        while b & 0x80:
            b = d[at]
            at += 1
            count += (b & 0x7F) << shift
            shift += 7
        if op == 0 or op > 6:
            break
        for _ in range(count):
            if at >= end:
                break
            if op == 5:  # the slope the last key leaves with
                slope = read(frac_slope)
                if keys:
                    keys[-1][3], keys[-1][4] = slope, 5
                continue
            value = read(frac_value)
            slope = read(frac_slope) if op == 4 else 0.0
            keys.append([frame, value, slope, slope, op])
            wait, shift = 0, 0
            while at < end:
                b = d[at]
                at += 1
                wait |= (b & 0x7F) << shift
                shift += 7
                if not b & 0x80:
                    break
            frame += wait
    return keys


def track_value(keys: list[list], frame: float) -> float:
    """The track at a frame: held before the first key and after the last."""
    if frame <= keys[0][0]:
        return keys[0][1]
    if frame >= keys[-1][0]:
        return keys[-1][1]
    i = max(k for k in range(len(keys) - 1) if keys[k][0] <= frame)
    (t0, p0, _, d0, op), (t1, p1, d1, _, _) = keys[i], keys[i + 1]
    span = t1 - t0
    if op in (1, 6) or span <= 0:
        return p0
    u = (frame - t0) / span
    if op == 2:
        return p0 + (p1 - p0) * u
    return (p0 * (2 * u**3 - 3 * u**2 + 1) + p1 * (-2 * u**3 + 3 * u**2)
            + d0 * span * (u**3 - 2 * u**2 + u) + d1 * span * (u**3 - u**2))  # fmt: skip


def srt(t, r, s) -> np.ndarray:
    """T . Rz . Ry . Rx . S as a 4x4 matrix (angles in radians)."""
    (sx, cx), (sy, cy), (sz, cz) = ((math.sin(a), math.cos(a)) for a in r)
    rot = np.array([
        [cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz],
        [cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz],
        [-sy, sx * cy, cx * cy],
    ])  # fmt: skip
    m = np.eye(4)
    m[:3, :3] = rot * np.asarray(s)
    m[:3, 3] = t
    return m


class Model:
    """An XD battle model: its joints and, per polygon list, where to find the triangles."""

    def __init__(self, pkx: bytes):
        self.pkx = pkx
        self.species = struct.unpack_from(">H", pkx, 0x18)[0]
        self.dat = dat = Dat(model_in_pkx(pkx))
        scene = dat.roots.get("scene_data")
        sets = dat.ptrs(dat.ptr(scene)) if scene is not None else []
        if not sets:
            raise ValueError("the model has no scene")
        self.set = sets[0]
        self.joints: list[dict] = []
        self.rgba: dict[int, np.ndarray] = {}  # texture slot -> its picture with see-through texels kept
        self.at: dict[int, int] = {}  # joint offset -> its number
        self.skeleton: dict | None = None  # set by mesh(): what join_parts.name_parts wants of the joints
        self._walk(dat.ptr(self.set), -1)

    def _walk(self, o, parent):
        dat = self.dat
        while o is not None and o not in self.at:
            flags = dat.u32(o + 4)
            inv = dat.ptr(o + 0x38)
            j = {
                "at": o, "flags": flags, "parent": parent,
                "dobj": None if flags & (SPLINE | PARTICLE) else dat.ptr(o + 0x10),
                "r": dat.f32(o + 0x14, 3), "s": dat.f32(o + 0x20, 3), "t": dat.f32(o + 0x2C, 3),
                "inv": None if inv is None else np.vstack([dat.f32(inv, 12).reshape(3, 4), [0, 0, 0, 1]]),
            }  # fmt: skip
            self.at[o] = len(self.joints)
            self.joints.append(j)
            self._walk(dat.ptr(o + 8), self.at[o])
            o = dat.ptr(o + 0xC)

    def clips(self) -> list[dict]:
        """The model's animations: its number, how many frames, and what the game uses it for."""
        dat = self.dat
        uses: dict[int, list[str]] = {}
        slots = struct.unpack_from(">I", self.pkx, 0x10)[0]
        for slot in range(min(slots, 64)):
            e = 0x84 + slot * 0xD0
            for k in range(min(struct.unpack_from(">I", self.pkx, e + 4)[0], 8)):
                kind, number = struct.unpack_from(">II", self.pkx, e + 0x8C + 8 * k)
                if kind > 0:
                    uses.setdefault(number, []).append(SLOTS[slot] if slot < len(SLOTS) else f"slot {slot}")
        out = []
        for number, root in enumerate(dat.ptrs(dat.ptr(self.set + 4))):
            tracks = self._tracks(root)
            frames = max((a["frames"] for a in tracks.values()), default=0)
            out.append(
                {"number": number, "frames": int(frames) + 1, "uses": uses.get(number, []), "tracks": tracks}
            )
        return out

    def _tracks(self, root: int) -> dict[int, dict]:
        """Joint number -> its keyframe tracks, walking the animation tree alongside the joints."""
        dat, out = self.dat, {}

        def walk(a, j):
            while a is not None and j is not None:
                aobj = dat.ptr(a + 8)
                if aobj is not None:
                    tracks, f = {}, dat.ptr(aobj + 8)
                    while f is not None:
                        data = dat.ptr(f + 0x10)
                        if data is not None:
                            keys = track_keys(
                                dat.d, data, dat.u32(f + 4), dat.f32(f + 8), dat.u8(f + 0xD), dat.u8(f + 0xE)
                            )
                            if keys:
                                tracks[dat.u8(f + 0xC)] = keys
                        f = dat.ptr(f)
                    out[self.at[j]] = {"frames": dat.f32(aobj + 4), "tracks": tracks}
                walk(dat.ptr(a), dat.ptr(j + 8))
                a, j = dat.ptr(a + 4), dat.ptr(j + 0xC)

        walk(root, dat.ptr(self.set))
        return out

    def pose(self, clip: dict, frame: float) -> dict:
        """Joint number -> (translation, rotation, scale) at a frame of a clip, for world() and mesh()."""
        out = {}
        for n, a in clip["tracks"].items():
            j = self.joints[n]
            t, r, s = j["t"].copy(), j["r"].copy(), j["s"].copy()
            for kind, keys in a["tracks"].items():
                v = track_value(keys, frame)
                if 1 <= kind <= 3:
                    r[kind - 1] = v
                elif 5 <= kind <= 7:
                    t[kind - 5] = v
                elif 8 <= kind <= 10:
                    s[kind - 8] = v
            out[n] = (t, r, s)
        return out

    def world(self, pose: dict | None = None) -> list[np.ndarray]:
        """Each joint's matrix into model space. pose: joint number -> (t, r, s) in place of its own."""
        out, scl = [], []
        for n, j in enumerate(self.joints):
            t, r, s = (pose or {}).get(n, (j["t"], j["r"], j["s"]))
            local = srt(t, r, s)
            if j["parent"] < 0:
                out.append(local)
                scl.append(np.asarray(s, float))
                continue
            p = scl[j["parent"]]
            safe = np.where(np.abs(p) < 1e-9, 1e-9, p)
            local[:3, :3] *= safe[None, :] / safe[:, None]  # undo the parent's scale on this joint's axes
            out.append(out[j["parent"]] @ local)
            scl.append(p if j["flags"] & CLASSICAL_SCALING else np.asarray(s, float) * p)
        return out

    def _vertices(self, pobj: int):
        """(positions, texture coordinates or None, matrix index per vertex or None, triangles as vertex numbers)."""
        dat = self.dat
        desc = []
        o = dat.ptr(pobj + 8)
        while o is not None and dat.u32(o) != 0xFF:
            desc.append({"attr": dat.u32(o), "how": dat.u32(o + 4), "count": dat.u32(o + 8), "type": dat.u32(o + 0xC),
                         "frac": dat.u8(o + 0x10), "stride": dat.u16(o + 0x12), "data": dat.ptr(o + 0x14)})  # fmt: skip
            o += 0x18
        at, end = dat.ptr(pobj + 0x10), 0
        if at is None:
            return None
        end = at + dat.u16(pobj + 0xE) * 32
        width = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4}
        colour = {0: 2, 1: 3, 2: 4, 3: 2, 4: 3, 5: 4}
        code = {0: "B", 1: "b", 2: "H", 3: "h", 4: "f"}

        def value(a, index):
            n = {POS: 3 if a["count"] else 2}.get(a["attr"], 2 if a["count"] else 1)
            p = a["data"] + a["stride"] * index
            v = np.array(struct.unpack_from(f">{n}{code[a['type']]}", dat.d, p), float)
            return v if a["type"] == 4 else v / (1 << a["frac"])

        corners, tris = [], []
        while at < end:
            op = dat.u8(at) & 0xF8
            if not op:
                break
            n = dat.u16(at + 1)
            at += 3
            first = len(corners)
            for _ in range(n):
                c = {}
                for a in desc:
                    if a["how"] == 0:
                        continue
                    if a["how"] == 1:  # the value itself
                        if a["attr"] <= 8:
                            c[a["attr"]] = dat.u8(at)
                            at += 1
                        elif a["attr"] in (11, 12):
                            at += colour[a["type"]]
                        else:
                            k = {POS: 3 if a["count"] else 2, 10: 3}.get(a["attr"], 2 if a["count"] else 1)
                            v = np.array(struct.unpack_from(f">{k}{code[a['type']]}", dat.d, at), float)
                            c[a["attr"]] = v if a["type"] == 4 else v / (1 << a["frac"])
                            at += k * width[a["type"]]
                    else:
                        size = 1 if a["how"] == 2 else 2
                        for _ in range(3 if a["attr"] == 10 and a["count"] == 2 else 1):
                            index = dat.u8(at) if size == 1 else dat.u16(at)
                            at += size
                        if a["attr"] in (POS, TEX0) and a["data"] is not None:
                            c[a["attr"]] = value(a, index)
                corners.append(c)
            k = range(first, first + n)
            if op == 0x90:
                tris += [(k[i], k[i + 2], k[i + 1]) for i in range(0, n - 2, 3)]
            elif op == 0x80:
                for i in range(0, n - 3, 4):
                    tris += [(k[i], k[i + 2], k[i + 1]), (k[i], k[i + 3], k[i + 2])]
            elif op == 0x98:
                tris += [
                    (k[i + 1], k[i], k[i + 2]) if i % 2 == 0 else (k[i], k[i + 1], k[i + 2])
                    for i in range(n - 2)
                ]
            elif op == 0xA0:
                tris += [(k[0], k[i + 2], k[i + 1]) for i in range(n - 2)]
        if not corners or any(POS not in c for c in corners):
            return None
        pos = np.array([[*c[POS], 0.0][:3] for c in corners])
        uv = np.array([c[TEX0] if TEX0 in c and len(c[TEX0]) == 2 else (0.0, 0.0) for c in corners])
        mtx = np.array([c.get(PNMTXIDX, 0) // 3 for c in corners])
        return pos, uv, mtx, tris

    def _envelopes(self, pobj: int, owner: int, world: list) -> list[np.ndarray]:
        """The matrix for each weighted joint list of a skinned polygon list."""
        dat, joints = self.dat, self.joints
        own = joints[owner]

        def bound(n):  # joint -> model space for vertices bound to it
            return world[n] if joints[n]["inv"] is None else world[n] @ joints[n]["inv"]

        right = None
        if not own["flags"] & SKELETON_ROOT:
            x = owner
            while x >= 0 and not joints[x]["flags"] & (SKELETON | SKELETON_ROOT):
                x = joints[x]["parent"]
            if x == owner:
                right = np.eye(4) if own["inv"] is None else np.linalg.inv(own["inv"])
            elif x >= 0 and joints[x]["flags"] & SKELETON_ROOT:
                right = np.linalg.inv(world[x]) @ world[owner]
            elif x >= 0:
                right = np.linalg.inv(bound(x)) @ world[owner]
        out = []
        for env in dat.ptrs(dat.ptr(pobj + 0x14)):
            parts = []
            while env in dat.is_ptr and len(parts) < 64:
                parts.append((self.at.get(dat.u32(env)), dat.f32(env + 4)))
                env += 8
            parts = [(n, w) for n, w in parts if n is not None]
            if not parts:
                out.append(world[owner])
                continue
            if parts[0][1] >= 1 - 1e-6:
                m = bound(parts[0][0]) if right is not None else world[parts[0][0]]
            else:
                m = sum(w * bound(n) for n, w in parts)
            out.append(m @ right if right is not None else m)
        return out

    def _envelope_joints(self, pobj: int, owner: int) -> list[int]:
        """The joint that weighs most in each weighted joint list of a skinned polygon list."""
        dat, out = self.dat, []
        for env in dat.ptrs(dat.ptr(pobj + 0x14)):
            best, most = owner, -1.0
            for _ in range(64):
                if env not in dat.is_ptr:
                    break
                n, w = self.at.get(dat.u32(env)), float(dat.f32(env + 4))
                if n is not None and w > most:
                    best, most = n, w
                env += 8
            out.append(best)
        return out

    def _parts(self):
        """Read once: every polygon list with its joint, material and vertices; and the textures."""
        if not hasattr(self, "_read"):
            dat = self.dat
            textures, colors, held, slots, parts = [], [], {}, {}, []
            for n, j in enumerate(self.joints):
                dobj = None if j["flags"] & HIDDEN else j["dobj"]  # hidden parts: spare eyes, effects
                while dobj is not None:
                    mobj, pobj = dat.ptr(dobj + 8), dat.ptr(dobj + 0xC)
                    slot, scale, shift = self._material(mobj, slots, textures, colors, held)
                    while pobj is not None:
                        got = self._vertices(pobj)
                        if got is not None:
                            parts.append((n, pobj, dat.u16(pobj + 0xC) & 0x3000, slot, scale, shift, got))
                        pobj = dat.ptr(pobj + 4)
                    dobj = dat.ptr(dobj + 4)
            self._read = (parts, textures, colors, held)
        return self._read

    def mesh(self, pose: dict | None = None, weld: bool = True) -> uf.Mesh:
        """The model as an unfold.Mesh: positions welded, one texture per material.

        weld=False keeps every corner of every triangle, so each frame of a clip has the same
        triangles in the same order (for playing a clip back).
        """
        parts, textures, colors, held = self._parts()
        world = self.world(pose)
        pos, faces, uvs, mats, joints = [], [], [], [], []
        index: dict[tuple, int] = {}
        for n, pobj, kind, slot, scale, shift, (p, uv, mtx, tris) in parts:
            if kind == 0x2000:
                env = self._envelopes(pobj, n, world)
                ms = np.array([env[min(i, len(env) - 1)] if env else world[n] for i in mtx])
                lead = self._envelope_joints(pobj, n)
                at = [lead[min(i, len(lead) - 1)] if lead else n for i in mtx]
            else:
                ms = np.broadcast_to(world[n], (len(p), 4, 4))
                at = [n] * len(p)
            p = np.einsum("nij,nj->ni", ms[:, :3, :3], p) + ms[:, :3, 3]
            flip = np.linalg.det(ms[0][:3, :3]) < 0
            ids = []
            for q in p:
                k = tuple(np.round(q, 4)) if weld else (len(pos),)
                ids.append(index.setdefault(k, len(pos)))
                if ids[-1] == len(pos):
                    pos.append(q)
            for a, b, c in tris:
                a, b, c = (a, c, b) if flip else (a, b, c)
                if len({ids[a], ids[b], ids[c]}) == 3:
                    faces.append([ids[a], ids[b], ids[c]])
                    uvs.append((uv[[a, b, c]] - shift) * scale)
                    mats.append(slot)
                    joints.append(at[a])
        if not faces:
            raise ValueError("the model has no visible triangles")
        faces, uvs, mats, textures, colors = np.array(faces), np.array(uvs), np.array(mats), list(textures), list(colors)  # fmt: skip
        keep = lay_decals(np.array(pos)[faces], uvs, mats, textures, colors, self.rgba)
        faces, uvs, mats, joint = faces[keep], uvs[keep], mats[keep], np.array(joints)[keep]
        for slot, axes in held.items():
            if (mats == slot).any():
                textures[slot], uvs[mats == slot] = stadium.hold_edges(
                    textures[slot], uvs[mats == slot], axes
                )
        out = uf.Mesh(np.array(pos), faces, uvs, mats, textures, colors)
        import join_parts

        self.skeleton = {"parent": [j["parent"] for j in self.joints], "joint": joint}
        out.part, out.part_names = join_parts.skeleton_parts(out.verts, out.faces, self.skeleton)  # its limbs
        return out

    def _material(self, mobj, slots, textures, colors, held):
        """(texture slot, scale and shift for its texture coordinates) for a material, adding it if new."""
        dat = self.dat
        tobj = dat.ptr(mobj + 8) if mobj is not None else None
        while tobj is not None and (dat.ptr(tobj + 0x4C) is None or dat.u32(tobj + 0x40) & 0xF):
            tobj = dat.ptr(tobj + 4)  # not a picture laid on by texture coordinates
        key = ("t", tobj) if tobj is not None else ("m", mobj)
        scale, shift = np.ones(2), np.zeros(2)
        if tobj is not None:
            ts = dat.f32(tobj + 0x1C, 3)
            scale = np.array([dat.u8(tobj + 0x3C) / (ts[0] or 1), dat.u8(tobj + 0x3D) / (ts[1] or 1)])
            scale = np.where(scale == 0, 1.0, scale)
            shift = dat.f32(tobj + 0x28, 3)[:2]
        if key in slots:
            return slots[key], scale, shift
        slots[key] = len(textures)
        if tobj is None:
            mat = dat.ptr(mobj + 0xC) if mobj is not None else None
            colors.append(tuple(dat.d[mat + 4 : mat + 7]) if mat is not None else (200, 200, 200))
            textures.append(None)
            return slots[key], scale, shift
        image, tlut = dat.ptr(tobj + 0x4C), dat.ptr(tobj + 0x50)
        w, h, fmt = dat.u16(image + 4), dat.u16(image + 6), dat.u32(image + 8)
        pal = None
        if tlut is not None and dat.ptr(tlut) is not None:
            pal = _palette(dat.d, dat.ptr(tlut), dat.u32(tlut + 4), dat.u16(tlut + 0xC))
        img = decode_gx(dat.d, dat.ptr(image) or 0, w, h, fmt, pal)
        wrap = (dat.u32(tobj + 0x34), dat.u32(tobj + 0x38))
        for axis, mode in ((1, wrap[0]), (0, wrap[1])):
            if mode == 2:  # mirrored: the mirror image beside it, sampled half as fast
                img = np.concatenate([img, np.flip(img, axis)], axis)
                scale[1 - axis] *= 0.5
        self.rgba[slots[key]] = img
        img = stadium.opaque(img)
        if 0 in wrap:
            held[slots[key]] = (wrap[0] == 0, wrap[1] == 0)
        textures.append(Image.fromarray(img[..., :3].copy()))
        colors.append(tuple(int(c) for c in img[..., :3].reshape(-1, 3).mean(0)))
        return slots[key], scale, shift


def lay_decals(corners, uvs, mats, textures: list, colors: list, rgba: dict, finer: int = 2) -> np.ndarray:
    """Fold each decal into the face under it; returns which faces to keep.

    The games draw eyes and markings as a second face on top of another, with a picture that is
    see-through around the marking. On paper there is one layer, so the decal's picture gets the
    picture underneath wherever it is see-through (in textures and colors, at `finer` times its
    resolution), and the face underneath goes. corners: (faces, 3, 3) positions.
    """
    keep = np.ones(len(corners), bool)
    tol = max(float(np.ptp(corners.reshape(-1, 3), axis=0).max()), 1e-9) / 1e5
    first: dict[tuple, tuple[int, int]] = {}
    done: dict[int, np.ndarray] = {}
    for i, tri in enumerate(np.round(corners / tol).astype(np.int64).tolist()):
        tri = [tuple(c) for c in tri]
        turn = tri.index(min(tri))  # the same corner first, the winding kept
        key = tuple(tri[turn:] + tri[:turn])
        slot = int(mats[i])
        if key not in first or slot not in rgba or not (rgba[slot][..., 3] == 0).any():
            first.setdefault(key, (i, turn))
            continue
        under, turn_under = first[key]
        base = rgba.get(int(mats[under]))
        if slot not in done:
            done[slot] = np.repeat(np.repeat(rgba[slot], finer, 0), finer, 1)
        img = done[slot]
        h, w = img.shape[:2]
        a = np.roll(uvs[i], -turn, 0) * (w, h)  # decal corners in its texels, matched to the face under
        b = np.roll(uvs[under], -turn_under, 0)
        x0, y0 = np.clip(np.floor(a.min(0)).astype(int), 0, (w - 1, h - 1))
        x1, y1 = np.clip(np.ceil(a.max(0)).astype(int), 0, (w - 1, h - 1))
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (a[1, 1] - a[2, 1]) * (a[0, 0] - a[2, 0]) + (a[2, 0] - a[1, 0]) * (a[0, 1] - a[2, 1])
        if abs(d) > 1e-9:
            w0 = ((a[1, 1] - a[2, 1]) * (xs - a[2, 0]) + (a[2, 0] - a[1, 0]) * (ys - a[2, 1])) / d
            w1 = ((a[2, 1] - a[0, 1]) * (xs - a[2, 0]) + (a[0, 0] - a[2, 0]) * (ys - a[2, 1])) / d
            w2 = 1 - w0 - w1
            part = img[y0 : y1 + 1, x0 : x1 + 1]
            fill = (np.minimum(np.minimum(w0, w1), w2) > -0.05) & (part[..., 3] == 0)
            if base is None:
                colour = np.array([*colors[int(mats[under])][:3], 255], np.uint8)
                part[fill] = colour
            else:
                at = w0[..., None] * b[0] + w1[..., None] * b[1] + w2[..., None] * b[2]
                bh, bw = base.shape[:2]
                got = base[
                    np.mod((at[..., 1] * bh).astype(int), bh), np.mod((at[..., 0] * bw).astype(int), bw)
                ]
                fill &= got[..., 3] > 0
                part[fill] = got[fill]
        keep[under] = False
    for slot, img in done.items():
        img = stadium.opaque(img)
        textures[slot] = Image.fromarray(img[..., :3].copy())
        colors[slot] = tuple(int(c) for c in img[..., :3].reshape(-1, 3).mean(0))
    return keep


def pick_clip(clips: list[dict], want: str | int | None) -> dict | None:
    """The clip for a use ("idle"), a number, or None for the model as stored."""
    if want in (None, "none"):
        return None
    if isinstance(want, int) or str(want).isdigit():
        return clips[int(want)] if int(want) < len(clips) else None
    return next((c for c in clips if want in c["uses"]), None)


def shiny_textures(disc: gamecube.Disc, name: str, mesh: uf.Mesh) -> list | None:
    """The textures of the shiny model of an archive, in the order of the mesh's own; None if the disc has none.

    The shiny is a second archive (pkx_rare_...) holding the same model with other pictures.
    """
    rare = name.replace("pkx_", "pkx_rare_", 1)
    if rare == name or rare not in disc.files:
        return None
    other = load(disc, rare).mesh(None)
    same = len(other.textures) == len(mesh.textures) and all(
        (a is None) == (b is None) and (a is None or a.size == b.size)
        for a, b in zip(other.textures, mesh.textures, strict=True)
    )
    return list(other.textures) if same else None


def load(disc: gamecube.Disc, name: str) -> Model:
    pkx = pkx_from_fsys(disc.file(name))
    if pkx is None:
        raise ValueError(f"{name} holds no battle model")
    return Model(pkx)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("disc", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--list", action="store_true", help="write and print the Pokédex number of every archive")
    ap.add_argument("--dex", type=int, nargs="+", default=[], help="national Pokédex numbers")
    ap.add_argument("--name", nargs="+", default=[], help="archive names instead, such as pkx_gangar")
    ap.add_argument(
        "--pose",
        default="idle",
        help="the animation to pose from: a use (idle, special, ...), a number, or none",
    )
    ap.add_argument("--frame", type=float, default=0.0, help="which frame of it")
    ap.add_argument(
        "--unfold", action="store_true", help="also unfold each model (PDF, instructions, viewer)"
    )
    ap.add_argument("--blender", help="Blender, to join the model's parts into one surface first")
    ap.add_argument("--page", choices=uf.PAGES, default="a4", help="paper size for the net")
    ap.add_argument(
        "--height-mm",
        type=float,
        default=170.0,
        help="how tall to build (the designers' models of these species are 150 to 200 mm)",
    )
    a = ap.parse_args()
    disc = gamecube.Disc(a.disc)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    table = species_names(disc, a.out_dir)
    if a.list:
        every = archive_dex(disc)
        for k in sorted(table):
            also = [n[:-5] for n, d in every.items() if d == k and n != table[k]]
            print(
                k, stadium.species_name(k), table[k][:-5], *(["(also by --name:", *also, ")"] if also else [])
            )
        print("not Pokémon (by --name):", " ".join(n[:-5] for n, d in every.items() if d is None))
    import project_view

    missing = [d for d in a.dex if d not in table]
    if missing:
        raise SystemExit(f"the disc has no model of Pokédex number {missing} (national numbers; see --list)")
    for label, name in [(f"{d:03d}", table[d]) for d in a.dex] + [(n, n + ".fsys") for n in a.name]:
        model = load(disc, name)
        clips = model.clips()
        for c in clips:
            print(
                f"   animation {c['number']}: {c['frames']} frames; {', '.join(c['uses']) or 'not in a slot'}"
            )
        clip = pick_clip(clips, a.pose)
        mesh = model.mesh(model.pose(clip, a.frame) if clip else None)
        stadium.write_obj(mesh, a.out_dir / label, label)
        project_view.turnaround([mesh]).save(a.out_dir / label / f"{label}_sides.png")
        print(f"{label}: {name}, species {model.species}, {len(mesh.faces)} triangles, {len(model.joints)} joints, "
              f"{sum(t is not None for t in mesh.textures)} textures")  # fmt: skip
        if a.unfold:
            if a.blender:
                import join_parts

                tall = join_parts.fit_height(mesh, a.height_mm)
                mesh, info = join_parts.join(mesh, a.blender, height_mm=tall)
                print("    joined:", info)
                for typed in join_parts.apply_part_names(mesh, a.out_dir / label / "parts.json"):
                    print("    part name typed by hand:", typed)
            import join_parts

            mesh.scale = join_parts.fit_height(mesh, a.height_mm) / float(np.ptp(mesh.verts[:, 1]))
            called = title(name, dex_of(name, model.species))
            front = stadium.cover(called, "Pokémon XD", project_view.turnaround([mesh], 500))
            shiny = shiny_textures(disc, name, mesh)
            stats = uf.run(
                mesh,
                a.out_dir / label,
                label,
                uf.PAGES[a.page],
                uf.MARGIN_MM,
                uf.MAX_FACES,
                5.0,
                200,
                False,
                cover=front,
                variants={"shiny": shiny} if shiny else None,
            )
            if shiny:
                print("    also in its shiny colours")
            print("   ", {k: stats[k] for k in ("pieces", "pages", "tabs", "loose_tabs", "closure_gap_mm")})


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
