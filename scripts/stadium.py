"""Read the 3D Pokémon models out of a Pokémon Stadium 2 (N64) ROM image you own.

    uv run python -I scripts/stadium.py ROM.z64 OUT_DIR --dex 1 4 7 25        # OBJ + MTL + PNG per species
    uv run python -I scripts/stadium.py ROM.z64 OUT_DIR --dex 7 --unfold      # and unfold it straight away
    uv run python -I scripts/stadium.py ROM.z64 OUT_DIR --dex 7 --unfold --blender EXE   # parts joined first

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

This is a Python port of the Stadium 2 parser in TooTallNate/switch-tools
(packages/pokestadium, MIT licence), which in turn follows Deftones565's
gen1recomp-mod-stadium2-importer and the pret/pokestadium decompilation.
"""

import argparse
import io
import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unfold as uf  # noqa: E402

MODEL_ARCHIVE = 0x27ED000  # Stadium 2 (USA)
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


def record(rom: bytes, index: int, archive: int = MODEL_ARCHIVE) -> bytes:
    """Record `index` of an archive, decompressed."""
    _, _, _, count = struct.unpack_from(">IIII", rom, archive)
    if not 0 <= index < count:
        raise IndexError(f"the archive has {count} records")
    off, size = struct.unpack_from(">II", rom, archive + 16 + 16 * index)
    if size == 0:
        raise ValueError(f"record {index} is empty")
    data = rom[archive + off : archive + off + size]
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
        out = pal[(nibbles() if siz == 0 else raw[:n]) % entries]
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

    def __init__(self, module: bytes):
        self.d, root = fragment_image(module)
        self.base = root & 0xFFF00000
        self.tex_recs: list[tuple] = []
        self.tluts: list[int | None] = []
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
                    "parent": self.cur_bone(), "id": self.u8(o + 1),
                    "t": [self.s16(o + k) for k in (4, 6, 8)],
                    "r": [self.s16(o + k) for k in (0xA, 0xC, 0xE)],
                    "s": [self.s32(o + k) / 65536 for k in (0x10, 0x14, 0x18)],
                })  # fmt: skip
                self.bone_by_id[self.u8(o + 1)] = idx
                self.stack[-1] = idx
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
            pa = acc[b["parent"]] if b["parent"] >= 0 else np.ones(3)
            pm = pivot[b["parent"]] if b["parent"] >= 0 else np.hstack([np.eye(3), np.zeros((3, 1))])
            local = np.hstack([rotation_basis(b["r"]), (np.array(b["t"]) * pa)[:, None]])
            m = np.hstack([pm[:, :3] @ local[:, :3], (pm[:, :3] @ local[:, 3] + pm[:, 3])[:, None]])
            a = pa * np.array(b["s"])
            pivot.append(m)
            acc.append(a)
            draw.append(np.hstack([m[:, :3] * a, m[:, 3:]]))
        return draw

    def mesh(self) -> uf.Mesh:
        """The model in its rest pose as an unfold.Mesh: positions welded, one texture per material."""
        draw = self.draw_matrices()
        shift = lambda v: 1 / 2**v if v <= 10 else 2 ** (16 - v)  # noqa: E731
        pos, faces, uvs, mats, textures, colors = [], [], [], [], [], []
        index: dict[tuple, int] = {}
        slots: dict[tuple, tuple] = {}
        held: dict[int, tuple] = {}  # texture slot -> which axes hold their edge colour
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
                    k = tuple(np.round(p, 3))
                    face.append(index.setdefault(k, len(pos)))
                    if face[-1] == len(pos):
                        pos.append(p)
                if len(set(face)) == 3:
                    faces.append(face)
                    uvs.append(np.array([(v[3] * us, v[4] * vs) for v in tri]))
                    mats.append(slot)
        uvs, mats = np.array(uvs), np.array(mats)
        for slot, axes in held.items():
            textures[slot], uvs[mats == slot] = hold_edges(textures[slot], uvs[mats == slot], axes)
        return uf.Mesh(np.array(pos), np.array(faces), uvs, mats, textures, colors)


def load(rom: bytes, dex: int) -> Model:
    return Model(record(to_z64(rom), dex))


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rom", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--dex", type=int, nargs="+", required=True, help="Pokédex numbers (1-251)")
    ap.add_argument(
        "--unfold", action="store_true", help="also unfold each model (PDF, instructions, viewer)"
    )
    ap.add_argument("--height-mm", type=float, default=110.0)
    ap.add_argument("--blender", help="Blender, to join the model's parts into one surface first")
    a = ap.parse_args()
    rom = a.rom.read_bytes()
    for d in a.dex:
        model = load(rom, d)
        mesh = model.mesh()
        if a.blender:
            import join_parts

            mesh, info = join_parts.join(mesh, a.blender, height_mm=a.height_mm)
            print("    joined:", info)
        name = f"{d:03d}"
        write_obj(mesh, a.out_dir / name, name)
        print(f"{d}: species {model.species}, {len(mesh.faces)} triangles, {len(model.bones)} joints, "
              f"{sum(t is not None for t in mesh.textures)} textures")  # fmt: skip
        if a.unfold:
            mesh.scale = a.height_mm / float(np.ptp(mesh.verts[:, 1]))
            stats = uf.run(mesh, a.out_dir / name, name, uf.PAGES["a4"], 10.0, uf.MAX_FACES, 5.0, 200, False)
            print("   ", {k: stats[k] for k in ("pieces", "pages", "tabs", "loose_tabs", "closure_gap_mm")})


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
