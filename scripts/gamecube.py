"""Read files out of a GameCube disc image (.iso / .gcm, or the compact .ciso) you own.

    uv run python -I scripts/gamecube.py DISC --list            # every file on the disc
    uv run python -I scripts/gamecube.py DISC --get NAME OUT    # copy one out

A disc has a header (0x424: where the file table is, 0x428: its size) and a file table of 12-byte
entries (a flag, a name offset, then offset and size for a file, or parent and end index for a
folder) followed by the names. A .ciso keeps only the 2 MiB blocks that hold data: a 32 KiB header
("CISO", the block size, one byte per block saying whether it is stored), then those blocks in order.
"""

import argparse
import io
import struct
import sys
from pathlib import Path


class Disc:
    def __init__(self, path: Path):
        self.f = path.open("rb")
        head = self.f.read(0x8000)
        self.block, self.where = 0, {}
        if head[:4] == b"CISO":
            self.block = struct.unpack_from("<I", head, 4)[0]
            stored = 0
            for n, used in enumerate(head[8:]):
                if used:
                    self.where[n] = 0x8000 + stored * self.block
                    stored += 1
        fst, size = struct.unpack(">II", self.read(0x424, 8))
        table = self.read(fst, size)
        count = struct.unpack_from(">I", table, 8)[0]
        names = table[count * 12 :]
        self.files: dict[str, tuple[int, int]] = {}  # path -> (offset, size)
        stack: list[tuple[str, int]] = []  # (folder path, the entry its contents end before)
        for i in range(1, count):
            while stack and i >= stack[-1][1]:
                stack.pop()
            flag_name, a, b = struct.unpack_from(">III", table, i * 12)
            at = flag_name & 0xFFFFFF
            name = names[at : names.index(b"\0", at)].decode("shift-jis", "replace")
            full = (stack[-1][0] + "/" if stack else "") + name
            if flag_name >> 24:
                stack.append((full, b))
            else:
                self.files[full] = (a, b)

    def read(self, offset: int, size: int) -> bytes:
        if not self.block:
            self.f.seek(offset)
            return self.f.read(size)
        out = bytearray()
        while size > 0:
            n, inside = divmod(offset, self.block)
            take = min(size, self.block - inside)
            if n in self.where:
                self.f.seek(self.where[n] + inside)
                out += self.f.read(take).ljust(take, b"\0")
            else:
                out += bytes(take)
            offset, size = offset + take, size - take
        return bytes(out)

    def file(self, name: str) -> bytes:
        return self.read(*self.files[name])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("disc", type=Path)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--get", nargs=2, metavar=("NAME", "OUT"))
    a = ap.parse_args()
    disc = Disc(a.disc)
    if a.get:
        Path(a.get[1]).write_bytes(disc.file(a.get[0]))
    else:
        for name, (_, size) in disc.files.items():
            print(f"{size:>10}  {name}")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
