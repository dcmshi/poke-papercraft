"""A small local web page over what is in ROOT: which species have a net, and the nets themselves.

    uv run python -I scripts/serve.py ROOT [--port 8765] [--rom FILE] [--disc FILE] [--blender FILE]

then open http://127.0.0.1:8765/ . It shows

  * coverage: every species with whether the archive has a designer's pack of it, whether a net
    of ours has been made from Pokemon Stadium 2 or Pokemon XD (ROOT/out/batch, written by
    batch_generate.py) with the net's headline numbers, and whether each game holds a model of it;
  * a page per species: the model in 3D, the PDFs (A4 and Letter), the Pepakura file, the
    instructions, the idle animation, the designer's net beside ours where there is one, and the
    names of the model's parts, which can be corrected there (parts.json in the net's folder);
  * jobs: the newest logs under ROOT/out/research (and ROOT/out/*.log), followed as they grow.

The pages follow the files: a species that finishes while the page is open appears by itself.

A net can be built from the page: batch_generate.py runs as a child of this server, one build at
a time, the others waiting in a queue, its output in ROOT/out/research/build_<dex>_<game>.log.
That needs --blender, and a ROM (--rom, or out/roms/stadium2.z64) or disc image (--disc, or one
under out/roms/xd/) of your own. A build can be cancelled; only builds started here can.

A build writes into a folder of its own, ROOT/out/serve_build/<server's process>_<build>/, and
the net on the page is not touched while it runs. When it has finished, its folder takes the
place of out/batch/<dex>/<rom|xd> in one step (the old one renamed aside, the new one renamed
in), the typed names kept; a build that is cancelled or fails is only removed. So a net on the
page is always one whole build's. Should the folder not be free to rename (Windows: a file of it
is open), the old net is copied to ROOT/out/serve_backup/<dex>_<rom|xd>, the new files are copied
over it, and the copy is put back if that goes wrong. Each build is a process of its own.

It listens on 127.0.0.1 only and reads files only from ROOT/out, ROOT/archive/images and
ROOT/site/sprites. It writes a build's log and output (through batch_generate.py), those two
folders, and out/batch/<dex>/<rom|xd>/parts.json with parts.built.json (the names the net there
was made with: what parts.json said when its build started). A POST must come from this server's own pages (the Origin
header) with a JSON body, and nothing typed in a page reaches a command line: a build is given a
species number and a choice of game. Standard library only; the pages are scripts/web/.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from email.utils import formatdate
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, unquote, urlsplit

WEB = Path(__file__).resolve().parent / "web"
SERVED = ("out", "archive/images", "site/sprites")  # the only folders of ROOT files are read from
HOSTS = {"127.0.0.1", "localhost", "[::1]"}
LOG_GLOBS = ("out/research/*.log", "out/*.log")
LOG_TAIL = 32 * 1024  # how much of a log's end is sent first
LOG_CHUNK = 256 * 1024
RUNNING_S = 90  # a log written to this recently counts as a job still running
GAMES = {"stadium": "rom", "xd": "xd"}  # a game, and the folder inside out/batch/<dex> its net goes to
GAME_NAMES = {"stadium": "Pokémon Stadium 2", "xd": "Pokémon XD"}
STADIUM_LAST = 251  # Stadium 2 holds the first two generations
POST_MOST = 16 * 1024  # bytes of a request's body
QUEUE_MOST = 24  # builds waiting
NAME_MOST = 40  # letters in a part's name
TYPED = "parts.json"  # the names typed for a net's parts, read by the next build
BUILT = "parts.built.json"  # the typed names the net in the folder was made with, kept when they change
NAMES = (TYPED, BUILT)  # not a build's work: neither copied before a build nor put back after one
BACKUP = "out/serve_backup"  # where a net waits while a finished build is copied over it (the fallback)
BUILD = "out/serve_build"  # where builds write: <this server's process number>_<build number> in it
SWAP_TRIES = 8  # times a rename is tried, a quarter of a second apart, before the net is copied instead

# the measures batch_generate.py's report puts in its table, in its order
KEYS = [
    "pieces",
    "tri per piece (median)",
    "cuts closing a piece on itself %",
    "closure gap mm (simulated assembly)",
    "build: largest plug (edges)",
    "cut rate at 60-180 deg %",
    "cut rate at 0-10 deg %",
]
# what unfold.run() and batch_generate.py write into a net's folder, by what it is
NET_FILES = {
    "viewer": "model_viewer.html",
    "pdf": "model.pdf",
    "lineless": "model_lineless.pdf",
    "shiny": "model_shiny.pdf",
    "shiny_lineless": "model_shiny_lineless.pdf",
    "pdo": "model.pdo",
    "instructions": "model_instructions.txt",
    "guide": "model_guide.png",
    "page1": "model_page1.png",
    "sheet": "sheet.png",
    "idle": "idle.webp",
    "poses": "poses.png",
}
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".log": "text/plain; charset=utf-8",
    ".webp": "image/webp",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".pdf": "application/pdf",
    ".pdo": "application/octet-stream",
    ".obj": "text/plain; charset=utf-8",
}


def safe_path(root: Path, rel: str, allowed: tuple[str, ...] = SERVED) -> Path | None:
    """The file `rel` (a URL path, already unquoted, '/' between names) names inside one of the
    served folders of root, or None: nothing above them, nothing outside root, even through a link."""
    parts = rel.split("/")
    if not rel or any(p in ("", ".", "..") or any(c in p for c in '\\:\0*?"<>|') for p in parts):
        return None
    base = root.resolve()
    try:
        path = base.joinpath(*parts).resolve()
    except (OSError, ValueError):
        return None
    if not path.is_relative_to(base):
        return None
    for folder in allowed:
        if path.is_relative_to(base / folder) and path != base / folder:
            return path
    return None


def stamp(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


def number(value) -> float | None:
    """A measure as JSON can carry it (NaN and the like become null)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if value == value and abs(value) != float("inf") else None


def typed_names(data) -> dict[str, str] | None:
    """What a parts.json says, with the case of its keys put aside (None: not such a file)."""
    if not isinstance(data, dict):
        return None
    return {str(k).strip().lower(): str(v).strip() for k, v in data.items()}


def alive(pid: int) -> bool:
    """Whether a process of that number is running (asked without touching it)."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def measures(table) -> dict[str, float | None]:
    return {str(k): number(v) for k, v in table.items()} if isinstance(table, dict) else {}


class Site:
    """What is on disk under root, read on demand; parsed files are kept until they change."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.batch = self.root / "out" / "batch"
        self.lock = threading.Lock()
        self.names_lock = (
            threading.RLock()
        )  # held to write a net's typed names, and to put a new net in its place
        self._json: dict[Path, tuple[tuple[int, int], object]] = {}
        self._catalog: tuple[object, list[dict], dict[int, list[dict]]] | None = None

    # ---- reading

    def read_json(self, path: Path):
        """The file's JSON, or None when it is missing or half written."""
        at = stamp(path)
        if at is None:
            return None
        with self.lock:
            kept = self._json.get(path)
        if kept and kept[0] == at:
            return kept[1]
        try:
            data = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            return None
        with self.lock:
            self._json[path] = (at, data)
        return data

    def url(self, path: Path) -> str | None:
        """Where the page finds a file, if it is there."""
        return "/files/" + path.relative_to(self.root).as_posix() if path.is_file() else None

    def catalog(self) -> tuple[list[dict], dict[int, list[dict]]]:
        """Every species (number, name, generation, types) and the designers' models of each, from
        the archive catalogue. Without one: numbers 1 to 386 and no names."""
        path = self.root / "data" / "catalog.json"
        at = stamp(path)
        with self.lock:
            if self._catalog and self._catalog[0] == at:
                return self._catalog[1], self._catalog[2]
        data = self.read_json(path) if at else None
        species: list[dict] = []
        models: dict[int, list[dict]] = {}
        if isinstance(data, dict):
            for row in data.get("species", []):
                if isinstance(row, dict) and isinstance(row.get("dex"), int):
                    species.append({"dex": row["dex"], "name": str(row.get("name") or f"#{row['dex']:03d}"),
                                    "gen": row.get("gen"), "types": row.get("types") or []})  # fmt: skip
            for m in data.get("models", []):
                dex = m.get("dex") if isinstance(m, dict) else None
                for d in dex if isinstance(dex, list) else [dex]:
                    if isinstance(d, int):
                        models.setdefault(d, []).append(self.designer_model(m))
        if not species:
            gens = [(151, 1), (251, 2), (386, 3)]
            species = [{"dex": d, "name": f"#{d:03d}", "gen": next(g for top, g in gens if d <= top), "types": []}
                       for d in range(1, 387)]  # fmt: skip
        species.sort(key=lambda s: s["dex"])
        with self.lock:
            self._catalog = (at, species, models)
        return species, models

    def designer_model(self, m: dict) -> dict:
        """One catalogue entry, as the pages show it."""
        packs = self.root / "archive" / "packs"
        image = self.root / "archive" / "images" / str(m.get("image") or "-")
        downloads = [d for d in m.get("downloads") or [] if isinstance(d, dict) and d.get("file")]
        return {
            "title": m.get("title"),
            "kind": m.get("kind"),
            "difficulty": m.get("difficulty") or [],
            "designers": m.get("designers") or [],
            "pages": m.get("pages"),
            "pieces": m.get("pieces"),
            "date": m.get("date"),
            "url": m.get("url"),
            "notes": m.get("notes"),
            "image": self.url(image),
            "packs": [d.get("label") or Path(d["file"]).name for d in downloads],
            "on_disk": any((packs / d["file"]).is_file() for d in downloads),
        }

    # ---- our nets

    def game_net(self, folder: Path) -> dict | None:
        """The headline numbers of a net made from a game's model, if this folder holds one."""
        data = self.read_json(folder / "compare.json")
        if not isinstance(data, dict) or not isinstance(data.get("metrics"), dict):
            return None
        m = data["metrics"]
        game = str(data.get("game") or "the ROM")
        at = stamp(folder / "compare.json")
        letter = self.files(folder / "letter")
        return {
            "source": "xd" if folder.name == "xd" or "XD" in game else "stadium",
            "game": game,
            "folder": folder.relative_to(self.root).as_posix(),
            "sub": folder.name,
            "archive": data.get("archive") if isinstance(data.get("archive"), str) else None,
            "letter": bool(letter.get("pdf")),
            "names_waiting": self.names_waiting(folder),
            "triangles": number(data.get("triangles")),
            "pieces": number(m.get("pieces")),
            "pages": number(data.get("pages")),
            "gap_mm": number(m.get("closure gap mm (simulated assembly)")),
            "largest_plug": number(m.get("build: largest plug (edges)")),
            "loose_strip_pct": number(m.get("cuts with a loose strip %")),
            "pose": data.get("pose"),
            "shiny": (folder / NET_FILES["shiny"]).is_file(),
            "pdf": (folder / NET_FILES["pdf"]).is_file(),
            "updated": at[0] / 1e9 if at else None,
        }

    def nets(self, dex: int) -> dict[str, dict]:
        """Our nets of a species, by where the model came from: stadium, xd, artwork."""
        folder = self.batch / f"{dex:03d}"
        found: dict[str, dict] = {}
        try:
            subs = sorted(p for p in folder.iterdir() if p.is_dir())
        except OSError:
            return found
        for sub in subs:
            net = self.game_net(sub)
            if net and (
                net["source"] not in found or (net["updated"] or 0) > (found[net["source"]]["updated"] or 0)
            ):
                found[net["source"]] = net
        top = self.read_json(folder / "compare.json")
        if isinstance(top, dict):
            at = stamp(folder / "compare.json")
            ours = top.get("ours") if isinstance(top.get("ours"), dict) else {}
            found["artwork"] = {
                "source": "artwork",
                "game": "Generated from the artwork",
                "folder": (folder / "ours").relative_to(self.root).as_posix(),
                "failed": top.get("failed"),
                "pieces": number(ours.get("pieces")),
                "pages": number(top.get("pages")),
                "gap_mm": number(ours.get("closure gap mm (simulated assembly)")),
                "largest_plug": number(ours.get("build: largest plug (edges)")),
                "loose_strip_pct": number(ours.get("cuts with a loose strip %")),
                "pdf": (folder / "ours" / NET_FILES["pdf"]).is_file(),
                "updated": at[0] / 1e9 if at else None,
            }
        return found

    def sprite(self, dex: int) -> str | None:
        return self.url(self.root / "site" / "sprites" / f"{dex}.png")

    # ---- what the games hold

    def xd_table(self) -> dict[int, str] | None:
        """National Pokédex number -> the XD archive of that species (out/batch/xd/dex.json, which
        batch_generate.py writes the first time it reads the disc), or None while that is unread."""
        data = self.read_json(self.batch / "xd" / "dex.json")
        if not isinstance(data, dict):
            return None
        return {
            int(k): v.removesuffix(".fsys") for k, v in data.items() if k.isdigit() and isinstance(v, str)
        }

    def available(self, dex: int, table: dict[int, str] | None) -> dict:
        """Whether each game holds a model of the species. For XD: None while nobody has read the disc."""
        return {
            "stadium": 1 <= dex <= STADIUM_LAST,
            "xd": None if table is None else dex in table,
            "xd_archive": table.get(dex) if table else None,
        }

    def xd_models(self) -> tuple[dict[int, dict], list[dict]]:
        """Models read from the XD disc for their idle animation only (batch_generate.py idle): by
        species, and those whose species is not known."""
        table = self.xd_table() or {}
        by_archive = {name: dex for dex, name in table.items()}
        known: dict[int, dict] = {}
        loose = []
        for path in sorted(self.batch.glob("xd/*/model.json")):
            m = self.read_json(path)
            if not isinstance(m, dict):
                continue
            label = path.parent.name
            archive = str(m.get("archive") or label).removesuffix(".fsys")
            dex = m.get("dex") if isinstance(m.get("dex"), int) else by_archive.get(archive)
            if dex is None and label.isdigit():
                dex = int(label)
            row = {
                "label": label,
                "archive": archive,
                "dex": dex,
                "triangles": number(m.get("triangles")),
                "frames": number(m.get("frames")),
                "sheet": self.url(path.parent / "sheet.png"),
                "idle": self.url(path.parent / "idle.webp"),
                "poses_page": self.url(self.root / "out" / "poses_xd" / f"{archive}_poses.html"),
            }
            if dex is None or dex in known:
                loose.append(row)
            else:
                known[dex] = row
        return known, loose

    def coverage(self) -> dict:
        species, models = self.catalog()
        rows = []
        made = set()
        with contextlib.suppress(OSError):
            made = {int(p.name) for p in self.batch.iterdir() if p.name.isdigit() and p.is_dir()}
        totals = dict.fromkeys(
            ("species", "designer", "designer_standard", "stadium", "xd", "artwork", "ours", "ours_and_designer",
             "ours_without_designer", "neither", "stadium_available", "xd_available", "buildable"), 0)  # fmt: skip
        table = self.xd_table()
        idle, loose = self.xd_models()
        for s in species:
            d = s["dex"]
            theirs = models.get(d, [])
            nets = self.nets(d) if d in made else {}
            can = self.available(d, table)
            designer = None
            if theirs:
                standard = any(m["kind"] == "standard" for m in theirs)
                designer = {"kind": "standard" if standard else "other", "models": len(theirs),
                            "on_disk": any(m["on_disk"] for m in theirs)}  # fmt: skip
            ours = any(k in nets for k in ("stadium", "xd"))
            totals["species"] += 1
            totals["designer"] += bool(theirs)
            totals["designer_standard"] += bool(designer and designer["kind"] == "standard")
            for k in ("stadium", "xd"):
                totals[k] += k in nets
            totals["artwork"] += "artwork" in nets and not nets["artwork"].get("failed")
            totals["ours"] += ours
            totals["ours_and_designer"] += ours and bool(theirs)
            totals["ours_without_designer"] += ours and not theirs
            totals["neither"] += not ours and not theirs
            totals["stadium_available"] += can["stadium"]
            totals["xd_available"] += bool(can["xd"])
            totals["buildable"] += not ours and bool(can["stadium"] or can["xd"])
            rows.append({**s, "sprite": self.sprite(d), "designer": designer, "nets": nets, "available": can,
                         "xd_idle": bool(d in idle and idle[d]["idle"])})  # fmt: skip
        return {
            "root": self.root.name,
            "totals": totals,
            "species": rows,
            "xd_known": table is not None,
            "xd_models": loose,
            "report": self.url(self.batch / "report.html"),
        }

    def files(self, folder: Path) -> dict[str, str]:
        found = {role: self.url(folder / name) for role, name in NET_FILES.items()}
        return {role: url for role, url in found.items() if url}

    # ---- the names of a model's parts

    def names_built(self, folder: Path) -> dict[str, str] | None:
        """The typed names the net in a folder was made with, or None when that is not known.
        parts.built.json where it is newer than the net: a build started here writes what it read
        (names saved while it ran are newer than that and older than the net), and save_parts()
        keeps what it replaces. Without one, parts.json itself while it is older than the net."""
        made = stamp(folder / "compare.json")
        if made is None:
            return None
        kept = stamp(folder / BUILT)
        if kept and kept[0] > made[0]:
            return typed_names(self.read_json(folder / BUILT))
        typed = stamp(folder / TYPED)
        if typed is None or typed[0] <= made[0]:
            return typed_names(self.read_json(folder / TYPED)) or {} if typed else {}
        return None

    def names_waiting(self, folder: Path) -> bool:
        """Whether names typed for a net differ from the ones on its sheets: by what the files
        say, not by which is newer, so saving the same names again changes nothing."""
        built = self.names_built(folder)
        return built is None or built != (typed_names(self.read_json(folder / TYPED)) or {})

    def part_keys(self, folder: Path) -> tuple[list[str], int] | None:
        """(the automatic names of a net's parts, how many parts are numbered), which are the keys
        parts.json may use; None when the net does not say (then nothing can be checked here)."""
        data = self.read_json(folder / "compare.json")
        joined = data.get("joined") if isinstance(data, dict) else None
        joined = joined if isinstance(joined, dict) else {}
        for key in ("part names", "body parts"):  # every part in its numbered order; the parts in use
            names = joined.get(key)
            if isinstance(names, list) and names and all(isinstance(n, str) for n in names):
                return list(dict.fromkeys(names)), len(names)
        unfold = self.read_json(folder / "model_unfold.json")
        on_pieces = unfold.get("piece_part") if isinstance(unfold, dict) else None
        names = [n for n in on_pieces if isinstance(n, str)] if isinstance(on_pieces, list) else []
        saved = self.read_json(folder / TYPED)  # an older net: the names on its pieces, and what was typed
        names = list(dict.fromkeys(names + [str(k) for k in (saved if isinstance(saved, dict) else {})]))
        return (names, len(names)) if names else None

    def parts(self, folder: Path, joined: dict | None) -> dict | None:
        """The parts of the model a net was made from, with the names typed for them by hand
        (folder/parts.json, which join_parts.apply_part_names reads at the next build)."""
        unfold = self.read_json(folder / "model_unfold.json")
        unfold = unfold if isinstance(unfold, dict) else {}
        on_pieces = [str(n) for n in unfold.get("piece_part") or [] if isinstance(n, str)]
        automatic = (joined or {}).get("body parts")
        automatic = [n for n in automatic if isinstance(n, str)] if isinstance(automatic, list) else []
        saved = self.read_json(folder / TYPED)
        typed = {str(k): str(v) for k, v in saved.items()} if isinstance(saved, dict) else {}
        if not on_pieces and not automatic and not typed:
            return None
        count = Counter(n.lower() for n in on_pieces)
        marks = [m for m in unfold.get("goes_here") or [] if isinstance(m, dict)]
        marked = Counter(str(m.get("part", "")).lower() for m in marks)
        by_key = {k.lower(): v for k, v in typed.items()}
        built = self.names_built(folder)
        if automatic:
            names = list(automatic)
        else:  # an older net does not say what its parts were called before the typed names went on
            new_names = {v.lower() for v in typed.values()}
            names = [n for n in dict.fromkeys(on_pieces) if n.lower() not in new_names]
        known = {n.lower() for n in automatic + on_pieces}
        names += [k for k in typed if k.lower() not in {n.lower() for n in names}]
        rows = []
        for name in names:
            new = by_key.get(name.lower(), "")
            if built is not None:  # what this net calls the part
                on_model = built.get(name.lower()) or name
            else:  # not known what it was made with: by whether a piece still carries the automatic name
                on_model = new if new and not count[name.lower()] else name
            shown = on_model.lower()
            rows.append({"key": name, "typed": new, "on_model": on_model, "pieces": count[shown],
                         "marks": marked[shown], "known": name.isdigit() or name.lower() in known})  # fmt: skip
        return {"rows": rows, "saved": saved is not None, "marks": len(marks)}

    def species(self, dex: int) -> dict | None:
        """Everything the species page shows."""
        every, models = self.catalog()
        at = next((i for i, s in enumerate(every) if s["dex"] == dex), None)
        if at is None:
            return None
        folder = self.batch / f"{dex:03d}"
        nets = []
        for source, net in self.nets(dex).items():
            where = self.root / net["folder"]
            if source == "artwork":
                top = self.read_json(folder / "compare.json") or {}
                data = {"metrics": top.get("ours"), "designer": top.get("designer"),
                        "designer_model": top.get("designer_model")}  # fmt: skip
                net = {**net, "painted_from": top.get("painted_from_%"), "note": top.get("note"),
                       "colour_distance": top.get("colour distance to the artwork"),
                       "pictures": [u for u in (self.url(folder / n) for n in ("artwork.png", "model_pose.png", "sheet.png")) if u]}  # fmt: skip
            else:
                data = self.read_json(where / "compare.json") or {}
            joined = data.get("joined") if isinstance(data.get("joined"), dict) else None
            archive = re.search(r"\((pkx_\w+)\)", str(net["game"]))
            poses = (self.root / "out" / "poses_xd" / f"{archive.group(1)}_poses.html" if archive
                     else self.root / "out" / "poses" / f"{dex:03d}_poses.html")  # fmt: skip
            letter = data.get("letter")
            letter = letter if isinstance(letter, dict) else {}
            nets.append({
                **net,
                "files": self.files(where),
                "letter_files": self.files(where / "letter") if source != "artwork" else {},
                "letter_pages": number(letter.get("pages")),
                "parts": self.parts(where, joined) if source != "artwork" else None,
                "poses_page": self.url(poses) if source != "artwork" else None,
                "metrics": measures(data.get("metrics")),
                "designer_metrics": measures(data.get("designer")) or None,
                "designer_model": data.get("designer_model") if isinstance(data.get("designer_model"), dict) else None,
                "joined": {k: v for k, v in joined.items() if isinstance(v, (int, float, list))} if joined else None,
            })  # fmt: skip
        order = {"stadium": 0, "xd": 1, "artwork": 2}
        nets.sort(key=lambda n: order.get(n["source"], 9))

        def neighbour(i: int) -> dict | None:
            return {"dex": every[i]["dex"], "name": every[i]["name"]} if 0 <= i < len(every) else None

        return {
            **every[at],
            "sprite": self.sprite(dex),
            "previous": neighbour(at - 1),
            "next": neighbour(at + 1),
            "designer_models": models.get(dex, []),
            "designer_net": self.files(folder / "designer") or None,
            "nets": nets,
            "available": self.available(dex, self.xd_table()),
            "xd_model": self.xd_models()[0].get(dex),
            "keys": KEYS,
        }

    # ---- logs

    def log_files(self) -> dict[str, Path]:
        found: dict[str, Path] = {}
        for pattern in LOG_GLOBS:
            for path in self.root.glob(pattern):
                if path.is_file():
                    found[path.relative_to(self.root / "out").as_posix()] = path
        return found

    def logs(self, most: int = 8) -> list[dict]:
        """The newest logs of long jobs, newest first."""
        rows = []
        now = time.time()
        for name, path in self.log_files().items():
            at = stamp(path)
            if at:
                rows.append({"name": name, "size": at[1], "modified": at[0] / 1e9,
                             "running": now - at[0] / 1e9 < RUNNING_S})  # fmt: skip
        rows.sort(key=lambda r: r["modified"], reverse=True)
        return rows[:most]

    def log_read(self, name: str, start: int | None) -> dict | None:
        """A log's text from byte `start` on (None: its last lines). `offset` in the answer is
        where to ask from next; `reset` says the text does not carry on from what was sent before."""
        path = self.log_files().get(name)
        at = stamp(path) if path else None
        if path is None or at is None:
            return None
        size = at[1]
        reset = start is None or start < 0 or start > size
        begin = max(0, size - LOG_TAIL) if reset or start is None else start
        try:
            with path.open("rb") as f:
                f.seek(begin)
                data = f.read(LOG_CHUNK)
        except OSError:
            return None
        if reset and begin > 0:  # start at a whole line
            cut = data.find(b"\n")
            skip = cut + 1 if cut >= 0 else 0
            begin, data = begin + skip, data[skip:]
        if time.time() - at[0] / 1e9 < 2:  # still being written: hold back a line that is not finished
            data = data[: max(data.rfind(b"\n"), data.rfind(b"\r")) + 1]
        return {"name": name, "size": size, "offset": begin + len(data), "reset": reset,
                "text": data.decode("utf-8", "replace")}  # fmt: skip


class Refused(Exception):
    """A request that will not be done, with the status and the sentence to answer with."""

    def __init__(self, status: HTTPStatus, why: str):
        super().__init__(why)
        self.status = status
        self.why = why


def whole(value, least: int, most: int) -> int | None:
    """value if it is a whole number in range (true and false are not numbers here)."""
    if isinstance(value, bool) or not isinstance(value, int) or not least <= value <= most:
        return None
    return value


def plain_name(text) -> str | None:
    """A part's name as it may be saved: short, letters, digits, spaces and - ' ( ) only, starting
    with a letter or digit. Runs of spaces become one."""
    if not isinstance(text, str) or not text.isprintable():  # no line ends or other control characters
        return None
    name = " ".join(text.split())
    if not 0 < len(name) <= NAME_MOST or not name[0].isalnum():
        return None
    return name if all(c.isalnum() or c in " -'()" for c in name) else None


def save_parts(site: Site, dex, game, names) -> dict:
    """write_parts(), not while a finished build's folder is taking the net's place (the names
    are carried across then, and a save in the middle of that would be lost)."""
    with site.names_lock:
        return write_parts(site, dex, game, names)


def write_parts(site: Site, dex, game, names) -> dict:
    """Writes out/batch/<dex>/<rom|xd>/parts.json in the form join_parts.apply_part_names reads:
    one object, a part's automatic name (or its number) -> the name it should have. An entry with
    an empty name is left out. The folder must be there already: names are for a net that exists.
    A key that is no part of the model is refused here, with the parts there are, and not at the
    next build. The same names as are saved already are not written again; before others replace
    them, the names the net was made with are kept beside it (parts.built.json), so that the page
    can tell names that wait for a build from names that are on the sheets."""
    number_ = whole(dex, 1, 9999)
    if number_ is None or not isinstance(game, str) or game not in GAMES:
        raise Refused(HTTPStatus.BAD_REQUEST, "give dex (a whole number) and game (stadium or xd)")
    if not isinstance(names, dict) or len(names) > 80:
        raise Refused(HTTPStatus.BAD_REQUEST, "names must be one object of at most 80 entries")
    out: dict[str, str] = {}
    for key, value in names.items():
        k = plain_name(key)
        if k is None:
            raise Refused(HTTPStatus.BAD_REQUEST, f"{str(key)[:60]!r} is not a part's name or number")
        if isinstance(value, str) and not value.strip():
            continue
        v = plain_name(value)
        if v is None:
            raise Refused(
                HTTPStatus.BAD_REQUEST,
                f"the name for {k!r} must be 1 to {NAME_MOST} letters, digits, spaces or - ' ( )",
            )
        if k.lower() in {x.lower() for x in out}:
            raise Refused(HTTPStatus.BAD_REQUEST, f"{k!r} is given twice")
        if k != v:
            out[k] = v
    folder = site.batch / f"{number_:03d}" / GAMES[game]
    if not folder.is_dir() or folder.resolve() != site.batch.resolve() / f"{number_:03d}" / GAMES[game]:
        raise Refused(HTTPStatus.NOT_FOUND, f"there is no {GAME_NAMES[game]} net of number {number_} to name")
    known = site.part_keys(folder)
    if known is not None:
        names_, numbered = known
        lower = {n.lower() for n in names_}
        for k in out:
            if k.lower() not in lower and not (k.isdigit() and int(k) < numbered):
                raise Refused(
                    HTTPStatus.BAD_REQUEST,
                    f"no part of this model is called {k!r}. Its parts are: {', '.join(names_)}"
                    f" (or a part's number, 0 to {numbered - 1}).",
                )
    target = folder / TYPED
    for path in (target, folder / BUILT):
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise Refused(HTTPStatus.CONFLICT, f"{path.name} there is not a plain file")
    file = target.relative_to(site.root).as_posix()
    now = site.read_json(target)
    if out == (now if isinstance(now, dict) else {}) and (now is not None or not target.exists()):
        return {"saved": out, "file": file, "unchanged": True}  # nothing to write: the file keeps its time

    def write(path: Path, value: dict):
        temporary = folder / f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            temporary.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", "utf-8")
            os.replace(temporary, path)
        except OSError as e:
            with contextlib.suppress(OSError):
                temporary.unlink()
            raise Refused(HTTPStatus.INTERNAL_SERVER_ERROR, f"could not write {path.name} ({e})") from e

    made, kept, typed = stamp(folder / "compare.json"), stamp(folder / BUILT), stamp(target)
    if made and not (kept and kept[0] > made[0]) and (typed is None or typed[0] <= made[0]):
        # what is being replaced is what the net was made with: remember it
        write(folder / BUILT, now if isinstance(now, dict) else {})
    write(target, out)
    return {"saved": out, "file": file, "unchanged": False}


def find_images(root: Path) -> tuple[Path | None, Path | None]:
    """(a Stadium 2 ROM image, an XD disc image) where this repository's README says to keep them."""
    roms = root / "out" / "roms"
    rom = next((p for p in (roms / "stadium2.z64", roms / "stadium2.n64", roms / "stadium2.v64") if p.is_file()), None)  # fmt: skip
    discs = [p for pattern in ("xd/*.ciso", "xd/*.iso", "xd/*.gcm", "xd*.ciso", "xd*.iso", "xd*.gcm")
             for p in sorted(roms.glob(pattern)) if p.is_file()]  # fmt: skip
    return rom, discs[0] if discs else None


def stop_tree(process: subprocess.Popen):
    """Stops a child of ours and what it started (uv starts Python, which starts Blender)."""
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False)
    else:
        import signal

        with contextlib.suppress(OSError):
            os.killpg(process.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(10)
    if process.poll() is None:
        process.kill()


def tree_files(folder: Path) -> dict[str, Path]:
    """Every file under a folder by its path inside it, the typed names left out."""
    found = {}
    for path in folder.rglob("*"):
        rel = path.relative_to(folder).as_posix()
        if path.is_file() and rel not in NAMES:
            found[rel] = path
    return found


def keep_net(folder: Path, backup: Path):
    """Copies a net (all of its folder but the typed names) to backup, to be put back should the
    build about to write over it not finish. backup/owner, written last, holds this server's
    process number: a copy without it is not whole, and one whose owner still runs is in use."""
    shutil.rmtree(backup, ignore_errors=True)
    (backup / "net").mkdir(parents=True)
    (backup / "where.txt").write_text(folder.as_posix(), "utf-8")
    for rel, path in tree_files(folder).items():
        target = backup / "net" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)  # with its time: the page tells by it what is newer than what
    (backup / "owner").write_text(str(os.getpid()), "utf-8")


def copy_net_over(source: Path, folder: Path, tries: int = 20):
    """Makes the files of folder those of source: what source has not is taken out, the rest
    written with the times it has there. The typed names stay as they are in folder. A file that
    is not let go of yet is tried again for a few seconds."""
    kept = tree_files(source)
    for at in range(tries):
        try:
            for rel, path in tree_files(folder).items():
                if rel not in kept:
                    path.unlink()
            for rel, path in kept.items():
                target = folder / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
            break
        except OSError:
            if at == tries - 1:
                raise
            time.sleep(0.25)
    for path in sorted((p for p in folder.rglob("*") if p.is_dir()), reverse=True):
        with contextlib.suppress(OSError):
            path.rmdir()  # a folder nothing is left in


def put_net_back(folder: Path, backup: Path, tries: int = 20):
    """Makes folder what keep_net() copied, and drops the copy."""
    copy_net_over(backup / "net", folder, tries)
    shutil.rmtree(backup, ignore_errors=True)


def rename(source: Path, target: Path):
    """os.rename, by a name of its own so that the tests can make it fail."""
    os.rename(source, target)


def rename_patiently(source: Path, target: Path, tries: int):
    for at in range(tries):
        try:
            return rename(source, target)
        except OSError:
            if at == tries - 1:
                raise
            time.sleep(0.25)


def swap_net(new: Path, folder: Path, aside: Path, tries: int | None = None):
    """Puts the folder new in folder's place: folder is renamed to aside, new renamed in. Both
    are on one disc, so each is one step and a page never sees half of either. Windows will not
    rename a folder while a file in it is open (a PDF being sent, say), so each is tried a few
    times; OSError when it still cannot be done, with folder as it was."""
    tries = tries or SWAP_TRIES
    folder.parent.mkdir(parents=True, exist_ok=True)
    was_there = folder.exists()
    if was_there:
        aside.parent.mkdir(parents=True, exist_ok=True)
        rename_patiently(folder, aside, tries)
    try:
        rename_patiently(new, folder, tries)
    except OSError:
        if was_there:
            with contextlib.suppress(OSError):
                rename_patiently(aside, folder, tries)
        raise


def remove_tree(folder: Path, tries: int = 20) -> bool:
    """Removes a folder and all in it; a file a stopped process has not let go of yet is tried
    again for a few seconds. Whether it is gone."""
    for _ in range(tries):
        shutil.rmtree(folder, ignore_errors=True)
        if not folder.exists():
            return True
        time.sleep(0.25)
    return False


def write_built(folder: Path, names: dict):
    """Writes parts.built.json, the typed names the net in folder was made with, newer than the net."""
    path = folder / BUILT
    path.write_text(json.dumps(names, indent=1, ensure_ascii=False) + "\n", "utf-8")
    made, at = stamp(folder / "compare.json"), stamp(path)
    if made and at and at[0] <= made[0]:  # a clock too coarse to tell them apart
        os.utime(path, ns=(made[0] + 1_000_000, made[0] + 1_000_000))


def clean_left_over_builds(root: Path, own_pid: int | None = None) -> list[str]:
    """Removes the folders builds were writing to when their server was killed. One whose server
    still runs (another one over the same folder) is left alone. A server killed in the instant
    between the two renames of swap_net() left the old net inside its build's folder and nothing
    in its place: that net is moved back first. Returns the nets moved back."""
    done = []
    try:
        builds = sorted(p for p in (root / BUILD).iterdir() if p.is_dir())
    except OSError:
        return done
    for build in builds:
        m = re.fullmatch(r"(\d+)_\d+", build.name)
        if not m or (int(m.group(1)) != (own_pid or os.getpid()) and alive(int(m.group(1)))):
            continue
        for aside in sorted(build.glob("old/*/*")):
            folder = root / "out" / "batch" / aside.parent.name / aside.name
            if (
                aside.is_dir()
                and re.fullmatch(r"\d{3,4}", aside.parent.name)
                and aside.name in GAMES.values()
                and not folder.exists()
            ):
                with contextlib.suppress(OSError):
                    folder.parent.mkdir(parents=True, exist_ok=True)
                    rename(aside, folder)
                    done.append(folder.relative_to(root).as_posix())
        remove_tree(build, tries=2)
    with contextlib.suppress(OSError):
        (root / BUILD).rmdir()
    return done


def put_back_left_over(root: Path, own_pid: int | None = None) -> list[str]:
    """Nets a server that was killed in the middle of a build left half written are put back
    from the copies it made. A copy whose server still runs (another one over the same folder)
    is left alone. Returns the folders put back."""
    done = []
    base = root / BACKUP
    try:
        backups = sorted(p for p in base.iterdir() if p.is_dir())
    except OSError:
        return done
    for backup in backups:
        m = re.fullmatch(r"(\d{3,4})_(rom|xd)", backup.name)
        try:
            owner = int((backup / "owner").read_text("utf-8"))
        except (OSError, ValueError):
            owner = None
        if not m or (owner is not None and owner != (own_pid or os.getpid()) and alive(owner)):
            continue
        folder = root / "out" / "batch" / m.group(1) / m.group(2)
        if owner is None:  # the copy was not finished, so the build had not started: the net is whole
            shutil.rmtree(backup, ignore_errors=True)
            continue
        with contextlib.suppress(OSError):
            put_net_back(folder, backup, tries=2)
            done.append(folder.relative_to(root).as_posix())
    return done


class Builder:
    """Builds nets one at a time by running batch_generate.py as a child process.

    A build writes file by file and compare.json last. So that the page never shows half of a
    net, and a build that is cancelled or fails leaves the net that is there alone, a build is
    given a folder of its own (job["out"], under out/serve_build) in place of out/batch, and its
    <dex>/<rom|xd> there is put in the net's place once it is whole (install).

    A job is a species number, a game and whether to add Letter pages: nothing else, so nothing a
    page sends is ever part of a command. commands(job, tools) can be replaced (the tests do); the
    first command makes the net under job["out"], the rest run once that net is in place.
    """

    def __init__(self, site: Site, rom: Path | None = None, disc: Path | None = None, blender: str | None = None,
                 commands: Callable[[dict, dict], list[list[str]]] | None = None, guess: bool = True,
                 own_pid: int | None = None):  # fmt: skip
        self.site = site
        found = find_images(site.root) if guess else (None, None)
        self.rom = rom or found[0]
        self.disc = disc or found[1]
        self.blender = blender
        self.commands = commands or self.default_commands
        self.lock = threading.Condition()
        self.jobs: list[dict] = []  # waiting and running, oldest first
        self.done: list[dict] = []  # finished, newest first
        self.process: subprocess.Popen | None = None
        self.ids = itertools.count(1)
        self.closed = False
        self.on_change: Callable[[], None] = lambda: None
        self.pid = own_pid or os.getpid()
        # what a server that was killed in the middle of a build left behind
        self.restored = put_back_left_over(site.root, own_pid) + clean_left_over_builds(site.root, own_pid)
        self.thread = threading.Thread(target=self.work, daemon=True, name="builder")
        self.thread.start()

    # ---- what is needed

    def tools(self) -> dict:
        blender = None
        if self.blender:
            blender = self.blender if Path(self.blender).is_file() else shutil.which(self.blender)
        return {
            "rom": self.rom if self.rom and self.rom.is_file() else None,
            "disc": self.disc if self.disc and self.disc.is_file() else None,
            "blender": blender,
        }

    def ready(self) -> dict[str, dict]:
        """For each game, whether a build can start, and if not, what to do about it."""
        tools = self.tools()
        out = {}
        for game, option, image, what in (("stadium", "--rom", "rom", "a Pokémon Stadium 2 ROM image"),
                                          ("xd", "--disc", "disc", "a Pokémon XD disc image")):  # fmt: skip
            missing = []
            if tools[image] is None:
                given = self.rom if game == "stadium" else self.disc
                missing.append(f"{option} FILE ({given} is not a file)" if given
                               else f"{option} FILE ({what} of your own; none was found under out/roms)")  # fmt: skip
            if tools["blender"] is None:
                missing.append(f"--blender FILE ({self.blender} was not found)" if self.blender
                               else "--blender FILE (the Blender program; it is not guessed)")  # fmt: skip
            out[game] = {"ok": not missing,
                         "why": "" if not missing else "Start serve.py again with " + " and ".join(missing) + "."}  # fmt: skip
        return out

    def default_commands(self, job: dict, tools: dict) -> list[list[str]]:
        """The net, written under job["out"], then (the net in its place) the written report. The
        same interpreter this server runs in (uv's); a process for each, so one species' build
        cannot run into what another left behind. Should one die inside compiled code (numpy,
        Pillow), faulthandler writes where to the log."""
        script = str(Path(__file__).resolve().parent / "batch_generate.py")
        base = [sys.executable, "-I", "-X", "faulthandler", script]
        image = ["--rom", str(tools["rom"])] if job["game"] == "stadium" else ["--disc", str(tools["disc"])]
        rom = [*base, "rom", str(self.site.root), "--dex", str(job["dex"]), *image, "--blender", str(tools["blender"]),
               "--out", str(job["out"])]  # fmt: skip
        return [rom + (["--letter"] if job["letter"] else []), [*base, "report", str(self.site.root)]]

    # ---- asking

    def start(self, dex, game, letter=False) -> dict:
        """Puts a build in the queue. Raises Refused when it cannot be one."""
        species, _ = self.site.catalog()
        row = next((s for s in species if s["dex"] == dex), None) if whole(dex, 1, 9999) else None
        if row is None:
            raise Refused(HTTPStatus.BAD_REQUEST, "dex must be the number of a species here")
        if not isinstance(game, str) or game not in GAMES:
            raise Refused(HTTPStatus.BAD_REQUEST, "game must be stadium or xd")
        if not isinstance(letter, bool):
            raise Refused(HTTPStatus.BAD_REQUEST, "letter must be true or false")
        can = self.site.available(dex, self.site.xd_table())
        if can[game] is False:
            raise Refused(HTTPStatus.CONFLICT, f"{GAME_NAMES[game]} has no model of {row['name']}")
        ready = self.ready()[game]
        if not ready["ok"]:
            raise Refused(HTTPStatus.CONFLICT, ready["why"])
        with self.lock:
            if self.closed:
                raise Refused(HTTPStatus.SERVICE_UNAVAILABLE, "the server is stopping")
            if any(j["dex"] == dex and j["game"] == game for j in self.jobs):
                raise Refused(
                    HTTPStatus.CONFLICT, f"{row['name']} from {GAME_NAMES[game]} is in the queue already"
                )
            if len(self.jobs) >= QUEUE_MOST:
                raise Refused(HTTPStatus.CONFLICT, f"{QUEUE_MOST} builds are waiting already")
            number_ = next(self.ids)
            job = {"id": number_, "dex": dex, "name": row["name"], "game": game, "letter": letter,
                   "state": "waiting", "step": "", "queued": time.time(), "started": None, "ended": None,
                   "log": f"research/build_{dex:03d}_{game}.log", "note": "", "cancel": False,
                   "out": str(self.site.root / BUILD / f"{self.pid}_{number_}")}  # fmt: skip
            self.jobs.append(job)
            self.lock.notify_all()
        self.on_change()
        return self.public(job)

    def cancel(self, job_id) -> dict:
        """Takes a waiting build out of the queue, or stops the running one."""
        with self.lock:
            job = next((j for j in self.jobs if j["id"] == job_id), None)
            if job is None:
                raise Refused(HTTPStatus.NOT_FOUND, "no build with that number is waiting or running")
            job["cancel"] = True
            if job["state"] == "waiting":
                self.jobs.remove(job)
                self.finish(job, "cancelled", "taken out of the queue")
            process = self.process if job["state"] == "running" else None
        if process is not None:
            stop_tree(process)
        self.on_change()
        return self.public(job)

    def public(self, job: dict) -> dict:
        return {k: v for k, v in job.items() if k not in ("cancel", "out", "names", "installed")}

    def state(self) -> dict:
        with self.lock:
            jobs = [self.public(j) for j in self.jobs]
            done = [self.public(j) for j in self.done]
        for j in jobs:
            if j["state"] == "running":
                j["last"] = self.last_line(j["log"])
        return {"ready": self.ready(), "jobs": jobs, "done": done}

    def last_line(self, log: str) -> str:
        """What the build last printed, for the progress line."""
        try:
            with (self.site.root / "out" / log).open("rb") as f:
                f.seek(max(0, f.seek(0, os.SEEK_END) - 2048))
                tail = f.read().decode("utf-8", "replace")
        except OSError:
            return ""
        lines = [line.rsplit("\r", 1)[-1].strip() for line in tail.replace("\r\n", "\n").split("\n")]
        return next((line[:200] for line in reversed(lines) if line), "")

    # ---- doing

    def finish(self, job: dict, state: str, note: str = ""):
        job.update(state=state, note=note, ended=time.time(), step="")
        self.done.insert(0, job)
        del self.done[12:]

    def work(self):
        while True:
            with self.lock:
                while not self.closed and not any(j["state"] == "waiting" for j in self.jobs):
                    self.lock.wait()
                if self.closed:
                    return
                job = next(j for j in self.jobs if j["state"] == "waiting")
                job.update(state="running", started=time.time())
            self.on_change()
            try:
                state, note = self.run(job)
            except Exception as e:  # noqa: BLE001 (whatever went wrong, the queue must go on)
                state, note = "failed", f"{type(e).__name__}: {e}"
            with self.lock:
                self.process = None
                self.jobs.remove(job)
                self.finish(job, state, note)
            self.on_change()

    def run(self, job: dict) -> tuple[str, str]:
        """A build from start to end: a folder of its own to write to, with the typed names as
        they are now for it to read; the commands; and the folder removed again, whatever happened."""
        sub = f"{job['dex']:03d}/{GAMES[job['game']]}"
        folder = self.site.batch / sub
        temp = Path(job["out"])
        path = self.site.root / "out" / job["log"]
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            remove_tree(temp, tries=2)
            (temp / sub).mkdir(parents=True)
            with self.site.names_lock:  # the names this build will read: it reads them from its own folder
                typed = self.site.read_json(folder / TYPED)
                if (folder / TYPED).is_file():
                    shutil.copy2(folder / TYPED, temp / sub / TYPED)
            job["names"] = typed if isinstance(typed, dict) else {}
        except OSError as e:
            remove_tree(temp, tries=2)
            path.write_text(f"could not make a folder to build in ({e})\n", "utf-8")
            return "failed", f"could not make a folder to build in: {e}"
        try:
            state, note = self.make(job, path)
        finally:
            said = (
                ""
                if remove_tree(temp)
                else f"{temp.relative_to(self.site.root).as_posix()} could not be removed"
            )
            with contextlib.suppress(OSError):
                temp.parent.rmdir()  # nothing is kept once nothing is being built
        if state != "done":
            if job.get("installed"):
                kept = "the new net is in place all the same"
            else:
                kept = "the net that was there was not touched" if (folder / "compare.json").is_file() else ""
            said = "; ".join(s for s in (kept, said) if s)
        if said:
            with contextlib.suppress(OSError), path.open("ab") as log:
                log.write(f"[{time.strftime('%H:%M:%S')}] {said}\n".encode())
            note = f"{note}; {said}"
        return state, note

    def install(self, job: dict, say: Callable[[str], None]) -> str:
        """Puts the net a build finished in its own folder in the place of the one on the page:
        by two renames, or, when Windows will not rename (a file of the old net is open), by
        copying over it with the old net kept aside until that is done. The names typed for the
        parts stay as they are now, and the names this build read become parts.built.json.
        Returns what went wrong ("" when nothing did; the net on the page is then the new one)."""
        sub = f"{job['dex']:03d}/{GAMES[job['game']]}"
        folder, temp = self.site.batch / sub, Path(job["out"])
        new, aside = temp / sub, temp / "old" / sub
        backup = self.site.root / BACKUP / sub.replace("/", "_")
        if not (new / "compare.json").is_file():
            return "the build ended without a net (it wrote no compare.json)"
        with self.site.names_lock:
            try:
                (new / TYPED).unlink(missing_ok=True)
                if (folder / TYPED).is_file():
                    shutil.copy2(folder / TYPED, new / TYPED)
                write_built(new, job.get("names") or {})
            except OSError as e:
                return f"could not write the part names beside the new net ({e})"
            try:
                swap_net(new, folder, aside)
            except OSError as e:
                say(f"the new net could not be renamed into place ({e}): a file of the net there is probably "
                    "open. Copying the new files over it instead; the net there is kept in "
                    f"{backup.relative_to(self.site.root).as_posix()} until that is done")  # fmt: skip
                had_net = False
                try:
                    if not folder.exists() and aside.is_dir():  # renamed aside, and would not go back
                        shutil.copytree(aside, folder)
                    had_net = folder.is_dir()
                    if had_net:
                        keep_net(folder, backup)
                    copy_net_over(new, folder)
                    write_built(folder, job.get("names") or {})
                except OSError as e2:
                    try:
                        if had_net and (backup / "owner").is_file():
                            put_net_back(folder, backup)
                            return f"the new net could not be copied into place ({e2}); the net that was there is back as it was"
                        if not had_net:
                            shutil.rmtree(folder, ignore_errors=True)
                    except OSError as e3:
                        return (f"THE NET COULD NOT BE PUT BACK ({e3}); it is in "
                                f"{backup.relative_to(self.site.root).as_posix()}/net")  # fmt: skip
                    finally:
                        with contextlib.suppress(OSError):
                            backup.parent.rmdir()  # only when nothing is left in it
                    return f"the new net could not be copied into place ({e2})"
                shutil.rmtree(backup, ignore_errors=True)
                with contextlib.suppress(OSError):
                    backup.parent.rmdir()
                say("the new net is in place (copied)")
            else:
                say("the new net is in place")
        job["installed"] = True
        # the designer's net, made beside ours the first time a species with one is built
        theirs = temp / f"{job['dex']:03d}" / "designer"
        target = folder.parent / "designer"
        if (theirs / "model_viewer.html").is_file() and not (target / "model_viewer.html").is_file():
            try:
                shutil.rmtree(target, ignore_errors=True)
                shutil.copytree(theirs, target)
            except OSError as e:
                say(f"the designer's net could not be put beside it ({e})")
        return ""

    def make(self, job: dict, path: Path) -> tuple[str, str]:
        """Runs a job's commands, their output into its log; after the first, the net it made is
        put in place (install). (how it ended, a sentence about it)"""
        tools = self.tools()
        commands = self.commands(job, tools)
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        with path.open("wb") as log:

            def say(text: str):
                log.write(f"[{time.strftime('%H:%M:%S')}] {text}\n".encode())
                log.flush()

            say(f"build {job['id']}: {job['name']} (number {job['dex']}) from {GAME_NAMES[job['game']]}"
                + (", with Letter pages" if job["letter"] else ""))  # fmt: skip
            for at, command in enumerate(commands):
                step = "the net" if at == 0 else "the written report"
                with self.lock:
                    if job["cancel"] or self.closed:
                        say("cancelled")
                        return "cancelled", "stopped before " + step
                    job["step"] = step
                    say(f"{step}, step {at + 1} of {len(commands)}")
                    try:
                        process = subprocess.Popen(  # a list, built here from fixed words and checked numbers
                            command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            cwd=Path(__file__).resolve().parent.parent, env=env,
                            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                            start_new_session=sys.platform != "win32",
                        )  # fmt: skip
                    except OSError as e:
                        say(f"could not start: {e}")
                        return "failed", f"could not start {step}: {e}"
                    self.process = process
                self.on_change()
                code = process.wait()
                if job["cancel"] or self.closed:
                    say("cancelled")
                    return "cancelled", "stopped while making " + step
                if code != 0:
                    # a process Windows stopped for a fault ends with the fault's number (0xC000001D: illegal instruction)
                    how = f"crashed (Windows exception 0x{code & 0xFFFFFFFF:08X})" if code & 0xC0000000 == 0xC0000000 else f"ended with code {code}"  # fmt: skip
                    say(f"failed: {step} {how}")
                    return "failed", f"{step} {how}; the log says why"
                if at == 0:
                    wrong = self.install(job, say)
                    if wrong:
                        say(f"failed: {wrong}")
                        return "failed", wrong
            took = time.time() - (job["started"] or time.time())
            say(f"done in {took:.0f} s")
            return "done", f"took {took:.0f} s"

    def close(self):
        with self.lock:
            self.closed = True
            for job in self.jobs:
                job["cancel"] = True
            process = self.process
            self.lock.notify_all()
        if process is not None:
            stop_tree(process)
        if threading.current_thread() is not self.thread:
            self.thread.join(20)  # the folder a stopped build was writing to is being removed


def byte_range(header: str, size: int) -> tuple[int, int] | str | None:
    """The first and last byte a Range header asks for: None when it is not one range of bytes
    (the whole file is sent then, as the standard allows), "none" when it lies outside the file."""
    m = re.fullmatch(r"\s*bytes\s*=\s*(\d{0,18})\s*-\s*(\d{0,18})\s*", header)
    if not m or not (m.group(1) or m.group(2)):
        return None
    if not m.group(1):  # the last so many bytes
        count = int(m.group(2))
        return (max(0, size - count), size - 1) if count and size else "none"
    first = int(m.group(1))
    last = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
    if first >= size:
        return "none"
    return (first, last) if last >= first else None


class Watcher(threading.Thread):
    """Looks at out/batch and the logs once a second and counts up when something changed, so open
    pages can be told. No file is read, only names, sizes and times."""

    def __init__(self, site: Site, every_s: float = 1.0):
        super().__init__(daemon=True, name="watcher")
        self.site = site
        self.every_s = every_s
        self.changed = threading.Condition()
        self.version = 1
        self.logs_version = 1
        self.builds_version = 1
        self.last: dict[str, int] = {}  # folder under out/batch -> the version it last changed at
        self.closed = False
        self._batch = self.scan_batch()
        self._logs = self.scan_logs()

    def scan_batch(self) -> dict[str, int]:
        found: dict[str, int] = {"catalog": hash(stamp(self.site.root / "data" / "catalog.json"))}

        def walk(folder: Path, depth: int) -> list:
            rows = []
            try:
                entries = sorted(folder.iterdir())
            except OSError:
                return rows
            for p in entries:
                if p.is_dir():
                    rows += walk(p, depth - 1) if depth else []
                else:
                    rows.append((p.as_posix(), stamp(p)))
            return rows

        try:
            tops = list(self.site.batch.iterdir())
        except OSError:
            return found
        for p in tops:
            found[p.name] = hash(tuple(walk(p, 2))) if p.is_dir() else hash(stamp(p))
        return found

    def scan_logs(self) -> list:
        return sorted((name, stamp(path)) for name, path in self.site.log_files().items())

    def step(self):
        batch, logs = self.scan_batch(), self.scan_logs()
        names = {k for k in batch.keys() | self._batch.keys() if batch.get(k) != self._batch.get(k)}
        with self.changed:
            if names:
                self.version += 1
                for k in names:
                    self.last[k] = self.version
            grew = logs != self._logs
            if grew:
                self.logs_version += 1
            self._batch, self._logs = batch, logs
            if names or grew:
                self.changed.notify_all()

    def run(self):
        while not self.closed:
            time.sleep(self.every_s)
            with contextlib.suppress(OSError):
                self.step()

    def builds_changed(self):
        with self.changed:
            self.builds_version += 1
            self.changed.notify_all()

    def since(self, version: int) -> list[str]:
        return sorted(k for k, v in self.last.items() if v > version)

    def versions(self) -> tuple[int, int, int]:
        return self.version, self.logs_version, self.builds_version

    def wait(self, seen: tuple[int, int, int], timeout: float) -> tuple[tuple[int, int, int], list[str]]:
        """Blocks until something is newer than the versions given (files, logs, builds), or the
        time is up. (the versions now, the folders under out/batch changed since)"""
        end = time.monotonic() + timeout
        with self.changed:
            while self.versions() == seen and not self.closed:
                left = end - time.monotonic()
                if left <= 0:
                    break
                self.changed.wait(left)
            return self.versions(), self.since(seen[0])


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, address: tuple[str, int], site: Site, watch_every_s: float = 1.0, verbose: bool = False,
                 builder: Builder | None = None):  # fmt: skip
        super().__init__(address, Handler)
        self.site = site
        self.verbose = verbose
        self.watcher = Watcher(site, watch_every_s)
        self.builder = builder or Builder(site)
        self.builder.on_change = self.watcher.builds_changed
        self.watcher.start()

    def server_close(self):
        self.builder.close()  # a build started here does not outlive the server
        self.watcher.closed = True
        with self.watcher.changed:
            self.watcher.changed.notify_all()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    server_version = "poke-papercraft-serve"

    @property
    def app(self) -> Server:
        return cast(Server, self.server)

    def log_message(self, format, *args):  # noqa: A002 (the base class's name)
        if self.app.verbose:
            super().log_message(format, *args)

    def do_GET(self):
        self.answer(body=True)

    def do_HEAD(self):
        self.answer(body=False)

    def do_POST(self):
        with contextlib.suppress(BrokenPipeError, ConnectionError):
            self.post()

    # ---- answers

    def plain(self, status: HTTPStatus, text: str = ""):
        self.data(status, (text or status.phrase).encode(), "text/plain; charset=utf-8")

    def data(self, status: HTTPStatus, data: bytes, kind: str, body: bool = True):
        if status >= 400 and self.command == "POST":
            self.close_connection = True  # whatever was sent with it is not read
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if body and self.command != "HEAD":
            self.wfile.write(data)

    def json(self, value, status: HTTPStatus = HTTPStatus.OK):
        self.data(status, json.dumps(value, allow_nan=False).encode(), "application/json; charset=utf-8")

    def file(self, path: Path | None, body: bool):
        at = stamp(path) if path and path.is_file() else None
        if path is None or at is None:
            return self.plain(HTTPStatus.NOT_FOUND)
        tag = f'"{at[0]:x}-{at[1]:x}"'
        if self.headers.get("If-None-Match") == tag:
            self.send_response(HTTPStatus.NOT_MODIFIED)
            self.send_header("ETag", tag)
            self.end_headers()
            return None
        kind = (
            TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        )
        size = at[1]
        asked = self.headers.get("Range")
        if asked and self.headers.get("If-Range") not in (None, tag):
            asked = None  # the file changed since the first part was fetched: send it whole
        span = byte_range(asked, size) if asked else None
        if span == "none":
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        first, last = span if isinstance(span, tuple) else (0, size - 1)
        try:
            f = path.open("rb")
        except OSError:
            return self.plain(HTTPStatus.NOT_FOUND)
        with f:
            self.send_response(HTTPStatus.PARTIAL_CONTENT if isinstance(span, tuple) else HTTPStatus.OK)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(last - first + 1))
            if isinstance(span, tuple):
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("ETag", tag)
            self.send_header("Last-Modified", formatdate(at[0] / 1e9, usegmt=True))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if body:
                f.seek(first)
                left = last - first + 1
                while left > 0:
                    chunk = f.read(min(left, 256 * 1024))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        return None

    def events(self):
        """Server-sent events: `change` when files under out/batch changed (with the folders that
        did), `logs` when a log grew or appeared."""
        watcher = self.app.watcher
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        seen = watcher.versions()
        self.wfile.write(f"event: hello\ndata: {json.dumps({'version': seen[0]})}\n\n".encode())
        self.wfile.flush()
        while not watcher.closed:
            new, names = watcher.wait(seen, 15)
            out = ""
            if new[0] != seen[0]:
                out += f"event: change\ndata: {json.dumps({'version': new[0], 'changed': names})}\n\n"
            if new[1] != seen[1]:
                out += "event: logs\ndata: {}\n\n"
            if new[2] != seen[2]:
                out += "event: builds\ndata: {}\n\n"
            seen = new
            self.wfile.write((out or ": still here\n\n").encode())
            self.wfile.flush()

    # ---- routes

    def answer(self, body: bool):
        with contextlib.suppress(BrokenPipeError, ConnectionError):
            self.route(body)

    def local(self) -> bool:
        """Whether the request names this machine as its host (not a name pointed here from elsewhere)."""
        host = self.headers.get("Host") or ""
        return re.sub(r":\d{1,5}$", "", host) in HOSTS

    def post(self):
        """The three things a page may ask to be done. The request must come from one of this
        server's own pages: a browser says where a POST comes from (Origin), and lets another
        site send JSON only after asking, which is never granted here."""
        length = self.headers.get("Content-Length") or ""
        size = int(length) if re.fullmatch(r"\d{1,9}", length) else None
        # what was sent is read before any refusal, or the browser sees a broken connection, not the reason
        raw = self.rfile.read(size) if size is not None and size <= 64 * POST_MOST else b""
        if not self.local():
            return self.plain(HTTPStatus.FORBIDDEN, "this server answers to 127.0.0.1 only")
        if self.headers.get("Origin") != f"http://{self.headers.get('Host')}" or self.headers.get(
            "Sec-Fetch-Site", "same-origin"
        ) not in ("same-origin", "none"):
            return self.plain(HTTPStatus.FORBIDDEN, "only this server's own pages may ask for that")
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            return self.plain(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send application/json")
        if not size:
            return self.plain(HTTPStatus.BAD_REQUEST, "send a JSON object and its Content-Length")
        if size > POST_MOST:
            return self.plain(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        try:
            asked = json.loads(raw.decode("utf-8"))
        except ValueError:
            asked = None
        if not isinstance(asked, dict):
            return self.json({"error": "the body must be one JSON object"}, HTTPStatus.BAD_REQUEST)
        builder = self.app.builder
        try:
            path = urlsplit(self.path).path
            if path == "/api/build":
                if set(asked) - {"dex", "game", "letter"}:
                    raise Refused(HTTPStatus.BAD_REQUEST, "a build takes dex, game and letter only")
                return self.json(
                    {"job": builder.start(asked.get("dex"), asked.get("game"), asked.get("letter", False))}
                )
            if path == "/api/build/cancel":
                return self.json({"job": builder.cancel(asked.get("id"))})
            if path == "/api/parts":
                return self.json(
                    save_parts(self.app.site, asked.get("dex"), asked.get("game"), asked.get("names"))
                )
        except Refused as e:
            return self.json({"error": e.why}, e.status)
        return self.plain(HTTPStatus.NOT_FOUND)

    def route(self, body: bool):
        if not self.local():  # a page elsewhere pointing a name at this machine
            return self.plain(HTTPStatus.FORBIDDEN, "this server answers to 127.0.0.1 only")
        url = urlsplit(self.path)
        path = unquote(url.path)
        query = parse_qs(url.query)
        site = self.app.site
        if path == "/" or path == "/jobs" or re.fullmatch(r"/species/\d{1,4}", path):
            return self.file(WEB / "index.html", body)
        if path.startswith("/static/"):
            name = path[len("/static/") :]
            return self.file(WEB / name if re.fullmatch(r"[\w-]+\.(css|js|svg)", name) else None, body)
        if path.startswith("/files/"):
            return self.file(safe_path(site.root, path[len("/files/") :]), body)
        if path == "/api/coverage":
            return self.json({"version": self.app.watcher.version, **site.coverage()})
        if m := re.fullmatch(r"/api/species/(\d{1,4})", path):
            found = site.species(int(m.group(1)))
            if found is None:
                return self.json({"error": "no such species"}, HTTPStatus.NOT_FOUND)
            return self.json({"version": self.app.watcher.version, **found})
        if path == "/api/logs":
            return self.json({"logs": site.logs()})
        if path == "/api/builds":
            return self.json(self.app.builder.state())
        if path == "/api/log":
            start = query.get("from", [""])[0]
            found = site.log_read(
                query.get("name", [""])[0], int(start) if re.fullmatch(r"-?\d{1,15}", start) else None
            )
            return self.json(found) if found else self.json({"error": "no such log"}, HTTPStatus.NOT_FOUND)
        if path == "/api/events":
            return self.events() if body else self.plain(HTTPStatus.OK)
        return self.plain(HTTPStatus.NOT_FOUND)


def make_server(root: Path, port: int = 8765, watch_every_s: float = 1.0, verbose: bool = False,
                rom: Path | None = None, disc: Path | None = None, blender: str | None = None,
                commands: Callable[[dict, dict], list[list[str]]] | None = None, guess: bool = True) -> Server:  # fmt: skip
    """The server, bound to this machine only; port 0 takes any free one (server.server_address).
    rom, disc and blender are what a build started from a page uses (guess: look for the two
    images under root/out/roms when they are not given); commands replaces what a build runs."""
    site = Site(root)
    return Server(
        ("127.0.0.1", port), site, watch_every_s, verbose, Builder(site, rom, disc, blender, commands, guess)
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="this repository's folder")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--verbose", action="store_true", help="print every request")
    ap.add_argument("--rom", type=Path, help="a Pokémon Stadium 2 ROM image you own, for builds started "
                    "from the page (default: out/roms/stadium2.z64 if it is there)")  # fmt: skip
    ap.add_argument("--disc", type=Path, help="a Pokémon XD disc image you own (default: the first "
                    "image under out/roms/xd/ if there is one)")  # fmt: skip
    ap.add_argument("--blender", help="the Blender program, needed to build; not guessed")
    args = ap.parse_args()
    try:
        server = make_server(args.root, args.port, verbose=args.verbose, rom=args.rom, disc=args.disc,
                             blender=args.blender)  # fmt: skip
    except OSError as e:
        raise SystemExit(f"cannot listen on 127.0.0.1:{args.port} ({e}); try another --port") from e
    totals = server.site.coverage()["totals"]
    print(
        f"{totals['species']} species, {totals['designer']} with a designer's model, {totals['ours']} with a net of ours"
    )
    for folder in server.builder.restored:
        print(f"{folder}: a build was cut off there; the net from before it is back")
    for game, ready in server.builder.ready().items():
        print(f"builds from {GAME_NAMES[game]}: {'ready' if ready['ok'] else 'off. ' + ready['why']}")
    print(f"http://127.0.0.1:{server.server_address[1]}/   (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
