"""A small local web page over what is in ROOT: which species have a net, and the nets themselves.

    uv run python -I scripts/serve.py ROOT [--port 8765]

then open http://127.0.0.1:8765/ . It shows

  * coverage: every species with whether the archive has a designer's pack of it and whether a net
    of ours has been made from Pokemon Stadium 2 or Pokemon XD (ROOT/out/batch, written by
    batch_generate.py), with the net's headline numbers;
  * a page per species: the model in 3D, the PDFs, the Pepakura file, the instructions, the idle
    animation, and the designer's net beside ours where there is one;
  * jobs: the newest logs under ROOT/out/research (and ROOT/out/*.log), followed as they grow.

The pages follow the files: a species that finishes while the page is open appears by itself.

It listens on 127.0.0.1 only, answers GET and HEAD only, and reads files only from ROOT/out,
ROOT/archive/images and ROOT/site/sprites. Standard library only; the pages are scripts/web/.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import mimetypes
import re
import shutil
import threading
import time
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


def measures(table) -> dict[str, float | None]:
    return {str(k): number(v) for k, v in table.items()} if isinstance(table, dict) else {}


class Site:
    """What is on disk under root, read on demand; parsed files are kept until they change."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.batch = self.root / "out" / "batch"
        self.lock = threading.Lock()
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
        return {
            "source": "xd" if "XD" in game else "stadium",
            "game": game,
            "folder": folder.relative_to(self.root).as_posix(),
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

    def coverage(self) -> dict:
        species, models = self.catalog()
        rows = []
        made = set()
        with contextlib.suppress(OSError):
            made = {int(p.name) for p in self.batch.iterdir() if p.name.isdigit() and p.is_dir()}
        totals = dict.fromkeys(
            ("species", "designer", "designer_standard", "stadium", "xd", "artwork", "ours", "ours_and_designer",
             "ours_without_designer", "neither"), 0)  # fmt: skip
        for s in species:
            d = s["dex"]
            theirs = models.get(d, [])
            nets = self.nets(d) if d in made else {}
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
            rows.append({**s, "sprite": self.sprite(d), "designer": designer, "nets": nets})
        return {
            "root": self.root.name,
            "totals": totals,
            "species": rows,
            "xd_models": self.xd_models(),
            "report": self.url(self.batch / "report.html"),
        }

    def xd_models(self) -> list[dict]:
        """Models read from the XD disc for their idle animation only (batch_generate.py idle)."""
        out = []
        for path in sorted(self.batch.glob("xd/*/model.json")):
            m = self.read_json(path)
            if not isinstance(m, dict):
                continue
            label = path.parent.name
            out.append({
                "label": label,
                "archive": str(m.get("archive") or label).removesuffix(".fsys"),
                "triangles": number(m.get("triangles")),
                "frames": number(m.get("frames")),
                "sheet": self.url(path.parent / "sheet.png"),
                "idle": self.url(path.parent / "idle.webp"),
                "poses_page": self.url(self.root / "out" / "poses_xd" / f"{label}_poses.html"),
            })  # fmt: skip
        return out

    def files(self, folder: Path) -> dict[str, str]:
        found = {role: self.url(folder / name) for role, name in NET_FILES.items()}
        return {role: url for role, url in found.items() if url}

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
            nets.append({
                **net,
                "files": self.files(where),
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

    def since(self, version: int) -> list[str]:
        return sorted(k for k, v in self.last.items() if v > version)

    def wait(self, version: int, logs_version: int, timeout: float) -> tuple[int, int, list[str]]:
        """Blocks until something is newer than the versions given, or the time is up."""
        end = time.monotonic() + timeout
        with self.changed:
            while self.version == version and self.logs_version == logs_version and not self.closed:
                left = end - time.monotonic()
                if left <= 0:
                    break
                self.changed.wait(left)
            return self.version, self.logs_version, self.since(version)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(
        self, address: tuple[str, int], site: Site, watch_every_s: float = 1.0, verbose: bool = False
    ):
        super().__init__(address, Handler)
        self.site = site
        self.verbose = verbose
        self.watcher = Watcher(site, watch_every_s)
        self.watcher.start()

    def server_close(self):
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

    # ---- answers

    def plain(self, status: HTTPStatus, text: str = ""):
        self.data(status, (text or status.phrase).encode(), "text/plain; charset=utf-8")

    def data(self, status: HTTPStatus, data: bytes, kind: str, body: bool = True):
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
        try:
            f = path.open("rb")
        except OSError:
            return self.plain(HTTPStatus.NOT_FOUND)
        with f:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(at[1]))
            self.send_header("ETag", tag)
            self.send_header("Last-Modified", formatdate(at[0] / 1e9, usegmt=True))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if body:
                shutil.copyfileobj(f, self.wfile)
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
        version, logs_version = watcher.version, watcher.logs_version
        self.wfile.write(f"event: hello\ndata: {json.dumps({'version': version})}\n\n".encode())
        self.wfile.flush()
        while not watcher.closed:
            new, new_logs, names = watcher.wait(version, logs_version, 15)
            out = ""
            if new != version:
                out += f"event: change\ndata: {json.dumps({'version': new, 'changed': names})}\n\n"
            if new_logs != logs_version:
                out += "event: logs\ndata: {}\n\n"
            version, logs_version = new, new_logs
            self.wfile.write((out or ": still here\n\n").encode())
            self.wfile.flush()

    # ---- routes

    def answer(self, body: bool):
        with contextlib.suppress(BrokenPipeError, ConnectionError):
            self.route(body)

    def route(self, body: bool):
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0] if self.headers.get("Host") else ""
        if host not in HOSTS:  # a page elsewhere pointing a name at this machine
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
        if path == "/api/log":
            start = query.get("from", [""])[0]
            found = site.log_read(
                query.get("name", [""])[0], int(start) if re.fullmatch(r"-?\d{1,15}", start) else None
            )
            return self.json(found) if found else self.json({"error": "no such log"}, HTTPStatus.NOT_FOUND)
        if path == "/api/events":
            return self.events() if body else self.plain(HTTPStatus.OK)
        return self.plain(HTTPStatus.NOT_FOUND)


def make_server(root: Path, port: int = 8765, watch_every_s: float = 1.0, verbose: bool = False) -> Server:
    """The server, bound to this machine only; port 0 takes any free one (server.server_address)."""
    return Server(("127.0.0.1", port), Site(root), watch_every_s, verbose)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="this repository's folder")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--verbose", action="store_true", help="print every request")
    args = ap.parse_args()
    try:
        server = make_server(args.root, args.port, verbose=args.verbose)
    except OSError as e:
        raise SystemExit(f"cannot listen on 127.0.0.1:{args.port} ({e}); try another --port") from e
    totals = server.site.coverage()["totals"]
    print(
        f"{totals['species']} species, {totals['designer']} with a designer's model, {totals['ours']} with a net of ours"
    )
    print(f"http://127.0.0.1:{server.server_address[1]}/   (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
