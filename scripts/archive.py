"""Pokemon Papercraft archive builder.

Usage (run from anywhere; ROOT is the project folder):
    python -I scripts/archive.py fetch     ROOT   # blog feed, gen list pages, species data -> data/raw
    python -I scripts/archive.py catalog   ROOT   # parse -> data/catalog.json
    python -I scripts/archive.py download  ROOT   # packs, preview images, sprites -> archive/, site/sprites
    python -I scripts/archive.py status    ROOT   # summary of what is on disk

Everything is resumable: files already on disk are skipped.
Standard library only.
"""

import collections
import concurrent.futures as cf
import csv
import hashlib
import html
import io
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

UA = "Mozilla/5.0 (personal papercraft archive)"
BLOG = "http://www.pokemonpapercraft.net"
LISTS = "http://www.paperpokes.ca"
POKEAPI_CSV = "https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv/"
SPRITE = "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/{}.png"
GEN_PAGES = ["gen1", "gen2", "gen3", "gen4", "gen5", "gen6", "gen7", "gen8", "misc2"]
GEN_END = [151, 251, 386, 493, 649, 721, 809, 905, 1025]
GEN_LABEL = {
    "First": 1,
    "Second": 2,
    "Third": 3,
    "Fourth": 4,
    "Fifth": 5,
    "Sixth": 6,
    "Seventh": 7,
    "Eighth": 8,
}
DIFFICULTY = ["Easy", "Medium", "Hard"]
TYPES = [
    "Normal",
    "Fire",
    "Water",
    "Electric",
    "Grass",
    "Ice",
    "Fighting",
    "Poison",
    "Ground",
    "Flying",
    "Psychic",
    "Bug",
    "Rock",
    "Ghost",
    "Dragon",
    "Dark",
    "Steel",
    "Fairy",
]
DESIGNERS = [
    "Brandon",
    "PMF",
    "POdragon",
    "Luis",
    "Skelekitty",
    "CrafterWong",
    "Lyrin",
    "Paperbuff",
    "Pixel-Kakashi",
    "Olber",
]
PACK_RE = re.compile(r"\.(zip|rar|7z|pdo|pdf)(\?|$)", re.I)


def get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def gen_of(dex):
    for i, end in enumerate(GEN_END):
        if dex <= end:
            return i + 1
    return None


# ---------------------------------------------------------------- fetch


def cmd_fetch(root):
    raw = root / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    start, n = 1, 0
    while True:
        url = f"{BLOG}/feeds/posts/default?alt=json&max-results=150&start-index={start}"
        body = get(url)
        entries = json.loads(body)["feed"].get("entry", [])
        if not entries:
            break
        (raw / f"feed_{start:04d}.json").write_bytes(body)
        n += len(entries)
        start += 150
        time.sleep(1)
    print("posts:", n)
    for g in GEN_PAGES:
        (raw / f"{g}.html").write_bytes(get(f"{LISTS}/{g}.html"))
        time.sleep(0.5)
    for name in ["pokemon_species_names.csv", "pokemon_types.csv", "types.csv"]:
        (raw / name).write_bytes(get(POKEAPI_CSV + name))
    print("fetched gen pages and species data")


# ---------------------------------------------------------------- catalog


def norm(s):
    s = s.lower().replace("é", "e").replace("♀", "").replace("♂", "")
    s = re.sub(r"['’`.:]", "", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def to_text(c):
    c = re.sub(r"<br\s*/?>|</div>|</p>|</li>", "\n", c)
    c = html.unescape(re.sub(r"<[^>]+>", "", c)).replace("\xa0", " ")
    return re.sub(r"\n\s*\n+", "\n", c).strip()


def post_key(url):
    """Path of a blog post regardless of which of the blog's hostnames was used."""
    return urllib.parse.urlparse(url).path.rstrip("/").lower()


def load_species(raw):
    names = {}
    for row in csv.DictReader(io.StringIO((raw / "pokemon_species_names.csv").read_text("utf-8"))):
        if row["local_language_id"] == "9":
            names[int(row["pokemon_species_id"])] = row["name"]
    tname = {}
    for row in csv.DictReader(io.StringIO((raw / "types.csv").read_text("utf-8"))):
        tname[row["id"]] = row["identifier"].capitalize()
    types = collections.defaultdict(list)
    for row in csv.DictReader(io.StringIO((raw / "pokemon_types.csv").read_text("utf-8"))):
        pid = int(row["pokemon_id"])
        if pid in names:  # default form shares the species id
            types[pid].append(tname[row["type_id"]])
    return [{"dex": d, "name": names[d], "gen": gen_of(d), "types": types.get(d, [])} for d in sorted(names)]


def load_gen_pages(raw):
    """The site's own coverage lists: post path -> dex number, and dex -> listed status."""
    url_dex, listed = {}, {}
    for g in GEN_PAGES[:-1]:
        h = (raw / f"{g}.html").read_text("utf-8-sig", errors="replace")
        for body in re.findall(r"<td[^>]*>(.*?)</td>", h, re.S):
            m = re.search(r"/pokesprite/0*(\d+)\.png", body)
            if not m:
                continue
            dex = int(m.group(1))
            links = [u for u in re.findall(r'href="([^"]+)"', body) if "/20" in u]
            listed[dex] = bool(links)
            for u in links:
                url_dex.setdefault(post_key(u), set()).add(dex)
    return url_dex, listed


def field(text, *names):
    for n in names:
        m = re.search(r"^\s*" + n + r"\s*:\s*(.+)$", text, re.M | re.I)
        if m and m.group(1).strip():
            return m.group(1).strip()
    return None


def local_pack_path(url):
    p = urllib.parse.urlparse(url)
    host = re.sub(r"^www\.", "", p.netloc.lower())
    path = urllib.parse.unquote(p.path).lstrip("/")
    path = re.sub(r'[<>:"|?*]', "_", path)
    if host == "paperpokes.ca":
        return path
    return f"_other/{host}/{path}"


def cmd_catalog(root):
    raw = root / "data" / "raw"
    species = load_species(raw)
    by_norm = sorted(((norm(s["name"]), s["dex"]) for s in species), key=lambda x: -len(x[0]))
    url_dex, listed = load_gen_pages(raw)
    posts = []
    for f in sorted(raw.glob("feed_*.json")):
        posts += json.loads(f.read_text("utf-8"))["feed"].get("entry", [])

    models, pages = [], []
    for e in posts:
        content = e["content"]["$t"]
        text = to_text(content)
        title = e["title"]["$t"].strip()
        url = next((ln["href"] for ln in e["link"] if ln["rel"] == "alternate"), "")
        labels = [c["term"] for c in e.get("category", [])]
        pid = e["id"]["$t"].rsplit("-", 1)[-1]

        downloads, seen = [], set()
        for href, inner in re.findall(
            r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', content, re.S | re.I
        ):
            href = html.unescape(href).strip()
            if not PACK_RE.search(href) or not href.startswith("http"):
                continue
            local = local_pack_path(href)
            if local in seen:
                continue
            seen.add(local)
            label = to_text(inner) or Path(local).name
            downloads.append({"label": label, "url": href, "file": local})

        if not downloads:
            pages.append({"id": pid, "title": title, "url": url})
            continue

        dex = set(url_dex.get(post_key(url), ()))
        for m in re.finditer(r"^\s*#?(\d{1,4})\s*/\s*\S", text, re.M):
            if 1 <= int(m.group(1)) <= 1025:
                dex.add(int(m.group(1)))
        t = " " + norm(title) + " "
        for n, d in by_norm:
            if f" {n} " in t:
                dex.add(d)
                t = t.replace(f" {n} ", "  ")
        dex = sorted(dex)

        img = None
        m = re.search(r'<img[^>]+src=["\']([^"\']+)', content, re.I)
        if m:
            img = html.unescape(m.group(1))
            img = re.sub(r"/s\d+(-[a-z0-9]+)*/", "/s1000/", img)
            img = re.sub(r"=s\d+(-[a-z0-9]+)*$", "=s1000", img)

        level = field(text, "Level", "Difficulty")
        diffs = [d for d in DIFFICULTY if d in labels]
        if not diffs and level:
            diffs = [d for d in DIFFICULTY if d.lower() in level.lower()]

        def num(*names, text=text):
            v = field(text, *names)
            m2 = re.match(r"\d+", v) if v else None
            return int(m2.group()) if m2 else None

        notes = None
        m = re.search(r"NOTES?\s*:\s*(.+?)(?:\n\s*Download|\Z)", text, re.S | re.I)
        if m:
            notes = re.sub(r"\s+", " ", m.group(1)).strip()

        gens = sorted({gen_of(d) for d in dex} | {GEN_LABEL[lb] for lb in labels if lb in GEN_LABEL})
        sp_types = [ty for d in dex for ty in species[d - 1]["types"]]
        types = [ty for ty in TYPES if ty in labels or ty in sp_types]
        designers = [d for d in DESIGNERS if d in labels]
        known = set(GEN_LABEL) | set(DIFFICULTY) | set(TYPES) | set(DESIGNERS)
        low = title.lower()
        if "Pokedoll" in labels or "doll" in low:
            kind = "doll"
        elif "chibi" in low:
            kind = "chibi"
        elif "mini" in labels:
            kind = "mini"
        else:
            kind = "standard"
        models.append(
            {
                "id": pid,
                "title": title,
                "kind": kind,
                "url": url,
                "date": e["published"]["$t"][:10],
                "dex": dex,
                "gens": gens,
                "types": types,
                "difficulty": diffs,
                "level_text": level,
                "designers": designers,
                "designer_text": field(text, "Designer", "Designers", "Designed by"),
                "tags": [lb for lb in labels if lb not in known],
                "pages": num("Pages", "No\\. of Pages", "Number of Pages"),
                "pieces": num("Pieces", "No\\. of Pieces", "Parts"),
                "size": {
                    k: field(text.split("THE PAPER MODEL")[-1], k) for k in ("Height", "Width", "Depth")
                },
                "notes": notes,
                "image_url": img,
                "image": f"{pid}.jpg" if img else None,
                "downloads": downloads,
            }
        )

    models.sort(key=lambda m: m["date"], reverse=True)
    made = {d for m in models for d in m["dex"]}
    for s in species:
        s["listed"] = listed.get(s["dex"])
    cat = {
        "generated": time.strftime("%Y-%m-%d"),
        "source": BLOG,
        "species": species,
        "models": models,
        "pages": pages,
    }
    (root / "data" / "catalog.json").write_text(json.dumps(cat, ensure_ascii=False, indent=1), "utf-8")

    links = sum(len(m["downloads"]) for m in models)
    print(f"models: {len(models)}  non-model pages: {len(pages)}  pack links: {links}")
    print(f"models with no species match: {sum(1 for m in models if not m['dex'])}")
    for g in range(1, 10):
        tot = [s["dex"] for s in species if s["gen"] == g]
        print(f"  gen {g}: {sum(1 for d in tot if d in made)}/{len(tot)} species covered")
    mism = [s for s in species if s["listed"] is not None and s["listed"] != (s["dex"] in made)]
    print("disagreements with the site's own gen lists:", len(mism))
    for s in mism:
        print(f"   #{s['dex']} {s['name']}: site list says {'made' if s['listed'] else 'not made'}")


# ---------------------------------------------------------------- download

_print_lock = threading.Lock()


def fetch_to(url, dest, retries=3):
    """Download url to dest. Returns (status, size, sha256)."""
    if dest.exists() and dest.stat().st_size > 0:
        return "have", dest.stat().st_size, None
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    p = urllib.parse.urlsplit(url)
    safe = urllib.parse.urlunsplit(
        (p.scheme, p.netloc, urllib.parse.quote(urllib.parse.unquote(p.path)), p.query, "")
    )
    err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(safe, headers={"User-Agent": UA})
            h = hashlib.sha256()
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                ctype = r.headers.get("Content-Type", "")
                while True:
                    chunk = r.read(1 << 16)
                    if not chunk:
                        break
                    h.update(chunk)
                    f.write(chunk)
            size = tmp.stat().st_size
            if size == 0:
                raise OSError("empty response")
            if PACK_RE.search(url) and "text/html" in ctype:
                tmp.unlink()
                return "error: got a web page instead of a file", 0, None
            tmp.replace(dest)
            return "ok", size, h.hexdigest()
        except urllib.error.HTTPError as ex:
            err = f"HTTP {ex.code}"
            if ex.code in (403, 404, 410):
                break
        except Exception as ex:  # network trouble: retry
            err = f"{type(ex).__name__}: {ex}"
        time.sleep(2 + 3 * attempt)
    if tmp.exists():
        tmp.unlink()
    return f"error: {err}", 0, None


def run_jobs(jobs, workers, delay, manifest, manifest_path):
    done = [0]

    def work(job):
        kind, url, dest, key = job
        status, size, sha = fetch_to(url, dest)
        if status != "have":
            time.sleep(delay)
        with _print_lock:
            done[0] += 1
            prev = manifest.get(key, {})
            manifest[key] = {
                "kind": kind,
                "url": url,
                "status": "ok" if status == "have" else status,
                "size": size,
                "sha256": sha or prev.get("sha256"),
            }
            if status.startswith("error"):
                print(f"[{done[0]}/{len(jobs)}] FAILED {key}: {status}", flush=True)
            elif done[0] % 50 == 0:
                print(f"[{done[0]}/{len(jobs)}] ...", flush=True)
                manifest_path.write_text(json.dumps(manifest, indent=1), "utf-8")

    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, jobs))
    manifest_path.write_text(json.dumps(manifest, indent=1), "utf-8")


def cmd_download(root, only=None):
    cat = json.loads((root / "data" / "catalog.json").read_text("utf-8"))
    mpath = root / "data" / "manifest.json"
    manifest = json.loads(mpath.read_text("utf-8")) if mpath.exists() else {}
    packs, images, sprites = [], [], []
    seen = set()
    for m in cat["models"]:
        for d in m["downloads"]:
            if d["file"] not in seen:
                seen.add(d["file"])
                packs.append(("pack", d["url"], root / "archive" / "packs" / d["file"], "packs/" + d["file"]))
        if m["image_url"]:
            images.append(
                ("image", m["image_url"], root / "archive" / "images" / m["image"], "images/" + m["image"])
            )
    for s in cat["species"]:
        sprites.append(
            (
                "sprite",
                SPRITE.format(s["dex"]),
                root / "site" / "sprites" / f"{s['dex']}.png",
                f"sprites/{s['dex']}.png",
            )
        )
    if only in (None, "sprites"):
        print("sprites:", len(sprites), flush=True)
        run_jobs(sprites, 6, 0.05, manifest, mpath)
    if only in (None, "images"):
        print("images:", len(images), flush=True)
        run_jobs(images, 4, 0.1, manifest, mpath)
    if only in (None, "packs"):
        print("packs:", len(packs), flush=True)
        run_jobs(packs, 3, 0.4, manifest, mpath)
    cmd_status(root)


def cmd_status(root):
    mpath = root / "data" / "manifest.json"
    manifest = json.loads(mpath.read_text("utf-8")) if mpath.exists() else {}
    for kind in ("pack", "image", "sprite"):
        rows = [v for v in manifest.values() if v["kind"] == kind]
        ok = [v for v in rows if v["status"] == "ok"]
        print(
            f"{kind}s: {len(ok)}/{len(rows)} on disk, {sum(v['size'] for v in ok) / 1e9:.2f} GB, "
            f"{len(rows) - len(ok)} failed"
        )
    errs = collections.Counter(v["status"] for v in manifest.values() if v["status"] != "ok")
    for k, n in errs.most_common():
        print(f"   {n} x {k}")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    cmd, root = sys.argv[1], Path(sys.argv[2]).resolve()
    if cmd == "fetch":
        cmd_fetch(root)
    elif cmd == "catalog":
        cmd_catalog(root)
    elif cmd == "download":
        cmd_download(root, sys.argv[3] if len(sys.argv) > 3 else None)
    elif cmd == "status":
        cmd_status(root)
    else:
        sys.exit(__doc__)
