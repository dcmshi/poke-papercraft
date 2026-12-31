"""The designers' typed part names: tie each to the piece under it, measure, and fit a part-namer.

    uv run --group fit python -I scripts/part_names.py ROOT [--folds 5] [--seed 0] [--no-fit] [--save]
                                                           [--classes head,body,arm,...]

Most of the designers' Pepakura files carry words typed on the sheets: "Head", "Left arm", "Tail
goes here". This reads them again from the packs (the dataset keeps the meshes, not the words;
they are cached in out/research/part_texts.json), and

1. ties each label to the piece lying under it on the sheet, or the nearest one when it lies just
   outside, and reduces the words to a part class (head, body, arm, leg ...), a side and whether
   it marks where another part goes ("Tail goes here"). Written to out/research/part_names.json.
2. measures how often a piece carries one part's name only, how many pieces a named part is cut
   into, and how often and where the "goes here" marks are placed.
3. fits gradient-boosted trees that name a group of faces from where it sits on the model, scored
   on held-out models against join_parts.name_parts' hand rules given the same groups. --save
   writes the trees to scripts/part_namer.json, which join_parts.name_parts then uses. --classes
   fits another vocabulary than NAMER_CLASSES (neck, hair, spike, fin and horn were tried and are
   named right 9 to 23% of the time, at a cost to the others: see docs/research.md).

Progress goes to the screen and to out/research/part_names.log as it runs.
"""

import importlib
import io
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_models as em  # noqa: E402

import join_parts as jp  # noqa: E402
import pdo  # noqa: E402

LIMB = {"foot": "leg", "hand": "arm"}  # for naming a limb, which runs to its end, these are one class
PAIRED = {
    "arm",
    "hand",
    "leg",
    "foot",
    "ear",
    "wing",
    "eye",
    "horn",
    "fin",
}  # parts that come as left and right
NAMER_CLASSES = ["head", "body", "arm", "leg", "tail", "ear", "wing", "mouth"]  # what a game's limb can be
ON_MM = 4.0  # a label this close to a piece's paper is counted as lying on it
HEADING_MM = 60.0  # a lone "Left" or "Right" takes the part of a heading ("Arms") within this
GROUP_MM = 30.0  # a heading beside a group of pieces names those nearer to it than to any other, within this

# the words of a label that name a part -> its class
WORDS = {
    "head": "head", "face": "head", "skull": "head", "forehead": "head", "cheek": "head", "cheeks": "head",
    "body": "body", "torso": "body", "chest": "body", "belly": "body", "tummy": "body", "stomach": "body",
    "waist": "body", "butt": "body", "hips": "body", "hip": "body", "abdomen": "body", "shell": "body",
    "groin": "body", "pelvis": "body", "thorax": "body", "trunk": "body",
    "neck": "neck", "collar": "neck", "scarf": "neck",
    "arm": "arm", "arms": "arm", "forearm": "arm", "forearms": "arm", "shoulder": "arm", "shoulders": "arm",
    "elbow": "arm",
    "hand": "hand", "hands": "hand", "finger": "hand", "fingers": "hand", "thumb": "hand", "thumbs": "hand",
    "fist": "hand", "palm": "hand", "palms": "hand", "claw": "hand", "claws": "hand", "pincer": "hand",
    "leg": "leg", "legs": "leg", "foreleg": "leg", "forelegs": "leg", "hindleg": "leg", "hindlegs": "leg",
    "thigh": "leg", "thighs": "leg", "knee": "leg",
    "foot": "foot", "feet": "foot", "paw": "foot", "paws": "foot", "toe": "foot", "toes": "foot",
    "tail": "tail", "tails": "tail",
    "ear": "ear", "ears": "ear",
    "wing": "wing", "wings": "wing",
    "eye": "eye", "eyes": "eye", "eyebrow": "eye", "eyebrows": "eye", "pupil": "eye", "pupils": "eye",
    "eyelid": "eye", "eyelids": "eye",
    "mouth": "mouth", "nose": "mouth", "beak": "mouth", "jaw": "mouth", "chin": "mouth", "teeth": "mouth",
    "tooth": "mouth", "tongue": "mouth", "lips": "mouth", "snout": "mouth", "muzzle": "mouth", "fang": "mouth",
    "fangs": "mouth", "tusk": "mouth", "tusks": "mouth", "bill": "mouth",
    "horn": "horn", "horns": "horn", "antenna": "horn", "antennae": "horn", "antennas": "horn",
    "fin": "fin", "fins": "fin", "flipper": "fin", "flippers": "fin",
    "hair": "hair", "crest": "hair", "mane": "hair", "tuft": "hair", "tufts": "hair", "fur": "hair",
    "feather": "hair", "feathers": "hair", "whisker": "hair", "whiskers": "hair",
    "spike": "spike", "spikes": "spike", "spine": "spike", "spines": "spike",
}  # fmt: skip
PLURAL = {w for w in WORDS if w.endswith("s") and w[:-1] in WORDS} | {"feet", "teeth", "antennae"}
SIDES = {"left": "left", "right": "right", "l": "left", "r": "right", "lft": "left", "rgt": "right",
         "lt": "left", "rt": "right"}  # fmt: skip
WHERE = {"front": "front", "fore": "front", "back": "back", "hind": "back", "rear": "back", "top": "top",
         "upper": "top", "bottom": "bottom", "lower": "bottom", "middle": "middle", "mid": "middle",
         "inner": "inner", "outer": "outer", "inside": "inner", "outside": "outer", "side": "side",
         "sides": "side"}  # fmt: skip
FILLER = {"the", "a", "an", "of", "main", "part", "parts", "piece", "pieces", "and", "its", "your"}
CREDIT = re.compile(r"^(build |built |model |made |unfold(ed)? |design(ed)? |template |edit(ed)? )?by\b|www\.|"
                    r"https?:|\.com|\.net|deviantart|papercraft|factory|copyright|\(c\)")  # fmt: skip
SITE = re.compile(r"^(?:glue |attach |insert |put |place |stick )?(.*?)\s*\b(?:goes|go|attach(?:es)?|fits?|"
                  r"glues?|sits?|is glued|connects?)?\s*\b(?:in |on |onto |to )?here\b")  # fmt: skip
CLOSING = re.compile(r"\b(close[sd]?|closing|cut|start|end|fold|folds|aware|weight|careful)\b")
ORDERS = {"glue", "close", "cut", "print", "start", "refer", "match", "join", "fold", "build", "use",
          "careful", "add", "optional", "option", "version", "instructions", "page", "pages", "tab", "tabs",
          "edge", "edges", "see", "note", "do", "dont", "first", "last", "before", "after", "then"}  # fmt: skip


def normalise(text: str, title: str = "") -> dict | None:
    """What a typed label says, or None where it names no part (a number, a credit, an instruction).

    {"label": the words tidied ("left arm"), "part": the class ("arm"; "other" for a part this
    does not know, None where only a side or a place is given), "side": "left" | "right" | None,
    "where": "front" | "back" | "top" ... | None, "plural": it names several ("Legs"), "site": it
    marks where that part goes ("Tail goes here") and so names another piece than the one it is on}.
    title: the model's name, which typed on a sheet is not a part.
    """
    t = re.sub(r"\s+", " ", text.replace("|", " ")).strip().lower()
    if not t or CREDIT.search(t):
        return None
    site = False
    m = SITE.match(t)
    if m and "here" in t:
        if CLOSING.search(t):
            return None  # "close here": where the model is shut, not where a part goes
        site, t = True, m.group(1)
    words = [w for w in re.findall(r"[a-z]+", t.replace("'", "")) if w not in FILLER]
    if not words or len(words) > 5:
        return None  # a number or edge code, or a sentence
    if title and set(words) <= set(re.findall(r"[a-z]+", title.lower())):
        return None
    if any(w in ORDERS for w in words) and not site:
        return None
    side = next((SIDES[w] for w in words if w in SIDES), None)
    named = [w for w in words if w in WORDS]
    if "of" in t.split() and named:  # "back of head": the part is what follows
        after = [w for w in re.findall(r"[a-z]+", t.split(" of ", 1)[-1]) if w in WORDS]
        named = after[-1:] or named
    where = next((WHERE[w] for w in words if w in WHERE), None)
    rest = [w for w in words if w not in SIDES and w not in WHERE and w not in WORDS]
    if named:
        word = named[-1]  # "tail fin" is a fin
        part: str | None = WORDS[word]
    elif any(len(w) >= 3 for w in rest):
        word, part = " ".join(rest), "other"  # a part this does not know: "hat", "flame"
    elif all(w in SIDES or w in WHERE for w in words) and any(len(w) >= 3 for w in words):
        word, part = "", None  # "Left", "Back", "Top": a side or a place, no part
    else:
        return None  # "a", "b12", "ll": codes for edges and pieces
    label = " ".join(w for w in (side, where, word) if w)
    if site and (part is None or (part == "other" and len(words) > 3)):
        return None
    return {"label": label, "part": part, "side": side, "where": where,
            "plural": bool(named) and named[-1] in PLURAL, "site": site}  # fmt: skip


def piece_triangles(m: dict) -> tuple[np.ndarray, np.ndarray]:
    """(triangles on the sheets (k, 3, 2) in mm, the piece of each (k,)) of a dataset mesh."""
    tris, piece = [], []
    for o in m["objects"]:
        for f in o["faces"]:
            if f["part"] >= len(m["parts"]):
                continue
            x, y = m["parts"][f["part"]]["bbox"][:2]
            p = [(a + x, b + y) for a, b in f["pos2d"]]
            for i in range(1, len(p) - 1):
                tris.append((p[0], p[i], p[i + 1]))
                piece.append(f["part"])
    return np.array(tris, float).reshape(-1, 3, 2), np.array(piece, int)


def piece_distances(point, tris: np.ndarray, piece: np.ndarray, n: int) -> np.ndarray:
    """How far a point on the sheet is from each of n pieces, in mm: 0.0 for the piece it lies on."""
    out = np.full(n, np.inf)
    if not len(tris):
        return out
    p = np.asarray(point, float)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]

    def side(u, v):
        return (v[:, 0] - u[:, 0]) * (p[1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (p[0] - u[:, 0])

    s = np.stack([side(a, b), side(b, c), side(c, a)], 1)
    best = np.full(len(tris), np.inf)
    for u, v in ((a, b), (b, c), (c, a)):
        d = v - u
        t = np.clip(((p - u) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
        best = np.minimum(best, np.linalg.norm(u + t[:, None] * d - p, axis=1))
    best[(s >= -1e-9).all(1) | (s <= 1e-9).all(1)] = 0.0
    np.minimum.at(out, piece, best)
    return out


def box_distances(bbox, tris: np.ndarray, piece: np.ndarray, n: int) -> np.ndarray:
    """How far a text box [x, y, w, h] is from each of n pieces: its centre, or a corner where that is nearer."""
    x, y, w, h = bbox
    pts = ((x + w / 2, y + h / 2), (x, y), (x + w, y), (x, y + h), (x + w, y + h))
    return np.min([piece_distances(p, tris, piece, n) for p in pts], axis=0)


def piece_at(point, tris: np.ndarray, piece: np.ndarray) -> tuple[int, float]:
    """(the piece under a point on the sheet, 0.0), or (the nearest piece, how far in mm); (-1, inf) with none."""
    if not len(tris):
        return -1, float("inf")
    d = piece_distances(point, tris, piece, int(piece.max()) + 1)
    return int(np.argmin(d)), float(d.min())


def tie_labels(texts: list[dict], tris: np.ndarray, piece: np.ndarray, title: str = "") -> list[dict]:
    """Each label that names a part, with the piece it lies on (or nearest to) and how far off it is.

    texts: pdo.parse's unfold["texts"]: {"bbox": [x, y, w, h], "lines": [...]}. A lone "Left" or
    "Right" takes its part from the nearest heading that names a paired part without a side ("Arms"),
    when there is one within HEADING_MM, as the designers lay a pair out under one heading.
    """
    out: list[dict] = []
    for t in texts:
        said = normalise(" ".join(t["lines"]), title)
        if said is None:
            continue
        x, y, w, h = t["bbox"]
        centre = (x + w / 2, y + h / 2)
        p, d = piece_at(centre, tris, piece)
        if d > 0 and len(tris):  # the centre is on no piece: the nearest to any of the box
            far = box_distances(t["bbox"], tris, piece, int(piece.max()) + 1)
            p, d = int(np.argmin(far)), float(far.min())
        out.append({**said, "text": " ".join(s.strip() for s in t["lines"]), "at": [round(c, 1) for c in centre],
                    "bbox": [round(c, 1) for c in t["bbox"]], "piece": p,
                    "off": round(d, 1) if np.isfinite(d) else None, "on": d <= ON_MM})  # fmt: skip
    heads = [r for r in out if r["part"] in PAIRED and not r["side"] and not r["site"]]
    for r in out:
        if r["part"] is None and r["side"] and heads:
            near = min(heads, key=lambda q: np.hypot(q["at"][0] - r["at"][0], q["at"][1] - r["at"][1]))
            if np.hypot(near["at"][0] - r["at"][0], near["at"][1] - r["at"][1]) <= HEADING_MM:
                r["part"], r["where"], r["from_heading"] = near["part"], r["where"] or near["where"], True
                r["label"] = f"{r['side']} {near['label']}"
    return out


def read_texts(root: Path, rows: list[dict], log) -> dict[str, list]:
    """The text boxes of every designer file, by mesh id; read from the packs once and kept in out/research."""
    cache = root / "out" / "research" / "part_texts.json"
    if cache.exists():
        got = json.loads(cache.read_text("utf-8"))
        if all(r["mesh"] in got for r in rows):
            log(f"texts: {len(got)} files, from {cache}")
            return got
    paths = {p.name: p for p in (root / "archive" / "packs").rglob("*") if p.is_file()}
    by_pack = defaultdict(list)
    for r in rows:
        by_pack[r["pack"]].append(r)
    got: dict[str, list] = {}
    start = time.time()
    for n, (pack, rs) in enumerate(by_pack.items(), 1):
        want = {r["pdo"]: r for r in rs}
        try:
            for name, data in em.pdos_in(paths[pack]):
                r = want.get(Path(name).name)
                if r is None or r["mesh"] in got:
                    continue
                unfold = pdo.parse(data, textures=False)["unfold"] or {"texts": []}
                got[r["mesh"]] = unfold["texts"]
        except Exception as ex:  # a pack that is missing or will not unpack: go on without it
            log(f"  {pack}: {str(ex)[:80]}")
        if n % 100 == 0:
            log(f"[{n}/{len(by_pack)}] packs read, {len(got)} files, {time.time() - start:.0f} s")
    for r in rows:
        got.setdefault(r["mesh"], [])
    cache.write_text(json.dumps(got), "utf-8")
    log(f"texts: {len(got)} files read in {time.time() - start:.0f} s, kept in {cache}")
    return got


def mesh_arrays(m: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(vertices, triangles, the piece of each triangle) of a dataset mesh, in piece_triangles' order."""
    verts, faces, piece, base = [], [], [], 0
    for o in m["objects"]:
        verts += o["vertices"]
        for f in o["faces"]:
            if f["part"] >= len(m["parts"]):
                continue
            c = f["v"]
            for i in range(1, len(c) - 1):
                faces.append((c[0] + base, c[i] + base, c[i + 1] + base))
                piece.append(f["part"])
        base += len(o["vertices"])
    return np.array(verts, float).reshape(-1, 3), np.array(faces, int).reshape(-1, 3), np.array(piece, int)


def piece_neighbours(faces: np.ndarray, piece: np.ndarray) -> dict[int, set[int]]:
    """Per piece, the pieces glued to it: those holding a triangle across one of its edges on the model."""
    users = defaultdict(set)
    for tri, p in zip(faces.tolist(), piece.tolist(), strict=True):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            users[(min(tri[a], tri[b]), max(tri[a], tri[b]))].add(p)
    beside = defaultdict(set)
    for ps in users.values():
        for a in ps:
            beside[a] |= ps - {a}
    return beside


def heading_groups(labels: list[dict], tris: np.ndarray, piece: np.ndarray, beside: dict) -> tuple[dict, int]:
    """({piece: (index of its label, "on" | "nearest" | "group")}, pieces a part label was nearest to).

    Four labels in five lie beside a group of pieces, not on one: a heading. Each piece goes to the
    label nearest it on the sheet, within GROUP_MM; a label then names its own piece (the one it
    lies on or nearest to) and those of its pieces that reach it on the model through others of
    its pieces. A piece that only sits near a heading on the page, with no glue path to it, is left out.
    """
    out: dict[int, tuple[int, str]] = {}
    if not labels or not len(tris):
        return out, 0
    n = int(piece.max()) + 1
    far = np.array([box_distances(q["bbox"], tris, piece, n) for q in labels])
    for i, q in enumerate(labels):
        if q["on"]:
            far[i, q["piece"]] = -1.0 - (q["off"] == 0)  # the piece a label lies on is its own
    nearest = np.where(far.min(0) <= GROUP_MM, far.argmin(0), -1)
    claimed = 0
    for i, q in enumerate(labels):
        if not q["part"]:
            continue
        claimed += int((nearest == i).sum())
        seed = q["piece"]
        if seed < 0 or nearest[seed] != i:
            continue
        out[seed] = (i, "on" if q["on"] else "nearest")
        front = [seed]
        while front:
            nxt = []
            for a in front:
                for b in sorted(beside.get(a, ())):
                    if b not in out and b < n and nearest[b] == i:
                        out[b] = (i, "group")
                        nxt.append(b)
            front = nxt
    return out, claimed


def build(root: Path, rows: list[dict], texts: dict, log) -> list[dict]:
    """The dataset: per designer file, its named pieces and the "goes here" marks."""
    models: list[dict] = []
    for n, r in enumerate(rows, 1):
        m = json.loads((root / "dataset" / "meshes" / f"{r['mesh']}.json").read_text("utf-8"))
        tris, piece = piece_triangles(m)
        _, faces, _ = mesh_arrays(m)
        tied = tie_labels(texts.get(r["mesh"], []), tris, piece, r["title"])
        labels = [q for q in tied if not q["site"]]
        on_piece = defaultdict(list)
        for q in labels:
            if q["on"] and q["part"]:
                on_piece[q["piece"]].append(q)
        group, claimed = heading_groups(labels, tris, piece, piece_neighbours(faces, piece))
        pieces = []
        for p in sorted(group):
            q, how = labels[group[p][0]], group[p][1]
            row = {"piece": p, "label": q["label"], "part": q["part"], "side": q["side"], "where": q["where"],
                   "how": how, "triangles": int((piece == p).sum())}  # fmt: skip
            if len(on_piece[p]) > 1:
                row["labels"] = sorted({x["label"] for x in on_piece[p]})
                row["parts"] = sorted({x["part"] for x in on_piece[p]})
            pieces.append(row)
        models.append({"mesh": r["mesh"], "model_id": r["model_id"], "title": r["title"],
                       "pieces_total": len(set(piece.tolist())), "texts": len(texts.get(r["mesh"], [])),
                       "claimed": claimed, "labels": tied, "pieces": pieces,
                       "sites": [q for q in tied if q["site"]]})  # fmt: skip
        if n % 200 == 0:
            log(f"[{n}/{len(rows)}] files tied, {sum(len(x['pieces']) for x in models)} pieces named")
    return models


def measure(models: list[dict], log) -> dict:
    """The numbers of tasks 1 and 2, printed and returned."""
    with_parts = [m for m in models if any(q["part"] for q in m["labels"])]
    named = [m for m in models if m["pieces"]]
    labels = [q for m in models for q in m["labels"] if q["part"] and not q["site"]]
    on = [q for q in labels if q["on"]]
    pieces = [p for m in models for p in m["pieces"]]
    direct = [p for p in pieces if p["how"] == "on"]
    log(f"\nfiles: {len(models)}; with any words kept {sum(bool(m['labels']) for m in models)}; naming a part "
        f"{len(with_parts)} ({100 * len(with_parts) / len(models):.0f}%); with a named piece {len(named)} "
        f"({100 * len(named) / len(models):.0f}%)")  # fmt: skip
    log(f"part labels: {len(labels)}; lying on a piece (within {ON_MM:.0f} mm) {len(on)} "
        f"({100 * len(on) / max(len(labels), 1):.0f}%); the rest are headings beside a group of pieces, a median "
        f"{np.median([q['off'] for q in labels if not q['on'] and q['off'] is not None] or [0]):.0f} mm from "
        f"the nearest")  # fmt: skip
    total = sum(m["pieces_total"] for m in named)
    how = Counter(p["how"] for p in pieces)
    log(f"pieces named: {len(pieces)} of {total} in those files ({100 * len(pieces) / max(total, 1):.0f}%): "
        f"{how['on']} under their label, {how['nearest']} the nearest to a heading, {how['group']} more in a "
        f"heading's group; a median {np.median([len(m['pieces']) for m in named] or [0]):.0f} a file")  # fmt: skip
    claimed = sum(m["claimed"] for m in models)
    log(f"pieces nearest a part heading on the sheet (within {GROUP_MM:.0f} mm): {claimed}; of them reaching "
        f"it on the model through its other pieces: {len(pieces)} ({100 * len(pieces) / max(claimed, 1):.0f}%)")  # fmt: skip
    classes = Counter(q["part"] for q in labels)
    per_class = defaultdict(list)
    for m in models:
        for (_, c), k in Counter((p["label"], p["part"]) for p in m["pieces"]).items():
            per_class[c].append(k)
    log(
        "\nvocabulary by class: labels, of them on a piece, pieces named, median pieces to a named part, words"
    )
    for c, k in classes.most_common():
        words = Counter(q["label"] for q in labels if q["part"] == c).most_common(5)
        log(f"  {c:7}{k:6}{sum(q['on'] for q in labels if q['part'] == c):6}{sum(per_class[c]):7}"
            f"{np.median(per_class[c] or [0]):5.0f}   " + ", ".join(f"{w} {j}" for w, j in words))  # fmt: skip
    sides = Counter(q["side"] or "none" for q in labels)
    log(f"sides: {dict(sides)}; lone Left/Right given a part by a heading: "
        f"{sum(bool(q.get('from_heading')) for q in labels)}")  # fmt: skip
    unnamed = Counter(q["label"] for m in models for q in m["labels"] if not q["part"])
    log(f"a side or a place only, no part ({sum(unnamed.values())}): "
        + ", ".join(f"{w} {j}" for w, j in unnamed.most_common(8)))  # fmt: skip

    # (a) one part to a piece; pieces to a part
    two = sum("parts" in p and len(p["parts"]) > 1 for p in direct)
    split = [k for v in per_class.values() for k in v]
    split_on = [
        k for m in models for k in Counter(p["label"] for p in m["pieces"] if p["how"] == "on").values()
    ]
    log(f"\n(a) pieces with a part label lying on them: {len(direct)}; carrying one part class only "
        f"{len(direct) - two} ({100 * (len(direct) - two) / max(len(direct), 1):.1f}%), two classes {two}")  # fmt: skip
    log(f"    pieces to a named part, counting a heading's group: median {np.median(split or [0]):.0f}, mean "
        f"{np.mean(split or [0]):.1f}, a quarter under {np.percentile(split or [0], 25):.0f}, a quarter over "
        f"{np.percentile(split or [0], 75):.0f}; one piece only {100 * np.mean(np.array(split or [0]) == 1):.0f}%")  # fmt: skip
    log(f"    counting only pieces the label lies on: mean {np.mean(split_on or [0]):.2f}")
    # (b) goes-here marks
    sites = [q for m in models for q in m["sites"]]
    files = sum(bool(m["sites"]) for m in models)
    log(f"\n(b) 'goes here' marks: {len(sites)} in {files} of {len(models)} files "
        f"({100 * files / len(models):.1f}%); on a piece {sum(q['on'] for q in sites)}; what goes there: "
        + ", ".join(f"{w} {j}" for w, j in Counter(q["part"] for q in sites).most_common(10)))  # fmt: skip
    host = Counter()
    for m in models:
        part_of = {p["piece"]: p["part"] for p in m["pieces"]}
        for q in m["sites"]:
            host[f"a {part_of[q['piece']]} piece" if q["on"] and q["piece"] in part_of
                 else "an unnamed piece" if q["on"] else "beside the pieces"] += 1  # fmt: skip
    log("    where they are: " + ", ".join(f"{w} {j}" for w, j in host.most_common(8)))
    log(
        "    their words: "
        + ", ".join(f"{w} {j}" for w, j in Counter(q["text"].lower() for q in sites).most_common(8))
    )
    return {"files": len(models), "files_naming_a_part": len(with_parts), "files_with_named_piece": len(named),
            "part_labels": len(labels), "labels_on_a_piece": len(on), "pieces_named": len(pieces),
            "pieces_under_their_label": len(direct), "vocabulary": dict(classes.most_common()),
            "one_part_per_labelled_piece": (len(direct) - two) / max(len(direct), 1),
            "pieces_per_named_part_median": float(np.median(split or [0])),
            "pieces_per_named_part_mean": float(np.mean(split or [0])),
            "site_marks": len(sites), "files_with_site_marks": files}  # fmt: skip


def groups_of(root: Path, model: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """(vertices, triangles, the named group of each triangle or -1, the groups) of one designer file.

    A group is the named pieces of one part class and side that hang together on the model: "Face",
    "Top of head" and "Back of head" side by side are one head, as a game model's limb is one, and
    the two under a heading "Legs" are two.
    """
    m = json.loads((root / "dataset" / "meshes" / f"{model['mesh']}.json").read_text("utf-8"))
    verts, faces, piece = mesh_arrays(m)
    beside = piece_neighbours(faces, piece)
    named = {p["piece"]: p for p in model["pieces"]}
    groups, group_of_piece = [], {}
    for start in sorted(named):
        if start in group_of_piece:
            continue
        key = (named[start]["part"], named[start]["side"])
        group_of_piece[start] = len(groups)
        front = [start]
        while front:
            a = front.pop()
            for b in sorted(beside.get(a, ())):
                if b in named and b not in group_of_piece and (named[b]["part"], named[b]["side"]) == key:
                    group_of_piece[b] = len(groups)
                    front.append(b)
        groups.append({"label": named[start]["label"], "part": key[0], "side": key[1]})
    group = np.array([group_of_piece.get(int(p), -1) for p in piece], int)
    return verts, faces, group, groups


def upright(verts: np.ndarray, faces: np.ndarray, group: np.ndarray, groups: list[dict]) -> np.ndarray:
    """The vertices turned so that left is +x and the front +z, as far as the labels can tell.

    The designers' meshes stand y up but face either way along z, and some are mirrored. Left and
    right labels say which way x runs; a tail says which end is the back, as a head or face does
    the front.
    """
    tri = verts[faces]
    mid = (verts.min(0) + verts.max(0)) / 2
    x_votes = z_votes = 0.0
    for k, g in enumerate(groups):
        if not (group == k).any():
            continue
        c = tri[group == k].mean((0, 1)) - mid
        if g["side"]:
            x_votes += np.sign(c[0]) * (1 if g["side"] == "left" else -1)
        if g["part"] == "tail":
            z_votes -= np.sign(c[2])
        elif g["part"] in ("head", "mouth", "eye") and not g["side"]:
            z_votes += 0.5 * np.sign(c[2])
    flip = np.array([-1.0 if x_votes < 0 else 1.0, 1.0, -1.0 if z_votes < 0 else 1.0])
    return (verts - mid) * flip + mid


def hand_class(name: str) -> str:
    """The class behind one of name_parts' hand-rule names ("Left front leg" -> "leg")."""
    for w in reversed(name.lower().split()):
        if w in WORDS:
            return WORDS[w]
    return "other"


def fit_trees(x: np.ndarray, y: np.ndarray, classes: list[str], rounds: int = 60, leaves: int = 8) -> dict:
    """Boosted trees over the part classes (scikit-learn), written out as the plain numbers jp.namer_scores reads."""
    gb = importlib.import_module("sklearn.ensemble").HistGradientBoostingClassifier(
        max_iter=rounds, learning_rate=0.1, max_leaf_nodes=leaves, min_samples_leaf=8, l2_regularization=1.0,
        early_stopping=False, class_weight="balanced", random_state=0).fit(x, y)  # fmt: skip
    out = {"features": jp.PART_FEATURES, "classes": classes,
           "baseline": [round(float(v), 5) for v in np.ravel(gb._baseline_prediction)], "trees": []}  # fmt: skip
    for k in range(len(classes)):
        t = {"feature": [], "threshold": [], "left": [], "right": [], "value": []}
        for per_class in gb._predictors:
            n = per_class[k].nodes
            leaf = n["is_leaf"].astype(bool)
            t["feature"].append(np.where(leaf, 0, n["feature_idx"].astype(int)).tolist())
            t["threshold"].append([round(float(v), 4) for v in np.where(leaf, 0.0, n["num_threshold"])])
            t["left"].append(np.where(leaf, -1, n["left"].astype(int)).tolist())
            t["right"].append(np.where(leaf, -1, n["right"].astype(int)).tolist())
            t["value"].append([round(float(v), 3) for v in np.where(leaf, n["value"], 0.0)])
        out["trees"].append(t)
    return out


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def fit_and_score(root: Path, models: list[dict], log, folds: int, seed: int, save: bool) -> dict:
    """Cross-validation over whole models of the fitted namer against the hand rules on the same groups."""
    start = time.time()
    data = []  # per file: (model id, features, class names, the hand rules' classes)
    use = [m for m in models if m["pieces"]]
    turned = np.zeros(2)
    for n, m in enumerate(use, 1):
        verts, faces, group, groups = groups_of(root, m)
        keep = group >= 0
        if not groups or not keep.any():
            continue
        stood = upright(verts, faces, group, groups)
        turned += np.abs(stood - verts).max(0)[[0, 2]] > 1e-9
        x = jp.part_features(stood, faces, group)
        hand = [hand_class(s) for s in jp.name_parts(stood, faces[keep], group[keep], namer=None)]
        seen = sorted(set(group[keep].tolist()))
        data.append((m["model_id"], x[seen], [LIMB.get(groups[k]["part"], groups[k]["part"]) for k in seen],
                     [hand[k] for k in seen]))  # fmt: skip
        if n % 100 == 0:
            log(f"[{n}/{len(use)}] files measured, {sum(len(d[1]) for d in data)} named groups, "
                f"{time.time() - start:.0f} s")  # fmt: skip
    count = Counter(c for d in data for c in d[2])
    wanted = arg("--classes", ",".join(NAMER_CLASSES)).split(",")
    classes = [c for c, _ in count.most_common() if c in wanted]
    known = len(classes)  # the namer is fitted on these; what is none of them is left to the hand rules
    classes.append("other")
    data = [(d[0], d[1], np.array([classes.index(c) if c in classes else known for c in d[2]]), d[3])
            for d in data]  # fmt: skip
    ids = sorted({d[0] for d in data})
    random.Random(seed).shuffle(ids)
    fold_of = {mid: i % folds for i, mid in enumerate(ids)}
    n_groups = sum(len(d[1]) for d in data)
    log(f"\n{n_groups} named groups in {len(data)} files of {len(ids)} models; turned to face +z: "
        f"{int(turned[1])} files, mirrored to put left at +x: {int(turned[0])}")  # fmt: skip
    log(
        f"{folds}-fold cross-validation over models (seed {seed}): every number below is on models the fit "
        f"never saw."
    )
    log("A foot counts as leg and a hand as arm. The classes a game model's limb is never one of ("
        + ", ".join(f"{c} {k}" for c, k in count.most_common() if c not in classes) + ") are 'other', which the "
        "namer is not fitted on and never says.")  # fmt: skip
    truth, fitted, ruled, sure = [], [], [], []
    for k in range(folds):
        t0 = time.time()
        train = [d for d in data if fold_of[d[0]] != k]
        test = [d for d in data if fold_of[d[0]] == k]
        xs, ys = np.concatenate([d[1] for d in train]), np.concatenate([d[2] for d in train])
        model = fit_trees(xs[ys < known], ys[ys < known], classes[:known])
        got = [c for d in test for c in jp.namer_classes(model, d[1])]
        sure += [float(v) for d in test for v in jp.namer_scores(model, d[1]).max(1)]
        real = [classes[i] for d in test for i in d[2]]
        truth += real
        fitted += got
        ruled += [c if c in classes else "other" for d in test for c in d[3]]
        log(f"fold {k + 1}/{folds}: {len(test)} files, {len(real)} groups, fitted namer right on "
            f"{100 * np.mean(np.array(real) == np.array(got)):.1f}% ({time.time() - t0:.0f} s)")  # fmt: skip
    t, f, h = np.array(truth), np.array(fitted), np.array(ruled)
    log(f"\n{'class':14}{'groups':>7}{'fitted':>9}{'hand rules':>12}   (share of that class named right)")
    table = {}
    for c in classes:
        sel = t == c
        if sel.any():
            table[c] = {"groups": int(sel.sum()), "fitted": float((f[sel] == c).mean()),
                        "hand": float((h[sel] == c).mean())}  # fmt: skip
    ruled_on = [
        c for c in ("head", "body", "arm", "leg", "tail", "ear") if c in table
    ]  # what the rules can say
    sel = np.isin(t, ruled_on)
    each = [v for c, v in table.items() if c != "other"]
    table["all named"] = {"groups": int((t != "other").sum()), "fitted": float((f == t)[t != "other"].mean()),
                          "hand": float((h == t)[t != "other"].mean())}  # fmt: skip
    table["all"] = {"groups": len(t), "fitted": float((f == t).mean()), "hand": float((h == t).mean())}
    table["the rules' six"] = {"groups": int(sel.sum()), "fitted": float((f == t)[sel].mean()),
                               "hand": float((h == t)[sel].mean())}  # fmt: skip
    table["mean of classes"] = {"groups": len(t), "fitted": float(np.mean([v["fitted"] for v in each])),
                                "hand": float(np.mean([v["hand"] for v in each]))}  # fmt: skip
    for c, v in table.items():
        log(f"{c:14}{v['groups']:>7}{100 * v['fitted']:>8.1f}%{100 * v['hand']:>11.1f}%")
    p = np.array(sure)
    for least in (0.5, 0.7, 0.85):
        sel = (t != "other") & (p >= least)
        log(f"where the namer is at least {least:.2f} sure: {100 * sel.sum() / (t != 'other').sum():.0f}% of the "
            f"named groups, right on {100 * (f == t)[sel].mean():.1f}%; "
            f"{100 * (p[t == 'other'] >= least).mean():.0f}% of the 'other' groups pass too")  # fmt: skip
    wrong = Counter((a, b) for a, b in zip(truth, fitted, strict=True) if a != b and a != "other")
    log("the fitted namer's commonest mistakes (truth -> said): "
        + ", ".join(f"{a} -> {b} {k}" for (a, b), k in wrong.most_common(8)))  # fmt: skip
    wrong = Counter((a, b) for a, b in zip(truth, ruled, strict=True) if a != b)
    log(
        "the hand rules' commonest mistakes: "
        + ", ".join(f"{a} -> {b} {k}" for (a, b), k in wrong.most_common(8))
    )
    if save:
        xs, ys = np.concatenate([d[1] for d in data]), np.concatenate([d[2] for d in data])
        final = fit_trees(xs[ys < known], ys[ys < known], classes[:known])
        final["cross_validation"] = {"folds": folds, "seed": seed, "groups": n_groups,
                                     "accuracy": round(table["all named"]["fitted"], 4),
                                     "hand_rules": round(table["all named"]["hand"], 4)}  # fmt: skip
        jp.PART_NAMER.write_text(json.dumps(final, separators=(",", ":")), "utf-8")
        log(
            f"wrote {jp.PART_NAMER} ({jp.PART_NAMER.stat().st_size // 1024} kB), fitted on the {int((ys < known).sum())} named groups"
        )
    return table


def main():
    root = Path(sys.argv[1]).resolve()
    out = root / "out" / "research"
    out.mkdir(parents=True, exist_ok=True)
    log_file = (out / "part_names.log").open("w", encoding="utf-8")

    def log(line: str):
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    index = json.loads((root / "dataset" / "index.json").read_text("utf-8"))
    rows = [r for r in index["meshes"] if r["role"] == "model" and r["parts"] > 0]
    log(f"{len(rows)} designer files of {len({r['model_id'] for r in rows})} models")
    texts = read_texts(root, rows, log)
    models = build(root, rows, texts, log)
    summary = measure(models, log)
    if "--no-fit" not in sys.argv:
        summary["namer"] = fit_and_score(
            root, models, log, arg("--folds", 5), arg("--seed", 0), "--save" in sys.argv
        )
    (out / "part_names.json").write_text(json.dumps({"summary": summary, "models": models}), "utf-8")
    log(f"\nwrote {out / 'part_names.json'}")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
