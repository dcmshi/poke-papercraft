"""Building instructions for an unfolded net: a numbered build order and a picture of where each piece goes.

    uv run python -I scripts/instructions.py OUT/<name>_unfold.json

unfold.py writes both next to the PDF. The Paperpokes packs ship the designer's PDO as "3D
instructions" (opened in Pepakura Viewer) and, now and then, a short "Building Suggestions" text;
their build notes say to start at the head and close at the feet or tail. This gives the same help
without Pepakura:

- <name>_instructions.txt: the pieces in the order to build them (the number printed on each piece),
  where each one sits, which earlier pieces it glues to and along which numbered tabs, and the steps
  that close a hole.
- <name>_guide.png: the finished model from four sides, tinted and numbered by piece.

The order is assemble.build_order: from the top down, each time the piece sharing most glue length
with what is already built. The model is taken to stand along y and face along +z.
"""

import colorsys
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assemble  # noqa: E402

VIEWS = [  # name, screen x axis, depth axis (towards the viewer)
    ("front", (1, 0, 0), (0, 0, 1)),
    ("its left side", (0, 0, -1), (1, 0, 0)),
    ("back", (-1, 0, 0), (0, 0, -1)),
    ("its right side", (0, 0, 1), (-1, 0, 0)),
]


def where(c, lo, hi) -> str:
    """Rough place of a point on the model in words."""
    f = (np.asarray(c) - lo) / np.maximum(hi - lo, 1e-9)
    words = ["top" if f[1] > 0.67 else "bottom" if f[1] < 0.33 else "middle"]
    if abs(f[2] - 0.5) > 0.15:
        words.append("front" if f[2] > 0.5 else "back")
    if abs(f[0] - 0.5) > 0.15:
        words.append("its left" if f[0] > 0.5 else "its right")
    return ", ".join(words)


def build_steps(net: dict, order: list[int] | None = None) -> list[dict]:
    """One row per piece, in build order: step, piece, triangles, where, glue_to, self_glue, plug."""
    faces = np.array(net["faces"], int)
    piece = np.array(net["piece"], int)
    v3 = np.array(net["verts3d_mm"], float)
    lo, hi = v3.min(0), v3.max(0)
    order = order if order is not None else assemble.build_order(net)["order"]
    step_of = {p: i + 1 for i, p in enumerate(order)}
    glue = defaultdict(lambda: defaultdict(list))  # piece -> piece -> glue ids
    flat = set(net.get("fold_over", []))  # pieces folded over and glued back to back
    # of those, the ones that are not two mirrored halves: "darts" (a curved sheet) or "sides"
    kind_of = {p: kind for kind, ps in net.get("fold_over_kind", {}).items() for p in ps}
    slots = set(net.get("slots", []))  # the pieces with slots to cut (red lines)
    root = defaultdict(set)  # such a piece -> the tabs that hold it on the body
    for e in net["edges"]:
        if e["folded"]:
            continue
        a, b = int(piece[e["f"]]), int(piece[e["g"]])
        if e.get("rim"):  # glued face to face: no tab, unless it is where a loose sheet meets the body
            if e.get("root") and e["glue_id"]:
                root[a].add(e["glue_id"])
            continue
        glue[a][b].append(e["glue_id"])
        if a != b:
            glue[b][a].append(e["glue_id"])
    marked = defaultdict(dict)  # piece -> limb whose name is printed on it -> that limb's pieces, as steps
    # piece -> limb -> whether the words are on the sheet (None: not recorded), and the glue numbers along the join
    marked_how = defaultdict(dict)
    for m in net.get("goes_here", []):
        marked[m["piece"]][m["part"]] = sorted(step_of[q] for q in m["pieces"])
        along = sorted({n for q in m["pieces"] for n in glue[m["piece"]].get(q, []) if n})
        marked_how[m["piece"]][m["part"]] = (m.get("printed"), along)
    seats = defaultdict(list)  # piece -> (the thin piece glued onto it, as a step; its tabs' number; printed)
    seated = defaultdict(list)  # thin piece -> (the piece its line is on, as a step; the number; printed)
    for s in net.get("seats", []):
        seats[s["piece"]].append((step_of[s["sheet"]], s["id"], s["printed"]))
        seated[s["sheet"]].append((step_of[s["piece"]], s["id"], s["printed"]))
    rows, built = [], set()
    for p in order:
        idx = np.nonzero(piece == p)[0]
        others = {q: ids for q, ids in glue[p].items() if q != p}
        to_built = {step_of[q]: sorted(ids) for q, ids in others.items() if q in built}
        n_edges = sum(len(ids) for ids in to_built.values())
        rows.append({
            "step": step_of[p], "piece": p, "triangles": len(idx),
            "where": (net["piece_part"][p] + ": " if net.get("piece_part") else "")
            + where(v3[faces[idx]].reshape(-1, 3).mean(0), lo, hi),
            "glue_to": dict(sorted(to_built.items())),
            "self_glue": sorted(glue[p].get(p, [])),
            "plug": bool(built and others and all(q in built for q in others) and n_edges >= 3) and p not in flat,
            "fold_over": p in flat, "fold_over_kind": kind_of.get(p, "halves"), "root": sorted(root[p]),
            "slots": p in slots,
            "edges": n_edges,
            "goes_here": marked.get(p, {}), "goes_here_how": marked_how.get(p, {}),
            "seats": sorted(seats[p]), "seated": sorted(seated[p]),
        })  # fmt: skip
        built.add(p)
    return rows


def _spans(ids) -> str:
    """Numbers as the pages write them beside a line: 322-324, 330."""
    out: list[list[int]] = []
    for n in sorted(set(ids)):
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def _ids(ids: list[int], most: int = 14) -> str:
    return ", ".join(map(str, ids[:most])) + (f" and {len(ids) - most} more" if len(ids) > most else "")


def loose_note(net: dict) -> list[str]:
    ids = sorted(e["glue_id"] for e in net["edges"] if not e["folded"] and e.get("tab") == 2)
    if not ids:
        return []
    return [
        f"{len(ids)} cuts have no room for a tab of their own ({_ids(ids, 30)}). Each has a loose strip",
        "with the same number, printed apart: fold it along its dashed middle and glue it behind both edges.",
        "",
    ]


def fold_over_note(rows: list[dict]) -> list[str]:
    flat = [r["step"] for r in rows if r.get("fold_over")]
    if not flat:
        return []
    curved = [r["step"] for r in rows if r.get("fold_over") and r.get("fold_over_kind") == "darts"]
    one = len(flat) == 1
    return [
        f"{len(flat)} piece{' is a thin sheet' if one else 's are thin sheets'} (a feather, a fin, a leaf, a fan"
        " of feathers),",
        f"printed with both sides side by side: {_ids(flat, 12)}.",
        "Cut one out whole, fold it over along its blue dashed line and glue the two sides back to back.",
        "These go on last, once the body is closed.",
        *(
            [
                (
                    f"Pieces {_ids(curved, 12)} are curved sheets"
                    if len(curved) > 1
                    else f"Piece {curved[0]} is a curved sheet"
                )
                + " (a skirt, a cape) whose two sides are not",  # fmt: skip
                "mirror images: each side has cuts of its own inside it (darts) to glue shut first, which",
                "gives it its curve.",
            ]
            if curved
            else []
        ),
        *(
            [
                "A solid red line on such a piece is a slot. Another thin piece crosses this one there: cut",
                "along the line through both layers once the piece is glued, and slide the two into each other.",
            ]
            if any(r.get("slots") for r in rows)
            else []
        ),
        *(
            [
                "A blue line on the body, with the tabs' number beside it, is where such a piece is glued on.",
                "One piece's tabs share a line and are written together (322-324). Where lines crowd they",
                "are ringed and their numbers listed beside the ring; a number led away from its line is",
                "joined to it by a thin line that ends in a dot.",
            ]
            if any(r.get("seats") for r in rows)
            else []
        ),
        "",
    ]


def instructions_text(net: dict, name: str, rows: list[dict], page_of: dict | None = None, notes=()) -> str:
    v3 = np.array(net["verts3d_mm"], float)
    pages = max(page_of.values()) + 1 if page_of else None
    out = [
        f"{name}: building suggestions",
        "",
        f"{len(rows)} pieces" + (f" on {pages} pages" if pages else "")
        + f", {len(net['faces'])} triangles, about {np.ptp(v3[:, 1]) / 10:.1f} cm tall when built.",
        "",
        "Solid lines are cuts, dashed lines are mountain folds (fold away from you), dash-dot lines are",
        "valley folds (fold towards you). Every glue tab carries a small number; glue it under the edge",
        "that carries the same number. The big circled number on a piece is its step below.",
        "",
        *loose_note(net),
        *fold_over_note(rows),
        "Cut out and pre-fold one piece at a time, in order. Build from the top down:",
        f"start with piece 1 ({rows[0]['where']}) and finish with piece {rows[-1]['step']} ({rows[-1]['where']}).",
        f"{name}_guide.png shows where every piece sits on the finished model.",
        "",
    ]  # fmt: skip
    for r in rows:
        head = f"{r['step']:>3}. Piece {r['step']}"
        if page_of:
            head += f" (page {page_of[r['piece']] + 1})"
        out.append(f"{head}: {r['triangles']} triangle{'s' if r['triangles'] > 1 else ''}, {r['where']}.")
        if r["self_glue"]:
            n = "s" if len(r["self_glue"]) > 1 else ""
            out.append(f"     Close it on itself first: tab{n} {_ids(r['self_glue'])}.")
        if r.get("fold_over") and r.get("fold_over_kind") == "darts":
            out.append(
                "     A curved sheet, its two sides printed side by side and cut differently: glue each side's"
            )
            out.append(
                "     darts shut (the tabs above), then fold it over along the blue dashed line and glue the"
                if r["self_glue"]
                else "     darts shut, then fold it over along the blue dashed line and glue the"
            )
            out.append("     two sides back to back, rim to rim. Its outline has no tabs.")
        elif r.get("fold_over"):
            out.append(
                "     A flat piece printed on both sides: fold it over along the blue dashed line and glue"
            )
            out.append(
                "     the two sides back to back; they are not quite alike, so line up the outlines as you"
                " glue. Its outline has no tabs."
                if r.get("fold_over_kind") == "sides"
                else "     the two halves back to back. Its outline has no tabs."
            )
            if r["root"]:
                out.append(f"     Then fold tab{'s' if len(r['root']) > 1 else ''} {_ids(r['root'])} out, one half to each"
                           f" side, and glue them onto the model along the blue line with the same number"
                           f" ({name}_guide.png shows the piece in place).")  # fmt: skip
                on = sorted({q for q, _, _ in r.get("seated", [])})
                if on:
                    out.append(f"     The line is on piece {on[0]}." if len(on) == 1
                               else f"     Its lines are on pieces {_ids(on)}.")  # fmt: skip
                bare = sorted({(q, n) for q, n, ok in r.get("seated", []) if not ok})
                if bare:
                    out.append("     No room to print the number beside the line: "
                               + ", ".join(f"{n} on piece {q}" for q, n in bare)
                               + ". It is a blue line there with no number.")  # fmt: skip
            elif not r["glue_to"]:
                out.append(
                    f"     It has no tab: glue its end onto the model where it sits ({name}_guide.png)."
                )
            if r.get("slots"):
                out.append("     Cut along its solid red lines, through both layers: they are slots, where the"
                           " thin pieces that cross this one slide in.")  # fmt: skip
        elif not r["glue_to"]:
            out.append("     Start here." if r["step"] == 1 else "     A separate part: build it on its own.")
        for q, ids in r["glue_to"].items():
            out.append(f"     Glue to piece {q}: tab{'s' if len(ids) > 1 else ''} {_ids(ids)}.")
        if r["plug"]:
            out.append(f"     This one closes a hole ({r['edges']} edges, nothing left open to reach through): "
                       "glue one side, let it set, then press the rest shut from outside.")  # fmt: skip
        if r.get("seats"):
            by = defaultdict(list)
            for q, n, _ in r["seats"]:
                by[q].append(n)
            said = [f"{_spans(ns)} (piece {q})" for q, ns in sorted(by.items())]
            for i in range(0, len(said), 4):
                out.append(("     Thin pieces are glued onto this one along its blue lines, tabs "
                            if i == 0 else "       ") + ", ".join(said[i : i + 4])
                           + ("," if i + 4 < len(said) else "."))  # fmt: skip
            bare = sorted({n for _, n, ok in r["seats"] if not ok})
            if bare:
                out.append(f"     No room on the page to print {_spans(bare)} beside "
                           f"{'their lines' if len(bare) > 1 else 'its line'} here: "
                           "the blue lines without a number.")  # fmt: skip
        for part, steps in r.get("goes_here", {}).items():
            printed, along = r.get("goes_here_how", {}).get(part, (None, []))
            said = f"     The {part.lower()} goes on here: piece{'s' if len(steps) > 1 else ''} {_ids(steps)}"
            if printed:
                out.append(said + f' (marked "{part} goes here").')
            elif printed is None:  # a net written before this was recorded
                out.append(said + f' (marked "{part} goes here" where the piece has room for the words).')
            else:  # say where, since the sheet does not
                where_to = (
                    f", along the edge{'s' if len(along) > 1 else ''} numbered {_spans(along)}"
                    if along
                    else ""
                )
                out.append(said + where_to + f' (not marked: the piece has no room for "{part} goes here").')
    if notes:
        out += ["", "Watch out:"] + [f"  - {n}" for n in notes]
    return "\n".join(out) + "\n"


def piece_color(step: int) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb((step * 0.61803398875) % 1.0, 0.38, 1.0)
    return round(r * 255), round(g * 255), round(b * 255)


def guide_image(net: dict, rows: list[dict], size: int = 560) -> Image.Image:
    """The built model from four sides, each piece tinted and labelled with its step number."""
    faces = np.array(net["faces"], int)
    piece = np.array(net["piece"], int)
    v3 = np.array(net["verts3d_mm"], float)
    step_of = {r["piece"]: r["step"] for r in rows}
    centre = (v3.min(0) + v3.max(0)) / 2
    scale = (size - 60) / max(float(np.ptp(v3, axis=0).max()), 1e-9)
    tri = v3[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    font = ImageFont.load_default(size=15)
    title = ImageFont.load_default(size=20)
    sheet = Image.new("RGB", (size * len(VIEWS), size + 40), (255, 255, 255))
    for n, (name, ax, depth) in enumerate(VIEWS):
        ax, depth = np.array(ax, float), np.array(depth, float)
        xy = np.stack([(tri - centre) @ ax * scale + size / 2, size / 2 - (tri - centre)[..., 1] * scale], -1)
        z = (tri @ depth).mean(1)
        img = Image.new("RGB", (size, size), (255, 255, 255))
        ids = Image.new("I", (size, size), 0)
        d, di = ImageDraw.Draw(img), ImageDraw.Draw(ids)
        for i in np.argsort(z):  # far to near
            shade = 0.62 + 0.38 * abs(float(nrm[i] @ depth))
            col = tuple(round(c * shade) for c in piece_color(step_of[int(piece[i])]))
            pts = [tuple(p) for p in xy[i]]
            d.polygon(pts, fill=col)
            di.polygon(pts, fill=step_of[int(piece[i])])
        m = np.asarray(ids)
        edge = np.zeros(m.shape, bool)
        edge[:, 1:] |= m[:, 1:] != m[:, :-1]
        edge[1:, :] |= m[1:, :] != m[:-1, :]
        px = np.asarray(img).copy()
        px[edge] = (40, 40, 40)
        img = Image.fromarray(px)
        d = ImageDraw.Draw(img)
        for step in sorted(set(m.ravel().tolist()) - {0}):
            ys, xs = np.nonzero(m == step)
            if len(xs) < 150:  # too little of it shows from this side
                continue
            k = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
            x, y = int(xs[k]), int(ys[k])
            d.ellipse([x - 11, y - 11, x + 11, y + 11], fill=(255, 255, 255), outline=(0, 0, 0))
            d.text((x, y), str(step), fill=(0, 0, 0), font=font, anchor="mm")
        sheet.paste(img, (n * size, 40))
        ImageDraw.Draw(sheet).text((n * size + size / 2, 20), name, fill=(0, 0, 0), font=title, anchor="mm")
    return sheet


def write(out_dir: Path, name: str, net: dict, page_of: dict | None = None, notes=()) -> list[dict]:
    rows = build_steps(net)
    (out_dir / f"{name}_instructions.txt").write_text(
        instructions_text(net, name, rows, page_of, notes), "utf-8"
    )
    guide_image(net, rows).save(out_dir / f"{name}_guide.png")
    return rows


def main():
    path = Path(sys.argv[1])
    net = json.loads(path.read_text("utf-8"))
    name = path.stem.removesuffix("_unfold")
    page_of = {int(k): v for k, v in net["piece_page"].items()} if "piece_page" in net else None
    write(path.parent, name, net, page_of, net.get("stats", {}).get("build_warnings", ()))
    print((path.parent / f"{name}_instructions.txt").read_text("utf-8"))


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
