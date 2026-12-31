"""Simulated assembly of a papercraft net: fold it up, glue it, and report whether it can be built.

    uv run python -I scripts/assemble.py OUT/<name>_unfold.json [--obj folded.obj]

Works from the net alone (flat piece outlines, fold angles, which edges glue together), the way a
builder does, in three passes:

1. Fold and glue. Starting from one triangle, every other triangle is placed by folding across a
   fold line or gluing across a numbered edge, at that edge's angle. Edges not used to place
   anything must then already coincide: the largest gap is the closure error. A net that cannot
   close (wrong outline, wrong angle, pieces that do not fit together) shows up here.
2. Compare with the intended model, if the net carries it: distance between the folded-up paper and
   the 3D mesh after the best rigid alignment.
3. Build order. Starts at the top (the designers' notes say: start at the head, close at the feet
   or tail) and adds the piece sharing most glue length with what is built. Counts the awkward
   steps: pieces that plug a hole with nothing left open to reach through, and how many edges such
   a plug has to close at once.

Plus the plain buildability counts: edges too short to fold, cuts with no tab, very sharp folds,
tiny pieces. simulate() returns everything as a dict; main() prints it with warnings.
"""

import io
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# thresholds for warnings; the designers' own nets sit inside these (see eval_unfold.py)
MIN_EDGE_MM = 5.0
SHARP_FOLD_DEG = 120.0
TINY_PIECE_MM2 = 150.0
CLOSURE_OK_MM = 0.5
PLUG_EDGES_OK = 16  # the designers' median is 10


def _frame(p2, p3):
    """(O, U, V) with p3[i] = O + x_i U + y_i V for a triangle's 2D and 3D corners."""
    m = np.array([p2[1] - p2[0], p2[2] - p2[0]])
    # least squares, so a triangle squashed to a line (zero area) still gets a frame
    uv = np.linalg.lstsq(m, np.array([p3[1] - p3[0], p3[2] - p3[0]]), rcond=None)[0]
    return p3[0] - p2[0][0] * uv[0] - p2[0][1] * uv[1], uv[0], uv[1]


def _rotate(p, a, d, angle):
    """Rotate point p about the line through a with unit direction d (Rodrigues)."""
    v = p - a
    return a + v * math.cos(angle) + np.cross(d, v) * math.sin(angle) + d * (d @ v) * (1 - math.cos(angle))


def fold_up(net: dict) -> tuple[np.ndarray, list]:
    """Place every face in 3D. Returns (corners (m,3,3), edges not used for placing)."""
    faces = np.array(net["faces"], int)
    pos = np.array(net["pos2d_mm"], float)
    m = len(faces)
    by_face = defaultdict(list)
    for i, e in enumerate(net["edges"]):
        if e["consistent"]:
            by_face[e["f"]].append(i)
            by_face[e["g"]].append(i)
    corners = np.zeros((m, 3, 3))
    frames: dict[int, tuple] = {}
    placed = np.zeros(m, bool)
    used = set()
    for root in range(m):  # one tree per connected component
        if placed[root]:
            continue
        corners[root, :, :2] = pos[root]
        frames[root] = _frame(pos[root], corners[root])
        placed[root] = True
        # folds first, so each piece is folded as a whole before the next is glued on
        stack = [root]
        while stack:
            f = stack.pop()
            for i in sorted(by_face[f], key=lambda i: net["edges"][i]["folded"]):
                e = net["edges"][i]
                g = e["g"] if e["f"] == f else e["f"]
                if placed[g]:
                    continue
                va, vb = e["v"]
                fa, fb = list(faces[f]).index(va), list(faces[f]).index(vb)
                ga, gb = list(faces[g]).index(va), list(faces[g]).index(vb)
                gc = 3 - ga - gb
                # lay g flat beside f: rigid 2D move taking g's copy of the edge onto f's
                df, dg = pos[f, fb] - pos[f, fa], pos[g, gb] - pos[g, ga]
                rot = math.atan2(df[1], df[0]) - math.atan2(dg[1], dg[0])
                r = np.array([[math.cos(rot), -math.sin(rot)], [math.sin(rot), math.cos(rot)]])
                c2 = r @ (pos[g, gc] - pos[g, ga]) + pos[f, fa]
                o, u, v = frames[f]
                a3, b3 = corners[f, fa], corners[f, fb]
                c3 = o + c2[0] * u + c2[1] * v
                d = (b3 - a3) / max(np.linalg.norm(b3 - a3), 1e-12)
                normal = np.cross(u, v)
                theta = math.radians(e["angle_deg"])
                cand = [_rotate(c3, a3, d, s * theta) for s in (1, -1)]
                side = [(c - a3) @ normal for c in cand]
                # mountain fold: the neighbour bends away from the printed side; valley: towards it
                pick = int(np.argmin(side)) if e["convex"] else int(np.argmax(side))
                corners[g, ga], corners[g, gb], corners[g, gc] = a3, b3, cand[pick]
                frames[g] = _frame(pos[g], corners[g])
                placed[g] = True
                used.add(i)
                stack.append(g)
    return corners, [e for i, e in enumerate(net["edges"]) if i not in used]


def _kabsch_rms(p, q):
    """RMS distance between point sets after the best rigid alignment of p onto q."""
    pc, qc = p - p.mean(0), q - q.mean(0)
    u, _, vt = np.linalg.svd(pc.T @ qc)
    s = np.eye(3)
    s[2, 2] = np.sign(np.linalg.det(u @ vt))
    return float(np.sqrt(((pc @ (u @ s @ vt) - qc) ** 2).sum(1).mean()))


def fold_over_pieces(net: dict) -> set[int]:
    """The pieces made wholly of thin-sheet faces (net["sheet"], as unfold.Mesh.sheet), by number."""
    if net.get("sheet") is None:
        return set()
    piece = np.array(net["piece"], int)
    on = np.asarray(net["sheet"]) >= 0
    return {int(p) for p in np.unique(piece[on]) if on[piece == p].all()}


def build_order(net: dict) -> dict:
    """A build order from the top down, and the steps in it that plug a hole.

    A piece glued on when every piece around it is already in place has to close a hole with
    nothing left open to reach through. So the next piece is never one that would wall in a
    neighbour if another will do; a piece with one neighbour left to come goes before others
    (it is about to be walled in); then the one sharing most glue length with what is built,
    the higher one first.

    Fold-over pieces (net["sheet"]: a feather, a fin, a leaf made as one flat piece folded over and
    glued back to back) take no part in that. Each is glued on by its root once the rest is
    built, highest first, and neither is a plug nor makes one of a neighbour.
    """
    faces = np.array(net["faces"], int)
    piece = np.array(net["piece"], int)
    v3 = np.array(net["verts3d_mm"], float)
    n = int(piece.max()) + 1
    cent_y = np.array([v3[faces[piece == p]].reshape(-1, 3)[:, 1].mean() for p in range(n)])
    lo, hi = v3[:, 1].min(), v3[:, 1].max()
    flat = fold_over_pieces(net)
    glue = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))  # piece -> piece -> [edges, length]
    for e in net["edges"]:
        if e["folded"]:
            continue
        a, b = int(piece[e["f"]]), int(piece[e["g"]])
        if a != b and a not in flat and b not in flat:
            for x, y in ((a, b), (b, a)):
                glue[x][y][0] += 1
                glue[x][y][1] += e["length_mm"]
    built, order, plugs = set(), [], []

    def walls_in(p):  # neighbours still to come that would have every piece around them in place
        return sum(
            1
            for q in glue[p]
            if q not in built
            and all(r in built or r == p for r in glue[q])
            and sum(glue[q][r][0] for r in glue[q]) >= 3
        )

    def rank(p):
        return (
            -walls_in(p),
            sum(1 for q in glue[p] if q not in built) == 1,
            sum(glue[p][q][1] for q in glue[p] if q in built),
            cent_y[p],
        )

    while len(built) < n - len(flat):
        cands = [p for p in range(n) if p not in built and any(q in built for q in glue[p])]
        if not cands:  # a separate part (or the very first piece): start again from the top
            p = max((p for p in range(n) if p not in built and p not in flat), key=lambda p: cent_y[p])
        else:
            p = max(cands, key=rank)
        k = sum(glue[p][q][0] for q in glue[p] if q in built)
        if built and glue[p] and all(q in built for q in glue[p]) and k >= 3:
            plugs.append({"piece": p, "edges": k, "height": float((cent_y[p] - lo) / max(hi - lo, 1e-9))})
        built.add(p)
        order.append(p)
    order += sorted(flat, key=lambda p: -cent_y[p])
    last = plugs[-1] if plugs else {"edges": 0, "height": math.nan}
    return {
        "order": order,
        "plug pieces": [(p["piece"], p["edges"]) for p in plugs],
        "plugs": len(plugs),
        "largest plug (edges)": max((p["edges"] for p in plugs), default=0),
        "last piece edges": last["edges"],
        "last piece height (0 bottom, 1 top)": last["height"],
        "most edges glued in one step": max(
            (sum(glue[p][q][0] for q in glue[p]) for p in range(n) if glue[p]), default=0
        ),
    }


def edges_of(net: dict) -> list:
    """The edges a net can be folded or glued across (its two faces wind the same way round)."""
    return [e for e in net["edges"] if e["consistent"]]


def simulate(net: dict) -> dict:
    faces = np.array(net["faces"], int)
    pos = np.array(net["pos2d_mm"], float)
    piece = np.array(net["piece"], int)
    corners, loose = fold_up(net)
    gaps = []
    for e in loose:
        if not e["consistent"]:
            continue
        for vid in e["v"]:
            pf = corners[e["f"], list(faces[e["f"]]).index(vid)]
            pg = corners[e["g"], list(faces[e["g"]]).index(vid)]
            gaps.append(float(np.linalg.norm(pf - pg)))
    out = {
        "closure gap max mm": max(gaps, default=0.0),
        "closure gap mean mm": float(np.mean(gaps)) if gaps else 0.0,
        "edges checked for closure": len(gaps) // 2,
    }
    if net.get("verts3d_mm"):
        target = np.array(net["verts3d_mm"], float)[faces]
        if net.get("sheet") is None:
            rms = _kabsch_rms(corners.reshape(-1, 3), target.reshape(-1, 3))
        else:  # loose sheets are folded up each on its own: every separate part against its own place
            group = np.arange(len(faces))
            for e in edges_of(net):
                a, b = group[e["f"]], group[e["g"]]
                if a != b:
                    group[group == max(a, b)] = min(a, b)
            total = 0.0
            for g in np.unique(group):
                sel = group == g
                total += _kabsch_rms(corners[sel].reshape(-1, 3), target[sel].reshape(-1, 3)) ** 2 * int(
                    sel.sum()
                )
            rms = math.sqrt(total / max(len(faces), 1))
        out["distance from intended model mm (rms)"] = rms
        out.update({k: v for k, v in build_order(net).items() if k not in ("order", "plug pieces")})
    a, b, c = pos[:, 0], pos[:, 1], pos[:, 2]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    piece_area = np.bincount(piece, weights=area)
    edges = net["edges"]
    cuts = [e for e in edges if not e["folded"] and not e.get("rim")]  # a rim is glued face to face
    out.update({
        "pieces": int(piece.max()) + 1,
        "edges under 5 mm %": 100 * float(np.mean([e["length_mm"] < MIN_EDGE_MM for e in edges])) if edges else 0.0,
        "cuts without a tab %": 100 * float(np.mean([e["tab"] == 0 for e in cuts])) if cuts else 0.0,
        "cuts with a loose strip %": 100 * float(np.mean([e["tab"] == 2 for e in cuts])) if cuts else 0.0,
        "folds sharper than 120 deg": sum(1 for e in edges if e["folded"] and e["angle_deg"] > SHARP_FOLD_DEG
                                          and not e.get("fold_over")),
        "tiny pieces": int((piece_area < TINY_PIECE_MM2).sum()),
        "edges that cannot be folded or glued flat": sum(1 for e in edges if not e["consistent"]),
    })  # fmt: skip
    if net.get("fold_over"):
        out["fold-over pieces"] = len(net["fold_over"])
    out["_corners"] = corners
    return out


def warnings(r: dict) -> list[str]:
    w = []
    if r["closure gap max mm"] > CLOSURE_OK_MM:
        w.append(f"does not close: glued edges end up to {r['closure gap max mm']:.1f} mm apart")
    if r.get("distance from intended model mm (rms)", 0) > CLOSURE_OK_MM:
        w.append("folds up into a different shape than the intended model")
    if r["edges that cannot be folded or glued flat"]:
        w.append("some neighbouring faces wind opposite ways (the mesh has flipped faces)")
    if r["edges under 5 mm %"] > 10:
        w.append(
            f"{r['edges under 5 mm %']:.0f}% of edges are under 5 mm: build it taller or use fewer triangles"
        )
    if r["cuts without a tab %"] > 10:
        w.append(
            f"{r['cuts without a tab %']:.0f}% of cuts have no tab (glue edge to edge, or add tabs by hand)"
        )
    if r.get("largest plug (edges)", 0) > PLUG_EDGES_OK:
        w.append(
            f"one piece has to close {r['largest plug (edges)']} edges at once with no opening left to reach in"
        )
    if r["tiny pieces"]:
        w.append(f"{r['tiny pieces']} pieces are smaller than 1.5 square cm")
    if r["folds sharper than 120 deg"] > 0.05 * r["pieces"] * 12:
        w.append(f"{r['folds sharper than 120 deg']} very sharp folds")
    return w


def write_obj(path: Path, net: dict, corners: np.ndarray):
    lines = []
    for tri in corners:
        lines += [f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" for p in tri]
    piece = net["piece"]
    for i in range(len(corners)):
        lines.append(f"g piece{piece[i]}")
        lines.append(f"f {3 * i + 1} {3 * i + 2} {3 * i + 3}")
    path.write_text("\n".join(lines) + "\n", "utf-8")


def main():
    net = json.loads(Path(sys.argv[1]).read_text("utf-8"))
    r = simulate(net)
    for k, v in r.items():
        if not k.startswith("_"):
            print(f"{k:>42}: {v:.2f}" if isinstance(v, float) else f"{k:>42}: {v}")
    w = warnings(r)
    print("\nBuildable: " + ("yes, no warnings" if not w else "with caveats") if r["closure gap max mm"] <= CLOSURE_OK_MM
          else "\nBuildable: NO")  # fmt: skip
    for x in w:
        print("  - " + x)
    if "--obj" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--obj") + 1])
        write_obj(out, net, r["_corners"])
        print("wrote the folded-up model to", out)


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
