"""A graph network's ranking of a mesh's edges, run with numpy alone (research; off unless asked for).

scripts/fit_graph_model.py fits the network (PyTorch) to the designers' pieces and writes each
fold's as plain arrays, NAME_fold{k}.npz. This runs them: unfold(..., graph_model=read(FILES),
**STEERS) ranks the edges by the mean of the given networks' scores instead of by the seam model,
and `unfold.py --graph-model FILES` does the same from the command line. The weights are not in
the repository (they are fitted to the designers' nets): fit them, or keep them under out/research/.
docs/research.md says what it measured.
"""

import collections
from pathlib import Path

import numpy as np

import unfold as uf

# the steering that goes with this ranking (unfold()'s arguments), set on 200 archive meshes so that
# slits, the valley-to-ridge ratio and branching stay where the designers have them
STEERS = {"slit_penalty": 0.1, "valley_bias": 2.5, "branch_penalty": 0.0}


def inputs(mesh: uf.Mesh, edges: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(measurements per edge, pairs of edges sharing a face, pairs sharing a corner) of one mesh.

    The measurements are unfold.edge_features() and seven of where the edge is: how far from the
    middle (x), how high, how far along, its direction and its length, all as shares of the
    model's size. A pair (i, j) says edge i hears from edge j.
    """
    v = mesh.verts
    lo, size = v.min(0), float(np.ptp(v, axis=0).max())
    mid = (lo[0] + v[:, 0].max()) / 2
    where = []
    at, of = collections.defaultdict(list), collections.defaultdict(list)
    for i, e in enumerate(edges):
        a, b = v[e.key[0]], v[e.key[1]]
        c = (a + b) / 2
        where.append([abs(c[0] - mid) / size, (c[1] - lo[1]) / size, (c[2] - lo[2]) / size,
                      *(np.abs(b - a) / max(e.length, 1e-12)), e.length / size])  # fmt: skip
        at[e.key[0]].append(i)
        at[e.key[1]].append(i)
        of[e.f].append(i)
        of[e.g].append(i)
    return (
        np.hstack([uf.edge_features(mesh, edges), np.array(where)]).astype(np.float32),
        np.array([(i, j) for g in of.values() for i in g for j in g if i != j], np.int64).T,
        np.array([(i, j) for g in at.values() for i in g for j in g if i != j], np.int64).T,
    )


def averaged(h: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """For each edge, the mean of h over the edges it hears from (zero where it hears from none)."""
    out = np.zeros_like(h)
    if pairs.size:
        order = np.argsort(pairs[0], kind="stable")
        rows, start, count = np.unique(pairs[0][order], return_index=True, return_counts=True)
        out[rows] = np.add.reduceat(h[pairs[1][order]], start) / count[:, None]
    return out


def forward(w: dict, x: np.ndarray, by_face: np.ndarray, by_corner: np.ndarray) -> np.ndarray:
    """The network's score for every edge of one mesh (higher = cut), from a NAME_fold{k}.npz as a dict."""

    def lin(name, h):
        return h @ w[f"{name}.weight"].T + w[f"{name}.bias"]

    h = lin("inp.2", np.maximum(lin("inp.0", (x - w["mean"]) / w["std"]), 0))
    r = 0
    while f"mix.{r}.0.weight" in w:
        z = np.hstack([h, averaged(h, by_face), averaged(h, by_corner)])
        h = h + lin(f"mix.{r}.3", np.maximum(lin(f"mix.{r}.0", z), 0))
        h = (h - h.mean(1, keepdims=True)) / np.sqrt(h.var(1, keepdims=True) + 1e-5)
        h = h * w[f"norm.{r}.weight"] + w[f"norm.{r}.bias"]
        r += 1
    return lin("out.2", np.maximum(lin("out.0", h), 0))[:, 0]


def read_weights(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def graph_scores(weights: list[dict], mesh: uf.Mesh, edges: list) -> np.ndarray:
    """Score per edge of any mesh, the mean over the given networks: unfold(seam_model={"given": scores})
    is what unfold(graph_model=weights) ranks by."""
    x, by_face, by_corner = inputs(mesh, edges)
    return np.mean([forward(w, x, by_face, by_corner) for w in weights], axis=0).astype(float)


def read(files: str) -> list[dict]:
    """The networks named by FILES: paths separated by commas, or a folder of *.npz."""
    paths = [Path(p) for p in files.split(",") if p]
    if len(paths) == 1 and paths[0].is_dir():
        paths = sorted(paths[0].glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no graph network weights at {files}")
    return [read_weights(p) for p in paths]
