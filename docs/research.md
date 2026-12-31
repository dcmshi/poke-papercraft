# Research notes: matching the designers' cuts

What was tried to bring the automatic unfolder closer to the Paperpokés designers' own nets, what
each test showed, and what was changed as a result. Numbers are from the archive in `dataset/`
(not in this repository; rebuild it with `scripts/extract_models.py`). Last updated 2026-12-30.

## The measure

For one mesh, the designer's net and the automatic net each choose which edges to cut.
**Cuts shared** is the share of the automatic cuts that the designer also cut. Designers cut about
38% of edges, so cutting at random scores about 38%. `scripts/eval_unfold.py . --n 60` measures it
on 60 archive meshes together with piece sizes and the simulated build (`scripts/assemble.py`).

Where things stood before these tests: 73% of cuts shared, ranking AUC 0.88.

## 1. Where the disagreement comes from

Oracle tests on the same 60 meshes: give the unfolder part of the designer's answer and see how
far agreement rises.

| Test | Cuts shared |
|---|---|
| The unfolder as it is | 73% |
| The edge ranking alone: the top-scoring edges cut, no unfolding at all | 73% |
| Told how many pieces the designer made | 73% |
| Told exactly which faces the designer put in each piece; only the folds inside are ours | 85% |

- The unfolding procedure (no overlaps, page size, piece sizes) costs nothing. The limit is the
  ranking of edges.
- About 38% of a designer's cuts are slits: cuts between two faces of the same piece. Which
  inner edge becomes the slit is close to arbitrary, so even with the designer's exact pieces
  agreement stops at 85%. Any method that does not also guess slits right stays under that.
- Our pieces differ from theirs more than the headline says: 80% of our piece outlines fall on
  some designer cut, but only 61% on a designer piece outline.
- Designers are consistent: where an edge has a mirror twin, 97% of their cuts are cut on both
  sides (ours: 94%). Their choices are systematic, not noise.
- "Within one triangle of a designer cut" is 98% for our cuts but 89% for random cuts, so it says
  little.
- The archive holds 81 pairs of unfolds of one mesh. 62 are identical and the rest share 96% of
  cuts: they are relayouts of one unfold, not independent attempts, so they give no measure of how
  much two people would agree.

## 2. Better learning from local measurements

250 archive meshes (258,000 edges), five folds, every score on models the fit never saw.

| Model | Cuts shared (top-scoring edges) | AUC |
|---|---|---|
| Boosted trees on the 32 measurements (what the unfolder uses) | 69.8% | 0.854 |
| The same with three times the boosting rounds | 69.8% | 0.855 |
| Plus which designer made the model | 70.0% | 0.855 |
| Second stage that also sees its neighbours' first-stage scores | 72.2% | 0.873 |
| Third stage | 72.6% | 0.874 |

More capacity and the designer's name add nothing. Letting an edge see how likely its neighbours
are to be cut (cuts run in lines) adds two to three points and then stops. This was not built into
the unfolder: two points for a two-stage model is a poor trade.

## 3. Option 1: copy the tool the designers started from

The nets were made in Pepakura Designer, which unfolds automatically before the designer edits. If
most of a designer's net were the tool's default, copying the default would lift agreement a lot.

**By proxy**, the classic automatic rules, run through our unfolder on the 60 meshes:

| Rule | Cuts shared |
|---|---|
| Fold the flattest edges first | 53% |
| Fold the longest edges first (least cutting) | 57% |
| Fold angle and length together (as Blender's paper-model exporter weighs them) | 61% |
| Fold angle, valley, colour and length by hand | 60% |

**With Pepakura itself** (Designer 6, default settings, unlicensed, so nothing can be saved). The
route: write the mesh as an OBJ whose faces each have their own colour, scaled to 200 mm, let
Pepakura unfold it and print the pattern to PDF (driven by
[pepakura-cli](https://github.com/dcmshi/pepakura-cli)), and read back from the colours which faces
ended up side by side. Two faces sharing an edge count as folded when their printed centres are as
far apart as they would be laid flat across that edge. The centres are good to a few percent, so
the numbers are approximate.

Thirteen archive models (212 to 858 triangles), cuts shared with the designer:

| | Pepakura's default | Our unfolder |
|---|---|---|
| Mean over the 13 | 51% | 69% |
| Lowest, highest | 35%, 68% | 55%, 82% |
| Share of edges cut (designers: 37%) | 33% | |

The tool's default is closer to the designer than ours on none of the thirteen. About half of its
cuts survive into the designer's net, against 37% by chance. The designers' nets are mostly their
own work, not the tool's default, so copying the default is not a route to higher agreement.

Limits: Pepakura 6, where the designers used versions 3 and 4 over the years; default settings
only; the read-back is approximate (on Drowzee it found 14 pieces where Pepakura reported 12).

## 4. Option 2: a model that sees the whole mesh

A graph network whose nodes are the mesh's edges (the 32 measurements plus where the edge is on the
model), passing messages for ten rounds between edges that share a face or a corner, against
boosted trees on the same held-out folds.

`scripts/fit_graph_model.py` runs it (needs the `graph` dependency group: PyTorch and
scikit-learn) and logs its progress to `out/research/graph_model.log`.

First run: 500 models, 300 passes, scores on the held-out fifth.

| Model | Cuts shared (top-scoring edges) | AUC |
|---|---|---|
| Boosted trees on the 32 measurements | 70.0% | 0.855 |
| Boosted trees, plus where the edge is on the model | 70.1% | 0.855 |
| Graph network after 100 passes | 74.3% | 0.887 |
| Graph network after 150 passes | 74.3% | 0.888 |
| Graph network after 300 passes | 73.6% | 0.881 |

That run was stopped after its first fold (a pass took 17 s, so three folds would have taken ten
hours); the second fold stood at 73.4% after 50 passes. Position alone gives the trees nothing;
passing messages across the mesh gives about four points, the largest gain of any learning change
tried, and it peaks at 100 to 150 passes and then overfits.

Second run, through the script: 300 models, 120 passes, two held-out fifths.

| Held-out fifth | Boosted trees | Graph network |
|---|---|---|
| First | 70.1% (AUC 0.852) | 72.9% (AUC 0.877) |
| Second | 70.8% (AUC 0.865) | 75.3% (AUC 0.897) |
| Mean | 70.5% (AUC 0.858) | 74.1% (AUC 0.887) |

The score was level from about pass 90 on in both. Across the two runs and three held-out
fifths the gain is three to four and a half points.

Four points on the ranking would be worth having, but it is not the jump to 90%, and it would
make the unfolder depend on PyTorch. It has not been built into the unfolder.

## 5. Option 3: aim at what makes a net easy to build

The build simulation counts, among other things, the pieces that have to close a hole with nothing
left open to reach through ("plugs") and the most edges that must be glued in one step.

**What decides build difficulty.** On 40 meshes, three nets each: the designer's, ours, and the
designer's pieces with our own choice of folds inside them.

| Mean over 40 meshes | Designer | Ours | Designer's pieces, our folds |
|---|---|---|---|
| Plugs | 9.3 | 11.7 | 9.5 |
| Largest plug (edges) | 9.5 | 11.7 | 9.7 |
| Most edges glued in one step | 25.9 | 31.1 | 26.3 |

With the designer's pieces every build measure lands on the designer's numbers, whatever the folds
inside. How hard a net is to build is set by which faces share a piece and by nothing else.

**Steering the pieces directly.** The most edges glued in one step is the longest piece outline, so
the unfolder now refuses a join that would give a piece more than 26 outline edges (`MAX_OUTLINE`
in `scripts/unfold.py`). On 40 meshes, by the cap:

| Cap on outline edges | Most edges glued in one step | Plugs | Cuts shared | Pieces |
|---|---|---|---|---|
| none | 30.3 | 11.2 | 74.3% | 49.8 |
| 28 | 25.9 | 10.9 | 74.3% | 49.8 |
| 24 | 23.5 | 10.6 | 74.3% | 50.1 |
| 20 | 20.4 | 9.9 | 74.1% | 51.2 |
| designers | 26.1 | 9.1 | | 49.5 |

It costs nothing in agreement or piece count. With the cap at 26, on the 60-mesh evaluation the
most edges glued in one step is 26 (designers 26; before 32) and plugs 11 (designers 9; before
11.5). On eight game models it is 26.5 against the designers' 24 (before 31).

An earlier step in the same direction: the slit penalty was cut from 0.2 to 0.05, which brought
slits to the designers' rate (34% of cuts) and the largest plug from 12 edges to 11.

A harder push on colour boundaries was also tried and dropped. On archive meshes with three or more
colours our nets already had as many single-colour pieces as the designers' (85% against 86%), and
on game models, where a texture covers a body part and not a colour, the push changed nothing.

## What this adds up to

- 90% of cuts shared is out of reach for any method that ranks edges: the ranking is the limit,
  local learning is saturated near 73%, a model of the whole mesh adds about four points, and
  slits cap even a perfect choice of pieces at 85%.
- The tool's default does not explain the designers' nets.
- What a builder feels is set by the pieces, and that can be steered directly. The gluing
  measure now matches the designers; plugs are still two above theirs.
- Still open: a measure of how much two people unfolding the same mesh agree, which would say what
  the real ceiling is.

## Reproducing

    uv run python -I scripts/eval_unfold.py . --n 60                  # automatic against designer, 60 meshes
    uv run --group fit python -I scripts/fit_seam_model.py .          # cross-validated ranking scores
    uv run --group graph python -I scripts/fit_graph_model.py . --models 300 --folds 2 --epochs 120   # section 4

The oracle, stacking, Pepakura read-back and outline-cap experiments were one-off scripts and are
not in the repository.
