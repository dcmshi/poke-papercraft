# Research notes: matching the designers' cuts

What was tried to bring the automatic unfolder closer to the Paperpokés designers' own nets, what
each test showed, and what was changed as a result. Numbers are from the archive in `dataset/`
(not in this repository; rebuild it with `scripts/extract_models.py`). Last updated 2026-12-31.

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

**Plugs.** Two changes, both measured on 40 meshes with the designers' nets put through the same
build simulation:

| | Designers' nets | Our nets |
|---|---|---|
| Plugs, building whichever piece shares most glue with what is built | 9.3 | 11.0 |
| Plugs, never gluing on a piece that walls a neighbour in when another will do | 7.2 | 7.3 |
| Largest plug (edges), with that order | 9.1 | 10.5 |
| Largest plug, after cutting the largest closing piece in two while it is over 9 edges | | 9.4 |

Most of the plug gap was the order pieces were built in, not the nets: a better order takes a
fifth to a third of the plugs off both. That order is now what `assemble.build_order` gives, so
the printed instructions follow it. What was left, the size of the largest closing piece, is
handled by cutting one fold of that piece (`MAX_PLUG` in `scripts/unfold.py`), at a cost of half
a piece a model. On the 60-mesh evaluation: plugs 7 (designers 7), largest plug 9 (designers
9.5), cuts shared unchanged at 73%. On eight game models: plugs 6.5 against the designers' 8,
largest plug 9.3 against 7.9.

An earlier step in the same direction: the slit penalty was cut from 0.2 to 0.05, which brought
slits to the designers' rate (34% of cuts) and the largest plug from 12 edges to 11.

A harder push on colour boundaries was also tried and dropped. On archive meshes with three or more
colours our nets already had as many single-colour pieces as the designers' (85% against 86%), and
on game models, where a texture covers a body part and not a colour, the push changed nothing.

## 6. What designers say a good template does

Agreement with one designer's cuts turned out to be a poor target (it did not move while the nets
got easier to build). So the question was turned round: what do designers and builders say a good
template does, and can each rule be measured? A search of designers' own guidance and of the
unfolding literature gave the rules below. "Read" means the source was read in full; "relayed"
means it was read through a summarising fetch, so the wording is second-hand.

| Rule | Who says it | Measured as |
|---|---|---|
| Unfold symmetrically: the two halves get mirrored pieces | Black Owl Studio's Pepakura tutorial, A. Poddar's guide, Make: (all relayed); Pepakura has a tool for it | Mirror edges cut alike |
| Close the model somewhere flat and out of sight (feet, underside, back) | Paperpokés FAQ: "If the model has nice flat feet, we try to make the closing point there" (read); Gedelgo's notes (relayed) | Last piece: share facing down; sharpest fold in it |
| Start at the head and work towards what shows least | Paperpokés ("start with head, make arms, tail, body then feet", read); Takahashi et al. 2011, where hints to glue sharp edges first cut build time (read) | Build order runs from the top |
| No tiny or narrow pieces | Mitani and Suzuki 2004: "we do not want narrow or tiny, difficult-to-handle pieces" (read); Black Owl (relayed) | Pieces under 4 cm2 or 8 mm wide |
| Strips, not branching blobs | Mitani and Suzuki: "smooth and wide" strips (read); Gedelgo, Make: (relayed) | Triangles where a piece branches |
| Cut lines run smoothly | Mitani and Suzuki smooth cut lines "to make it easy to cut out parts ... and to paste them" (read) | Triangles with two or more cut edges |
| Fold flat edges, cut sharp ones; valleys before ridges | Blender's paper-model exporter weighs a valley twice a ridge (source read); Mitani and Suzuki (read) | Valleys cut / ridges cut; flat edges cut |
| A tab needs room | Straub and Prautzsch: tabs need "a minimum size to guarantee the stability of the glue joints" (read); 5 mm tabs in Black Owl and Paper-replika (relayed) | Cuts on edges under 10 mm |
| Matching edges are easy to find | Takahashi et al.'s distance term between the two copies of a cut edge (read) | Runs of edges where two pieces meet |
| Seams away from the viewer | Gedelgo: tabs "opposite to the main viewing direction" (relayed) | Seams underneath, against chance |
| Pieces are logical parts (head, limb, ear) | Mitani and Suzuki, Korpitsch et al. 2020 (read); Poddar, Black Owl (relayed) | Not measured: the meshes carry no part labels |

The thresholds (4 cm2, 8 mm, 10 mm) are choices made here, not figures from the sources. Not
found: any designer statement that seams should follow colour boundaries, and any Paperpokés guide
to unfolding as such (their evidence is the FAQ and comments on building). The only controlled
evidence on build time is Takahashi et al.'s two small studies on one 128-face model.

`scripts/eval_unfold.py` now prints these beside the net measurements. On 60 archive meshes
(medians), the designers' own nets and ours:

| | Designers | Ours | |
|---|---|---|---|
| Mirror edges cut alike | 99.0% | 97.2% | behind |
| Pieces under 4 cm2 or 8 mm wide | 22.6% | 33.3% | behind |
| Triangles where a piece branches | 6.0% | 9.4% | behind |
| Triangles with two or more cut edges | 17.2% | 20.7% | behind |
| Cuts on edges under 10 mm | 36.5% | 40.5% | behind |
| Runs of edges where two pieces meet | 1.05 | 1.08 | level |
| Valleys cut / ridges cut (over 30 degrees) | 1.82 | 1.79 | level |
| Last piece: share facing down | 27.8% | 26.5% | level |
| Last piece: sharpest fold in it | 75 degrees | 56 degrees | ahead |
| Flat edges cut (under 10 degrees) | 19.3% | 15.0% | they cut more flat edges than the rule says |
| Seams underneath, against chance | 0.97 | 0.97 | neither hides seams underneath |

Two of the stated rules are not what these designers do: they do not push seams underneath, and
they cut a fifth of nearly flat edges. On the rest their nets do follow the rules, and ours fall
short on five: symmetry, small or narrow pieces, branching, jagged cut lines and cuts on short
edges. Those five are the targets that replace agreement.

## 7. Steering to those rules

Three steers were added to the merging that builds pieces, and two settings changed
(`scripts/unfold.py`):

- **Both halves alike** (`MIRROR`): where the model has two like halves, an edge and its mirror
  twin are scored alike, and when one is folded the other is folded straight after.
- **Strips, not blobs** (`BRANCH_PENALTY`): a join that would give a triangle its third fold waits
  as if its edge scored 0.7 higher. Fewer branches also means fewer triangles sticking out with
  two cut edges.
- **Nothing too small to handle** (`SMALL_PIECE`): a piece under 2 cm2 or 8 mm across is joined
  to a neighbour, still within the outline cap.
- A cut counts as short under 10 mm, not 5 (`SHORT_EDGE_MM`), and pieces aim at 13 triangles,
  not 14.

Tuned on 40 archive meshes; then measured on the usual 60 (which include those 40) and on 60
others drawn with a different seed, which the tuning never saw. Medians:

| | Designers | Before | After | Designers (other 60) | After (other 60) |
|---|---|---|---|---|---|
| Mirror edges cut alike | 99.0% | 97.2% | 97.9% | 99.4% | 99.1% |
| Pieces under 4 cm2 or 8 mm wide | 22.6% | 33.3% | 22.2% | 20.6% | 22.1% |
| Triangles where a piece branches | 6.0% | 9.4% | 6.0% | 5.8% | 5.3% |
| Triangles with two or more cut edges | 17.2% | 20.7% | 17.2% | 16.4% | 16.3% |
| Cuts on edges under 10 mm | 36.5% | 40.5% | 36.1% | 32.3% | 31.9% |
| Plugs | 7 | 7 | 6 | 6 | 6 |
| Largest plug (edges) | 9.5 | 9 | 9 | 10 | 8.5 |
| Most edges glued in one step | 26 | 26 | 26 | 26 | 26 |
| Pieces | 44 | 41.5 | 42 | 43 | 41.5 |
| Cuts shared with the designer | | 73% | 73% | | 76% |

All five rules now sit at the designers' own figures, on meshes the tuning saw and on meshes it
did not, with the build measures held.

**Game models were being built too small.** On the eight game models the same steers left two
thirds of cuts on edges under 10 mm (the designers of those species: 30%). The cause was size,
not cutting: the designers build these species 153 to 200 mm tall and the pipeline built them at
110 mm. At 170 mm (now the default for models read from a game):

| Eight game models (means) | Designers | At 110 mm | At 170 mm |
|---|---|---|---|
| Cuts on edges under 10 mm | 29.8% | 67.2% | 37.0% |
| Pieces under 4 cm2 or 8 mm wide | 31.2% | 42.5% | 27.3% |
| Triangles where a piece branches | 6.9% | 8.0% | 7.6% |
| Triangles with two or more cut edges | 20.8% | 19.8% | 21.2% |
| Pieces | 53 | 42 | 50.5 |
| Plugs | 8 | 5.3 | 6.5 |
| Most edges glued in one step | 24 | 27 | 26 |

Building at the designers' size also turned up a triangle pinched shut by the join step
(`join_parts.mend_slivers`), which is now dropped.

## 8. What the rebuilt nets looked like, and two fixes outside the cutting

Looking at the rebuilt nets showed what the measures did not: needle-thin triangles and knots of
tiny ones along the lines where a game model's parts were joined, and pages mostly empty.

**Fiddly triangles from joining.** Across four game models at 170 mm, joining took triangles
lower than 1.5 mm from 20 to 216 and edges under 3 mm from 23 to 149, most of them made by the
closing steps after the join lines had been simplified. A last pass (`join_parts.tidy`) now
collapses edges under 3.5 mm and the shortest edge of any triangle lower than 1.75 mm, wherever
that neither turns a neighbour over nor pinches the surface:

| Four game models | As stored | Joined, before | Joined, after |
|---|---|---|---|
| Triangles lower than 1.5 mm | 20 | 216 | 42 |
| Triangles under 6 mm2 | 20 | 183 | 30 |
| Edges under 3 mm | 23 | 149 | 32 |
| Open edges, edges with three sheets | | 0, 0 | 0, 0 |

**Page layout.** Pieces were laid in rows by height, which left most of a page empty once
pieces were large. They are now packed into the free rectangles of each page, turned a quarter
where that fits better (`unfold.layout`). Pikachu went from 5 pages to 4 and Squirtle from 5 to
4 with the tidy pass and the packer together.

Not fixed: a model made of thin sheets (Ho-Oh's wing and tail feathers) still comes out as over
a hundred small pockets. Each feather wants to be one flat piece printed on both sides and
folded over, which the unfolder has no way to make yet. Paperpokés made no Ho-Oh to compare with.

## 9. What a Paperpokes pack holds, and the part names in it

A pack (Mudkip, A4 and Letter) against what is written here: the same pair of PDFs with and
without fold lines; a cover page; colour run past the outlines; the Pepakura file; shiny colours
as further PDFs; and part names typed on the sheets. The Letter pack is the A4 one laid out
again: same model, same cuts, same 61 pieces, same 170 mm height.

**The designers' files carry part names.** In 145 files, 94% have words typed on the sheets, a
median of 15 a file: "head", "tail", "body", "left arm", "right leg", "left ear". Each has a place
on the page, so it can be tied to the piece under it. `scripts/pdo.py` now keeps them
(`unfold["texts"]`). That is body-part labelling for hundreds of models, which section 6 could not
measure for lack of it. It has not been used yet.

**Part names for game models.** Both game readers now give each triangle the skeleton joint it
hangs from, and `join_parts.limb_groups` gathers joints into limbs by the skeleton's own tree: the
body is the joint carrying most surface with the joints above it, and every other joint belongs to
the limb it hangs off that line by (upper arm, forearm and hand are one limb). The limb survives
joining (`Mesh.part`), and `join_parts.name_parts` names it from where it sits: mirrored twins are
ears, arms or legs by height, the highest sizeable single one is the head, one behind the body is
the tail. The name is printed under each piece's number and in the instructions.

| Model | Limbs found and named |
|---|---|
| Squirtle | Body, Head, Tail, two arms, two legs: all right |
| Pikachu | Body, two arms, two ears, two legs; its tail is called "Head" |
| Gengar | Body, Tail, two arms, two legs, and two unnamed parts at the front |
| Charmander | Head, Body, two arms; the legs are counted with the body and the tail is unnamed |
| Bulbasaur | Body, four legs, Tail; its head is "Part at the bottom front" |
| Mudkip (XD) | Body, four legs, Tail, Head, and unnamed parts |

The limbs are found well; the names are guesses from position and are wrong where a body plan is
unusual (a head carried low, a tail held high). Where a model has no skeleton to go by, its
separate shells are used as the parts instead, which is coarser. The designers' typed labels
(above) are the evidence to check and improve the naming against, and have not been used yet.

**Writing the Pepakura file.** `pdo.write` follows the format notes in dpethes/pdo-tools and the
values in the designers' own files (including the header key, the MD5 of the edge and face counts
followed by the lock setting, which was confirmed against their Mudkip file). Pepakura Designer 6
opens the result with every piece where it is on our pages, textured, with fold lines.

**Shiny colours.** Pokemon XD keeps a second archive for 35 species with the same model and other
pictures; the same net is printed with those. Stadium 2's model files hold no second set of
pictures and no palettes (Gyarados's file is blue throughout), so that game recolours as it runs.
Where it does so was not found.

## What this adds up to

- 90% of cuts shared is out of reach for any method that ranks edges: the ranking is the limit,
  local learning is saturated near 73%, a model of the whole mesh adds about four points, and
  slits cap even a perfect choice of pieces at 85%.
- The tool's default does not explain the designers' nets.
- What a builder feels is set by the pieces and the order they go on in, and both can be
  steered directly. The gluing measure and plugs now match the designers'.
- Cuts shared with a designer is a poor target: it did not move while the nets got easier to
  build, and much of it is the arbitrary choice of slits. It is kept as a check against drift.
- Measured by what designers say a good template does, the automatic nets now sit at the
  designers' own figures on archive meshes. Game models still cut more short edges than the
  designers (37% against 30%).
- Next (see TODO.md): better part names, checked against the designers' typed labels; cuts that
  follow the limbs; and a net built on paper, since every measure here comes from a simulation.

## Reproducing

    uv run python -I scripts/eval_unfold.py . --n 60                  # automatic against designer, 60 meshes
    uv run --group fit python -I scripts/fit_seam_model.py .          # cross-validated ranking scores
    uv run --group graph python -I scripts/fit_graph_model.py . --models 300 --folds 2 --epochs 120   # section 4

The oracle, stacking, Pepakura read-back and outline-cap experiments were one-off scripts and are
not in the repository.
