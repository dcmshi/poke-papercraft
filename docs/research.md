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
(above) are the evidence to check and improve the naming against; section 10 uses them.

**Writing the Pepakura file.** `pdo.write` follows the format notes in dpethes/pdo-tools and the
values in the designers' own files (including the header key, the MD5 of the edge and face counts
followed by the lock setting, which was confirmed against their Mudkip file). Pepakura Designer 6
opens the result with every piece where it is on our pages, textured, with fold lines.

**Shiny colours.** Pokemon XD keeps a second archive for 35 species with the same model and other
pictures; the same net is printed with those. Stadium 2 has one model per species and recolours
it after loading. A table at 0x3FED000 (16 bytes a species) holds each shiny's shift at +4: a hue
in 64ths of a degree and saturation and lightness in steps of -8 to 8. Every RGBA picture and
palette of the model is put through it texel by texel (to hue, saturation and lightness, shifted,
and back; lightness goes through sixteen curves at 0x95D20; see-through texels and the grey
pictures a material tints are left alone). For eight species (Gyarados, Noctowl, and the Clefairy
and Jigglypuff families) the table holds FFFFFFFF instead and the pictures are replaced whole
from an archive at 0x3FD5000. The table was found by searching for the hue ranges a nickname
picks from, which the community had measured; the arithmetic is in pret/pokestadium
(`src/F420.c`, `src/19840.c`) and the Stadium 2 code, read in disassembly, is the same. 243
species get a shift, 8 a painted set, and Unown none. Checked by eye: Gyarados red, Magikarp
gold, Pikachu orange, Dragonite green with purple wings, Ho-Oh orange-gold with green. Charizard
comes out grey-purple and Lugia's blue turns teal, which is what this game's shift gives and not
what the Game Boy sprites show; this could not be confirmed against the running game.

## 10. A round on the open items (limbs, names, pieces)

**Cuts that follow the limbs, and the limb's name where it joins.** "Pieces are logical parts" was
the one stated rule nothing steered. Where a mesh knows its body parts (`Mesh.part`, models read
from a game), a join across two parts now waits as if its edge scored 2.0 higher (`PART_PENALTY`),
the same way a branching join waits. Means at 170 mm:

| | Nine models tuned on | | Nine never seen | |
|---|---|---|---|---|
| | before | after | before | after |
| Pieces within one body part | 81.4% | 91.8% | 90.2% | 96.5% |
| Triangles in a piece of another part | 6.3% | 1.7% | 3.2% | 1.1% |
| Pieces | 49.2 | 48.3 | 45.3 | 44.9 |
| Plugs | 6.4 | 6.4 | 6.6 | 6.2 |
| Largest plug (edges) | 9.2 | 9.4 | 7.7 | 7.7 |
| Cuts on edges under 10 mm | 29.8% | 29.6% | 33.2% | 33.1% |
| Mirror edges cut alike | 97.6% | 97.1% | 97.7% | 97.9% |
| Cuts closing a piece on itself | 21.3% | 22.8% | 23.5% | 24.1% |

Stronger settings gained little (92.6% at 4.0) and cost more symmetry. Archive meshes carry no
parts and their 60-mesh output is byte-identical on both seeds. Where a named limb joins a piece
of the body (or of a larger part) along 15 mm or more of seam, the sheet says so in small grey
letters near the seam ("Head goes here"), once per limb per piece and only where the words fit
inside the piece clear of its numbers; about 83% of such joins have room. The instructions list
the same joins. The designers themselves do this rarely (see below), so it is an addition.

**Two page settings from the designers' files.** A 15 mm margin (115 of 154 files sampled, A4 and
Letter alike) is now the default; over 18 game models it costs 0.17 pages a model on A4 (4.44 to
4.61) and 0.28 on Letter with the same pieces. No fold line is drawn under 5 degrees
(`HIDE_FOLD_DEG`): 56% of 869 designer files hide no folds at all, and of those that do the
commonest setting is 5 degrees (125 files; 8 degrees in 11). That leaves out 27% of a game
model's fold lines (36% at 8 degrees).

**The designers' typed names, used.** `scripts/part_names.py` reads the text boxes of 839
designer files and reduces each to a part class, a side and whether it marks where another part
goes. 94% of files have words but only 64% name a part; the rest is credits, edge codes and
instructions. Of 4,261 part labels only 20% lie on a piece: the others are headings beside a
group of pieces. A piece is given to the nearest label within 30 mm and kept if it reaches that
label's own piece on the model through the label's other pieces (72% do), which names 6,145
pieces in 484 files. Of the 830 pieces with a label lying on them, 829 carry one part class:
consistent with pieces staying within one part, but weak, since a designer writes one name on a
piece either way. A named part is a median of one piece, so the labels are closer to piece names
than part names. "Goes here" marks are in 62 files (7.4%), 32 of the 109 marks being one phrase
in one family of files.

Gradient-boosted trees on 22 measures of where a group of faces sits and how it is shaped, fitted
on 2,435 groups and scored 5-fold over whole models, name 59% of held-out groups right over eight
classes (leg 75%, head 60%, tail 56%, arm 55%, ear 54%, body 53%, mouth 45%, wing 30%) against
18% for the hand rules given the same groups, 59% again on a second seed, and 81% where the trees
are at least 0.7 sure. The comparison is hard on the rules, which expect whole limbs.
`name_parts` now runs the rules first, lets the trees (`scripts/part_namer.json`) overrule a name
at 0.7 and fill an unnamed part at 0.4, and keeps the largest part as the Body.

| Model | Before | After |
|---|---|---|
| Pikachu | tail called "Head" | "Tail" |
| Bulbasaur | head unnamed | "Head"; the bulb's tip is still "Tail" |
| Gengar | three unnamed parts | two are "Mouth", one still unnamed |
| Squirtle | all right | unchanged |
| Charmander | legs counted with the body, jaw unnamed | unchanged (finding limbs, not naming) |
| Mudkip | gills "front leg 2", head fin "Head" | gills "arm"; no better |

The two thresholds were chosen looking at these six, so they are not an independent test. Across
84 Stadium 2 species 151 of 727 names changed, 118 of them parts that had no name; those were not
checked by eye and some are plainly wrong (Magneton "Right leg"). Names can be typed by hand: a
`parts.json` beside the model (`join_parts.apply_part_names`) renames, swaps or merges parts.

**XD's species numbers.** A battle model carries the game's own species number: 1-251 are
national numbers, 252-276 are empty, 277-411 are the Hoenn species in the order they were made
(Mudkip is 283), and 413 is Bonsly. In 63 of the disc's 459 Pokemon archives the field is left at
0, so those are known only by the archive's name. `xd.py` holds both tables; all 459 archives
resolve to a national number and a name, covering every number from 1 to 386 and 438.

**Letter packs and the Pepakura file, opened and printed.** `batch_generate.py rom --letter` lays
the A4 cuts out again on Letter, as the designers' Letter packs do. The Pepakura file now carries
each piece's build number and part name as text boxes and each tab with its own height and angles
(Pepakura keeps the angle at the far end of the edge first). Pepakura puts anything over the
margin line on a neighbouring sheet, so a file with our margin printed 6 sheets for our 3; the
file's margin is written a millimetre narrower. Printed from Pepakura Designer 6 through
pepakura-cli, Mudkip and Rayquaza on A4 and Letter each give 3 sheets for our 3, with 83 to 91%
of the ink in the same place.

**A refit changes nothing.** Refitted with the current measurements the seam model is the one in
use, tree for tree: archive meshes carry no pictures in `dataset/`, so reading colour from
textures never reached the fit. Refitted with each face's colour read from the designer's own
texture (`fit_seam_model.py --colours`), held-out AUC is 0.879 against 0.879 and nothing in the
nets moves. The steering rules act on the scores after the fit. The model was left as it is.

**The agreement figures were flattered by two points.** `eval_unfold.py` scores meshes the seam
model was fitted on. With every mesh ranked by a model that never saw it, cuts shared is 71% on
the usual 60 (seed 7) and 74% on the other 60 (seed 23), not 73% and 76%; over all 777 meshes the
difference is 2.4 +/- 0.2 points. The build measures are the same either way.

**A measure of pieces.** `scripts/eval_pieces.py` compares our pieces with the designer's as
groupings of faces. Means over 60 meshes, seed 7 / seed 23:

| | Unfolder | Hand rules | Flattest first | Edges ranked at random |
|---|---|---|---|---|
| Adjusted Rand index (1 = same pieces) | 0.60 / 0.61 | 0.49 / 0.49 | 0.41 / 0.40 | 0.40 / 0.39 |
| Variation of information, bits (0 = same) | 1.44 / 1.34 | 2.15 / 2.08 | 2.91 / 2.82 | 2.81 / 2.84 |
| Matched piece overlap | 0.54 / 0.58 | 0.40 / 0.42 | 0.34 / 0.36 | 0.33 / 0.33 |
| Outlines on a designer piece outline | 61% / 65% | 48% / 51% | 30% / 34% | 28% / 29% |

Random ranking through the same merger is the floor: compact pieces of the right size already
score 0.4. The unfolder sits a third of the way from there to the designer. On the thirteen
meshes unfolded by Pepakura, its default scores 0.33 on the adjusted Rand index against the
unfolder's 0.55 and random's 0.38: no nearer the designer's pieces than random ones.

**Learning the pieces.** The same trees fitted to "this edge lies between two of the designer's
pieces" (a slit counts as kept), used as the ranking with slit penalty 0.15 and branch penalty
1.0, against the cut model over 777 held-out meshes: adjusted Rand index +0.020 +/- 0.002, overlap
+0.028, plugs -0.31 +/- 0.06, largest plug -0.52 +/- 0.09 edges, most edges glued in one step
-0.36, cuts shared -2.6 points, mirror edges cut alike 98.4% to 97.3%, and the valley-to-ridge
ratio up to 2.2 (designers 1.8). A small gain in what the builder feels, paid for in symmetry;
not switched in (`out/research/seam_model_pieces.json`). The graph network trained to the same
target (CPU, 60 passes, 17 minutes, about 10 GB) reaches 0.64 on one held-out fifth (trees on
pieces 0.62, cut model 0.60) with 2.8 more pieces a model and no build gain beyond that; it stays
an experiment.

## 11. Names from the skeleton, and thin sheets folded over

**Part names from the skeleton, scored against names typed by eye.** The true name of every
joint's surface was typed for 38 game models from six-view pictures
(`out/research/names/truth.json`): 15 to develop on, 15 held out, and 8 more held out after the
first 15 had prompted four fixes.

| Set | | Right | Wrong | Unnamed | Limbs found whole |
|---|---|---|---|---|---|
| Development (15) | before | 68% | 24% | 8% | 68% |
| | after | 99% | 0% | 1% | 100% |
| Held out (15) | before | 64% | 21% | 14% | 55% |
| | after, code frozen before looking | 76% | 9% | 16% | 96% |
| Second held out (8) | before | 59% | 29% | 12% | 79% |
| | after | 72% | 11% | 18% | 92% |

Limbs went wrong because the body was taken to be the joint carrying most surface, which on
Charmander and Pikachu is the head. `join_parts.skeleton_limbs` reads the tree instead: sibling
branches with like surface on as many joints, one each side, are a left and a right limb; a joint
is body when a fifth of the model hangs off it or a pair of limbs hangs below it; a pair on a
limb with no twin (ears on a head) is split off; a neck that ends in a head goes to the body.
Names follow: a pair on the body is legs where both reach the ground, wings where large and flat,
otherwise arms; the head is the lump with ears or above and before the body; the tail a single
chain behind; nothing is an arm or a leg on a model with no body joint; everything else stays
"Part at ...". The wrong names left are on body plans without an ordinary body (Magikarp's fins as
wings and whiskers as arms, Starmie's points as ears and legs, Onix's boulders) and on fur tufts
(Absol), plus Tyranitar's chest counted with its head; Rayquaza is nearly all unnamed. Neither
game's files carry joint names. Widening the fitted namer did not work: with neck, fin and horn
added those are named right 23%, 13% and 19% of the time held out by model and head falls from
60% to 51%. The designers' labels name single pieces, too few and too alike in position, so the
namer stays at eight classes and is asked only whether a flat pair standing on the ground is a
pair of legs (0.8 sure, set on the development models).

**Thin sheets, folded over.** A feather, a fin, a leaf or a flame is now one flat piece with its
two sides printed side by side, mirrored across a fold, glued back to back. The games store such
parts four ways: a card drawn once and seen from both sides (Ho-Oh's 47 feathers, Butterfree's
wings), a card drawn twice on the same corners (Charmander's flame), a thin closed volume
(Pikachu's tail, up to 1.7 mm thick at 170 mm) and a flat shell turned inside out (nine of
Ho-Oh's wing feathers). Cards are lifted out before joining (`join_parts.lift_cards`), the body
is joined without them, and each is put back whole, trimmed where it enters the body
(`add_cards`); cards do not trim each other, which is where Ho-Oh's pockets of scraps came from.
Thin parts of the joined surface are found by thickness (`thin_sheets`: the surface comes back
within 1.8 mm; Eevee's ears, 2 to 3 mm, stay volumes) and their rim wall is closed
(`seal_sheets`). The unfolder lays front and back flat and joins them across the longest straight
stretch of rim (`unfold.fold_over`); the rim gets no tabs, and a loose card gets a tab on each
side of its root with a numbered blue line on the body where they go. Fold-over pieces are glued
on last and are never plugs.

| Model | Pieces | Fold-over | Pages | Plugs | Largest plug | Pieces too small to handle |
|---|---|---|---|---|---|---|
| Ho-Oh | 109 > 102 | 75 | 5 > 6 | 6 > 3 | 7 > 9 | 39% > 14% |
| Pikachu | 45 > 38 | 1 | 4 > 4 | 8 > 6 | 8 > 6 | 24% > 26% |
| Moltres | 45 > 37 | 5 | 3 > 5 | 8 > 4 | 8 > 8 | 36% > 41% |
| Charmander | 49 > 45 | 1 | 4 > 4 | 5 > 7 | 9 > 10 | 16% > 16% |
| Charizard | 45 > 42 | 3 | 4 > 4 | 8 > 7 | 7 > 7 | 29% > 29% |
| Zapdos | 43 > 53 | 13 | 4 > 4 | 2 > 2 | 9 > 6 | 44% > 30% |
| Lugia | 55 > 57 | 12 | 4 > 4 | 7 > 6 | 8 > 8 | 33% > 33% |
| Butterfree | 35 > 42 | 2 | 3 > 4 | 4 > 5 | 7 > 9 | 46% > 36% |
| Chikorita | 51 > 56 | 3 | 4 > 4 | 6 > 4 | 10 > 10 | 20% > 25% |

Ho-Oh's simulated build now closes (27 body pieces and 75 feathers), though about 25 tail
feathers pass through each other near the root and are printed whole with no slots, and 20 wing
feathers have a guessed root. Models with no sheets come out the same from the unfolder, and the
archive figures are unchanged on both seeds. Not done: cards that cross; a two-sided sheet that
is not flat (Gardevoir's dress) is left as it was; the marks on the body are approximate and
crowd where many feathers meet; the Pepakura file carries the fold and the words but was not
opened in Pepakura. The thresholds were set on the models measured.

## 12. Held-out scoring, the piece-aimed ranking again, and a stricter mirror steer

**Held-out scoring by default.** `eval_unfold.py` and `eval_pieces.py` now rank every archive mesh
with a seam model fitted without it. `fit_seam_model.py` puts each model in one of five folds by a
hash of its id (`eval_unfold.fold_of`) and writes the five fold models beside the model
(`scripts/seam_model_folds.json.gz`, parameters only); `--in-sample` gives the old figures. Held
out, cuts shared is 71% (seed 7) and 74% (seed 23) where 73% and 76% were published.

**The piece-aimed trees, taken further** on 200 development meshes that exclude seed 23's 60.
(a) A fold whose mirror twin cannot follow it is taken back and never made (`mirror_wait`).
(b) Counting a slit as part of a cut in the fit (`--slit-weight`) brings the valley-to-ridge ratio
down only as fast as it gives up the build gains. (c) The best setting found uses two rankings:
the piece model chooses which pieces to join and the cut model which edge between them is folded
(`fold_model`), with slit penalty 0.1, a valley correction of 2.0 (`valley_bias`) and the strict
mirror steer. Over all 777 meshes held out, against the current model:

| | Designers | Current | Current, strict mirror | Two rankings |
|---|---|---|---|---|
| Plugs | 7.05 | 7.20 | -0.02 +/- 0.01 | -0.69 +/- 0.07 |
| Largest plug (edges) | 10.5 | 9.34 | 0.00 +/- 0.02 | -0.62 +/- 0.09 |
| Most edges glued in one step | 27.9 | 24.8 | -0.08 +/- 0.02 | -0.15 +/- 0.08 |
| Mirror edges cut alike | 98.0% | 97.6% | 99.2% (+1.60 +/- 0.22) | 98.7% (+1.07 +/- 0.21) |
| Slits, mean (median) | 35.9% (33.8) | 34.8% (34.0) | 34.8% | 36.3% (36.3) |
| Valleys cut / ridges cut, mean (median) | 1.79 (1.79) | 1.79 (1.79) | 1.79 | 1.77 (1.72) |
| Cuts on edges under 10 mm | 38.5% | 37.4% | +0.01 | -0.24 +/- 0.07 |
| Pieces under 4 cm2 or 8 mm wide | 24.3% | 25.0% | -0.06 | -1.62 +/- 0.25 |
| Triangles with two or more cut edges | 17.6% | 16.9% | +0.04 | +0.18 +/- 0.05 |
| Adjusted Rand index | | 0.58 | 0.58 | 0.59 |
| Cuts shared | | 70.8% | 70.8% | -2.5 +/- 0.1 |

On 25 game models the two rankings give plugs -0.04 +/- 0.25, largest plug +0.12 +/- 0.37 and
mirror +0.96 +/- 0.22; the strict mirror steer alone gives mirror +1.42 +/- 0.26 (97.1% to 98.5%)
with plugs and largest plug unchanged within noise.

**The two rankings were not switched in.** The build gain is real on archive meshes but absent on
game models; the valley correction it needs is as large as the short-edge penalty and still
leaves the ratio's median low (1.65 and 1.69 on the two seeds against the designers' 1.82 and
1.79); slits by median move away from the designers; and it needs a second tree model.

**The strict mirror steer was switched on** (`MIRROR_WAIT = inf`). Medians of 60, held out:

| | Seed 7: designers | before | after | Seed 23: designers | before | after |
|---|---|---|---|---|---|---|
| Mirror edges cut alike | 99.0% | 97.5% | 99.2% | 99.4% | 98.9% | 99.6% |
| Pieces | 44 | 42 | 42 | 43 | 40.5 | 40.5 |
| Plugs | 7 | 7 | 7 | 6 | 6 | 6 |
| Largest plug (edges) | 9.5 | 9 | 9 | 10 | 9 | 9 |
| Pieces under 4 cm2 or 8 mm wide | 22.6% | 22.2% | 22.2% | 20.6% | 20.4% | 20.4% |

**Marks where a feather attaches.** One feather's tabs share a label, a number with no room beside
its line is led away by a thin line, lines that crowd one spot are ringed with one list, and a
number with no room on the piece goes to the instructions. On Ho-Oh 90 of 127 labels lay on
another before and none do now; its tail base (about 27 feathers in 25 mm) is one ring and a
list. The rows of ticks on some outlines were white gaps in the colour bleed, now gone.

**All eighteen game nets rebuilt and their Pepakura files opened.** Pepakura Designer 6 stopped
(an access violation) on 7 of the 18 files. Two causes, both from joined game models: three
triangles on one edge, and two triangles on an edge facing opposite ways. `pdo.two_faces_an_edge`
now gives the extra triangles corners of their own there, keeping every fold; all 18 open and
print. Pepakura printed one sheet more than our PDF for several, from two causes found by
writing files with only some of a net's pieces. It puts a piece on a neighbouring sheet unless
more than 2 mm of its printable area lie beyond it, so the file's margin is now 3 mm narrower
than ours (1 mm and then 2 mm each left one piece over the line). And it steps from sheet to
sheet by its own size for a named page, which for Letter is 216 x 279 mm: stepped by 279.4, the
third row of sheets spilt (`pdo.PAGE_STEP`). On Pepakura's own pages a fold-over piece is two
mirrored halves across a dashed fold with no tabs on its free outline; its label is now two short
lines, since "fold over, glue back to back" ran across neighbouring feathers.

## 13. Fans and slots, body plans, vector pages, Stadium 2's shinies

**Fans, merged sheets, slots and curved sheets.** Ho-Oh's 25 tail feathers all start within 7 mm
of one spot and cross in 178 pairs, too many to slot. They are now made as a paper modeller makes
a tassel (`join_parts.fan_cards`): feathers whose middle lines stand far enough apart to clear
each other beyond half their length are strung into chains no wider than 60 degrees, and each
chain is one flat fan with the feathers as lobes, joined from the root to where they clear and
trimmed along the line half-way between neighbours. The tail is 10 pieces (8 fans, 2 single
feathers) where it was 25. The pieces still cross each other at the hub in 28 pairs; these and
any other crossing sheets get slots (`sheet_slots`, `Mesh.sheet_slot`), each sheet cut from its
own outline to the middle of the crossing, drawn in red. Pidgeot's long feathers are rows of thin
boxes, some inside out; `merge_sheets` makes sheets that run flat into each other one sheet.
Gardevoir's dress is two thin curved panels (flatness 0.70 and 0.74); with `SHEET_FLAT` lowered
from 0.8 to 0.65 each is one fold-over piece whose two sides are cut to their own curve and glued
rim to rim, not mirrored strips, because the join leaves the two sides with different triangles.

| Model | Pieces | Fold-over | Pages | Plugs | Largest plug | Closure gap mm |
|---|---|---|---|---|---|---|
| Ho-Oh | 102 > 87 | 75 > 60 | 6 > 7 | 3 > 5 | 9 > 8 | 0.03 > 0.34 |
| Pidgeot | 76 > 55 | 38 > 17 | 4 > 5 | 5 > 4 | 9 | 0.002 |
| Gardevoir | 50 > 35 | 0 > 2 | 3 | 6 | 9 | 0.002 > 0.001 |

Fourteen other game models are unchanged on every measure, and the archive figures are identical
on both seeds. (In the rebuilt batch, with the mirror steer and the size cap below, Ho-Oh is 85
pieces on 5 pages.) Not done: Ho-Oh's 50 wing feathers are still one piece each; the fan pieces
interleave at the hub and their feathers are tapered toward the root; Chikorita's leaf is no
better caught; open edges on Chikorita, Ho-Oh's left wing root and Zapdos are as they were. The
thresholds were set on the models measured.

**A long model is not sized by its height.** Zigzagoon's ten pages came from sizing: at 170 mm
tall it is 294 mm long with 1729 cm2 of surface (Mudkip has 307). Sized to 240 mm on its longest
side it is 7 pages, to 200 mm 5 pages, with cuts on edges under 10 mm rising from 28% to 41% and
51%. `join_parts.fit_height` now holds a model to 240 mm on its longest side.

**Part names, third round: body plans, and what the rules do on models they have not seen.**
Truth was typed for 40 more game models in three batches (16, 12, 12), each before the code was
run on it, making 78. The skeleton rules now tell body plans apart before naming limbs. Five or
more like branches off one joint with one on the middle line are a fan: the points of a star
where they stand all round, so many tails where they all lie behind the body. A legless model
whose tail is a sheet on edge is a fish and its flat pairs are fins. A legless model with a chain
of lumps is a serpent whose chain is "Body" and "Body segment n". A wing must start on the upper
back or rise above it and needs legs or arms on the model. An arm is not a card, a whisker, a
ribbon or larger than the body; a head is not a jaw under a large body.

| Set (right / wrong / unnamed %) | Before | Scored unseen | After developing on it |
|---|---|---|---|
| 38 models of the earlier rounds | 6 to 11 wrong where held out | | 99/0/1, 93/0/7, 89/0/11 |
| New (16) | 54 / 23 / 23 | 58 / 17 / 25 | 92 / 1 / 7 |
| Check (12) | 67 / 20 / 14 | 68 / 24 / 8 | 77 / 3 / 20 |
| Last unseen (12) | 56 / 21 / 23 | 59 / 17 / 24 | (not developed on) |

So the rules fix what they are shown, and each fresh dozen of unusual body plans (cannons,
tentacles, three heads, a crest read as ears) brings new mistakes at about one name in six; under
5% wrong on unseen models was not reached. More part classes were tried three ways on the 713
parts of these models: trees fitted on the game truth held out by model (58% right, 36% wrong
with thirteen classes; fin, horn, hair and spike named right 19 to 42% of the time), a second fit
that only refines what the rules left unnamed (1 to 3 points more right for 2 to 6 points more
wrong), and the designers' labels with look-alike classes merged (47 to 49% wrong on game
parts). None was built in. The web page's editor remains the way to correct a name.

**Vector pages.** `scripts/pdfpage.py` writes the pages as PDF operators with no new dependency.
`render()` draws through a pen that feeds the page picture, the PDF page, or both, so one layout
serves both. Each texture is one image; a triangle shows it through a clipping path grown by
0.1 mm, placed by the affine map of its three corners. The bleed is the strip inside each outline
edge mirrored outwards, 1.2 mm everywhere; the picture's bleed grows in squares and reaches about
1.7 mm on slanted edges. Text uses the TrueType font PIL draws with, embedded. Against the 150
dpi pictures of Charmander and Ho-Oh: strict ink overlap 93.5 to 98.3% a page, the difference
being the bleed on slanted edges; within one pixel 98.3 to 99.5% of the picture's ink is in the
vector page. Sizes for four PDFs: Mudkip 2.10 MB to 0.60 MB, Ho-Oh 6.51 MB to 1.20 MB; a whole
run 5.1 s to 3.1 s and 18.0 s to 9.2 s. Parsed without repair by PyMuPDF and strictly by pypdf,
A4 and Letter. Textures are marked for interpolation, as Pepakura's prints are.

**Notes in the Pepakura file.** `pdo.write(notes=...)` types each "goes here" mark and each
seat-line number where the lineless pages have them, 6 pt, kept 3 mm inside the sheet's printable
area. After the rebuild all 36 files (eighteen nets, A4 and Letter) open in Pepakura Designer 6
and print the same number of sheets as ours. The instructions record whether each mark was
printed and otherwise name the tab numbers along the join.

**Words and labels.** A fold-over piece is now told apart from the net
(`unfold.fold_over_kinds`): "halves" where no side is cut inside and every cut rim edge, mirrored
in the fold, lies within 1.5 mm of its other copy; "darts" where a side has a cut glued to
itself; "sides" where the outlines differ with nothing to close. Gardevoir's two dress pieces are
"darts" (7 and 8 darts) and say "close the darts, glue back to back"; Ho-Oh's 60 fold-over
pieces, fans included, are "halves" (worst mirror error 0.87 mm). Glue numbers had no rim and
could not be read on red, dark blue or near-black textures; every word and number now has a
0.3 mm white rim, the same in pictures and vector pages, at no cost in marks placed on Ho-Oh.
Text boxes in the Pepakura file take their colour from what lies under them: the designers' blue
where its WCAG contrast is 2.5 or more, otherwise near-black or white (Ho-Oh 101 / 67 / 73 of
241). The cover has a legend for blue dashed, blue numbered and red lines, and the instructions
mention slots. Not checked: the files were not opened in Pepakura after this change, and no real
shiny or Gyarados-dark texture was looked at (only inverted textures).

**Builds that do not disturb the net on the page.** `batch_generate.py rom --out DIR` writes
somewhere other than `out/batch`; the server builds each net under `out/serve_build/` and renames
it into place when whole (copying over the old net, kept in `out/serve_backup/`, where Windows
will not rename), and records the names each build read so names saved mid-build stay flagged.
Tested with builds that only write files; not yet run with a real ROM and Blender.

**The crash.** One long batch died with an illegal instruction (0xC000001D) in the Python process
while joining its twelfth species. Memory does not grow across species (about 200 MB), Windows
kept no record because Git Bash suppresses the fault report, and the machine's System log shows
recurring corrected machine-check errors on one core of its i9-13900KF, none at the time of the
crash. Cause unproven. The batch and the server's builds now run with faulthandler, and the
server puts a net back as it was when a build is cancelled or fails.

## 14. The graph network on pieces, all five folds

Section 10 tried the whole-mesh network on pieces with two folds of 300 models. This is the full
run: fitted to "this edge lies between two of the designer's pieces" on the five hash folds
(`eval_unfold.fold_of`), 100 passes a fold, with a tenth of each fold's training models set aside
to choose the pass (kept: 90, 95, 85, 100, and 80 for the last fold, which was stopped short when
another program took the machine's memory and was still gaining about 0.001 AUC every five
passes). A pass takes 10.7 s on CPU and about 2 GB, with the training meshes held as four graphs
whose gradients are summed. Validation AUC is 0.883 to 0.894.

**Archive, all 777 meshes held out, at the current model's number of pieces** (`@pieces=current`
remakes a net with other `tri_per_piece` until the counts match). Differences are paired, with
their standard error.

| | Designers | Current | Graph, current steering | Graph, slit 0.1, valley bias 2.5, no branch penalty |
|---|---|---|---|---|
| Adjusted Rand | | 0.58 | 0.63 | 0.61 |
| Matched overlap | | 0.54 | 0.59 | 0.59 |
| Cuts shared | | 70.8% | −0.04 ± 0.21 | −0.83 ± 0.21 |
| Plugs | 7.05 | 7.18 | −0.42 ± 0.07 | −0.66 ± 0.07 |
| Largest plug (edges) | 10.5 | 9.34 | −1.00 ± 0.10 | −0.61 ± 0.10 |
| Most edges glued in one step | 27.9 | 24.7 | −0.82 ± 0.09 | −0.41 ± 0.09 |
| Mirror edges cut alike | 98.0% | 99.23% | −0.12 ± 0.07 | −0.14 ± 0.07 |
| Slits | 35.9% | 34.8% | 39.0% | 35.9% |
| Valleys to ridges cut | 1.79 | 1.79 | 2.27 | 1.77 |
| Branching | 6.17% | 5.92% | 4.29% | 6.04% |
| Small pieces | 24.3% | 24.9% | −2.55 ± 0.28 | −3.28 ± 0.27 |

With the steering as it stands the network's nets are easier to build but drift from the
designers on slits, valleys and branching. The three steers in the last column were set on the
200 development meshes of section 12 to bring those back; on the other 577 the gains hold (plugs
−0.60 ± 0.08, largest plug −0.56 ± 0.12, gluing −0.44 ± 0.10; slits 36.3% against the designers'
36.5%, valleys to ridges 1.76 against 1.78). Without matching the piece count the network makes
1.5 to 1.7 more pieces a model with nearly the same differences, so the gain is not bought with
pieces. Flat edges cut rise to about 21% (designers 17.9%, current 15.0%).

**Game models** (27 joined meshes, the five networks averaged, none having seen one), same
setting, same piece count: plugs −0.07 ± 0.37, largest plug −0.04 ± 0.39, most edges glued in one
step −0.15 ± 0.40, mirror +0.13 ± 0.22, pieces within one body part −0.4 ± 0.65, cuts on edges
under 10 mm +0.9 ± 0.5. Nothing moves beyond noise, as with the piece-aimed trees of section 12;
with 27 models a gain of the archive's size (0.6 of a plug) would not show clearly either way.
One network in place of five costs 1.9 points of pieces within one body part.

**So it is available and off.** The network is 395,000 weights (1.6 MB a fold) and
`scripts/graph_rank.py` runs it with numpy alone, matching PyTorch to 5e-7, in about 0.1 s a mesh
(a whole `unfold()` with five networks takes under half a second). `unfold(graph_model=...)` and
`unfold.py --graph-model FILES` rank by it with the steering above; the default is unchanged.
The weights are fitted to the designers' nets and stay under `out/research/`. Not done: the last
fold's remaining 20 passes, and `eval_unfold.py` on two seeds for the new path.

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
- Pieces can be measured directly: the unfolder is at 0.6 on a scale where random is 0.4 and the
  designer 1, and aiming the learning at pieces moves that by 0.02 (trees) to 0.04 (graph network).
  On archive meshes the graph network also saves about half a plug a model; on game models
  neither shows a gain, so neither is the default (sections 12 and 14).
- Next (see TODO.md): a ranking gain that shows on game models, which have no designer's net to
  tune on, and a net built on paper, since every measure here comes from a simulation.

## Reproducing

    uv run python -I scripts/eval_unfold.py . --n 60                  # automatic against designer, 60 meshes, held out
    uv run python -I scripts/eval_unfold.py . --n 60 --in-sample      # the old, flattered figures
    uv run --group fit python -I scripts/fit_seam_model.py .          # cross-validated ranking scores
    uv run --group graph python -I scripts/fit_graph_model.py . --models 300 --folds 2 --epochs 120   # section 4
    uv run python -I scripts/eval_pieces.py . --n 60 --seed 7 --nets current,hand,flat,random      # section 10
    uv run --group graph python -I scripts/fit_graph_model.py . --folds 5 --epochs 100 --every 5 --patience 30 --target pieces --name graph_full --threads 8 --blocks 4   # section 14, about 85 minutes
    uv run python -I scripts/eval_pieces.py . --within pepakura --nets current,random,pepakura
    uv run --group fit python -I scripts/fit_seam_model.py . --nets 0 --out out/research/seam_model_cuts.json
    uv run --group fit python -I scripts/fit_seam_model.py . --nets 0 --target pieces --out out/research/seam_model_pieces2.json
    uv run python -I scripts/eval_pieces.py . --n 1000 --nets "current,current@wait=0,folds=out/research/seam_model_pieces2.json@slit=0.1@wait=inf@fold=out/research/seam_model_cuts.json@valley=2"
    uv run --group fit python -I scripts/part_names.py .                                           # the designers' labels

The oracle, stacking, Pepakura read-back and outline-cap experiments were one-off scripts and are
not in the repository.
