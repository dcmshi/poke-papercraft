# What is left

State on 2026-12-31. Background and numbers are in `docs/research.md`.

## Known problems

- **Thin-sheet models are not buildable.** Ho-Oh comes out as 106 pieces: each wing and tail
  feather is a pocket of its own. A feather wants to be one flat piece printed on both sides and
  folded over; the unfolder cannot make that yet.
- **Part names are guesses.** The limbs come from the game's skeleton and are found well, but a
  name can be wrong (Pikachu's tail is called "Head", Bulbasaur's head is unnamed, Charmander's
  legs are counted with its body).
- **Game models still cut more short edges than the designers** (32% of cuts under 10 mm against
  30%) and their two halves are cut less alike (95% against 100%), because joining the parts
  leaves the halves not quite identical.
- **Chikorita and Totodile keep a few open edges** after joining (floating eye decals; a hole at
  each hip).
- **Charmander's flame** is a flat card, drawn edge-on in some views.
- **Stadium 2 shiny colours are not read.** The model files hold one set of pictures; the game
  recolours as it runs and where was not found.
- **Our PDFs are one picture a page** (150 to 200 dpi). The designers' are sharp at any zoom.
- **Nobody has built one of these nets.** Every measure of how hard a net is to build comes from
  a simulation written here.

## Features to add

- **Fold-over pieces for thin sheets** (the Ho-Oh problem; also leaves, fins, flames).
- **Cuts that follow the limbs.** `Mesh.part` is known for game models; the "pieces are logical
  parts" rule is the one designers state most and the only one not steered. Add it to the merging
  the way colour boundaries are, and measure with "pieces within one body part".
- **"Goes here" marks**: where a limb joins the body, print the limb's name on the body piece, as
  the designers do ("Head goes here").
- **Part names typed by hand**: a way to give or correct names (a small JSON beside the model).
- **Pepakura file**: write the piece numbers and part names as text boxes, and tab side to match
  our tabs; open and print one on A4 to confirm the page breaks.
- **XD in the batch by Pokedex number**: a table from XD's species numbers and archive names to
  national numbers, so covers and reports get real names (32 Gen 1-2 archives have no number).
- **Pokemon Stadium 1** models (not started) and XD effects (flames, particles).
- **Letter-size packs in the batch**, and margins of 15 mm and fold lines hidden under 8 degrees,
  as the designers' files have.
- **The generated-from-artwork route** (TRELLIS in ComfyUI) is on hold: the full run over the
  first 151 was not queued.

## Training and research to do next

- **Use the designers' typed part names.** 94% of their files carry them (`pdo.parse` keeps them
  in `unfold["texts"]`). Tie each label to the piece under it, then: (1) measure how often a
  designer's piece stays within one named part; (2) score `join_parts.name_parts` against real
  names; (3) fit a part-namer from position, size and symmetry instead of hand rules.
- **A whole-mesh model of the cuts.** The graph network shares 74% of cuts with designers against
  70.5% for the trees (`scripts/fit_graph_model.py`). Worth building in only if it also improves
  the build measures; try it as a second opinion on which faces share a piece, not on single
  edges. Train on all 629 models with early stopping at about 100 passes.
- **Aim learning at pieces, not edges.** Build difficulty depends only on which faces share a
  piece. Predict the grouping (a segmentation) and compare with the designers' pieces by overlap,
  not by shared cuts, of which a third are arbitrary slits.
- **A human ceiling.** The archive has no two independent unfolds of one mesh. Unfolding a few
  archive meshes by hand in Pepakura would say how much two people agree.
- **Refit the seam model** now that colour boundaries are read from textures and pieces are
  steered by rules; the fit predates both.
- **Check the simulation against a real build.** Build one net (Mudkip is 39 pieces on 3 pages)
  and note where it was awkward; adjust what the simulation counts.
- **Tune on more game models.** The piece-size factors for game models were set on eight species.
