# What is left

State on 2026-12-31, after the round recorded in `docs/research.md` section 10.

## Done in that round (kept here until committed and rebuilt)

- Cuts follow the limbs (`PART_PENALTY`), "goes here" marks, 15 mm margin, fold lines hidden
  under 5 degrees.
- Part-namer fitted from the designers' labels; names typed by hand (`parts.json`).
- XD by national Pokedex number; Letter packs in the batch; Pepakura file with piece numbers,
  part names and real tab shapes, opened and printed in Pepakura.
- Seam model refitted (no change); a piece-level measure (`scripts/eval_pieces.py`); trees and
  graph network aimed at pieces.
- A local web page (`scripts/serve.py`): coverage, species pages, live logs.
- **Rebuild `out/batch`**: every net there predates these changes (10 mm margin, old names, no
  marks). The `--letter` route was run from XD only, not from the Stadium 2 ROM.

## Known problems

- **Thin-sheet models are not buildable.** Ho-Oh comes out as 106 pieces: each wing and tail
  feather is a pocket of its own. A feather wants to be one flat piece printed on both sides and
  folded over; the unfolder cannot make that yet.
- **Part names are still partly wrong.** Pikachu and Bulbasaur are fixed. Charmander's legs are
  counted with its body (finding limbs, not naming); Mudkip's gills are "arm" and its head fin
  "Head"; Bulbasaur's bulb tip is "Tail". Across 84 species the namer changed 151 names that were
  not checked by eye, some plainly wrong (Magneton "Right leg", Kangaskhan "Left wing"). Wing is
  named right 30% of the time; neck, hair, spike, fin and horn are not named at all. The namer's
  two thresholds were set on the six models used to judge it.
- **"Goes here" marks inherit wrong names**, can sit close to a small glue number, do not avoid
  fold lines, and are not typed into the Pepakura file. The instructions mention a mark even
  when the sheet had no room for it.
- **Game models still cut more short edges than the designers** (30-33% of cuts under 10 mm
  against 30%) and their two halves are cut less alike (97-98% against 99-100%).
- **Chikorita and Totodile keep a few open edges** after joining (floating eye decals; a hole at
  each hip).
- **Charmander's flame** is a flat card, drawn edge-on in some views.
- **Stadium 2 shiny colours are not read.** The game recolours as it runs; where was not found.
- **Our PDFs are one picture a page** (150 to 200 dpi). The designers' are sharp at any zoom.
- **Pepakura file**: a loose strip has no counterpart (a plain tab is written); the designers'
  label colour is hard to read on blue pieces (`pdo.TEXT_COLOUR`).
- **Nobody has built one of these nets.** Every measure of how hard a net is to build comes from
  a simulation written here.
- **Published agreement was flattered**: `eval_unfold.py` scores meshes the seam model was fitted
  on (73%/76% in-sample, 71%/74% held out). Make it use held-out fold models by default.

## Features to add

- **Fold-over pieces for thin sheets** (the Ho-Oh problem; also leaves, fins, flames).
- **Vector PDFs**: outlines, fold lines and text as vectors over the texture picture.
- **Web page**: range requests for large PDFs; check below laptop width; tie the idle-only XD
  models (`out/batch/xd/*`) to their species now that `xd.dex_of` exists; start a build from the
  page (a species with no net shows only the command today); edit `parts.json` from the species
  page and see the names on the 3D model.
- **Limb finding** where the skeleton lumps limbs with the body (Charmander's legs).
- **Pokemon Stadium 1** models (needs a ROM) and XD effects (flames, particles).
- **The generated-from-artwork route** (TRELLIS in ComfyUI) is on hold: the full run over the
  first 151 was not queued.

## Training and research to do next

- **Switch in the piece-aimed ranking, if it holds up.** `out/research/seam_model_pieces.json`
  with slit penalty 0.15 and branch penalty 1.0 gives +0.02 adjusted Rand, fewer and smaller
  plugs, but mirror agreement falls from 98.4% to 97.3% and valleys are over-cut (2.2 against the
  designers' 1.8). Retune the mirror steer against it, then check on game models.
- **The graph network on pieces** is the closest to the designers' pieces (0.64 against 0.60) but
  brings no build gain beyond more pieces, needs PyTorch and about 10 GB to train (CPU only here:
  the card is an AMD Radeon, torch is CPU-only). Run the full 100 passes with scores saved each
  pass, and all five folds, before deciding. A DirectML or ROCm build of torch would make this
  practical.
- **A human ceiling.** The piece scale has random at 0.4 and the designer at 1 by definition;
  unfolding a few archive meshes by hand in Pepakura would say where a second person lands.
- **Part-namer**: more classes (wing, fin, horn, neck), an independent set of game models named
  by hand (`parts.json` files double as that truth), thresholds set on those.
- **Check the simulation against a real build.** Build one net (Mudkip is 37 pieces on 3 pages)
  and note where it was awkward; adjust what the simulation counts.
- **Tune on more game models.** The piece-size factors were set on eight species; eighteen joined
  meshes are now cached under `out/research/limbs/`.
