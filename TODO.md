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
- Since then: names from the skeleton, fold-over pieces, builds and a part-names editor on the
  web page.
- Held-out scoring by default, the strict mirror steer, readable attachment marks, and all
  eighteen game nets rebuilt with their Pepakura files opened in Pepakura. The `--letter` route was run from XD only, not from the Stadium 2 ROM.

## Known problems

- **Fold-over pieces** (research.md section 11): cards that cross get no slots (Ho-Oh's tail
  fan, about 25 feathers through each other); 20 of Ho-Oh's wing feathers have a guessed root;
  curved two-sided sheets (Gardevoir's dress) are unchanged; Chikorita's leaf is only partly
  caught and Butterfree, Zapdos and Chikorita gained pieces; the blue marks on the body are
  approximate and crowd; the Pepakura file was not opened in Pepakura with a fold-over piece;
  thresholds were set on the models measured.
- **Part names** now come from the skeleton (none wrong on 15 development models, 9-11% wrong on
  23 held out). Still wrong on fish, stars, boulder chains and fur tufts (Magikarp, Starmie,
  Onix, Absol), Tyranitar's chest is counted with its head, Gengar's mouth panel is unnamed and
  Rayquaza nearly all unnamed.
- **"Goes here" marks inherit wrong names**, can sit close to a small glue number, do not avoid
  fold lines, and are not typed into the Pepakura file. The instructions mention a mark even
  when the sheet had no room for it.
- **Game models still cut more short edges than the designers** (30-33% of cuts under 10 mm
  against 30%) and their two halves are cut less alike (97-98% against 99-100%).
- **Chikorita and Totodile keep a few open edges** after joining (floating eye decals; a hole at
  each hip).
- **Stadium 2 shiny colours are not read.** The game recolours as it runs; where was not found.
- **Our PDFs are one picture a page** (150 to 200 dpi). The designers' are sharp at any zoom.
- **Pepakura file**: a loose strip has no counterpart (a plain tab is written); the designers'
  label colour is hard to read on blue pieces (`pdo.TEXT_COLOUR`).
- **Nobody has built one of these nets.** Every measure of how hard a net is to build comes from
  a simulation written here.
- **Pepakura file**: where a joined model had three triangles on an edge the extra ones are
  open edges in the file, so those tabs have no partner; "goes here" marks are not written.
- **Names seen on the rebuilt nets**: Typhlosion and Marshtomp have a pair called wings;
  Ninetales's tails and Pidgeot's crest are unnamed; Rayquaza is all unnamed.
- **Pidgeot is 76 pieces** with 38 fold-over feathers; Zigzagoon is 10 pages.

## Features to add

- **Slots where cards cross**, and fold-over for curved sheets.
- **Vector PDFs**: outlines, fold lines and text as vectors over the texture picture.
- **Web page**: show typed part names on the 3D model; cancel was only tested with fake builds;
  a typed key matching no part is saved and fails at build time.
- **Pokemon Stadium 1** models (needs a ROM) and XD effects (flames, particles).
- **The generated-from-artwork route** (TRELLIS in ComfyUI) is on hold: the full run over the
  first 151 was not queued.

## Training and research to do next

- **The piece-aimed ranking** was tried again with two rankings and not switched in (research.md
  section 12): gains on archive meshes, none on game models. Open: a gain that shows on game
  models, which have no designer truth to tune on.
- **The graph network on pieces** is the closest to the designers' pieces (0.64 against 0.60) but
  brings no build gain beyond more pieces, needs PyTorch and about 10 GB to train (CPU only here:
  the card is an AMD Radeon, torch is CPU-only). Run the full 100 passes with scores saved each
  pass, and all five folds, before deciding. A DirectML or ROCm build of torch would make this
  practical.
- **A human ceiling.** The piece scale has random at 0.4 and the designer at 1 by definition;
  unfolding a few archive meshes by hand in Pepakura would say where a second person lands.
- **Part names**: neck, fin, horn, hair and spike cannot be learnt from the designers' labels as
  they stand; fins against wings and a chest with a large surface of its own are the open cases;
  which joints animate together is unused. The truth set is `out/research/names/truth.json`.
- **Check the simulation against a real build.** Build one net (Mudkip is 37 pieces on 3 pages)
  and note where it was awkward; adjust what the simulation counts.
- **Tune on more game models.** The piece-size factors were set on eight species; eighteen joined
  meshes are now cached under `out/research/limbs/`.
