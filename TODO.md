# What is left

State on 2027-01-01, after the rounds recorded in `docs/research.md` sections 10 to 14. Work
stopped here; everything is committed and CI passes.

The eighteen game nets in `out/batch` (Stadium 2: 1, 4, 7, 18, 25, 38, 91, 94, 115, 152, 155,
157, 158, 250; XD: 258, 259, 263, 384) were last built before the final round of wording, label
colours, rims and the cover legend, so they are one round behind the code. Their 36 Pepakura
files (A4 and Letter) opened in Pepakura with the same number of sheets as our PDFs at that
build; the files the current code writes have not been reopened.

## Picking up again

1. The checks: `uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest`.
2. Rebuild `out/batch` (`scripts/batch_generate.py`, a few species at a time: one long batch
   once died, see below) and reopen the Pepakura files with `pepakura-cli`.
3. The web page: `uv run python -I scripts/serve.py . --blender PATH/blender.exe`, then try one
   real build and one cancel (first item under "Check when the machine is free").
4. Then the list below, from the top of "Known problems".

## Known problems

- **Ho-Oh is still 85 pieces.** Its 50 wing feathers are one piece each (they do not touch, so
  they neither merge nor fan), 20 of them with a guessed root. The ten tail pieces interleave at
  one hub, with slots; fan feathers are tapered toward the root. Its closure gap rose to 0.34 mm
  (limit 0.5), not traced.
- **Curved sheets are not mirrored strips.** Gardevoir's dress is two fold-over pieces whose
  sides are cut differently (now labelled "close the darts, glue back to back"). Chikorita's
  leaf is only partly caught.
- **Open edges after joining**: Chikorita (a neck bud and a pair each side of the neck), Ho-Oh's
  left wing root (8 open, 2 three-sheet), Zapdos (30). In the Pepakura file such tabs have no
  partner.
- **Part names on unseen models are wrong about one time in six** (17% on the last unseen dozen;
  none wrong on the 66 models the rules were developed on). Known: Blastoise's cannons are arms,
  Machamp's crest ears, two of Tentacruel's tentacles legs, two of Exeggutor's heads arms,
  Pinsir's arms front legs, Zapdos's wing Body, Wailord's rear Tail, Arbok's hood Head, Seadra's
  horns ears. Gengar's mouth panel and Marshtomp's arms are unnamed. Correct them on the web
  page. "Goes here" marks inherit a wrong name.
- **Stadium 2 shinies** follow the game's own table; Charizard (grey-purple) and Lugia (teal) do
  not look like their Game Boy shinies and this was not checked against the running game. A
  material's tint on a grey picture (Gyarados's fins) is not read. Only the direct `stadium.py`
  route was looked at by eye.
- **Vector PDFs** were parsed by PyMuPDF and pypdf, not opened in Acrobat or a browser. The bleed
  is 1.2 mm where the picture pages' reached 1.7 mm on slanted edges.
- **Game models still cut more short edges than the designers** (30-33% of cuts under 10 mm
  against 30%).
- **Pepakura file**: a loose strip has no counterpart; seat numbers have no line under them; the
  designers' label colour is hard to read on blue or red pieces (`pdo.TEXT_COLOUR`).
- **An illegal-instruction crash** in one long batch is unexplained (research.md section 13):
  not memory; the machine logs corrected machine-check errors on one core. Builds now log the
  Python stack on such a fault.
- **Nobody has built one of these nets.** Every measure of how hard a net is to build comes from
  a simulation written here.

## Features to add

- **Combs for small feathers** that do not touch (Ho-Oh's wings), and mirrored strips for curved
  sheets (needs the join to keep the two sides' triangles in step).
- **Close the open edges** in the join's zip and fill steps.
- **Check when the machine is free**: a real Stadium 2 and XD build through the server's new
  temporary-folder route (`--out`), the swap with a browser on the page, cancel with real
  Blender children; the new Pepakura label colours and "close darts" label opened in Pepakura;
  a rebuild of `out/batch` for the new wording, rims and legend.
- **Pokemon Stadium 1** models (needs a ROM) and XD effects (flames, particles).
- **The generated-from-artwork route** (TRELLIS in ComfyUI) is on hold: the full run over the
  first 151 was not queued.

## Training and research to do next

- **The graph network on pieces** is run (section 14): better on archive meshes, no gain on game
  models, so it is in as `--graph-model` and off. Its weights are not in the repository: they
  are under `out/research/graph_full_fold{0..4}.npz` on the machine that fitted them, or about
  85 minutes to fit again. Left: the last fold stopped at pass 80 of 100
  (the same command goes on from `out/research/graph_full_state.pt`, about 4 minutes, and the
  measurements would then need running again), and `eval_unfold.py` on two seeds for that path.
- **A ranking gain that shows on game models.** The piece-aimed trees helped archive meshes only
  (section 12). Game models have no designer truth to tune on.
- **Part names**: rules generalise poorly to unusual body plans and more classes could not be
  learnt (section 13). Unused evidence: which joints animate together. The truth set (78 models)
  is `out/research/names/truth.json`.
- **A human ceiling.** The piece scale has random at 0.4 and the designer at 1 by definition;
  unfolding a few archive meshes by hand in Pepakura would say where a second person lands.
- **Check the simulation against a real build.** Build one net (Mudkip is 40 pieces on 3 pages)
  and note where it was awkward; adjust what the simulation counts.
