# poke-papercraft

Tools for keeping a local archive of the Pokémon papercraft models published at
[pokemonpapercraft.net](http://www.pokemonpapercraft.net/) (Paperpokés, 2007–2022), and for making new
papercraft templates from 3D meshes with rules measured from those models.

All models are the work of the Paperpokés designers (Brandon, PMF, POdragon, Luis, Skelekitty,
CrafterWong, Lyrin, Paperbuff, Pixel-Kakashi, Olber and others). This repository holds code and a
catalogue of what exists; it does not contain their download packs. Pokémon is a trademark of
Nintendo / Creatures / GAME FREAK.

| | | | | |
|---|---|---|---|---|
| ![Charmander](docs/img/idle_charmander.gif) | ![Gengar](docs/img/idle_gengar.gif) | ![Mudkip](docs/img/idle_mudkip.gif) | ![Torchic](docs/img/idle_torchic.gif) | ![Rayquaza](docs/img/idle_rayquaza.gif) |

The games' own models playing their idle animations, as read by the tools here
([Stadium 2](#starting-from-the-games-own-models), [XD](#gen-3-from-pokémon-xd)); any frame can be
unfolded into a numbered net:

![Mudkip tinted and numbered by piece, from four sides](docs/img/guide_mudkip.png)

## Archive

Needs [uv](https://docs.astral.sh/uv/). `ROOT` is this folder.

    uv sync
    uv run python -I scripts/archive.py fetch .       # blog feed, generation lists, species data
    uv run python -I scripts/archive.py catalog .     # data/catalog.json: every model with its tags
    uv run python -I scripts/archive.py download .    # packs and photos into archive/ (about 13 GB)
    uv run python -I scripts/build_site.py .          # then open site/index.html

The viewer shows a dex grid per generation (made / chibi or doll only / not made) with filters for
difficulty, type and designer.

## From the designers' files

Every pack includes a Pepakura `.pdo` holding the 3D mesh, textures and the unfold. `scripts/pdo.py`
reads them (ported from [rodrigorc/papercraft](https://github.com/rodrigorc/papercraft), after
[dpethes/pdo-tools](https://github.com/dpethes/pdo-tools)).

    uv run python -I scripts/extract_models.py .      # dataset/: one JSON per mesh with cut/fold labels
    uv run python -I scripts/designer_stats.py .      # what the designers do, in numbers

## New templates

Three steps: get a coloured 3D mesh, reduce it, unfold it. Only the first needs a GPU.

### 1. A coloured mesh

Anything that gives a GLB or OBJ **with colour** works (a texture or vertex colours): your own model,
a hosted image-to-3D service, or a local model. The route used here is TRELLIS.2 in ComfyUI.

**With ComfyUI** (core 0.46 or newer has the TRELLIS.2 nodes built in, no custom nodes):

1. Put these in your ComfyUI `models` folder, all from
   [Comfy-Org/TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2/tree/main) (about 8.5 GB):

   | File | Folder |
   |---|---|
   | `trellis_2_int8_convrot.safetensors` (or the bf16 file on a 24 GB card) | `diffusion_models/` |
   | `trellis_2_shape_vae_bf16.safetensors` | `vae/` |
   | `trellis_2_texture_vae_bf16.safetensors` | `vae/` |
   | `dino_v3_vit_l.safetensors` | `clip_vision/` |

   plus a BiRefNet background-removal model as `background_removal/birefnet.safetensors`.
2. Put a front view of the subject on a plain background in ComfyUI's `input/` folder. A clean,
   evenly lit drawing or render of the whole figure works best; `comfy/draw_test_creature.py` draws
   the test creature used here.
3. Run `comfy/trellis2_textured_image_to_3d_api.json` (API format). In the ComfyUI window: load it,
   pick your image in the Load Image node, set the model names if yours differ, and queue. From a
   script, set node `1`'s `image` and POST the file as `{"prompt": <the json>}` to
   `http://127.0.0.1:8188/prompt` (ComfyUI Desktop listens on port 8000).
4. The mesh is saved as `output/trellis2_textured_*.glb`, with a baked colour texture.

The graph is the official *Pixal3D / TRELLIS.2 image to model* template cut down to shape, texture
stage, unwrap and bake. Keep 16 GB of RAM free: the mesh is several million faces.

**What was and was not run here.** The test box is an AMD RX 7900 XT (ROCm, Windows, ComfyUI core
0.50, INT8 model). There the baked-texture graph stops at `UnwrapMesh` (`hipblasDgetrfBatched`
allocation error in `torch.linalg.solve`, both modes), so it has **not** been run to the end here.
It follows the official template and should work on NVIDIA.

**On AMD, use the vertex-colour graph instead**: `comfy/trellis2_vertex_colour_image_to_3d_api.json`.
It paints the full-resolution mesh (`PaintMesh`) and saves it with vertex colours, about 1.4 GB.
This is the route the end-to-end test here used. Two things to know:

- On core 0.50 `SaveGLB` cannot write the bf16 colours the bf16 texture VAE produces
  (`Got unsupported ScalarType BFloat16`). In `comfy_extras/nodes_save_3d.py`, in `save_glb`, change
  `vertex_colors.cpu().numpy()` to `vertex_colors.float().cpu().numpy()` and restart ComfyUI.
- Do not put ComfyUI's `DecimateMesh` in front of it to get a smaller file: its output is torn
  (open and three-way edges) and will not reduce to a clean low-poly shell in step 2.

**The texture model's colours are its own guess** and can be far from the picture (on the test
here: red ruffs, a pale face and green specks on a brown, cream-faced subject). After step 2, take
the colours from the picture instead:

    uv run python -I scripts/project_view.py out/model_lowpoly.obj picture.png out --guide out/model_lowpoly.png

It finds the camera angle the picture was drawn from (by outline, with the model's own texture
deciding between a view and its mirror twin), paints what the picture shows, takes the mirror side
for what it does not, and fills the rest from nearby. `out/model_lowpoly_pose.png` shows the picture
beside the painted model to check the match. Then unfold `out/model_lowpoly.obj` with
`--texture out/model_lowpoly_painted.png`.

**What the picture does not show: paint the model itself.** The best result here. Render the
low-poly model in plain grey from each side the picture misses, and have an image-edit model that
knows the subject paint that grey model (`comfy/qwen_paint_grey_model_api.json`: Qwen Image 2.1,
image 1 the picture, image 2 the grey render). It colours the model's own outline, so the painted
view lands back on the model exactly, with the far eye, the pattern on the back and the rest in
place:

    uv run python -I scripts/project_view.py out/model_lowpoly.obj - out --clay 146,8          # grey render from yaw 146, pitch 8
    # paint it in ComfyUI, then give every view with its camera (the picture's camera is printed by the single-picture run)
    uv run python -I scripts/project_view.py out/model_lowpoly.obj - out --view front=picture.png@326,0 --view back=painted.png@146,8

`batch_generate.py guide` and `repaint` do this for a list of species, and move the painted views'
main colours onto the picture's so the sides match.

**Views from four sides.** A multiple-angles image model (here Qwen Image 2.1 with a
multiple-angles LoRA, prompts like `<mva> back view, eye-level`) can draw the subject from the
front, side and back from the one picture; mirror the left view for the right. Those views can
build the shape (ComfyUI's Pixal3D multi-view template, which also avoided a flat-card failure
here) and paint it:

    uv run python -I scripts/project_view.py out/model_lowpoly.obj - out --view front=front.png --view left=left.png --view back=back.png --view right=right.png

This recovers the far eye and the pattern on the back, but the generated views do not agree
exactly on the pose, so some colour lands in the wrong place.

**If you have a shape but no colour at all** and the picture is a straight front view:

    uv run python -I scripts/project_front.py out/model_lowpoly.obj front.png out

Faces towards the viewer take the picture; faces away take it mirrored with eyes and other small
features smoothed out; sides are stretched. `front.png` is the picture on a plain background as the
model saw it (the graph saves it as `*_input_*.png`). Then unfold `out/model_projected.obj` with
`out/model_projected.png`.

**Without a GPU**: model it yourself, or export a GLB from any image-to-3D service, then continue
from step 2. An uncoloured mesh still unfolds, to blank pieces you can colour by hand.

### 2. Reduce it (Blender 4.2 or newer, no GPU)

    blender -b -P scripts/blender_lowpoly.py -- model.glb out --faces 630 --height-mm 170

Makes one clean outer shell, drops loose fragments, collapses to the triangle budget and carries the
colours over (a texture is baked; vertex colours are looked up directly, taking the outer surface):
`out/model_lowpoly.obj` and `.png`. Budgets from the archive: about 410
triangles for an Easy model, 630 for Medium, 1090 for Hard. It prints how many edges would be under
5 mm at the chosen height; if that is more than a tenth, use fewer faces or build taller.

### 3. Unfold it

    uv run python -I scripts/unfold.py out/model_lowpoly.obj out/unfold --texture out/model_lowpoly.png --height-mm 170

Chooses cuts, flattens, adds numbered glue tabs and writes `out/unfold/model_lowpoly.pdf` (A4, or
`--page letter`). Solid lines are cuts, dashed are mountain folds, dash-dot are valley folds; a tab
and the edge it glues to carry the same number. `model_lowpoly_lineless.pdf` is the same pages without
the fold lines, for a cleaner model once you know where the folds go (the Paperpokes packs give both
kinds); `--lineless` writes only that one.

What a Paperpokes pack holds, and what is written here:

| In their packs | Here |
|---|---|
| Pages with fold lines and without, as two PDFs | The same two PDFs |
| A4 and Letter, as separate packs | `--page a4` or `--page letter` |
| A cover page: name, designers, a photo of the built model | A cover page for nets made from a game's model: name, where the model is from, the model from four sides |
| Colour running a little past each outline, so a wandering cut shows no white | The same, 1.2 mm (`BLEED_MM`) |
| The Pepakura file, used as 3D instructions | Written as `<name>.pdo`, which Pepakura Designer opens with the pieces where they are on the pages. `*_viewer.html` and `*_instructions.txt` are written as well |
| Part names on the sheets ("Left Gill", "Head goes here") | For a game's model joined with `--blender`, each piece carries the name of the body part it is from, found from the game's skeleton and named from where it sits (the limbs are found well; a name can be wrong on an unusual body plan) |
| The texture images | Beside the OBJ that `stadium.py` and `xd.py` write |
| Shiny colours as extra PDFs | `<name>_shiny.pdf` and `_shiny_lineless.pdf` for the 35 species Pokémon XD has a shiny model of. Stadium 2 recolours as it runs, and that is not read |

It also writes building instructions, the way the Paperpokes packs pair their pages with the
designer's PDO as "3D instructions" and sometimes a short building-suggestions text:

- `model_lowpoly_instructions.txt`: the pieces in the order to build them (top down, as the
  designers' notes advise), where each sits, which earlier pieces it glues to along which numbered
  tabs, and which steps close a hole.
- `model_lowpoly_guide.png`: the finished model from four sides, tinted and numbered by piece
  (the picture at the top of this page).
- On the pages, each piece carries its step number in a circle:

  <img src="docs/img/net_mudkip.png" alt="A page of Mudkip's net, each piece numbered" width="420">
- `model_lowpoly_viewer.html`: the finished model in 3D, in its printed colours or tinted and
  numbered by piece. Drag to turn it, scroll to zoom. It is one file that opens offline in any
  browser.

Every cut gets a glue tab. Where a full tab would overlap a neighbouring face, smaller and more
tapered ones are tried, then one shaped to fit a slit inside a piece. The few cuts with no room at
all (under 2% in the archive) get a loose strip with the same number, printed apart, to glue behind
both edges.

`scripts/instructions.py out/unfold/model_lowpoly_unfold.json` writes them again for an existing net.

The unfolder then folds its own net back up (`scripts/assemble.py`) and prints whether it closes
and what would be awkward to build. To check any net again, or to get the folded-up model as an OBJ:

    uv run python -I scripts/assemble.py out/unfold/model_lowpoly_unfold.json --obj folded.obj

It places every triangle by folding or gluing across one edge at a time; the edges it did not need
must then already meet (the closure gap). It also walks a build order from the top down and counts
the pieces that have to plug a hole with nothing left open to reach through.

### How the cuts are chosen, and how good they are

Each edge is ranked by how likely a designer would be to cut it, by gradient-boosted trees
(`scripts/seam_model.json`) fitted to the designers' own cut and fold choices in the archive. The
trees see 32 measurements: 14 of the edge itself (fold angle, valley or mountain, length,
curvature, colour boundary and so on) and 18 of what surrounds it (the folds meeting at each end,
whether a crease carries straight on, the other edges of its two faces, where its angle ranks in
the mesh). Fitting needs scikit-learn; unfolding does not.

The ranking is then steered by rules that designers state and follow in their own nets
(`unfold.py`): no cut on an edge under 10 mm where it can be helped (`SHORT_PENALTY`), slits inside
a piece only at the designers' own rate (`SLIT_PENALTY`), pieces that are strips more than
branching blobs (`BRANCH_PENALTY`), both halves of a model cut alike (`MIRROR`), and no piece too
small or narrow to handle (`SMALL_PIECE`). On a textured model the colour boundary is read from the texture, face by face, not
from which material a face has.

    uv run --group fit python -I scripts/fit_seam_model.py .   # 5-fold cross-validation over all models, then the final fit
    uv run python -I scripts/eval_unfold.py . --n 60  # designer's net vs automatic, each mesh ranked by a model that never saw it (--in-sample: the old way)

Cross-validated on 629 models (868,000 edges), scoring each model only with a fit that never saw
it: the ranking separates cut from fold edges with AUC 0.88, and 70% of the automatic cuts are cuts
the designer also made (36% would be chance). How that was reached, same folds throughout:

| Ranking | AUC | Cuts shared with the designer |
|---|---|---|
| Fold angle alone | 0.70 | |
| Hand-written rules | | 60% |
| Logistic fit, 14 measurements | 0.81 | 63% |
| Boosted trees, 14 measurements | 0.86 | 68% |
| Boosted trees, 32 measurements, with the penalties | 0.88 | 70% |

On 60 archive models the automatic nets match the designers' medians for piece size, compactness
and slits (34% of cuts each), with slightly fewer pieces (42 against 44). They still cut sharp
folds more often (70% of edges folded over 60 degrees against 63%) and flat ones less (15% against
19%). In the simulated build they now match the designers': 7 pieces that have to close a hole,
the largest with 9 edges to close (designers 9.5), and at most 26 edges glued in one step. That
comes from three things: a piece's outline is capped at 26 edges (`MAX_OUTLINE`), the largest
closing piece is cut in two while it has more than 9 edges (`MAX_PLUG`), and the build order in the
instructions never walls a piece in when another piece will do.

Measured by what designers say a good template does (symmetry, no small or narrow pieces, strips,
smooth cut lines, room for tabs), the automatic nets sit at the designers' own figures; the
evaluation prints each one.

On the games' own models (below), eight species measured against the designers' models of the same
species, both about 170 mm tall: 50 pieces against 53, 6.5 closing pieces against 8, the largest
with 10 edges against 8, most edges glued in one step 26 against 24, 37% of cuts on edges under
10 mm against 30%.

[docs/research.md](docs/research.md) records what was tried to get closer to the designers' cuts
(oracle tests, stacked models, a graph network, Pepakura's own automatic unfold) and what each
showed. The graph network can be tried as the ranking with `unfold.py --graph-model FILES` once
it has been fitted (`scripts/fit_graph_model.py`, research.md section 14); it is off by default
because it showed no gain on game models.

Two unfoldings of one mesh can both be good, so the cuts that differ are not an error count.
Whether a net can be built is checked separately, by folding it up: the automatic nets close as
tightly as the designers' (0.05 mm against 0.04 mm).

### Starting from the games' own models

The N64 Stadium games hold a low-poly model of every Pokémon of their day (about 700 triangles
each), built by hand and textured all the way round, which is what a papercraft model wants and
what a model generated from one picture cannot match. `scripts/stadium.py` reads them from a
Pokémon Stadium 2 (USA) ROM image **that you own** and unfolds them directly:

    uv run python -I scripts/stadium.py stadium2.z64 out/stadium --dex 1 4 7 25 94 --unfold --blender blender

It needs no GPU and takes a few seconds a model. No ROM data is in this repository (only the few
pictures of results under `docs/img/`), and the output folder is not committed. The reader is a Python port of the Stadium 2 parser in
TooTallNate/switch-tools (MIT), which follows Deftones565's importer and the pret/pokestadium
decompilation; the animation reader follows the sampler in pret/pokestadium and the loader in
team-hippodrome/pokestadiumgs. Not handled: run-time effects other than the flame (smoke, gas,
Ponyta's fire).

The game builds a model from parts sunk into each other: Squirtle is seven closed shells (head,
shell, tail, four limbs), and Gengar has a mouth pocket and a tongue inside its head. With
`--blender`, `scripts/join_parts.py` makes one surface of them before unfolding:

1. every triangle is cut where another passes through it (Blender's exact intersection, run by
   `scripts/blender_cut.py`);
2. triangles that cannot be seen from outside are dropped (from just above each one, 256
   directions are tried; it stays if a few reach open space);
3. the short segments this leaves along each join line are collapsed (under 4 mm at print size);
4. slits such as a shut mouth are zipped up and any hole left is filled.

The line where a limb enters the body is then an ordinary edge, folded or cut with a tab like any
other, and nothing hidden is printed. Triangles cut from one of the model's triangles stay in one
piece. Without `--blender` the parts are unfolded as they are.

The models are stored standing stiffly. The game's animations are in the ROM as well, and a model
can be posed at any frame of one:

    uv run python -I scripts/stadium.py stadium2.z64 out/stadium --dex 4 --pose-sheet     # six frames of its idle, numbered
    uv run python -I scripts/stadium.py stadium2.z64 out/stadium --dex 4 --pose idle --frame 24 --unfold --blender blender

To choose a frame, play the animation first:

    uv run python -I scripts/pose_viewer.py stadium2.z64 out/poses --dex 4 94 152     # add --clips idle for the idle only

`out/poses/NNN_poses.html` plays the species' animations while the model turns: pause, step with
the arrow keys or drag the slider, and the command for unfolding the frame on show is under the
model:

<img src="docs/img/pose_player.png" alt="The pose player with Gardevoir's idle on show" width="520">

The menu lists every animation with what the game plays it for (idle, hit, faint, and the
numbers of the moves that use it): Gengar's tongue is out in the middle of animation 2, which Lick
(move 122) plays. It reads only the model, so it takes a few seconds a species.

`--pose` takes `idle`, `entrance`, `faint`, `hit`, `asleep`, or an animation's number. A flame
the game only draws while it runs (Charmander's tail) is added as a flat two-sided shape cut to
the outline of the game's flame picture. Each run also writes `NNN_sides.png`, the model from four
sides; with `--unfold`, `NNN_viewer.html` is the model turning in the browser.

### Gen 3, from Pokémon XD

Pokémon XD: Gale of Darkness (GameCube) has battle models for Gen 1 to 3. Its Gen 1 and 2 models
are the Stadium ones; the Gen 3 ones are new and about as light (700 to 1,100 triangles).
`scripts/xd.py` reads them from a disc image **that you own** (`.iso`, `.gcm` or `.ciso`):

    uv run python -I scripts/xd.py xd.iso out/xd --list                       # Pokedex number, name and archive of every model
    uv run python -I scripts/xd.py xd.iso out/xd --dex 258 384 --name pkx_deoxys_atk   # by national number, or an archive by name
    uv run python -I scripts/pose_viewer.py xd.iso out/poses_xd --name pkx_achamo pkx_absol
    uv run python -I scripts/xd.py xd.iso out/xd --name pkx_achamo --pose idle --frame 12 --unfold --blender blender

Archives are named in Japanese (`pkx_achamo` is Torchic). `--dex` takes national Pokedex numbers;
`--name` reaches a species' other archives (shinies, Unown's letters, the forms of Deoxys and
Castform) and the trainers. Many Gen 3 models are stored lying down or folded up and only
stand in their animations, so a model is posed from frame 0 of its idle unless `--pose none` is
given. `scripts/gamecube.py` lists and copies files from a disc image. The reader follows
StarsMmd's Blender add-on for these files, PekanMmd's Pokemon-XD-Code, Ploaj's HSDLib and the
doldecomp/melee decompilation of the model library the game shares with Melee. No disc data is in
this repository.

Two things these models do that paper cannot, and what the reader does about them:

- Eyes and markings are drawn as a second, mostly see-through face lying on another (Rayquaza's
  eyes and chest lines). The marking is painted onto one layer and the face under it is dropped.
- A sheet can have a different picture on each side (Gardevoir's dress, white outside and green
  inside). Both faces are kept; the pictures and the pose player show whichever is turned to the
  camera, and joining with `--blender` gives the sheet a thin back of its own.

A thin part (a feather, a fin, a fan of feathers) is printed with both sides side by side: fold it
over along the blue dashed line and glue it back to back. A curved two-sided sheet (Gardevoir's
dress) says "close the darts, glue back to back": its two sides are cut differently, so glue each
side's darts shut first. A solid blue line with a number is where a thin piece's tabs are glued
on; a solid red line is a slot to cut where another thin piece slides in. The cover page carries
this legend.

The PDFs are vector pages: cut lines, fold lines, tabs and numbers stay sharp at any zoom, and the
words on them are real text. `--raster` writes each page as one picture of `--dpi` dots an inch
instead. A model is held to 240 mm on its longest side, however tall it was asked to be. Stadium 2
models get shiny PDFs too: the game recolours one model, and `stadium.py` reads its table.

### Many species at once

    uv run python -I scripts/batch_generate.py prepare . --dex 1 4 7 --comfy-input <ComfyUI>/input/3d_trial
    # run each out/batch/<dex>/graph_api.json in ComfyUI
    uv run python -I scripts/batch_generate.py post . --dex 1 4 7 --comfy-output <ComfyUI>/output --blender blender
    uv run python -I scripts/batch_generate.py rom . --dex 1 4 7 --rom stadium2.z64 --blender blender   # optional
    uv run python -I scripts/batch_generate.py rom . --dex 258 384 --disc XD.iso --blender blender --letter   # or from XD
    uv run python -I scripts/batch_generate.py idle . --dex 1 4 7 --rom stadium2.z64 --disc XD.iso --name pkx_achamo   # optional
    uv run python -I scripts/batch_generate.py report .

Fetches official artwork, and after generation reduces, colours and unfolds each species, then
compares it with the designer's own model of that species from the archive:
`out/batch/report.html` has net measurements side by side, how close each one's colours are to the
artwork, and both models turning next to each other. The `rom` step adds the game's own model of
each species (see above) at the top of its section, with its idle animation playing; a species done
only from a game is measured against the designer's model the same way (Mudkip from XD: 37 pieces
on 2 pages against the designer's 61 on 3, on nearly the same shape). A Stadium 2 model goes to
`out/batch/<dex>/rom/` and an XD model to `out/batch/<dex>/xd/`, so a species can have both;
`--letter` adds a `letter/` folder with the same pieces laid out on Letter paper. A `parts.json`
in a model's folder corrects its part names (`{"Head": "Tail"}`). The `idle`
step makes just those animations (`--dex` from the Stadium ROM, `--name` from the XD disc, which get
a section of their own at the end of the report). `out/` is not committed.

### Watching it in the browser

    uv run python -I scripts/serve.py . --blender <path to blender>      # then open http://127.0.0.1:8765/

A small local page over what is in `out/batch`. Coverage: every species with whether the archive
has a designer's pack of it, whether a net of ours has been made from Stadium 2 or XD (with its
pieces, pages and build measures), and whether each game holds a model of it that is not built yet
(XD from `out/batch/xd/dex.json`, written the first time the disc is read). A page per species: a
switch between the Stadium 2 and XD nets, the model in 3D, the PDFs on A4 and Letter, the Pepakura
file, the instructions, the idle animation and the designer's net beside ours. A jobs panel follows
the newest logs under `out/research`. The pages follow the files, so a species that finishes while
the page is open appears by itself. `?` lists the keys (`/` search, arrows between species, `J` jobs).

**Building from the page.** A species page has a "Build the net" (or "Rebuild") button per game. It
runs `batch_generate.py rom` and then `report` as a child of the server, one build at a time and
each in a process of its own, the rest waiting in a queue shown in the jobs panel, with the output
in `out/research/build_<dex>_<game>.log`. A build can be cancelled; stopping the server stops its
build. A build writes into a folder of its own under `out/serve_build/`, so the net on the page
stays whole while it runs; when the build has finished, its folder takes the place of
`out/batch/<dex>/<rom|xd>` in one step, and a build that is cancelled or fails is simply removed.
Only `parts.json` and `parts.built.json` are carried over: the folder is one whole build's, so a
Letter pack from an earlier build goes unless Letter is asked for again. If Windows will not
rename the folder because a file in it is open, the new files are copied over the old net
instead, with the old one kept in `out/serve_backup/` until that is done. It needs `--blender`, and
a ROM or disc image of your own: `--rom FILE` / `--disc FILE`, or by default
`out/roms/stadium2.z64` and the first image under `out/roms/xd/`.

**Part names.** The 3D viewer has a Parts view (each part tinted, with a list of their names) and a
Names switch that writes them on the model. The species page lists the model's parts beside the
model: point at a row and its part lights up; type a better name where the automatic one is wrong
and it shows on the model as pending. Saving writes `out/batch/<dex>/<rom|xd>/parts.json`; a name
for something that is not a part of the model is refused with the list of parts. The names go on
the sheets at the next build.

It listens on 127.0.0.1 only, reads only from `out/`, `archive/images` and `site/sprites`, and
writes only a build's output and `parts.json`. A request that changes anything must come from the
page itself (same origin, JSON), and only a species number and a choice of game reach the command
line. Standard library only.

## Development

    uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest

`AGENTS.md` has the working rules and a map of the scripts; `TODO.md` lists what is left.
