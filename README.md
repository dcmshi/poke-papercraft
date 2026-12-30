# poke-papercraft

Tools for keeping a local archive of the Pokémon papercraft models published at
[pokemonpapercraft.net](http://www.pokemonpapercraft.net/) (Paperpokés, 2007–2022), and for making new
papercraft templates from 3D meshes with rules measured from those models.

All models are the work of the Paperpokés designers (Brandon, PMF, POdragon, Luis, Skelekitty,
CrafterWong, Lyrin, Paperbuff, Pixel-Kakashi, Olber and others). This repository holds code and a
catalogue of what exists; it does not contain their download packs. Pokémon is a trademark of
Nintendo / Creatures / GAME FREAK.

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

**If you have a shape but no colour**, colour it after step 2 from the front picture:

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
and the edge it glues to carry the same number.

It also writes building instructions, the way the Paperpokes packs pair their pages with the
designer's PDO as "3D instructions" and sometimes a short building-suggestions text:

- `model_lowpoly_instructions.txt`: the pieces in the order to build them (top down, as the
  designers' notes advise), where each sits, which earlier pieces it glues to along which numbered
  tabs, and which steps close a hole.
- `model_lowpoly_guide.png`: the finished model from four sides, tinted and numbered by piece.
- On the pages, each piece carries its step number in a circle.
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
(`scripts/seam_model.json`) fitted to the designers' own cut and fold choices in the archive, from
14 measurements of the edge (fold angle, valley or mountain, length, curvature, colour boundary and
so on). Fitting needs scikit-learn; unfolding does not.

    uv run --group fit python -I scripts/fit_seam_model.py .   # 5-fold cross-validation over all models, then the final fit
    uv run python -I scripts/eval_unfold.py . --n 60  # designer's net vs automatic net of the same mesh

Cross-validated on 629 models (868,000 edges), scoring each model only with a fit that never saw
it: the ranking separates cut from fold edges with AUC 0.86 (0.70 using the fold angle alone; 0.81
for a plain logistic fit), and 68% of the automatic cuts are cuts the designer also made (36% would
be chance, hand-written rules reach 60%).

Ranked strictly, the unfolder still spends too many cuts on sharp edges (73% of edges folded over
60 degrees, where the designers cut 65%), so a quarter of the fold-angle term is taken off
(`ANGLE_SCALE` in `unfold.py`). Cut rates by fold angle then follow the designers' within a few
points, as do piece count, piece size and compactness.

Two unfoldings of one mesh can both be good, so the third of cuts that differ is not an error
count. On 60 archive models the cuts only the unfolder makes are no more often on the face than the
ones only the designer makes (11% each) and sit on similar folds; they are more often on edges
under 5 mm (14% against 7%) and more often slits inside a piece (54% against 46%). Whether a net
can be built is checked separately, by folding it up: the automatic nets close as tightly as the
designers' (0.05 mm against 0.04 mm) with the same hardest closing piece (10 edges).

## Development

    uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest
