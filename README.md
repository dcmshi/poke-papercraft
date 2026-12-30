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
0.50, INT8 model). The shape and texture stages ran, but the mesh could not be saved with colour:

- `UnwrapMesh` fails under ROCm in both modes (`hipblasDgetrfBatched` allocation error in
  `torch.linalg.solve`), so the textured graph in this repo has **not** been run to the end here.
  It follows the official template and should work on NVIDIA.
- The other route, `PaintMesh` to vertex colours, fails in `SaveGLB` on any card when the texture
  VAE is bf16 (`Got unsupported ScalarType BFloat16`; `nodes_save_3d.py` needs a `.float()` before
  `.numpy()`).

**So on AMD, or with any mesh that has no colour**, take the shape only (the same graph without
nodes 40 to 47, saving node 37's mesh) and colour it after step 2 from the front picture:

    uv run python -I scripts/project_front.py out/model_lowpoly.obj front.png out

Faces towards the viewer take the picture; faces away take it mirrored with eyes and other small
features smoothed out; sides are stretched. `front.png` is the picture on a plain background as the
model saw it (the graph saves it as `*_input_*.png`). Then unfold `out/model_projected.obj` with
`out/model_projected.png`. This is what the end-to-end test here used.

**Without a GPU**: model it yourself, or export a GLB from any image-to-3D service, then continue
from step 2. An uncoloured mesh still unfolds, to blank pieces you can colour by hand.

### 2. Reduce it (Blender 4.2 or newer, no GPU)

    blender -b -P scripts/blender_lowpoly.py -- model.glb out --faces 630 --height-mm 170

Makes one clean outer shell, drops loose fragments, collapses to the triangle budget and bakes the
colours onto the result: `out/model_lowpoly.obj` and `.png`. Budgets from the archive: about 410
triangles for an Easy model, 630 for Medium, 1090 for Hard. It prints how many edges would be under
5 mm at the chosen height; if that is more than a tenth, use fewer faces or build taller.

### 3. Unfold it

    uv run python -I scripts/unfold.py out/model_lowpoly.obj out/unfold --texture out/model_lowpoly.png --height-mm 170

Chooses cuts, flattens, adds numbered glue tabs and writes `out/unfold/model_lowpoly.pdf` (A4, or
`--page letter`). Solid lines are cuts, dashed are mountain folds, dash-dot are valley folds; a tab
and the edge it glues to carry the same number.

The unfolder then folds its own net back up (`scripts/assemble.py`) and prints whether it closes
and what would be awkward to build. To check any net again, or to get the folded-up model as an OBJ:

    uv run python -I scripts/assemble.py out/unfold/model_lowpoly_unfold.json --obj folded.obj

It places every triangle by folding or gluing across one edge at a time; the edges it did not need
must then already meet (the closure gap). It also walks a build order from the top down and counts
the pieces that have to plug a hole with nothing left open to reach through.

### How the cuts are chosen, and how good they are

Each edge is ranked by how likely a designer would be to cut it, from a small model
(`scripts/seam_model.json`) fitted to the designers' own cut and fold choices in the archive.

    uv run python -I scripts/fit_seam_model.py .      # 5-fold cross-validation over all models, then the final fit
    uv run python -I scripts/eval_unfold.py . --n 60  # designer's net vs automatic net of the same mesh

Cross-validated on 629 models (868,000 edges), scoring each model only with a fit that never saw
it: the ranking separates cut from fold edges with AUC 0.81 (0.70 using the fold angle alone), and
64% of the automatic cuts are cuts the designer also made (36% would be chance). Piece count,
piece size and compactness match the designers' medians; about 12% of cuts still get no tab.

## Development

    uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest
