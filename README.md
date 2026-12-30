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

    blender -b -P scripts/blender_lowpoly.py -- model.glb out --faces 630 --height-mm 170
    uv run python -I scripts/unfold.py out/model_lowpoly.obj out/unfold --texture out/model_lowpoly.png --height-mm 170
    uv run python -I scripts/eval_unfold.py . --n 60  # score the rules against the designers' own cuts

`blender_lowpoly.py` reduces a dense mesh to a triangle budget and bakes its colours; `unfold.py`
chooses cuts, flattens, adds numbered glue tabs and writes PDF pages.

## Development

    uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest
