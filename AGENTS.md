# Notes for agents working in this repository

## What this is

Tools that (1) keep a local archive of the Paperpokes papercraft packs, (2) learn from the
designers' own nets how a model is cut, and (3) unfold new low-poly models into printable
templates, including the games' own models read from ROM or disc images the user owns.
`README.md` is the user guide; `docs/research.md` records what was tried and measured; `TODO.md`
is what is left.

## Hard rules

- **No game data in the repository.** ROM and disc images, anything unpacked from them, the
  designers' packs and everything derived from either live under `out/`, `archive/`, `dataset/`
  and `data/raw/`, which git ignores. The only exceptions are the few result pictures in
  `docs/img/`. Never add to them without being asked.
- **Commit and push only when asked**, and say what will be committed.
- Do not download game assets or ROMs. The user supplies their own copies.
- Other programs on this machine (ComfyUI, Pepakura) belong to the user: do not install into
  them, stop their jobs or change their settings without being asked. Pepakura is driven through
  `pepakura-cli` (a separate repository), which runs it on a hidden desktop.

## Working here

    uv sync
    uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest

- Run scripts as `uv run python -I scripts/NAME.py ...` (`-I` keeps unpacked files from being
  imported as code). Fitting needs `--group fit`; the graph-network experiment needs `--group graph`.
- All four checks must pass before a commit; CI runs the same four. Check ty's own exit, not a
  pipe's.
- A job longer than a few minutes must print progress as it goes and write it to a log that can
  be read mid-run (see `scripts/fit_graph_model.py`). Time one step first and say how long the
  whole will take.
- Measure before and after. A change to the unfolder is judged by `scripts/eval_unfold.py . --n 60`
  (and a second seed the tuning never saw), not by how the code reads. Record the numbers in
  `docs/research.md`.
- Tests live in `tests/` and need no archive, ROM or Blender.
- `scripts/seam_model.json` is the model in use; candidates go to `out/research/` and are scored
  held out with `scripts/eval_pieces.py` before any replacement. The second seed is 23.
- Several agents can share the tree if each owns distinct files; `out/batch/<dex>/rom/` is Stadium 2,
  `out/batch/<dex>/xd/` is XD.

## Map

| File | What it does |
|---|---|
| `scripts/unfold.py` | The unfolder: ranks edges, grows pieces, tabs, page layout, pages, `run()` writes everything |
| `scripts/seam_model.json`, `seam_model_folds.json.gz`, `fit_seam_model.py` | The fitted edge ranking, the five fold models that score it held out, and how they are fitted |
| `scripts/assemble.py`, `instructions.py`, `viewer.py` | Simulated build and build order; the instructions; the 3D viewer page |
| `scripts/eval_unfold.py` | Net measures, the designers' rules as measures, automatic against designer |
| `scripts/pdo.py` | Reads and writes Pepakura files |
| `scripts/pdfpage.py` | The vector PDF pages `unfold.render` draws into |
| `scripts/stadium.py`, `xd.py`, `gamecube.py` | Models and animations from Pokemon Stadium 2 and Pokemon XD |
| `scripts/join_parts.py`, `blender_cut.py` | One surface from a game model's intersecting parts; limbs and names from the skeleton; thin sheets and cards (`lift_cards`, `add_cards`, `seal_sheets`) |
| `scripts/pose_viewer.py` | A page that plays a model's animations, to pick a pose |
| `scripts/batch_generate.py` | Many species at once and `out/batch/report.html` |
| `scripts/project_view.py`, `blender_lowpoly.py`, `comfy/` | The generated-from-artwork route (on hold) |
| `scripts/fit_graph_model.py`, `graph_rank.py` | Research: a whole-mesh model of the designers' cuts, and its ranking run with numpy (`unfold.py --graph-model`, off by default; weights under `out/research/`) |
| `scripts/eval_pieces.py` | Nets compared with the designers' as groupings of faces; scores candidate seam models held out |
| `scripts/part_names.py`, `part_namer.json` | The designers' typed part labels, and the part-namer fitted from them |
| `scripts/serve.py`, `scripts/web/` | Local web page: coverage, species pages, live logs (tests in `tests/test_serve.py`) |
| `scripts/archive.py`, `build_site.py`, `extract_models.py`, `designer_stats.py` | The archive, its viewer, and the dataset made from it |
