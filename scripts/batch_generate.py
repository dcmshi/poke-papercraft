"""Run the whole pipeline over a list of species and compare the result with the designers' models.

    uv run python -I scripts/batch_generate.py prepare ROOT --dex 1 4 7 --comfy-input DIR
    (run the graphs it wrote, ROOT/out/batch/<dex>/graph_api.json, in ComfyUI)
    uv run python -I scripts/batch_generate.py post ROOT --dex 1 4 7 --comfy-output DIR --blender EXE
    uv run python -I scripts/batch_generate.py guide ROOT --dex 1 4 7 --comfy-input DIR
    (run ROOT/out/batch/<dex>/guided/guided_*_api.json in ComfyUI: an image-edit model paints grey
     renders of each model from the sides its picture does not show)
    uv run python -I scripts/batch_generate.py repaint ROOT --dex 1 4 7 --comfy-output DIR
    uv run python -I scripts/batch_generate.py rom ROOT --dex 1 4 7 --rom stadium2.z64 --blender EXE
    (the game's own model of each species instead: read from a ROM image you own, parts joined, unfolded)
    uv run python -I scripts/batch_generate.py rom ROOT --dex 258 384 --disc XD.iso --blender EXE --letter
    (the same from a Pokémon XD disc image, by national Pokédex number; --name pkx_deoxys_atk, one per
     --dex, picks another archive of a species. --letter also lays the same pieces out on Letter paper)
    uv run python -I scripts/batch_generate.py idle ROOT --dex 1 4 7 --rom stadium2.z64 --disc XD.iso --name pkx_achamo
    (each species' idle animation as a picture that plays; --dex are read from the ROM, --name from the XD disc)
    uv run python -I scripts/batch_generate.py report ROOT

prepare downloads each species' official artwork (PokeAPI sprites), puts it on a plain background
(a colour far from the subject's own) in ComfyUI's input folder and writes one vertex-colour graph per species.
post finds each species' GLB under --comfy-output (newest file named papercraft_<dex>_*.glb),
reduces it to the designer's triangle count, colours it from the artwork, unfolds it, and measures
it against the designer's own model of that species: net properties side by side, and how close
the colours are. report writes ROOT/out/batch/report.html with both models turning side by side.

Everything lands under ROOT/out/batch/, which git ignores:

    <dex>/                 one folder per national Pokédex number, three digits
      rom/                 the Pokémon Stadium 2 model: model.pdf, model_lineless.pdf, model.pdo, model_viewer.html,
                           model_instructions.txt, model_unfold.json, sheet.png, idle.webp, poses.png, compare.json
      xd/                  the Pokémon XD model, the same files (and model_shiny*.pdf where the disc has a shiny)
      rom/letter/, xd/letter/   the same pieces laid out on Letter paper (--letter): the same files as an A4 pack
      ours/, designer/, compare.json, artwork.png, ...   the generated-from-artwork route and the designer's model
    xd/dex.json            national Pokédex number -> XD archive, read from the disc once
    xd/<archive>/          an XD model's idle animation only (the idle step with --name)
    report.html
"""

import argparse
import io
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ARTWORK = (
    "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/other/official-artwork/{}.png"
)


def designer_rows(root: Path) -> dict[int, dict]:
    """dex -> the dataset row of one designer mesh: a standard model of that species alone, the
    one nearest 630 triangles (the archive's Medium)."""
    catalog = json.loads((root / "data" / "catalog.json").read_text("utf-8"))
    index = json.loads((root / "dataset" / "index.json").read_text("utf-8"))
    kind = {m["id"]: m for m in catalog["models"]}
    out: dict[int, dict] = {}
    for r in index["meshes"]:
        m = kind.get(r["model_id"])
        dex = m.get("dex") if m else None
        dex = dex[0] if isinstance(dex, list) and len(dex) == 1 else dex
        if not m or r["role"] != "model" or m.get("kind") != "standard" or not isinstance(dex, int):
            continue
        if not 150 <= r["triangles"] <= 2000 or r["parts"] <= 3:
            continue
        if dex not in out or abs(r["triangles"] - 630) < abs(out[dex]["triangles"] - 630):
            out[dex] = r
    return out


def designer_mesh(root: Path, row: dict):
    """The designer's mesh with its textures, read from the PDO in the archive pack."""
    import extract_models

    import pdo
    import unfold as uf

    for pack in sorted((root / "archive" / "packs").rglob(row["pack"])):
        for name, data in extract_models.pdos_in(pack):
            if name.replace("\\", "/").split("/")[-1] == row["pdo"].replace("\\", "/").split("/")[-1]:
                return uf.mesh_from_pdo(pdo.parse(data))
    raise FileNotFoundError(f"{row['pdo']} in {row['pack']}")


def plain_background(im: Image.Image) -> tuple[int, int, int]:
    """A plain colour far from every colour of the subject, so background removal can tell them apart
    (a grey-purple subject on mid grey came back as a flat card with the picture on it)."""
    px = np.asarray(im.convert("RGBA")).reshape(-1, 4).astype(float)
    subject = px[px[:, 3] > 128][::7, :3]
    choices = [(255, 255, 255), (128, 128, 128), (0, 0, 0), (0, 160, 70), (230, 60, 200), (40, 110, 230)]
    if not len(subject):
        return choices[0]
    # distance to the nearest tenth of the subject's pixels, so one stray colour does not decide
    score = [np.percentile(np.linalg.norm(subject - np.array(c), axis=1), 10) for c in choices]
    return choices[int(np.argmax(score))]


def prepare(root: Path, dex: list[int], comfy_input: Path):
    graph = json.loads((root / "comfy" / "trellis2_vertex_colour_image_to_3d_api.json").read_text("utf-8"))
    for d in dex:
        folder = root / "out" / "batch" / f"{d:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        art = folder / "artwork.png"
        if not art.exists():
            with urllib.request.urlopen(ARTWORK.format(d), timeout=60) as r:
                art.write_bytes(r.read())
        im = Image.open(art).convert("RGBA")
        bg = Image.new("RGBA", im.size, (*plain_background(im), 255))
        bg.alpha_composite(im)
        name = f"papercraft_{d:03d}.png"
        comfy_input.mkdir(parents=True, exist_ok=True)
        bg.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS).save(comfy_input / name)
        g = json.loads(json.dumps(graph))
        g["1"]["inputs"]["image"] = f"{comfy_input.name}/{name}"
        g["38"]["inputs"]["filename_prefix"] = f"papercraft_{d:03d}"
        (folder / "graph_api.json").write_text(json.dumps(g, indent=1), "utf-8")
        print("prepared", d)


def palette_distance(a: np.ndarray, b: np.ndarray) -> float:
    """How far apart two sets of colours are: mean distance (0-255 units) from each colour of one
    to the nearest of the other, both ways, on coarse colour histograms."""

    def main_colours(px):
        q = (px // 24).astype(int)
        keys, counts = np.unique(q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2], return_counts=True)
        keep = counts >= 0.01 * len(px)
        cols = np.stack([keys[keep] // 10000, keys[keep] // 100 % 100, keys[keep] % 100], 1) * 24 + 12
        return cols.astype(float), counts[keep] / counts[keep].sum()

    (ca, wa), (cb, wb) = main_colours(a), main_colours(b)
    d = np.linalg.norm(ca[:, None] - cb[None], axis=2)
    return float(((d.min(1) * wa).sum() + (d.min(0) * wb).sum()) / 2)


def surface_colours(mesh) -> np.ndarray:
    """Colours of a mesh's surface, one sample per face corner region, weighted by nothing (n,3)."""
    import project_view as pv

    out = []
    for mat in np.unique(mesh.mats):
        sel = mesh.mats == mat
        tex = mesh.textures[mat] if mat < len(mesh.textures) else None
        if tex is None:
            out.append(np.repeat(np.array([mesh.colors[mat][:3]], float), int(sel.sum()), 0))
            continue
        import unfold as uf

        sub = uf.Mesh(
            mesh.verts, mesh.faces[sel], mesh.uvs[sel], np.zeros(int(sel.sum()), int), [tex], [None]
        )
        out.append(pv.face_colours(sub))
    return np.concatenate(out)


def post(root: Path, dex: list[int], comfy_output: Path, blender: str):
    import project_view as pv
    import unfold as uf

    designers = designer_rows(root)
    for d in dex:
        folder = root / "out" / "batch" / f"{d:03d}"
        glbs = sorted(comfy_output.rglob(f"papercraft_{d:03d}_*.glb"), key=lambda p: p.stat().st_mtime)
        if not glbs:
            print(d, "no GLB yet")
            continue
        row = designers.get(d)
        faces = row["triangles"] if row else 630
        low = folder / "model_lowpoly.obj"
        if not low.exists():
            tmp = folder / "model.glb"
            cmd = [blender, "-b", "-P", str(HERE / "blender_lowpoly.py"), "--", str(glbs[-1]), str(folder),
                   "--faces", str(faces), "--height-mm", "110"]  # fmt: skip
            subprocess.run(cmd, check=True, capture_output=True)
            for ext in ("obj", "png"):
                (folder / f"{glbs[-1].stem}_lowpoly.{ext}").replace(folder / f"model_lowpoly.{ext}")
            tmp.unlink(missing_ok=True)
        mesh = uf.mesh_from_obj(low, folder / "model_lowpoly.png")
        dims = np.ptp(mesh.verts, axis=0)
        if dims.min() < 0.08 * dims.max():  # the 3D model drew the picture on a flat card
            failed = {"dex": d, "failed": "the 3D model returned a flat card, not a solid shape"}
            if row:
                failed["designer_model"] = {"title": row["title"], "triangles": row["triangles"]}
            (folder / "compare.json").write_text(json.dumps(failed, indent=1), "utf-8")
            print(d, "FAILED:", failed["failed"])
            continue
        picture = Image.open(folder / "artwork.png")
        mask = pv.subject_mask(picture)
        rgb = np.asarray(picture.convert("RGB"))
        yaw, pitch = pv.find_camera(
            mesh.verts, mesh.faces, mask, (pv.face_colours(mesh), rgb), log=lambda *_: None
        )
        cam = pv.Camera(mesh.verts, mesh.faces, yaw, pitch, mask)
        guide = np.asarray(Image.open(folder / "model_lowpoly.png").convert("RGB").resize((2048, 2048)))
        texture, share = pv.paint(mesh, cam, rgb, mask, 2048, log=lambda *_: None, guide=guide)
        Image.fromarray(texture).save(folder / "model_painted.png")
        pv.pose_sheet(mesh, cam, texture, picture).save(folder / "model_pose.png")
        finish(root, d, folder, row, {
            "camera_deg": [round(float(np.degrees(yaw))), round(float(np.degrees(pitch)))],
            "painted_from_picture_%": round(share["picture"] + share["mirror"], 1),
        })  # fmt: skip


def finish(root: Path, d: int, folder: Path, row: dict | None, info: dict):
    """Unfold folder/model_lowpoly.obj with model_painted.png, measure it against the designer's model
    and write compare.json (info = what is known about how it was painted)."""
    import eval_unfold as ev
    import project_view as pv
    import unfold as uf

    low = folder / "model_lowpoly.obj"
    picture = Image.open(folder / "artwork.png")
    art = np.asarray(picture.convert("RGB"))[pv.subject_mask(picture)]
    mesh = uf.mesh_from_obj(low, folder / "model_painted.png")
    mesh.scale = 110.0 / float(np.ptp(mesh.verts[:, 1]))
    pv.turnaround([uf.mesh_from_obj(low, None), mesh]).save(folder / "sheet.png")
    page = uf.PAGES["a4"]
    stats = uf.run(mesh, folder / "ours", "model", page, 10.0, uf.MAX_FACES, 5.0, 150, False)
    net = uf.unfold(mesh, (page[0] - 30, page[1] - 30), uf.MAX_FACES, False)
    result: dict = {"dex": d, "ours": ev.net_metrics(mesh, *net, tabs=True), "pages": stats["pages"], **info}
    result["colour distance to the artwork"] = {
        "painted from the artwork": round(palette_distance(surface_colours(mesh), art), 1)
    }
    if (folder / "model_lowpoly.png").exists():
        own = uf.mesh_from_obj(low, folder / "model_lowpoly.png")
        result["colour distance to the artwork"]["model's own texture"] = round(
            palette_distance(surface_colours(own), art), 1
        )
    if row:
        dmesh = designer_mesh(root, row)
        dpage = tuple(row["page_size"])
        dnet = uf.unfold(dmesh, (dpage[0] - 30, dpage[1] - 30), 10**9, True)
        result["designer"] = ev.net_metrics(dmesh, *dnet)
        result["designer_model"] = {
            "title": row["title"],
            "triangles": row["triangles"],
            "pages": row["pages"],
        }
        result["colour distance to the artwork"]["designer's model"] = round(
            palette_distance(surface_colours(dmesh), art), 1
        )
        if not (folder / "designer" / "model_viewer.html").exists():
            uf.run(dmesh, folder / "designer", "model", dpage, 10.0, 10**9, 5.0, 100, True)
    (folder / "compare.json").write_text(json.dumps(result, indent=1), "utf-8")
    print(d, "done:", result["colour distance to the artwork"], "pieces", result["ours"]["pieces"],
          "vs", result.get("designer", {}).get("pieces"))  # fmt: skip


SIDES = {0: "the front", 90: "one side", 180: "behind", 270: "the other side"}


def guide(root: Path, dex: list[int], comfy_input: Path):
    """Grey renders of each model from the sides its picture does not show, and one graph per render
    asking an image-edit model to paint it in the character's colours (see project_view.clay)."""
    import project_view as pv
    import unfold as uf

    template = json.loads((root / "comfy" / "qwen_paint_grey_model_api.json").read_text("utf-8"))
    for d in dex:
        folder = root / "out" / "batch" / f"{d:03d}"
        out = folder / "guided"
        out.mkdir(parents=True, exist_ok=True)
        known = (
            json.loads((folder / "compare.json").read_text("utf-8"))
            if (folder / "compare.json").exists()
            else {}
        )
        mv = sorted((folder / "mv").glob("*_lowpoly.obj"))
        if mv and "camera_deg" not in known:  # shape built from generated views: paint every side
            mesh, base, turns = uf.mesh_from_obj(mv[0], None), 0, (0, 90, 180, 270)
        else:
            mesh, base, turns = (
                uf.mesh_from_obj(folder / "model_lowpoly.obj", None),
                known["camera_deg"][0],
                (180, 90, 270),
            )
        im = Image.open(folder / "artwork.png").convert("RGBA")
        white = Image.new("RGBA", im.size, (255, 255, 255, 255))
        white.alpha_composite(im)
        comfy_input.mkdir(parents=True, exist_ok=True)
        white.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS).save(
            comfy_input / f"papercraft_{d:03d}_white.png"
        )
        cameras = {}
        for turn in turns:
            yaw = (base + turn) % 360
            cameras[str(turn)] = [yaw, 8]
            render = pv.clay(mesh, np.radians(yaw), np.radians(8))
            render.save(out / f"clay_{turn}.png")
            render.save(comfy_input / f"papercraft_{d:03d}_clay_{turn}.png")
            g = json.loads(json.dumps(template))
            g["10"]["inputs"]["image"] = f"{comfy_input.name}/papercraft_{d:03d}_white.png"
            g["12"]["inputs"]["image"] = f"{comfy_input.name}/papercraft_{d:03d}_clay_{turn}.png"
            g["6"]["inputs"]["prompt"] = g["6"]["inputs"]["prompt"].replace(
                "seen from behind", f"seen from {SIDES[turn]}"
            )
            g["9"]["inputs"]["filename_prefix"] = f"papercraft_{d:03d}_guided_{turn}"
            (out / f"guided_{turn}_api.json").write_text(json.dumps(g, indent=1), "utf-8")
        (out / "cameras.json").write_text(json.dumps(cameras), "utf-8")
        print("guide", d, cameras)


def repaint(root: Path, dex: list[int], comfy_output: Path):
    """Paint each model from its picture plus the painted grey renders, unfold and measure it again."""
    import project_view as pv
    import unfold as uf

    designers = designer_rows(root)
    for d in dex:
        folder = root / "out" / "batch" / f"{d:03d}"
        cameras = json.loads((folder / "guided" / "cameras.json").read_text("utf-8"))
        known = (
            json.loads((folder / "compare.json").read_text("utf-8"))
            if (folder / "compare.json").exists()
            else {}
        )
        from_views = "0" in cameras
        if from_views:  # the shape came from generated views: it replaces the failed single-picture one
            src = sorted((folder / "mv").glob("*_lowpoly.obj"))[0]
            (folder / "model_lowpoly.obj").write_bytes(src.read_bytes())
            (folder / "model_lowpoly.png").unlink(missing_ok=True)
        mesh = uf.mesh_from_obj(folder / "model_lowpoly.obj", None)
        views = []
        if not from_views:
            picture = Image.open(folder / "artwork.png")
            mask = pv.subject_mask(picture)
            yaw, pitch = (np.radians(x) for x in known["camera_deg"])
            views.append(
                (
                    "picture",
                    np.asarray(picture.convert("RGB")),
                    mask,
                    pv.Camera(mesh.verts, mesh.faces, yaw, pitch, mask),
                    1.3,
                )
            )
        for turn, (yaw, pitch) in cameras.items():
            found = sorted(
                comfy_output.rglob(f"papercraft_{d:03d}_guided_{turn}_*.png"), key=lambda p: p.stat().st_mtime
            )
            if not found:
                print(d, "no painted view for turn", turn)
                continue
            picture = Image.open(found[-1]).convert("RGB")
            picture.save(folder / "guided" / f"painted_{turn}.png")
            mask = pv.subject_mask(picture)
            cam = pv.Camera(mesh.verts, mesh.faces, np.radians(yaw), np.radians(pitch), mask)
            views.append(
                (f"painted {SIDES[int(turn)]}", np.asarray(picture), mask, cam, 1.2 if turn == "0" else 1.0)
            )
        if not from_views:
            views = pv.match_colours(views)
        texture, share = pv.paint_views(mesh, views, 2048, log=lambda *_: None)
        Image.fromarray(texture).save(folder / "model_painted.png")
        info = {"painted_from_%": share, "camera_deg": known.get("camera_deg"),
                "painted_from_picture_%": share.get("picture", 0.0)}  # fmt: skip
        if from_views:
            info["note"] = (
                "single-picture generation gave a flat card; this shape was built from four generated views"
            )
        finish(root, d, folder, designers.get(d), info)


ROM_HEIGHT_MM = 170.0  # the designers build these species 150 to 200 mm tall; smaller leaves no room for tabs


GAME_FOLDER = {
    "rom": "Pokémon Stadium 2",
    "xd": "Pokémon XD",
}  # <dex>/rom and <dex>/xd: a species can have both


def same_cuts_fit(pos, island, page, margin: float, flap: float) -> bool:
    """Whether every piece of a net fits a page of another size, so the same cuts can be laid out on it."""
    import unfold as uf

    room = sorted((page[0] - 2 * margin - 2 * flap, page[1] - 2 * margin - 2 * flap))
    for isl in np.unique(island):
        w, h, _ = uf.min_box(np.asarray(pos)[island == isl].reshape(-1, 2))
        if min(w, h) > room[0] + 1e-9 or max(w, h) > room[1] + 1e-9:
            return False
    return True


def letter_pack(mesh, net, folder: Path, cover: dict | None, variants: dict | None) -> dict:
    """The Letter pack beside an A4 one, in folder/letter: the same cuts laid out again, as the
    designers' Letter packs are their A4 ones laid out again. Should a piece not fit the shorter
    sheet, the model is unfolded afresh for it. Returns what compare.json keeps about it."""
    import dataclasses

    import unfold as uf

    pos, island, folded, _ = net
    page = uf.PAGES["letter"]
    same = same_cuts_fit(pos, island, page, uf.MARGIN_MM, 5.0)
    if same:  # the A4 folds, given as the folds to keep
        again = dataclasses.replace(mesh, designer_fold=set(folded))
        stats = uf.run(again, folder / "letter", "model", page, uf.MARGIN_MM, 10**9, 5.0, 150, True, cover=cover, variants=variants)  # fmt: skip
        same = stats["pieces"] == len(np.unique(island)) and stats["fold_edges"] == len(folded)
    if not same:
        stats = uf.run(mesh, folder / "letter", "model", page, uf.MARGIN_MM, uf.MAX_FACES, 5.0, 150, False, cover=cover, variants=variants)  # fmt: skip
    return {"pages": stats["pages"], "pieces": stats["pieces"], "same cuts as A4": bool(same)}


def batch_root(root: Path, out: Path | None = None) -> Path:
    """Where the rom and idle steps write: root/out/batch, or the folder --out names in its place."""
    return Path(out).resolve() if out else root / "out" / "batch"


def from_rom(root: Path, dex: list[int], rom_path: Path | None, blender: str, pose=None, frame=None,
             disc_path: Path | None = None, names: tuple = (), letter: bool = False, out: Path | None = None):  # fmt: skip
    """The game's own model of each species, unfolded and measured against the designer's.

    Read from a Stadium 2 ROM image into <dex>/rom, or from an XD disc image into <dex>/xd: there
    --dex are national Pokédex numbers as well (xd.species_names finds each one's archive), unless
    names gives the archives, one per --dex in the same order. An XD model is posed from its idle
    unless told. letter: also write the same pieces on Letter paper, in a letter folder inside.

    out: a folder to write to in place of root/out/batch (serve.py builds in one and moves the
    finished net in). Everything is written there, and the names typed for the parts are read from
    there (<out>/<dex>/<rom|xd>/parts.json). Only two things still look at root/out/batch: the
    table of what the XD disc holds (xd/dex.json, kept so the disc is searched once) and whether
    the designer's net is there already, which is then not made again.
    """
    import eval_unfold as ev
    import join_parts
    import project_view as pv
    import stadium
    import unfold as uf

    rows = designer_rows(root)
    base, live = batch_root(root, out), batch_root(root)
    if disc_path:
        import gamecube
        import xd

        disc = gamecube.Disc(disc_path)
        if names and len(names) != len(dex):
            raise SystemExit(
                "with --disc, give no --name (the archives are found by number) or one for each --dex"
            )
        if not names:
            table = xd.species_names(disc, root / "out" / "batch" / "xd")
            missing = [d for d in dex if d not in table]
            if missing:
                raise SystemExit(
                    f"the disc has no model of Pokédex number {missing} (these are national numbers)"
                )
            names = tuple(table[d].removesuffix(".fsys") for d in dex)
    else:
        if rom_path is None:
            raise SystemExit("give --rom or --disc")
        rom = rom_path.read_bytes()
    sub = "xd" if disc_path else "rom"
    for at, d in enumerate(dex):
        folder = base / f"{d:03d}"
        (folder / sub).mkdir(parents=True, exist_ok=True)
        print(f"{d} {stadium.species_name(d)}: {at + 1} of {len(dex)}, reading and joining the parts ...")
        if disc_path:
            model = xd.load(disc, names[at] + ".fsys")
            clip = xd.pick_clip(model.clips(), "idle" if pose is None else pose)
            source = model.mesh(model.pose(clip, frame or 0) if clip else None)
            shown = f"{clip['number']}, frame {frame or 0}" if clip else "as stored"
            frames, ms = idle_frames(clip["frames"]) if clip else ([], 0)
            if clip and frames:
                pv.animation([model.mesh(model.pose(clip, f)) for f in frames], folder / sub / "idle.webp", ms)  # fmt: skip
        else:
            source = stadium.load(rom, d, pose, frame).mesh()
            shown = "as stored" if pose is None else f"{pose}, frame {frame or 0}"
            stadium.pose_sheet(rom, d).save(folder / sub / "poses.png")
            idle(root, [d], rom_path, None, [], out)
        tall = join_parts.fit_height(source, ROM_HEIGHT_MM)
        mesh, joined = join_parts.join(source, blender, height_mm=tall)
        for typed in join_parts.apply_part_names(mesh, folder / sub / "parts.json"):
            print("    part name typed by hand:", typed)
        mesh.scale = tall / float(np.ptp(mesh.verts[:, 1]))
        pv.turnaround([mesh]).save(folder / sub / "sheet.png")
        page = uf.PAGES["a4"]
        front = stadium.cover(stadium.species_name(d), GAME_FOLDER[sub], pv.turnaround([mesh], 500))
        shiny = xd.shiny_textures(disc, names[at] + ".fsys", mesh) if disc_path else stadium.shiny_textures(rom, d, mesh)  # fmt: skip
        variants = {"shiny": shiny} if shiny else None
        print(f"{d}: joined, {len(mesh.faces)} triangles; unfolding ...")
        stats = uf.run(mesh, folder / sub, "model", page, uf.MARGIN_MM, uf.MAX_FACES, 5.0, 150, False, cover=front,
                       variants=variants)  # fmt: skip
        net = uf.unfold(mesh, (page[0] - 30, page[1] - 30), uf.MAX_FACES, False)
        result = {
            "dex": d,
            "name": stadium.species_name(d),
            "triangles": joined["triangles as modelled"],
            "joined": joined,
            "pose": shown,
            "game": f"Pokémon XD ({names[at]})" if disc_path else "Pokémon Stadium 2",
            "pages": stats["pages"],
            "metrics": ev.net_metrics(mesh, *net, tabs=True),
        }
        if disc_path:
            result["archive"] = names[at]
        if letter:
            print(f"{d}: the same on Letter paper ...")
            result["letter"] = letter_pack(mesh, net, folder / sub, front, variants)
        if d in rows:
            row = rows[d]
            dmesh = designer_mesh(root, row)
            dpage = tuple(row["page_size"])
            dnet = uf.unfold(dmesh, (dpage[0] - 30, dpage[1] - 30), 10**9, True)
            result["designer"] = ev.net_metrics(dmesh, *dnet)
            result["designer_model"] = {k: row[k] for k in ("title", "triangles", "pages")}
            if not any((b / f"{d:03d}" / "designer" / "model_viewer.html").exists() for b in (base, live)):
                uf.run(dmesh, folder / "designer", "model", dpage, 10.0, 10**9, 5.0, 100, True)
        (folder / sub / "compare.json").write_text(json.dumps(result, indent=1), "utf-8")
        print(d, f"from {result['game']}:", len(mesh.faces), "triangles,", stats["pieces"], "pieces,", stats["pages"],
              "pages, gap", stats["closure_gap_mm"], *(["; Letter:", result["letter"]] if letter else []))  # fmt: skip


KEYS = ["pieces", "tri per piece (median)", "cuts closing a piece on itself %", "closure gap mm (simulated assembly)",
        "build: largest plug (edges)", "cut rate at 60-180 deg %", "cut rate at 0-10 deg %"]  # fmt: skip


def idle_frames(count: int, most: int = 60) -> tuple[list[int], int]:
    """Which frames of a 30-a-second animation to show, and how long each stays up (ms), `most` at most."""
    every = max(2, -(-count // most))
    return list(range(0, count, every)), round(every * 1000 / 30)


def idle(root: Path, dex: list[int], rom_path: Path | None, disc_path: Path | None, names: list[str],
         out: Path | None = None):  # fmt: skip
    """Each species' idle animation as a picture that plays, for the report. Nothing is unfolded.
    out: a folder to write to in place of root/out/batch (the XD disc's table stays where it is)."""
    import project_view as pv
    import stadium

    base = batch_root(root, out)
    if rom_path:
        rom = stadium.to_z64(rom_path.read_bytes())
        for d in dex:
            first = stadium.load(rom, d, "idle", 0)
            if first.clip is None:
                print(d, "has no idle animation")
                continue
            frames, ms = idle_frames(first.clip.frames)
            (base / f"{d:03d}" / "rom").mkdir(parents=True, exist_ok=True)
            pv.animation([stadium.load(rom, d, "idle", f).mesh() for f in frames], base / f"{d:03d}" / "rom" / "idle.webp", ms)  # fmt: skip
            print(d, "idle:", first.clip.frames, "frames")
    if disc_path:
        import gamecube
        import xd

        disc = gamecube.Disc(disc_path)
        (base / "xd").mkdir(parents=True, exist_ok=True)
        table = xd.species_names(disc, batch_root(root) / "xd")  # national Pokédex number -> archive
        for label, name in [(f"{d:03d}", table[d]) for d in dex if not rom_path] + [(n, n + ".fsys") for n in names]:  # fmt: skip
            model = xd.load(disc, name)
            clip = xd.pick_clip(model.clips(), "idle")
            if clip is None:
                print(label, "has no idle animation")
                continue
            frames, ms = idle_frames(clip["frames"])
            meshes = [model.mesh(model.pose(clip, f)) for f in frames]
            (base / "xd" / label).mkdir(parents=True, exist_ok=True)
            pv.animation(meshes, base / "xd" / label / "idle.webp", ms)
            pv.turnaround([meshes[0]]).save(base / "xd" / label / "sheet.png")
            (base / "xd" / label / "model.json").write_text(json.dumps(
                {"archive": name, "species": model.species, "dex": xd.dex_of(name, model.species),
                 "triangles": len(meshes[0].faces), "frames": clip["frames"]}), "utf-8")  # fmt: skip
            print(label, "idle:", clip["frames"], "frames")


def poses_link(base: Path, folder: str, label: str) -> str:
    """A link to the species' page in the pose player, where one was made beside the batch."""
    page = base.parent / folder / f"{label}_poses.html"
    return f" <a href='../{folder}/{page.name}'>Every animation, frame by frame</a>." if page.exists() else ""


def rom_block(base: Path, d: str, sub: str = "rom") -> list[str]:
    """The report's section for a game's own model of a species (sub: rom for Stadium 2, xd), if the rom step made one."""
    if not (base / d / sub / "model_viewer.html").exists():
        return []
    rom = json.loads((base / d / sub / "compare.json").read_text("utf-8"))
    m = rom["metrics"]
    lt = rom.get("letter") if (base / d / sub / "letter" / "model.pdf").exists() else None
    against = []
    if "designer" in rom and not (base / d / "compare.json").exists():  # else the generated section shows it
        dm = rom["designer_model"]
        rows = "".join(
            f"<tr><th>{k}</th><td>{rom['designer'][k]:.2f}</td><td>{m[k]:.2f}</td></tr>" for k in KEYS
        )
        against = [f"<h3>Against the designer's: {dm['title']}</h3><iframe src='{d}/designer/model_viewer.html'></iframe>"
                   f"<table><tr><th></th><th>designer</th><th>game model</th></tr><tr><th>triangles</th><td>{dm['triangles']}</td>"
                   f"<td>{rom['triangles']}</td></tr><tr><th>pages</th><td>{dm['pages']}</td><td>{rom['pages']}</td></tr>{rows}</table>"]  # fmt: skip
    return [
        f"<h3>The game's own model, read from {rom.get('game', 'the ROM')}</h3><div><img src='{d}/{sub}/sheet.png' "
        f"style='height:auto;max-width:900px'></div><iframe src='{d}/{sub}/model_viewer.html'></iframe>"
        + (
            f"<div><img src='{d}/{sub}/idle.webp' style='height:300px'></div><p>its idle animation, as the game "
            f"plays it.{poses_link(base, 'poses', d)}</p>"
            if (base / d / sub / "idle.webp").exists()
            else ""
        )
        + (
            f"<div><img src='{d}/{sub}/poses.png' style='height:auto;max-width:900px'></div><p>frames of "
            f"its idle animation; the model above is posed: {rom.get('pose', 'as stored')}</p>"
            if (base / d / sub / "poses.png").exists()
            else ""
        )
        + f"<p>{rom['joined']['parts before']} parts joined into one surface ({rom['joined']['hidden triangles dropped']} "
        f"hidden fragments dropped, {rom['joined']['holes filled']} gaps closed). "
        f"{rom['triangles']} triangles, {m['pieces']} pieces on {rom['pages']} pages, closure gap "
        f"{m['closure gap mm (simulated assembly)']:.2f} mm, hardest closing piece "
        f"{m['build: largest plug (edges)']:.0f} edges, {m['cuts with a loose strip %']:.0f}% of cuts on loose strips. "
        f"Net: <a href='{d}/{sub}/model.pdf'>model.pdf</a>, <a href='{d}/{sub}/model_lineless.pdf'>without fold lines</a>, "
        + (
            f"<a href='{d}/{sub}/model_shiny.pdf'>shiny</a>, "
            f"<a href='{d}/{sub}/model_shiny_lineless.pdf'>shiny without fold lines</a>, "
            if (base / d / sub / "model_shiny.pdf").exists()
            else ""
        )
        + (
            f"<a href='{d}/{sub}/model.pdo'>Pepakura file</a>, "
            if (base / d / sub / "model.pdo").exists()
            else ""
        )
        + f"<a href='{d}/{sub}/model_instructions.txt'>instructions</a>"
        + (
            f". On Letter paper ({lt['pages']} pages, "
            + ("the same pieces" if lt.get("same cuts as A4") else f"unfolded again: {lt['pieces']} pieces")
            + f"): <a href='{d}/{sub}/letter/model.pdf'>model.pdf</a>, "
            f"<a href='{d}/{sub}/letter/model_lineless.pdf'>without fold lines</a>, "
            + (
                f"<a href='{d}/{sub}/letter/model_shiny.pdf'>shiny</a>, "
                if (base / d / sub / "letter" / "model_shiny.pdf").exists()
                else ""
            )
            + f"<a href='{d}/{sub}/letter/model.pdo'>Pepakura file</a>"
            if lt
            else ""
        )
        + "</p>",
        *against,
    ]


def report(root: Path):
    import stadium

    base = root / "out" / "batch"
    every = [json.loads(p.read_text("utf-8")) for p in sorted(base.glob("*/compare.json"))]
    rows = [r for r in every if "failed" not in r]
    keys = KEYS
    html = ["<!doctype html><meta charset='utf-8'><title>Generated against designer</title>",
            "<style>body{font:14px system-ui;margin:20px}td,th{padding:4px 10px;text-align:right}"
            "iframe{width:420px;height:330px;border:1px solid #ccc}img{height:150px}h2{margin-top:36px}</style>",
            "<h1>Generated models against the designers'</h1>",
            f"<p>{len(rows)} of {len(every)} species generated a usable shape. For each: the artwork, the artwork "
            "beside the painted model from the camera angle found, then the generated model (left) and the "
            "designer's (right), both of which turn and can be dragged.</p>"]  # fmt: skip
    both = [r for r in rows if "designer" in r]
    if both:
        html.append(
            "<h2>Medians over the species with a designer model</h2><table><tr><th></th><th>designer</th><th>generated</th></tr>"
        )
        for k in keys:
            html.append(f"<tr><th>{k}</th><td>{np.nanmedian([r['designer'][k] for r in both]):.2f}</td>"
                        f"<td>{np.nanmedian([r['ours'][k] for r in both]):.2f}</td></tr>")  # fmt: skip
        html.append("</table>")
    names = ["model's own texture", "painted from the artwork", "designer's model"]
    html.append("<h2>Colour distance to the artwork (0 = same main colours)</h2><table><tr><th>median</th>")
    html += [
        f"<td>{n}: {np.median([r['colour distance to the artwork'][n] for r in rows if n in r['colour distance to the artwork']]):.1f}</td>"
        for n in names
    ]
    html.append("</tr></table>")
    for r in rows:
        d = f"{r['dex']:03d}"
        title = r.get("designer_model", {}).get("title", "no designer model")
        html.append(f"<h2>#{r['dex']} &mdash; designer: {title}</h2><div><img src='{d}/artwork.png'> "
                    f"" + (f"<img src='{d}/model_pose.png'>" if (base / d / "model_pose.png").exists() else "") + "</div>")  # fmt: skip
        if (base / d / "sheet.png").exists():
            html.append(f"<div><img src='{d}/sheet.png' style='height:auto;max-width:900px'></div>"
                        "<p>the generated model from four sides: its shape, and as painted</p>")  # fmt: skip
        got = rom_block(base, d) + rom_block(base, d, "xd")
        html += got + (["<h3>Generated from the artwork</h3>"] if got else [])
        html.append(f"<iframe src='{d}/ours/model_viewer.html'></iframe>")
        if (base / d / "hunyuan" / "compare.png").exists():
            extra = (f"<h3>Texturing model tried on this one (Hunyuan3D-2.1 Paint)</h3><div><img src='{d}/hunyuan/compare.png' "
                     "style='height:auto;max-width:900px'></div><p>top: its own textured model; middle: its colours on the "
                     "low-poly shape; bottom: the route used above (picture plus painted grey renders)</p>")  # fmt: skip
        else:
            extra = ""
        if "designer" in r:
            html.append(f"<iframe src='{d}/designer/model_viewer.html'></iframe>")
        how = r.get("painted_from_%")
        if how:
            html.append(
                "<p>surface painted from: " + ", ".join(f"{k} {v:.0f}%" for k, v in how.items()) + "</p>"
            )
        else:
            html.append(
                f"<p>painted from the picture or its mirror: {r['painted_from_picture_%']}% of the surface</p>"
            )
        html.append(extra)
        if r.get("note"):
            html.append(f"<p>{r['note']}</p>")
        if (base / d / "guided").is_dir():
            html.append("<div>" + "".join(f"<img src='{d}/guided/{p.name}'> " for p in sorted((base / d / "guided").glob("painted_*.png"))) + "</div>"
                        "<p>the sides the picture does not show, as an image model painted grey renders of this model</p>")  # fmt: skip
    for r in every:
        if "failed" in r:
            d = f"{r['dex']:03d}"
            html.append(f"<h2>#{r['dex']} &mdash; {r.get('designer_model', {}).get('title', '')}: not generated</h2>"
                        f"<div><img src='{d}/artwork.png'></div><p>{r['failed']}</p>")  # fmt: skip
    for d in sorted(p.name for p in base.iterdir() if p.name.isdigit()):  # species done from the games only
        blocks = rom_block(base, d) + rom_block(base, d, "xd")
        if blocks and not (base / d / "compare.json").exists():
            html += [
                f"<h2>#{int(d)} {stadium.species_name(int(d))} &mdash; from the game's model only</h2>",
                *blocks,
            ]
    found = sorted((base / "xd").glob("*/idle.webp"))
    if found:
        from xd import dex_of as xd_dex

        html.append("<h2>Pokémon XD models</h2><p>Read from the disc and posed from the idle animation; "
                    "none of these is unfolded here.</p>")  # fmt: skip
    for p in found:
        label = p.parent.name
        m = json.loads((p.parent / "model.json").read_text("utf-8"))
        known = m.get("dex") or xd_dex(m["archive"], m["species"])
        html.append(f"<h3>{m['archive'][:-5]}" + (f" (#{known} {stadium.species_name(known)})" if known else "") + "</h3>"
                    f"<div><img src='xd/{label}/idle.webp' style='height:300px'> <img src='xd/{label}/sheet.png' "
                    f"style='height:auto;max-width:900px'></div><p>{m['triangles']} triangles; the idle is "
                    f"{m['frames']} frames.{poses_link(base, 'poses_xd', label)}</p>")  # fmt: skip
    (base / "report.html").write_text("\n".join(html), "utf-8")
    print("wrote", base / "report.html", "for", len(rows), "species")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "post", "guide", "repaint", "rom", "idle", "report"])
    ap.add_argument("--rom", type=Path, help="a Pokémon Stadium 2 ROM image you own (for the rom step)")
    ap.add_argument("--disc", type=Path, help="a Pokémon XD disc image you own (rom and idle steps)")
    ap.add_argument(
        "--name",
        nargs="+",
        default=[],
        help="XD archive names such as pkx_deoxys_atk (rom step: one per --dex, in place of the species' plain archive)",
    )
    ap.add_argument(
        "--letter", action="store_true", help="rom step: also lay the same pieces out on Letter paper"
    )
    ap.add_argument(
        "--out",
        type=Path,
        help="rom and idle steps: write to this folder in place of ROOT/out/batch (the report reads ROOT/out/batch)",
    )
    ap.add_argument("root", type=Path)
    ap.add_argument("--dex", type=int, nargs="+", default=[])
    ap.add_argument("--comfy-input", type=Path)
    ap.add_argument("--comfy-output", type=Path)
    ap.add_argument("--blender", default="blender")
    ap.add_argument(
        "--pose", help="rom step: pose the models from an animation (idle, faint, ... or its number)"
    )
    ap.add_argument("--frame", type=int, help="rom step: which frame of that animation")
    a = ap.parse_args()
    root = a.root.resolve()
    if a.step == "prepare":
        prepare(root, a.dex, a.comfy_input)
    elif a.step == "post":
        post(root, a.dex, a.comfy_output, a.blender)
    elif a.step == "guide":
        guide(root, a.dex, a.comfy_input)
    elif a.step == "rom":
        from_rom(
            root, a.dex, a.rom, a.blender, int(a.pose) if a.pose and a.pose.isdigit() else a.pose, a.frame,
            a.disc, tuple(a.name), a.letter, a.out,
        )  # fmt: skip
    elif a.step == "idle":
        idle(root, a.dex, a.rom, a.disc, a.name, a.out)
    elif a.step == "repaint":
        repaint(root, a.dex, a.comfy_output)
    else:
        report(root)


if __name__ == "__main__":
    import faulthandler

    faulthandler.enable()  # a native fault (an illegal instruction, say) leaves the Python stack in the log
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
