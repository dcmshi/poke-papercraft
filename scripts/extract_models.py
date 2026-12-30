"""Pull the 3D meshes and unfold layouts out of the downloaded packs.

    python -I scripts/extract_models.py ROOT [--limit N]

For each catalogued model, opens one pack (A4 preferred), parses every .pdo inside and writes
    dataset/meshes/<model id>__<n>.json   mesh + per-edge cut/fold labels + 2D unfold positions
    dataset/index.json                    one row per mesh with stats and catalogue tags
Packs are read in place (zip) or unpacked to a temporary folder (rar, via Windows' bsdtar).
"""

import io
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script folder from the path
import pdo  # noqa: E402

BSDTAR = r"C:\Windows\System32\tar.exe"


def pdos_in(pack):
    """Yield (name, bytes) for each .pdo inside a pack file."""
    if pack.suffix.lower() == ".pdo":
        yield pack.name, pack.read_bytes()
    elif zipfile.is_zipfile(pack):
        with zipfile.ZipFile(pack) as z:
            for i in z.infolist():
                if i.filename.lower().endswith(".pdo"):
                    yield i.filename, z.read(i)
    else:
        tmp = Path(tempfile.mkdtemp(prefix="pdo_"))
        try:
            p = subprocess.run([BSDTAR, "-xf", str(pack), "-C", str(tmp)], capture_output=True, text=True)
            found = sorted(tmp.rglob("*"))
            if p.returncode != 0 and not found:
                raise OSError("cannot unpack: " + p.stderr.strip()[:120])
            for f in found:
                if f.is_file() and f.suffix.lower() == ".pdo":
                    yield str(f.relative_to(tmp)), f.read_bytes()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def compact(model):
    """Mesh JSON for the dataset: geometry, per-face piece id, labelled edges, unfold layout."""
    objs = []
    for o in model["objects"]:
        objs.append(
            {
                "name": o["name"],
                "vertices": [[round(c, 4) for c in v] for v in o["vertices"]],
                "faces": [
                    {
                        "v": [fv["v"] for fv in f["verts"]],
                        "part": f["part"],
                        "mat": f["mat"],
                        "uv": [[round(c, 5) for c in fv["uv"]] for fv in f["verts"]],
                        "pos2d": [[round(c, 3) for c in fv["pos2d"]] for fv in f["verts"]],
                        "flap": [bool(fv["flap"]) for fv in f["verts"]],
                    }
                    for f in o["faces"]
                ],
                "edges": [
                    [
                        e["v1"],
                        e["v2"],
                        e["f1"],
                        -1 if e["f2"] is None else e["f2"],
                        "fold" if e["connected"] else ("cut" if e["f2"] is not None else "boundary"),
                    ]
                    for e in o["edges"]
                ],
            }
        )
    return {
        "objects": objs,
        "materials": [{"name": m["name"], "textured": bool(m["texture"])} for m in model["materials"]],
        "parts": [
            {"obj": p["obj"], "bbox": p["bbox"], "name": p["name"]}
            for p in (model["unfold"] or {"parts": []})["parts"]
        ],
        "page_size": model["settings"]["page_size"],
    }


def main():
    root = Path(sys.argv[1]).resolve()
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    cat = json.loads((root / "data" / "catalog.json").read_text("utf-8"))
    out = root / "dataset" / "meshes"
    out.mkdir(parents=True, exist_ok=True)
    rows, problems = [], []
    todo = cat["models"][:limit] if limit else cat["models"]
    for n, m in enumerate(todo, 1):
        packs = [root / "archive" / "packs" / d["file"] for d in m["downloads"]]
        packs = [p for p in packs if p.exists()]
        packs.sort(key=lambda p: ("a4" not in p.name.lower(), p.name.lower()))
        got, seen_names = 0, set()
        for pack in packs:
            if got and ("letter" in pack.name.lower() or "_l." in pack.name.lower()):
                continue  # same model on Letter paper
            try:
                for name, data in pdos_in(pack):
                    stem = Path(name).stem.lower()
                    if stem in seen_names:
                        continue
                    seen_names.add(stem)
                    try:
                        model = pdo.parse(data, textures=False)
                    except Exception as ex:
                        problems.append(
                            {"model": m["title"], "pack": pack.name, "pdo": name, "error": str(ex)[:100]}
                        )
                        continue
                    got += 1
                    mesh_id = f"{m['id']}__{got}"
                    (out / f"{mesh_id}.json").write_text(json.dumps(compact(model)), "utf-8")
                    rows.append(
                        {
                            "mesh": mesh_id,
                            "model_id": m["id"],
                            "title": m["title"],
                            "pdo": Path(name).name,
                            "pack": pack.name,
                            "role": "base" if "base" in (name + pack.name).lower() else "model",
                            "dex": m["dex"],
                            "gens": m["gens"],
                            "types": m["types"],
                            "difficulty": m["difficulty"],
                            "kind": m["kind"],
                            "designers": m["designers"],
                            "pages": m["pages"],
                            "pieces": m["pieces"],
                            **pdo.stats(model),
                        }
                    )
            except Exception as ex:
                problems.append({"model": m["title"], "pack": pack.name, "pdo": None, "error": str(ex)[:120]})
        if not got and not any(p["model"] == m["title"] for p in problems):
            problems.append(
                {
                    "model": m["title"],
                    "pack": None,
                    "pdo": None,
                    "error": "no .pdo in pack" if packs else "no pack on disk",
                }
            )
        if n % 50 == 0:
            print(f"[{n}/{len(todo)}] meshes so far: {len(rows)}", flush=True)
    (root / "dataset" / "index.json").write_text(
        json.dumps({"meshes": rows, "problems": problems}, indent=1), "utf-8"
    )
    n_models = len({r["model_id"] for r in rows})
    print(f"meshes: {len(rows)} from {n_models} of {len(todo)} models; problems: {len(problems)}")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
