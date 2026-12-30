"""Write site/catalog.js for the viewer from data/catalog.json and what is on disk.

python -I scripts/build_site.py ROOT
"""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
cat = json.loads((root / "data" / "catalog.json").read_text("utf-8"))

models: list[dict] = []
for m in cat["models"]:
    packs: list[dict] = []
    for d in m["downloads"]:
        f = root / "archive" / "packs" / d["file"]
        size = f.stat().st_size if f.exists() else 0
        packs.append({"label": d["label"], "url": d["url"], "file": d["file"], "size": size})
    img = m["image"] if m["image"] and (root / "archive" / "images" / m["image"]).exists() else None
    models.append(
        {
            k: m[k]
            for k in (
                "id",
                "title",
                "kind",
                "url",
                "date",
                "dex",
                "gens",
                "types",
                "difficulty",
                "designers",
                "designer_text",
                "tags",
                "pages",
                "pieces",
                "size",
                "notes",
            )
        }
        | {"image": img, "packs": packs}
    )

out = {
    "generated": cat["generated"],
    "species": [[s["dex"], s["name"], s["gen"], s["types"]] for s in cat["species"]],
    "models": models,
}
(root / "site").mkdir(exist_ok=True)
(root / "site" / "catalog.js").write_text(
    "window.CATALOG = " + json.dumps(out, ensure_ascii=False) + ";\n", "utf-8"
)
have = sum(1 for m in models for p in m["packs"] if p["size"])
total = sum(len(m["packs"]) for m in models)
print(f"site/catalog.js written: {len(models)} models, {have}/{total} pack links available locally")
