"""scripts/serve.py against a small made-up tree: no archive, ROM or browser."""

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import serve

METRICS = {
    "pieces": 39,
    "tri per piece (median)": 17.0,
    "closure gap mm (simulated assembly)": 0.0004,
    "build: largest plug (edges)": 10.0,
    "cuts with a loose strip %": 5.07,
    "valley folds kept %": float("nan"),
}


def net(folder: Path, game: str, pages: int = 3, designer: bool = False):
    folder.mkdir(parents=True)
    data = {"triangles": 594, "pose": "0, frame 0", "game": game, "pages": pages, "metrics": METRICS,
            "joined": {"parts before": 2, "hidden triangles dropped": 404, "holes filled": 0}}  # fmt: skip
    if designer:
        data["designer"] = {"pieces": 61}
        data["designer_model"] = {"title": "MUDKIP", "triangles": 616, "pages": 3}
    (folder / "compare.json").write_text(json.dumps(data), "utf-8")
    for name in ("model.pdf", "model_viewer.html", "model_instructions.txt", "sheet.png"):
        (folder / name).write_bytes(b"x")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    (r / "data").mkdir(parents=True)
    catalog = {
        "species": [{"dex": d, "name": n, "gen": g, "types": ["Water"]}
                    for d, n, g in [(7, "Squirtle", 1), (8, "Wartortle", 1), (258, "Mudkip", 3), (259, "Marshtomp", 3)]],
        "models": [
            {"id": "1", "title": "MUDKIP", "kind": "standard", "dex": [258], "pages": 3, "pieces": 61,
             "downloads": [{"label": "A4", "file": "DLPacks/Mudkip_A4.zip"}]},
            {"id": "2", "title": "SQUIRTLE CHIBI", "kind": "chibi", "dex": [7]},
        ],
    }  # fmt: skip
    (r / "data" / "catalog.json").write_text(json.dumps(catalog), "utf-8")
    net(r / "out" / "batch" / "007" / "rom", "Pokémon Stadium 2", pages=4)
    net(r / "out" / "batch" / "258" / "rom", "Pokémon XD (pkx_mizugorou)", designer=True)
    (r / "out" / "batch" / "258" / "rom" / "model_shiny.pdf").write_bytes(b"x")
    (r / "out" / "batch" / "259" / "rom").mkdir(parents=True)
    (r / "out" / "batch" / "259" / "rom" / "compare.json").write_text(
        '{"metrics": {"pie', "utf-8"
    )  # half written
    (r / "out" / "research").mkdir()
    (r / "out" / "research" / "job.log").write_bytes(b"step 1\nstep 2\n")
    (r / "secret.txt").write_text("not for the page", "utf-8")
    (tmp_path / "outside.txt").write_text("outside the repository", "utf-8")
    return r


@pytest.fixture
def served(root: Path):
    server = serve.make_server(root, port=0, watch_every_s=0.05)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", server
    server.shutdown()
    server.server_close()


def fetch(url: str, **headers) -> tuple[int, bytes, str]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=10) as r:
            return r.status, r.read(), r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers.get("Content-Type", "")


def test_safe_path_keeps_to_the_served_folders(root: Path):
    assert (
        serve.safe_path(root, "out/batch/007/rom/model.pdf")
        == root / "out" / "batch" / "007" / "rom" / "model.pdf"
    )
    for rel in ["", "out", "secret.txt", "data/catalog.json", "out/../secret.txt", "out/batch/../../secret.txt",
                "../outside.txt", "out/../../outside.txt", "out//batch", "out/./batch", "out\\..\\secret.txt",
                "/out/batch", "out/batch/C:/x", "out/batch/x\0", "scripts/serve.py", "outside/x"]:  # fmt: skip
        assert serve.safe_path(root, rel) is None, rel


def test_coverage_from_a_small_tree(root: Path):
    cover = serve.Site(root).coverage()
    by = {s["dex"]: s for s in cover["species"]}
    assert [s["name"] for s in cover["species"]] == ["Squirtle", "Wartortle", "Mudkip", "Marshtomp"]
    assert by[7]["designer"] == {"kind": "other", "models": 1, "on_disk": False}
    assert by[7]["nets"]["stadium"]["pages"] == 4 and by[7]["nets"]["stadium"]["pieces"] == 39
    assert by[258]["designer"]["kind"] == "standard"
    assert set(by[258]["nets"]) == {"xd"} and by[258]["nets"]["xd"]["shiny"] and by[258]["nets"]["xd"]["pdf"]
    assert by[8]["designer"] is None and by[8]["nets"] == {}
    assert by[259]["nets"] == {}  # a half-written file is not a net yet
    assert cover["totals"] == {"species": 4, "designer": 2, "designer_standard": 1, "stadium": 1, "xd": 1, "artwork": 0,
                               "ours": 2, "ours_and_designer": 2, "ours_without_designer": 0, "neither": 2}  # fmt: skip


def test_coverage_without_a_catalogue(tmp_path: Path):
    cover = serve.Site(tmp_path).coverage()
    assert len(cover["species"]) == 386 and cover["species"][385]["gen"] == 3
    assert cover["totals"]["ours"] == 0 and cover["report"] is None


def test_pages_and_json(served):
    base, _ = served
    status, body, kind = fetch(base + "/")
    assert status == 200 and kind.startswith("text/html") and b"/static/app.js" in body
    assert fetch(base + "/species/258")[0] == 200
    assert fetch(base + "/static/app.js")[0] == 200 and fetch(base + "/static/app.css")[0] == 200

    status, body, kind = fetch(base + "/api/coverage")
    cover = json.loads(body)
    assert status == 200 and kind.startswith("application/json")
    assert {"version", "totals", "species", "xd_models", "report"} <= set(cover)
    assert {"dex", "name", "gen", "types", "sprite", "designer", "nets"} <= set(cover["species"][0])

    sp = json.loads(fetch(base + "/api/species/258")[1])
    assert sp["name"] == "Mudkip" and sp["previous"]["dex"] == 8 and sp["next"]["dex"] == 259
    (one,) = sp["nets"]
    assert one["source"] == "xd" and one["files"]["pdf"] == "/files/out/batch/258/rom/model.pdf"
    assert one["files"]["shiny"].endswith("model_shiny.pdf") and "pdo" not in one["files"]
    assert one["metrics"]["valley folds kept %"] is None  # NaN is not JSON
    assert one["designer_model"]["title"] == "MUDKIP" and sp["designer_models"][0]["title"] == "MUDKIP"
    assert fetch(base + one["files"]["pdf"])[1] == b"x"
    assert fetch(base + "/api/species/999")[0] == 404


def test_nothing_outside_is_served(served):
    base, _ = served
    for path in ["/files/secret.txt", "/files/out/../secret.txt", "/files/out/%2e%2e/secret.txt",
                 "/files/out/..%2fsecret.txt", "/files/out/..%5csecret.txt", "/files/%2e%2e/outside.txt",
                 "/files/out/batch/%2e%2e/%2e%2e/%2e%2e/outside.txt", "/files/data/catalog.json", "/files/out",
                 "/static/../serve.py", "/static/%2e%2e/serve.py", "/secret.txt", "//secret.txt"]:  # fmt: skip
        status, body, _ = fetch(base + path)
        assert status == 404 and b"not for the page" not in body and b"outside" not in body, path
    assert fetch(base + "/", Host="evil.example")[0] == 403
    request = urllib.request.Request(base + "/files/out/research/job.log", data=b"x", method="POST")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(request, timeout=10)
    assert e.value.code == 501


def test_logs_are_followed(served, root: Path):
    base, _ = served
    logs = json.loads(fetch(base + "/api/logs")[1])["logs"]
    assert [entry["name"] for entry in logs] == ["research/job.log"]
    site = serve.Site(root)
    first = site.log_read("research/job.log", None)
    assert first is not None and first["reset"] and first["text"].endswith("step 2\n")
    with (root / "out" / "research" / "job.log").open("ab") as f:
        f.write(b"step 3\nstep 4 is not finis")
    more = site.log_read("research/job.log", first["offset"])
    assert more is not None and more["text"] == "step 3\n" and not more["reset"]  # the unfinished line waits
    again = site.log_read("research/job.log", 10**6)
    assert again is not None and again["reset"]  # the file was started again
    assert site.log_read("../secret.txt", None) is None
    assert fetch(base + "/api/log?name=../secret.txt")[0] == 404


def test_a_new_net_is_announced(served, root: Path):
    base, server = served
    before = server.watcher.version
    with urllib.request.urlopen(base + "/api/events", timeout=10) as events:
        assert events.headers["Content-Type"].startswith("text/event-stream")
        assert events.readline().strip() == b"event: hello"
        net(root / "out" / "batch" / "008" / "rom", "Pokémon Stadium 2")
        lines = []
        while not lines or lines[-1].strip() != b"event: change":
            lines.append(events.readline())
        told = json.loads(events.readline().split(b":", 1)[1])
    assert told["version"] > before and "008" in told["changed"]
    cover = json.loads(fetch(base + "/api/coverage")[1])
    assert cover["totals"]["stadium"] == 2 and cover["version"] >= told["version"]
