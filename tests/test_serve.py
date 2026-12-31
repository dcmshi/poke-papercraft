"""scripts/serve.py against a small made-up tree: no archive, ROM or browser."""

import json
import os
import sys
import threading
import time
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
    net(r / "out" / "batch" / "258" / "xd", "Pokémon XD (pkx_mizugorou)", designer=True)
    (r / "out" / "batch" / "258" / "xd" / "model_shiny.pdf").write_bytes(b"x")
    (r / "out" / "batch" / "258" / "xd" / "letter").mkdir()
    (r / "out" / "batch" / "258" / "xd" / "letter" / "model.pdf").write_bytes(b"0123456789")
    (r / "out" / "batch" / "258" / "xd" / "model_unfold.json").write_text(
        json.dumps({"piece_part": ["Body", "Body", "Head", "Part at the middle front"],
                    "goes_here": [{"piece": 0, "part": "Head", "pieces": [2]}]}), "utf-8")  # fmt: skip
    (r / "out" / "batch" / "xd" / "pkx_numacraw").mkdir(parents=True)
    (r / "out" / "batch" / "xd" / "dex.json").write_text(
        json.dumps({"7": "pkx_zenigame.fsys", "258": "pkx_mizugorou.fsys", "259": "pkx_numacraw.fsys"}),
        "utf-8",
    )
    (r / "out" / "batch" / "xd" / "pkx_numacraw" / "model.json").write_text(
        json.dumps({"archive": "pkx_numacraw.fsys", "species": 284, "triangles": 700, "frames": 60}), "utf-8"
    )
    (r / "out" / "batch" / "xd" / "pkx_numacraw" / "idle.webp").write_bytes(b"x")
    (r / "out" / "batch" / "259" / "rom").mkdir(parents=True)
    (r / "out" / "batch" / "259" / "rom" / "compare.json").write_text(
        '{"metrics": {"pie', "utf-8"
    )  # half written
    (r / "out" / "research").mkdir()
    (r / "out" / "research" / "job.log").write_bytes(b"step 1\nstep 2\n")
    (r / "secret.txt").write_text("not for the page", "utf-8")
    (tmp_path / "outside.txt").write_text("outside the repository", "utf-8")
    return r


SLOW = [sys.executable, "-c", "import time; print('working', flush=True); time.sleep(60)"]
QUICK = [sys.executable, "-c", "print('made the net', flush=True)"]


def fake_commands(job: dict, tools: dict) -> list[list[str]]:
    """In place of batch_generate.py: Squirtle takes a minute, everything else is done at once."""
    return [SLOW if job["dex"] == 7 else QUICK, QUICK]


@pytest.fixture
def served(root: Path):
    (root / "rom.z64").write_bytes(b"x")
    (root / "disc.iso").write_bytes(b"x")
    server = serve.make_server(root, port=0, watch_every_s=0.05, rom=root / "rom.z64", disc=root / "disc.iso",
                               blender=sys.executable, commands=fake_commands)  # fmt: skip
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


def post(url: str, body, origin: str | None = "", kind: str = "application/json", **more) -> tuple[int, dict]:
    """A POST as one of the server's own pages sends it, unless told otherwise."""
    base = url[: url.index("/", 8)]
    headers = {"Content-Type": kind, **more}
    if origin is not None:
        headers["Origin"] = origin or base
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        text = e.read()
        return e.code, json.loads(text) if text.startswith(b"{") else {"error": text.decode()}


def wait_for(test, seconds: float = 20.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        found = test()
        if found:
            return found
        time.sleep(0.05)
    raise AssertionError("it did not happen in time")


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
                               "ours": 2, "ours_and_designer": 2, "ours_without_designer": 0, "neither": 2,
                               "stadium_available": 2, "xd_available": 3, "buildable": 2}  # fmt: skip


def test_what_the_xd_disc_holds(root: Path):
    site = serve.Site(root)
    cover = site.coverage()
    by = {s["dex"]: s for s in cover["species"]}
    assert cover["xd_known"] and cover["xd_models"] == []
    assert by[7]["available"] == {"stadium": True, "xd": True, "xd_archive": "pkx_zenigame"}
    assert by[8]["available"] == {"stadium": True, "xd": False, "xd_archive": None}
    assert by[259]["available"] == {"stadium": False, "xd": True, "xd_archive": "pkx_numacraw"}
    assert by[259]["xd_idle"] and not by[258]["xd_idle"] and by[259]["nets"] == {}
    # a model read for its idle only is found by its archive, and belongs to its species
    marshtomp = site.species(259)
    assert marshtomp is not None and marshtomp["xd_model"]["archive"] == "pkx_numacraw"
    assert marshtomp["xd_model"]["idle"] == "/files/out/batch/xd/pkx_numacraw/idle.webp"
    squirtle = site.species(7)
    assert squirtle is not None and squirtle["xd_model"] is None and squirtle["available"]["xd"]

    (root / "out" / "batch" / "xd" / "dex.json").unlink()  # nobody has read the disc yet
    unread = serve.Site(root).coverage()
    assert not unread["xd_known"] and unread["species"][0]["available"]["xd"] is None
    assert [m["archive"] for m in unread["xd_models"]] == ["pkx_numacraw"]  # its species is not known now


def test_both_games_and_letter(root: Path):
    net(root / "out" / "batch" / "007" / "xd", "Pokémon XD (pkx_zenigame)")
    sp = serve.Site(root).species(7)
    assert sp is not None and [n["source"] for n in sp["nets"]] == ["stadium", "xd"]
    assert [n["sub"] for n in sp["nets"]] == ["rom", "xd"] and not sp["nets"][0]["letter"]
    mudkip = serve.Site(root).species(258)
    assert mudkip is not None
    (one,) = mudkip["nets"]
    assert one["letter"] and one["letter_files"] == {"pdf": "/files/out/batch/258/xd/letter/model.pdf"}
    rows = {r["key"]: r for r in one["parts"]["rows"]}
    assert list(rows) == ["Body", "Head", "Part at the middle front"] and one["parts"]["marks"] == 1
    assert rows["Body"]["pieces"] == 2 and rows["Head"]["marks"] == 1 and not one["parts"]["saved"]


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
    assert one["source"] == "xd" and one["files"]["pdf"] == "/files/out/batch/258/xd/model.pdf"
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
    request = urllib.request.Request(base + "/files/out/research/job.log", data=b"x", method="PUT")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(request, timeout=10)
    assert e.value.code == 501
    assert post(base + "/files/out/research/job.log", {})[0] == 404  # nothing is written by naming a file


def test_a_part_of_a_file(served):
    base, _ = served
    url = base + "/files/out/batch/258/xd/letter/model.pdf"  # ten bytes: 0123456789

    def part(asked: str, **more) -> tuple[int, bytes, str | None]:
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"Range": asked, **more}), timeout=10
            ) as r:
                return r.status, r.read(), r.headers.get("Content-Range")
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers.get("Content-Range")

    with urllib.request.urlopen(url, timeout=10) as r:
        assert r.headers["Accept-Ranges"] == "bytes" and r.read() == b"0123456789"
        tag = r.headers["ETag"]
    assert part("bytes=2-5") == (206, b"2345", "bytes 2-5/10")
    assert part("bytes=7-") == (206, b"789", "bytes 7-9/10")
    assert part("bytes=-3") == (206, b"789", "bytes 7-9/10")
    assert part("bytes=4-400") == (206, b"456789", "bytes 4-9/10")
    assert part("bytes=0-0") == (206, b"0", "bytes 0-0/10")
    assert part("bytes=10-") == (416, b"", "bytes */10") and part("bytes=-0")[0] == 416
    for whole in ("bytes=5-2", "bytes=0-1,4-5", "lines=1-2", "bytes=a-b", "bytes=-"):
        assert part(whole) == (200, b"0123456789", None), whole
    assert part("bytes=2-5", **{"If-Range": tag})[0] == 206
    assert part("bytes=2-5", **{"If-Range": '"an-older-file"'}) == (200, b"0123456789", None)
    assert serve.byte_range("bytes=0-", 0) == "none" and serve.byte_range("bytes=-5", 3) == (0, 2)


def test_a_build_is_only_taken_from_this_page(served, root: Path):
    base, server = served
    good = {"dex": 8, "game": "stadium", "letter": False}
    url = base + "/api/build"
    assert post(url, good, origin="http://evil.example")[0] == 403
    assert post(url, good, origin=None)[0] == 403  # not a page at all
    assert post(url, good, origin="null")[0] == 403
    assert post(url, good, **{"Sec-Fetch-Site": "cross-site"})[0] == 403
    assert post(url, good, Host="evil.example", origin="http://evil.example")[0] == 403
    assert post(url, good, kind="text/plain")[0] == 415  # what a form on another site can send
    assert post(url, good, kind="application/x-www-form-urlencoded")[0] == 415
    assert post(url, b"{not json")[0] == 400 and post(url, [8])[0] == 400
    assert post(url, b" " * (serve.POST_MOST + 1))[0] == 413
    for bad in [{"dex": "8", "game": "stadium"}, {"dex": 8.5, "game": "stadium"}, {"dex": True, "game": "stadium"},
                {"dex": 8, "game": "stadium; rm -rf"}, {"dex": 8, "game": ["stadium"]}, {"dex": 8},
                {"dex": 8, "game": "stadium", "letter": "--name x"}, {"dex": 9999, "game": "stadium"},
                {"dex": -1, "game": "xd"}, {"dex": 8, "game": "stadium", "rom": "C:/x"},
                {"dex": 8, "game": "stadium", "blender": "calc.exe"}]:  # fmt: skip
        status, answer = post(url, bad)
        assert status == 400 and answer["error"], bad
    assert post(url, {"dex": 8, "game": "xd"})[0] == 409  # the disc has no Wartortle (dex.json)
    assert post(url, {"dex": 259, "game": "stadium"})[0] == 409  # Stadium 2 ends at 251
    assert post(base + "/api/build/cancel", {"id": 1})[0] == 404
    assert server.builder.state()["jobs"] == [] and not list((root / "out" / "research").glob("build_*"))
    assert fetch(base + "/api/build")[0] == 404  # a GET starts nothing


def test_builds_wait_their_turn_and_can_be_cancelled(served, root: Path):
    base, server = served
    state = json.loads(fetch(base + "/api/builds")[1])
    assert state["ready"]["stadium"]["ok"] and state["ready"]["xd"]["ok"] and state["jobs"] == []

    status, first = post(base + "/api/build", {"dex": 7, "game": "stadium", "letter": True})
    assert (
        status == 200 and first["job"]["log"] == "research/build_007_stadium.log" and first["job"]["letter"]
    )
    assert post(base + "/api/build", {"dex": 7, "game": "stadium"})[0] == 409  # the same one twice
    status, second = post(base + "/api/build", {"dex": 258, "game": "xd"})
    assert status == 200 and second["job"]["name"] == "Mudkip"

    def running():
        jobs = server.builder.state()["jobs"]
        return jobs if jobs and jobs[0]["state"] == "running" and jobs[0].get("last") == "working" else None

    jobs = wait_for(running)
    assert [(j["dex"], j["state"]) for j in jobs] == [(7, "running"), (258, "waiting")]  # one at a time
    assert jobs[0]["step"] == "the net"
    logs = json.loads(fetch(base + "/api/logs")[1])["logs"]
    assert logs[0]["name"] == "research/build_007_stadium.log" and logs[0]["running"]
    child = server.builder.process
    assert child is not None and child.poll() is None

    status, stopped = post(base + "/api/build/cancel", {"id": first["job"]["id"]})
    assert status == 200
    done = wait_for(lambda: [j for j in server.builder.state()["done"] if j["dex"] == 258])
    assert child.poll() is not None  # the process itself is gone
    assert done[0]["state"] == "done"  # and the one that waited ran
    state = json.loads(fetch(base + "/api/builds")[1])
    assert state["jobs"] == [] and {j["dex"]: j["state"] for j in state["done"]} == {
        7: "cancelled",
        258: "done",
    }
    log = (root / "out" / "research" / "build_258_xd.log").read_text("utf-8")
    assert (
        "Mudkip (number 258) from Pokémon XD" in log and log.count("made the net") == 2 and "done in" in log
    )
    assert "cancelled" in (root / "out" / "research" / "build_007_stadium.log").read_text("utf-8")
    assert post(base + "/api/build/cancel", {"id": first["job"]["id"]})[0] == 404  # nothing left to stop


def test_a_waiting_build_can_be_taken_out_and_a_failure_is_told(served, root: Path):
    base, server = served
    server.builder.commands = lambda job, tools: (
        [SLOW] if job["dex"] == 7 else [[sys.executable, "-c", "raise SystemExit(3)"]]
    )
    slow = post(base + "/api/build", {"dex": 7, "game": "xd"})[1]["job"]
    waiting = post(base + "/api/build", {"dex": 8, "game": "stadium"})[1]["job"]
    fails = post(base + "/api/build", {"dex": 258, "game": "xd"})[1]["job"]
    assert post(base + "/api/build/cancel", {"id": waiting["id"]})[1]["job"]["state"] == "cancelled"
    assert [j["dex"] for j in server.builder.state()["jobs"]] == [7, 258]
    wait_for(lambda: server.builder.process)
    post(base + "/api/build/cancel", {"id": slow["id"]})
    done = wait_for(lambda: [j for j in server.builder.state()["done"] if j["id"] == fails["id"]])
    assert done[0]["state"] == "failed" and "code 3" in done[0]["note"]
    server.builder.commands = lambda job, tools: [[sys.executable, "-c", "raise SystemExit(0xC000001D)"]]
    crashed = post(base + "/api/build", {"dex": 258, "game": "xd"})[1]["job"]
    done = wait_for(lambda: [j for j in server.builder.state()["done"] if j["id"] == crashed["id"]])
    assert done[0]["state"] == "failed" and "crashed (Windows exception 0xC000001D)" in done[0]["note"]
    assert not (root / "out" / "research" / "build_008_stadium.log").exists()  # it never started


def test_no_build_without_the_game_and_blender(root: Path):
    builder = serve.Builder(serve.Site(root), guess=False)
    ready = builder.ready()
    assert (
        not ready["stadium"]["ok"]
        and "--rom" in ready["stadium"]["why"]
        and "--blender" in ready["stadium"]["why"]
    )
    assert not ready["xd"]["ok"] and "--disc" in ready["xd"]["why"]
    with pytest.raises(serve.Refused) as e:
        builder.start(7, "stadium")
    assert e.value.status == 409 and "--blender" in e.value.why
    builder.close()

    (root / "out" / "roms" / "xd").mkdir(parents=True)
    (root / "out" / "roms" / "stadium2.z64").write_bytes(b"x")
    (root / "out" / "roms" / "xd" / "xd.ciso").write_bytes(b"x")
    found = serve.Builder(serve.Site(root), blender=sys.executable)  # the images where the README keeps them
    assert found.ready()["stadium"]["ok"] and found.ready()["xd"]["ok"]
    stadium, report = found.default_commands({"dex": 7, "game": "stadium", "letter": True}, found.tools())
    assert stadium[1:] == ["-I", "-X", "faulthandler", str(Path(serve.__file__).resolve().parent / "batch_generate.py"), "rom", str(root),
                           "--dex", "7", "--rom", str(root / "out" / "roms" / "stadium2.z64"),
                           "--blender", sys.executable, "--letter"]  # fmt: skip
    assert report[-2:] == ["report", str(root)]
    xd, _ = found.default_commands({"dex": 258, "game": "xd", "letter": False}, found.tools())
    assert "--disc" in xd and "--rom" not in xd and "--letter" not in xd
    found.close()
    missing = serve.Builder(serve.Site(root), blender="no-such-blender-anywhere")
    assert not missing.ready()["stadium"]["ok"] and "was not found" in missing.ready()["stadium"]["why"]
    missing.close()


def test_part_names_are_saved_beside_the_net(served, root: Path):
    base, _ = served
    url = base + "/api/parts"
    target = root / "out" / "batch" / "258" / "xd" / "parts.json"
    names = {"Part at the middle front": "  Gills ", "Head": "", "Body": "Body", "2": "Fin (left)"}
    status, answer = post(url, {"dex": 258, "game": "xd", "names": names})
    assert status == 200 and answer["file"] == "out/batch/258/xd/parts.json"
    assert json.loads(target.read_text("utf-8")) == {"Part at the middle front": "Gills", "2": "Fin (left)"}
    assert [p.name for p in target.parent.glob("parts.json*")] == ["parts.json"]  # nothing left beside it
    (one,) = json.loads(fetch(base + "/api/species/258")[1])["nets"]
    rows = {r["key"]: r for r in one["parts"]["rows"]}
    assert rows["Part at the middle front"]["typed"] == "Gills" and rows["2"]["typed"] == "Fin (left)"
    assert one["parts"]["saved"]

    for bad in [{"Head": "../../evil"}, {"Head": "a" * 41}, {"Head": "<b>x</b>"}, {"Head": "x\ny"}, {"Head": 5},
                {"../x": "Tail"}, {"": "Tail"}, {"Head": "Tail", "head": "Fin"}, {"Head": ["Tail"]}, {"Head": "-rf"}]:  # fmt: skip
        status, answer = post(url, {"dex": 258, "game": "xd", "names": bad})
        assert status == 400 and answer["error"], bad
    assert post(url, {"dex": 258, "game": "xd", "names": ["Head"]})[0] == 400
    assert post(url, {"dex": 258, "game": "xd", "names": {str(i): "Tail" for i in range(81)}})[0] == 400
    assert json.loads(target.read_text("utf-8")) == {"Part at the middle front": "Gills", "2": "Fin (left)"}

    # only into the folder of a net that exists, and only that file
    assert post(url, {"dex": 258, "game": "stadium", "names": {}})[0] == 404  # no Stadium 2 net of Mudkip
    assert post(url, {"dex": 8, "game": "stadium", "names": {}})[0] == 404
    for dex, game in [("258", "xd"), (258, "../xd"), (258, "letter"), (258.0, "xd"), (None, "xd"), (0, "xd")]:
        assert post(url, {"dex": dex, "game": game, "names": {}})[0] == 400, (dex, game)
    assert post(url, {"dex": 258, "game": "xd", "names": {}}, origin="http://evil.example")[0] == 403
    assert post(url, {"dex": 258, "game": "xd", "names": {}}, kind="text/plain")[0] == 415
    assert (
        not (root / "out" / "batch" / "258" / "rom").exists()
        and not (root / "out" / "batch" / "008").exists()
    )
    assert (
        post(url, {"dex": 258, "game": "xd", "names": {}})[0] == 200
        and json.loads(target.read_text("utf-8")) == {}
    )


def test_names_wait_for_a_build_only_when_they_differ(served, root: Path):
    base, _ = served
    url = base + "/api/parts"
    folder = root / "out" / "batch" / "007" / "rom"
    data = json.loads((folder / "compare.json").read_text("utf-8"))
    data["joined"]["body parts"] = ["Body", "Head", "Tail"]
    (folder / "compare.json").write_text(json.dumps(data), "utf-8")

    def waiting() -> bool:
        return json.loads(fetch(base + "/api/species/7")[1])["nets"][0]["names_waiting"]

    # saving what is there already (nothing) writes nothing and nothing waits
    status, answer = post(url, {"dex": 7, "game": "stadium", "names": {"Head": "", "Tail": "Tail"}})
    assert status == 200 and answer["unchanged"] and not (folder / "parts.json").exists() and not waiting()

    status, answer = post(url, {"dex": 7, "game": "stadium", "names": {"Tail": "Shell"}})
    assert status == 200 and not answer["unchanged"] and waiting()
    assert json.loads((folder / "parts.built.json").read_text("utf-8")) == {}  # what the net was made with
    at = (folder / "parts.json").stat().st_mtime_ns
    assert post(url, {"dex": 7, "game": "stadium", "names": {"Tail": "Shell"}})[1]["unchanged"]
    assert (folder / "parts.json").stat().st_mtime_ns == at and waiting()
    rows = {r["key"]: r for r in json.loads(fetch(base + "/api/species/7")[1])["nets"][0]["parts"]["rows"]}
    assert rows["Tail"]["typed"] == "Shell" and rows["Tail"]["on_model"] == "Tail"

    # typed back to what the net was made with: newer than the net, and still nothing waits
    assert post(url, {"dex": 7, "game": "stadium", "names": {}})[0] == 200 and not waiting()
    post(url, {"dex": 7, "game": "stadium", "names": {"tail": "Shell"}})
    assert waiting()
    # a build with those names: they are on the sheets
    (folder / "model_unfold.json").write_text(json.dumps({"piece_part": ["Body", "Shell", "Head"]}), "utf-8")
    later = time.time() + 5
    (folder / "compare.json").write_text(json.dumps(data), "utf-8")
    os.utime(folder / "compare.json", (later, later))
    assert not waiting()
    rows = {r["key"]: r for r in json.loads(fetch(base + "/api/species/7")[1])["nets"][0]["parts"]["rows"]}
    assert rows["Tail"]["on_model"] == "Shell" and rows["Tail"]["pieces"] == 1
    # names saved by hand after the net was made, with no record of what it was made with: they wait
    (folder / "parts.built.json").unlink()
    os.utime(folder / "parts.json", (later + 5, later + 5))
    assert waiting()


def test_a_key_that_is_no_part_is_refused_when_saved(served, root: Path):
    base, _ = served
    url = base + "/api/parts"
    folder = root / "out" / "batch" / "007" / "rom"
    data = json.loads((folder / "compare.json").read_text("utf-8"))
    data["joined"]["body parts"] = ["Body", "Head", "Left arm"]
    (folder / "compare.json").write_text(json.dumps(data), "utf-8")
    status, answer = post(url, {"dex": 7, "game": "stadium", "names": {"Head": "Face", "Wing": "Fin"}})
    assert status == 400 and "'Wing'" in answer["error"] and "Body, Head, Left arm" in answer["error"]
    assert post(url, {"dex": 7, "game": "stadium", "names": {"3": "Fin"}})[0] == 400  # numbers 0 to 2
    assert not (folder / "parts.json").exists()  # nothing of a refused set is written
    assert (
        post(url, {"dex": 7, "game": "stadium", "names": {"Wing": ""}})[0] == 200
    )  # an empty one is dropped
    status, answer = post(url, {"dex": 7, "game": "stadium", "names": {"head": "Face", "2": "Fin"}})
    assert status == 200 and answer["saved"] == {"head": "Face", "2": "Fin"}
    # the reader's own list of parts, where the net has it, says which numbers there are
    data["joined"]["part names"] = ["Body", "Head", "Left arm", "Right arm", "Head"]
    (folder / "compare.json").write_text(json.dumps(data), "utf-8")
    assert post(url, {"dex": 7, "game": "stadium", "names": {"4": "Crest", "Right arm": "Fin"}})[0] == 200
    assert post(url, {"dex": 7, "game": "stadium", "names": {"5": "Crest"}})[0] == 400


SCRIBBLE = (
    "import sys, time, pathlib; f = pathlib.Path(sys.argv[1]); (f / 'letter').mkdir(exist_ok=True); "
    "(f / 'model.pdf').write_bytes(b'half'); (f / 'model_viewer.html').unlink(); "
    "(f / 'letter' / 'new.pdf').write_bytes(b'new'); print('working', flush=True); time.sleep(float(sys.argv[2]))"
)


def test_a_build_that_does_not_finish_leaves_the_net_as_it_was(served, root: Path):
    base, server = served
    folder = root / "out" / "batch" / "007" / "rom"
    first = root / "out" / "batch" / "008" / "rom"
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}

    def commands(job: dict, tools: dict) -> list[list[str]]:
        if job["dex"] == 8:  # a first build that fails
            return [[sys.executable, "-c", "import sys, pathlib; f = pathlib.Path(sys.argv[1]); "
                     "f.mkdir(parents=True); (f / 'sheet.png').write_bytes(b'x'); raise SystemExit(2)", str(first)]]  # fmt: skip
        return [[sys.executable, "-c", SCRIBBLE, str(folder), "60" if job["letter"] else "0"]]

    server.builder.commands = commands
    job = post(base + "/api/build", {"dex": 7, "game": "stadium", "letter": True})[1]["job"]
    wait_for(lambda: server.builder.state()["jobs"][0].get("last") == "working")
    assert (folder / "model.pdf").read_bytes() == b"half" and not (folder / "model_viewer.html").exists()
    backup = root / "out" / "serve_backup" / "007_rom"
    assert (backup / "owner").read_text("utf-8") == str(os.getpid())
    (folder / "parts.json").write_text('{"Head": "Face"}', "utf-8")  # names typed while it builds are kept
    post(base + "/api/build/cancel", {"id": job["id"]})
    done = wait_for(lambda: [j for j in server.builder.state()["done"] if j["id"] == job["id"]])
    assert done[0]["state"] == "cancelled" and "back as it was" in done[0]["note"]
    after = {
        p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir() if p.name != "parts.json"
    }
    assert after == before and not backup.exists()
    assert json.loads((folder / "parts.json").read_text("utf-8")) == {"Head": "Face"}
    assert "back as it was" in (root / "out" / "research" / "build_007_stadium.log").read_text("utf-8")

    # a build that finishes keeps what it wrote, and a first build that fails leaves no folder
    job = post(base + "/api/build", {"dex": 7, "game": "stadium"})[1]["job"]
    fails = post(base + "/api/build", {"dex": 8, "game": "stadium"})[1]["job"]
    done = wait_for(lambda: [j for j in server.builder.state()["done"] if j["id"] == fails["id"]])
    assert done[0]["state"] == "failed" and not first.exists()
    assert (folder / "model.pdf").read_bytes() == b"half" and (folder / "letter" / "new.pdf").exists()
    assert not backup.exists()


def test_a_net_cut_off_by_a_killed_server_is_put_back(root: Path):
    folder = root / "out" / "batch" / "007" / "rom"
    backup = root / "out" / "serve_backup" / "007_rom"
    serve.keep_net(folder, backup)
    (folder / "model.pdf").write_bytes(b"half")
    (folder / "extra.png").write_bytes(b"x")
    other = root / "out" / "serve_backup" / "258_xd"
    serve.keep_net(root / "out" / "batch" / "258" / "xd", other)
    (other / "owner").unlink()  # a copy that was never finished
    (backup / "owner").write_text(str(os.getpid()), "utf-8")  # a server that is running: not touched
    held = serve.Builder(serve.Site(root), guess=False, own_pid=os.getpid() + 1)
    assert held.restored == [] and (folder / "model.pdf").read_bytes() == b"half" and not other.exists()
    held.close()
    (backup / "owner").write_text("999999999", "utf-8")  # no such process any more
    builder = serve.Builder(serve.Site(root), guess=False)
    assert builder.restored == ["out/batch/007/rom"]
    assert (folder / "model.pdf").read_bytes() == b"x" and not (folder / "extra.png").exists()
    assert not backup.exists() and serve.alive(os.getpid()) and not serve.alive(999999999)
    builder.close()


def test_the_viewer_knows_the_parts():
    import numpy as np

    import viewer

    class Mesh:
        part: np.ndarray | None = np.array([0, 2, 2, 1])
        part_names = ["Body", "Tail", "Head", "Unused"]

    centres = np.array([[0.0, 0, 0], [1, 0, 0], [3, 0, 0], [0, 5, 0]])
    face, parts = viewer.part_data(Mesh(), centres, np.array([1.0, 1, 3, 2]))
    assert face == [0, 2, 2, 1] and [p["name"] for p in parts] == ["Body", "Tail", "Head"]
    assert parts[2]["p"] == [2.5, 0, 0]  # the middle by area
    Mesh.part_names = ["Body", "Tail", "Body"]  # two parts given one name are one
    face, parts = viewer.part_data(Mesh(), centres, np.ones(4))
    assert face == [0, 0, 0, 1] and [p["name"] for p in parts] == ["Body", "Tail"]
    Mesh.part = None
    assert viewer.part_data(Mesh(), centres, np.ones(4)) == ([], [])
    assert "papercraft-page" in viewer.PAGE and "__DATA__" in viewer.PAGE


def test_plain_names():
    assert serve.plain_name(" Left  front leg ") == "Left front leg" and serve.plain_name("Queue d'été (2)")
    for bad in [
        "",
        " ",
        "a/b",
        "a\\b",
        "..",
        "x" * 41,
        "a:b",
        "a\0",
        "$(x)",
        "`x`",
        "a;b",
        "-x",
        " (x)",
        None,
        3,
    ]:
        assert serve.plain_name(bad) is None, bad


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
