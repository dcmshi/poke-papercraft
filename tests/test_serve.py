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
# a net written the way batch_generate.py does, into the folder it is told: file by file, compare.json
# last. It says 'working' once the first file is there, then waits: so many seconds, or for a file to appear
NET = """
import json, pathlib, sys, time
f = pathlib.Path(sys.argv[1])
(f / 'letter').mkdir(parents=True, exist_ok=True)
(f / 'model.pdf').write_bytes(b'new')
(f / 'letter' / 'new.pdf').write_bytes(b'new')
print('working', flush=True)
wait, end = sys.argv[2], time.time() + 60
if wait.replace('.', '').isdigit():
    time.sleep(float(wait))
else:
    while time.time() < end and not pathlib.Path(wait).exists():
        time.sleep(0.05)
if len(sys.argv) > 3:
    raise SystemExit(int(sys.argv[3]))
names = json.loads((f / 'parts.json').read_text('utf-8')) if (f / 'parts.json').exists() else None
(f / 'compare.json').write_text(json.dumps({'game': 'a test', 'pages': 5, 'read': names, 'metrics': {'pieces': 7},
                                            'joined': {'body parts': ['Body', 'Head', 'Tail']}}), 'utf-8')
print('made the net', flush=True)
"""


def building(job: dict) -> Path:
    """Where a build is told to write its net."""
    return Path(job["out"]) / f"{job['dex']:03d}" / serve.GAMES[job["game"]]


def net_command(job: dict, wait: str = "0", code: int | None = None) -> list[str]:
    """wait: seconds, or a file to wait for; code: end with it before compare.json is written."""
    return [sys.executable, "-c", NET, str(building(job)), wait, *([str(code)] if code is not None else [])]


def fake_commands(job: dict, tools: dict) -> list[list[str]]:
    """In place of batch_generate.py: Squirtle takes a minute, everything else is done at once."""
    return [SLOW if job["dex"] == 7 else net_command(job), QUICK]


def snapshot(folder: Path) -> dict:
    """Every file of a folder: what it holds and when it was written."""
    return {p.relative_to(folder).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(folder.rglob("*")) if p.is_file()}  # fmt: skip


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
    assert done[0]["state"] == "failed"
    if os.name == "nt":  # elsewhere an exit code is one byte and says nothing of the kind
        assert "crashed (Windows exception 0xC000001D)" in done[0]["note"]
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
    out = str(root / "out" / "serve_build" / "1_1")
    stadium, report = found.default_commands(
        {"dex": 7, "game": "stadium", "letter": True, "out": out}, found.tools()
    )
    assert stadium[1:] == ["-I", "-X", "faulthandler", str(Path(serve.__file__).resolve().parent / "batch_generate.py"), "rom", str(root),
                           "--dex", "7", "--rom", str(root / "out" / "roms" / "stadium2.z64"),
                           "--blender", sys.executable, "--out", out, "--letter"]  # fmt: skip
    assert (
        report[-2:] == ["report", str(root)] and "--out" not in report
    )  # the report reads the nets in place
    xd, _ = found.default_commands({"dex": 258, "game": "xd", "letter": False, "out": out}, found.tools())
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


def build(base: str, server, dex: int, game: str = "stadium", letter: bool = False) -> dict:
    """Starts a build from the page and waits for its end."""
    job = post(base + "/api/build", {"dex": dex, "game": game, "letter": letter})[1]["job"]
    return wait_for(lambda: [j for j in server.builder.state()["done"] if j["id"] == job["id"]])[0]


def named_net(root: Path) -> Path:
    """Squirtle's net with parts that can be named, a name typed for one, and a file no build makes."""
    folder = root / "out" / "batch" / "007" / "rom"
    data = json.loads((folder / "compare.json").read_text("utf-8"))
    data["joined"]["body parts"] = ["Body", "Head", "Tail"]
    (folder / "compare.json").write_text(json.dumps(data), "utf-8")
    (folder / "old_only.png").write_bytes(b"x")
    (folder / "parts.json").write_text('{"Head": "Face"}', "utf-8")
    return folder


def test_a_finished_build_takes_the_place_of_the_net(served, root: Path):
    base, server = served
    folder = named_net(root)
    go = root / "go"
    server.builder.commands = lambda job, tools: [net_command(job, str(go)), QUICK]
    before = snapshot(folder)

    def shown() -> dict:
        return json.loads(fetch(base + "/api/species/7")[1])["nets"][0]

    job = post(base + "/api/build", {"dex": 7, "game": "stadium"})[1]["job"]
    assert "out" not in job and "names" not in job  # where it builds is the server's own business
    wait_for(lambda: server.builder.state()["jobs"][0].get("last") == "working")
    (temp,) = (root / "out" / "serve_build").iterdir()
    assert temp.name == f"{os.getpid()}_{job['id']}"
    assert (temp / "007" / "rom" / "model.pdf").read_bytes() == b"new"
    assert json.loads((temp / "007" / "rom" / "parts.json").read_text("utf-8")) == {"Head": "Face"}
    assert snapshot(folder) == before and shown()["pages"] == 4  # the net on the page is the old one, whole
    # names saved while it builds: this build has read its own already
    names = {"Head": "Face", "Tail": "Shell"}
    assert post(base + "/api/parts", {"dex": 7, "game": "stadium", "names": names})[0] == 200
    go.write_bytes(b"")
    done = wait_for(lambda: [j for j in server.builder.state()["done"] if j["id"] == job["id"]])[0]
    assert done["state"] == "done" and "out" not in done and "installed" not in done

    made = json.loads((folder / "compare.json").read_text("utf-8"))
    assert made["pages"] == 5 and made["read"] == {"Head": "Face"}
    assert (folder / "model.pdf").read_bytes() == b"new" and (folder / "letter" / "new.pdf").is_file()
    assert (
        not (folder / "old_only.png").exists() and not (folder / "model_viewer.html").exists()
    )  # one whole build's
    assert json.loads((folder / "parts.json").read_text("utf-8")) == names  # what was typed is kept
    assert json.loads((folder / "parts.built.json").read_text("utf-8")) == {"Head": "Face"}
    now = shown()
    assert now["pages"] == 5 and now["names_waiting"]  # saved mid-build: not on these sheets
    rows = {r["key"]: r for r in now["parts"]["rows"]}
    assert rows["Tail"]["on_model"] == "Tail" and rows["Tail"]["typed"] == "Shell"
    assert rows["Head"]["on_model"] == "Face"
    assert not (root / "out" / "serve_build").exists() and not (root / "out" / "serve_backup").exists()
    log = (root / "out" / "research" / "build_007_stadium.log").read_text("utf-8")
    assert "the new net is in place" in log and "copied" not in log

    # the next build reads them, and nothing waits
    server.builder.commands = lambda job, tools: [net_command(job), QUICK]
    assert build(base, server, 7)["state"] == "done"
    assert json.loads((folder / "compare.json").read_text("utf-8"))["read"] == names
    assert (
        json.loads((folder / "parts.built.json").read_text("utf-8")) == names and not shown()["names_waiting"]
    )
    # the same names saved again after it change nothing; others wait
    assert post(base + "/api/parts", {"dex": 7, "game": "stadium", "names": names})[1]["unchanged"]
    assert not shown()["names_waiting"]
    post(base + "/api/parts", {"dex": 7, "game": "stadium", "names": {"Tail": "Shell"}})
    assert shown()["names_waiting"]
    assert json.loads((folder / "parts.built.json").read_text("utf-8")) == names

    # a first build: the folder appears whole, with no names
    first = root / "out" / "batch" / "008" / "rom"
    assert build(base, server, 8)["state"] == "done"
    assert (first / "compare.json").is_file() and not (first / "parts.json").exists()
    assert json.loads((first / "parts.built.json").read_text("utf-8")) == {}
    assert not json.loads(fetch(base + "/api/species/8")[1])["nets"][0]["names_waiting"]

    # the net is in place before the written report: a report that fails does not take it away again
    server.builder.commands = lambda job, tools: [
        net_command(job),
        [sys.executable, "-c", "raise SystemExit(3)"],
    ]
    (first / "model.pdf").write_bytes(b"older")
    done = build(base, server, 8)
    assert done["state"] == "failed" and "the new net is in place all the same" in done["note"]
    assert (first / "model.pdf").read_bytes() == b"new" and not (root / "out" / "serve_build").exists()


def test_a_build_that_does_not_finish_leaves_the_net_alone(served, root: Path):
    base, server = served
    folder = named_net(root)
    mudkip = root / "out" / "batch" / "258" / "xd"
    first = root / "out" / "batch" / "008" / "rom"
    before, before_mudkip = snapshot(folder), snapshot(mudkip)

    def commands(job: dict, tools: dict) -> list[list[str]]:
        if job["dex"] == 8:  # a first build that fails
            return [net_command(job, "0", 2)]
        if job["dex"] == 258:  # one that ends well and has made nothing
            return [QUICK, QUICK]
        return [net_command(job, "60") if job["letter"] else net_command(job, "0", 3)]

    server.builder.commands = commands
    job = post(base + "/api/build", {"dex": 7, "game": "stadium", "letter": True})[1]["job"]
    wait_for(lambda: server.builder.state()["jobs"][0].get("last") == "working")
    temp = root / "out" / "serve_build" / f"{os.getpid()}_{job['id']}"
    assert (temp / "007" / "rom" / "model.pdf").read_bytes() == b"new" and snapshot(folder) == before
    post(base + "/api/build/cancel", {"id": job["id"]})
    done = wait_for(lambda: [j for j in server.builder.state()["done"] if j["id"] == job["id"]])[0]
    assert done["state"] == "cancelled" and "was not touched" in done["note"]
    assert snapshot(folder) == before and not (root / "out" / "serve_build").exists()
    assert "was not touched" in (root / "out" / "research" / "build_007_stadium.log").read_text("utf-8")

    done = build(base, server, 7)  # it fails with half a net written
    assert done["state"] == "failed" and "code 3" in done["note"] and "was not touched" in done["note"]
    assert snapshot(folder) == before
    done = build(base, server, 8)
    assert done["state"] == "failed" and not first.parent.exists() and "not touched" not in done["note"]
    done = build(base, server, 258, "xd")
    assert done["state"] == "failed" and "without a net" in done["note"] and snapshot(mudkip) == before_mudkip
    assert not (root / "out" / "serve_build").exists() and not (root / "out" / "serve_backup").exists()


def test_a_net_that_cannot_be_renamed_is_copied_over(served, root: Path, monkeypatch):
    base, server = served
    folder = named_net(root)
    server.builder.commands = lambda job, tools: [net_command(job), QUICK]
    monkeypatch.setattr(serve, "SWAP_TRIES", 2)
    rename, copy_over, tried = serve.rename, serve.copy_net_over, []

    def stuck(source: Path, target: Path):
        if Path(source) == folder:  # as Windows answers while the page is being sent a file of it
            tried.append(source)
            raise PermissionError(13, "a file of it is open")
        rename(source, target)

    monkeypatch.setattr(serve, "rename", stuck)
    assert build(base, server, 7)["state"] == "done" and len(tried) == 2  # tried again, then the other way
    log = (root / "out" / "research" / "build_007_stadium.log").read_text("utf-8")
    assert "could not be renamed into place" in log and "the new net is in place (copied)" in log
    assert (folder / "model.pdf").read_bytes() == b"new" and (folder / "letter" / "new.pdf").is_file()
    assert not (folder / "old_only.png").exists() and not (folder / "model_viewer.html").exists()
    assert json.loads((folder / "parts.json").read_text("utf-8")) == {"Head": "Face"}
    assert json.loads((folder / "parts.built.json").read_text("utf-8")) == {"Head": "Face"}
    assert not json.loads(fetch(base + "/api/species/7")[1])["nets"][0]["names_waiting"]
    assert not (root / "out" / "serve_build").exists() and not (root / "out" / "serve_backup").exists()

    # and when the copy goes wrong half way, the net that was there is put back
    def broken(source: Path, target: Path, tries: int = 20):
        if "serve_build" in Path(source).as_posix():
            (Path(target) / "model.pdf").write_bytes(b"half")
            (Path(target) / "extra.png").write_bytes(b"x")
            raise OSError("the disc is full")
        copy_over(source, target, tries)

    monkeypatch.setattr(serve, "copy_net_over", broken)
    (folder / "model.pdf").write_bytes(b"the one before")
    before = snapshot(folder)
    done = build(base, server, 7)
    assert done["state"] == "failed" and "back as it was" in done["note"] and "disc is full" in done["note"]
    assert snapshot(folder) == before
    assert not (root / "out" / "serve_build").exists() and not (root / "out" / "serve_backup").exists()


@pytest.mark.skipif(
    sys.platform != "win32", reason="only Windows refuses to rename a folder with an open file"
)
def test_a_net_with_an_open_file_is_still_replaced(served, root: Path, monkeypatch):
    base, server = served
    folder = named_net(root)
    server.builder.commands = lambda job, tools: [net_command(job), QUICK]
    monkeypatch.setattr(serve, "SWAP_TRIES", 1)
    with (folder / "model.pdf").open("rb"):  # as while the page is being sent it
        assert build(base, server, 7)["state"] == "done"
    assert "(copied)" in (root / "out" / "research" / "build_007_stadium.log").read_text("utf-8")
    assert (folder / "model.pdf").read_bytes() == b"new" and not (folder / "old_only.png").exists()
    assert json.loads((folder / "parts.json").read_text("utf-8")) == {"Head": "Face"}
    assert not (root / "out" / "serve_build").exists() and not (root / "out" / "serve_backup").exists()


def test_folders_of_builds_that_were_cut_off_are_removed(root: Path):
    builds = root / "out" / "serve_build"
    dead = builds / "999999999_3" / "007" / "rom"  # its server is gone
    dead.mkdir(parents=True)
    (dead / "model.pdf").write_bytes(b"half")
    running = builds / f"{os.getpid()}_1" / "008" / "rom"  # its server runs: not touched
    running.mkdir(parents=True)
    (builds / "notes").mkdir()  # not a build's folder: not ours to remove
    # killed between the two renames: the net is inside its build's folder and nothing is in its place
    live = root / "out" / "batch" / "258" / "xd"
    aside = builds / "999999998_2" / "old" / "258" / "xd"
    aside.parent.mkdir(parents=True)
    live.rename(aside)
    (builds / "999999998_2" / "258" / "xd").mkdir(parents=True)
    before = snapshot(root / "out" / "batch" / "007" / "rom")
    other = serve.Builder(serve.Site(root), guess=False, own_pid=os.getpid() + 1)
    assert other.restored == ["out/batch/258/xd"] and (live / "compare.json").is_file()
    assert sorted(p.name for p in builds.iterdir()) == sorted([f"{os.getpid()}_1", "notes"])
    assert snapshot(root / "out" / "batch" / "007" / "rom") == before
    other.close()
    (builds / "notes").rmdir()
    builder = serve.Builder(serve.Site(root), guess=False)  # its own number, from a run before: left over
    assert builder.restored == [] and not builds.exists()
    builder.close()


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
