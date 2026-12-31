import struct
import zlib

import pytest

import archive
import pdo


def test_gen_of():
    assert [archive.gen_of(d) for d in (1, 151, 152, 251, 649, 650, 906, 1025)] == [1, 1, 2, 2, 5, 6, 9, 9]
    assert archive.gen_of(1026) is None


def test_norm():
    assert archive.norm("Farfetch’d") == "farfetchd"
    assert archive.norm("Mr. Mime") == "mr mime"
    assert archive.norm("Ho-Oh") == "ho oh"
    assert archive.norm("Flabébé") == "flabebe"
    assert archive.norm("Type: Null") == "type null"


def test_post_key_ignores_host():
    a = archive.post_key("http://www.paperpokes.blogspot.com/2009/03/marill.html")
    b = archive.post_key("http://www.pokemonpapercraft.net/2009/03/Marill.html")
    assert a == b == "/2009/03/marill.html"


def test_local_pack_path():
    f = archive.local_pack_path
    assert f("http://www.paperpokes.ca/DLPacks/Dusknoir%20A4%20AS7.rar") == "DLPacks/Dusknoir A4 AS7.rar"
    assert f("http://paperpokes.ca/DLPacks/Liepard_A4.zip") == "DLPacks/Liepard_A4.zip"
    assert f("http://example.org/a/b.zip") == "_other/example.org/a/b.zip"


def _s(text: str) -> bytes:
    raw = text.encode() + b"\0"
    return struct.pack("<I", len(raw)) + raw


def _tiny_pdo() -> bytes:
    """A version-4 file: one object with two triangles sharing a folded edge, one textured material."""
    u32 = lambda *v: struct.pack(f"<{len(v)}I", *v)  # noqa: E731
    f64 = lambda *v: struct.pack(f"<{len(v)}d", *v)  # noqa: E731
    b = b"version 3\n" + u32(4, 0, 0) + _s("en") + _s("1252") + u32(0) + _s("")
    b += f64(10.0) + f64(0, 0, 0)
    b += u32(1) + _s("obj") + b"\x01"
    verts = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
    b += u32(len(verts)) + b"".join(f64(*v) for v in verts)
    b += u32(2)
    for tri in ((0, 1, 2), (1, 3, 2)):
        b += u32(0, 0) + f64(0, 0, 1) + f64(0) + u32(3)
        for iv in tri:
            b += u32(iv) + f64(0, 0) + f64(0, 0) + b"\x00" + f64(0, 0, 0) + bytes(24)
    edges = [(0, 1, 1, 2, 1), (0, 0xFFFFFFFF, 0, 1, 0)]
    b += u32(len(edges))
    for f1, f2, v1, v2, conn in edges:
        b += u32(f1, f2, v1, v2) + struct.pack("<H", conn) + u32(0)
    tex = zlib.compress(bytes(3))
    b += u32(1) + _s("mat") + bytes(80) + b"\x01" + u32(1, 1, len(tex)) + tex
    b += b"\x01" + f64(1.0) + b"\x00" + f64(0, 0, 1, 1)
    b += u32(1) + u32(0) + f64(0, 0, 1, 1) + u32(1) + b"\x00" + u32(1) + b"\x00" + u32(0, 1) + b"\x00"
    b += u32(0, 0, 0)
    b += bytes(5) + u32(0) + b"\x00" + bytes(16) + u32(9, 0, 10, 10)
    return b + f64(*[0] * 12) + b"\x00" + f64(1) + u32(9999)


def test_pdo_parse():
    model = pdo.parse(_tiny_pdo())
    s = pdo.stats(model)
    assert (s["vertices"], s["triangles"], s["parts"]) == (4, 2, 1)
    assert (s["fold_edges"], s["cut_edges"], s["boundary_edges"]) == (1, 0, 1)
    assert s["page_size"] == (215.9, 279.4)
    assert model["materials"][0]["texture"]["rgb"] == bytes(3)
    assert pdo.to_obj(model).count("\nf ") == 2


def test_pdo_rejects_other_files():
    with pytest.raises(pdo.PdoError):
        pdo.parse(b"PK\x03\x04 not a pdo file")
    with pytest.raises(pdo.PdoError):
        pdo.parse(_tiny_pdo()[:200])


def _cube():
    import numpy as np

    import unfold as uf

    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * 40
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    m = len(faces)
    return uf.Mesh(v, np.array(faces), np.zeros((m, 3, 2)), np.zeros(m, int), [None], [(200, 200, 200)])


def test_unfolded_cube_folds_back_up():
    import assemble
    import unfold as uf

    mesh = _cube()
    pos, island, folded, edges = uf.unfold(mesh, (190, 277), 40, False, weights=uf.HAND_WEIGHTS)
    assert len(edges) == 18 and all(e.consistent and e.convex for e in edges)
    flaps = uf.make_flaps(mesh, pos, island, folded, edges, 5.0)
    net = uf.net_dict(mesh, pos, island, folded, edges, flaps)
    sim = assemble.simulate(net)
    assert sim["closure gap max mm"] < 1e-2
    assert sim["distance from intended model mm (rms)"] < 1e-2
    assert sim["edges checked for closure"] == 18 - (12 - 1)  # 11 edges place the 12 triangles


def test_simulation_catches_a_net_that_cannot_close():
    import assemble
    import unfold as uf

    mesh = _cube()
    pos, island, folded, edges = uf.unfold(mesh, (190, 277), 40, False, weights=uf.HAND_WEIGHTS)
    net = uf.net_dict(mesh, pos, island, folded, edges)
    for e in net["edges"]:  # every fold drawn at the wrong angle
        if e["folded"] and e["angle_deg"] > 45:
            e["angle_deg"] = 60.0
    sim = assemble.simulate(net)
    assert sim["closure gap max mm"] > 5
    assert any("does not close" in w for w in assemble.warnings(sim))


def test_instructions_cover_every_piece_and_every_cut(tmp_path):
    import instructions
    import unfold as uf

    mesh = _cube()
    stats = uf.run(mesh, tmp_path, "cube", (210.0, 297.0), 10.0, 4, 5.0, 60, False, tri_per_piece=4.0,
                   weights=uf.HAND_WEIGHTS)  # fmt: skip
    assert stats["pieces"] >= 2  # 4 triangles a piece, or 8 where a scrap joined one
    net = __import__("json").loads((tmp_path / "cube_unfold.json").read_text("utf-8"))
    rows = instructions.build_steps(net)
    assert [r["step"] for r in rows] == list(range(1, stats["pieces"] + 1))
    assert sorted(r["piece"] for r in rows) == list(range(stats["pieces"]))
    assert not rows[0]["glue_to"]
    for r in rows[1:]:  # a closed model: every later piece glues to something already built
        assert r["glue_to"] and all(q < r["step"] for q in r["glue_to"])
    glued = [i for r in rows for ids in r["glue_to"].values() for i in ids] + [
        i for r in rows for i in r["self_glue"]
    ]
    assert sorted(glued) == list(range(1, stats["cut_edges"] + 1))  # each cut is glued in exactly one step
    text = (tmp_path / "cube_instructions.txt").read_text("utf-8")
    assert "Start here." in text and f"Piece {stats['pieces']} (page" in text
    assert (tmp_path / "cube_guide.png").stat().st_size > 1000


def test_angle_scale_turns_the_fold_angle_down_in_the_ranking():
    import numpy as np

    import unfold as uf

    mesh = _cube()
    n = len(uf.FEATURES)
    model = {"mean": [0.0] * n, "std": [1.0] * n, "coef": [5.0] + [0.0] * 3 + [1.0] + [0.0] * (n - 5)}
    cut = {}
    for scale in (1.0, 0.0):
        _, _, folded, edges = uf.unfold(mesh, (190, 277), 40, False, tri_per_piece=6.0, seam_model=model,
                                        angle_scale=scale)  # fmt: skip
        flat = [e for e in edges if e.angle < 0.1]
        assert len(flat) == 6  # the diagonals of the six square sides
        cut[scale] = np.mean([e.key not in folded for e in flat])
    assert cut[1.0] == 0.0  # ranked by angle: every diagonal is folded, all cuts are on corners
    assert cut[0.0] > 0.0  # ranked by length alone: the long diagonals are cut first


def test_tree_scores_walk_each_tree_to_a_leaf():
    import numpy as np

    import unfold as uf

    trees = {  # tree 1: x0 <= 0.5 ? 1 : (x1 <= 2 ? 10 : 20); tree 2: a single leaf worth 0.25
        "baseline": 100.0,
        "feature": [[0, 0, 1, 0, 0], [0]],
        "threshold": [[0.5, 0.0, 2.0, 0.0, 0.0], [0.0]],
        "left": [[1, -1, 3, -1, -1], [-1]],
        "right": [[2, -1, 4, -1, -1], [-1]],
        "value": [[0.0, 1.0, 0.0, 10.0, 20.0], [0.25]],
    }
    x = np.array([[0.5, 9.0], [0.6, 2.0], [0.6, 2.1]])
    assert uf.tree_scores(trees, x).tolist() == [101.25, 110.25, 120.25]
    n = len(uf.FEATURES)
    model = {"mean": [0.0] * n, "std": [1.0] * n, "coef": [2.0] + [0.0] * (n - 1)}
    feats = np.zeros((1, n))
    feats[0, 0] = 3.0
    assert uf.seam_scores(model, feats, 1.0)[0] == 6.0
    assert uf.seam_scores(model, feats, 0.5)[0] == 3.0  # half of the fold-angle term taken off
    assert uf.seam_scores(model | {"trees": trees}, feats, 0.5)[0] == 110.25 - 3.0


def test_every_cut_gets_a_tab_or_a_loose_strip(tmp_path):
    import json

    import unfold as uf

    mesh = _cube()
    stats = uf.run(mesh, tmp_path, "cube", (210.0, 297.0), 10.0, 4, 5.0, 60, False, tri_per_piece=4.0,
                   weights=uf.HAND_WEIGHTS)  # fmt: skip
    net = json.loads((tmp_path / "cube_unfold.json").read_text("utf-8"))
    cuts = [e for e in net["edges"] if not e["folded"]]
    assert all(e["tab"] in (1, 2) for e in cuts)
    assert stats["tabs"] + stats["loose_tabs"] == stats["cut_edges"] == len(cuts)
    assert "webgl" in (tmp_path / "cube_viewer.html").read_text("utf-8")


def test_a_cut_with_no_room_gets_a_strip_as_long_as_its_edge():
    import numpy as np

    import unfold as uf

    pos = np.array([[[0.0, 0.0], [20.0, 0.0], [0.0, 10.0]]])
    flaps = [{"id": 7, "face": 0, "k": 0, "poly": None, "mate": (0, 1)},
             {"id": 8, "face": 0, "k": 1, "poly": np.zeros((4, 2)), "mate": (0, 0)}]  # fmt: skip
    strips = uf.loose_strips(pos, flaps, 5.0)
    assert list(strips) == [-7]
    assert np.ptp(strips[-7], axis=0).tolist() == [20.0, 8.0]


def test_yay0_literals_and_back_references():
    import stadium

    # "abcabcabc": three literals, then one link copying 6 bytes from 3 back (count 6 -> nibble 4)
    mask = struct.pack(">I", 0b1110 << 28)
    links = struct.pack(">H", (4 << 12) | 2)
    data = b"Yay0" + struct.pack(">III", 9, 20, 22) + mask + links + b"abc"
    assert stadium.yay0(data) == b"abcabcabc"
    with pytest.raises(ValueError):
        stadium.yay0(b"nope" + bytes(16))


def test_rom_byte_orders_normalise_to_big_endian():
    import stadium

    z64 = b"\x80\x37\x12\x40" + bytes(range(8))
    v64 = bytes(b for pair in zip(z64[1::2], z64[0::2], strict=True) for b in pair)
    n64 = b"".join(z64[i : i + 4][::-1] for i in range(0, len(z64), 4))
    assert stadium.to_z64(z64) == stadium.to_z64(v64) == stadium.to_z64(n64) == z64
    with pytest.raises(ValueError):
        stadium.to_z64(b"not a rom image!")


def _box(lo, hi):
    """A closed box as (vertices, triangles wound outward)."""
    import numpy as np

    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return v, [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]


def _mesh(verts, faces):
    import numpy as np

    import unfold as uf

    n = len(faces)
    return uf.Mesh(
        np.array(verts, float),
        np.array(faces),
        np.zeros((n, 3, 2)),
        np.zeros(n, int),
        [None],
        [(200, 200, 200)],
    )


def test_a_box_inside_a_box_cannot_be_seen():
    import numpy as np

    import join_parts as jp

    v1, f1 = _box((0, 0, 0), (4, 4, 4))
    v2, f2 = _box((1, 1, 1), (2, 2, 2))
    mesh = _mesh(np.vstack([v1, v2]), f1 + [tuple(i + 8 for i in t) for t in f2])
    seen = jp.visible(mesh)
    assert seen[:12].all() and not seen[12:].any()


def test_hold_edges_widens_the_picture_and_leaves_it_unstretched():
    import numpy as np
    from PIL import Image

    import stadium

    tex = Image.fromarray(np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3))
    uv = np.array([[[-1.0, 0.0], [2.0, 0.0], [0.5, 1.0]]])
    wide, out = stadium.hold_edges(tex, uv, (True, False))
    assert wide.size == (12, 4)  # one picture's width added each side, nothing added down
    assert np.allclose(out[0, :, 0], [0.5 / 12, 1 - 0.5 / 12, 0.5])  # the middle is still the middle
    assert np.array_equal(
        np.asarray(wide)[:, :4], np.repeat(np.asarray(tex)[:, :1], 4, 1)
    )  # edge colour held


def test_a_hole_is_filled_and_a_sliver_is_given_to_its_neighbour():
    import join_parts as jp

    v, f = _box((0, 0, 0), (1, 1, 1))
    holed, n = jp.fill_holes(_mesh(v, f[2:]))  # one square face missing
    assert n == 1 and jp.open_edges(holed.faces) == (0, 0) and len(holed.faces) == 12
    # a triangle with all three corners in a line, beside a real one that shares its long edge
    flat = _mesh([[0, 0, 0], [2, 0, 0], [1, 0, 0], [1, 1, 0]], [(0, 1, 2), (1, 0, 3)])
    mended = jp.mend_slivers(flat, 1e-6)
    assert len(mended.faces) == 2 and all(2 in face for face in mended.faces.tolist())


def test_pieces_cut_from_one_triangle_stay_in_one_piece():
    import numpy as np

    import unfold as uf

    v, f = _box((0, 0, 0), (30, 30, 30))
    mesh = _mesh(v, f)
    mesh.source = np.arange(12) // 2  # each square face was one triangle, say
    _, island, folded, _ = uf.unfold(mesh, (180, 260), 40, False)
    assert all(island[2 * k] == island[2 * k + 1] for k in range(6))


def test_packed_bit_stream_values_are_signed():
    import stadium

    data = bytes([0x7F, 0xF8, 0x00, 0x0F, 0xF0])  # 12-bit values: 0x7FF, 0x800, 0x0FF
    assert [stadium._bits(data, 0, i, 12) for i in range(3)] == [2047, -2048, 255]
    assert stadium._bits(data, 1, 0, 16) == -2048  # 0xF800 from byte 1


def _clip(flags: int, rows: list[tuple], scale=b"", rot=b"", trans=b"", frames: int = 4) -> bytes:
    """A clip file: tracks, then the channel table, then the header the first word points at."""
    body = bytearray(4)
    at = {}
    for name, data in (("scale", scale), ("rot", rot), ("trans", trans)):
        at[name] = len(body)
        body += data + bytes(-len(data) % 4)
    table = len(body)
    for ns, nr, nt, interp, os_, or_, ot in rows:
        body += struct.pack(">BBBBHHH", ns, nr, nt, interp, os_, or_, ot)
    body += bytes(-len(body) % 4)
    head = len(body)
    body += struct.pack(
        ">hhhhHHIIII", flags, 0, 0, 0, len(rows), frames, table, at["scale"], at["rot"], at["trans"]
    )
    struct.pack_into(">I", body, 0, head)
    return bytes(body)


def test_clip_gives_a_value_per_frame_and_holds_the_last():
    import stadium

    # one joint; x: a 12-bit translation per frame, a constant turn, scale 1; y and z: constants
    trans = bytes([0x00, 0x10, 0x02, 0x00, 0x30])  # 1, 2, 3
    rows = [(1, 1, 3, 0, 1000, 0x400, 0), (1, 1, 1, 0, 2000, 0, 0xFFF), (1, 1, 1, 0, 500, 0, 5)]
    clip = stadium.Clip(_clip(0, rows, trans=trans))
    t, r, s = clip.sample(0, 1)
    assert t == [2, -1, 5] and r == [0x4000, 0, 0] and s == [1.0, 2.0, 0.5]
    assert clip.sample(0, 99)[0][0] == 3  # past the end: the last frame
    assert clip.sample(1, 0) == (None, None, None)  # a channel the clip does not have


def test_keyframed_clip_passes_through_its_keys():
    import stadium

    keys = struct.pack(">hhhhhh", 0, 100, 0, 30, 400, 0)  # (time, value, tangent) twice
    rows = [(1, 1, 2, 0, 100, 0, 0), (1, 1, 1, 0, 100, 0, 0), (1, 1, 1, 0, 100, 0, 0)]
    clip = stadium.Clip(_clip(8, rows, trans=keys, frames=31))
    assert clip.sample(0, 0)[0][0] == 100 and clip.sample(0, 30)[0][0] == 400
    assert clip.sample(0, 15)[0][0] == pytest.approx(250)  # halfway, flat tangents


def test_flame_card_is_two_sided_and_follows_the_outline():
    import numpy as np

    import stadium

    ia = np.zeros((64, 32, 4), np.uint8)
    ia[8:56, 12:20] = 255  # a column of flame in the middle
    img, verts, tri, uv = stadium.flame_card(ia)
    assert img.size == (32, 64) and len(tri) == 32 and uv.shape == (32, 3, 2) and len(verts) == 18
    assert verts[:, 0].min() > -25 and verts[:, 0].max() < 25  # narrower than the 100-wide card
    normal = np.cross(verts[tri[:, 1]] - verts[tri[:, 0]], verts[tri[:, 2]] - verts[tri[:, 0]])[:, 2]
    assert (normal[:16] > 0).all() and (normal[16:] < 0).all()  # one side faces each way


def test_a_paper_thin_sheet_gets_a_back_of_its_own():
    import numpy as np

    import join_parts as jp

    # a square drawn from both sides on the same four corners
    front = [(0, 1, 2), (0, 2, 3)]
    mesh = _mesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], front + [t[::-1] for t in front])
    thick = jp.thicken(mesh, 0.1)
    assert (
        len(thick.verts) == 8 and len(thick.faces) == 12 and jp.open_edges(thick.faces) == (0, 0)
    )  # a closed pocket
    assert np.allclose(sorted(set(thick.verts[:, 2].round(6))), [-0.1, 0.0])  # the back sits behind the front
    assert len(jp.weld(thick, 1e-9).faces) == 12 and len(jp.weld(mesh, 1e-9).faces) == 0  # a flap is dropped


def test_unwelded_mesh_keeps_every_corner():
    import numpy as np

    import stadium

    model = stadium.Model.__new__(stadium.Model)
    corner = lambda x, y: (x, y, 0, 0, 0, -1, bytes([200, 100, 50, 255]))  # noqa: E731
    model.prims = {(-1, -1, None, 1.0, 1.0): {"tris": [[corner(0, 0), corner(1, 0), corner(0, 1)],
                                                       [corner(0, 0), corner(0, 0), corner(1, 1)]]}}  # fmt: skip
    model.bones, model.clip, model.frame, model.callbacks = [], None, 0, []
    model.tex_recs, model.tluts, model.root_scale, model.d = [], [], (1.0, 1.0, 1.0), b""
    assert len(model.mesh().faces) == 1  # the triangle with a repeated corner is dropped when welding
    loose = model.mesh(weld=False)
    assert (
        len(loose.faces) == 2 and len(loose.verts) == 6 and np.array_equal(loose.faces.ravel(), np.arange(6))
    )


def test_animation_menu_names_situations_before_moves():
    import pose_viewer

    assert pose_viewer.describe(["move 5", "idle", "move 9", "situation 255"]) == "idle; moves 5, 9"
    assert pose_viewer.describe(["move 1", "move 2", "move 3"], most=2) == "moves 1, 2 and 1 more"
    assert pose_viewer.describe([]) == "not used by a move"


def test_lzss_literals_and_window_copies():
    import xd

    # flags 0b00000111: three literals, then a copy of 3 from window position 0xFEE (where "abc" went)
    body = bytes([0b00000111]) + b"abc" + bytes([0xEE, 0xF0])
    data = b"LZSS" + struct.pack(">III", 6, 16 + len(body), 0) + body
    assert xd.lzss(data) == b"abcabc"
    assert xd.lzss(data, 2) == b"ab" and xd.lzss(b"plain") == b"plain"


def test_gx_textures_decode_tile_by_tile():
    import numpy as np

    import xd

    # RGB565, one 4x4 tile: pure red then pure blue, the rest black
    data = struct.pack(">16H", 0xF800, 0x001F, *[0] * 14)
    img = xd.decode_gx(data, 0, 4, 4, 4)
    assert (
        img.shape == (4, 4, 4)
        and tuple(img[0, 0]) == (255, 0, 0, 255)
        and tuple(img[0, 1]) == (0, 0, 255, 255)
    )
    # I8 is stored in 8x4 tiles: an 8x8 picture is two tiles, one above the other
    img = xd.decode_gx(bytes(range(64)), 0, 8, 8, 1)
    assert img[0, 7, 0] == 7 and img[4, 0, 0] == 32
    # CMPR: one 8x8 tile of four blocks; first block white and black, top-left pixel white, next black
    block = struct.pack(">HH", 0xFFFF, 0x0000) + bytes([0b00010000, 0, 0, 0])
    img = xd.decode_gx(block + bytes(24), 0, 8, 8, 14)
    assert tuple(img[0, 0]) == (255, 255, 255, 255) and tuple(img[0, 1]) == (0, 0, 0, 255)
    assert np.array_equal(img[0, 4], img[4, 4])  # the other blocks are all one colour


def test_keyframe_stream_is_read_and_followed():
    import xd

    # two straight-line keys, values as bytes (0x80): 10, wait 4 frames, then 30
    stream = bytes([0x12, 10, 4, 30, 0])  # opcode 2, count 2
    keys = xd.track_keys(stream, 0, len(stream), 0.0, 0x80, 0)
    assert [(k[0], k[1]) for k in keys] == [(0, 10), (4, 30)]
    assert xd.track_value(keys, 2) == 20 and xd.track_value(keys, -1) == 10 and xd.track_value(keys, 9) == 30
    # a curve key carries a slope; with both slopes zero the middle is still halfway
    stream = bytes([0x14, 0, 0, 8, 100, 0, 0])  # opcode 4, count 2: (value, slope, wait) twice
    keys = xd.track_keys(stream, 0, len(stream), 0.0, 0x80, 0x80)
    assert xd.track_value(keys, 4) == 50


def test_compact_disc_image_reads_like_a_plain_one(tmp_path):
    import gamecube

    # a file table with one file, "a.bin", at 0x2000 in a plain image
    names = b"a.bin\0"
    table = struct.pack(">III", 0x01000000, 0, 2) + struct.pack(">III", 0, 0x2000, 4) + names
    plain = bytearray(0x3000)
    struct.pack_into(">II", plain, 0x424, 0x1000, len(table))
    plain[0x1000 : 0x1000 + len(table)] = table
    plain[0x2000:0x2004] = b"DATA"
    (tmp_path / "plain.iso").write_bytes(plain)
    # the same image in 0x1000-byte blocks with the empty second-half blocks left out
    block = 0x1000
    used = [any(plain[i : i + block]) for i in range(0, len(plain), block)]
    head = b"CISO" + struct.pack("<I", block) + bytes(used) + bytes(0x8000 - 8 - len(used))
    body = b"".join(bytes(plain[i * block : (i + 1) * block]) for i, u in enumerate(used) if u)
    (tmp_path / "compact.ciso").write_bytes(head + body)
    for name in ("plain.iso", "compact.ciso"):
        disc = gamecube.Disc(tmp_path / name)
        assert list(disc.files) == ["a.bin"] and disc.file("a.bin") == b"DATA"


def test_a_sheet_shows_only_the_side_turned_to_the_camera():
    import numpy as np

    import project_view as pv
    import unfold as uf

    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    faces = np.array([[0, 1, 2], [0, 2, 1], [1, 3, 2]])  # a triangle, its back, and one on its own
    mesh = uf.Mesh(
        verts, faces, np.zeros((3, 3, 2)), np.array([0, 1, 0]), [None, None], [(255, 0, 0), (0, 255, 0)]
    )
    assert pv.twins(mesh).tolist() == [True, True, False]
    front = np.asarray(pv.render(mesh, 0.0, 0.0, 64))[40, 20]  # inside the doubled triangle
    back = np.asarray(pv.render(mesh, np.pi, 0.0, 64))[40, 44]
    assert front[0] > front[1] and back[1] > back[0]  # red from the front, green from behind
    assert np.asarray(pv.render(mesh, np.pi, 0.0, 64))[20, 20][0] > 200  # the lone triangle shows from both


def test_idle_frames_are_thinned_to_fit():
    import batch_generate as bg

    assert bg.idle_frames(40) == (list(range(0, 40, 2)), 67)
    frames, ms = bg.idle_frames(300)
    assert len(frames) == 60 and ms == 167


def test_a_decal_is_folded_into_the_face_under_it():
    import numpy as np

    import xd

    tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    corners = np.array([tri, tri[[1, 2, 0]], tri + 5])  # a face, a decal on it (corners turned), one apart
    uv = np.array([[0, 0], [1, 0], [0, 1]], float)
    uvs = np.array([uv, uv[[1, 2, 0]], uv])
    under = np.full((4, 4, 4), (0, 200, 0, 255), np.uint8)
    decal = np.zeros((4, 4, 4), np.uint8)
    decal[0, 0] = (255, 255, 0, 255)  # one solid texel, the rest see-through
    textures, colors = [None, None], [(0, 200, 0), (255, 255, 0)]
    keep = xd.lay_decals(corners, uvs, np.array([0, 1, 0]), textures, colors, {0: under, 1: decal})
    assert keep.tolist() == [False, True, True]  # the face under the decal goes
    got = np.asarray(textures[1])
    assert got.shape == (8, 8, 3) and tuple(got[0, 0]) == (255, 255, 0)  # the marking stays
    assert tuple(got[2, 4]) == (0, 200, 0)  # and what was under shows through the rest


def test_the_build_order_does_not_wall_a_piece_in_when_it_can_help_it():
    import assemble

    # a ring of four pieces round a centre piece: 0 on top, 1 and 2 at the sides, 3 below, 4 inside them all
    verts = [[0, 4, 0], [1, 4, 0], [0, 3, 0], [-2, 2, 0], [-1, 2, 0], [-2, 1, 0], [2, 2, 0], [3, 2, 0], [2, 1, 0],
             [0, 0, 0], [1, 0, 0], [0, -1, 0], [0, 2, 0], [1, 2, 0], [0, 1.5, 0]]  # fmt: skip
    faces = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14]]
    pairs = [(0, 1), (0, 2), (1, 3), (2, 3)] + [(p, 4) for p in range(4)]
    edges = [{"folded": False, "f": a, "g": b, "length_mm": 10.0 if b != 4 else 30.0} for a, b in pairs]
    net = {"faces": faces, "piece": [0, 1, 2, 3, 4], "verts3d_mm": verts, "edges": edges}
    got = assemble.build_order(net)
    # glue length alone would leave the centre for last, with four edges to close at once
    assert got["order"].index(4) < 4 and got["plugs"] <= 1
    assert got["order"][0] == 0  # still from the top


def test_a_long_closing_piece_is_cut_in_two():
    import numpy as np

    import assemble
    import unfold as uf

    mesh = _cube()
    area = (180.0, 267.0)

    def worst(net):
        return max((k for _, k in assemble.build_order(uf.net_dict(mesh, *net))["plug pieces"]), default=0)

    plain = uf.unfold(mesh, area, 6, False, tri_per_piece=6.0, weights=uf.HAND_WEIGHTS, max_plug=0)
    eased = uf.unfold(mesh, area, 6, False, tri_per_piece=6.0, weights=uf.HAND_WEIGHTS, max_plug=3)
    assert worst(eased) <= worst(plain)
    for _pos, island, folded, edges in (plain, eased):  # each piece is still a tree of folds
        inside = sum(1 for e in edges if e.key in folded and island[e.f] == island[e.g])
        assert inside == len(folded) == len(mesh.faces) - len(np.unique(island))


def test_a_short_edge_on_the_surface_is_collapsed_and_the_surface_stays_closed():
    import numpy as np

    import join_parts as jp

    # a box with one face's diagonal crossed by a tiny edge: two extra corners 0.2 apart in its middle
    v, f = _box((0, 0, 0), (10, 10, 10))
    v = np.vstack([v, [[4.9, 5, 10], [5.1, 5, 10]]])  # corners 8 and 9 on the top (z = 10) face
    c0, c1, c2, c3, p, q = 1, 5, 7, 3, 8, 9  # the top face's corners in order round it, then the two new ones
    f = [t for t in f if not all(v[i][2] == 10 for i in t)]
    f += [(c3, c0, p), (c0, c1, q), (c0, q, p), (c1, c2, q), (c2, c3, p), (c2, p, q)]
    assert jp.open_edges(np.array(f)) == (0, 0)
    mesh = _mesh(v, f)
    out = jp.tidy(mesh, short=1.0, thin=0.5, reach=3.0)
    tri = out.verts[out.faces]
    shortest = min(np.linalg.norm(tri[:, (k + 1) % 3] - tri[:, k], axis=1).min() for k in range(3))
    assert shortest >= 1.0 and len(out.faces) < len(mesh.faces)
    assert jp.open_edges(out.faces)[1] == 0  # nothing pinched into three sheets


def test_pieces_are_packed_turned_where_that_fits_and_never_overlap():
    import numpy as np

    import unfold as uf

    # six strips 150 x 30 mm on a 190 x 277 mm sheet: turned on end they all fit one page
    pos, island = [], []
    for n in range(6):
        for tri in ([[0, 0], [150, 0], [150, 30]], [[0, 0], [150, 30], [0, 30]]):
            pos.append(tri)
            island.append(n)
    place, pages = uf.layout(np.array(pos, float), np.array(island), [], (210.0, 297.0), 10.0)
    assert pages == 1
    boxes = []
    for n in range(6):
        r, t, _ = place[n]
        q = np.array(pos, float)[np.array(island) == n].reshape(-1, 2) @ r.T + t
        assert q.min() >= 10 - 1e-6 and q[:, 0].max() <= 200 + 1e-6 and q[:, 1].max() <= 287 + 1e-6
        boxes.append((q.min(0), q.max(0)))
    for i, (lo, hi) in enumerate(boxes):
        for lo2, hi2 in boxes[i + 1 :]:
            assert (hi <= lo2 + 1e-6).any() or (hi2 <= lo + 1e-6).any()


def test_both_kinds_of_page_are_written_and_a_cover_comes_first(tmp_path):
    import json

    import unfold as uf

    mesh = _cube()
    args = (mesh, tmp_path, "cube", (210.0, 297.0), 10.0, 4, 5.0, 40, False)
    uf.run(*args, tri_per_piece=4.0, weights=uf.HAND_WEIGHTS)
    lined, bare = (tmp_path / "cube.pdf").read_bytes(), (tmp_path / "cube_lineless.pdf").read_bytes()
    assert lined[:4] == bare[:4] == b"%PDF" and lined != bare  # the same pages, with and without fold lines
    plain = json.loads((tmp_path / "cube_unfold.json").read_text("utf-8"))["piece_page"]
    uf.run(*args, tri_per_piece=4.0, weights=uf.HAND_WEIGHTS, cover={"title": "Cube", "by": "a test"})
    covered = json.loads((tmp_path / "cube_unfold.json").read_text("utf-8"))["piece_page"]
    assert {k: v + 1 for k, v in plain.items()} == covered  # every piece is a page later
    assert len((tmp_path / "cube.pdf").read_bytes()) > len(lined)
    assert uf.cover_page((210.0, 297.0), 40, "Pokémon", "", None, []).size == (331, 468)


def test_a_net_written_as_a_pepakura_file_reads_back_the_same(tmp_path):
    import hashlib
    import json

    import numpy as np

    import pdo
    import unfold as uf

    mesh = _cube()
    uf.run(
        mesh,
        tmp_path,
        "cube",
        (210.0, 297.0),
        10.0,
        4,
        5.0,
        40,
        False,
        tri_per_piece=4.0,
        weights=uf.HAND_WEIGHTS,
    )
    data = (tmp_path / "cube.pdo").read_bytes()
    net = json.loads((tmp_path / "cube_unfold.json").read_text("utf-8"))
    model = pdo.parse(data)
    obj = model["objects"][0]
    assert model["version"] == 5 and len(obj["faces"]) == 12 and len(obj["edges"]) == 18
    # the margin is three millimetres less than ours, so that nothing on our margin line spills onto another sheet
    assert model["settings"]["page_size"] == (210, 297) and model["settings"]["margin_side"] == 7
    back = uf.mesh_from_pdo(model)
    assert back.designer_fold == {
        tuple(sorted(e["v"])) for e in net["edges"] if e["folded"]
    }  # the same folds
    assert [f["part"] for f in obj["faces"]] == net["piece"]  # and the same pieces
    for face, flat in zip(
        obj["faces"], net["pos2d_mm"], strict=True
    ):  # each triangle keeps its size on the sheet
        got = np.array([c["pos2d"] for c in face["verts"]])
        want = np.array(flat)
        for k in range(3):
            assert abs(np.linalg.norm(got[k] - got[k - 1]) - np.linalg.norm(want[k] - want[k - 1])) < 1e-6
    # the key Pepakura checks in the header: the edge and face counts, then the lock setting
    assert hashlib.md5(b"300").hexdigest().encode() in data


def test_shells_are_named_from_where_they_sit():
    import numpy as np

    import join_parts as jp

    boxes = {
        "Body": ((-3, 2, -2), (3, 8, 2)),
        "Head": ((-2, 8, -1.5), (2, 12, 2.5)),
        "Tail": ((-0.5, 3, -6), (0.5, 4, -2)),
        "Left arm": ((3, 5, -0.5), (5, 6, 0.5)),
        "Right arm": ((-5, 5, -0.5), (-3, 6, 0.5)),
        "Left leg": ((1, 0, -0.5), (2, 2, 0.5)),
        "Right leg": ((-2, 0, -0.5), (-1, 2, 0.5)),
    }
    verts, faces, shell = [], [], []
    for n, (lo, hi) in enumerate(boxes.values()):
        v, f = _box(lo, hi)
        faces += [tuple(i + len(verts) for i in t) for t in f]
        verts += v.tolist()
        shell += [n] * len(f)
    names = jp.name_parts(np.array(verts, float), np.array(faces), np.array(shell))
    assert names == list(boxes)  # its left is +x, it faces +z, y is up


def test_joints_are_gathered_into_limbs_by_the_skeleton():
    import numpy as np

    import join_parts as jp

    # root 0 -> hips 1 -> chest 2 (most surface) -> upper arm 3 -> hand 4; hips -> thigh 5 -> foot 6; chest -> neck 7
    parent = [-1, 0, 1, 2, 3, 1, 5, 2]
    joint = np.array([2, 2, 1, 3, 4, 5, 6, 7, -1])
    area = np.array([5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    limb = jp.limb_groups(parent, joint, area)
    assert limb[0] == limb[1] == limb[2] == limb[8] == 0  # chest, hips and a triangle on no joint: the body
    assert limb[3] == limb[4] and limb[5] == limb[6]  # an arm and a leg, each one limb
    assert len({limb[0], limb[3], limb[5], limb[7]}) == 4  # body, arm, leg and neck are four parts
    filled = jp.spread_parts(np.array([[0, 1, 2], [2, 3, 4]]), np.array([3, -1]), 5)
    assert filled.tolist() == [3, 3]  # an unknown triangle takes its neighbour's part


def test_xd_species_numbers_become_national_ones():
    import xd

    assert sorted(xd.HOENN) == list(range(252, 387))  # every Hoenn species once
    assert [xd.national(n) for n in (25, 250, 283, 394, 406, 413)] == [25, 250, 258, 282, 384, 438]
    assert xd.national(0) is None and xd.national(260) is None  # no number; an empty slot
    assert xd.dex_of("pkx_mizugorou.fsys", 283) == 258
    assert xd.dex_of("pkx_gangar.fsys") == 94 and xd.dex_of("pkx_rare_lizardon.fsys") == 6  # by name
    assert xd.dex_of("pkx_unknown_qu.fsys") == 201 and xd.dex_of("pkx_powalen_f.fsys") == 351  # forms
    assert xd.dex_of("pkx_agent_m_a1.fsys") is None and xd.dex_of("pkx_egg.fsys") is None


def test_xd_archives_are_found_by_national_number():
    import xd

    def fsys(species):  # an archive holding one battle model, stored as it is, with that species number
        pkx = bytearray(0x40)
        struct.pack_into(">H", pkx, 0x18, species)
        d = bytearray(0x60)
        d[:4] = b"FSYS"
        struct.pack_into(">I", d, 0x0C, 1)
        struct.pack_into(">I", d, 0x40, 0x44)
        struct.pack_into(">I", d, 0x44, 0x48)
        struct.pack_into(">IIII", d, 0x48, xd.PKX_TYPE << 8, 0x60, len(pkx), 0)
        struct.pack_into(">I", d, 0x48 + 0x14, len(pkx))
        return bytes(d + pkx)

    class Disc:
        files = dict.fromkeys(
            ["pkx_mizugorou.fsys", "pkx_rare_mizugorou.fsys", "pkx_deoxys_atk.fsys", "pkx_deoxys.fsys",
             "pkx_gangar.fsys", "pkx_rare_kamex.fsys", "pkx_kamex.fsys", "pkx_agent_m_a1.fsys", "other.fsys"]
        )  # fmt: skip
        numbers = {"pkx_mizugorou.fsys": 283, "pkx_rare_mizugorou.fsys": 283, "pkx_deoxys_atk.fsys": 410,
                   "pkx_deoxys.fsys": 410}  # fmt: skip

        def file(self, name):
            return fsys(self.numbers.get(name, 0))

    every = xd.archive_dex(Disc())  # ty: ignore[invalid-argument-type]
    assert "other.fsys" not in every and every["pkx_agent_m_a1.fsys"] is None
    assert every["pkx_rare_kamex.fsys"] == every["pkx_kamex.fsys"] == 9  # neither carries a number
    table = xd.species_table(Disc())  # ty: ignore[invalid-argument-type]
    assert table == {
        258: "pkx_mizugorou.fsys",
        386: "pkx_deoxys.fsys",
        94: "pkx_gangar.fsys",
        9: "pkx_kamex.fsys",
    }


def test_a_pepakura_file_carries_piece_numbers_part_names_and_our_tabs(tmp_path):
    import json
    import math

    import numpy as np

    import pdo
    import unfold as uf

    mesh = _cube()
    mesh.part, mesh.part_names = np.arange(12) // 6, ["Body", "Head"]
    uf.run(
        mesh, tmp_path, "cube", (210.0, 297.0), 10.0, 4, 5.0, 40, False, tri_per_piece=4.0, weights=uf.HAND_WEIGHTS
    )  # fmt: skip
    net = json.loads((tmp_path / "cube_unfold.json").read_text("utf-8"))
    model = pdo.parse((tmp_path / "cube.pdo").read_bytes())
    obj, parts, texts = model["objects"][0], model["unfold"]["parts"], model["unfold"]["texts"]
    pieces = len(parts)
    texts, notes = (
        texts[: 2 * pieces],
        texts[2 * pieces :],
    )  # a number and a name a piece, then what else is said
    assert all(" ".join(t["lines"]).endswith("goes here") for t in notes)
    typed = [t["lines"][0] for t in texts]
    assert sorted(typed[::2], key=int) == [str(n + 1) for n in range(pieces)]  # every piece's number once
    assert typed[1::2] == net["piece_part"] and set(typed[1::2]) <= {"Body", "Head"}  # and its part under it
    for at, t in enumerate(texts):  # each is typed on its own piece
        x, y, w, h = parts[at // 2]["bbox"]
        cx, cy = t["bbox"][0] + t["bbox"][2] / 2, t["bbox"][1] + t["bbox"][3] / 2 - (5.0 if at % 2 else 0.0)
        assert x < cx < x + w and y < cy < y + h
        # on this mid-grey cube the designers' blue would not show: near-black on the piece, blue off it
        assert t["font"] == pdo.TEXT_FONT and t["colour"] in (pdo.TEXT_COLOUR, pdo.TEXT_DARK)
    again = pdo.text_box((10.0, 20.0), ["Head goes", "here"], 10)
    assert again["bbox"][0] + again["bbox"][2] / 2 == 10.0 and again["bbox"][3] == 2 * 4.7625
    # the tab of every cut is on the face our pages draw it on, and on that face only
    flap = {(i, tuple(sorted((f["verts"][k]["v"], f["verts"][(k + 1) % 3]["v"])))): f["verts"][k]["flap"]
            for i, f in enumerate(obj["faces"]) for k in range(3)}  # fmt: skip
    cuts = [e for e in net["edges"] if not e["folded"]]
    assert cuts and all(e["tab"] for e in cuts)
    for e in cuts:
        other = e["g"] if e["tab_face"] == e["f"] else e["f"]
        assert flap[(e["tab_face"], tuple(e["v"]))] is not None and flap[(other, tuple(e["v"]))] is None
    # a tab keeps its height and its two angles, the angle at the far end of the edge first
    high, far, near = pdo.tab_shape(
        np.array([[0, 0], [10, 0], [9, -2], [2 / math.tan(math.radians(20)), -2]])
    )
    assert abs(high - 2) < 1e-9 and abs(math.degrees(near) - 20) < 1e-6
    assert abs(math.degrees(far) - math.degrees(math.atan2(2, 1))) < 1e-6


def test_a_letter_pack_is_the_same_cuts_laid_out_again(tmp_path):
    import json

    import batch_generate as bg
    import numpy as np

    import unfold as uf

    mesh = _cube()
    page = uf.PAGES["a4"]
    net = uf.unfold(mesh, (page[0] - 30, page[1] - 30), 4, False, 4.0, weights=uf.HAND_WEIGHTS)
    kept = bg.letter_pack(mesh, net, tmp_path, None, None)
    assert kept == {"pages": 1, "pieces": len(np.unique(net[1])), "same cuts as A4": True}
    written = json.loads((tmp_path / "letter" / "model_unfold.json").read_text("utf-8"))
    assert written["page_mm"] == [215.9, 279.4]
    assert {tuple(e["v"]) for e in written["edges"] if e["folded"]} == set(net[2])
    assert (tmp_path / "letter" / "model.pdf").exists() and (tmp_path / "letter" / "model.pdo").exists()
    assert bg.same_cuts_fit(net[0], net[1], page, 10.0, 5.0)
    long = np.array([[[0.0, 0.0], [260.0, 0.0], [260.0, 30.0]]])  # fits A4's 267 mm, not Letter's 249
    assert bg.same_cuts_fit(long, np.array([0]), page, 10.0, 5.0)
    assert not bg.same_cuts_fit(long, np.array([0]), uf.PAGES["letter"], 10.0, 5.0)


def _tower(size: float = 30.0):
    """A square tower of two storeys, the lower its Body and the upper its Head."""
    import numpy as np

    ring = [(0, 0), (1, 0), (1, 1), (0, 1)]
    verts = [(x * size, y * size, z * size) for y in (0, 1, 2) for x, z in ring]
    faces, part = [(0, 1, 2), (0, 2, 3), (8, 10, 9), (8, 11, 10)], [0, 0, 1, 1]
    for storey in (0, 1):
        for k in range(4):
            a, b = 4 * storey + k, 4 * storey + (k + 1) % 4
            faces += [(a, a + 4, b + 4), (a, b + 4, b)]
            part += [storey, storey]
    mesh = _mesh(verts, faces)
    mesh.part, mesh.part_names = np.array(part), ["Body", "Head"]
    return mesh


def test_pieces_keep_to_one_body_part_where_the_mesh_knows_its_parts():
    import eval_unfold as ev
    import unfold as uf

    mesh = _tower()
    free = uf.unfold(
        mesh, (180, 260), 40, False, part_penalty=0.0, tri_per_piece=5.0, weights=uf.HAND_WEIGHTS
    )
    held = uf.unfold(
        mesh, (180, 260), 40, False, part_penalty=9.0, tri_per_piece=5.0, weights=uf.HAND_WEIGHTS
    )
    whole = "pieces within one body part %"
    assert ev.designer_rules(mesh, *free)[whole] < 100  # the flat walls fold straight across the two storeys
    assert ev.designer_rules(mesh, *held)[whole] == 100
    mesh.part = None  # a mesh with no parts is unfolded as before, whatever the penalty
    plain = uf.unfold(
        mesh, (180, 260), 40, False, part_penalty=9.0, tri_per_piece=5.0, weights=uf.HAND_WEIGHTS
    )
    assert (
        plain[2]
        == uf.unfold(
            mesh, (180, 260), 40, False, part_penalty=0.0, tri_per_piece=5.0, weights=uf.HAND_WEIGHTS
        )[2]
    )


def test_a_limb_is_named_on_the_piece_it_joins_and_in_the_instructions(tmp_path):
    import json

    import numpy as np

    import unfold as uf

    mesh = _tower()
    page = uf.PAGES["a4"]
    pos, island, folded, edges = uf.unfold(
        mesh, (180, 260), 40, False, tri_per_piece=5.0, weights=uf.HAND_WEIGHTS, part_penalty=9.0
    )
    marks = uf.limb_joins(mesh, pos, island, folded, edges)
    assert {m["part"] for m in marks} == {"Head"}  # the head on the body, never the body on the head
    for m in marks:
        assert set(mesh.part[island == m["piece"]].tolist()) == {0}
        assert all(set(mesh.part[island == p].tolist()) == {1} for p in m["pieces"])
        assert all(island[f] == m["piece"] for f, _ in m["at"])
    assert len({m["piece"] for m in marks}) == len(marks)  # once a limb on each piece
    flaps = uf.make_flaps(mesh, pos, island, folded, edges, 5.0)
    place, pages = uf.layout(pos, island, flaps, page, uf.MARGIN_MM)
    steps = {int(i): n + 1 for n, i in enumerate(np.unique(island))}
    args = (mesh, pos, island, folded, edges, flaps, place, pages, page, 100)
    bare = uf.render(*args, False, steps)
    marked = uf.render(*args, False, steps, marks=marks)
    assert any(a.tobytes() != b.tobytes() for a, b in zip(bare, marked, strict=True))
    # the words are inside the piece, clear of its number
    taken = {int(i): [] for i in np.unique(island)}
    k = 100 / 25.4

    def to_px(isl, pts):
        r, t, _ = place[isl]
        q = (np.asarray(pts) @ r.T + t) * k
        q[..., 1] = round(page[1] * k) - q[..., 1]
        return q

    blank = [im.copy() for im in bare]
    written = uf.write_marks(blank, marks, pos, island, to_px, place, taken, k)
    assert len(written) == len(marks)
    for w in written:
        corners = to_px(w["piece"], pos[island == w["piece"]]).reshape(-1, 2)
        assert corners[:, 0].min() <= w["box"][0] and w["box"][2] <= corners[:, 0].max()
        assert corners[:, 1].min() <= w["box"][1] and w["box"][3] <= corners[:, 1].max()
    # a piece too small for the words gets none
    small = _tower(3.0)
    net = uf.unfold(
        small,
        (180, 260),
        40,
        False,
        small=(0.0, 0.0),
        tri_per_piece=5.0,
        weights=uf.HAND_WEIGHTS,
        part_penalty=9.0,
    )
    tiny = uf.limb_joins(small, *net, min_len=0.0)
    flaps = uf.make_flaps(small, *net, 1.0)
    place, pages = uf.layout(net[0], net[1], flaps, page, uf.MARGIN_MM)
    args = (small, net[0], net[1], net[2], net[3], flaps, place, pages, page, 100)
    assert tiny and all(
        a.tobytes() == b.tobytes()
        for a, b in zip(uf.render(*args, False), uf.render(*args, False, marks=tiny), strict=True)
    )
    assert not uf.limb_joins(small, *net)  # and so short a seam is not marked at all
    stats = uf.run(
        mesh,
        tmp_path,
        "tower",
        page,
        uf.MARGIN_MM,
        40,
        5.0,
        40,
        False,
        tri_per_piece=5.0,
        weights=uf.HAND_WEIGHTS,
        part_penalty=9.0,
    )
    net = json.loads((tmp_path / "tower_unfold.json").read_text("utf-8"))
    assert stats["pieces"] == len(set(net["piece"])) and len(net["goes_here"]) == len(marks)
    assert "The head goes on here" in (tmp_path / "tower_instructions.txt").read_text("utf-8")


def test_a_nearly_flat_fold_gets_no_line():
    import numpy as np

    import unfold as uf

    mesh = _tower()
    page = uf.PAGES["a4"]
    pos, island, folded, edges = uf.unfold(mesh, (180, 260), 40, False, weights=uf.HAND_WEIGHTS)
    assert any(e.key in folded and e.angle < 1e-6 for e in edges)  # a wall's diagonal is a flat fold
    place, pages = uf.layout(pos, island, [], page, uf.MARGIN_MM)
    args = (mesh, pos, island, folded, edges, [], place, pages, page, 100, True)
    ink = [
        int((np.asarray(uf.render(*args, hide_fold_deg=d)[0]) < 128).sum())
        for d in (0.0, uf.HIDE_FOLD_DEG, 120.0)
    ]
    assert ink[0] > ink[1] > ink[2]  # every fold drawn; the flat ones left out; the square ones too


def test_the_same_pieces_under_other_names_score_as_the_same():
    import numpy as np

    import eval_pieces as ep

    a = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    b = np.array([7, 7, 7, 3, 3, 5, 5, 5])  # the same grouping, named differently
    area = np.ones(len(a))
    assert ep.adjusted_rand(a, b) == pytest.approx(1.0)
    assert ep.variation_of_information(a, b, area) == pytest.approx(0.0)
    assert ep.matched_overlap(a, b, area) == pytest.approx(1.0)
    halves = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    stripes = np.array([0, 1, 0, 1, 0, 1, 0, 1])  # tells nothing about the halves
    assert ep.adjusted_rand(halves, stripes) < 0.01
    assert ep.variation_of_information(halves, stripes, area) == pytest.approx(2.0)  # a bit each way
    # their two pieces of four against ours of four, three and one: 4/4 and 3/4 overlap, weighted alike
    ours = np.array([0, 0, 0, 0, 1, 1, 1, 2])
    assert ep.matched_overlap(halves, ours, area) == pytest.approx((1.0 + 0.75) / 2)


def test_pieces_are_paired_for_the_most_overlap_in_all():
    import numpy as np

    import eval_pieces as ep

    gain = np.array([[0.9, 0.8, 0.0], [0.85, 0.1, 0.0]])  # taking 0.9 first would leave 0.1
    assert sorted(ep.best_pairs(gain)) == [(0, 1), (1, 0)]
    assert sorted(ep.best_pairs(gain.T)) == [(0, 1), (1, 0)]


def test_a_slit_is_a_cut_but_not_a_line_between_two_pieces():
    import fit_seam_model as fs
    import unfold as uf

    mesh = _cube()
    edges, _ = uf.find_edges(mesh)
    slit = edges[0].key
    mesh.designer_fold = {e.key for e in edges} - {slit}  # one piece, with one cut inside it
    cuts, between = fs.labels(mesh, edges, "cuts"), fs.labels(mesh, edges, "pieces")
    assert cuts.sum() == 1 and cuts[0] == 1
    assert between.sum() == 0
    assert len(set(fs.designer_pieces(mesh, edges).tolist())) == 1


def test_typed_labels_are_reduced_to_a_part_a_side_and_a_site():
    import part_names as pn

    def read(text: str) -> dict:
        said = pn.normalise(text)
        assert said is not None, text
        return said

    arm = read("Left | Arm")
    assert (arm["part"], arm["side"], arm["label"], arm["site"]) == ("arm", "left", "left arm", False)
    assert read("R. Ear 2")["side"] == "right" and read("r ear")["part"] == "ear"
    assert read("1. TAIL")["label"] == "tail"
    assert read("Back of head")["part"] == "head" and read("Tail fin")["part"] == "fin"
    legs = read("Back legs")
    assert (legs["part"], legs["where"], legs["plural"]) == ("leg", "back", True)
    assert read("Right") == {
        "label": "right", "part": None, "side": "right", "where": None, "plural": False, "site": False
    }  # fmt: skip
    assert read("Hat")["part"] == "other"
    goes = read("Tail goes here")
    assert goes["site"] and goes["part"] == "tail"
    assert read("left arm here")["site"] and read("Head | goes | here")["part"] == "head"
    for junk in ("12", "B3", "LL4", "a", "L", "by Brandon", "Build by Luis", "www.pokemonpapercraft.com",
                 "close here", "Glue the tumbs to the palms before gluing the fingers.", "cut wings", ""):  # fmt: skip
        assert pn.normalise(junk) is None, junk
    assert pn.normalise("Umbreon", title="UMBREON") is None  # the model's own name is not a part


def _two_piece_sheet(second_at: float = 110.0):
    """A dataset mesh of two triangles, each a piece of its own, side by side on the sheet."""
    tri = [[0.0, 0.0], [20.0, 0.0], [0.0, 20.0]]
    faces = [{"v": [0, 1, 2], "part": 0, "pos2d": tri}, {"v": [1, 2, 3], "part": 1, "pos2d": tri}]
    verts = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]
    return {"objects": [{"vertices": verts, "faces": faces}],
            "parts": [{"bbox": [10.0, 10.0, 20.0, 20.0]}, {"bbox": [second_at, 10.0, 20.0, 20.0]}]}  # fmt: skip


def test_a_label_names_the_piece_under_it_or_the_nearest():
    import part_names as pn

    tris, piece = pn.piece_triangles(_two_piece_sheet())
    assert pn.piece_at((15, 15), tris, piece) == (0, 0.0)
    assert pn.piece_at((115, 15), tris, piece) == (1, 0.0)
    p, off = pn.piece_at((108, 15), tris, piece)  # 2 mm left of the second piece
    assert p == 1 and off == pytest.approx(2.0)
    texts = [
        {"bbox": [12, 12, 4, 4], "lines": ["Head"]},
        {"bbox": [104, 12, 4, 4], "lines": ["Tail"]},  # ends 2 mm short of the second piece: counted as on it
        {"bbox": [60, 12, 4, 4], "lines": ["Left"]},  # no part of its own, and no heading to take one from
        {"bbox": [14, 20, 2, 2], "lines": ["7"]},
        {"bbox": [140, 22, 4, 4], "lines": ["Head goes here"]},
    ]
    tied = pn.tie_labels(texts, tris, piece)
    assert [(q["label"], q["piece"], q["on"], q["site"]) for q in tied] == [
        ("head", 0, True, False), ("tail", 1, True, False), ("left", 0, False, False), ("head", 1, False, True),
    ]  # fmt: skip


def test_a_heading_names_its_pieces_that_hang_together_and_a_lone_side_takes_the_heading():
    import part_names as pn

    m = _two_piece_sheet(50.0)
    tris, piece = pn.piece_triangles(m)
    _, faces, per_face = pn.mesh_arrays(m)
    beside = pn.piece_neighbours(faces, per_face)
    assert beside[0] == {1} and beside[1] == {0}  # the two triangles share an edge on the model
    legs = {"bbox": [36, 2, 8, 4], "lines": ["Legs"]}  # above the gap between the two, 7 mm from each
    alone = pn.tie_labels([legs], tris, piece)
    assert not alone[0]["on"] and alone[0]["piece"] == 0
    group, claimed = pn.heading_groups(alone, tris, piece, beside)
    assert group == {0: (0, "nearest"), 1: (0, "group")} and claimed == 2
    group, _ = pn.heading_groups(alone, tris, piece, {})
    assert group == {0: (0, "nearest")}  # with no glue path to it, the second piece is not the heading's
    tied = pn.tie_labels([legs, {"bbox": [74, 14, 4, 4], "lines": ["Right"]}], tris, piece)
    assert tied[1]["part"] == "leg" and tied[1]["label"] == "right legs" and tied[1]["from_heading"]
    group, claimed = pn.heading_groups(tied, tris, piece, beside)
    assert (
        group == {0: (0, "nearest"), 1: (1, "nearest")} and claimed == 2
    )  # "Right" is the nearer to the second


def _bodied(extra_lo, extra_hi):
    """A body box with a smaller box beside it, as name_parts takes them: (vertices, triangles, part)."""
    import numpy as np

    v0, f0 = _box((-10, 0, -10), (10, 20, 10))
    v1, f1 = _box(extra_lo, extra_hi)
    faces = np.array(f0 + [tuple(i + len(v0) for i in t) for t in f1])
    return np.vstack([v0, v1]), faces, np.array([0] * len(f0) + [1] * len(f1))


def test_the_fitted_namer_fills_in_and_overrules_only_where_it_is_sure():
    import join_parts as jp

    verts, faces, part = _bodied((-2, 4, 10), (2, 8, 16))  # a small box on the front
    assert jp.name_parts(verts, faces, part, namer=None) == ["Body", "Part at the bottom front"]
    x = jp.part_features(verts, faces, part)
    assert x.shape == (2, len(jp.PART_FEATURES)) and x[0, 3] > x[1, 3] and x[1, 2] > x[0, 2]

    def says(scores):  # a namer of no trees: the same answer for everything
        return {"classes": ["mouth", "tail", "leg"], "baseline": scores,
                "trees": [{"feature": [], "threshold": [], "left": [], "right": [], "value": []}] * 3}  # fmt: skip

    assert jp.namer_classes(says([3.0, 0.0, 0.0]), x) == ["mouth", "mouth"]
    assert jp.name_parts(verts, faces, part, namer=says([3.0, 0.0, 0.0])) == ["Body", "Mouth"]
    assert jp.name_parts(verts, faces, part, namer=says([0.1, 0.0, 0.0]))[1] == "Part at the bottom front"
    assert jp.name_parts(verts, faces, part, namer=says([0.0, 0.0, 3.0]))[1].startswith(
        "Part"
    )  # no leg on the middle
    behind = _bodied((-2, 4, -16), (2, 8, -10))
    assert jp.name_parts(*behind, namer=None) == ["Body", "Tail"]
    assert jp.name_parts(*behind, namer=says([0.5, 0.0, 0.0]))[1] == "Tail"  # not sure enough to overrule
    assert jp.name_parts(*behind, namer=says([3.0, 0.0, 0.0]))[1] == "Mouth"


def test_part_names_typed_by_hand_go_over_the_automatic_ones(tmp_path):
    import json

    import numpy as np

    import join_parts as jp

    v, f = _box((0, 0, 0), (1, 1, 1))
    mesh = _mesh(v, f)
    mesh.part = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3])
    mesh.part_names = ["Body", "Head", "Part at the bottom front", "Tail"]
    typed = tmp_path / "parts.json"
    assert jp.apply_part_names(mesh, typed) == [] and mesh.part_names[1] == "Head"  # no file: nothing changes
    typed.write_text(json.dumps({"head": "Tail", "Tail": "Head", "2": "Body"}), "utf-8")
    assert jp.apply_part_names(mesh, typed) == [
        "Head -> Tail",
        "Tail -> Head",
        "Part at the bottom front -> Body",
    ]
    assert mesh.part_names == ["Body", "Tail", "Body", "Head"]  # swapped, and the third named as the body
    assert mesh.part.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 3, 3]  # so it is part of the body now
    typed.write_text(json.dumps({"Wing": "Fin"}), "utf-8")
    with pytest.raises(ValueError, match="no part is called 'Wing'"):
        jp.apply_part_names(mesh, typed)


def _jointed(boxes):
    """Boxes hung on joints, as a game's reader gives them: (vertices, triangles, the joint of each triangle)."""
    import numpy as np

    verts, faces, joint = [], [], []
    for j, lo, hi in boxes:
        v, f = _box(lo, hi)
        faces += [tuple(i + len(verts) for i in t) for t in f]
        verts += v.tolist()
        joint += [j] * len(f)
    return np.array(verts, float), np.array(faces), np.array(joint)


# root 0 -> hips 1 -> chest 2 -> head 3 -> ears 4, 5; chest -> arms 6, 7; hips -> legs 8, 9 and tail 10 -> its tip 11
_BIPED = [-1, 0, 1, 2, 3, 3, 2, 2, 1, 1, 1, 10]
_BIPED_BOXES = [
    (1, (-3, 4, -2), (3, 7, 2)),
    (2, (-3, 7, -2), (3, 10, 2)),
    (3, (-4, 10, -3), (4, 17, 4)),  # the head carries more surface than any other joint
    (4, (2, 17, 0), (3.5, 20, 1)),
    (5, (-3.5, 17, 0), (-2, 20, 1)),
    (6, (3, 5, -0.5), (4.5, 9, 0.5)),
    (7, (-4.5, 5, -0.5), (-3, 9, 0.5)),
    (8, (1, 0, -1), (2.5, 4, 1)),
    (9, (-2.5, 0, -1), (-1, 4, 1)),
    (10, (-0.5, 5, -6), (0.5, 6, -2)),
    (11, (-0.5, 5, -9), (0.5, 6, -6)),
]


def test_the_skeleton_says_what_is_body_and_what_is_a_limb():
    import numpy as np

    import join_parts as jp

    verts, faces, joint = _jointed(_BIPED_BOXES)
    tri = verts[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    old = jp.limb_groups(_BIPED, joint, area)  # the tree alone: the joint with most surface is body
    assert old[joint == 3][0] == old[joint == 2][0] == 0  # so the head is counted with the body
    read = jp.skeleton_limbs(_BIPED, joint, area, tri)
    limb, limbs = read["limb"], read["limbs"]
    assert limb[0] == limb[1] == limb[2] == 0  # hips and chest are the body: limbs hang off both
    assert len({limb[j] for j in (3, 4, 5, 6, 7, 8, 9, 10)}) == 8  # head, ears, arms, legs, tail
    assert limb[11] == limb[10]  # a limb runs to its end
    assert limbs[limb[8]]["twin"] == limb[9] and limbs[limb[6]]["twin"] == limb[7]  # left and right of a pair
    assert limbs[limb[3]]["twin"] == -1 and limbs[limb[10]]["twin"] == -1
    assert limbs[limb[4]]["on"] == limb[3] and limbs[limb[4]]["direct"]  # the ears are on the head itself
    assert limbs[limb[6]]["on"] == 0
    new = jp.limb_groups(_BIPED, joint, area, tri)
    assert new[joint == 2][0] == 0 and len(set(new.tolist())) == 9


def test_parts_are_named_from_the_skeleton():
    import numpy as np

    import join_parts as jp

    verts, faces, joint = _jointed(_BIPED_BOXES)
    part, names = jp.skeleton_parts(verts, faces, {"parent": _BIPED, "joint": joint})
    said = {int(j): names[part[joint == j][0]] for j in set(joint.tolist())}
    assert said == {1: "Body", 2: "Body", 3: "Head", 4: "Left ear", 5: "Right ear", 6: "Left arm", 7: "Right arm",
                    8: "Left leg", 9: "Right leg", 10: "Tail", 11: "Tail"}  # fmt: skip
    # a triangle of no joint takes a neighbour's part, and a joint list shorter than the triangles is allowed
    loose = joint.copy()
    loose[-1] = -1
    part, names = jp.skeleton_parts(verts, faces, {"parent": _BIPED, "joint": loose})
    assert names[part[-1]] == "Tail"
    again = jp.name_parts(verts, faces, part, skeleton={"parent": _BIPED, "joint": joint[:-12]})
    assert again == names
    # the panels of a skirt stand on the ground in pairs and are no legs; nor are fins arms
    skirt = [b for b in _BIPED_BOXES if b[0] not in (8, 9)]
    skirt += [(8, (1, 0, -2), (1.1, 4, 2)), (9, (-1.1, 0, -2), (-1, 4, 2))]
    verts, faces, joint = _jointed(skirt)
    part, _ = jp.skeleton_parts(verts, faces, {"parent": _BIPED, "joint": joint})
    names = jp.name_parts(verts, faces, part, namer=None, skeleton={"parent": _BIPED, "joint": joint})
    assert names[part[joint == 8][0]].startswith("Part at the bottom")
    assert names[part[joint == 6][0]] == "Left arm"
    assert np.array_equal(jp.name_parts(verts, faces, part), jp.name_parts(verts, faces, part, skeleton=None))


def test_nothing_is_an_arm_or_a_leg_without_a_body():
    import join_parts as jp

    # three balls on a root with no surface, each with a magnet either side (Magneton)
    parent = [-1, 0, 0, 0, 1, 1, 2, 2, 3, 3]
    boxes = []
    for n, (x, y) in enumerate([(-8, 0), (8, 0), (0, 12)]):
        boxes.append((1 + n, (x - 3, y, -3), (x + 3, y + 6, 3)))
        boxes.append((4 + 2 * n, (x + 3, y + 2, -1), (x + 5, y + 4, 1)))
        boxes.append((5 + 2 * n, (x - 5, y + 2, -1), (x - 3, y + 4, 1)))
    verts, faces, joint = _jointed(boxes)
    part, names = jp.skeleton_parts(verts, faces, {"parent": parent, "joint": joint})
    used = [names[p] for p in sorted(set(part.tolist()))]
    assert len(used) == 9 and used.count("Body") == 1  # the largest part is still called the body
    assert all(s == "Body" or s.startswith("Part at the ") for s in used)


def test_many_pairs_on_a_head_are_a_crest_and_not_ears():
    import join_parts as jp

    crest = _BIPED_BOXES + [(12, (2, 17, -2), (3.5, 20, -1)), (13, (-3.5, 17, -2), (-2, 20, -1))]
    verts, faces, joint = _jointed(crest)
    part, names = jp.skeleton_parts(verts, faces, {"parent": [*_BIPED, 3, 3], "joint": joint})
    assert not any("ear" in s for s in names) and names[part[joint == 3][0]] == "Head"


def _slab(lo, hi, base: int = 0):
    """A closed box as (corners, triangles wound outwards), its corners numbered from base."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    verts = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    faces = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    return verts, [tuple(base + c for c in t) for t in faces]


def _body_with_fin(thick: float = 1.0):
    """A 40 mm cube with a 30 x 20 mm fin, `thick` mm through, standing clear of its top."""
    body, faces = _slab((0, 0, 0), (40, 40, 40))
    fin, more = _slab((5, 41, 20), (35, 61, 20 + thick), 8)
    return _mesh(body + fin, faces + more)


def test_a_thin_part_is_a_sheet_and_a_thick_one_is_not():
    import numpy as np

    import join_parts as jp

    sheet = jp.thin_sheets(_body_with_fin(1.0))
    assert sorted(np.unique(sheet).tolist()) == [-1, 0, 1]  # one sheet: a front and a back
    assert (sheet == 0).sum() == 2 and (sheet == 1).sum() == 2 and (sheet[:12] == -1).all()
    assert (jp.thin_sheets(_body_with_fin(4.0)) == -1).all()  # a fin with real volume is left alone
    # a thin tube wrapped round on itself is no sheet to fold over: its sides do not face one way
    ring = [(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * np.pi, 13)[:-1]]
    verts = [(r * x, y, r * z) for r in (20.0, 21.0) for y in (0.0, 30.0) for x, z in ring]
    faces = []
    for k in range(12):
        n = (k + 1) % 12
        faces += [(24 + k, 36 + k, 36 + n), (24 + k, 36 + n, 24 + n)]  # outside
        faces += [(k, n, 12 + n), (k, 12 + n, 12 + k)]  # inside
        faces += [(k, 24 + k, 24 + n), (k, 24 + n, n), (12 + k, 12 + n, 36 + n), (12 + k, 36 + n, 36 + k)]
    assert (jp.thin_sheets(_mesh(verts, faces)) == -1).all()


def test_a_sheet_is_one_piece_folded_over_with_tabs_only_at_its_root(tmp_path):
    import json

    import numpy as np

    import assemble
    import join_parts as jp
    import unfold as uf

    mesh = jp.sheet_roots(jp.seal_sheets(_body_with_fin(1.0)))
    assert mesh.sheet is not None and jp.open_edges(mesh.faces) == (
        0,
        0,
    )  # the rim wall is gone, the fin closed
    fin = mesh.sheet >= 0
    assert len(mesh.sheet_root) == 1 and len(mesh.sheet_seat) == 1  # held by the rim edge nearest the body
    assert all(not fin[f] for ends in mesh.sheet_seat.values() for f, _ in ends)
    pos, island, folded, edges = uf.unfold(mesh, (180, 267), 40, False, weights=uf.HAND_WEIGHTS)
    assert len(set(island[fin].tolist())) == 1 and not set(island[fin].tolist()) & set(island[~fin].tolist())
    over = uf.fold_lines(mesh, folded, edges)
    assert len(over) == 1 and abs(over[0].length - 30) < 1e-6  # folded along its longest straight edge
    rim = uf.rim_edges(mesh, island, folded, edges)
    assert len(rim) == 3
    # the back is the front's mirror image across the fold: the two cover the same area, side by side
    front, back = pos[mesh.sheet == 0].reshape(-1, 2), pos[mesh.sheet == 1].reshape(-1, 2)
    a, b = pos[over[0].f, over[0].kf], pos[over[0].f, (over[0].kf + 1) % 3]
    n = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a)
    across, along = (front - a) @ n, (back - a) @ n
    assert (
        abs(abs(across).max() - 20) < 1e-4
        and abs(abs(along).max() - 20) < 1e-4
        and across.sum() * along.sum() < 0
    )
    flaps = uf.make_flaps(mesh, pos, island, folded, edges, 5.0)
    on_fin = [fl for fl in flaps if fin[fl["face"]]]
    assert len(on_fin) == 2 and all(fl.get("root") for fl in on_fin) and on_fin[0]["id"] == on_fin[1]["id"]
    net = uf.net_dict(mesh, pos, island, folded, edges, flaps)
    assert len(net["fold_over"]) == 1 and sum(1 for e in net["edges"] if e.get("rim")) == 3
    order = assemble.build_order(net)
    assert order["order"][-1] == net["fold_over"][0]  # glued on last
    assert net["fold_over"][0] not in [p for p, _ in order["plug pieces"]]  # and it closes no hole
    sim = assemble.simulate(net)
    assert sim["closure gap max mm"] < 0.01 and sim["cuts without a tab %"] == 0.0
    assert sim["distance from intended model mm (rms)"] < 0.01 and sim["fold-over pieces"] == 1
    import eval_unfold as ev

    assert ev.net_metrics(mesh, pos, island, folded, edges, tabs=True)["fold-over pieces"] == 1
    stats = uf.run(mesh, tmp_path, "fin", uf.PAGES["a4"], 15.0, 40, 5.0, 50, False, weights=uf.HAND_WEIGHTS)
    assert stats["fold_over_pieces"] == 1 and not stats["build_warnings"]
    text = (tmp_path / "fin_instructions.txt").read_text("utf-8")
    assert (
        "fold it over along the blue dashed line" in text
        and "along the blue line with the same number" in text
    )
    assert json.loads((tmp_path / "fin_unfold.json").read_text("utf-8"))["fold_over"] == net["fold_over"]
    read = pdo.parse(
        (tmp_path / "fin.pdo").read_bytes()
    )  # in the Pepakura file: an ordinary piece with a fold
    assert any("fold over" in " ".join(t["lines"]) for t in read["unfold"]["texts"])
    # a mesh with no sheets is unfolded as it always was
    plain = _body_with_fin(4.0)
    assert jp.seal_sheets(plain).sheet is None


def test_a_card_is_lifted_trimmed_at_the_body_and_put_back_with_a_back():
    import numpy as np

    import join_parts as jp

    body, faces = _slab((0, 0, 0), (40, 40, 40))
    card = [
        (10, 30, 20),
        (30, 30, 20),
        (30, 70, 20),
        (10, 70, 20),
    ]  # a quad drawn once, its foot inside the cube
    mesh = _mesh(body + card, faces + [(8, 9, 10), (8, 10, 11)])
    rest, cards, turned = jp.lift_cards(mesh, 100.0)
    assert len(rest.faces) == 12 and len(cards) == 1 and turned == 0 and len(cards[0]["faces"]) == 2
    out, count = jp.add_cards(rest, cards, 100.0)
    assert count == 1 and out.sheet is not None and (out.sheet[:12] == -1).all()
    front = out.verts[out.faces[out.sheet == 0]]
    area = np.linalg.norm(np.cross(front[:, 1] - front[:, 0], front[:, 2] - front[:, 0]), axis=1).sum() / 2
    assert abs(area - 20 * 30) < 1e-6 and front[:, :, 1].min() > 40 - 1e-6  # only what stands out of the cube
    back = out.verts[out.faces[out.sheet == 1]]
    assert (
        abs(
            np.linalg.norm(np.cross(back[:, 1] - back[:, 0], back[:, 2] - back[:, 0]), axis=1).sum() / 2
            - area
        )
        < 1e-6
    )
    assert (
        max(len(u) for u in jp.edge_users(out.faces).values()) == 2
    )  # front and back share only their outline
    root = np.array(
        [out.verts[list(key)] for key in out.sheet_root]
    )  # where it was trimmed: along the cube's top
    assert (
        np.allclose(root[:, :, 1], 40)
        and abs(np.linalg.norm(root[:, 1] - root[:, 0], axis=1).sum() - 20) < 1e-6
    )
    # a card too small to fold over stays where it is
    assert jp.lift_cards(mesh, 5000.0)[1] == []


def _seated(seats, piece_of=(0, 0), scale: float = 1.0):
    """A flat 60 mm square of two triangles with loose cards whose roots sit on it: the mesh, its net
    laid as it lies, and the cards' root tabs. seats = [((face, x, y), (face, x, y))], one a card; a
    card is a triangle of its own, printed far off. piece_of = the piece of each of the square's two."""
    import numpy as np

    import unfold as uf

    verts: list[tuple[float, float, float]] = [(0, 0, 0), (60, 0, 0), (60, 60, 0), (0, 60, 0)]
    faces = [(0, 1, 2), (0, 2, 3)]
    island, flaps, seat = list(piece_of), [], {}
    for n, ends in enumerate(seats):
        base = len(verts)
        verts += [(200, 20.0 * n, 0), (210, 20.0 * n, 0), (205, 20.0 * n + 8, 0)]
        faces.append((base, base + 1, base + 2))
        island.append(10 + n)
        flaps.append({"id": 100 + n, "face": len(faces) - 1, "k": 0, "poly": None, "mate": None, "root": True,
                      "other": len(faces) - 1})  # fmt: skip
        rows = []
        for f, x, y in ends:  # where the end lies in its triangle, as three weights
            a, b, c = (np.array(verts[i][:2], float) for i in faces[f])
            w = np.linalg.solve(np.array([[a[0] - c[0], b[0] - c[0]], [a[1] - c[1], b[1] - c[1]]]),
                                np.array([x, y]) - c)  # fmt: skip
            rows.append((f, (float(w[0]), float(w[1]), float(1 - w[0] - w[1]))))
        seat[(base, base + 1)] = rows
    v, f = np.array(verts, float), np.array(faces)
    mesh = uf.Mesh(v / scale, f, np.zeros((len(f), 3, 2)), np.zeros(len(f), int), [None], [(200, 30, 30)],
                   scale=scale, sheet_seat=seat)  # fmt: skip
    return mesh, v[f][:, :, :2].copy(), np.array(island), flaps


def test_the_numbers_of_the_lines_sheets_are_glued_along_never_lie_on_each_other():
    import numpy as np
    from PIL import Image

    import unfold as uf

    k = 4.0

    def to_px(isl, pts):
        return np.asarray(pts, float) * k

    def clash(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    # eight cards rooted on one spot, as a tail's feathers are, and one with room to itself
    crowd = [((0, 40 + 0.4 * i, 12 + 0.3 * i), (0, 46 + 0.3 * i, 14 + 0.4 * i)) for i in range(8)]
    mesh, pos, island, flaps = _seated([*crowd, ((1, 8, 40), (1, 26, 44))])
    place = {int(i): (None, None, 0) for i in island}
    strokes = uf.seat_strokes(mesh, pos, island, flaps, to_px, k)
    assert sorted(s["id"] for s in strokes) == list(range(100, 109)) and {s["piece"] for s in strokes} == {0}
    number = (30 * k, 30 * k, 36 * k, 36 * k)  # the piece's own number is there already
    taken = {0: [number]}
    page = [Image.new("RGB", (300, 300), (200, 30, 30))]
    rows = uf.write_seats(page, strokes, pos, island, to_px, place, taken, k)
    assert sorted(r["id"] for r in rows) == list(range(100, 109))  # each asked for is answered for
    assert all(r["how"] != "none" for r in rows)
    assert {r["how"] for r in rows if r["id"] == 108} == {"beside"}
    assert sum(r["how"] == "grouped" for r in rows) >= 4  # the crowd shares a list of numbers
    boxes = sorted({r["box"] for r in rows})
    assert len(boxes) < 9 and all(b in taken[0] for b in boxes)  # and what was written is kept clear of
    assert not any(clash(a, b) for i, a in enumerate(boxes) for b in boxes[i + 1 :])
    assert not any(clash(a, number) for a in boxes)
    assert all(b[0] >= 0 and b[1] >= 0 and b[2] <= 60 * k and b[3] <= 60 * k for b in boxes)
    lone = next(r["box"] for r in rows if r["id"] == 108)
    assert not any(
        ((s["pts"] > lone[:2]) & (s["pts"] < lone[2:])).all(1).any() for s in strokes
    )  # nor on a line
    white = np.asarray(page[0])[round(lone[1]) : round(lone[3]), round(lone[0]) : round(lone[2])]
    assert (white.min(2) > 240).any() and (white[..., 2] > 180).any()  # blue, with white round it

    # a number with no room on its piece is not written on another: the caller is told
    full = {0: [(0, 0, 60 * k, 60 * k)]}
    rows = uf.write_seats([page[0].copy()], strokes, pos, island, to_px, place, full, k)
    assert len(rows) == 9 and all(r["how"] == "none" and r["box"] is None for r in rows) and len(full[0]) == 1


def test_a_seat_line_keeps_to_its_piece_and_to_the_length_of_the_root():
    import numpy as np

    import unfold as uf

    k = 4.0

    def to_px(isl, pts):
        return np.asarray(pts, float) * k

    def length(s):
        return sum(float(np.linalg.norm(b - a)) for a, b, _ in s["segs"]) / k

    # the square's two triangles are two pieces: a root across the cut is a stroke on each, up to the cut
    mesh, pos, island, flaps = _seated([((0, 40, 10), (1, 20, 50))], piece_of=(0, 1))
    strokes = uf.seat_strokes(mesh, pos, island, flaps, to_px, k)
    assert sorted(s["piece"] for s in strokes) == [0, 1] and {s["id"] for s in strokes} == {100}
    for s in strokes:
        assert uf._inside(s["pts"], to_px(s["piece"], pos[island == s["piece"]])).all()
        assert abs(length(s) - 10 * 5**0.5) < 0.5 and not s["segs"][0][2]  # (40,10) and (20,50) to (30,30)
    # on one piece the line is whole; a root next to no length still shows
    mesh, pos, island, flaps = _seated([((0, 40, 10), (1, 20, 50)), ((0, 50, 20), (0, 50, 20))])
    whole, dot = uf.seat_strokes(mesh, pos, island, flaps, to_px, k)
    assert abs(length(whole) - 20 * 5**0.5) < 0.5 and len(whole["segs"]) == 1
    assert abs(length(dot) - uf.SEAT_MM[0]) < 0.01
    # ends further apart on the sheet than the root is long (a cut runs between): two strokes, neither
    # longer than the root, each broken off where it stops inside the piece
    mesh, pos, island, flaps = _seated([((0, 40, 10), (1, 20, 50))], scale=0.2)
    mesh.verts *= 0.3  # in space the two ends are a third as far apart
    far = uf.seat_strokes(mesh, pos, island, flaps, to_px, k)
    assert len(far) == 2 and all(abs(length(s) - 6 * 5**0.5) < 0.5 and s["segs"][0][2] for s in far)
    assert uf._runs([324, 322, 323, 330]) == "322-324, 330"


def test_colour_runs_past_an_outline_without_white_streaks():
    import numpy as np

    import unfold as uf

    mesh, pos, island, _ = _seated([])
    r = np.array([[np.cos(0.3), -np.sin(0.3)], [np.sin(0.3), np.cos(0.3)]])
    place = {0: (r, np.array([60.0, 40.0]), 0)}
    page = np.asarray(uf.render(mesh, pos, island, set(), [], [], place, 1, (160, 140), 150)[0])
    red = (page[..., 0] > 150) & (page[..., 1] < 80)
    ink = np.argwhere(red)
    assert (
        red.sum() > (60 + 2 * uf.BLEED_MM) ** 2 * (150 / 25.4) ** 2 * 0.97
    )  # the square and its bleed, whole
    inner = page[ink[:, 0].min() + 2 : ink[:, 0].max() - 1, ink[:, 1].min() + 2 : ink[:, 1].max() - 1]
    rows = [row for row in (inner.min(2) > 240) if not row.all()]
    assert all(np.diff(np.flatnonzero(np.diff(row.astype(int)))).size <= 1 for row in rows)  # no stripes


def test_goes_here_keeps_off_a_fold_line_when_a_spot_nearby_is_clear():
    import numpy as np

    import unfold as uf

    assert (
        uf._crossed((0, 0, 10, 10), np.array([[[-5, 5], [15, 5]], [[-5, 20], [15, 20]], [[5, -5], [5, 3]]]))
        == 2
    )
    assert uf._crossed((0, 0, 10, 10), np.zeros((0, 2, 2))) == 0


def test_the_instructions_say_which_piece_a_sheet_s_line_is_on(tmp_path):
    import json

    import join_parts as jp
    import unfold as uf

    mesh = jp.sheet_roots(jp.seal_sheets(_body_with_fin(1.0)))
    uf.run(mesh, tmp_path, "fin", uf.PAGES["a4"], 15.0, 40, 5.0, 50, False, weights=uf.HAND_WEIGHTS)
    net = json.loads((tmp_path / "fin_unfold.json").read_text("utf-8"))
    assert (
        len(net["seats"]) == 1
        and net["seats"][0]["printed"]
        and net["seats"][0]["sheet"] == net["fold_over"][0]
    )
    text = (tmp_path / "fin_instructions.txt").read_text("utf-8")
    assert (
        "The line is on piece" in text and "Thin pieces are glued onto this one along its blue lines" in text
    )
    assert "No room" not in text
    net["seats"][0]["printed"] = False  # had a page had no room for the number, the piece's step says so
    import instructions

    rows = instructions.build_steps(net)
    text = instructions.instructions_text(net, "fin", rows)
    tab = net["seats"][0]["id"]
    assert f"No room on the page to print {tab} beside its line here" in text
    assert f"No room to print the number beside the line: {tab} on piece" in text


def test_an_archive_model_is_held_out_in_the_fold_its_id_hashes_to(tmp_path):
    import json

    import eval_unfold as ev

    assert [ev.fold_of(str(i), 5) for i in range(6)] == [4, 3, 2, 1, 3, 1]  # the same on every machine
    assert ev.fold_of("2680643689377828625") == 4
    model = {"mean": [0.0], "std": [1.0], "coef": [1.0], "intercept": 0.0}
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model), "utf-8")
    held = {"folds": 3, "of": ev.model_key(model), "models": [dict(model, coef=[float(k)]) for k in range(3)]}
    written = ev.write_fold_models(path, held)
    assert written == ev.folds_file(path) and written.name == "model_folds.json.gz"
    first = written.read_bytes()
    assert ev.write_fold_models(path, held).read_bytes() == first  # no date in it: the same bytes again
    assert ev.held_out_model("abc", path)["coef"] == [float(ev.fold_of("abc", 3))]
    other = tmp_path / "other.json"  # fold models of another seam model are refused
    other.write_text(json.dumps(dict(model, coef=[9.0])), "utf-8")
    ev.write_fold_models(other, held)
    with pytest.raises(ValueError):
        ev.fold_models(other)
    with pytest.raises(FileNotFoundError):
        ev.fold_models(tmp_path / "none.json")


def test_the_fold_models_in_the_repository_belong_to_the_seam_model_in_use():
    import json

    import eval_unfold as ev
    import unfold as uf

    models = ev.fold_models()  # raises if they were fitted for another model than scripts/seam_model.json
    assert len(models) == ev.FOLDS
    assert all(len(m["mean"]) == len(uf.FEATURES) and m["trees"]["feature"] for m in models)
    keys = {ev.model_key(m) for m in models}
    assert len(keys) == ev.FOLDS  # five different fits, none of them the model fitted on everything
    assert ev.model_key(json.loads(uf.SEAM_MODEL.read_text("utf-8"))) not in keys


def test_a_slit_can_count_as_part_of_a_cut():
    import fit_seam_model as fs
    import unfold as uf

    mesh = _cube()
    edges, _ = uf.find_edges(mesh)
    mesh.designer_fold = {e.key for e in edges} - {edges[0].key}  # one piece, with one cut inside it
    soft = fs.labels(mesh, edges, "pieces", 0.25)
    assert soft[0] == 0.25 and soft.sum() == 0.25
    assert fs.labels(mesh, edges, "pieces", 1.0).tolist() == fs.labels(mesh, edges, "cuts").tolist()


def _ball():
    """A ball of 80 triangles whose left half is the mirror image of its right half."""
    import math

    import numpy as np

    v = [(0.0, 40.0, 0.0), (0.0, -40.0, 0.0)]
    rings = []
    for lat in (45, 0, -45):
        r, y = 40 * math.cos(math.radians(lat)), 40 * math.sin(math.radians(lat))
        rings.append([len(v) + k for k in range(8)])
        v += [
            (r * math.sin(math.radians(22.5 + 45 * k)), y, r * math.cos(math.radians(22.5 + 45 * k)))
            for k in range(8)
        ]
    faces = [(0, rings[0][k], rings[0][(k + 1) % 8]) for k in range(8)]
    faces += [(1, rings[2][(k + 1) % 8], rings[2][k]) for k in range(8)]
    for upper, lower in zip(rings, rings[1:], strict=False):
        for k in range(8):
            a, b, c, d = upper[k], upper[(k + 1) % 8], lower[(k + 1) % 8], lower[k]
            mid = len(v)
            x, y, z = np.mean([v[a], v[b], v[c], v[d]], axis=0).tolist()
            v.append((x, y, z))
            faces += [(a, d, mid), (d, c, mid), (c, b, mid), (b, a, mid)]
    return _mesh(v, faces)


def test_a_fold_whose_twin_cannot_follow_is_taken_back():
    import math

    import assemble
    import unfold as uf

    def alike(net) -> float:
        _, _, folded, edges = net
        twin = uf.mirror_edges(mesh, edges)
        assert len(twin) > 0.9 * len(edges)
        return sum((key in folded) == (other in folded) for key, other in twin.items()) / len(twin)

    mesh = _ball()
    loose = uf.unfold(mesh, (190, 277), 12, False, weights=uf.HAND_WEIGHTS)
    strict = uf.unfold(mesh, (190, 277), 12, False, weights=uf.HAND_WEIGHTS, mirror_wait=math.inf)
    assert alike(strict) >= alike(loose) and alike(strict) > 0.95
    pos, island, folded, edges = strict  # and taking joins back has left a net that still folds up
    assert len(folded) == len(mesh.faces) - len(set(island.tolist()))
    sim = assemble.simulate(uf.net_dict(mesh, pos, island, folded, edges, uf.make_flaps(mesh, *strict, 5.0)))
    assert sim["closure gap max mm"] < 1e-2 and sim["distance from intended model mm (rms)"] < 1e-2


def test_a_second_ranking_chooses_the_fold_between_two_pieces():
    import unfold as uf

    mesh = _ball()
    edges, _ = uf.find_edges(mesh)
    feats = uf.edge_features(mesh, edges)
    flat = {"mean": [0.0] * feats.shape[1], "std": [1.0] * feats.shape[1], "coef": [0.0] * feats.shape[1],
            "intercept": 0.0}  # fmt: skip
    # the fifth measure is "log length": of the edges between two pieces, the shortest is folded
    by_length = dict(flat, coef=[0.0] * 4 + [1.0] + [0.0] * (feats.shape[1] - 5))

    def net(second):
        return uf.unfold(mesh, (190, 277), 12, False, seam_model=flat, mirror=False, slit_penalty=1e-9,
                         branch_penalty=0.0, fold_model=second)  # fmt: skip

    plain, led = net(None), net(by_length)
    for _, island, folded, _ in (plain, led):
        assert len(folded) == len(mesh.faces) - len(set(island.tolist()))
    length = {e.key: e.length for e in edges}

    def mean(net) -> float:
        return sum(length[k] for k in net[2]) / len(net[2])

    assert mean(led) < mean(plain)  # the folds are on shorter edges where there was a choice


def test_a_pepakura_file_never_has_three_triangles_on_an_edge_or_two_facing_opposite_ways():
    from collections import Counter
    from types import SimpleNamespace

    import numpy as np

    import pdo

    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [1, 1, 0]], float)
    # triangles 0, 1 and 2 all use the edge 0-1; triangle 3 walks the edge 1-2 the way triangle 0 does
    f = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4], [1, 2, 5]])
    edge = SimpleNamespace(f=0, kf=0, g=1, kg=0, key=(0, 1))
    island = np.array([0, 0, 1, 2])
    verts, faces, folds = pdo.two_faces_an_edge(v, f, [edge], {(0, 1)}, island)
    assert folds == {(0, 0): (1, 0), (1, 0): (0, 0)}  # the fold is kept
    assert np.allclose(verts[faces], v[f])  # every triangle is where it was
    walked = Counter((int(t[k]), int(t[(k + 1) % 3])) for t in faces for k in range(3))
    assert max(walked.values()) == 1  # no edge is walked the same way twice
    used = Counter(tuple(sorted(key)) for key in walked)
    assert max(used.values()) <= 2 and used[tuple(sorted((int(faces[0, 0]), int(faces[0, 1]))))] == 2

    whole = np.array([[0, 1, 2], [1, 0, 3]])  # nothing wrong: comes back as it was
    same_v, same_f, _ = pdo.two_faces_an_edge(v, whole, [edge], {(0, 1)}, np.array([0, 0]))
    assert same_v is v and same_f is whole


def test_the_stadium_colour_shift_turns_hue_saturation_and_lightness_as_the_game_does():
    import numpy as np

    import stadium

    red, grey = [1.0, 0.0, 0.0], [0.5, 0.5, 0.5]
    out = stadium.shift_colours(np.array([red, grey]), 120 * 64, 0, 0, None)  # hue is in 64ths of a degree
    assert np.allclose(out, [[0, 1, 0], grey], atol=1e-5)  # red a third of the way round is green
    assert np.allclose(stadium.shift_colours(np.array([red]), -120 * 64, 0, 0, None), [[0, 0, 1]], atol=1e-5)
    assert np.allclose(stadium.shift_colours(np.array([red]), 0, -8, 0, None), [grey], atol=1e-5)
    pale = stadium.shift_colours(np.array([[0.5, 0.25, 0.25]]), 0, 4, 0, None)[0]
    assert pale[0] > 0.5 and pale[1] < 0.25 and abs(pale[0] + pale[1] - 0.75) < 1e-5  # stronger, as light
    every = np.array([[r, g, b] for r in range(32) for g in range(0, 32, 3) for b in range(0, 32, 5)]) / 31
    back = stadium.shift_colours(every, 0, 0, 0, None)
    assert np.array_equal((back * 31 + 0.5).astype(int), (every * 31 + 0.5).astype(int))  # no shift
    curves = np.zeros((16, 256), ">u2")
    curves[15] = 65535  # lightness step 8: everything as light as can be
    curves[0] = np.arange(256) * 257  # step -8, here a curve that changes nothing
    assert np.allclose(stadium.shift_colours(np.array([red]), 0, 0, 8, curves), [[1, 1, 1]], atol=1e-5)
    assert np.allclose(stadium.shift_colours(np.array([red, grey]), 0, 0, -8, curves), [red, grey], atol=0.01)


def _stadium_rom_with_shinies():
    """A ROM image of zeros with a species table and a one-record-short archive of painted shinies."""
    import stadium

    rom = bytearray(stadium.SPECIES_TABLE + 16 * 253)

    def rule(species, raw):
        at = stadium.SPECIES_TABLE + 16 * (species - 1) + 4
        rom[at : at + 4] = raw

    rule(6, struct.pack(">hbb", 120 * 64, 0, 0))
    rule(130, b"\xff\xff\xff\xff")
    rule(201, struct.pack(">hbb", -64, 2, -3))
    rule(25, struct.pack(">hbb", 640, 0, 1))
    block = struct.pack(">16H", *([0x07C1] * 16))  # sixteen green texels
    at = stadium.SHINY_ARCHIVE
    rom[at : at + 16] = struct.pack(">IIII", 0xEF, 0, 0, 131)
    rom[at + 16 + 16 * 130 : at + 24 + 16 * 130] = struct.pack(">II", 16 + 16 * 131, len(block))
    rom[at + 16 + 16 * 131 : at + 16 + 16 * 131 + len(block)] = block
    return bytes(rom), block


def test_a_stadium_shiny_is_a_shift_or_a_painted_set_or_nothing():
    import stadium

    rom, _ = _stadium_rom_with_shinies()
    assert stadium.shiny_rule(rom, 6) == (120 * 64, 0, 0)
    assert stadium.shiny_rule(rom, 130) == "painted"
    assert stadium.shiny_rule(rom, 7) is None  # all zero: the shiny looks the same
    assert stadium.shiny_rule(rom, 260) == stadium.shiny_rule(rom, 201) == (-64, 2, -3)  # Unown's shapes
    assert stadium.shiny_rule(rom, 279) == stadium.shiny_rule(rom, 25)
    assert stadium.shiny_rule(rom, 0) is None and stadium.shiny_rule(rom, 300) is None


def test_stadium_shiny_pictures_are_shifted_texel_by_texel_or_swapped_whole():
    import stadium

    rom, block = _stadium_rom_with_shinies()
    model = stadium.Model.__new__(stadium.Model)
    red, clear, ia = 0xF801, 0xF800, 0x80FF
    model.d = bytes(0x40) + struct.pack(">16H", *([red, clear] * 8)) + struct.pack(">4H", ia, ia, red, clear)
    model.tex_recs = [(0, 2, 4, 4, 0x40), (3, 2, 2, 1, 0x60)]  # an RGBA16 picture and a light-and-dark one
    model.palettes = [(0x64, 2)]
    model.species = 6
    out = stadium.shiny_image(rom, 6, model)
    assert out is not None and len(out) == len(model.d)
    green = 0x07C1
    assert struct.unpack_from(">16H", out, 0x40) == (green, clear) * 8  # see-through texels are left alone
    assert struct.unpack_from(">4H", out, 0x60) == (ia, ia, green, clear)  # the palette turns, grey stays
    model.species = 130
    painted = stadium.shiny_image(rom, 130, model)
    assert painted is not None and painted[0x40:0x60] == block  # the painted set, over the pictures
    assert stadium.shiny_image(rom, 129, model) is None  # painted, but nothing in that record
    model.species = 7
    assert stadium.shiny_image(rom, 7, model) is None


def _pdf(data: bytes) -> list[tuple[bytes, bytes | None]]:
    """The objects of a PDF as pdfpage writes it, (dictionary, unpacked stream), in the order of
    its table: fails where the table does not point at them."""
    import re
    import zlib

    assert data[:5] == b"%PDF-" and data.rstrip().endswith(b"%%EOF")
    start = re.search(rb"startxref\s+(\d+)", data)
    assert start is not None
    table = data[int(start.group(1)) :]
    assert table[:4] == b"xref"
    objects = []
    for n, at in enumerate(re.findall(rb"(\d{10}) 00000 n ", table), 1):
        head = b"%d 0 obj\n" % n
        body = data[int(at) :]
        assert body[: len(head)] == head
        body = body[len(head) :]
        cut = body.find(b"stream\n")
        if 0 <= cut < body.index(b"endobj"):  # a dictionary and then its stream
            length = re.search(rb"/Length (\d+)", body[:cut])
            assert length is not None
            raw = body[cut + 7 : cut + 7 + int(length.group(1))]
            assert body[cut + 7 + len(raw) :].startswith(b"\nendstream")
            objects.append((body[:cut], zlib.decompress(raw) if b"/FlateDecode" in body[:cut] else raw))
        else:
            objects.append((body[: body.index(b"\nendobj")], None))
    return objects


def _textured_tower():
    import numpy as np
    from PIL import Image

    mesh = _tower()
    rng = np.random.default_rng(3)
    red = Image.fromarray(rng.integers(120, 255, (8, 8, 3)).astype(np.uint8))
    blue = Image.fromarray(rng.integers(0, 120, (4, 16, 3)).astype(np.uint8))
    mesh.textures, mesh.colors = [red, blue, red.copy()], [(200, 60, 60), (60, 60, 200), (200, 60, 60)]
    mesh.mats = np.arange(len(mesh.faces)) % 3
    mesh.uvs = rng.random((len(mesh.faces), 3, 2)) * 1.5  # some run over the texture's edge: it repeats
    return mesh


def test_a_vector_page_parses_carries_its_text_and_holds_each_texture_once(tmp_path):
    import json
    import re
    from typing import Any

    import numpy as np

    import pdfpage
    import unfold as uf

    mesh = _textured_tower()
    args = (mesh, tmp_path, "tower", uf.PAGES["a4"], uf.MARGIN_MM, 40, 5.0, 60, False)
    kw: dict[str, Any] = {"tri_per_piece": 5.0, "weights": uf.HAND_WEIGHTS, "part_penalty": 9.0}
    stats = uf.run(
        *args, cover={"title": "Tower (test)", "by": "nobody"}, variants={"shiny": mesh.textures}, **kw
    )
    net = json.loads((tmp_path / "tower_unfold.json").read_text("utf-8"))
    data = (tmp_path / "tower.pdf").read_bytes()
    objects = _pdf(data)
    heads = [h for h, _ in objects]
    assert b"/Count %d " % (stats["pages"] + 1) in heads[1]  # a cover and the pages
    pages = [h for h in heads if b"/Type /Page " in h]
    assert len(pages) == stats["pages"] + 1 and all(b"/MediaBox [0 0 595.276 841.89]" in h for h in pages)
    # each texture once however many materials and triangles show it, exactly as it is
    pictures = [(h, s) for h, s in objects if b"/Subtype /Image" in h]
    assert len(pictures) == 2 and sorted(s or b"" for _, s in pictures) == sorted(
        t.tobytes() for t in mesh.textures[:2]
    )
    content = b"\n".join(
        s for h, s in objects if s is not None and b"/Type" not in h and b"/Length1" not in h
    )
    assert content.count(b" Do Q") >= len(mesh.faces)  # every triangle shows its texture, through a clip
    assert content.count(b" W n ") >= len(mesh.faces) and b" re f" not in content
    # the words are text, each once to a reader: the white rim round a word is marked as no text of its own
    shown = re.sub(rb"/Span <</ActualText \(\)>> BDC.*?EMC", b"", content, flags=re.S)
    words = [w.decode("latin-1") for w in re.findall(rb"\((.*?)\) Tj", shown)]
    assert "Tower \\(test\\)" in words and "nobody" in words
    steps = [str(n + 1) for n in range(stats["pieces"])]
    assert all(words.count(n) >= 1 for n in steps) and words.count("Head goes here") == len(net["goes_here"])
    assert any(b"/FontFile2" in h or b"/BaseFont /Helvetica" in h for h in heads)
    assert b" d\n" in content and b" c h" in content  # dashes are a dash pattern, a number's ring is curves
    # without fold lines the pieces are named; the shiny pages are the same pages
    bare = b"\n".join(s for _, s in _pdf((tmp_path / "tower_lineless.pdf").read_bytes()) if s is not None)
    assert b"(Head) Tj" in bare and b"(Head) Tj" not in content
    assert len(_pdf((tmp_path / "tower_shiny.pdf").read_bytes())) == len(objects)
    first = (tmp_path / "tower_page1.png").read_bytes()
    # as pictures, when asked: one image a page and no text, and the same first page as a picture
    uf.run(*args, raster=True, **kw)
    flat = (tmp_path / "tower.pdf").read_bytes()
    assert (
        flat[:4] == b"%PDF" and b"/Font" not in flat and (tmp_path / "tower_page1.png").read_bytes() == first
    )
    # the page is laid out by the same code either way: with a document the pictures are the same
    pos, island, folded, edges = uf.unfold(mesh, (170, 257), 40, False, **kw)
    flaps = uf.make_flaps(mesh, pos, island, folded, edges, 5.0)
    place, count = uf.layout(pos, island, flaps, uf.PAGES["letter"], uf.MARGIN_MM)
    draw = (mesh, pos, island, folded, edges, flaps, place, count, uf.PAGES["letter"], 60)
    doc = pdfpage.Document(uf.PAGES["letter"], 60, "tower")
    both = uf.render(*draw, doc=doc)
    assert [im.tobytes() for im in both] == [im.tobytes() for im in uf.render(*draw)]
    assert uf.render(*draw, doc=pdfpage.Document(uf.PAGES["letter"], 60), raster=False) == []
    assert any(b"/MediaBox [0 0 612 792]" in h for h, _ in _pdf(doc.write()))
    # a triangle that shows one point of its texture is that colour, with no image to place
    flat_uv = pdfpage.Document((100, 100), 72)
    sheet = flat_uv.canvas()
    sheet.triangle(np.array([[10, 10], [60, 10], [10, 60.0]]), flat_uv.image(mesh.textures[0]), np.full((3, 2), 2.5),
                   (0, 0, 0), (True, False, False), 1.2)  # fmt: skip
    assert b" Do" not in sheet.content() and sheet.content().count(b" re f") == 2  # itself and its bleed


def test_goes_here_and_seat_numbers_are_typed_into_the_pepakura_file(tmp_path):
    import json

    import join_parts as jp
    import pdo
    import unfold as uf

    mesh = _tower()
    page = uf.PAGES["a4"]
    uf.run(mesh, tmp_path, "tower", page, uf.MARGIN_MM, 40, 5.0, 60, False, tri_per_piece=5.0,
           weights=uf.HAND_WEIGHTS, part_penalty=9.0)  # fmt: skip
    net = json.loads((tmp_path / "tower_unfold.json").read_text("utf-8"))
    read = pdo.parse((tmp_path / "tower.pdo").read_bytes())
    notes = [t for t in read["unfold"]["texts"] if t["font_size"] == pdo.NOTE_SIZE]
    assert net["goes_here"] and all(m["printed"] for m in net["goes_here"])
    assert [" ".join(t["lines"]) for t in notes] == ["Head goes here"] * len(net["goes_here"])
    room = (page[0] - 2 * (uf.MARGIN_MM - 3), page[1] - 2 * (uf.MARGIN_MM - 3))  # a sheet's printable area
    for t in notes:  # on its own sheet, three millimetres clear of the printable edge, on a piece
        x, y, w, h = t["bbox"]
        assert x % room[0] >= 3.0 - 1e-6 and x % room[0] + w <= room[0] - 3.0 + 1e-6
        assert y % room[1] >= 3.0 - 1e-6 and y % room[1] + h <= room[1] - 3.0 + 1e-6
        cx, cy = x + w / 2, y + h / 2
        assert any(p["bbox"][0] < cx < p["bbox"][0] + p["bbox"][2] and p["bbox"][1] < cy < p["bbox"][1] + p["bbox"][3]
                   for p in read["unfold"]["parts"])  # fmt: skip
    # a note asked for over the edge of its sheet is moved in, on that sheet
    pos, island, folded, edges = uf.unfold(
        mesh, (170, 257), 40, False, tri_per_piece=5.0, weights=uf.HAND_WEIGHTS
    )
    flaps = uf.make_flaps(mesh, pos, island, folded, edges, 5.0)
    place, _ = uf.layout(pos, island, flaps, page, uf.MARGIN_MM)
    asked = [
        {"page": 1, "at": (209.0, 1.0), "lines": ["Left wing goes here"]},
        {"page": 0, "at": (50, 50), "lines": []},
    ]
    again = pdo.parse(
        pdo.write(mesh, pos, island, folded, edges, flaps, place, page, uf.MARGIN_MM, notes=asked)
    )
    (only,) = again["unfold"]["texts"]
    assert only["lines"] == ["Left wing goes here"] and only["bbox"][1] == 3.0
    assert only["bbox"][0] + only["bbox"][2] == 2 * room[0] - 3.0  # the second sheet is beside the first
    # the number of the line a thin sheet is glued along, which a file cannot draw
    fin = jp.sheet_roots(jp.seal_sheets(_body_with_fin(1.0)))
    uf.run(fin, tmp_path, "fin", page, 15.0, 40, 5.0, 50, False, weights=uf.HAND_WEIGHTS)
    seat = json.loads((tmp_path / "fin_unfold.json").read_text("utf-8"))["seats"][0]
    typed = [t["lines"] for t in pdo.parse((tmp_path / "fin.pdo").read_bytes())["unfold"]["texts"]
             if t["font_size"] == pdo.NOTE_SIZE]  # fmt: skip
    assert seat["printed"] and typed == [[str(seat["id"])]]


def test_the_instructions_say_marked_only_where_the_sheet_has_the_words(tmp_path):
    import json
    from typing import Any

    import instructions
    import unfold as uf

    kw: dict[str, Any] = {"tri_per_piece": 5.0, "weights": uf.HAND_WEIGHTS, "part_penalty": 9.0}
    uf.run(_tower(), tmp_path, "tower", uf.PAGES["a4"], uf.MARGIN_MM, 40, 5.0, 60, False, **kw)
    text = (tmp_path / "tower_instructions.txt").read_text("utf-8")
    assert '(marked "Head goes here").' in text and "not marked" not in text
    net = json.loads((tmp_path / "tower_unfold.json").read_text("utf-8"))
    net["goes_here"][0]["printed"] = False  # had the piece had no room for the words: where, in words
    rows = instructions.build_steps(net)
    text = instructions.instructions_text(net, "tower", rows)
    row = next(r for r in rows if r["piece"] == net["goes_here"][0]["piece"])
    ids = row["goes_here_how"]["Head"][1]
    assert ids and f"numbered {instructions._spans(ids)} (not marked: the piece has no room" in text
    cuts = {e["glue_id"] for e in net["edges"] if not e["folded"]}
    assert set(ids) <= cuts  # the numbers are those of the tabs along the join
    del net["goes_here"][0]["printed"]  # a net written before this was recorded says what it always said
    assert "where the piece has room for the words" in instructions.instructions_text(
        net, "tower", instructions.build_steps(net)
    )
    # a tower with little room for the words (how little depends on the font the machine has): the
    # instructions say "marked" only if the sheet has them
    small = _tower(12.0)
    small.part_names = ["Body", "Left wing"]
    stats = uf.run(
        small, tmp_path, "small", uf.PAGES["a4"], uf.MARGIN_MM, 40, 2.0, 60, False, small=(0.0, 0.0), **kw
    )
    net = json.loads((tmp_path / "small_unfold.json").read_text("utf-8"))
    if net.get("goes_here"):  # so short a seam may not be marked at all
        text = (tmp_path / "small_instructions.txt").read_text("utf-8")
        printed = any(m["printed"] for m in net["goes_here"])
        assert ('(marked "' in text) == printed and stats["pieces"]
        if not printed and not any(m.get("printed") is None for m in net["goes_here"]):
            assert "not marked" in text


def test_a_slot_where_cards_cross_is_drawn_when_the_mesh_has_one():
    import numpy as np

    import pdfpage
    import unfold as uf

    mesh = _cube()
    page = uf.PAGES["a4"]
    pos, island, folded, edges = uf.unfold(mesh, (170, 257), 40, False, weights=uf.HAND_WEIGHTS)
    place, count = uf.layout(pos, island, [], page, uf.MARGIN_MM)
    draw = (mesh, pos, island, folded, edges, [], place, count, page, 100)
    plain = uf.render(*draw)
    corners = mesh.verts[mesh.faces[3]]
    ends = (
        corners.mean(0),
        (corners[0] + corners[1]) / 2,
    )  # from the middle of a face to the middle of a side
    red = np.array(uf.SLOT_COLOUR)
    for slots in ({3: [ends]}, [[ends] if i == 3 else [] for i in range(len(mesh.faces))]):
        mesh.sheet_slot = slots
        doc = pdfpage.Document(page, 100)
        cut = uf.render(*draw, doc=doc)
        mine = (np.abs(np.asarray(cut[place[int(island[3])][2]]).astype(int) - red).sum(2) < 30).sum()
        there = (np.abs(np.asarray(plain[place[int(island[3])][2]]).astype(int) - red).sum(2) < 30).sum()
        assert there == 0 and mine > 0.8 * np.linalg.norm(ends[1] - ends[0]) * 100 / 25.4
        stroke = b"%s RG" % " ".join(pdfpage._f(c / 255) for c in red).encode()
        assert sum(stroke in s for _, s in _pdf(doc.write()) if s is not None) == 1
    mesh.sheet_slot = {}
    assert [im.tobytes() for im in uf.render(*draw)] == [im.tobytes() for im in plain]


def _feather(apex, axis, across, length=100.0, half=7.5, start=2.0):
    """A feather drawn as a card of two triangles: from `start` to `length` along axis, `half` wide each way."""
    import numpy as np

    apex, axis, across = (np.asarray(x, float) for x in (apex, axis, across))
    axis, across = axis / np.linalg.norm(axis), across / np.linalg.norm(across)
    verts = np.array([apex + start * axis - half * across, apex + length * axis - half * across,
                      apex + length * axis + half * across, apex + start * axis + half * across])  # fmt: skip
    uvs = np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1]]], float)
    return {"verts": verts, "faces": np.array([[0, 1, 2], [0, 2, 3]]), "uvs": uvs, "back_uvs": uvs.copy(),
            "mats": np.zeros(2, int), "back_mats": np.zeros(2, int), "part": None, "held": set()}  # fmt: skip


def test_feathers_that_cross_at_one_spot_are_made_one_fan():
    import numpy as np

    import join_parts as jp

    # four feathers from one spot, 20 degrees apart, turned 40 degrees about their own middle lines
    # one way and the other in turn: every one passes through its neighbours near the root
    cards = []
    for n, deg in enumerate((-30, -10, 10, 30)):
        axis = np.array([np.sin(np.radians(deg)), 0.0, np.cos(np.radians(deg))])
        flat, tilt = np.cross([0.0, 1.0, 0.0], axis), np.radians(40) * (1 if n % 2 else -1)
        cards.append(_feather((0, 0, 0), axis, np.cos(tilt) * flat + np.sin(tilt) * np.array([0, 1.0, 0])))
    out, made = jp.fan_cards(cards, 1.0)
    assert made == 1 and len(out) == 1
    fan = out[0]
    assert jp.parts(fan["faces"]).max() == 0  # one connected piece
    users = jp.edge_users(fan["faces"])
    assert max(len(u) for u in users.values()) == 2
    for u in users.values():  # and one surface: the two triangles on an edge run along it opposite ways
        if len(u) == 2:
            (i, ki), (j, kj) = u
            assert fan["faces"][i][ki] == fan["faces"][j][(kj + 1) % 3]
    v, f = fan["verts"], fan["faces"]
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    assert (
        area.min() > 1e-6 and 0.6 * 4 * 98 * 15 < area.sum() < 4 * 98 * 15
    )  # each trimmed only near the root
    assert abs(np.linalg.norm(v, axis=1).max() - np.hypot(100, 7.5)) < 1e-6  # every tip where it was
    assert len(fan["held"]) == 1  # glued on by one edge of its narrow end
    # flat, it opens as wide as the feathers stand apart: the angles at the apex side add up
    assert len(fan["uvs"]) == len(f) == len(fan["back_uvs"]) == len(fan["mats"])
    # feathers that do not cross, or too few of them, are left as they are
    apart = [_feather((60.0 * k, 0, 0), (0, 0, 1), (1, 0, 0)) for k in range(4)]
    assert jp.fan_cards(apart, 1.0)[1] == 0 and jp.fan_cards(cards[:2], 1.0)[1] == 0


def test_corners_along_a_side_are_all_used_when_a_polygon_is_cut_into_triangles():
    import numpy as np

    import join_parts as jp

    ring = np.array([[0, 0], [4, 0], [8, 0], [10, 0], [10, 10], [5, 10], [0, 10]], float)
    tris = jp.ears(ring, 1e-9)
    assert {i for t in tris for i in t} == set(range(len(ring))) and len(tris) == len(ring) - 2
    area = sum(
        (ring[b][0] - ring[a][0]) * (ring[c][1] - ring[a][1])
        - (ring[b][1] - ring[a][1]) * (ring[c][0] - ring[a][0])
        for a, b, c in tris
    )
    assert abs(area - 200) < 1e-9


def _two_layers(quads, sheets, turned=()):
    """Thin sheets as a front and a back 0.5 apart: quads = [(x0, x1)] strips 20 long in y at z = 0."""
    import numpy as np

    import unfold as uf

    verts, faces, sheet = [], [], []
    xs = sorted({x for q in quads for x in q})
    for z in (0.0, -0.5):
        verts += [(x, y, z) for x in xs for y in (0.0, 20.0)]
    for n, (x0, x1) in enumerate(quads):
        a, b = 2 * xs.index(x0), 2 * xs.index(x1)
        front = [(a, b, b + 1), (a, b + 1, a + 1)]
        back = [(c + 2 * len(xs), b_ + 2 * len(xs), a_ + 2 * len(xs)) for a_, b_, c in front]
        if n in turned:
            front, back = [t[::-1] for t in front], [t[::-1] for t in back]
        faces += front + back
        sheet += [2 * sheets[n]] * 2 + [2 * sheets[n] + 1] * 2
    f = np.array(faces)
    return uf.Mesh(np.array(verts, float), f, np.zeros((len(f), 3, 2)), np.zeros(len(f), int), [None],
                   [(200, 30, 30)], sheet=np.array(sheet))  # fmt: skip


def test_sheets_that_run_on_into_each_other_are_one_sheet():
    import numpy as np

    import join_parts as jp

    # three boxes of one feather in a row, the middle one inside out, and a fourth standing apart
    mesh = _two_layers([(0, 10), (10, 20), (20, 30), (50, 60)], [0, 1, 2, 3], turned=(1,))
    out = jp.merge_sheets(mesh)
    assert out.sheet is not None
    assert sorted(np.unique(out.sheet).tolist()) == [0, 1, 2, 3]  # two sheets left
    tri = out.verts[out.faces]
    up = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2] > 0
    one = out.sheet // 2 == out.sheet[0] // 2
    assert one.sum() == 12 and (~one).sum() == 4
    front = one & (out.sheet % 2 == out.sheet[0] % 2)
    assert front.sum() == 6 and up[front].all() and not up[one & ~front].any()  # all turned to face one way
    assert np.allclose(tri[front][:, :, 2], 0)  # and the front is the layer that carries on from the first's
    # nothing to merge: the mesh comes back as it was
    alone = _two_layers([(0, 10), (50, 60)], [0, 1])
    assert jp.merge_sheets(alone) is alone


def test_two_sheets_that_cross_get_a_slot_each_from_opposite_ends():
    import numpy as np

    import join_parts as jp
    import unfold as uf

    # one card standing in the plane x = 0 up to y = 40, another lying in z = 0 from y = 20 on:
    # they cross along x = z = 0 from y = 20 to 40
    verts = [
        (0, 0, -10),
        (0, 0, 10),
        (0, 40, 10),
        (0, 40, -10),
        (-10, 20, 0),
        (10, 20, 0),
        (10, 60, 0),
        (-10, 60, 0),
    ]
    faces = [(0, 1, 2), (0, 2, 3), (2, 1, 0), (3, 2, 0), (4, 5, 6), (4, 6, 7), (6, 5, 4), (7, 6, 4)]
    f = np.array(faces)
    mesh = uf.Mesh(np.array(verts, float), f, np.zeros((8, 3, 2)), np.zeros(8, int), [None], [(200, 30, 30)],
                   sheet=np.array([0, 0, 1, 1, 2, 2, 3, 3]))  # fmt: skip
    out = jp.sheet_slots(mesh)
    assert set(out.sheet_slot) <= {0, 1, 4, 5}  # marked on the fronts only
    spans = {}
    for face, segs in out.sheet_slot.items():
        for a, b in segs:
            assert abs(a[0]) < 1e-9 and abs(a[2]) < 1e-9 and abs(b[0]) < 1e-9 and abs(b[2]) < 1e-9
            spans.setdefault(face // 4, []).extend([a[1], b[1]])
    # each is cut from its own outline to the middle of the crossing, so that they slide together
    assert abs(min(spans[0]) - 30) < 1e-6 and abs(max(spans[0]) - 40) < 1e-6
    assert abs(min(spans[1]) - 20) < 1e-6 and abs(max(spans[1]) - 30) < 1e-6
    # sheets that do not meet get none
    apart = uf.Mesh(np.array(verts, float) + np.repeat([[0, 0, 0], [50, 0, 0]], 4, axis=0), f, mesh.uvs, mesh.mats,
                    [None], [(200, 30, 30)], sheet=mesh.sheet)  # fmt: skip
    assert jp.sheet_slots(apart).sheet_slot == {}


def _said(boxes, parent):
    """What each joint's surface is called, for boxes hung on a skeleton."""
    import join_parts as jp

    verts, faces, joint = _jointed(boxes)
    part, names = jp.skeleton_parts(verts, faces, {"parent": parent, "joint": joint})
    return {int(j): names[part[joint == j][0]] for j in sorted(set(joint.tolist()))}


def test_the_points_of_a_star_are_points_and_it_has_no_head():
    import math

    # a disc with five points all round it, two joints each, and a gem on its front
    parent = [-1, 0, 1]
    boxes: list = [(1, (-3, -3, -1), (3, 3, 1)), (2, (-2.5, -2.5, 1), (2.5, 2.5, 2))]
    for k in range(5):
        a = math.radians(90 + 72 * k)
        for step, half in ((4.5, 1.0), (6.5, 0.6)):
            x, y = step * math.cos(a), step * math.sin(a)
            parent.append(1 if half == 1.0 else len(parent) - 1)
            boxes.append((len(parent) - 1, (x - half, y - half, -0.5), (x + half, y + half, 0.5)))
    said = _said(boxes, parent)
    assert said[1] == "Body" and said[2].startswith("Part at")
    assert (
        all(said[j].startswith("Point") for j in range(3, 13)) and len({said[j] for j in range(3, 13)}) == 5
    )


def test_a_turtle_with_limbs_all_round_is_no_star():
    # arms, legs twice their size, cannons and a tail: as many branches off one joint as a star has
    parent = [-1, 0, 1, 1, 1, 1, 1, 1, 1, 1]
    boxes = [
        (1, (-4, 3, -4), (4, 11, 4)),
        (2, (-2.5, 11, -1), (2.5, 15, 4)),
        (3, (4, 7, 0), (6, 8, 3)),
        (4, (-6, 7, 0), (-4, 8, 3)),
        (5, (1.5, 0, -1.5), (3.5, 3, 1.5)),
        (6, (-3.5, 0, -1.5), (-1.5, 3, 1.5)),
        (7, (3, 11, -3), (4.5, 12.5, 0)),
        (8, (-4.5, 11, -3), (-3, 12.5, 0)),
        (9, (-0.75, 3, -6.5), (0.75, 4.5, -4)),
    ]
    said = _said(boxes, parent)
    assert (said[2], said[5], said[6], said[9]) == ("Head", "Left leg", "Right leg", "Tail")
    assert not any(s.startswith("Point") for s in said.values())


def test_nine_tails_are_tails_and_three_blades_of_a_flame_are_not_wings():
    import math

    # five tails fanned behind a biped, each two joints: none of them an arm, however much like pairs
    parent = list(_BIPED[:10])
    boxes: list = [b for b in _BIPED_BOXES if b[0] < 10]
    for k in range(5):
        a = math.radians(20 + 35 * k)
        for reach, half in ((3.0, 0.7), (6.0, 0.6)):
            x, y = reach * math.cos(a), 5 + reach * math.sin(a)
            parent.append(1 if half == 0.7 else len(parent) - 1)
            boxes.append(
                (len(parent) - 1, (x - half, y - half, -4 - reach), (x + half, y + half, -2 - reach))
            )
    said = _said(boxes, parent)
    assert (
        all(said[j].startswith("Tail") for j in range(10, 20)) and len({said[j] for j in range(10, 20)}) == 5
    )
    assert (said[6], said[8], said[3]) == ("Left arm", "Left leg", "Head")
    # wings: a flat pair off the chest that rises above it
    wings = [(12, (3, 8, -3), (11, 16, -2.8)), (13, (-11, 8, -3), (-3, 16, -2.8))]
    said = _said(_BIPED_BOXES + wings, [*_BIPED, 2, 2])
    assert (said[12], said[13], said[6]) == ("Left wing", "Right wing", "Left arm")
    # the same pair either side of a third blade like them, on a joint of its own behind the neck: a flame
    flame = [
        (12, (-2, 9, -3), (2, 19, -2.8)),
        (13, (2, 9, -3), (9, 17, -2.8)),
        (14, (-9, 9, -3), (-2, 17, -2.8)),
    ]
    said = _said(_BIPED_BOXES + flame, [*_BIPED, 2, 12, 12])
    assert not any("wing" in s for s in said.values()) and said[6] == "Left arm"


def test_a_serpent_is_body_from_end_to_end():
    # the skeleton starts in the middle: a chain to the head one way, a longer one the other
    parent = [-1, 0, 1, 2, 3, 4, 1, 6, 7, 8, 9, 10, 11]
    boxes: list = [(1, (-1, 0, 0), (1, 2, 2))]
    boxes += [(j, (-1, 0, 2 * (j - 1)), (1, 2, 2 * j)) for j in (2, 3)]
    boxes += [(4, (-1.5, 0, 6), (1.5, 3, 9)), (5, (-1, 0, 9), (1, 1, 10.5))]  # a head, with a jaw
    boxes += [(j, (-1, 0, -2 * (j - 5)), (1, 2, -2 * (j - 6))) for j in range(6, 13)]
    said = _said(boxes, parent)
    assert said[4] == said[5] == "Head"
    assert (
        said[6] == said[12] == "Body" and said[1] == "Body segment"
    )  # the longer half is the body, not a tail
    assert not any(s == "Tail" or "leg" in s or "arm" in s for s in said.values())


def test_a_fish_has_fins_and_nothing_to_stand_on():
    # a body, a tail fin on edge behind it (on a stalk), a flat fin either side and two small ones under it
    parent = [-1, 0, 1, 1, 1, 1, 1, 2]
    boxes = [
        (1, (-2, 2, -4), (2, 8, 4)),
        (2, (-0.3, 4, -6), (0.3, 6, -4)),
        (7, (-0.1, 1, -10), (0.1, 9, -6)),
        (3, (2, 4.9, -1), (5, 5.1, 2)),
        (4, (-5, 4.9, -1), (-2, 5.1, 2)),
        (5, (0.5, 0, -1), (0.7, 2, 1)),
        (6, (-0.7, 0, -1), (-0.5, 2, 1)),
    ]
    said = _said(boxes, parent)
    assert said == {
        1: "Body",
        2: "Tail",
        3: "Left fin",
        4: "Right fin",
        5: "Left fin 2",
        6: "Right fin 2",
        7: "Tail",
    }


def test_a_chest_with_small_arms_and_a_head_on_it_is_body():
    import numpy as np

    import join_parts as jp

    # hips 1 -> a large chest 2 -> small arms 3, 4 and a neck 5 -> head 6; legs 7, 8 and a tail 9 off the hips
    parent = [-1, 0, 1, 2, 2, 2, 5, 1, 1, 1]
    boxes = [
        (1, (-3, 4, -3), (3, 7, 3)),
        (2, (-4, 7, -3), (4, 13, 4)),
        (3, (4, 9, 1), (5, 10, 3)),
        (4, (-5, 9, 1), (-4, 10, 3)),
        (5, (-2, 13, 0), (2, 15, 3)),
        (6, (-2.5, 15, 0), (2.5, 18, 5)),
        (7, (1, 0, -1), (3, 4, 1)),
        (8, (-3, 0, -1), (-1, 4, 1)),
        (9, (-1, 4, -8), (1, 6, -3)),
    ]
    verts, faces, joint = _jointed(boxes)
    tri = verts[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    limb = jp.skeleton_limbs(parent, joint, area, tri)["limb"]
    assert limb[1] == limb[2] == 0 and limb[6] not in (0, limb[3], limb[4])
    said = _said(boxes, parent)
    assert (said[2], said[6], said[3], said[7], said[9]) == ("Body", "Head", "Left arm", "Left leg", "Tail")


def test_legs_and_feet_on_chains_of_their_own_are_not_front_and_back_legs():
    # a foot under each leg, hung on the hips beside it and not on the leg
    boxes: list = [b for b in _BIPED_BOXES if b[0] not in (8, 9)]
    boxes += [(8, (1, 1.5, -1), (2.5, 4, 1)), (9, (-2.5, 1.5, -1), (-1, 4, 1))]
    boxes += [(12, (1, 0, -1), (2.5, 1.5, 1.5)), (13, (-2.5, 0, -1), (-1, 1.5, 1.5))]
    said = _said(boxes, [*_BIPED, 1, 1])
    assert said[12].startswith("Left leg") and said[13].startswith("Right leg")
    assert not any("front" in s or "back" in s for s in said.values())


def test_a_long_model_is_made_no_longer_than_the_longest_side_allowed():
    from types import SimpleNamespace

    import numpy as np

    import join_parts as jp

    standing = SimpleNamespace(verts=np.array([[0, 0, 0], [50, 100, 40]], float))
    lying = SimpleNamespace(verts=np.array([[0, 0, 0], [300, 100, 40]], float))
    assert jp.fit_height(standing, 170.0) == 170.0  # 85 mm wide at 170 tall: as asked
    assert abs(jp.fit_height(lying, 170.0) - 80.0) < 1e-9  # 240 mm long, so 80 tall


def test_the_rom_step_can_be_told_where_to_write(tmp_path):
    import batch_generate as bg

    assert bg.batch_root(tmp_path) == tmp_path / "out" / "batch"  # where the report reads, always
    assert bg.batch_root(tmp_path, None) == tmp_path / "out" / "batch"
    elsewhere = tmp_path / "out" / "serve_build" / "1_1"
    assert bg.batch_root(tmp_path, elsewhere) == elsewhere.resolve()


def test_a_curved_sheet_is_told_from_mirrored_halves_and_says_to_close_its_darts(tmp_path):
    import join_parts as jp
    import pdfpage
    import unfold as uf
    from instructions import build_steps, instructions_text

    mesh = jp.sheet_roots(jp.seal_sheets(_body_with_fin(1.0)))
    pos, island, folded, edges = uf.unfold(mesh, (180, 267), 40, False, weights=uf.HAND_WEIGHTS)
    side = mesh.sheet
    assert side is not None
    fin = int(island[side >= 0][0])
    assert uf.fold_over_kinds(mesh, pos, island, folded, edges) == {fin: "halves"}
    # one side cut inside, both edges of the cut on the piece: a dart, as a curved sheet has
    inner = next(e for e in edges if side[e.f] == side[e.g] >= 0 and e.key in folded)
    darted = folded - {inner.key}
    assert uf.fold_over_kinds(mesh, pos, island, darted, edges) == {fin: "darts"}
    # the back no mirror image of the front, with nothing to close
    over = uf.fold_lines(mesh, folded, edges)[0]
    rim = next(
        e
        for e in edges
        if e.key in uf.rim_edges(mesh, island, folded, edges) and not set(e.key) & set(over.key)
    )
    moved = pos.copy()
    moved[rim.g, rim.kg] += 4.0
    assert uf.fold_over_kinds(mesh, moved, island, folded, edges) == {fin: "sides"}
    moved[rim.g, rim.kg] -= 3.0  # a millimetre off is still the same outline to whoever cuts it
    assert uf.fold_over_kinds(mesh, moved, island, folded, edges) == {fin: "halves"}

    flaps = uf.make_flaps(mesh, pos, island, folded, edges, 5.0)
    place, count = uf.layout(pos, island, flaps, uf.PAGES["a4"], uf.MARGIN_MM)

    def words(folds) -> bytes:
        doc = pdfpage.Document(uf.PAGES["a4"], 100)
        uf.render(
            mesh, pos, island, folds, edges, flaps, place, count, uf.PAGES["a4"], 100, doc=doc, raster=False
        )
        return b"\n".join(s for _, s in _pdf(doc.write()) if s is not None)

    flat, curved = words(folded), words(darted)
    assert any(b"(%s) Tj" % t.encode() in flat for t in uf.FOLD_OVER_TEXT[:2])
    assert any(b"(%s) Tj" % t.encode() in curved for t in uf.FOLD_DARTS_TEXT[:2])
    assert not any(b"(%s) Tj" % t.encode() in flat for t in uf.FOLD_DARTS_TEXT[:2])
    # the net says which, and the instructions follow it
    net = uf.net_dict(mesh, pos, island, folded, edges, flaps)
    assert "fold_over_kind" not in net and "slots" not in net
    said = instructions_text(net, "fin", build_steps(net))
    assert "the two halves back to back" in said and "darts" not in said and "red" not in said
    net = uf.net_dict(mesh, pos, island, darted, edges, flaps)
    assert net["fold_over_kind"] == {"darts": net["fold_over"]}
    said = instructions_text(net, "fin", build_steps(net))
    assert "is a curved sheet" in said and "darts shut" in said and "the two halves" not in said
    # and in the Pepakura file and on the cover: what the net holds is what is said
    face = int(next(i for i in range(len(mesh.faces)) if side[i] == 0))
    corners = mesh.verts[mesh.faces[face]]
    mesh.sheet_slot = {face: [(corners.mean(0), (corners[0] + corners[1]) / 2)]}
    net = uf.net_dict(mesh, pos, island, folded, edges, flaps)
    assert net["slots"] == net["fold_over"]
    assert "solid red line" in instructions_text(net, "fin", build_steps(net))
    uf.run(mesh, tmp_path, "fin", uf.PAGES["a4"], 15.0, 40, 5.0, 50, False, weights=uf.HAND_WEIGHTS,
           cover={"title": "Fin", "by": "nobody"})  # fmt: skip
    cover = b"\n".join(s for _, s in _pdf((tmp_path / "fin.pdf").read_bytes()) if s is not None)
    for line in (b"(Blue dashed line: ", b"(Solid blue line with a number: ", b"(Solid red line: "):
        assert line in cover
    mesh.sheet_slot = {}
    uf.run(mesh, tmp_path, "fin", uf.PAGES["a4"], 15.0, 40, 5.0, 50, False, weights=uf.HAND_WEIGHTS,
           cover={"title": "Fin", "by": "nobody"})  # fmt: skip
    cover = b"\n".join(s for _, s in _pdf((tmp_path / "fin.pdf").read_bytes()) if s is not None)
    assert b"(Blue dashed line: " in cover and b"(Solid red line: " not in cover
    typed = [" ".join(t["lines"]) for t in pdo.parse((tmp_path / "fin.pdo").read_bytes())["unfold"]["texts"]]
    assert any(t.endswith(uf.FOLD_OVER_TEXT[2]) for t in typed)


def test_glue_numbers_carry_a_white_rim_on_pictures_and_vector_pages_alike():
    import numpy as np

    import pdfpage
    import unfold as uf

    mesh = _cube()
    mesh.colors = [(20, 20, 60)]  # a dark piece: grey numbers alone would not show on it
    page = uf.PAGES["a4"]
    pos, island, folded, edges = uf.unfold(mesh, (170, 257), 40, False, weights=uf.HAND_WEIGHTS)
    flaps = uf.make_flaps(mesh, pos, island, folded, edges, 5.0)
    place, count = uf.layout(pos, island, flaps, page, uf.MARGIN_MM)
    doc = pdfpage.Document(page, 150)
    (im,) = uf.render(mesh, pos, island, folded, edges, flaps, place, count, page, 150, doc=doc)
    k = 150 / 25.4
    fl = next(f for f in flaps if f["mate"] is not None)
    mf, mk = fl["mate"]
    r, t, _ = place[int(island[mf])]
    mid = (
        (pos[mf][mk] + pos[mf][(mk + 1) % 3]) / 2
    ) @ r.T + t  # the edge the tab glues to: its number is beside it
    x, y = round(mid[0] * k), round(im.height - mid[1] * k)
    near = np.asarray(im)[y - 20 : y + 20, x - 20 : x + 20].reshape(-1, 3)
    assert (near.min(1) > 240).sum() >= 20  # white round the number, on a dark piece
    content = b"\n".join(s for _, s in _pdf(doc.write()) if s is not None)
    rims = content.count(b"/Span <</ActualText ()>> BDC")
    assert rims >= 2 * sum(
        f["mate"] is not None for f in flaps
    )  # the tab's number and its edge's, each with a rim
    assert b"%s w" % pdfpage._f(2.0 * max(1, round(uf.TEXT_RIM_MM * k))).encode() in content


def test_a_label_in_the_pepakura_file_is_typed_in_a_colour_that_shows_on_its_piece():
    import unfold as uf

    blue = (0, 128, 255)
    assert pdo._rgb(pdo.TEXT_COLOUR) == blue
    assert abs(pdo.contrast((0, 0, 0), (255, 255, 255)) - 21.0) < 1e-9 and pdo.contrast(blue, blue) == 1.0
    assert pdo.text_colour([(255, 255, 255)]) == pdo.TEXT_COLOUR and pdo.text_colour([]) == pdo.TEXT_COLOUR
    assert pdo.text_colour([(235, 240, 200)]) == pdo.TEXT_COLOUR  # pale: the designers' blue still shows
    assert pdo.text_colour([(230, 20, 20)]) in (
        pdo.TEXT_DARK,
        pdo.TEXT_LIGHT,
    )  # red, and blue itself: it does not
    assert pdo.text_colour([(40, 110, 230)]) in (pdo.TEXT_DARK, pdo.TEXT_LIGHT)
    assert (
        pdo.text_colour([(70, 70, 150)]) == pdo.TEXT_LIGHT
        and pdo.text_colour([(128, 128, 128)]) == pdo.TEXT_DARK
    )
    for under in ([(230, 20, 20)], [(40, 110, 230)], [(70, 70, 150)], [(128, 128, 128)], [(255, 255, 255)]):
        assert pdo.contrast(pdo._rgb(pdo.text_colour(under)), under[0]) >= 3.0
    # in a file: each text box by what lies under it, and parse() gives the colour back
    mesh = _tower()
    page = uf.PAGES["a4"]
    pos, island, folded, edges = uf.unfold(
        mesh, (170, 257), 40, False, tri_per_piece=5.0, weights=uf.HAND_WEIGHTS
    )
    flaps = uf.make_flaps(mesh, pos, island, folded, edges, 5.0)
    place, _ = uf.layout(pos, island, flaps, page, uf.MARGIN_MM)
    ids = sorted({int(i) for i in island})
    labels, names = {isl: n + 1 for n, isl in enumerate(ids)}, dict.fromkeys(ids, "Body")

    def colours(colour, notes=None):
        mesh.colors = [colour]
        data = pdo.write(mesh, pos, island, folded, edges, flaps, place, page, uf.MARGIN_MM, labels=labels,
                         names=names, notes=notes)  # fmt: skip
        return [t["colour"] for t in pdo.parse(data)["unfold"]["texts"]]

    assert set(colours((245, 245, 235))) == {pdo.TEXT_COLOUR} and len(colours((245, 245, 235))) == 2 * len(
        ids
    )
    dark = colours((70, 70, 150))
    assert pdo.TEXT_LIGHT in dark and pdo.TEXT_DARK not in dark
    assert pdo.TEXT_COLOUR not in colours((230, 20, 20))[::2]  # a piece's number lies wholly on the piece
    # a note typed off every piece lies on white paper and keeps the blue
    off = colours(
        (70, 70, 150), [{"page": 0, "at": (page[0] - 20.0, page[1] - 20.0), "lines": ["Head goes here"]}]
    )
    assert off[-1] == pdo.TEXT_COLOUR and off[:-1] == dark


def test_a_graph_network_ranks_the_edges_and_the_net_still_closes(tmp_path):
    import numpy as np

    import assemble
    import graph_rank
    import unfold as uf

    rng = np.random.default_rng(3)
    n, wide = len(uf.FEATURES) + 7, 6
    w: dict[str, np.ndarray] = {"mean": np.zeros(n), "std": np.ones(n)}
    for name, (rows, cols) in {
        "inp.0": (wide, n), "inp.2": (wide, wide), "mix.0.0": (wide, 3 * wide), "mix.0.3": (wide, wide),
        "out.0": (wide, wide), "out.2": (1, wide),
    }.items():  # fmt: skip
        w[f"{name}.weight"], w[f"{name}.bias"] = rng.normal(size=(rows, cols)), rng.normal(size=rows)
    w["norm.0.weight"], w["norm.0.bias"] = np.ones(wide), np.zeros(wide)
    np.savez(tmp_path / "net_fold0.npz", allow_pickle=False, **w)
    nets = graph_rank.read(str(tmp_path))
    assert len(nets) == 1 and set(nets[0]) == set(w)

    mesh = _cube()
    edges, _ = uf.find_edges(mesh)
    scores = graph_rank.graph_scores(nets, mesh, edges)
    assert scores.shape == (18,) and np.isfinite(scores).all() and np.ptp(scores) > 0

    steer = graph_rank.STEERS
    pos, island, folded, edges = uf.unfold(
        mesh, (190, 277), 40, False, graph_model=nets, slit_penalty=steer["slit_penalty"],
        valley_bias=steer["valley_bias"], branch_penalty=steer["branch_penalty"],
    )  # fmt: skip
    sim = assemble.simulate(uf.net_dict(mesh, pos, island, folded, edges))
    assert sim["closure gap max mm"] < 1e-2
    with pytest.raises(FileNotFoundError):
        graph_rank.read(str(tmp_path / "none"))
