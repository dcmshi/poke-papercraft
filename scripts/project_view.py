"""Colour a low-poly mesh from the picture it was made from, seen from whatever angle it was drawn.

    uv run python -I scripts/project_view.py LOW.obj PICTURE.png OUT_DIR [--guide LOW.png]
                                             [--yaw DEG --pitch DEG] [--no-mirror]

The texture an image-to-3D model paints is its own guess and can be far from the picture (wrong
hues, invented markings). This takes the colours from the picture instead:

1. Find the camera. The mesh's outline is compared with the subject's outline in the picture over
   a sweep of turn (yaw) and tilt (pitch). An outline cannot tell a view from its mirror twin on
   the far side, so the best few are also compared in light and dark with the mesh as the model
   painted it (--guide, the texture from blender_lowpoly.py). --yaw/--pitch set the camera by hand.
2. Paint what the picture shows: every point of the surface that is visible from that camera, and
   not seen too edge-on, takes the picture's colour there.
3. Mirror: a point the picture does not show takes the colour of its mirror image across the
   model's left-right middle, when the picture shows that.
4. The rest (the far back, the underside) keeps the pattern of the model's own texture (--guide),
   with its colours translated into the picture's: wherever the picture shows the surface, both
   colours are known for the same spot, and that pairing is applied to what it does not show.
   Without --guide the rest is filled from the nearest painted surface.

The best way found to colour what the picture does not show: render the mesh itself in plain grey
from the far side (--clay YAW,PITCH), have an image-edit model that knows the subject paint that
grey model "in the character's colours, keeping the exact outline" (comfy/qwen_paint_grey_model_api.json),
and give the painted view back with its camera: --view front=PICTURE.png --view back=PAINTED.png@YAW,PITCH.
Because it was painted over the mesh's own outline it lands back exactly.

With --view front=F.png --view left=L.png --view back=B.png --view right=R.png (views of the
subject from four sides, such as a multiple-angles image model draws from the one picture) each
face is painted from the view that sees it best. That recovers what one picture cannot show (the
far eye, a pattern on the back), but generated views never agree exactly on the pose, so expect
some colour landing in the wrong place where they differ.

PICTURE.png has the subject on a transparent or plain background. Assumes the model stands along y
and is roughly symmetric left to right. Writes OUT_DIR/<name>_painted.png (same UVs as LOW.obj, so
unfold with LOW.obj and this texture) and <name>_pose.png, the picture beside the painted model
from the camera found, to check the match.
"""

import argparse
import io
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unfold as uf  # noqa: E402

RENDER = 768  # pixels across the depth render used for visibility
FACING = 0.25  # cosine below which a surface is too edge-on to take colour from the picture


def rotation(yaw: float, pitch: float) -> np.ndarray:
    """Model to view: x right, y up, z towards the viewer. Yaw turns about y, then pitch tilts about x."""
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    return np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])


def subject_mask(img: Image.Image, tolerance: int = 24) -> np.ndarray:
    """True where the picture shows the subject: by alpha if it has any, else by the corner colour."""
    rgba = np.asarray(img.convert("RGBA")).astype(int)
    if (rgba[..., 3] < 250).any():
        return rgba[..., 3] > 128
    corner = rgba[0, 0, :3]
    plain = np.abs(rgba[..., :3] - corner).max(-1) <= tolerance
    # only background that reaches the picture's edge: white teeth on a white page stay subject
    seed = Image.fromarray((plain * 255).astype(np.uint8)).copy()  # a copy: fromarray images are read-only
    h, w = plain.shape
    for x, y in (
        (0, 0),
        (w - 1, 0),
        (0, h - 1),
        (w - 1, h - 1),
        (w // 2, 0),
        (w // 2, h - 1),
        (0, h // 2),
        (w - 1, h // 2),
    ):
        if plain[y, x]:
            ImageDraw.floodfill(seed, (x, y), 128)
    return np.asarray(seed) != 128


def fit_square(mask: np.ndarray, size: int) -> np.ndarray:
    """The mask's bounding box, scaled evenly to fit a size x size square, centred."""
    ys, xs = np.nonzero(mask)
    crop = Image.fromarray(mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1])
    k = (size - 2) / max(crop.size)
    crop = crop.resize(
        (max(1, round(crop.width * k)), max(1, round(crop.height * k))), Image.Resampling.NEAREST
    )
    out = Image.new("1", (size, size))
    out.paste(crop, ((size - crop.width) // 2, (size - crop.height) // 2))
    return np.asarray(out)


def outline(view_xy: np.ndarray, faces: np.ndarray, size: int) -> np.ndarray:
    """Filled outline of the mesh from projected vertices, fitted to a square like fit_square()."""
    lo, hi = view_xy.min(0), view_xy.max(0)
    k = (size - 2) / max(float((hi - lo).max()), 1e-9)
    p = (view_xy - (lo + hi) / 2) * k
    p = np.stack([p[:, 0] + size / 2, size / 2 - p[:, 1]], 1)
    img = Image.new("1", (size, size))
    d = ImageDraw.Draw(img)
    for tri in faces:
        d.polygon([tuple(p[i]) for i in tri], fill=1)
    return np.asarray(img)


def clay(mesh: uf.Mesh, yaw: float, pitch: float, size: int = 1024) -> Image.Image:
    """The mesh as plain grey clay, smoothly shaded, on white, seen from (yaw, pitch) in radians.

    For asking an image-edit model to paint a side the picture does not show: it colours this
    very outline, so its picture lands back on the mesh exactly (see paint_views).
    """
    rot = rotation(yaw, pitch)
    v = mesh.verts @ rot.T
    tri = mesh.verts[mesh.faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros_like(mesh.verts)
    for k in range(3):
        np.add.at(vn, mesh.faces[:, k], fn)
    vn = (vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)) @ rot.T
    lo, hi = v[:, :2].min(0), v[:, :2].max(0)
    k = 0.8 * size / max(float((hi - lo).max()), 1e-9)
    mid = (lo + hi) / 2
    px = np.stack([(v[:, 0] - mid[0]) * k + size / 2, size / 2 - (v[:, 1] - mid[1]) * k], 1)
    ids, _ = raster(px, v[:, 2], mesh.faces, size)
    img = np.full((size, size, 3), 255, np.uint8)
    ys, xs = np.nonzero(ids >= 0)
    t = px[mesh.faces[ids[ys, xs]]]  # (n, 3, 2): the corners of the face under each pixel
    d = (t[:, 1, 1] - t[:, 2, 1]) * (t[:, 0, 0] - t[:, 2, 0]) + (t[:, 2, 0] - t[:, 1, 0]) * (
        t[:, 0, 1] - t[:, 2, 1]
    )
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    b0 = (
        (t[:, 1, 1] - t[:, 2, 1]) * (xs + 0.5 - t[:, 2, 0])
        + (t[:, 2, 0] - t[:, 1, 0]) * (ys + 0.5 - t[:, 2, 1])
    ) / d
    b1 = (
        (t[:, 2, 1] - t[:, 0, 1]) * (xs + 0.5 - t[:, 2, 0])
        + (t[:, 0, 0] - t[:, 2, 0]) * (ys + 0.5 - t[:, 2, 1])
    ) / d
    n = vn[mesh.faces[ids[ys, xs]]]
    nn = b0[:, None] * n[:, 0] + b1[:, None] * n[:, 1] + (1 - b0 - b1)[:, None] * n[:, 2]
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
    light = np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8])
    img[ys, xs] = (110 + 120 * np.clip(nn @ light, 0, 1))[:, None]
    return Image.fromarray(img)


def raster(px: np.ndarray, depth: np.ndarray, faces: np.ndarray, size: int):
    """Depth render. px (n,2) pixel positions, depth (n,) larger = nearer. Returns (face id, depth) images."""
    ids = np.full((size, size), -1, int)
    zbuf = np.full((size, size), -np.inf)
    for i, tri in enumerate(faces):
        t, z = px[tri], depth[tri]
        x0, y0 = np.maximum(np.floor(t.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(t.max(0)).astype(int), size - 1)
        d = (t[1, 1] - t[2, 1]) * (t[0, 0] - t[2, 0]) + (t[2, 0] - t[1, 0]) * (t[0, 1] - t[2, 1])
        if abs(d) < 1e-9 or x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        b0 = ((t[1, 1] - t[2, 1]) * (xs - t[2, 0]) + (t[2, 0] - t[1, 0]) * (ys - t[2, 1])) / d
        b1 = ((t[2, 1] - t[0, 1]) * (xs - t[2, 0]) + (t[0, 0] - t[2, 0]) * (ys - t[2, 1])) / d
        b2 = 1 - b0 - b1
        zz = b0 * z[0] + b1 * z[1] + b2 * z[2]
        view_z, view_i = zbuf[y0 : y1 + 1, x0 : x1 + 1], ids[y0 : y1 + 1, x0 : x1 + 1]
        hit = (b0 >= -1e-6) & (b1 >= -1e-6) & (b2 >= -1e-6) & (zz > view_z)
        view_z[hit] = zz[hit]
        view_i[hit] = i
    return ids, zbuf


class Camera:
    """An orthographic view of the mesh, with its depth render and the mapping onto the picture."""

    def __init__(self, verts, faces, yaw, pitch, mask):
        self.rot = rotation(yaw, pitch)
        v = verts @ self.rot.T
        lo, hi = v[:, :2].min(0), v[:, :2].max(0)
        self.k = (RENDER - 8) / max(float((hi - lo).max()), 1e-9)
        self.mid = (lo + hi) / 2
        self.ids, self.zbuf = raster(self.pixels(v), v[:, 2], faces, RENDER)
        ys, xs = np.nonzero(self.ids >= 0)
        my, mx = np.nonzero(mask)
        # the mesh's outline box onto the subject's outline box in the picture
        self.sx = (mx.max() - mx.min()) / max(xs.max() - xs.min(), 1), mx.min() - xs.min()
        self.sy = (my.max() - my.min()) / max(ys.max() - ys.min(), 1), my.min() - ys.min()
        self.box = (xs.min(), ys.min())

    def pixels(self, view: np.ndarray) -> np.ndarray:
        return np.stack([(view[:, 0] - self.mid[0]) * self.k + RENDER / 2,
                         RENDER / 2 - (view[:, 1] - self.mid[1]) * self.k], 1)  # fmt: skip

    def picture_xy(self, px: np.ndarray) -> np.ndarray:
        return np.stack([(px[:, 0] - self.box[0]) * self.sx[0] + self.box[0] + self.sx[1],
                         (px[:, 1] - self.box[1]) * self.sy[0] + self.box[1] + self.sy[1]], 1)  # fmt: skip

    def sees(self, points: np.ndarray, normals: np.ndarray, tol: float):
        """(visible and well faced, pixel in the render) for surface points with their normals."""
        v = points @ self.rot.T
        px = self.pixels(v)
        ix = np.clip(px.astype(int), 0, RENDER - 1)
        front = v[:, 2] >= self.zbuf[ix[:, 1], ix[:, 0]] - tol
        return front & ((normals @ self.rot.T)[:, 2] > FACING), px

    def facing(self, points: np.ndarray, normals: np.ndarray, tol: float):
        """(how squarely each surface point faces the camera, 0 if hidden; pixel in the render)."""
        ok, px = self.sees(points, normals, tol)
        return np.where(ok, (normals @ self.rot.T)[:, 2], 0.0), px


def find_camera(verts, faces, mask, guide=None, log=print, yaws=None):
    """(yaw, pitch) in radians whose outline best matches the picture's; guide = (face colours, picture).

    yaws = the turns (degrees) to try, when the side is already known: a front view is within a
    quarter turn of 0, a back view of 180.
    """
    target = fit_square(mask, 96)
    allowed = sorted({y % 360 for y in yaws}) if yaws is not None else list(range(0, 360, 10))

    def iou(yaw, pitch):
        m = outline((verts @ rotation(yaw, pitch).T)[:, :2], faces, 96)
        return float((m & target).sum() / max((m | target).sum(), 1))

    grid = [(iou(math.radians(y), math.radians(p)), y, p) for y in allowed for p in range(-10, 41, 10)]
    grid.sort(reverse=True)
    picks = []
    for s, y, p in grid:  # the best few that are not near-duplicates of a better one
        if all(min(abs(y - q[1]), 360 - abs(y - q[1])) >= 30 for q in picks):
            picks.append((s, y, p))
        if len(picks) == (4 if yaws is None else 2):
            break
    refined = []
    for _, y, p in picks:
        best = max((iou(math.radians(y + dy), math.radians(p + dp)), y + dy, p + dp)
                   for dy in range(-8, 9, 2) for dp in range(-6, 7, 2))  # fmt: skip
        refined.append(best)
    refined = [r for r in refined if r[0] >= 0.9 * max(x[0] for x in refined)]
    if guide is not None and len(refined) > 1:
        face_rgb, picture = guide
        scored = []
        for s, y, p in refined:
            cam = Camera(verts, faces, math.radians(y), math.radians(p), mask)
            scored.append((light_match(cam, face_rgb, picture, mask), s, y, p))
            log(
                f"  yaw {y:4d} pitch {p:3d}: outline match {s:.3f}, light and dark match {scored[-1][0]:+.3f}"
            )
        _, s, y, p = max(scored)
    else:
        s, y, p = max(refined)
    log(f"camera: yaw {y} deg, pitch {p} deg (outline match {s:.3f})")
    return math.radians(y), math.radians(p)


def light_match(cam: Camera, face_rgb: np.ndarray, picture: np.ndarray, mask: np.ndarray) -> float:
    """Correlation of brightness between the guide-coloured render and the picture, both blurred small."""
    ys, xs = np.nonzero(cam.ids >= 0)
    px = np.stack([xs, ys], 1).astype(float)
    pic = np.clip(cam.picture_xy(px).round().astype(int), 0, (picture.shape[1] - 1, picture.shape[0] - 1))
    inside = mask[pic[:, 1], pic[:, 0]]
    a = face_rgb[cam.ids[ys, xs]].mean(1)
    b = picture[pic[:, 1], pic[:, 0], :3].mean(1)
    cell = (ys // 32) * 64 + xs // 32  # compare 32-pixel block averages, not single pixels
    n = np.bincount(cell[inside], minlength=64 * 64)
    keep = n > 200
    am = np.bincount(cell[inside], weights=a[inside], minlength=64 * 64)[keep] / n[keep]
    bm = np.bincount(cell[inside], weights=b[inside], minlength=64 * 64)[keep] / n[keep]
    if len(am) < 4 or am.std() < 1e-6 or bm.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(am, bm)[0, 1])


def face_colours(mesh: uf.Mesh) -> np.ndarray:
    """Mean texture colour of each face (sampled at a few points), 0-255."""
    tex = np.asarray(mesh.textures[0]).astype(float)[..., :3]
    h, w = tex.shape[:2]
    weights = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]], float)
    weights /= weights.sum(1, keepdims=True)
    uv = np.einsum("sk,fkc->fsc", weights, mesh.uvs)
    x = np.clip((uv[..., 0] * w).astype(int), 0, w - 1)
    y = np.clip((uv[..., 1] * h).astype(int), 0, h - 1)
    return tex[y, x].mean(1)


def translate_colours(
    guide: np.ndarray, painted: np.ndarray, seen: np.ndarray, todo: np.ndarray
) -> np.ndarray:
    """Colours for the texels the picture does not show, from the model's own texture.

    The model's texture has the right pattern on the far side (a shell, spots, a tail tip) in the
    wrong hues. Where the picture shows the surface we have both colours for the same spot, so each
    of the model's colours (in coarse bins) is given the average picture colour seen for it, and
    the far side is repainted through that table.
    """
    step = 32
    bins = (guide // step).astype(int)
    key = (bins[..., 0] * 8 + bins[..., 1]) * 8 + bins[..., 2]
    n = np.bincount(key[seen], minlength=512).astype(np.float32)
    table = np.stack(
        [np.bincount(key[seen], weights=painted[seen][:, c], minlength=512) for c in range(3)], 1
    )
    known = np.nonzero(n >= 20)[0]
    if not len(known):
        return guide[todo].astype(np.float32)
    table[known] /= n[known, None]
    centres = (
        np.stack([np.arange(512) // 64, np.arange(512) // 8 % 8, np.arange(512) % 8], 1) * step + step / 2
    )
    nearest = known[np.argmin(np.linalg.norm(centres[:, None] - centres[known][None], axis=2), axis=1)]
    return table[nearest[key[todo]]].astype(np.float32)


def soften(texture: np.ndarray, used: np.ndarray, radius: float = 6.0) -> np.ndarray:
    """The texture blurred within its islands (empty texels do not darken their neighbours)."""
    w = Image.fromarray((used * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius))
    w = np.maximum(np.asarray(w).astype(np.float32) / 255, 1e-3)
    held = texture.astype(np.float32) * used[..., None]
    blur = np.asarray(Image.fromarray(held.astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius)))
    return np.clip(blur / w[..., None], 0, 255).astype(np.uint8)


def same_colour(a: np.ndarray, b: np.ndarray) -> bool:
    """Two picture colours that are one flat colour: close, or the same hue a little lighter or darker
    (the artist's shading, which has no place on a surface the picture does not light)."""
    if np.linalg.norm(a - b) < 50:
        return True
    la, lb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if min(la, lb) < 1:
        return False
    angle = math.degrees(math.acos(min(1.0, float(a @ b) / (la * lb))))
    return angle < 8 and 0.7 < la / lb < 1 / 0.7


def main_colours(pixels: np.ndarray, most: int = 10, share: float = 0.03) -> np.ndarray:
    """The flat colours a picture is drawn in: its commonest coarse colours, shades merged, each
    covering at least `share` of the subject (so not the pupil of an eye or the inside of a mouth)."""
    q = (pixels // 24).astype(int)
    key = (q[:, 0] * 16 + q[:, 1]) * 16 + q[:, 2]
    n = np.bincount(key, minlength=4096)
    mean = np.stack([np.bincount(key, weights=pixels[:, c], minlength=4096) for c in range(3)], 1)
    out: list[np.ndarray] = []
    weight: list[float] = []
    for k in np.argsort(-n)[:60]:
        if n[k] < 0.002 * len(pixels):
            break
        c = mean[k] / n[k]
        twin = next((i for i, o in enumerate(out) if same_colour(c, o)), None)
        if twin is None:
            out.append(c)
            weight.append(float(n[k]))
        else:
            weight[twin] += float(n[k])
    keep = [i for i in np.argsort(weight)[::-1][:most] if weight[i] >= share * len(pixels)] or [
        int(np.argmax(weight))
    ]
    out = [out[i] for i in keep]
    return np.array(out, np.float32)


def flatten(texture: np.ndarray, where: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Colours for the texels in `where`, snapped to the picture's flat colours and despeckled.

    The model's texture is mottled; the pictures are drawn in a handful of flat colours, and so
    are the designers' models. Each texel takes the nearest of the picture's main colours, then
    the commonest choice around it.
    """
    palette = main_colours(pixels)
    if not len(palette):
        return texture[where]
    cols = texture[where]
    index = np.argmin(np.linalg.norm(cols[:, None] - palette[None], axis=2), axis=1).astype(np.uint8)
    img = np.full(where.shape, 255, np.uint8)
    img[where] = index
    smooth = np.asarray(Image.fromarray(img).filter(ImageFilter.ModeFilter(15)))[where]
    index = np.where(smooth == 255, index, smooth)
    return palette[index]


def paint(
    mesh: uf.Mesh,
    cam: Camera,
    picture: np.ndarray,
    mask: np.ndarray,
    size: int,
    mirror=True,
    log=print,
    guide: np.ndarray | None = None,
):
    """The new texture (size x size x 3, uint8) and the share of the surface painted each way."""
    v, f = mesh.verts, mesh.faces
    span = float(np.ptp(v, axis=0).max())
    tol = 0.012 * span * 1.0
    mid_x = (v[:, 0].min() + v[:, 0].max()) / 2
    tri = v[f]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    safe = np.asarray(Image.fromarray(mask).filter(ImageFilter.MinFilter(7)))  # keep off the outline
    ph, pw = picture.shape[:2]

    def sample(points, normals):
        ok, px = cam.sees(points, normals, tol)
        xy = cam.picture_xy(px)
        ix = np.clip(xy.round().astype(int), 0, (pw - 1, ph - 1))
        ok &= safe[ix[:, 1], ix[:, 0]]
        return ok, picture[ix[:, 1], ix[:, 0], :3].astype(np.float32)

    out = np.zeros((size, size, 3), np.float32)
    state = np.zeros((size, size), np.uint8)  # 0 outside, 1 from the picture, 2 mirrored, 3 to fill
    where = np.zeros((size, size, 3), np.float32)
    for i in range(len(f)):
        t = mesh.uvs[i] * size
        x0, y0 = np.maximum(np.floor(t.min(0)).astype(int) - 2, 0)
        x1, y1 = np.minimum(np.ceil(t.max(0)).astype(int) + 2, size - 1)
        d = (t[1, 1] - t[2, 1]) * (t[0, 0] - t[2, 0]) + (t[2, 0] - t[1, 0]) * (t[0, 1] - t[2, 1])
        if abs(d) < 1e-9 or x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        b0 = ((t[1, 1] - t[2, 1]) * (xs - t[2, 0]) + (t[2, 0] - t[1, 0]) * (ys - t[2, 1])) / d
        b1 = ((t[2, 1] - t[0, 1]) * (xs - t[2, 0]) + (t[0, 0] - t[2, 0]) * (ys - t[2, 1])) / d
        b2 = 1 - b0 - b1
        edge = 2.0 / max(math.sqrt(abs(d)), 1.0)  # a margin of about two texels round each island
        inside = (b0 >= -edge) & (b1 >= -edge) & (b2 >= -edge) & (state[y0 : y1 + 1, x0 : x1 + 1] == 0)
        if not inside.any():
            continue
        bc = np.clip(np.stack([b0[inside], b1[inside], b2[inside]], 1), 0, 1)
        bc /= bc.sum(1, keepdims=True)
        p = bc @ tri[i]
        n = np.repeat(nrm[i][None], len(p), 0)
        ok, col = sample(p, n)
        kind = np.where(ok, 1, 3).astype(np.uint8)
        if mirror and not ok.all():
            flip = np.array([-1.0, 1.0, 1.0])
            pm = p[~ok] * flip + (2 * mid_x, 0, 0)
            ok2, col2 = sample(pm, n[~ok] * flip)
            rest = np.nonzero(~ok)[0]
            col[rest[ok2]] = col2[ok2]
            kind[rest[ok2]] = 2
        out[y0 : y1 + 1, x0 : x1 + 1][inside] = col
        state[y0 : y1 + 1, x0 : x1 + 1][inside] = kind
        where[y0 : y1 + 1, x0 : x1 + 1][inside] = p

    # what neither the picture nor its mirror shows: the model's own texture in the picture's
    # colours when there is one (guide, an image on the same UVs), else the nearest painted surface
    done, todo = (state == 1) | (state == 2), state == 3
    if guide is not None and todo.any() and (state == 1).any():
        out[todo] = translate_colours(soften(guide, state > 0), out, state == 1, todo)
        out[todo] = flatten(out, todo, picture[safe])
    elif todo.any() and done.any():
        res = 32
        lo = v.min(0)
        cell = span / res * 1.0001
        idx = np.minimum(((where[done] - lo) / cell).astype(int), res - 1)
        flat = (idx[:, 0] * res + idx[:, 1]) * res + idx[:, 2]
        cnt = np.bincount(flat, minlength=res**3).astype(np.float32).reshape(res, res, res)
        tot = np.stack([np.bincount(flat, weights=out[done][:, c], minlength=res**3) for c in range(3)], 1)
        tot = tot.reshape(res, res, res, 3).astype(np.float32)
        pts, colours, left = (
            where[todo],
            np.zeros((int(todo.sum()), 3), np.float32),
            np.ones(int(todo.sum()), bool),
        )
        r = res
        while left.any() and r >= 1:
            q = np.clip(((pts[left] - lo) / (cell * res / r)).astype(int), 0, r - 1)
            c = cnt[q[:, 0], q[:, 1], q[:, 2]]
            got = c > 0
            rows = np.nonzero(left)[0][got]
            colours[rows] = tot[q[got, 0], q[got, 1], q[got, 2]] / c[got, None]
            left[rows] = False
            if r == 1:
                break
            r //= 2
            cnt = cnt.reshape(r, 2, r, 2, r, 2).sum((1, 3, 5))
            tot = tot.reshape(r, 2, r, 2, r, 2, 3).sum((1, 3, 5))
        out[todo] = colours
    filled = state > 0  # spread colour a little past every island, so scaled copies do not pick up black
    for _ in range(12):
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            src = np.roll(filled, (dy, dx), (0, 1))
            take = src & ~filled
            out[take] = np.roll(out, (dy, dx), (0, 1))[take]
            filled |= take
    used = max(int((state > 0).sum()), 1)
    share = {
        k: 100 * int((state == n).sum()) / used for k, n in (("picture", 1), ("mirror", 2), ("filled", 3))
    }
    log("surface painted from the picture {picture:.0f}%, from its mirror side {mirror:.0f}%, "
        "filled from nearby {filled:.0f}%".format(**share))  # fmt: skip
    return np.clip(out, 0, 255).astype(np.uint8), share


def texels(mesh: uf.Mesh, size: int):
    """For each face: (rows, columns, mask of its texels in that window, their 3D points, its normal)."""
    tri = mesh.verts[mesh.faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    taken = np.zeros((size, size), bool)
    for i in range(len(mesh.faces)):
        t = mesh.uvs[i] * size
        x0, y0 = np.maximum(np.floor(t.min(0)).astype(int) - 2, 0)
        x1, y1 = np.minimum(np.ceil(t.max(0)).astype(int) + 2, size - 1)
        d = (t[1, 1] - t[2, 1]) * (t[0, 0] - t[2, 0]) + (t[2, 0] - t[1, 0]) * (t[0, 1] - t[2, 1])
        if abs(d) < 1e-9 or x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        b0 = ((t[1, 1] - t[2, 1]) * (xs - t[2, 0]) + (t[2, 0] - t[1, 0]) * (ys - t[2, 1])) / d
        b1 = ((t[2, 1] - t[0, 1]) * (xs - t[2, 0]) + (t[0, 0] - t[2, 0]) * (ys - t[2, 1])) / d
        b2 = 1 - b0 - b1
        edge = 2.0 / max(math.sqrt(abs(d)), 1.0)
        rows, cols = slice(y0, y1 + 1), slice(x0, x1 + 1)
        inside = (b0 >= -edge) & (b1 >= -edge) & (b2 >= -edge) & ~taken[rows, cols]
        if not inside.any():
            continue
        taken[rows, cols] |= inside
        bc = np.clip(np.stack([b0[inside], b1[inside], b2[inside]], 1), 0, 1)
        bc /= bc.sum(1, keepdims=True)
        yield rows, cols, inside, bc @ tri[i], nrm[i]


def paint_views(mesh: uf.Mesh, views: list, size: int, log=print):
    """A texture from several pictures of the subject. views = [(name, rgb, mask, Camera, weight)].

    Each face takes its colour from the view that sees it most squarely overall (times that view's
    weight), and from the next best only where that view cannot see: generated views never quite
    agree, so mixing them point by point doubles features. What no view sees is filled from the
    nearest painted surface. Returns (texture, {view name: share %}).
    """
    span = float(np.ptp(mesh.verts, axis=0).max())
    tol = 0.012 * span
    safe = [np.asarray(Image.fromarray(m).filter(ImageFilter.MinFilter(7))) for _, _, m, _, _ in views]
    out = np.zeros((size, size, 3), np.float32)
    state = np.zeros((size, size), np.int16)  # 0 outside, -1 unseen, k+1 = painted from view k
    where = np.zeros((size, size, 3), np.float32)
    for rows, cols, inside, p, n in texels(mesh, size):
        normals = np.repeat(n[None], len(p), 0)
        scores, colours = [], []
        for k, (_, rgb, _, cam, weight) in enumerate(views):
            score, px = cam.facing(p, normals, tol)
            xy = cam.picture_xy(px)
            ix = np.clip(xy.round().astype(int), 0, (rgb.shape[1] - 1, rgb.shape[0] - 1))
            scores.append(np.where(safe[k][ix[:, 1], ix[:, 0]], score * weight, 0.0))
            colours.append(rgb[ix[:, 1], ix[:, 0], :3])
        # the whole face from the view that sees it best; other views only where that one cannot see
        col = np.zeros((len(p), 3), np.float32)
        pick = np.full(len(p), -1, np.int16)
        for rank, k in enumerate(np.argsort([-float(sc.mean()) for sc in scores])):
            # a second-choice view must see the spot squarely: seen at a slant, its drawing of the
            # subject (a slightly different pose) lands in the wrong place
            take = (pick == -1) & (scores[k] > (0 if rank == 0 else 0.6 * views[k][4]))
            col[take] = colours[k][take]
            pick[take] = k + 1
        out[rows, cols][inside] = col
        state[rows, cols][inside] = pick
        where[rows, cols][inside] = p
    done, todo = state > 0, state == -1
    if todo.any() and done.any():
        out[todo] = nearest_fill(mesh, where, out, done, todo)
    spread(out, state != 0)
    used = max(int((state != 0).sum()), 1)
    share = {v[0]: round(100 * int((state == k + 1).sum()) / used, 1) for k, v in enumerate(views)}
    share["filled"] = round(100 * int(todo.sum()) / used, 1)
    log("painted from: " + ", ".join(f"{k} {v:.0f}%" for k, v in share.items()))
    return np.clip(out, 0, 255).astype(np.uint8), share


def match_colours(views: list, reach: float = 40.0, pair: float = 75.0) -> list:
    """The views after the first, with their main flat colours moved onto the first's (the picture's).

    An image model asked to paint another side picks its own shades (a brighter blue, a yellower
    cream). Each main colour of the painted views is paired with the nearest main colour of the
    picture, if one is near enough; pixels near that painted colour move by the difference, fading
    out with distance, so whites, blacks, outlines and colours the picture never shows stay put.
    (Pairing colours spot by spot where both views see the surface was tried: at the slanted
    angles where they overlap the picture mostly shows outlines and shading, and it darkened them.)
    """
    if len(views) < 2:
        return views
    ours = main_colours(views[0][1][views[0][2]][::23, :3], most=8, share=0.04)
    theirs = main_colours(
        np.concatenate([rgb[mask][::23, :3] for _, rgb, mask, _, _ in views[1:]]), most=8, share=0.04
    )
    if not len(ours) or not len(theirs):
        return views
    dist = np.linalg.norm(theirs[:, None] - ours[None], axis=2)
    known = dist.min(1) < pair
    if not known.any():
        return views
    centre = theirs[known]
    shift = ours[dist.argmin(1)[known]] - centre
    out = [views[0]]
    for name, rgb, mask, cam, weight in views[1:]:
        pix = rgb[..., :3].astype(np.float32)
        d = np.linalg.norm(pix[..., None, :] - centre, axis=-1)  # (h, w, colours)
        w = np.exp(-((d / reach) ** 2))
        w = w * (w >= w.max(-1, keepdims=True))  # only the nearest main colour pulls
        moved = np.clip(pix + (w[..., None] * shift).sum(-2), 0, 255).astype(np.uint8)
        out.append((name, moved, mask, cam, weight))
    return out


def nearest_fill(mesh: uf.Mesh, where, out, done, todo, res: int = 32) -> np.ndarray:
    """Colours for the texels in `todo` from the nearest painted surface (coarser and coarser grids)."""
    lo = mesh.verts.min(0)
    cell = float(np.ptp(mesh.verts, axis=0).max()) / res * 1.0001
    idx = np.minimum(((where[done] - lo) / cell).astype(int), res - 1)
    flat = (idx[:, 0] * res + idx[:, 1]) * res + idx[:, 2]
    cnt = np.bincount(flat, minlength=res**3).astype(np.float32).reshape(res, res, res)
    tot = np.stack([np.bincount(flat, weights=out[done][:, c], minlength=res**3) for c in range(3)], 1)
    tot = tot.reshape(res, res, res, 3).astype(np.float32)
    pts = where[todo]
    colours, left = np.zeros((len(pts), 3), np.float32), np.ones(len(pts), bool)
    r = res
    while left.any():
        q = np.clip(((pts[left] - lo) / (cell * res / r)).astype(int), 0, r - 1)
        c = cnt[q[:, 0], q[:, 1], q[:, 2]]
        got = c > 0
        rows = np.nonzero(left)[0][got]
        colours[rows] = tot[q[got, 0], q[got, 1], q[got, 2]] / c[got, None]
        left[rows] = False
        if r == 1:
            break
        r //= 2
        cnt = cnt.reshape(r, 2, r, 2, r, 2).sum((1, 3, 5))
        tot = tot.reshape(r, 2, r, 2, r, 2, 3).sum((1, 3, 5))
    return colours


def spread(out: np.ndarray, filled: np.ndarray, rounds: int = 12):
    """Carry colour a little past every island (in place), so scaled copies do not pick up black."""
    filled = filled.copy()
    for _ in range(rounds):
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            take = np.roll(filled, (dy, dx), (0, 1)) & ~filled
            out[take] = np.roll(out, (dy, dx), (0, 1))[take]
            filled |= take


def twins(mesh: uf.Mesh) -> np.ndarray:
    """Which faces lie exactly on another face: the two sides of a sheet, such as a dress and its lining."""
    tol = max(float(np.ptp(mesh.verts, axis=0).max()), 1e-9) / 1e5
    seen: dict[tuple, int] = {}
    out = np.zeros(len(mesh.faces), bool)
    for i, tri in enumerate(np.round(mesh.verts[mesh.faces] / tol).astype(np.int64)):
        key = tuple(sorted(map(tuple, tri.tolist())))
        if key in seen:
            out[i] = out[seen[key]] = True
        seen.setdefault(key, i)
    return out


def render(mesh: uf.Mesh, yaw: float, pitch: float, size: int, room: np.ndarray | None = None) -> Image.Image:
    """The mesh with its textures (or flat colours) from a camera, lightly shaded, on light grey.

    Where two faces lie on each other, only the one turned to the camera is drawn. room: points the
    picture is framed around in place of the mesh, so the frames of an animation share one framing.
    """
    rot = rotation(yaw, pitch)
    v = mesh.verts @ rot.T
    room = mesh.verts if room is None else room
    tri = v[mesh.faces]
    away = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2] < 0
    shown = np.nonzero(~(twins(mesh) & away))[0]
    mesh = uf.Mesh(
        mesh.verts, mesh.faces[shown], mesh.uvs[shown], mesh.mats[shown], mesh.textures, mesh.colors
    )
    k = (size - 10) / max(float(np.ptp(room, axis=0).max()) * 1.05, 1e-9)
    around = room @ rot.T
    mid = (around[:, :2].min(0) + around[:, :2].max(0)) / 2
    px = np.stack([(v[:, 0] - mid[0]) * k + size / 2, size / 2 - (v[:, 1] - mid[1]) * k], 1)
    ids, _ = raster(px, v[:, 2], mesh.faces, size)
    img = np.full((size, size, 3), 235, np.uint8)
    ys, xs = np.nonzero(ids >= 0)
    face = ids[ys, xs]
    t = px[mesh.faces[face]]
    d = (t[:, 1, 1] - t[:, 2, 1]) * (t[:, 0, 0] - t[:, 2, 0]) + (t[:, 2, 0] - t[:, 1, 0]) * (
        t[:, 0, 1] - t[:, 2, 1]
    )
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    b0 = (
        (t[:, 1, 1] - t[:, 2, 1]) * (xs + 0.5 - t[:, 2, 0])
        + (t[:, 2, 0] - t[:, 1, 0]) * (ys + 0.5 - t[:, 2, 1])
    ) / d
    b1 = (
        (t[:, 2, 1] - t[:, 0, 1]) * (xs + 0.5 - t[:, 2, 0])
        + (t[:, 0, 0] - t[:, 2, 0]) * (ys + 0.5 - t[:, 2, 1])
    ) / d
    uv = (
        b0[:, None] * mesh.uvs[face, 0]
        + b1[:, None] * mesh.uvs[face, 1]
        + (1 - b0 - b1)[:, None] * mesh.uvs[face, 2]
    )
    col = np.array(
        [
            mesh.colors[m][:3] if m < len(mesh.colors) and mesh.colors[m] else (200, 200, 200)
            for m in mesh.mats
        ],
        float,
    )[face]
    for m, tex in enumerate(mesh.textures):
        sel = mesh.mats[face] == m
        if tex is None or not sel.any():
            continue
        a = np.asarray(tex.convert("RGB") if isinstance(tex, Image.Image) else tex)
        col[sel] = a[np.mod((uv[sel, 1] * a.shape[0]).astype(int), a.shape[0]),
                     np.mod((uv[sel, 0] * a.shape[1]).astype(int), a.shape[1]), :3]  # fmt: skip
    tri = v[mesh.faces[face]]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    shade = 0.7 + 0.3 * np.abs(n[:, 2]) / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    img[ys, xs] = np.clip(col * shade[:, None], 0, 255)
    return Image.fromarray(img)


def animation(meshes: list, path: Path, ms: int, size: int = 300, yaw: float = 330, pitch: float = 12):
    """The frames of an animation as a picture that plays (animated WebP), all framed alike."""
    room = np.concatenate([m.verts for m in meshes])
    room = np.array([room.min(0), room.max(0)])
    frames = [render(m, math.radians(yaw), math.radians(pitch), size, room) for m in meshes]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0, quality=80)


def turnaround(meshes: list, size: int = 300, yaws=(330, 60, 150, 240), pitch: float = 12) -> Image.Image:
    """One row per mesh, seen from four sides."""
    out = Image.new("RGB", (size * len(yaws), size * len(meshes)), (255, 255, 255))
    for r, m in enumerate(meshes):
        for c, y in enumerate(yaws):
            out.paste(render(m, math.radians(y), math.radians(pitch), size), (c * size, r * size))
    return out


def pose_sheet(mesh: uf.Mesh, cam: Camera, texture: np.ndarray, picture: Image.Image) -> Image.Image:
    """The picture beside the painted mesh from the same camera."""
    rgb = face_colours(
        uf.Mesh(mesh.verts, mesh.faces, mesh.uvs, mesh.mats, [Image.fromarray(texture)], mesh.colors)
    )
    img = np.full((RENDER, RENDER, 3), 128, np.uint8)
    img[cam.ids >= 0] = rgb[cam.ids[cam.ids >= 0]].astype(np.uint8)
    sheet = Image.new("RGB", (RENDER * 2, RENDER), (128, 128, 128))
    pic = picture.convert("RGBA")
    pic.thumbnail((RENDER, RENDER))
    sheet.paste(pic, ((RENDER - pic.width) // 2, (RENDER - pic.height) // 2), pic)
    sheet.paste(Image.fromarray(img), (RENDER, 0))
    return sheet


SIDE_YAWS = {  # where each named view's camera may be, in degrees of turn; sides try both
    "front": list(range(-30, 31, 5)),
    "back": list(range(150, 211, 5)),
    "left": list(range(50, 131, 5)) + list(range(230, 311, 5)),
    "right": list(range(50, 131, 5)) + list(range(230, 311, 5)),
}
SIDE_WEIGHT = {"front": 1.3, "back": 1.2}


def several_views(a):
    """Paint from named views (front / left / back / right), e.g. made by a multiple-angles image model."""
    mesh = uf.mesh_from_obj(a.obj, None)
    views = []
    for item in a.view:
        side, _, path = item.partition("=")
        path, _, at = path.partition("@")
        picture = Image.open(path)
        mask = subject_mask(picture)
        if at:  # the camera is known: the view was painted over a clay render made from it
            yaw, pitch = (math.radians(float(x)) for x in at.split(","))
        else:
            yaw, pitch = find_camera(mesh.verts, mesh.faces, mask, yaws=SIDE_YAWS[side], log=lambda *_: None)
        print(
            f"{side}: camera yaw {round(math.degrees(yaw)) % 360} deg, pitch {round(math.degrees(pitch))} deg"
        )
        cam = Camera(mesh.verts, mesh.faces, yaw, pitch, mask)
        views.append((side, np.asarray(picture.convert("RGB")), mask, cam, SIDE_WEIGHT.get(side, 1.0)))
    texture, _ = paint_views(mesh, views, a.size)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(texture).save(a.out_dir / f"{a.obj.stem}_painted.png")
    print("wrote", a.out_dir / f"{a.obj.stem}_painted.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("obj", type=Path)
    ap.add_argument("picture", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--guide", type=Path, help="the model's own texture for LOW.obj, to tell front from back")
    ap.add_argument("--yaw", type=float, help="camera turn in degrees (with --pitch: skip the search)")
    ap.add_argument("--pitch", type=float, default=None, help="camera tilt in degrees")
    ap.add_argument("--view", action="append", default=[], metavar="SIDE=PNG",
                    help="paint from several pictures instead: front=, left=, back=, right= (PICTURE is then "
                         "ignored unless given as front=). 'left' shows the subject's left side.")  # fmt: skip
    ap.add_argument("--clay", metavar="YAW,PITCH", action="append", default=[],
                    help="write OUT_DIR/<name>_clay_<yaw>.png, the mesh in plain grey from that camera (degrees), "
                         "for an image-edit model to paint; give the result back as --view NAME=PNG@YAW,PITCH")  # fmt: skip
    ap.add_argument("--no-mirror", action="store_true", help="the subject is not symmetric left to right")
    ap.add_argument("--size", type=int, default=2048, help="texture size in pixels")
    a = ap.parse_args()

    if a.clay:
        mesh = uf.mesh_from_obj(a.obj, None)
        a.out_dir.mkdir(parents=True, exist_ok=True)
        for item in a.clay:
            yaw, pitch = (float(x) for x in item.split(","))
            out = a.out_dir / f"{a.obj.stem}_clay_{round(yaw) % 360}.png"
            clay(mesh, math.radians(yaw), math.radians(pitch)).save(out)
            print("wrote", out)
        return None
    if a.view:
        return several_views(a)
    mesh = uf.mesh_from_obj(a.obj, a.guide)
    picture = Image.open(a.picture)
    mask = subject_mask(picture)
    rgb = np.asarray(picture.convert("RGB"))
    if a.yaw is not None:
        yaw, pitch = math.radians(a.yaw), math.radians(a.pitch or 0.0)
    else:
        guide = (face_colours(mesh), rgb) if a.guide else None
        yaw, pitch = find_camera(mesh.verts, mesh.faces, mask, guide)
    cam = Camera(mesh.verts, mesh.faces, yaw, pitch, mask)
    guide_img = np.asarray(Image.open(a.guide).convert("RGB").resize((a.size, a.size))) if a.guide else None
    texture, _ = paint(mesh, cam, rgb, mask, a.size, not a.no_mirror, guide=guide_img)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(texture).save(a.out_dir / f"{a.obj.stem}_painted.png")
    pose_sheet(mesh, cam, texture, picture).save(a.out_dir / f"{a.obj.stem}_pose.png")
    print("wrote", a.out_dir / f"{a.obj.stem}_painted.png")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
