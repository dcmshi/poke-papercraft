"""Colour an uncoloured low-poly mesh by projecting the front picture it was made from onto it.

    uv run python -I scripts/project_front.py LOW.obj FRONT.png OUT_DIR [--front -z] [--background 0,0,0]

For meshes that come without colour (shape-only image-to-3D, or when the texture stage is not
available). Faces that look towards the viewer take the picture straight on. Faces that look away
take the same picture mirrored and with small features (eyes, mouth) smoothed out, so the back gets
the body colours without a second face. Sides are stretched, as in any straight-on projection.

FRONT.png is the picture as the model saw it, subject on a plain background (--background, default
black). The subject's outline in the picture is matched to the mesh's outline from the front.
Writes OUT_DIR/<name>_projected.obj and .png for scripts/unfold.py.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("obj", type=Path)
    ap.add_argument("front", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--front-axis", choices=["+z", "-z"], default="+z", help="which way the model faces")
    ap.add_argument("--background", default="0,0,0", help="background colour of the picture, r,g,b")
    ap.add_argument(
        "--tolerance", type=int, default=24, help="how close to the background counts as background"
    )
    a = ap.parse_args()

    verts, faces = [], []
    for line in a.obj.read_text("utf-8", errors="replace").splitlines():
        p = line.split()
        if p and p[0] == "v":
            verts.append([float(x) for x in p[1:4]])
        elif p and p[0] == "f":
            idx = [int(x.split("/")[0]) - 1 for x in p[1:]]
            faces += [[idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1)]
    v, f = np.array(verts), np.array(faces)
    sign = 1.0 if a.front_axis == "+z" else -1.0

    img = Image.open(a.front).convert("RGB")
    px = np.asarray(img).astype(int)
    bg = np.array([int(x) for x in a.background.split(",")])
    subject = np.abs(px - bg).max(2) > a.tolerance
    ys, xs = np.nonzero(subject)
    if not len(xs):
        raise SystemExit("the picture is all background")
    bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1

    # fill the background with the nearest subject colours so edges do not pick up background
    filled = img.copy()
    mask = Image.fromarray((subject * 255).astype(np.uint8))
    for _ in range(6):
        grown = filled.filter(ImageFilter.MaxFilter(9))
        filled = Image.composite(filled, grown, mask)
        mask = mask.filter(ImageFilter.MaxFilter(9))
    # the back: mirrored, small features removed by a wide median on a reduced copy
    w, h = img.size
    small = filled.resize((w // 8, h // 8), Image.Resampling.BOX).filter(ImageFilter.MedianFilter(21))
    back = small.resize((w, h), Image.Resampling.BICUBIC).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    atlas = Image.new("RGB", (2 * w, h))
    atlas.paste(filled, (0, 0))
    atlas.paste(back, (w, 0))

    lo, hi = v.min(0), v.max(0)
    x_in_pic = (v[:, 0] - lo[0]) / (hi[0] - lo[0])
    if sign < 0:  # facing -z: the viewer's left is +x
        x_in_pic = 1 - x_in_pic
    px_x = bx0 + x_in_pic * (bx1 - bx0)
    px_y = by0 + (hi[1] - v[:, 1]) / (hi[1] - lo[1]) * (by1 - by0)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    faces_front = n[:, 2] * sign >= 0

    a.out_dir.mkdir(parents=True, exist_ok=True)
    name = a.obj.stem.replace("_lowpoly", "")
    lines = [f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in v]
    for i, tri in enumerate(f):
        for vi in tri:
            u = px_x[vi] / (2 * w) if faces_front[i] else 0.5 + (w - px_x[vi]) / (2 * w)
            lines.append(f"vt {u:.6f} {1 - px_y[vi] / h:.6f}")
    lines += [
        f"f {t[0] + 1}/{3 * i + 1} {t[1] + 1}/{3 * i + 2} {t[2] + 1}/{3 * i + 3}" for i, t in enumerate(f)
    ]
    (a.out_dir / f"{name}_projected.obj").write_text("\n".join(lines) + "\n", "utf-8")
    atlas.save(a.out_dir / f"{name}_projected.png")
    print(
        f"{int(faces_front.sum())} faces take the front picture, {int((~faces_front).sum())} the smoothed back"
    )
    print("wrote", a.out_dir / f"{name}_projected.obj")


if __name__ == "__main__":
    main()
