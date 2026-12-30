"""Draw "Bramblet", an original test creature, as the input image for the textured image-to-3D graph.

uv run python -I comfy/draw_test_creature.py OUT.png
"""

import sys

from PIL import Image, ImageDraw, ImageFilter

S = 2048  # drawn large, saved at half size
TEAL, TEAL_DARK, CREAM, ORANGE, ORANGE_DARK, INK = (
    (46, 150, 140),
    (30, 104, 104),
    (244, 232, 200),
    (240, 140, 50),
    (196, 98, 30),
    (30, 34, 44),
)


def blob(size, box, fill, shade):
    """An ellipse with a soft darker rim on the lower right, so it reads as round."""
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.ellipse(box, fill=shade)
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    hi = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(hi).ellipse((x0 + 0.02 * w, y0 + 0.02 * h, x1 - 0.14 * w, y1 - 0.14 * h), fill=fill)
    hi = hi.filter(ImageFilter.GaussianBlur(0.05 * min(w, h)))
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).ellipse(box, fill=255)
    layer.paste(hi, (0, 0), Image.composite(hi.getchannel("A"), Image.new("L", size, 0), mask))
    return layer


def main(out):
    size = (S, S)
    img = Image.new("RGBA", size, (128, 128, 128, 255))
    parts = [
        ((1330, 1130, 1700, 1400), TEAL, TEAL_DARK),  # tail
        ((640, 1560, 940, 1800), TEAL, TEAL_DARK),  # feet
        ((1100, 1560, 1400, 1800), TEAL, TEAL_DARK),
        ((560, 700, 1480, 1700), TEAL, TEAL_DARK),  # body
        ((500, 1050, 720, 1380), TEAL, TEAL_DARK),  # arms
        ((1320, 1050, 1540, 1380), TEAL, TEAL_DARK),
        ((760, 1020, 1280, 1640), CREAM, (214, 198, 160)),  # belly
        ((620, 260, 900, 820), ORANGE, ORANGE_DARK),  # head fins
        ((1140, 260, 1420, 820), ORANGE, ORANGE_DARK),
        ((520, 420, 1520, 1180), TEAL, TEAL_DARK),  # head
    ]
    for box, fill, shade in parts:
        img.alpha_composite(blob(size, box, fill + (255,), shade + (255,)))
    d = ImageDraw.Draw(img)
    for cx in (800, 1240):  # eyes
        d.ellipse((cx - 85, 700, cx + 85, 900), fill=INK)
        d.ellipse((cx - 50, 730, cx + 5, 795), fill=(255, 255, 255))
    d.arc((930, 880, 1110, 990), 20, 160, fill=INK, width=14)  # mouth
    for cx, cy in ((640, 600), (1400, 600), (1020, 500)):  # orange spots
        d.ellipse((cx - 55, cy - 40, cx + 55, cy + 40), fill=ORANGE)
    img.convert("RGB").resize((S // 2, S // 2), Image.Resampling.LANCZOS).save(out)


if __name__ == "__main__":
    main(sys.argv[1])
