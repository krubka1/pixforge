#!/usr/bin/env python3
"""Build the PixForge logo and application icon from assets/logo_source.jpg.

The source is the community-voted logo (emblem above "PIX FORGE") on a
white background. This script:

- makes the white background transparent and removes the white fringe
  around the artwork (colours are un-blended from white),
- writes assets/logo.png: the whole logo, trimmed (used by the README),
- writes assets/icon.png (256 px) and assets/icon.ico (16-256 px): the
  emblem only, centred on a transparent square, since the lettering is
  unreadable at icon sizes.

Run it after changing the source:  python3 assets/make_icon.py
"""

import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "logo_source.jpg")

# Pixels whose darkest channel is above CLEAR are background; below SOLID
# they are artwork; in between is the anti-aliased edge.
CLEAR = 248.0
SOLID = 200.0
# The emblem ends above the lettering: rows from here down are text.
TEXT_TOP = 655
ICON_SIZES = [16, 24, 32, 48, 64, 128, 256]


def cut_out(img):
    """RGBA with the white background removed."""
    rgb = np.asarray(img.convert("RGB")).astype(np.float64)
    lo = rgb.min(axis=2)
    a = np.clip((CLEAR - lo) / (CLEAR - SOLID), 0.0, 1.0)
    # Un-blend from white: observed = a * colour + (1 - a) * 255.
    safe = np.where(a > 0, a, 1.0)[..., None]
    colour = (rgb - (1.0 - a[..., None]) * 255.0) / safe
    out = np.dstack([np.clip(colour, 0, 255), a * 255.0]).round().astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def trimmed(img, pad=0):
    box = img.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    l, t, r, b = box
    return img.crop((l - pad, t - pad, r + pad, b + pad))


def square(img, margin):
    side = max(img.size)
    side += 2 * int(side * margin)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas


def main():
    art = cut_out(Image.open(SOURCE))

    logo = trimmed(art, pad=4)
    # Twice the README's 240 px display width is plenty.
    logo = logo.resize((480, round(logo.height * 480 / logo.width)), Image.LANCZOS)
    logo.save(os.path.join(HERE, "logo.png"), optimize=True)

    emblem = trimmed(art.crop((0, 0, art.width, TEXT_TOP)))
    icon = square(emblem, margin=0.03)
    big = icon.resize((256, 256), Image.LANCZOS)
    big.save(os.path.join(HERE, "icon.png"), optimize=True)
    # Each .ico entry is resampled from the full-resolution emblem.
    icon.save(
        os.path.join(HERE, "icon.ico"),
        sizes=[(s, s) for s in ICON_SIZES],
        bitmap_format="png",
    )
    print(f"logo.png {logo.size}, icon.png/ico from emblem {emblem.size}")


if __name__ == "__main__":
    main()
