"""Thumbnails for the long Fischer film: 1280x720, black and white photo, white type, one red line.

    python3 make.py PHOTO.jpg FONT.ttf OUTDIR

PHOTO: "Schaker Bobby Fisher aan bord (archief), Bestanddeelnr 924-7362", Anefo, 15 July 1971,
Dutch National Archives, CC0 (Wikimedia Commons). FONT: Inter Tight variable (OFL), the film's own type.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

W, H = 1280, 720
RED = (232, 28, 36)
WHITE = (255, 255, 255)


def font(path, size, weight=900):
    f = ImageFont.truetype(path, size)
    f.set_variation_by_axes([weight])
    return f


def plate(photo, width, x, top, flip=False, fade="left"):
    """The photo at `width` px, its left edge at x, shifted up by `top`, faded into black on one side."""
    p = Image.open(photo).convert("L")
    if flip:
        p = ImageOps.mirror(p)
    p = p.resize((width, round(p.height * width / p.width)), Image.LANCZOS)
    p = ImageOps.autocontrast(p, cutoff=(1, 0.5))
    p = ImageEnhance.Contrast(p).enhance(1.18)
    p = p.filter(ImageFilter.UnsharpMask(radius=2.2, percent=70, threshold=2))
    canvas = Image.new("L", (W, H), 0)
    canvas.paste(p, (x, -top))
    a = np.asarray(canvas).astype(np.float32) / 255
    xs = np.linspace(0, 1, W)[None, :]
    ys = np.linspace(0, 1, H)[:, None]
    lo, hi = (x / W, (x + width * .42) / W) if fade == "left" else ((x + width) / W, (x + width * .58) / W)
    m = np.clip((xs - lo) / (hi - lo), 0, 1)
    m = m * m * (3 - 2 * m)
    v = 1 - .55 * np.clip((ys - .72) / .28, 0, 1) ** 1.6            # the bottom goes dark, under the type and the time stamp
    a = a * m * v
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).convert("RGB")


def lines(img, rows, x, y, gap=.9, align="left"):
    """rows: (text, font, colour). Each line with a soft black shadow, so it stays readable on the phone."""
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ds = ImageDraw.Draw(sh)
    d = ImageDraw.Draw(img)
    cy = y
    pos = []
    for t, f, c in rows:
        l, tp, r, b = f.getbbox(t)
        px = x - l if align == "left" else x - r
        pos.append((px, cy - tp, t, f, c))
        ds.text((px + 4, cy - tp + 6), t, font=f, fill=(0, 0, 0, 235))
        cy += round((b - tp) + f.size * (gap - .72))
    sh = sh.filter(ImageFilter.GaussianBlur(9))
    img.paste(sh, (0, 0), sh)
    d = ImageDraw.Draw(img)
    for px, py, t, f, c in pos:
        d.text((px, py), t, font=f, fill=c)
    return cy


def bar(img, x, y, w, h=12):
    ImageDraw.Draw(img).rectangle([x, y, x + w, y + h], fill=RED)


def a(photo, fp):                       # the walk-away: the question of the title, answered only in the film
    img = plate(photo, 900, 540, 70)
    bar(img, 64, 196, 110)
    lines(img, [("WORLD", font(fp, 124), WHITE), ("CHAMPION.", font(fp, 124), WHITE), ("THEN GONE.", font(fp, 124), RED)], 60, 250, gap=.98)
    return img


def b(photo, fp):                       # the stakes: one man, one country
    img = plate(photo, 900, 540, 70)
    bar(img, 64, 150, 110)
    lines(img, [("1 MAN", font(fp, 210), WHITE), ("VS", font(fp, 110), RED), ("THE USSR", font(fp, 138), WHITE)], 60, 204, gap=.98)
    return img


def c(photo, fp):                       # the face large on the left, two words
    img = plate(photo, 1040, -150, 120, fade="right")
    bar(img, W - 64 - 110, 176, 110)
    lines(img, [("HE JUST", font(fp, 168), WHITE), ("QUIT.", font(fp, 250), RED)], W - 60, 232, align="right", gap=.98)
    return img


def d(photo, fp):                       # his own words, as on the channel's most watched short
    img = plate(photo, 1040, -150, 120, fade="right")
    bar(img, W - 64 - 110, 216, 110)
    lines(img, [("\u201cI HATE", font(fp, 150), WHITE), ("CHESS.\u201d", font(fp, 150), RED)], W - 60, 270, align="right", gap=.98)
    return img


if __name__ == "__main__":
    photo, fp, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("a_then-gone", a), ("b_one-man-vs-ussr", b), ("c_he-just-quit", c), ("d_i-hate-chess", d)):
        im = fn(photo, fp)
        im.save(out / f"{name}.jpg", quality=93, subsampling=0)
        im.resize((320, 180), Image.LANCZOS).save(out / f"{name}_phone.jpg", quality=90)   # how it looks in the feed
        print(out / f"{name}.jpg")
