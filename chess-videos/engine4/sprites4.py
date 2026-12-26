"""Stil 4 sprites: move-class badges (our own design, familiar colour language), label pills and
text sprites (Poppins, white with a dark stroke and soft shadow). All return engine2 Mip chains
(rasterised once at high resolution, always down-sampled when drawn)."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from engine2.sprites import Mip
from . import theme as TH


def _c255(rgb, a=255):
    return tuple(int(max(0, min(1, x)) * 255 + 0.5) for x in rgb) + (a,)


def _star(d, cx, cy, r, fill):
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.46
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    d.polygon(pts, fill=fill)


def _glyph(d, glyph, R, cx, cy, white):
    if glyph == "star":
        _star(d, cx, cy + R * 0.02, R * 0.30, white)
    elif glyph == "check":
        w = int(R * 0.105)
        d.line([(cx - R * 0.20, cy + R * 0.01), (cx - R * 0.05, cy + R * 0.16), (cx + R * 0.22, cy - R * 0.16)],
               fill=white, width=w, joint="curve")
        for (x, y) in ((cx - R * 0.20, cy + R * 0.01), (cx + R * 0.22, cy - R * 0.16)):
            d.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=white)
    elif glyph == "book":
        # open book: two pages
        t, b_ = cy - R * 0.17, cy + R * 0.18
        d.polygon([(cx - R * 0.27, t + R * 0.03), (cx - R * 0.02, t + R * 0.07), (cx - R * 0.02, b_), (cx - R * 0.27, b_ - R * 0.04)], fill=white)
        d.polygon([(cx + R * 0.27, t + R * 0.03), (cx + R * 0.02, t + R * 0.07), (cx + R * 0.02, b_), (cx + R * 0.27, b_ - R * 0.04)], fill=white)
    elif glyph == "x":
        w = int(R * 0.11)
        for (a0, b0, a1, b1) in ((-1, -1, 1, 1), (1, -1, -1, 1)):
            d.line((cx + a0 * R * 0.17, cy + b0 * R * 0.17, cx + a1 * R * 0.17, cy + b1 * R * 0.17), fill=white, width=w)
    elif glyph == "dots":                 # engine line: three dots (a line that was not played)
        r_ = R * 0.055
        for dx in (-0.17, 0.0, 0.17):
            d.ellipse((cx + dx * R - r_, cy - r_, cx + dx * R + r_, cy + r_), fill=white)
    elif glyph == "arrow":
        d.rectangle((cx - R * 0.24, cy - R * 0.06, cx + R * 0.06, cy + R * 0.06), fill=white)
        d.polygon([(cx + R * 0.02, cy - R * 0.20), (cx + R * 0.26, cy), (cx + R * 0.02, cy + R * 0.20)], fill=white)
    else:
        fs = {1: 0.60, 2: 0.50}.get(len(glyph), 0.5)
        f = ImageFont.truetype(str(TH.FONT_X), int(R * fs))
        bb = d.textbbox((0, 0), glyph, font=f)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        d.text((cx - tw / 2 - bb[0], cy - th / 2 - bb[1] - R * 0.005), glyph, font=f, fill=white)


@lru_cache(maxsize=None)
def badge_mip(kind: str):
    """Disc badge: class colour, lighter top, white rim, white glyph, soft shadow."""
    S, ss = 384, 3
    R = S * ss
    col, glyph = TH.CLS[kind][0], TH.CLS[kind][1]
    im = Image.new("RGBA", (R, R), (0, 0, 0, 0))
    sh = Image.new("RGBA", (R, R), (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse((R * 0.10, R * 0.13, R * 0.92, R * 0.95), fill=(0, 0, 0, 120))
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(R * 0.035)))
    d = ImageDraw.Draw(im)
    d.ellipse((R * 0.06, R * 0.06, R * 0.94, R * 0.94), fill=(255, 255, 255, 255))      # white rim
    d.ellipse((R * 0.105, R * 0.105, R * 0.895, R * 0.895), fill=_c255(np.array(col) * 0.82))
    # body with a soft top highlight (radial)
    body = Image.new("RGBA", (R, R), (0, 0, 0, 0))
    bd = ImageDraw.Draw(body)
    bd.ellipse((R * 0.12, R * 0.12, R * 0.88, R * 0.88), fill=_c255(col))
    hl = Image.new("L", (R, R), 0)
    ImageDraw.Draw(hl).ellipse((R * 0.22, R * 0.14, R * 0.78, R * 0.52), fill=70)
    hl = hl.filter(ImageFilter.GaussianBlur(R * 0.05))
    white = Image.new("RGBA", (R, R), (255, 255, 255, 255))
    mask = Image.new("L", (R, R), 0)
    ImageDraw.Draw(mask).ellipse((R * 0.12, R * 0.12, R * 0.88, R * 0.88), fill=255)
    from PIL import ImageChops
    body.paste(white, (0, 0), ImageChops.multiply(hl, mask))
    im.alpha_composite(body)
    _glyph(d := ImageDraw.Draw(im), glyph, R, R / 2, R / 2, (255, 255, 255, 255))
    im = im.resize((S, S), Image.LANCZOS)
    return Mip(np.asarray(im).astype(np.float32) / 255)


@lru_cache(maxsize=None)
def text_img(text: str, size: int, fill=(1, 1, 1), stroke=(0.06, 0.03, 0.12), stroke_w=None, font=None,
             shadow=0.55, glow=None, track=0.0) -> Image.Image:
    """PIL RGBA text sprite (straight alpha) at its final pixel size, with stroke, drop shadow, optional glow."""
    fpath = str(font or TH.FONT_X)
    f = ImageFont.truetype(fpath, size)
    sw = int(round(size * 0.075)) if stroke_w is None else stroke_w
    pad = int(size * 0.45) + sw
    tmp = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    if track:
        widths = [f.getlength(ch) for ch in text]
        tw = sum(widths) + track * size * (len(text) - 1)
    else:
        tw = f.getlength(text)
    asc, desc = f.getmetrics()
    w, h = int(tw + 2 * pad), int(asc + desc + 2 * pad)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    def draw(dr, fillc, strokec, swid, off=(0, 0)):
        if track:
            x = pad + off[0]
            for ch, cw in zip(text, widths):
                dr.text((x, pad + off[1]), ch, font=f, fill=fillc, stroke_width=swid, stroke_fill=strokec)
                x += cw + track * size
        else:
            dr.text((pad + off[0], pad + off[1]), text, font=f, fill=fillc, stroke_width=swid, stroke_fill=strokec)

    if glow is not None:
        g = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw(ImageDraw.Draw(g), _c255(glow), _c255(glow), sw * 3)
        im.alpha_composite(g.filter(ImageFilter.GaussianBlur(size * 0.16)))
        im.alpha_composite(g.filter(ImageFilter.GaussianBlur(size * 0.06)))
    if shadow:
        s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw(ImageDraw.Draw(s), (0, 0, 0, int(255 * shadow)), (0, 0, 0, int(255 * shadow)), sw,
             (int(size * 0.03), int(size * 0.06)))
        im.alpha_composite(s.filter(ImageFilter.GaussianBlur(size * 0.05)))
    draw(ImageDraw.Draw(im), _c255(fill), _c255(stroke), sw)
    return im


@lru_cache(maxsize=None)
def pill_img(kind: str, size: int = 34, text: str | None = None) -> Image.Image:
    """Label pill: rounded rect in the class colour, small badge glyph disc + white caps label."""
    col = TH.CLS[kind][0]
    label = text or TH.CLS[kind][2]
    ss = 3
    f = ImageFont.truetype(str(TH.FONT_X), size * ss)
    tw = f.getlength(label) + 0.06 * size * ss * (len(label) - 1)
    hgt = int(size * 1.75) * ss
    pad = int(size * 0.55) * ss
    disc = hgt - int(size * 0.36) * ss
    w = int(pad * 0.55 + disc + pad * 0.6 + tw + pad)
    m = int(size * 0.5) * ss
    im = Image.new("RGBA", (w + 2 * m, hgt + 2 * m), (0, 0, 0, 0))
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((m + ss * 3, m + ss * 6, m + w + ss * 3, m + hgt + ss * 6), radius=hgt // 2,
                                         fill=(0, 0, 0, 130))
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(size * 0.25 * ss)))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((m, m, m + w, m + hgt), radius=hgt // 2, fill=(255, 255, 255, 255))
    b = int(size * 0.10) * ss
    d.rounded_rectangle((m + b, m + b, m + w - b, m + hgt - b), radius=(hgt - 2 * b) // 2, fill=_c255(col))
    # glyph disc (white) with the class glyph in colour
    cx, cy = m + pad * 0.55 + disc / 2, m + hgt / 2
    r = disc / 2 - b * 0.3
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 255, 255, 255))
    _glyph(d, TH.CLS[kind][1], r * 2.0, cx, cy, _c255(np.array(col) * 0.92))
    x = m + pad * 0.55 + disc + pad * 0.6
    asc, desc = f.getmetrics()
    y = m + hgt / 2 - (asc + desc) / 2 + size * ss * 0.05
    for ch in label:
        d.text((x, y), ch, font=f, fill=(255, 255, 255, 255))
        x += f.getlength(ch) + 0.06 * size * ss
    return im.resize((im.width // ss, im.height // ss), Image.LANCZOS)


def to_mip(im: Image.Image) -> Mip:
    return Mip(np.asarray(im).astype(np.float32) / 255)


@lru_cache(maxsize=None)
def pill_mip(kind: str, size: int = 34, text: str | None = None):
    return to_mip(pill_img(kind, size, text))


def preview(path):
    kinds = list(TH.CLS)
    tiles = []
    for k in kinds:
        m = badge_mip(k)
        lv = m.pick(128)
        surf = lv[1]
        arr = np.ndarray((lv[3], surf.get_stride() // 4, 4), np.uint8, buffer=surf.get_data())[:, :lv[2]]
        tiles.append(Image.fromarray(np.ascontiguousarray(arr[..., [2, 1, 0, 3]])))
    out = Image.new("RGBA", (1200, 760), _c255(TH.DARK))
    for i, (k, t) in enumerate(zip(kinds, tiles)):
        t = t.resize((110, 110))
        out.alpha_composite(t, (20 + (i % 6) * 190, 20 + (i // 6) * 150))
    y = 330
    for i, k in enumerate(kinds):
        p = pill_img(k, 30)
        out.alpha_composite(p, (20 + (i % 3) * 390, y + (i // 3) * 95))
    out.convert("RGB").save(path)
