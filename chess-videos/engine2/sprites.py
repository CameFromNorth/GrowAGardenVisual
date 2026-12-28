"""Sprites for Stil 2: sculpted (shaded) pieces, badges, labels, coordinates.

Pieces start from the open cburnett SVGs (GPLv2+, already in assets/pieces) and get
our own soft studio shading: a vertical grey gradient, a bevel highlight from a
top-left key light derived from the blurred silhouette, an inner occlusion near the
outline and a soft contact/drop shadow sprite.  Every sprite is rasterised once from
vector at 1024 px and stored as a mip chain (1024, 512, 256, 128, 64) so the renderer
always *down*-samples (never upscales a small bitmap) at any zoom.
"""
from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import cairocffi as cairo
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
PIECE_DIR = ROOT / "assets" / "pieces" / "cburnett"
FONT_BADGE = ROOT / "assets" / "fonts" / "Poppins-ExtraBold.ttf"
FONT_COORD = ROOT / "assets" / "fonts" / "Poppins-SemiBold.ttf"
FONT_LABEL = ROOT / "assets2" / "fonts" / "PTSerif-Regular.ttf"
CACHE = ROOT / "build" / "style2" / "sprites"
BASE = 1024
SPRITE_VERSION = "v4"


# --------------------------------------------------------------------------- utils
def _to_surface(rgba: np.ndarray) -> cairo.ImageSurface:
    """float RGBA (straight alpha, 0..1) -> cairo ARGB32 premultiplied surface."""
    h, w = rgba.shape[:2]
    a = rgba[..., 3:4]
    pm = np.concatenate([rgba[..., :3] * a, a], axis=2)
    b = np.clip(pm * 255 + 0.5, 0, 255).astype(np.uint8)
    bgra = np.ascontiguousarray(b[..., [2, 1, 0, 3]])
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    stride = surf.get_stride()
    buf = surf.get_data()
    arr = np.ndarray((h, stride // 4, 4), np.uint8, buffer=buf)
    arr[:, :w] = bgra
    surf.mark_dirty()
    return surf


class Mip:
    """Mip chain of a square-ish sprite; .pick(px) returns the level >= px."""

    def __init__(self, rgba: np.ndarray):
        self.levels = []          # (size_px, surface, w, h)
        cur = rgba
        while True:
            h, w = cur.shape[:2]
            self.levels.append((max(w, h), _to_surface(cur), w, h))
            if max(w, h) <= 48:
                break
            # premultiplied area-average downsample (no dark fringes)
            a = cur[..., 3:4]
            pm = np.concatenate([cur[..., :3] * a, a], 2)
            pm = cv2.resize(pm, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
            aa = np.maximum(pm[..., 3:4], 1e-6)
            cur = np.concatenate([np.where(pm[..., 3:4] > 1e-6, pm[..., :3] / aa, 0), pm[..., 3:4]], 2)
        self.w0 = self.levels[0][2]
        self.h0 = self.levels[0][3]

    def pick(self, px: float):
        best = self.levels[0]
        for lv in self.levels:
            if lv[0] >= px * 1.0:
                best = lv
        return best


def _render_svg(path: Path, size: int) -> np.ndarray:
    import cairosvg
    png = cairosvg.svg2png(url=str(path), output_width=size, output_height=size)
    im = Image.open(io.BytesIO(png)).convert("RGBA")
    return np.asarray(im).astype(np.float32) / 255.0


def _smooth(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


# --------------------------------------------------------------------------- pieces
def shade_piece(name: str, S: int = BASE) -> tuple[np.ndarray, np.ndarray]:
    """Return (piece_rgba, shadow_rgba) float arrays at S px."""
    src = _render_svg(PIECE_DIR / f"{name}.svg", S)
    a = src[..., 3]
    lum = (src[..., 0] * 0.3 + src[..., 1] * 0.59 + src[..., 2] * 0.11)
    yy = (np.arange(S, dtype=np.float32)[:, None] / S) * np.ones((1, S), np.float32)
    ys, xs = np.nonzero(a > 0.5)
    top, bot = ys.min() / S, ys.max() / S
    v = np.clip((yy - top) / max(1e-3, bot - top), 0, 1)

    # height field from the silhouette -> bevel lighting (key light from top-left)
    hgt = cv2.GaussianBlur(a, (0, 0), S * 0.022)
    gx = cv2.Sobel(hgt, cv2.CV_32F, 1, 0, ksize=5) / 32.0 * S / 40.0
    gy = cv2.Sobel(hgt, cv2.CV_32F, 0, 1, ksize=5) / 32.0 * S / 40.0
    lx, ly = -0.55, -0.83
    bevel = np.clip(-(gx * lx + gy * ly), -1.5, 1.5)
    # inner distance (for outline & occlusion)
    bin_ = (a > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(bin_, cv2.DIST_L2, 5) / S

    white = name[0] == "w"
    if white:
        top_c = np.array([0.985, 0.985, 0.995])
        bot_c = np.array([0.74, 0.735, 0.76])
        body = top_c * (1 - v[..., None] ** 1.3) + bot_c * (v[..., None] ** 1.3)
        out_c = np.array([0.13, 0.125, 0.14])
        col = out_c * (1 - lum[..., None]) + body * lum[..., None]
        occl = 1 - 0.20 * (1 - _smooth(dist, 0.015, 0.07))      # soft darkening near the rim
        col = col * occl[..., None]
        col = col + (0.10 * bevel)[..., None] * lum[..., None]
    else:
        top_c = np.array([0.40, 0.395, 0.41])
        bot_c = np.array([0.17, 0.165, 0.18])
        body = top_c * (1 - v[..., None] ** 1.1) + bot_c * (v[..., None] ** 1.1)
        line_c = np.array([0.62, 0.615, 0.63])
        # cburnett black: black fill + black outline; draw our own darker rim
        rim = 1 - _smooth(dist, 0.012, 0.026)
        base = body * (1 - rim[..., None]) + np.array([0.06, 0.055, 0.065]) * rim[..., None]
        col = base * (1 - lum[..., None]) + line_c * lum[..., None]
        col = col + (0.13 * bevel)[..., None] * (1 - rim[..., None])
    col = np.clip(col, 0, 1)
    piece = np.concatenate([col, a[..., None]], 2).astype(np.float32)

    # drop shadow sprite (pure black, blurred silhouette)
    pad = S // 8
    sa = np.pad(a, pad)
    sa = cv2.GaussianBlur(sa, (0, 0), S * 0.035)
    sh = np.zeros(sa.shape + (4,), np.float32)
    sh[..., 3] = sa
    return piece, sh


@lru_cache(maxsize=None)
def piece_mips(name: str):
    CACHE.mkdir(parents=True, exist_ok=True)
    p1 = CACHE / f"{name}_{SPRITE_VERSION}.png"
    p2 = CACHE / f"{name}_{SPRITE_VERSION}_sh.png"
    if p1.exists() and p2.exists():
        piece = np.asarray(Image.open(p1)).astype(np.float32) / 255
        sh = np.asarray(Image.open(p2)).astype(np.float32) / 255
    else:
        piece, sh = shade_piece(name)
        Image.fromarray(np.clip(piece * 255 + .5, 0, 255).astype(np.uint8), "RGBA").save(p1)
        Image.fromarray(np.clip(sh * 255 + .5, 0, 255).astype(np.uint8), "RGBA").save(p2)
    return Mip(piece), Mip(sh)


# --------------------------------------------------------------------------- badges
BADGE = {
    # kind: (circle colour, glyph)
    "brilliant": ((0.11, 0.70, 0.64), "!!"),
    "blocked": ((0.80, 0.14, 0.16), "x"),
    "great": ((0.36, 0.55, 0.78), "!"),
    "best": ((0.45, 0.72, 0.25), "star"),
    "good": ((0.45, 0.72, 0.25), "star"),
    "forced": ((0.50, 0.62, 0.48), "arrow"),
    "blunder": ((0.82, 0.17, 0.18), "??"),
    "mistake": ((0.90, 0.53, 0.20), "?"),
    "inaccuracy": ((0.95, 0.75, 0.25), "?!"),
    "mate": ((0.12, 0.12, 0.13), "#"),
    "check": ((0.82, 0.17, 0.18), "+"),
}


def _star(d, cx, cy, r, fill):
    import math
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.45
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    d.polygon(pts, fill=fill)


@lru_cache(maxsize=None)
def badge_mip(kind: str):
    S = 512
    ss = 2
    im = Image.new("RGBA", (S * ss, S * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    col, glyph = BADGE.get(kind, BADGE["great"])
    c = tuple(int(x * 255) for x in col) + (255,)
    R = S * ss
    # soft drop shadow, then a flat disc with a slightly darker rim (reference look)
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse((R * 0.07, R * 0.10, R * 0.95, R * 0.98), fill=(0, 0, 0, 110))
    from PIL import ImageFilter
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(R * 0.03)))
    dark = tuple(int(x * 0.80) for x in c[:3]) + (255,)
    d.ellipse((R * 0.05, R * 0.05, R * 0.93, R * 0.93), fill=dark)
    d.ellipse((R * 0.075, R * 0.075, R * 0.905, R * 0.905), fill=c)
    W = (255, 255, 255, 255)
    if glyph == "star":
        _star(d, R / 2, R * 0.52, R * 0.30, W)
    elif glyph == "x":
        for (a0, b0, a1, b1) in ((0.32, 0.32, 0.68, 0.68), (0.68, 0.32, 0.32, 0.68)):
            d.line((R * a0, R * b0, R * a1, R * b1), fill=W, width=int(R * 0.12))
        for (cx_, cy_) in ((0.32, 0.32), (0.68, 0.68), (0.68, 0.32), (0.32, 0.68)):
            d.ellipse((R * cx_ - R * 0.06, R * cy_ - R * 0.06, R * cx_ + R * 0.06, R * cy_ + R * 0.06), fill=W)
    elif glyph == "arrow":
        d.rectangle((R * 0.26, R * 0.44, R * 0.58, R * 0.56), fill=W)
        d.polygon([(R * 0.52, R * 0.28), (R * 0.78, R * 0.5), (R * 0.52, R * 0.72)], fill=W)
    else:
        fs = {1: 0.62, 2: 0.52}.get(len(glyph), 0.52)
        f = ImageFont.truetype(str(FONT_BADGE), int(R * fs))
        bb = d.textbbox((0, 0), glyph, font=f)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        d.text((R / 2 - tw / 2 - bb[0], R / 2 - th / 2 - bb[1]), glyph, font=f, fill=W)
    im = im.resize((S, S), Image.LANCZOS)
    arr = np.asarray(im).astype(np.float32) / 255
    return Mip(arr)


@lru_cache(maxsize=None)
def text_mip(text: str, rgb: tuple, font_path: str = str(FONT_LABEL), rel: float = 0.36):
    """Text sprite on a transparent square canvas (1 square = 512 px)."""
    S = 512
    ss = 2
    im = Image.new("RGBA", (S * ss, S * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(font_path, int(S * ss * rel))
    bb = d.textbbox((0, 0), text, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    c = tuple(int(x * 255) for x in rgb) + (255,)
    d.text((S * ss / 2 - tw / 2 - bb[0], S * ss / 2 - th / 2 - bb[1]), text, font=f, fill=c)
    im = im.resize((S, S), Image.LANCZOS)
    return Mip(np.asarray(im).astype(np.float32) / 255)


@lru_cache(maxsize=None)
def coord_mip(ch: str, rgb: tuple):
    return text_mip(ch, rgb, str(FONT_COORD), 0.20)


def preview(path: Path):
    """Debug sheet of all shaded pieces on reference-grey squares."""
    names = [c + p for c in "wb" for p in "KQRBNP"]
    S = 220
    out = Image.new("RGB", (S * 6, S * 2), (0, 0, 0))
    for i, n in enumerate(names):
        pm, _ = piece_mips(n)
        lv = pm.pick(S)
        surf = lv[1]
        buf = np.ndarray((lv[3], surf.get_stride() // 4, 4), np.uint8, buffer=surf.get_data())[:, :lv[2]]
        rgba = buf[..., [2, 1, 0, 3]].astype(np.float32) / 255
        rgba = cv2.resize(rgba, (S, S), interpolation=cv2.INTER_AREA)
        x, y = (i % 6) * S, (i // 6) * S
        bg = np.array([172, 169, 173]) / 255 if (i % 2 == 0) else np.array([92, 89, 93]) / 255
        tile = bg * (1 - rgba[..., 3:4]) + rgba[..., :3]   # premultiplied
        out.paste(Image.fromarray((tile * 255).astype(np.uint8)), (x, y))
    out.save(path)
