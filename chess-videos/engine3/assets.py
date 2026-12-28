"""Stil 3 assets: fonts (Gelasio, Open Sans), mpchess piece sprites (colour-adapted), logo, sound effects."""
from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from engine import assets as A1          # Stil 1 sounds (move / capture / tick)
from . import style as S

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets3"
SERIF = ASSETS / "fonts" / "Gelasio-VF.ttf"
SANS = ASSETS / "fonts" / "OpenSans-VF.ttf"
PIECES = ASSETS / "pieces" / "mpchess"


@lru_cache(maxsize=None)
def font(kind: str, size: int, weight: str = "Bold") -> ImageFont.FreeTypeFont:
    """kind: serif | sans; weight: a named instance (Regular, Medium, SemiBold, Bold, ExtraBold)."""
    f = ImageFont.truetype(str(SERIF if kind == "serif" else SANS), max(6, int(size)))
    try:
        f.set_variation_by_name(weight)
    except Exception:
        pass
    return f


def tracked_width(f, text: str, track: float) -> float:
    return sum(f.getlength(c) for c in text) + track * max(0, len(text) - 1)


def draw_tracked(d: ImageDraw.ImageDraw, xy, text: str, f, fill, track: float, anchor="ls"):
    x, y = xy
    for c in text:
        d.text((x, y), c, font=f, fill=fill, anchor=anchor)
        x += f.getlength(c) + track


# ------------------------------------------------------------------ pieces
def _svg(name: str, px: int) -> Image.Image:
    import cairosvg
    png = cairosvg.svg2png(url=str(PIECES / f"{name}.svg"), output_width=px, output_height=px)
    return Image.open(io.BytesIO(png)).convert("RGBA")


PIECE_SCALE = 0.93      # svg box relative to the square: king ink ~86 px wide on a 115 px square (as measured)


@lru_cache(maxsize=None)
def piece_sprite(symbol: str, sq: int, shadow: bool = True) -> tuple[Image.Image, int]:
    """RGBA sprite (piece + light/dark outline + soft drop shadow) and its padding.
    The sprite is (sq + 2*pad)^2; paste at square top-left minus pad."""
    white = symbol.isupper()
    name = ("w" if white else "b") + symbol.upper()
    ss = 3
    big = int(round(sq * PIECE_SCALE)) * ss
    raw = _svg(name, big)
    a = np.asarray(raw).astype(np.float32) / 255.0
    lum = a[..., :3].mean(2)
    alpha = a[..., 3]
    if white:
        c_hi, c_lo = np.array(S.PIECE_WHITE) / 255, np.array(S.PIECE_WHITE_LINE) / 255
    else:
        c_hi, c_lo = np.array(S.PIECE_BLACK_LINE) / 255, np.array(S.PIECE_BLACK) / 255
    rgb = c_lo[None, None] + (c_hi - c_lo)[None, None] * lum[..., None]
    img = Image.fromarray(np.concatenate([rgb, alpha[..., None]], 2).__mul__(255).clip(0, 255).astype(np.uint8), "RGBA")
    if not white:
        # light outline around black pieces (reference: pale grey-blue rim)
        rim_w = max(3, int(round(2.6 * ss * sq / 115)))
        m = img.getchannel("A").filter(ImageFilter.MaxFilter(rim_w * 2 + 1))
        rim = Image.new("RGBA", img.size, S.PIECE_BLACK_LINE + (0,))
        rim.putalpha(m)
        img = Image.alpha_composite(rim, img)
    img = img.resize((big // ss, big // ss), Image.LANCZOS)
    pad = int(round(sq * 0.22))
    out = Image.new("RGBA", (sq + 2 * pad, sq + 2 * pad), (0, 0, 0, 0))
    off = pad + (sq - img.width) // 2
    if shadow:
        sh = Image.new("L", out.size, 0)
        sh.paste(img.getchannel("A"), (off, off + int(sq * 0.07)))
        sh = sh.filter(ImageFilter.GaussianBlur(sq * 0.06))
        sh = sh.point(lambda v: int(v * 0.62))
        shadow_img = Image.new("RGBA", out.size, (0, 0, 0, 0))
        shadow_img.putalpha(sh)
        out = Image.alpha_composite(out, shadow_img)
    out.alpha_composite(img, (off, off))
    return out, pad


@lru_cache(maxsize=None)
def ghost_sprite(symbol: str, sq: int) -> tuple[Image.Image, int]:
    """Translucent, colour-tinted silhouette of a piece (where it came from)."""
    spr, pad = piece_sprite(symbol, sq, shadow=False)
    a = spr.getchannel("A")
    col = (200, 214, 236) if symbol.isupper() else (120, 132, 156)
    g = Image.new("RGBA", spr.size, col + (0,))
    g.putalpha(a.point(lambda v: int(v * 0.42)))
    return g, pad


# ------------------------------------------------------------------ logo (own design: thin ring + "CX")
@lru_cache(maxsize=None)
def monogram(size: int) -> Image.Image:
    ss = 4
    n = size * ss
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    lw = max(1, int(round(n * 0.035)))
    d.ellipse((lw, lw, n - lw - 1, n - lw - 1), outline=S.LOGO_C + (255,), width=lw)
    f = font("serif", int(n * 0.36), "Medium")
    a, b = S.MONOGRAM[0], S.MONOGRAM[1]
    # two small serif capitals side by side, a hairline between them
    d.text((n * 0.47, n * 0.53), a, font=f, fill=S.LOGO_C + (255,), anchor="rm")
    d.text((n * 0.53, n * 0.53), b, font=f, fill=S.LOGO_C + (255,), anchor="lm")
    d.line((n * 0.5, n * 0.33, n * 0.5, n * 0.73), fill=S.LOGO_C + (170,), width=max(1, lw // 2))
    return im.resize((size, size), Image.LANCZOS)


# ------------------------------------------------------------------ sounds (synthesised, CC0)
SR = 48000


def _env(n, attack, decay):
    t = np.arange(n) / SR
    return (1 - np.exp(-t / max(attack, 1e-4))) * np.exp(-t / decay)


def _noise(n, seed):
    return np.random.default_rng(seed).standard_normal(n).astype(np.float32)


def _bandpass_sweep(x, f0, f1):
    """Cheap time-varying one-pole band emphasis (resonant-ish sweep)."""
    n = len(x)
    out = np.zeros(n, np.float32)
    lp = hp = 0.0
    fs = np.geomspace(f0, f1, n)
    for i in range(n):
        a = 1 - np.exp(-2 * np.pi * fs[i] / SR)
        lp += a * (x[i] - lp)
        hp += 0.02 * (lp - hp)
        out[i] = lp - hp
    return out


def synth_whoosh(dur=0.42, f0=500, f1=3800, seed=3):
    n = int(SR * dur)
    t = np.arange(n) / SR
    x = _bandpass_sweep(_noise(n, seed), f0, f1)
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 2
    y = x * env
    return (y / (np.abs(y).max() + 1e-9) * 0.8).astype(np.float32)


def synth_rewind():
    a = synth_whoosh(0.5, 3500, 300, seed=7)[::-1].copy()
    n = len(a)
    t = np.arange(n) / SR
    tape = np.sin(2 * np.pi * np.cumsum(np.linspace(900, 260, n)) / SR) * 0.25 * np.sin(np.pi * t / t[-1])
    y = a + tape.astype(np.float32)
    return (y / np.abs(y).max() * 0.8).astype(np.float32)


def synth_shimmer(dur=1.3, seed=11):
    n = int(SR * dur)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for f in (1318.5, 1975.5, 2637.0, 3951.1):
        f2 = f * (1 + rng.uniform(-0.003, 0.003))
        y += np.sin(2 * np.pi * f2 * t + rng.uniform(0, 6)) * (1 + 0.3 * np.sin(2 * np.pi * rng.uniform(4, 7) * t))
    y *= _env(n, 0.03, 0.42)
    y += _bandpass_sweep(_noise(n, seed), 2000, 6000) * _env(n, 0.01, 0.15) * 2
    return (y / np.abs(y).max() * 0.7).astype(np.float32)


def synth_pop():
    n = int(SR * 0.16)
    t = np.arange(n) / SR
    f = np.linspace(520, 980, n)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(n, 0.002, 0.05)
    return (y / np.abs(y).max() * 0.75).astype(np.float32)


def synth_bell():
    n = int(SR * 1.4)
    t = np.arange(n) / SR
    y = np.zeros(n)
    for f, a, d in ((1046.5, 1.0, 0.55), (2093.0, 0.45, 0.32), (2637.0, 0.3, 0.25), (3520.0, 0.15, 0.18)):
        y += a * np.sin(2 * np.pi * f * t) * _env(n, 0.002, d)
    y *= 1 + 0.15 * np.sin(2 * np.pi * 9 * t)
    return (y / np.abs(y).max() * 0.7).astype(np.float32)


def synth_boom():
    """Soft low impact under captures / mates."""
    n = int(SR * 0.5)
    t = np.arange(n) / SR
    f = 95 * np.exp(-t * 3) + 45
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(n, 0.004, 0.16)
    return (y / np.abs(y).max() * 0.8).astype(np.float32)


SYNTH = {
    "whoosh": lambda: synth_whoosh(),
    "swish": lambda: synth_whoosh(0.22, 1200, 5000, seed=5),
    "rewind": synth_rewind,
    "shimmer": synth_shimmer,
    "pop": synth_pop,
    "bell": synth_bell,
    "boom": synth_boom,
}
GAIN_DB = {"move": 0.0, "capture": 1.0, "tick": -6.0, "whoosh": -8.0, "swish": -12.0, "rewind": -6.0,
           "shimmer": -9.0, "pop": -6.0, "bell": -8.0, "boom": -4.0, "success": -4.0}
SOUNDS = set(GAIN_DB)


@lru_cache(maxsize=None)
def sound(name: str) -> np.ndarray:
    if name in ("move", "capture", "tick", "success"):
        x = A1.sound(name) / 10 ** (A1.SOUND_GAIN_DB.get(name, 0.0) / 20)
    else:
        x = SYNTH[name]()
    return (x * 10 ** (GAIN_DB.get(name, 0.0) / 20)).astype(np.float32)
