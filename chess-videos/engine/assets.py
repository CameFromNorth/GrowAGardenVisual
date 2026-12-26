"""Loading / preparing static assets (pieces, fonts, avatar, sound effects)."""
from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
PIECE_SET = "cburnett"
FONT_BOLD = ASSETS / "fonts" / "Poppins-Bold.ttf"
FONT_SEMIBOLD = ASSETS / "fonts" / "Poppins-SemiBold.ttf"
FONT_EXTRABOLD = ASSETS / "fonts" / "Poppins-ExtraBold.ttf"


@lru_cache(maxsize=None)
def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size)


@lru_cache(maxsize=None)
def piece_image(symbol: str, px: int) -> Image.Image:
    """RGBA raster of a piece. symbol: python-chess symbol (K, q, ...)."""
    import cairosvg
    color = "w" if symbol.isupper() else "b"
    name = f"{color}{symbol.upper()}"
    svg = ASSETS / "pieces" / PIECE_SET / f"{name}.svg"
    # render at 4x and downsample: crisper thin strokes than direct small renders
    big = cairosvg.svg2png(url=str(svg), output_width=px * 4, output_height=px * 4)
    im = Image.open(io.BytesIO(big)).convert("RGBA")
    return im.resize((px, px), Image.LANCZOS)


AVATAR_DIR = ASSETS / "avatar"


@lru_cache(maxsize=None)
def avatar_frame(name: str, size: int, bg: tuple, radius: int) -> Image.Image:
    """Avatar expression frame composited onto its rounded tile (RGBA)."""
    p = AVATAR_DIR / f"{name}.png"
    if not p.exists():
        p = AVATAR_DIR / "neutral.png"
    art = Image.open(p).convert("RGBA")
    # the PNGs are 48x48 art pixels at 4x; reduce to 1 px per art pixel, then
    # upscale by an integer factor (crisp, uniform pixels) and centre-crop.
    grid = 48
    art = art.resize((grid, grid), Image.NEAREST)
    k = -(-size // grid)
    art = art.resize((grid * k, grid * k), Image.NEAREST)
    off = (grid * k - size) // 2
    art = art.crop((off, off, off + size, off + size))
    tile = Image.new("RGBA", (size, size), bg + (255,))
    tile = Image.alpha_composite(tile, art)
    mask = rounded_mask(size, size, radius)
    tile.putalpha(mask)
    return tile


@lru_cache(maxsize=None)
def rounded_mask(w: int, h: int, r: int, ss: int = 4) -> Image.Image:
    m = Image.new("L", (w * ss, h * ss), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w * ss - 1, h * ss - 1), radius=r * ss, fill=255)
    return m.resize((w, h), Image.LANCZOS)


# ---------------------------------------------------------------- sounds
SOUND_DIR = ASSETS / "sounds"


def synth_tock(sr=48000, kind="move", seed=1) -> np.ndarray:
    """A soft wooden 'tock' (piece placed on a board). Deterministic, CC0."""
    rng = np.random.default_rng(seed)
    dur = 0.16 if kind == "move" else 0.22
    t = np.arange(int(sr * dur)) / sr
    out = np.zeros_like(t)
    hits = [(0.0, 1.0)] if kind == "move" else [(0.0, 1.0), (0.018, 0.8)]
    for t0, amp in hits:
        tt = np.clip(t - t0, 0, None)
        on = (t >= t0).astype(float)
        body = (np.sin(2 * np.pi * 820 * tt) * np.exp(-tt * 55) * 0.55
                + np.sin(2 * np.pi * 1310 * tt) * np.exp(-tt * 80) * 0.30
                + np.sin(2 * np.pi * 410 * tt) * np.exp(-tt * 38) * 0.35)
        click = rng.standard_normal(len(t)) * np.exp(-tt * 600) * 0.35
        out += amp * on * (body + click)
    # gentle low-pass (moving average) to soften
    k = 6
    out = np.convolve(out, np.ones(k) / k, mode="same")
    out /= np.abs(out).max()
    return (out * 0.9).astype(np.float32)


def synth_tick(sr=48000) -> np.ndarray:
    """Soft clock-like tick for countdown seconds."""
    t = np.arange(int(sr * 0.09)) / sr
    x = (np.sin(2 * np.pi * 2100 * t) * 0.6 + np.sin(2 * np.pi * 3150 * t) * 0.25) * np.exp(-t * 90)
    x += np.random.default_rng(5).standard_normal(len(t)) * np.exp(-t * 900) * 0.15
    x /= np.abs(x).max()
    return (x * 0.55).astype(np.float32)


def synth_success(sr=48000) -> np.ndarray:
    """Short, soft two-note 'success' chime (major sixth up), bell-like partials."""
    dur = 0.9
    t = np.arange(int(sr * dur)) / sr
    out = np.zeros_like(t)
    for t0, f in ((0.0, 880.0), (0.11, 1479.98)):          # A5 -> F#6
        tt = np.clip(t - t0, 0, None)
        on = (t >= t0).astype(float)
        env = (1 - np.exp(-tt * 400)) * np.exp(-tt * 5.5)
        out += on * env * (np.sin(2 * np.pi * f * tt) + 0.35 * np.sin(2 * np.pi * 2 * f * tt)
                           + 0.12 * np.sin(2 * np.pi * 3.01 * f * tt))
    out /= np.abs(out).max()
    return (out * 0.7).astype(np.float32)


SYNTH = {
    "move": lambda: synth_tock(kind="move"),
    "capture": lambda: synth_tock(kind="capture"),
    "tick": synth_tick,
    "success": synth_success,
}
# mix level of each effect relative to the normal move sound (dB)
SOUND_GAIN_DB = {"move": 0.0, "capture": 0.0, "tick": -4.0, "success": -3.0}


def ensure_sounds():
    import os
    import tempfile
    import soundfile as sf
    SOUND_DIR.mkdir(parents=True, exist_ok=True)
    for kind, fn in SYNTH.items():
        p = SOUND_DIR / f"{kind}.wav"
        if not p.exists():
            fd, tmp = tempfile.mkstemp(suffix=".wav", dir=SOUND_DIR)
            os.close(fd)
            sf.write(tmp, fn(), 48000, subtype="PCM_16")
            os.replace(tmp, p)          # atomic: safe with concurrent renders


@lru_cache(maxsize=None)
def sound(kind: str) -> np.ndarray:
    import soundfile as sf
    ensure_sounds()
    x, sr = sf.read(str(SOUND_DIR / f"{kind}.wav"), dtype="float32")
    assert sr == 48000
    return x * 10 ** (SOUND_GAIN_DB.get(kind, 0.0) / 20)
