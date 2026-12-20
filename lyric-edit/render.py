#!/usr/bin/env python3
"""Kinetic-typography lyric edit renderer (vertical 1080x1920).

Style: two-tone background that flips on every word, words stacked into a
tight cluster with mixed sizes, a soft out-of-focus "echo" of the cluster
behind it, slow camera drift, vignette + grain.

Usage:
    python3 render.py demo.json out.mp4 [--audio music.wav] [--preview]
"""
import argparse
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
FONT_PATH = HERE / "fonts" / "RobotoCondensed.ttf"

W, H = 1080, 1920
FPS = 30


def hex2rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def ease_out(t):
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


def ease_in_out(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


_font_cache = {}


def font(size, weight):
    key = (int(size), int(weight))
    if key not in _font_cache:
        f = ImageFont.truetype(str(FONT_PATH), key[0])
        try:
            f.set_variation_by_axes([key[1]])
        except Exception:
            pass
        _font_cache[key] = f
    return _font_cache[key]


# ---------------------------------------------------------------- layout
def layout_phrase(phrase, rng, base):
    """Place the words of one phrase as a tight, ragged cluster.

    phrase["lines"] is a list of lines; each line a list of word dicts
    {"w": text, "t": start_seconds, "s": size_multiplier (optional)}.
    Returns words with x, y (top-left of glyph box, cluster coords), size.
    """
    placed = []
    y = 0.0
    for li, line in enumerate(phrase["lines"]):
        x = rng.uniform(-0.15, 0.25) * base * li  # ragged left edge
        line_words = []
        line_h = 0
        for wd in line:
            mult = wd.get("s", rng.choice([0.8, 0.9, 1.0, 1.0, 1.15]))
            size = base * mult
            weight = wd.get("wt", 500 if mult < 1.3 else 600)
            f = font(size, weight)
            l, t, r, b = f.getbbox(wd["w"])
            # small words sit higher, like a hand-made layout
            rise = -0.18 * size if mult < 0.75 else rng.uniform(-0.05, 0.05) * size
            line_words.append(dict(word=wd["w"], t=wd["t"], size=size, weight=weight,
                                   x=x - l, y=rise, w=r - l, h=b - t, top=t))
            x += (r - l) + size * 0.06  # tight tracking between words
            line_h = max(line_h, b)
        # align baselines of the line
        for lw in line_words:
            lw["y"] += y + (line_h - (lw["top"] + lw["h"]))
        placed += line_words
        y += line_h * 0.78  # tight leading, lines nearly touch
    return placed


def cluster_bounds(words):
    xs0 = [w["x"] for w in words]
    ys0 = [w["y"] + w["top"] for w in words]
    xs1 = [w["x"] + w["w"] for w in words]
    ys1 = [w["y"] + w["top"] + w["h"] for w in words]
    return min(xs0), min(ys0), max(xs1), max(ys1)


# ---------------------------------------------------------------- render
def draw_cluster(words, now, fg, scale, cx, cy, alpha_mul=1.0, size=(W, H)):
    """Draw the visible words of a cluster onto an RGBA layer."""
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for w in words:
        age = now - w["t"]
        if age < 0:
            continue
        # new word: fades in from ~45% and settles from a slightly bigger size
        a = 0.45 + 0.55 * ease_out(age / 0.14)
        pop = 1.0 + 0.10 * (1 - ease_out(age / 0.18))
        s = scale * pop
        f = font(w["size"] * s, w["weight"])
        # keep the word anchored on its own centre while it pops
        wx = cx + (w["x"] + w["w"] / 2) * scale - w["w"] * s / 2
        wy = cy + (w["y"] + w["top"] + w["h"] / 2) * scale - (w["top"] + w["h"] / 2) * s
        d.text((wx, wy), w["word"], font=f, fill=fg + (int(255 * a * alpha_mul),))
    return layer


def build_post(seed=7):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W / 2) / (W / 2)
    ny = (yy - H / 2) / (H / 2)
    vign = 1.0 - 0.38 * np.clip((nx ** 2 * 0.9 + ny ** 2 * 0.55), 0, 1.6) ** 1.3
    rng = np.random.default_rng(seed)
    grains = [rng.normal(0, 3.5, (H // 2, W // 2)).astype(np.float32) for _ in range(6)]
    return vign[..., None], grains


def render(spec, out_path, audio=None, preview=False):
    rng = random.Random(spec.get("seed", 3))
    colors = [hex2rgb(c) for c in spec["colors"]]  # two tones
    base = spec.get("base_size", 150)
    duration = spec["duration"]
    phrases = spec["phrases"]

    for p in phrases:
        p["words"] = layout_phrase(p, rng, base)
        p["start"] = min(w["t"] for w in p["words"])
        p["bounds"] = cluster_bounds(p["words"])
    for i, p in enumerate(phrases):
        p["end"] = phrases[i + 1]["start"] if i + 1 < len(phrases) else duration + 1

    # every word onset flips the two tones
    onsets = sorted(w["t"] for p in phrases for w in p["words"])
    extra_flips = sorted(spec.get("extra_flips", []))
    flips = sorted(onsets + extra_flips)
    blanks = spec.get("blank_frames", [])  # seconds where text vanishes 1 frame

    vign, grains = build_post()
    fps = 15 if preview else FPS
    n = int(duration * fps)

    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"]
    if audio:
        cmd += ["-i", str(audio), "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "24",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    for fi in range(n):
        now = fi / fps
        k = sum(1 for f in flips if f <= now)
        bg, fg = (colors[0], colors[1]) if k % 2 == 0 else (colors[1], colors[0])

        frame = Image.new("RGB", (W, H), bg)
        cur = None
        for i, p in enumerate(phrases):
            if p["start"] <= now < p["end"]:
                cur = i
        if cur is None:
            cur = 0

        blank = any(abs(now - b) < 0.5 / fps for b in blanks)
        if not blank:
            layers_sharp = []
            # previous phrase: slides up out of frame and goes out of focus
            if cur > 0:
                p = phrases[cur - 1]
                tt = ease_out((now - phrases[cur]["start"]) / 0.22)
                if tt < 1:
                    x0, y0, x1, y1 = p["bounds"]
                    sc = p.get("_scale", 1.0)
                    cx = W / 2 - (x0 + x1) / 2 * sc
                    cy = H * 0.42 - (y0 + y1) / 2 * sc - tt * H * 0.45
                    lay = draw_cluster(p["words"], now, fg, sc, cx, cy, (1 - tt) ** 2)
                    layers_sharp.append(lay.filter(ImageFilter.GaussianBlur(10 + 20 * tt)))

            p = phrases[cur]
            # look ahead so the camera is already making room when a big word lands
            vis = [w for w in p["words"] if w["t"] <= now + 0.25] or p["words"][:1]
            x0, y0, x1, y1 = cluster_bounds(vis)
            # camera: keep the growing cluster centred, zoom out as it widens
            target = min(1.7, (W * 0.88) / max(1, x1 - x0))
            if not hasattr(render, "_cam") or render._cam["phrase"] != cur:
                render._cam = dict(phrase=cur, scale=target, x=(x0 + x1) / 2,
                                   y=(y0 + y1) / 2)
            cam = render._cam
            lerp = 1 - math.exp(-14.0 / fps)
            cam["scale"] += (target - cam["scale"]) * lerp
            cam["x"] += ((x0 + x1) / 2 - cam["x"]) * lerp
            cam["y"] += ((y0 + y1) / 2 - cam["y"]) * lerp
            drift = 1.0 + 0.012 * math.sin(now * 0.9)  # slow breathing push-in
            sc = cam["scale"] * drift
            p["_scale"] = sc
            cx = W / 2 - cam["x"] * sc + 8 * math.sin(now * 0.6)
            cy = H * 0.42 - cam["y"] * sc + 6 * math.cos(now * 0.5)

            # out-of-focus echo of the cluster, bigger, lower, behind
            echo = draw_cluster(p["words"], now, fg, sc * 1.35,
                                W / 2 - cam["x"] * sc * 1.35 - 40,
                                H * 0.80 - cam["y"] * sc * 1.35, 0.55,
                                size=(W, H))
            small = echo.resize((W // 4, H // 4), Image.BILINEAR)
            small = small.filter(ImageFilter.GaussianBlur(7))
            frame.paste(small.resize((W, H), Image.BILINEAR), (0, 0),
                        small.resize((W, H), Image.BILINEAR))

            for lay in layers_sharp:
                frame.paste(lay, (0, 0), lay)
            sharp = draw_cluster(p["words"], now, fg, sc, cx, cy)
            # soft glow under the sharp text
            glow = sharp.resize((W // 4, H // 4), Image.BILINEAR).filter(
                ImageFilter.GaussianBlur(5)).resize((W, H), Image.BILINEAR)
            ga = np.asarray(glow).copy()
            ga[..., 3] = (ga[..., 3] * 0.35).astype(np.uint8)
            glow = Image.fromarray(ga)
            frame.paste(glow, (0, 0), glow)
            frame.paste(sharp, (0, 0), sharp)

        arr = np.asarray(frame).astype(np.float32)
        arr *= vign
        fade = spec.get("end_fade", 0.6)
        if fade and now > duration - fade:  # settle into the background at the end
            k_f = ease_in_out((now - (duration - fade)) / fade)
            arr = arr * (1 - k_f) + np.array(bg, np.float32) * vign * k_f
        g = grains[fi % len(grains)]
        g = np.repeat(np.repeat(g, 2, 0), 2, 1)[..., None]
        arr += g
        proc.stdin.write(np.clip(arr, 0, 255).astype(np.uint8).tobytes())
        if fi % 60 == 0:
            print(f"  frame {fi}/{n}", file=sys.stderr)

    proc.stdin.close()
    proc.wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("out")
    ap.add_argument("--audio")
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    render(json.loads(Path(a.spec).read_text()), a.out, a.audio, a.preview)
