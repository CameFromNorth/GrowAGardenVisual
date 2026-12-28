"""Type that burns: Fraunces (SIL OFL), lit from below by the flames.  Words catch fire letter by letter and go out as embers."""
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fire import _n1, _n2, jit

FONT = str(Path(__file__).resolve().parent / "fonts/Fraunces-VF.ttf")
CREAM = (1.0, .80, .54)


@lru_cache(None)
def font(size, wght=800):
    f = ImageFont.truetype(FONT, size)
    f.set_variation_by_axes([144 if size > 90 else 72, wght, 100, 0])                    # optical size, weight, softness, no wonk
    return f


@lru_cache(None)
def line(text, size, wght=800, track=-.012, ss=2):
    """mask of one line at ss x size and a map that says which letter each column belongs to -> (mask, letters, ox, oy, width px, ss)"""
    f = font(size * ss, wght)
    x, xs = 0.0, []
    for i, c in enumerate(text):
        xs.append(x)
        k = f.getlength(text[i:i + 2]) - f.getlength(text[i + 1:i + 2]) if i + 1 < len(text) else f.getlength(c)
        x += k + track * size * ss
    x -= track * size * ss
    pad, asc, dsc = int(.12 * size * ss), int(1.0 * size * ss), int(.32 * size * ss)
    A = np.zeros((asc + dsc, int(x) + 2 * pad), np.float32)
    K, B = np.zeros_like(A), np.zeros_like(A)
    for i, (c, q) in enumerate(zip(text, xs)):
        im = Image.new("L", (A.shape[1], A.shape[0]), 0)
        ImageDraw.Draw(im).text((pad + q, asc), c, font=f, fill=255, anchor="ls")
        m = np.asarray(im, np.float32) / 255
        d = cv2.dilate(m, np.ones((7, 7), np.uint8))    # the soft rim belongs to the letter too
        K = np.where(d > B, i, K)
        A, B = np.maximum(A, m), np.maximum(B, d)
    return A, K.astype(np.float32), pad, asc, x / ss, ss


def width(text, size, wght=800, track=-.012):
    return line(text, size, wght, track)[4]


@jit
def _type(D, A, K, x0, y0, sc, ox, oy, t, on, off, step, r, g, b, cap, alpha, top):
    """on, off = seconds at which the line catches fire and goes out; step = delay from letter to letter; cap = height of the type"""
    h, w = A.shape
    H_, W_ = D.shape[0], D.shape[1]
    for y in range(max(0, int(y0 - oy * sc) - 1), min(H_, int(y0 + (h - oy) * sc) + 2)):
        for x in range(max(0, int(x0 - ox * sc) - 1), min(W_, int(x0 + (w - ox) * sc) + 2)):
            u, v = (x + .5 - x0) / sc + ox - .5, (y + .5 - y0) / sc + oy - .5
            if u < 0 or v < 0 or u >= w - 1 or v >= h - 1:
                continue
            i, j = int(u), int(v)
            f, q = u - i, v - j
            a = (A[j, i] * (1 - f) + A[j, i + 1] * f) * (1 - q) + (A[j + 1, i] * (1 - f) + A[j + 1, i + 1] * f) * q
            if a < .003:
                continue
            k = K[j + (1 if q > .5 and A[j + 1, i] > A[j, i] else 0), i + (1 if f > .5 else 0)]
            s = t - on - k * step
            if s <= 0:
                continue
            z = (y0 - y) / cap                          # 0 at the baseline, 1 at the top of the letters
            c = min(1.0, s / .10)
            hot = math.exp(-s / .16)
            e = 0.0
            if t > off:                                 # burns out from the top down
                e = (t - off) / .30 + .30 * (z - .5) + .10 * _n2(x * .045, y * .045, 3.0)
                e = 0.0 if e < 0 else 1.0 if e > 1 else e
            li = (top + (1 - top) * max(0.0, min(1.0, 1 - z))) * (1 + .035 * _n1(t * 5.0, 9.0))
            R, G, B = r * li + hot * 1.5, g * li + hot * .95, b * li + hot * .42
            if e > 0:                                   # cream -> orange -> dark red -> nothing
                R, G, B = R * (1 - e) ** .8 * (1 + .5 * e), G * (1 - e) ** 2.0, B * (1 - e) ** 3.6
                c *= 1 - e ** 3
            a *= c * alpha
            D[y, x, 0] += a * (R - D[y, x, 0])
            D[y, x, 1] += a * (G - D[y, x, 1])
            D[y, x, 2] += a * (B - D[y, x, 2])


def text(D, s, x, y, size, t, on=-9.0, off=99.0, anchor="m", wght=800, col=CREAM, lum=.86, alpha=1.0, step=.014, zoom=1.0, top=.62, track=-.012):
    """baseline at y; x = left end, middle or right end"""
    A, K, ox, oy, w, ss = line(s, size, wght, track)
    x -= {"l": 0, "m": w / 2, "r": w}[anchor] * zoom
    if t > on and t < off + .5:
        _type(D, A, K, x, y, zoom / ss, ox, oy, t, on, off, step, col[0] * lum, col[1] * lum, col[2] * lum, .70 * size * zoom, alpha, top)


@jit
def _burn(D, A, x0, y0, sc, ox, oy, t, p, size):
    """burning letters: tongues rise from the edges of the mask"""
    h, w = A.shape
    H_, W_ = D.shape[0], D.shape[1]
    up = .58 * size                                     # tongues this high, screen px
    N = 34
    for y in range(max(0, int(y0 - oy * sc - up)), min(H_, int(y0 + (h - oy) * sc) + 2)):
        for x in range(max(0, int(x0 - ox * sc - .1 * size)), min(W_, int(x0 + (w - ox) * sc + .1 * size) + 2)):
            m = heat = 0.0
            j = math.sin(x * 12.9898 + y * 78.233) * 43758.5453
            j -= math.floor(j)
            n = .5 + .5 * _n2(x / size * 7.0, y / size * 2.4 + t * 4.6, 13.0)
            n = n * n * (3 - 2 * n)
            for k in range(N):                          # look for fuel below this point
                q = (k + j * (k > 0)) / (N - 1)
                d = q * up
                sx = x + .5 + (.10 * _n2(x / size * 4.0 + 3.1, y / size * 3.0 + q * 1.3 + t * 5.0, 2.0) + .035 * _n2(x / size * 11.0, y / size * 8.0 + t * 9.5, 7.0)) * size * q
                u, v = (sx - x0) / sc + ox - .5, (y + .5 + d - y0) / sc + oy - .5
                if u < 0 or v < 0 or u >= w - 1 or v >= h - 1:
                    continue
                i_, j_ = int(u), int(v)
                f, g = u - i_, v - j_
                a = (A[j_, i_] * (1 - f) + A[j_, i_ + 1] * f) * (1 - g) + (A[j_ + 1, i_] * (1 - f) + A[j_ + 1, i_ + 1] * f) * g
                if k == 0:
                    m = a
                e = a * max(0.0, 1 - q / (.16 + .84 * n)) ** 1.3
                if e > heat:
                    heat = e
            heat *= p
            m *= min(1.0, p * 1.4)
            if heat > .01:
                D[y, x, 0] += 1.7 * heat ** 1.15
                D[y, x, 1] += .95 * heat ** 2.0
                D[y, x, 2] += .45 * heat ** 4.0
            if m > .01:                                 # the letter itself: nearly white, always readable
                D[y, x, 0] += m * (2.1 - D[y, x, 0]) * .92
                D[y, x, 1] += m * (1.55 - D[y, x, 1]) * .92
                D[y, x, 2] += m * (.80 - D[y, x, 2]) * .92


def burning(D, s, x, y, size, t, p, zoom=1.0):
    """a word made of fire, centre of the baseline at (x, y), p = strength 0..1"""
    A, K, ox, oy, w, ss = line(s, size, 900, -.03)
    if p > .01:
        _burn(D, A, x - w / 2 * zoom, y, zoom / ss, ox, oy, t, p, size * zoom)
