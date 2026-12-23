"""Our own one-line handwriting and sketch primitives (skia). Strokes are point lists, so a pencil can really write them."""
import math
import zlib
from functools import lru_cache

import numpy as np
import skia

# x right, y up, baseline 0, x-height 52, capitals 100. ';' separates strokes, '!' marks a corner.
G = {
 "0": (60, "32,99 10,82 4,48 10,14 28,0 48,12 56,50 50,84 30,99"), "1": (40, "6,76 26,100! 25,0"),
 "2": (60, "6,76 12,94 30,100 47,88 45,66 26,34 4,2! 56,3"), "3": (58, "6,88 26,100 47,88 43,64 22,54! 47,46 53,22 36,0 14,2 2,16"),
 "4": (64, "36,100 4,32! 60,34;44,60 42,0"), "5": (58, "50,98 13,98! 9,56! 28,62 49,50 53,26 38,3 16,0 2,12"),
 "6": (58, "46,98 20,74 6,38 10,9 30,0 49,12 51,34 34,50 14,42 7,28"), "7": (56, "4,97 54,98! 34,50 21,0"),
 "8": (60, "30,54 11,70 14,92 32,100 48,90 47,70 30,54 8,34 9,10 30,0 52,10 53,32 30,54"),
 "9": (56, "50,76 36,98 14,94 6,72 16,54 36,55 50,76! 48,40 30,0"),
 ".": (18, "5,2 10,2 10,7 5,7 5,2"), ",": (18, "9,6 8,-4 2,-14"), ":": (22, "9,10 12,10 12,14 9,14 9,10;9,46 12,46 12,50 9,50 9,46"),
 "-": (44, "4,40 38,42"), "–": (60, "4,47 56,49"), "+": (54, "4,44 50,45;27,68 27,20"), "=": (54, "4,56 50,57;4,32 50,33"),
 "'": (14, "8,102 5,80"), "?": (50, "4,80 14,98 34,98 44,80 32,60 24,44 24,28;24,4 26,6"), "!": (16, "8,100 8,28;8,4 9,6"),
 "A": (62, "0,0 30,100! 60,0;12,36 48,37"), "B": (58, "8,0 8,99;4,98 34,98 45,78 34,56 8,53! 44,48 53,24 40,3 4,0"),
 "C": (60, "54,82 36,100 14,86 4,50 12,14 34,0 56,14"), "D": (64, "9,0 9,98;2,99 34,94 58,66 56,30 36,4 2,0"),
 "E": (54, "49,99 8,99! 8,0! 51,1;8,52 42,53"), "F": (50, "49,99 8,99! 8,0;8,52 42,53"),
 "G": (64, "55,82 36,100 12,84 4,48 14,10 36,0 57,14 58,44! 36,44"), "H": (62, "8,100 8,0;54,100 54,0;8,52 54,53"),
 "I": (18, "9,100 8,0"), "J": (46, "38,100 39,24 25,0 8,6 2,22"), "K": (58, "8,100 8,0;50,100 10,46! 55,0"),
 "L": (50, "8,100 8,1! 48,1"), "M": (74, "4,0 11,100! 37,30! 63,100! 70,0"), "N": (62, "8,0 9,100! 53,0! 54,100"),
 "O": (70, "36,100 10,84 2,50 10,14 34,0 58,14 66,50 58,86 34,100"), "P": (54, "8,0 9,99;2,97 36,98 50,78 38,54 8,48"),
 "Q": (72, "36,100 10,84 2,50 10,14 34,0 58,14 66,50 58,86 34,100;42,24 70,-6"),
 "R": (60, "8,0 9,99;2,97 36,98 49,78 38,54 8,49;24,49 55,0"), "S": (56, "50,84 32,100 12,90 10,68 30,52 50,38 50,12 28,0 4,14"),
 "T": (60, "0,98 59,98;30,98 29,0"), "U": (62, "8,100 8,30 26,0 48,12 54,40 54,100"), "V": (56, "2,100 28,0! 54,100"),
 "W": (74, "2,100 18,0! 36,70! 54,0! 71,100"), "X": (56, "4,100 52,0;52,100 2,0"), "Y": (56, "4,100 29,52! 53,100;29,52 28,0"),
 "Z": (56, "4,98 52,98! 4,1! 54,2"),
 "a": (54, "44,44 26,54 9,40 6,14 22,0 38,12 44,42! 45,12 53,0"), "b": (50, "8,100 8,2;8,34 26,54 44,40 44,14 26,0 8,12"),
 "c": (47, "43,42 26,54 9,40 6,14 24,0 44,11"), "d": (55, "44,42 26,54 9,40 6,14 22,0 38,10 44,24;45,100 45,10 53,0"),
 "e": (49, "8,28 43,33! 37,50 22,54 8,40 6,14 24,0 45,11"), "f": (36, "39,90 28,100 18,84 18,0;4,54 36,55"),
 "g": (53, "44,44 26,54 9,40 8,16 24,4 40,16 45,30;46,54 45,-14 28,-32 8,-22"), "h": (52, "8,100 8,0;8,30 24,52 41,44 44,20 44,0"),
 "i": (18, "8,52 8,0;8,73 10,76"), "j": (26, "18,52 17,-16 2,-28;18,73 20,76"), "k": (46, "8,100 8,0;38,50 10,24! 43,0"),
 "l": (22, "8,100 8,14 18,0"), "m": (70, "7,52 7,0;7,34 20,53 32,44 33,20 33,0;33,34 46,53 59,44 61,20 61,0"),
 "n": (53, "8,52 8,0;8,32 24,53 41,44 45,20 45,0"), "o": (54, "28,54 9,42 5,22 12,4 28,0 45,12 48,34 40,50 26,54"),
 "p": (50, "8,52 8,-34;8,36 26,54 44,40 44,14 26,0 8,12"), "q": (53, "44,44 26,54 9,40 6,14 22,0 38,10 44,24;45,54 45,-34"),
 "r": (39, "8,52 8,0;8,30 20,50 36,50"), "s": (44, "38,45 22,54 10,42 22,29 38,16 27,0 4,8"),
 "t": (40, "18,84 18,12 28,0 38,6;4,54 36,55"), "u": (55, "8,52 8,18 20,0 38,12 43,30;44,52 44,12 53,0"),
 "v": (43, "2,52 21,0! 40,52"), "w": (59, "2,52 15,0! 29,40! 43,0! 57,52"), "x": (45, "4,52 40,0;40,52 4,0"),
 "y": (47, "4,52 23,4;43,52 22,-6 6,-32"), "z": (46, "4,52 40,52! 4,1! 43,1"),
}
GAP, SPACE = 13, 40


def _spline(pts, step=5.0):
    """Catmull-Rom through pts [(x, y, corner)], sampled about every `step` units."""
    out, seg, n = [], [], len(pts)
    segs, cur = [], [pts[0]]
    for p in pts[1:]:
        cur.append(p)
        if p[2]:
            segs.append(cur)
            cur = [p]
    if len(cur) > 1:
        segs.append(cur)
    for s in segs:
        P = [np.array(p[:2], float) for p in s]
        closed = len(P) > 4 and np.linalg.norm(P[0] - P[-1]) < 6
        ext = [P[-2] if closed else 2 * P[0] - P[1]] + P + [P[1] if closed else 2 * P[-1] - P[-2]]
        for i in range(1, len(ext) - 2):
            a, b, c, d = ext[i - 1:i + 3]
            m = max(1, int(np.linalg.norm(c - b) / step))
            for j in range(m):
                t = j / m
                out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
        out.append(P[-1])
    return np.array(out)


def parse(s, step=5.0):
    return [_spline([(float(p.rstrip("!").split(",")[0]), float(p.rstrip("!").split(",")[1]), p.endswith("!")) for p in st.split()], step)
            for st in s.split(";")]


@lru_cache(None)
def glyph(c):
    w, s = G[c]
    return w, parse(s)


def seed(*a):
    return zlib.crc32(repr(a).encode())


def wobble(p, amp, sd, wave=60.0):
    """Smooth random displacement along the line (this is the 'boil')."""
    p = np.asarray(p, np.float32)
    if amp <= 0 or len(p) < 2:
        return p
    r = np.random.default_rng(sd)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    m = max(2, int(s[-1] / wave) + 3)
    kn = np.linspace(0, max(s[-1], 1e-3), m)
    d = np.stack([np.interp(s, kn, r.normal(0, 1, m)) for _ in range(2)], 1)
    return p + amp * (0.75 * d + 0.5 * r.normal(0, 1, 2)).astype(np.float32)


def layout(text, size, mono=False):
    """[(points in px, y down)] of a line of handwriting with cap height `size`, and its width."""
    k, x, out = size / 100, 0.0, []
    for i, c in enumerate(text):
        if c == " ":
            x += SPACE
            continue
        w, st = glyph(c)
        ox = (60 - w) / 2 if mono and c.isdigit() else 0
        r = np.random.default_rng(seed(text, i))
        dy, sh, sc = r.normal(0, 1.8), r.normal(0.07, 0.015), r.normal(1, 0.022)
        for p in st:
            q = p * sc
            out.append(np.stack([(x + ox + q[:, 0] + sh * q[:, 1]) * k, -(q[:, 1] + dy) * k], 1))
        x += (60 if mono and c.isdigit() else w) + GAP
    return out, (x - GAP) * k


def path_of(p, close=False):
    b = skia.PathBuilder() if hasattr(skia, "PathBuilder") else skia.Path()
    b.addPolygon([skia.Point(float(a), float(c)) for a, c in p], close)
    return b.detach() if hasattr(b, "detach") else b


def cut(lines, frac):
    """The first `frac` of the total length of several strokes, and the current pen point."""
    if frac >= 1:
        return lines, None
    L = [np.hypot(*np.diff(p, axis=0).T).sum() + 12 for p in lines]
    left, out, tip = frac * sum(L), [], (lines[0][0] if len(lines) else None)
    for p, l in zip(lines, L):
        if left >= l:
            out.append(p)
            left -= l
            tip = p[-1]
            continue
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        m = int(np.searchsorted(s, left))
        if m > 1:
            out.append(p[:m])
        tip = p[max(0, min(m, len(p)) - 1)]
        break
    return out, tip


_tex = {}


def grain(col, alpha=1.0, lo=0.16, hi=0.55, key="p"):
    """Pencil lead: a colour whose alpha follows the tooth of the paper (tiled noise, fixed to the page)."""
    k = (tuple(col), round(alpha, 3), lo, hi, key)
    if k not in _tex:
        import cv2
        r = np.random.default_rng(11)
        n = 512
        a = r.random((n, n)).astype(np.float32)
        f = sum(w * _norm(cv2.GaussianBlur(np.tile(a, (3, 3)), (0, 0), s)[n:2 * n, n:2 * n]) for s, w in ((0.7, 0.5), (1.6, 0.35), (4, 0.15)))
        f = np.argsort(np.argsort(f.ravel())).reshape(n, n) / (n * n)
        al = np.clip((f - lo) / (hi - lo), 0, 1) * 0.62 + 0.38
        px = np.zeros((n, n, 4), np.uint8)
        px[..., :3] = col
        px[..., 3] = 255 * alpha * al
        im = skia.Image.fromarray(px, skia.kRGBA_8888_ColorType, skia.kUnpremul_AlphaType)
        _tex[k] = im.makeShader(skia.TileMode.kRepeat, skia.TileMode.kRepeat, skia.SamplingOptions(skia.FilterMode.kLinear), skia.Matrix.Scale(.62, .62))
    return _tex[k]


def _norm(a):
    return (a - a.mean()) / a.std()


LEAD = (52, 52, 58)
INK = (24, 28, 54)


_paints = {}


def paint(col=LEAD, w=4.0, alpha=1.0, pencil=True, fill=False):
    if pencil:                                  # setShader costs 60 ms in skia-python, copying a paint costs nothing
        if col not in _paints:
            q = skia.Paint(AntiAlias=True)
            q.setShader(grain(col, 1.0))
            _paints[col] = q
        p = skia.Paint(_paints[col])
    else:
        p = skia.Paint(AntiAlias=True)
        p.setColor(skia.Color(*col))
    p.setAlphaf(float(alpha))
    p.setStrokeWidth(float(w))
    p.setStrokeCap(skia.Paint.kRound_Cap)
    p.setStrokeJoin(skia.Paint.kRound_Join)
    p.setStyle(skia.Paint.kFill_Style if fill else skia.Paint.kStroke_Style)
    return p


def stroke(cv, lines, col=LEAD, w=4.0, alpha=1.0, amp=1.0, sd=0, pencil=True, double=True, wave=60.0):
    a, b = paint(col, w, alpha, pencil), paint(col, w * 0.55, alpha * 0.6, pencil)
    for i, p in enumerate(lines):
        if len(p) < 2:
            continue
        cv.drawPath(path_of(wobble(p, amp, seed(sd, i), wave)), a)
        if double:
            cv.drawPath(path_of(wobble(p, amp * 1.9, seed(sd, i, 1), wave)), b)


def line(a, b, step=14.0):
    a, b = np.array(a, float), np.array(b, float)
    return a + (b - a) * np.linspace(0, 1, max(2, int(np.hypot(*(b - a)) / step) + 1))[:, None]


def circle(cx, cy, r, turns=1.06, a0=-1.9, step=9.0, ry=None):
    t = np.linspace(a0, a0 + turns * 2 * math.pi, max(12, int(2 * math.pi * r * turns / step)))
    return np.stack([cx + r * np.cos(t), cy + (ry or r) * np.sin(t)], 1)
