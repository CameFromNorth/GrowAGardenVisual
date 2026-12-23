"""Pixel art for the arcade edit, all drawn here: font, piece sprites, stage, crowd. Canvas = 270x480 px (x4 on screen)."""
from __future__ import annotations
from functools import lru_cache
import math
import numpy as np
from PIL import Image, ImageDraw

W, H = 270, 480
BX, BY, SQ = 15, 116, 30                      # board origin (low-res px) and square size


def rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# ------------------------------------------------------------------ font: 5x7 drawings, thickened to 6x7
G = {
 "A": ".###.|#...#|#...#|#####|#...#|#...#|#...#", "B": "####.|#...#|#...#|####.|#...#|#...#|####.",
 "C": ".####|#....|#....|#....|#....|#....|.####", "D": "####.|#...#|#...#|#...#|#...#|#...#|####.",
 "E": "#####|#....|#....|####.|#....|#....|#####", "F": "#####|#....|#....|####.|#....|#....|#....",
 "G": ".####|#....|#....|#..##|#...#|#...#|.####", "H": "#...#|#...#|#...#|#####|#...#|#...#|#...#",
 "I": "###|.#.|.#.|.#.|.#.|.#.|###", "J": "..###|....#|....#|....#|#...#|#...#|.###.",
 "K": "#...#|#..#.|#.#..|##...|#.#..|#..#.|#...#", "L": "#....|#....|#....|#....|#....|#....|#####",
 "M": "#.....#|##...##|#.#.#.#|#..#..#|#.....#|#.....#|#.....#", "N": "#....#|##...#|#.#..#|#..#.#|#...##|#....#|#....#",
 "O": ".###.|#...#|#...#|#...#|#...#|#...#|.###.", "P": "####.|#...#|#...#|####.|#....|#....|#....",
 "Q": ".###.|#...#|#...#|#...#|#.#.#|#..#.|.##.#", "R": "####.|#...#|#...#|####.|#.#..|#..#.|#...#",
 "S": ".####|#....|#....|.###.|....#|....#|####.", "T": "#####|..#..|..#..|..#..|..#..|..#..|..#..",
 "U": "#...#|#...#|#...#|#...#|#...#|#...#|.###.", "V": "#...#|#...#|#...#|#...#|.#.#.|.#.#.|..#..",
 "W": "#.....#|#.....#|#.....#|#..#..#|#.#.#.#|##...##|#.....#", "X": "#...#|#...#|.#.#.|..#..|.#.#.|#...#|#...#",
 "Y": "#...#|#...#|.#.#.|..#..|..#..|..#..|..#..", "Z": "#####|....#|...#.|..#..|.#...|#....|#####",
 "0": ".###.|#...#|#...#|#...#|#...#|#...#|.###.", "1": ".##|###|.##|.##|.##|.##|.##",
 "2": "####.|....#|....#|.###.|#....|#....|#####", "3": "####.|....#|....#|.###.|....#|....#|####.",
 "4": "#...#|#...#|#...#|#####|....#|....#|....#", "5": "#####|#....|#....|####.|....#|....#|####.",
 "6": ".###.|#....|#....|####.|#...#|#...#|.###.", "7": "#####|....#|....#|...#.|..#..|..#..|..#..",
 "8": ".###.|#...#|#...#|.###.|#...#|#...#|.###.", "9": ".###.|#...#|#...#|.####|....#|....#|.###.",
 ".": ".|.|.|.|.|.|#", ",": "..|..|..|..|..|.#|#.", "!": "#|#|#|#|#|.|#", "?": "####.|....#|....#|..##.|..#..|.....|..#..",
 ":": ".|.|#|.|.|#|.", "-": "....|....|....|####|....|....|....", "+": "......|..##..|..##..|######|######|..##..|..##..",
 "=": "....|....|####|....|####|....|....", "/": "....#|....#|...#.|..#..|.#...|#....|#....", "'": "#|#|.|.|.|.|.",
 "#": "..#..#.|..#..#.|#######|.#..#..|#######|#..#...|#..#...", " ": "..|..|..|..|..|..|..",
 "a": "....|....|.##.|...#|.###|#..#|.###", "b": "#...|#...|###.|#..#|#..#|#..#|###.", "c": "....|....|.###|#...|#...|#...|.###",
 "d": "...#|...#|.###|#..#|#..#|#..#|.###", "e": "....|....|.##.|#..#|####|#...|.###", "f": ".##|#..|###|#..|#..|#..|#..",
 "g": "....|....|.###|#..#|.###|...#|###.", "h": "#...|#...|###.|#..#|#..#|#..#|#..#", "m": "........|........|#######.|##.##.##|##.##.##|##.##.##|##.##.##",
 "o": "....|....|.##.|#..#|#..#|#..#|.##.", "r": "...|...|#.#|##.|#..|#..|#..", "v": ".....|.....|#...#|#...#|#...#|.#.#.|..#..",
 "x": ".....|.....|#...#|.#.#.|..#..|.#.#.|#...#",
}


@lru_cache(None)
def glyph(c):
    m = np.array([[x == "#" for x in r] for r in G[c].split("|")])
    m = np.pad(m, ((0, 0), (0, 1)))
    if c not in "1#+m":
        m = m | np.pad(m, ((0, 0), (1, 0)))[:, :-1]
    return m[:, :-1] if c in "1#+m" else m


def scale2(m):
    """EPX/Scale2x on a mask: keeps diagonals crisp."""
    p = np.pad(m, 1)
    a, b, c, d, e = p[:-2, 1:-1], p[1:-1, 2:], p[1:-1, :-2], p[2:, 1:-1], m
    o = np.repeat(np.repeat(m, 2, 0), 2, 1)
    o[0::2, 0::2] = np.where((c == a) & (c != d) & (a != b), a, e)
    o[0::2, 1::2] = np.where((a == b) & (a != c) & (b != d), b, e)
    o[1::2, 0::2] = np.where((d == c) & (d != b) & (c != a), c, e)
    o[1::2, 1::2] = np.where((b == d) & (b != a) & (d != c), d, e)
    return o


@lru_cache(None)
def text_mask(s, k=1):
    out = []
    for c in s:
        out += [glyph(c), np.zeros((7, 1), bool)]
    m = np.concatenate(out[:-1], 1)
    if k == 3:
        big = scale2(scale2(m)); h, w = m.shape                    # 4x -> 3x by nearest pick
        yi = (np.arange(h * 3) * 4 / 3 + .5).astype(int); xi = (np.arange(w * 3) * 4 / 3 + .5).astype(int)
        return big[yi][:, xi]
    if k == 5:
        big = scale2(scale2(scale2(m))); h, w = m.shape
        yi = (np.arange(h * 5) * 8 / 5 + .8).astype(int); xi = (np.arange(w * 5) * 8 / 5 + .8).astype(int)
        return big[yi][:, xi]
    raw, n = m, k
    while k > 1:
        m = scale2(m); k //= 2
    x = 0
    for c in s:                                                # square corners for the plus sign, Scale2x would turn it into a diamond
        w = glyph(c).shape[1]
        if c == "+" and n > 1:
            m = m.copy(); m[:, x * n:(x + w) * n] = np.repeat(np.repeat(raw[:, x:x + w], n, 0), n, 1)
        x += w + 1
    return m


def dilate(m, diag=True):
    p = np.pad(m, 1); o = p.copy()
    o[1:] |= p[:-1]; o[:-1] |= p[1:]; o[:, 1:] |= p[:, :-1]; o[:, :-1] |= p[:, 1:]
    if diag:
        q = o.copy(); o[1:] |= q[:-1] & False
        o[1:, 1:] |= p[:-1, :-1]; o[:-1, 1:] |= p[1:, :-1]; o[1:, :-1] |= p[:-1, 1:]; o[:-1, :-1] |= p[1:, 1:]
    return o


FILL = {"white": ("#ffffff", "#ffffff", "#c9d6ff"), "gold": ("#fff7b0", "#ffd21f", "#ff8a00"), "fire": ("#fff27a", "#ff9a1f", "#ff2e2e"),
        "red": ("#ffb0a0", "#ff4a4a", "#d3122f"), "blue": ("#d6fbff", "#46c8ff", "#2378f0"), "green": ("#e6ffb0", "#7cf03c", "#1fae4e"),
        "grey": ("#c9c4e0", "#a7a0c8", "#8a82b4"), "black": ("#140a24",) * 3, "pink": ("#ffd9f4", "#ff6ad0", "#c42ac0")}


@lru_cache(None)
def text(s, k=1, fill="white", ol="#140a24", shadow=1):
    """Text sprite: gradient fill in bands, 1 px outline (k>=3: 2 px), hard drop shadow."""
    m = text_mask(s, k)
    n = 2 if k >= 3 else 1
    m = np.pad(m, ((0, shadow), (0, 0)))
    big = m
    for _ in range(n):
        big = dilate(big)
    full = big.copy()
    for i in range(1, shadow + 1):
        full[i:] |= big[:-i]
    h, w = full.shape
    a = np.zeros((h, w, 4), np.uint8)
    a[full] = (*rgb(ol), 255)
    f = [rgb(c) for c in FILL[fill]]
    hh = m.shape[0] - shadow
    row = np.zeros((m.shape[0], 3), np.uint8)
    for y in range(m.shape[0]):
        v = y / max(1, hh - 1)
        row[y] = f[0] if v < .3 else f[1] if v < .67 else f[2]
    ys, xs = np.nonzero(m)
    a[ys + n, xs + n, :3] = row[ys]
    return a


# ------------------------------------------------------------------ sprites
def blit(c, s, x, y, mode=None):
    """Hard-edged paste. mode: None | ('flat', rgb) | ('mul', f)."""
    x, y = int(round(x)), int(round(y)); h, w = s.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(c.shape[1], x + w), min(c.shape[0], y + h)
    if x0 >= x1 or y0 >= y1:
        return
    p = s[y0 - y:y1 - y, x0 - x:x1 - x]; m = p[..., 3] > 127
    d = c[y0:y1, x0:x1]
    if mode is None:
        d[m] = p[m][:, :3]
    elif mode[0] == "flat":
        d[m] = mode[1]
    elif mode[0] == "mul":
        d[m] = (p[m][:, :3] * mode[1]).astype(np.uint8)
    elif mode[0] == "mix":
        d[m] = (p[m][:, :3] * (1 - mode[2]) + np.array(mode[1]) * mode[2]).astype(np.uint8)


def ctext(c, s, cx, y, k=1, fill="white", **kw):
    t = text(s, k, fill, **kw)
    blit(c, t, cx - t.shape[1] / 2, y)


# half-widths per row, top to bottom (small-sprite pixels), drawn by hand
LATHE = {
 "P": [2.5, 4, 5, 5, 5, 4, 2.5, 5.5, 5.5, 3, 3.5, 4.5, 6.5, 8, 8, 8],
 "R": [9, 9, 9, 9, 9, 8, 6, 5.5, 5.5, 5.5, 5.5, 6, 6, 6.5, 7, 7, 8, 9.5, 10, 10, 10],
 "B": [1.5, 2, 1.5, 2, 3, 4, 5, 5.5, 6, 6, 6, 5.5, 4.5, 3, 6.5, 6.5, 3, 3, 3, 3, 3.5, 4, 4.5, 5.5, 7, 9, 9, 9, 9],
 "Q": [0, 0, 0, 0, 0, 0, 0, 0, 0, 8.5, 7, 5, 8, 8, 4, 4, 4, 4, 4.5, 5, 6, 7, 8, 10, 10.5, 10.5, 10.5],
 "K": [0, 0, 0, 0, 0, 4, 7, 8, 8.5, 8.5, 8, 7, 6, 8.5, 8.5, 5, 5, 5, 5.5, 5.5, 6, 6.5, 7.5, 9, 10.5, 11, 11, 11],
 "N": [0] * 18 + [6, 6.5, 7.5, 9, 10, 10, 10],
}
SASH = {"P": 7, "R": 6, "B": 14, "Q": 12, "K": 13, "N": 16}
SP_W, SP_H = 28, 32                                   # sprite box; the foot line is the last row
PAL = {"w": ("#7a6590", "#a892b2", "#d3bfc0", "#f2e2cc", "#fffaf0"), "b": ("#0e091f", "#1b1434", "#2e2450", "#4b3e7e", "#a194e0")}
OUTL = {"w": "#2a1838", "b": "#b4a9ee"}
BAND = {"w": ("#1c5fe0", "#3fb4ff", "#b8ecff"), "b": ("#b3122e", "#ff3d4d", "#ffb0a0")}
KNIGHT = [(6.5, 18), (7.5, 13.5), (9, 11.5), (4.8, 12.8), (2.6, 11.4), (2.6, 9.2), (7.2, 5), (8.6, 2.6), (9, .2), (11.2, 2.2),
          (13.6, 1.6), (17, 3.6), (19.4, 7), (20.2, 11.5), (19.6, 18)]


def _mask(p, k, ss=4):
    """Vector shape of piece p at scale k -> (mask, dark cut mask, lathe-only mask)."""
    w, h = SP_W * k, SP_H * k; S = ss
    im = Image.new("L", (int(w * S), int(h * S))); d = ImageDraw.Draw(im); f = k * S
    L = LATHE[p]; top = SP_H - 1 - len(L); cx = SP_W / 2
    ys = np.arange(int(h * S)) / f - top
    for i, y in enumerate(ys):
        if 0 <= y < len(L):
            if k == 1:
                hw = L[int(y)]
            else:
                j = min(int(y), len(L) - 1); fr = y - j; n = L[min(j + 1, len(L) - 1)]
                hw = L[j] + (n - L[j]) * max(0, (fr - .45) / .55) if abs(n - L[j]) < 2.6 or L[j] == 0 else L[j]
            if hw > 0:
                d.line([((cx - hw) * f, i), ((cx + hw) * f - 1, i)], fill=255)
    P = lambda pts: [((x) * f, (y + top) * f) for x, y in pts]
    cut = Image.new("L", im.size); dc = ImageDraw.Draw(cut)
    if p == "R":
        for a, b in ((9, 12), (16, 19)):
            d.rectangle([a * f, (top - .1) * f, b * f - 1, (top + 3) * f - 1], fill=0)
        for a, b in ((10, 12), (15, 17), (19, 21)):
            dc.rectangle([a * f, (top + 12) * f, b * f - 1, (top + 13) * f - 1], fill=90)
    if p == "B":
        dc.polygon(P([(17, 4), (20, 6.4), (15, 11.6), (13, 10)]), fill=255)
    if p == "Q":
        if k == 1:                                             # small size: five prongs with deep gaps, pixel by pixel
            for pts in (((2, 1, 4, 3), (3, 3, 5, 5), (4, 5, 7, 9)), ((8, -1, 10, 1), (8, 1, 10, 5), (7, 5, 11, 9)), ((13, -2, 15, 0), (13, 0, 15, 5), (12, 4, 16, 9)),
                        ((18, -1, 20, 1), (18, 1, 20, 5), (17, 5, 21, 9)), ((24, 1, 26, 3), (23, 3, 25, 5), (21, 5, 24, 9))):
                for x0, y0, x1, y1 in pts:
                    d.rectangle([x0 * f, (y0 + top) * f, x1 * f - 1, (y1 + top) * f - 1], fill=255)
            d.rectangle([5 * f, (top + 7) * f, 23 * f - 1, (top + 9) * f], fill=255)
            return np.asarray(im.resize((int(w), int(h)), Image.BOX)) > 127, np.zeros((int(h), int(w)), np.uint8)
        d.polygon(P([(5.5, 9.4), (2.6, 1.6), (8.4, 6), (9.4, .2), (12.4, 5.6), (14, -1), (15.6, 5.6), (18.6, .2), (19.6, 6), (25.4, 1.6), (22.5, 9.4)]), fill=255)
        for x, y in ((2.8, 1.4), (9.4, 0), (14, -1.4), (18.6, 0), (25.2, 1.4)):
            d.ellipse([(x - 1.5) * f, (y + top - 1.2) * f, (x + 1.5) * f, (y + top + 1.8) * f], fill=255)
    if p == "K":
        d.rectangle([12.9 * f, (top - 2) * f, 15.1 * f, (top + 6) * f], fill=255)
        d.rectangle([10 * f, (top + .1) * f, 18 * f - 1, (top + 2.1) * f], fill=255)
    if p == "N":
        o = 2.2
        d.polygon([((x + o) * f, (y + top) * f) for x, y in KNIGHT], fill=255)
        dc.ellipse([(9.2 + o) * f, (top + 5.6) * f, (11 + o) * f, (top + 7.4) * f], fill=255)
        dc.line([((14.6 + o) * f, (top + 4) * f), ((17 + o) * f, (top + 9) * f), ((16.6 + o) * f, (top + 16) * f)], fill=120, width=int(1.1 * f))
        dc.line([((3.6 + o) * f, (top + 11.2) * f), ((6 + o) * f, (top + 10.4) * f)], fill=120, width=max(1, int(.8 * f)))
    g = lambda i: np.asarray(i.resize((int(w), int(h)), Image.BOX))
    return g(im) > 127, g(cut)


BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16


@lru_cache(None)
def piece(p, col, frame=0, k=1, flip=False):
    """Shaded sprite with a 1 px outline and a team sash (blue = Byrne, red = Fischer)."""
    m, cut = _mask(p, k); h, w = m.shape
    pal = np.array([rgb(c) for c in PAL[col]]); a = np.zeros((h, w, 4), np.uint8)
    lum = np.zeros((h, w)); wid = m.sum(1)
    for y in range(h):
        xs = np.nonzero(m[y])[0]
        if len(xs):
            c, r = (xs[0] + xs[-1]) / 2, (xs[-1] - xs[0] + 1) / 2
            u = (np.arange(w) - c) / r; v = np.clip(1 - u * u, 0, 1) ** .5
            lum[y] = .12 + .74 * np.clip(v * .75 - u * .55, 0, 1)
            above = wid[y - k] if y >= k else 0
            if wid[y] > above + 2 * k and p != "N":
                lum[y] += .22
            if above > wid[y] + 2 * k:
                lum[y] -= .25
    ys, xs = np.mgrid[:h, :w]
    if k == 1:
        q = np.clip(np.floor(lum * 5), 0, 4).astype(int)
    else:
        q = np.clip(np.floor(lum * 5 + (BAYER[ys % 4, xs % 4] - .5) * .9), 0, 4).astype(int)
    a[..., :3] = pal[q]; a[..., 3] = m * 255
    dk = np.array(rgb(OUTL[col])) if col == "w" else np.array(rgb("#f0eaff"))
    c1 = (cut > 60) & m
    a[c1, :3] = dk if p != "R" else pal[1]
    L = LATHE[p]; top = SP_H - 1 - len(L)
    if p in "QK":                                              # gold crown / gold cross: queen and king read at a glance
        gold = np.array([rgb(c) for c in ("#9a4a12", "#d07a14", "#f5a91c", "#ffd23a", "#fff3a0")]); lim = (9 if p == "Q" else 6) + top
        g_ = m & (ys < lim * k); a[g_, :3] = gold[np.clip(q, 1, 4)][g_]
    sy = int((SASH[p] + top) * k); sh = 2 * k
    b = [np.array(rgb(c)) for c in BAND[col]]
    for y in range(sy, sy + sh):
        x_ = np.nonzero(m[y])[0]
        a[y, x_, :3] = np.where((x_ < x_[0] + len(x_) * .3)[:, None], b[2] if y == sy else b[1], np.where((x_ > x_[0] + len(x_) * .75)[:, None], b[0], b[1]))
    im = Image.fromarray(a); d = ImageDraw.Draw(im)
    x1 = np.nonzero(m[sy])[0][-1]                               # the two sash tails behind the knot
    for j, (dx, dy) in enumerate((((5, 2), (4, 5)), ((5, 0), (5, 4)))[frame]):
        c = tuple(int(v) for v in b[1 - j]) + (255,)
        if k == 1:
            d.line([(x1, sy + j), (x1 + dx - 1, sy + dy)], fill=c)
        else:
            d.line([(x1, sy + j * k), (x1 + dx * k * .5, sy + dy * k * .3 + k), (x1 + dx * k, sy + dy * k)], fill=c, width=int(1.6 * k))
    a = np.array(im); m2 = a[..., 3] > 0
    o = m2.copy(); o[1:] |= m2[:-1]; o[:-1] |= m2[1:]; o[:, 1:] |= m2[:, :-1]; o[:, :-1] |= m2[:, 1:]
    if k > 1:
        o2 = o.copy(); o2[1:] |= o[:-1]; o2[:-1] |= o[1:]; o2[:, 1:] |= o[:, :-1]; o2[:, :-1] |= o[:, 1:]; o = o2
    e = o & ~m2
    a[e] = (*rgb(OUTL[col]), 255)
    if col == "b" and k == 1:                                   # cool rim light so dark pieces stay readable on dark squares
        rim = np.zeros_like(m2); mm = m2
        rim[:, 1:] |= mm[:, 1:] & ~mm[:, :-1]
        rim &= m & ~((p in "QK") & (np.mgrid[:h, :w][0] < ((9 if p == "Q" else 6) + SP_H - 1 - len(L))))
        a[rim, :3] = rgb("#8f82d6")
    if flip:
        a = a[:, ::-1]
    return a


# ------------------------------------------------------------------ stage
def sky(kind):
    """Banded sky: 'dusk' normal play, 'night' quiet, 'super' is animated elsewhere."""
    bands = {"dusk": ["#1a1040", "#2b1560", "#4a1c7c", "#7a2490", "#b03090", "#e0487c", "#ff7a5c", "#ffb05a"],
             "night": ["#07061a", "#0b0a28", "#100e36", "#171344", "#1f1852", "#281d5e", "#322368", "#3c2a70"]}[kind]
    c = np.zeros((H, W, 3), np.uint8); n = len(bands); ys, xs = np.mgrid[:H, :W]
    v = np.clip((ys / 120) * (n - 1) + (BAYER[ys % 4, xs % 4] - .5) * .8, 0, n - 1).round().astype(int)
    c[:] = np.array([rgb(b) for b in bands])[v]
    r = np.random.default_rng(5)
    for _ in range(46):
        x, y = r.integers(0, W), r.integers(0, 60); c[y, x] = rgb("#ffe9c8") if r.random() < .6 else rgb("#b89cff")
    return c


def skyline(c, col, lit, seed, base, lo, hi, wmin, wmax):
    r = np.random.default_rng(seed); x = -4
    while x < W:
        w = int(r.integers(wmin, wmax)); h = int(r.integers(lo, hi)); y0 = base - h
        c[max(0, y0):H, max(0, x):x + w] = rgb(col)
        if r.random() < .45:                                   # stepped roof
            c[y0 - 4:y0, max(0, x + 3):x + w - 3] = rgb(col)
        elif r.random() < .5:                                  # water tank on legs
            tx = max(2, x + w // 2 - 4)
            c[y0 - 9:y0 - 3, tx:tx + 7] = rgb(col); c[y0 - 11:y0 - 9, tx + 2:tx + 5] = rgb(col)
            c[y0 - 3:y0, tx:tx + 1] = rgb(col); c[y0 - 3:y0, tx + 6:tx + 7] = rgb(col)
        for yy in range(y0 + 4, H, 6):
            for xx in range(x + 3, x + w - 3, 5):
                if 0 <= xx < W - 2 and r.random() < .42:
                    c[yy:yy + 2, xx:xx + 2] = rgb(lit)
        x += w + int(r.integers(0, 3))


LIGHT, DARK = "#8fb2e2", "#4a66b4"


def stage(kind):
    c = sky(kind)
    if kind == "dusk":
        ys, xs = np.mgrid[:H, :W]; sun = (xs - 205) ** 2 + (ys - 92) ** 2 < 30 ** 2
        sun &= ~((ys > 90) & ((ys - 90) % 7 < (ys - 88) // 9)); c[sun] = rgb("#ffe07a")
        skyline(c, "#7c2a78", "#ffa86a", 3, 116, 14, 38, 14, 26); skyline(c, "#3a1658", "#ffd36a", 8, 122, 4, 30, 18, 34)
    else:
        skyline(c, "#1a1546", "#4a4290", 3, 116, 14, 38, 14, 26); skyline(c, "#0e0a2a", "#6a5cb8", 8, 122, 4, 30, 18, 34)
    return c


def board(c):
    ys, xs = np.mgrid[384:H, :W]; v = np.clip((ys - 384) / 96 * 3 + (BAYER[ys % 4, xs % 4] - .5), 0, 3).round().astype(int)
    c[384:] = np.array([rgb(q) for q in ("#6a2a86", "#4a1f70", "#33175a", "#221046")])[v]      # haze behind the crowd
    x0, y0, n = BX, BY, SQ * 8
    c[y0 - 7:y0 + n + 7, x0 - 7:x0 + n + 7] = rgb("#0c0820")
    c[y0 - 6:y0 + n + 6, x0 - 6:x0 + n + 6] = rgb("#3a2a78")
    c[y0 - 6, x0 - 6:x0 + n + 6] = rgb("#8a74e0"); c[y0 - 1:y0 + n + 1, x0 - 1:x0 + n + 1] = rgb("#0c0820")
    r = np.random.default_rng(2)
    for rr in range(8):
        for f in range(8):
            lt = (rr + f) % 2 == 0; b = np.array(rgb(LIGHT if lt else DARK)); y, x = y0 + rr * SQ, x0 + f * SQ
            c[y:y + SQ, x:x + SQ] = b
            c[y, x:x + SQ] = np.clip(b * 1.12, 0, 255); c[y:y + SQ, x] = np.clip(b * 1.08, 0, 255)
            c[y + SQ - 1, x:x + SQ] = b * .88; c[y:y + SQ, x + SQ - 1] = b * .92
            for _ in range(3):                                  # worn tile specks
                a, e = r.integers(3, SQ - 5, 2); c[y + a, x + e:x + e + 2] = b * .93
    y = y0 + n + 6                                             # front face of the raised stage
    c[y:y + 34, x0 - 7:x0 + n + 7] = rgb("#0c0820"); c[y + 1:y + 33, x0 - 6:x0 + n + 6] = rgb("#241850")
    c[y + 1:y + 3, x0 - 6:x0 + n + 6] = rgb("#5a45b0")
    for x in range(x0 - 6, x0 + n + 6, 12):
        c[y + 5:y + 31, x:x + 1] = rgb("#1a1040")
    return c


@lru_cache(None)
def fan(i, arms):
    """One spectator from behind, 1950s hats included."""
    r = np.random.default_rng(100 + i); im = Image.new("RGBA", (34, 56)); d = ImageDraw.Draw(im)
    b = ["#1d1038", "#241344", "#180c30", "#2b174c"][i % 4]; rim = "#7a3f9c"
    d.ellipse([10, 14, 24, 32], fill=b); d.rounded_rectangle([3, 31, 31, 60], 8, fill=b); d.rectangle([14, 28, 20, 34], fill=b)
    h = i % 5
    if h in (0, 3):
        d.rectangle([7, 18, 27, 19], fill=b); d.rounded_rectangle([11, 9, 23, 19], 3, fill=b); d.line([(11, 17), (23, 17)], fill="#c4344e" if h else "#3a7ad8")
    elif h == 1:
        d.ellipse([8, 11, 26, 27], fill=b); d.ellipse([12, 7, 21, 14], fill=b)
    elif h == 2:
        d.pieslice([9, 11, 25, 27], 180, 360, fill=b); d.rectangle([22, 18, 29, 19], fill=b)
    if arms:
        for x0, x1 in ((6, 3), (28, 31)):
            d.line([(x0, 38), (x1, 12)], fill=b, width=4); d.ellipse([x1 - 3, 6, x1 + 3, 13], fill=b)
    a = np.array(im); m = a[..., 3] > 0
    top = m & ~np.pad(m, ((1, 0), (0, 0)))[:-1]
    a[top, :3] = rgb(rim)
    return a


def ko_mask(w=190, h=74):
    im = Image.new("L", (w * 4, h * 4)); d = ImageDraw.Draw(im); q = lambda p: [(x * 4, y * 4) for x, y in p]
    d.polygon(q([(4, 0), (26, 0), (24, 26), (50, 0), (80, 0), (46, 34), (76, 74), (46, 74), (22, 44), (20, 74), (0, 74)]), fill=255)
    d.polygon(q([(80, 58), (96, 58), (95, 74), (79, 74)]), fill=255)
    d.polygon(q([(116, 0), (158, 0), (174, 14), (170, 60), (152, 74), (112, 74), (98, 60), (102, 14)]), fill=255)
    d.polygon(q([(124, 20), (148, 20), (146, 54), (120, 54)]), fill=0)
    d.polygon(q([(178, 58), (190, 58), (189, 74), (177, 74)]), fill=255)
    return np.asarray(im.resize((w, h), Image.BOX)) > 127


@lru_cache(None)
def ko():
    m = np.pad(ko_mask(), ((3, 7), (3, 3))); a = np.zeros((*m.shape, 4), np.uint8)
    b = m
    for _ in range(3):
        b = dilate(b)[1:-1, 1:-1]
    f = b.copy()
    for i in range(1, 5):
        f[i:] |= b[:-i]
    a[f] = (*rgb("#140a24"), 255); b2 = dilate(m)[1:-1, 1:-1]; a[b2] = (255, 255, 255, 255)
    cols = ["#fff27a", "#ffd21f", "#ffae1f", "#ff7a1f", "#ff4a2e", "#e0203a"]
    ys, xs = np.mgrid[:m.shape[0], :m.shape[1]]
    v = np.clip((ys - 3) / 74 * 5 + (BAYER[ys % 4, xs % 4] - .5), 0, 5).round().astype(int)
    a[m, :3] = np.array([rgb(c) for c in cols])[v][m]
    return a


if __name__ == "__main__":
    from pathlib import Path
    c = board(stage("dusk")); ps = "RNBQKBNR"
    for f in range(8):
        for r, (p, col) in enumerate([(ps[f], "b"), ("P", "b"), (ps[f], "b"), ("P", "w"), ("P", "b"), (ps[f], "w"), ("P", "w"), (ps[f], "w")]):
            s = piece(p, col, f % 2, 1, False); blit(c, s, BX + f * SQ + 1, BY + r * SQ - 4)
    for i in range(12):
        blit(c, fan(i, i % 3 == 0), i * 24 - 12, 405 + (i % 2) * 14)
    ctext(c, "QUEEN SACRIFICE", 135, 80, 2, "gold"); ctext(c, "BYRNE", 60, 46, 2, "blue"); ctext(c, "FISCHER", 210, 46, 2, "red")
    ctext(c, "ABCDEFGHIJKLMNOPQRSTUV", 135, 4); ctext(c, "WXYZ 0123456789 .,!?:-+=/'#", 135, 16); ctext(c, "CamefromXegave abcdefgh Nxd4+", 135, 28)
    d = np.zeros((H, W, 3), np.uint8) + 60
    x = 0
    for i, p in enumerate("KQNRBP"):
        blit(d, piece(p, "w", 0, 3), (i % 3) * 88, i // 3 * 100); blit(d, piece(p, "b", 0, 3), (i % 3) * 88, 200 + i // 3 * 100)
    blit(d, ko(), 40, 400)
    o = np.concatenate([c, d], 1)
    Image.fromarray(o).resize((W * 8, H * 4), Image.NEAREST).save(Path(__file__).resolve().parents[2] / "build/edits/fischer-arcade/art.png")
