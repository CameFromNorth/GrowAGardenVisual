"""Look A: a collage of torn newsprint and old photo paper, scissor-cut halftone pieces, marker and tape; only the pawn and his track are yellow.
look_a.py -> stills a1 (first picture), a2 (12.exf7+), a3 (mate)      All print is made of random letters: no words, names or headlines."""
import math
import sys
from functools import lru_cache
from pathlib import Path

import chess
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import plan as P                                        # noqa: E402
from photo_set import cutout                            # noqa: E402

B, W, H = P.BUILD, P.W, P.H
SRC = P.ROOT / "build/edits/queen-for-king/sprites"
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
YEL = np.array([255, 208, 0], np.float32)
SQ, BX, BY = 116.0, 76.0, 640.0
R = np.random.default_rng


def font(size, name="LeagueGothic-Regular.ttf"):
    return ImageFont.truetype(str(HERE / "fonts" / name), int(size))


def noise(h, w, seed, cell, oct_=4):
    r, a = R(seed), np.zeros((h, w), np.float32)
    for o in range(oct_):
        c = max(1.5, cell / 2 ** o)
        a += cv2.resize(r.normal(0, 1, (int(h / c) + 3, int(w / c) + 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) / 1.8 ** o
    return a / a.std()


# ---- paper --------------------------------------------------------------------------------------------------------------------
def paper(h, w, seed, tone=236, warm=0.0, dirt=1.0):
    """fibres, a few creases, age at the edges; grey values 0..255"""
    v = tone + 2.6 * noise(h, w, seed, 220) * dirt + 1.5 * noise(h, w, seed + 1, 5, 2)
    r = R(seed)
    for _ in range(2):                                  # folds: one side lighter, one darker
        a, d = r.uniform(-.25, .25) + (math.pi / 2 if r.random() < .5 else 0), r.uniform(.25, .75)
        y, x = np.mgrid[:h, :w].astype(np.float32)
        q = (x - w * d) * math.cos(a) + (y - h * d) * math.sin(a)
        v += 7 * dirt * np.sign(q) * np.exp(-np.abs(q) / 5) - 5 * dirt * np.exp(-(q / 1.5) ** 2)
    return v[..., None] * np.array([1, 1 - .02 * warm, 1 - .07 * warm], np.float32)


def torn(h, w, seed, amp=9, inset=22, fibre=9, sides="lrtb"):
    """(matte, white torn fibre at the edge)"""
    y, x = np.mgrid[:h, :w].astype(np.float32)
    d = np.full((h, w), 1e4, np.float32)
    for n, s in enumerate("lrtb"):
        L = h if s in "lr" else w
        q = noise(1, L, seed * 7 + n, 90, 6)[0] * amp + inset
        e = {"l": x, "r": w - 1 - x, "t": y, "b": h - 1 - y}[s]
        q = (q[:, None] if s in "lr" else q[None]) if s in sides else 3.0
        d = np.minimum(d, e - q)
    f = fibre * (1 + .55 * noise(h, w, seed + 90, 26, 3))
    return np.clip(d + .5, 0, 1), np.clip(1 - (d - f) / 1.6, 0, 1)


def newsprint(h, w, seed, size=23, cols=3, tone=226, ink=58, head=False):
    """columns of invented print"""
    r = R(seed)
    im = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(im)
    f, g = font(size, "Gloock-Regular.ttf"), 26
    cw = (w - g * (cols + 1)) / cols
    L = "eeeeaaaoooiinnnttrrssllddhhuummccfgpbvwyk"
    for c in range(cols):
        x0, y = g + c * (cw + g), -r.integers(0, 40)
        while y < h:
            if head and r.random() < .035:
                y += size * 2.4
                d.text((x0, y), "".join(r.choice(list(L), int(r.integers(4, 7)))), font=font(size * 2.5, "Gloock-Regular.ttf"), fill=20, anchor="ls")
                y += size * .7
            x = x0 + (24 if r.random() < .10 else 0)
            while x < x0 + cw - size * 1.6:
                s = "".join(r.choice(list(L), int(r.integers(2, 9))))
                n = f.getlength(s)
                if x + n > x0 + cw:
                    break
                d.text((x, y), s, font=f, fill=0, anchor="ls")
                x += n + size * .30
            y += size * 1.24
        if c:
            d.line((x0 - g / 2, 0, x0 - g / 2, h), fill=90, width=2)
    m = 1 - np.asarray(im, np.float32) / 255
    m = m * np.clip(.80 + .16 * noise(h, w, seed + 5, 60), .35, 1)
    v = paper(h, w, seed, tone, dirt=.8)
    return v * (1 - m[..., None]) + ink * m[..., None]


class Page:
    """the picture: float RGB 0..255; things are laid on it with rotation and a real shadow"""

    def __init__(self, tone=60):
        self.I = np.full((H, W, 3), float(tone), np.float32)

    def lay(self, rgb, a, x, y, rot=0.0, s=1.0, anchor=(.5, .5), shadow=.55, lift=9, mul=False):
        h, w = a.shape
        c, q = math.cos(math.radians(rot)) * s, math.sin(math.radians(rot)) * s
        ox, oy = anchor[0] * w, anchor[1] * h
        M = np.float32([[c, -q, x - c * ox + q * oy], [q, c, y - q * ox - c * oy]])
        fl = cv2.INTER_AREA if s < .7 else cv2.INTER_CUBIC
        A = np.clip(cv2.warpAffine(a.astype(np.float32), M, (W, H), flags=fl), 0, 1)
        C = cv2.warpAffine(rgb.astype(np.float32), M, (W, H), flags=fl, borderMode=cv2.BORDER_REPLICATE)
        if shadow:
            for d, sg, k in ((lift * .35, 2.0, .55), (lift, lift * .9, .65)):
                S = cv2.GaussianBlur(cv2.warpAffine(A, np.float32([[1, 0, d], [0, 1, d * 1.2]]), (W, H)), (0, 0), sg)
                self.I *= (1 - shadow * k * S * (1 - A))[..., None]
        A = A[..., None]
        self.I = self.I * (1 - A + A * C / 255) if mul else self.I * (1 - A) + C * A

    def sheet(self, img, seed, x, y, rot=0, amp=9, sides="lrtb", fibre=9, **k):
        h, w = img.shape[:2]
        a, e = torn(h, w, seed, amp, fibre=fibre, sides=sides)
        e = (e * (1 if sides else 0))[..., None]
        self.lay(img * (1 - e) + (250 + 3 * noise(h, w, seed + 3, 8, 2)[..., None]) * e, a, x, y, rot, **k)


# ---- cut-outs -------------------------------------------------------------------------------------------------------------------
def dots(l, pitch, ang=33, soft=.16):
    """halftone: black and white stay clean, only the greys break up into dots"""
    h, w = l.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    u, v = (c * x + s * y) * 2 * math.pi / pitch, (-s * x + c * y) * 2 * math.pi / pitch
    t = .5 + .25 * (np.cos(u) + np.cos(v))
    return np.clip((l - (.10 + .80 * t)) / soft + .5, 0, 1)


def scissors(a, px, eps):
    """an outline cut with scissors: the silhouette plus a white margin, in short straight cuts"""
    m = int(px * 2.2)
    a = cv2.copyMakeBorder(a, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
    d = cv2.distanceTransform((a < .5).astype(np.uint8), cv2.DIST_L2, 5)
    c, _ = cv2.findContours((d < px).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    o = np.zeros(a.shape, np.uint8)
    cv2.fillPoly(o, [np.int32(cv2.approxPolyDP(q, eps, True)) * 16 for q in c], 255, cv2.LINE_AA, 4)
    return a, np.maximum(o.astype(np.float32) / 255, a), m


def cut(l, a, foot, colour, margin, pitch, eps):
    """l = tone 0..1.  -> rgb, matte, foot"""
    a, o, m = scissors(a, margin, eps)
    l = cv2.copyMakeBorder(l, m, m, m, m, cv2.BORDER_REPLICATE)
    t = .72 * dots(l, pitch) + .28 * l
    if colour == "y":
        ink = np.array([30, 22, 6], np.float32)
        c = np.where(t[..., None] < .5, ink + (YEL - ink) * (t[..., None] * 2) ** .8, YEL + (np.array([255, 240, 150], np.float32) - YEL) * (t[..., None] * 2 - 1))
    else:
        c = 14 + 236 * t[..., None] * np.ones(3, np.float32)
    white = 249 + 2 * noise(*a.shape, 5, 9, 2)
    return c * a[..., None] + white[..., None] * (1 - a[..., None]), o, (foot[0] + m, foot[1] + m)


@lru_cache(None)
def piece(p, yellow=False):
    """board pieces, three px per px"""
    k, c = KIND[p.lower()], "w" if p.isupper() else "b"
    l = (cv2.imread(str(SRC / f"{c}_{k}_c.png"), -1).astype(np.float32) / 65535) ** 2 * 4
    a = cv2.imread(str(SRC / f"{c}_{k}_c_m.png"), -1).astype(np.float32) / 255
    fx, fy, U = np.load(SRC / f"{c}_{k}_c.npy")
    if c == "w":
        l = np.clip(l * 2.45, 0, 1.3)
        l = np.clip((l - .22) / .70, 0, 1)
        d = cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5)
        l = l * (1 - np.exp(-(d / 5.5) ** 2))           # a firm black contour
        l = .20 + .62 * l if yellow else l
    else:
        l = np.clip(l * 1.9, 0, 1) ** .62
    return cut(l, a, (fx, fy), "y" if yellow else "g", 15 if c == "b" or yellow else 9, 9, 3.2), U


# ---- marker, tape, words ---------------------------------------------------------------------------------------------------------
def stroke(pg, pts, wd, col=(12, 12, 12), seed=1, mul=False, dry=.5, alpha=.97):
    """a felt marker: slightly uneven width, streaks along the stroke where it runs dry"""
    p = np.array(pts, np.float32)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    n = max(8, int(d[-1] / 2))
    s = np.linspace(0, d[-1], n)
    x, y = (np.interp(s, d, p[:, i]) for i in (0, 1))
    x, y = (cv2.GaussianBlur(np.r_[[v[0]] * 20, v, [v[-1]] * 20].astype(np.float32)[None], (0, 0), 7)[0, 20:-20] for v in (x, y))
    a = np.zeros((H, W), np.uint8)
    q = 1 + .10 * noise(1, n, seed, 60, 3)[0]
    ang = -.7                                           # chisel tip
    for i in range(n - 1):
        c = np.array([x[i], y[i]])
        e = np.array([math.cos(ang), math.sin(ang)]) * wd / 2 * q[i]
        c2 = np.array([x[i + 1], y[i + 1]])
        cv2.fillConvexPoly(a, cv2.convexHull(np.float32([c - e, c + e, c2 + e, c2 - e])).astype(np.float32).__mul__(16).astype(np.int32), 255, cv2.LINE_AA, 4)
        cv2.circle(a, tuple(int(v * 16) for v in c), int(wd * .30 * q[i] * 16), 255, -1, cv2.LINE_AA, 4)
    a = a.astype(np.float32) / 255 * alpha
    a *= 1 - dry * .5 * np.clip(noise(H, W, seed + 4, 4, 2) - 1.0, 0, 1)
    c = np.array(col, np.float32)
    pg.I = pg.I * (1 - a[..., None] * (1 - c / 255)) if mul else pg.I * (1 - a[..., None]) + c * a[..., None]


def ring(pg, x, y, rx, ry, wd, seed=1, **k):
    t = np.linspace(-2.2, -2.2 + 2 * math.pi * 1.09, 70)
    g = 1 + .05 * np.linspace(-1, 1, 70) + .018 * noise(1, 70, seed, 20, 2)[0]
    stroke(pg, np.stack([x + rx * g * np.cos(t), y + ry * g * np.sin(t)], 1), wd, seed=seed, **k)


def arrow(pg, pts, wd, head=46, seed=1, **k):
    stroke(pg, pts, wd, seed=seed, **k)
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    a = math.atan2(y1 - y0, x1 - x0)
    stroke(pg, [(x1 + head * math.cos(a + 2.55), y1 + head * math.sin(a + 2.55)), (x1, y1), (x1 + head * math.cos(a - 2.55), y1 + head * math.sin(a - 2.55))], wd, seed=seed + 1, **k)


def tape(pg, x, y, w, h, rot, seed):
    a = np.full((h, w), .62, np.float32) + .05 * noise(h, w, seed, 30)
    z = (6 * np.abs(((np.arange(h) / 7) % 1) - .5)).astype(int)
    for i in range(h):
        a[i, :z[i]] = 0
        a[i, w - z[i]:] = 0
    v = np.full((h, w, 3), 228, np.float32) + 8 * noise(h, w, seed + 1, 40)[..., None]
    pg.lay(v, np.clip(a, 0, .8), x, y, rot, shadow=.22, lift=4)


def word(pg, s, size, x, y, rot=0.0, yellow=False, seed=1, black=False, pad=(30, 20)):
    """a line on a torn strip; (x, y) = left end and middle"""
    f = font(size)
    n, up = f.getlength(s), size * .74
    low = size * .17 if set(s) & set("gpqy,") else 0
    w, h = int(n + 2 * pad[0] + 44), int(up + low + 2 * pad[1] + 40)
    base = np.array([20, 20, 20], np.float32) if black else YEL if yellow else np.array([246, 245, 242], np.float32)
    g = paper(h, w, seed, 250, dirt=.7) / 250
    m = Image.new("L", (2 * w, 2 * h), 0)
    d = ImageDraw.Draw(m)
    d.text((2 * (pad[0] + 22), h + up - low), s, font=font(2 * size), fill=255, anchor="ls")
    m = cv2.resize(np.asarray(m, np.float32) / 255, (w, h), interpolation=cv2.INTER_AREA)
    m = m * np.clip(1.05 - .10 * np.clip(noise(h, w, seed + 8, 3, 2) - 1.6, 0, 1), 0, 1)
    im = base * g
    im = im * (1 - m[..., None]) + (np.array([246, 245, 242]) if black else np.array([14, 13, 12])) * m[..., None]
    pg.sheet(im, seed, x, y, rot, amp=5, fibre=6, anchor=(0, .5), lift=8)


# ---- the board ---------------------------------------------------------------------------------------------------------------------
def foot(s):
    return BX + (chess.square_file(s) + .5) * SQ, BY + (7 - chess.square_rank(s) + .845) * SQ


def mid(s):
    return BX + (chess.square_file(s) + .5) * SQ, BY + (7.5 - chess.square_rank(s)) * SQ


def board(pg):
    """a printed sheet: black squares in coarse print, taped to the page"""
    m, n = 40, int(8 * SQ)
    N = n + 2 * m
    v = paper(N, N, 31, 243, dirt=.6)[..., 0]
    y, x = np.mgrid[:n, :n].astype(np.float32)
    k = ((x // SQ + y // SQ) % 2 == 1).astype(np.float32)
    k = cv2.GaussianBlur(k, (0, 0), .7)
    t = .30 + .055 * noise(n, n, 33, 160, 4) + .10 * (y / n - .5)
    ink = 1 - .80 * dots(np.clip(t, 0, 1), 6.2, 45, .30)
    q = np.zeros((N, N), np.float32)
    q[m:m + n, m:m + n] = k * ink * .93
    cv2.rectangle(q, (m - 6, m - 6), (m + n + 5, m + n + 5), .92, 3)
    v = v * (1 - q) + 24 * q
    pg.sheet(np.repeat(v[..., None], 3, -1), 37, BX + 4 * SQ, BY + 4 * SQ, 0, amp=3, fibre=5, lift=16, shadow=.75)


def patch(pg, s, seed, tone=1.0):
    """a torn piece of yellow paper on a square of his track"""
    n = int(SQ + 38)
    v = YEL * tone * paper(n, n, seed, 250, dirt=1.2) / 250
    x, y = mid(s)
    r = R(seed)
    pg.sheet(v, seed, x + r.uniform(-2, 2), y + r.uniform(-2, 2), r.uniform(-2.4, 2.4), amp=2.6, fibre=4, lift=5, shadow=.5)


def pieces(pg, pos, yellow=()):
    for q, p in sorted(pos.items(), key=lambda v: -chess.square_rank(v[0])):
        (c, a, (fx, fy)), U = piece(p, q in yellow)
        s = SQ * 1.10 / U
        x, y = foot(q)
        pg.lay(c, a, x, y, R(q + 5).uniform(-2.2, 2.2), s, (fx / a.shape[1], fy / a.shape[0]), .62, 6)


def ground(pg, seed=1):
    """the page behind everything: old print, one dark photo paper, all large and quiet"""
    pg.sheet(newsprint(2080, 1240, 61 + seed, 25, 3, tone=158, ink=104), 11, 540, 960, 2.0, sides="")
    pg.sheet(newsprint(900, 900, 71 + seed, 22, 2, tone=140, ink=84), 12, 960, 420, -7, amp=12)
    pg.sheet(newsprint(760, 1000, 81 + seed, 27, 2, tone=176, ink=116), 13, 200, 1720, 5, amp=12)


def finish(pg, name):
    I = pg.I
    y, x = np.mgrid[:H, :W].astype(np.float32)
    I = I * (1.03 - .12 * (((x - 420) / 760) ** 2 + ((y - 800) / 1300) ** 2) / 1.6)[..., None]
    I = I + R(9).normal(0, 2.0, (H, W, 1)).astype(np.float32)
    cv2.imwrite(str(B / f"stills/{name}.png"), np.clip(I + .5, 0, 255).astype(np.uint8)[..., ::-1])


def big(kind, colour, size, yaw=0, yellow=False, pitch=4, light="studio", margin=20, dot=11, gain=1.0, gamma=1.0, **k):
    im, m = cutout(kind, colour, yaw=yaw, pitch=pitch, lens=85, light=light, size=size, meta=True, **k)
    l = np.clip(im[..., 0].astype(np.float32) / 255 * gain, 0, 1) ** gamma
    return cut(l, im[..., 3].astype(np.float32) / 255, m["base"], "y" if yellow else "g", margin, dot, 5)


def hook():
    pg = Page()
    ground(pg, 3)
    v = np.repeat((26 + 5 * noise(1180, 900, 3, 200))[..., None], 3, -1)            # black photo paper
    pg.sheet(v, 21, 560, 1190, -2.5, amp=8, fibre=10, lift=18)
    c, a, f = big("queen", "white", 1120, gain=.95, gamma=1.2, light="side", margin=22, dot=13, compact=True)
    pg.lay(c, a, 590, 1640, 1.5, 1.0, (f[0] / a.shape[1], f[1] / a.shape[0]), .7, 20)
    c, a, f = big("rook", "black", 700, yaw=10, gain=1.3, gamma=.75, margin=18, compact=True)
    pg.lay(c, a, 110, 1800, -5, 1.0, (f[0] / a.shape[1], f[1] / a.shape[0]), .7, 16)
    c, a, f = big("knight", "black", 620, yaw=180, gain=1.3, gamma=.75, margin=18, compact=True)
    pg.lay(c, a, 895, 1800, 5, 1.0, (f[0] / a.shape[1], f[1] / a.shape[0]), .7, 16)
    pg.sheet(newsprint(330, 1300, 95, 24, 3, tone=205, ink=110), 25, 540, 1900, -1.5, amp=10, lift=14)
    c, a, f = big("pawn", "white", 600, yellow=True, gain=.86, gamma=1.0, margin=20, dot=11, compact=True)
    pg.lay(c, a, 520, 1760, -2, 1.0, (f[0] / a.shape[1], f[1] / a.shape[0]), .75, 16)
    word(pg, "nobody looked", 238, 52, 232, -1.6, seed=41)
    word(pg, "at him.", 238, 52, 462, 1.2, yellow=True, seed=43)
    finish(pg, "a1")


def middle():
    pg = Page()
    ground(pg, 1)
    board(pg)
    tape(pg, 118, 612, 190, 54, -38, 3)
    tape(pg, 966, 612, 190, 54, 36, 5)
    m = P.game()[0][22]
    for n, q in enumerate((chess.E2, chess.E3, chess.E4, chess.E5, chess.E6, chess.F7)):
        patch(pg, q, 50 + n)
    pieces(pg, m["after"], (chess.F7,))
    x, y = mid(chess.F7)
    ring(pg, x, y - 6, 82, 84, 11, seed=4)
    (x0, y0), (x1, y1) = mid(chess.E4), mid(chess.E6)
    arrow(pg, [(x0, y0 + 40), (x0 - 5, (y0 + y1) / 2), (x1 - 2, y1 + 20), (x1 + 16, y1 - 16), (x + -62, y + 62)], 14, 46, seed=6)
    word(pg, "in three steps", 190, 56, 224, -1.4, seed=45)
    word(pg, "he took a rook.", 190, 56, 420, .9, yellow=True, seed=47)
    finish(pg, "a2")


def mate():
    pg = Page()
    ground(pg, 5)
    board(pg)
    tape(pg, 118, 612, 190, 54, -38, 3)
    tape(pg, 966, 1590, 190, 54, -40, 7)
    m = P.game()[0][36]
    for n, q in enumerate((chess.E2, chess.E3, chess.E4, chess.E5, chess.E6, chess.F7, chess.E8)):
        patch(pg, q, 50 + n)
    (x0, y0), (x1, y1) = mid(chess.F1), mid(chess.F8)
    stroke(pg, [(x0, y0 - 40), (x0 + 5, (y0 + y1) / 2), (x1, y1 + 60)], 26, (255, 208, 0), seed=8, dry=.2)
    (x0, y0), (x1, y1) = mid(chess.D6), mid(chess.F8)
    stroke(pg, [(x0 + 34, y0 - 34), (x1 - 40, y1 + 40)], 26, (255, 208, 0), seed=9, dry=.2)
    pieces(pg, m["after"], (chess.D6, chess.F1))
    x, y = mid(chess.F8)
    ring(pg, x, y - 6, 80, 82, 12, seed=12)
    word(pg, "mate.", 270, 48, 226, -2.0, yellow=True, seed=49)
    word(pg, "through the door he left open.", 118, 40, 458, .8, seed=51, pad=(20, 16))
    finish(pg, "a3")



if __name__ == "__main__":
    for f in sys.argv[1:] or ("hook", "middle", "mate"):
        globals()[f]()
