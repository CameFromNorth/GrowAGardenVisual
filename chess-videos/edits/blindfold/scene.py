"""blindfold: two worlds on one stage.  day = what his opponent saw (linen, photo pieces, window light), mind = what he saw (black, lines of light).
From beat 32 on both are one: the evening board, lit by the pieces he moves."""
import json
import math
import sys
from pathlib import Path

import chess
import cv2
import numpy as np
import skia

import fast as F
import neon as N
import plan as P
import weave as Wv
from fast import Layer, accum, finish, put, surface
from plan import T
from words import Words

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from photo_set import cutout, sticker                   # noqa: E402

cv2.setNumThreads(1)
W, H = 1080, 1920
ART = P.ROOT / "build/edits/blindfold/art"
SQ, UP, PSC = 118, 2, 1.075
BX, BY = 540.0, 986.0
MG = 26                                                 # hem around the board
TEAL = N.TEAL
CMP = dict(compact=True, view=1.25, aim=.52, pitch=14, lens=160)
KIND = {1: "pawn", 2: "knight", 3: "bishop", 4: "rook", 5: "queen", 6: "king"}
KEYES = (.52, .47)                                      # his eye in the portrait (fractions of the picture), measured in __init__


def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def lerp(a, b, k):
    return a + (b - a) * k


def whip(p, a=.34, m=.5):
    p = clamp(p)
    if p < a:
        return m * (p / a) ** 3
    k = 3 * m / (a * (1 - m))
    r = (1 - m) * math.exp(-k * (1 - a))
    return 1 - ((1 - m) * math.exp(-k * (p - a)) - r * (p - a) / (1 - a))


def inout(p, k=2.4):
    p = clamp(p)
    return .5 * (2 * p) ** k if p < .5 else 1 - .5 * (2 - 2 * p) ** k


def noise1(t, seed=0):
    i = math.floor(t)
    f = t - i
    f = f * f * (3 - 2 * f)

    def h(n):
        x = math.sin((n + seed * 57.31) * 127.1) * 43758.5453
        return (x - math.floor(x)) * 2 - 1
    return h(i) * (1 - f) + h(i + 1) * f


def pulse(t, t0, tau):
    return math.exp(-(t - t0) / tau) if t >= t0 else 0.0


def img(a):
    a = a.astype(np.float32)
    k = a[..., 3:] / 255
    return skia.Image.fromarray(np.dstack([a[..., :3] * k, a[..., 3:]]).round().astype(np.uint8).copy(order="C"), alphaType=skia.kPremul_AlphaType).withDefaultMipmaps()


S_ = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kNearest)


class Sprite:
    def __init__(s, a, anchor, unit):
        s.im, s.ax, s.ay, s.unit = img(a), anchor[0], anchor[1], unit

    def draw(s, c, x, y, unit, rot=0.0, paint=None, pivot=0.0):
        k = unit / s.unit
        c.save()
        c.translate(x, y - pivot * unit)
        if rot:
            c.rotate(rot)
        c.translate(0, pivot * unit)
        c.scale(k, k)
        c.drawImage(s.im, -s.ax, -s.ay, S_, paint)
        c.restore()


def day_sprite(kind, white):
    im, m = cutout(kind, "white" if white else "black", light="studio", size=520, yaw=18 if kind == "knight" else 0, spp=96, gain=1.42 if white else .95, contrast=.6, meta=True, **CMP)
    u = m["unit"]
    wd, col = (2.0, (38, 40, 44)) if white else (1.5, (214, 216, 218))
    o = sticker(im, wd * u / SQ, col, soft=1.5)
    g = math.ceil(wd * u / SQ) + 3
    s = Sprite(o, (m["base"][0] + g, m["base"][1] + g + .045 * u), u)
    a = o[..., 3].astype(np.float32)
    b = int(.62 * u)                                    # long soft shadow away from the window
    a = cv2.copyMakeBorder(a, b, b, b, b, cv2.BORDER_CONSTANT)
    h, w = a.shape
    by = s.ay + b
    M = np.float32([[1, -.62, .62 * by], [0, .52, by * .48]])
    a = cv2.warpAffine(a, M, (w, h))
    a = .72 * cv2.GaussianBlur(a, (0, 0), .035 * u) + .28 * cv2.GaussianBlur(a, (0, 0), .11 * u)
    sh = np.zeros((h, w, 4), np.uint8)
    sh[..., 3] = a
    s.shadow = Sprite(sh, (s.ax + b, by), u)
    return s


def neon_rgba(kind, his, u, stage=1.0):
    """additive sprite: glow + tube + bright core"""
    w = u / 118 * (2.7 if his else 2.1)
    l, b, tips = N.draw(kind, u, stage, w=w)
    l, b = l.astype(np.float32) / 255, b.astype(np.float32) / 255
    k = u / 118
    g = cv2.GaussianBlur(l, (0, 0), 2.6 * k) * 1.5 + cv2.GaussianBlur(l, (0, 0), 8 * k) * 1.9
    for x, y in tips:                                   # the drawing point is a spark
        cv2.circle(g, (int(x), int(y)), int(3 * k), 3.0, -1, cv2.LINE_AA)
    if tips:
        g = cv2.GaussianBlur(g, (0, 0), 1.2 * k)
    col = TEAL / 255 if his else np.array([.60, .66, .68], np.float32)
    if his:
        im = g[..., None] * col * .50 + b[..., None] * col * .15 * stage + l[..., None] * (col * .30 + .72)
    else:
        im = g[..., None] * col * .12 + b[..., None] * col * .035 * stage + l[..., None] * col * 1.0
    return np.dstack([np.clip(im, 0, 1) * 255, np.full(l.shape, 255)]).astype(np.uint8)


class Stage:
    def __init__(s, R=1.0):
        s.R = R
        s.pcs, s.plies, s.final = P.load()
        s.words = Words()
        s.day = {(k, w): day_sprite(n, w) for k, n in KIND.items() for w in (True, False)}
        s.nu = SQ * PSC * UP
        s.neon = {(k, w): Layer(neon_rgba(k, w, s.nu), True, 4) for k in KIND for w in (True, False)}
        s.stages = {}
        s.build_plates()
        s.surf, s.layers, s.speed_cam, s.swing = {}, {}, 0.0, [0.0, 0.0, 0.0]
        s.film()

    # ------------------------------------------------------------ pictures
    def build_plates(s):
        v = cv2.imread(str(ART / "sheet.png"), 0)
        s.sheet = Layer(np.dstack([v, v, v, np.full_like(v, 255)]), True, 4)
        s.board, s.bm = s.make_board()
        a = cv2.copyMakeBorder(s.boarda, 160, 160, 160, 160, cv2.BORDER_CONSTANT)
        a = cv2.GaussianBlur(a, (0, 0), 34)
        sh = np.zeros(a.shape + (4,), np.uint8)
        sh[..., 3] = a
        s.bshadow = Layer(cv2.resize(sh, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA))
        s.grid = Layer(s.make_grid(), True, 4)
        # the portrait: light and eye light are separate, so the eye can beat with the song
        s.hook = s.photo("hook")
        a = cv2.imread(str(ART / "hook.png"), -1)
        s.watch = Layer(np.dstack([a[..., 0], a[..., 0], a[..., 0], a[..., 3]]))      # him alone, without a background
        s.close = s.photo("close") if (ART / "close.png").exists() else None
        s.after = s.photo("after", 1.0) if (ART / "after.png").exists() else None
        g = s.eyemap("hook")
        yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
        q = g.astype(np.float64) ** 2 * (xx < g.shape[1] * .55)
        s.eye = ((xx * q).sum() / q.sum() / g.shape[1] * W, (yy * q).sum() / q.sum() / g.shape[0] * H)
        m = cv2.imread(str(ART / "macro.png"), -1)
        a = m[..., 3].astype(np.float32)
        s.yarn = Layer(np.dstack([m[..., :3], np.clip(a * 1.2, 0, 255)]).astype(np.uint8))
        # one hole near the middle: the way through
        d = cv2.distanceTransform((a < 40).astype(np.uint8), cv2.DIST_L2, 5)
        h, w = a.shape
        yy, xx = np.mgrid[0:h, 0:w]
        d = d - .10 * np.hypot(xx - w / 2, yy - h / 2)
        j, i = np.unravel_index(np.argmax(d), d.shape)
        s.hole, s.yk = (i, j), 1080 / w
        im, mt = cutout("knight", "white", light="studio", size=2200, yaw=18, spp=96, gain=1.42, contrast=.6, meta=True, compact=True, view=.62, aim=.62, pitch=14, lens=160, aspect=1.0)
        s.bigk = Sprite(im, mt["base"], mt["unit"])
        # his eye on the board piece, in squares from the foot
        q, y0 = N.S.FE[1, 2, 1], N.S.FE[1, 2, 0]
        s.keye = (-.172 * q * math.cos(N.YAW) * PSC, -((.868 - .27) * q + y0) * N.CP * PSC + .045)

    def compose(s, i):
        """a frame of the falling bandage: the cloth from the small render, everything it does not touch from the sharp picture"""
        big = cv2.imread(str(ART / "after.png"), -1).astype(np.float32)
        h, w = big.shape[:2]
        up = lambda n: cv2.resize(cv2.imread(str(ART / f"{n}.png"), -1).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        a = up(f"drop/{i:03d}")
        d = np.maximum(np.abs(cv2.GaussianBlur(a[..., 0] * a[..., 3] / 255, (0, 0), 3) - cv2.GaussianBlur(big[..., 0] * big[..., 3] / 255, (0, 0), 3)), .6 * np.abs(a[..., 3] - big[..., 3]))
        k = np.clip((cv2.GaussianBlur(cv2.dilate(d, np.ones((9, 9), np.uint8)), (0, 0), 4) - 9) / 14, 0, 1)[..., None]
        o = np.clip(a * k + big * (1 - k), 0, 255)
        o[..., 1] = np.clip(a[..., 1], 0, 255)          # the light of the eye always from the frame itself
        if i < 7:                                       # the first frames grow out of the sharp opening picture
            q = smooth((i + 1) / 8)
            o = o * q + up("hook") * (1 - q)
        return o

    def photo(s, name, free=0.0):
        a = s.compose(int(name[5:])) if name.startswith("drop/") else cv2.imread(str(ART / f"{name}.png"), -1).astype(np.float32)
        k = a[..., 3] / 255
        v = a[..., 0] * k
        h, w = v.shape
        Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
        beam = np.clip(1 - np.abs((X / w + .10) * .85 - (Y / h) * .62 - .02) / .42, 0, 1) ** 2 * np.clip(1.15 - Y / h * 1.1, 0, 1)
        bg = 7 + 17 * beam * (1 + .22 * Wv.vn(h, w, h / 5, 3)) + 12 * np.exp(-(((X / w - .55) / .5) ** 2 + ((Y / h - .5) / .32) ** 2))
        v = v * .97 + bg * (1 - k) + 2
        e = (a[..., 1] / 255) ** 1.12
        q = h / 1920
        if free > 0:                                    # nothing in front of the eye any more: less light, and its shape stays visible
            e = e * (1 - free) + (.40 * e + .22 * e ** 3) * free
            v = v * (1 - .86 * free * np.clip(e / .62, 0, 1) ** 1.5)
            r = np.hypot(X - 362 * w / 1080, Y - 1013 * h / 1920) * 1080 / w
            v = v * (1 - .80 * free * np.clip((41 - r) / 5, 0, 1)) + 150 * free * np.exp(-(((X - 351 * w / 1080) / (6 * q)) ** 2 + ((Y - 1000 * h / 1920) / (6 * q)) ** 2))      # a wet, dark pupil with a catch light
        g = e * .82 + (cv2.GaussianBlur(e, (0, 0), 16 * q) * .62 + cv2.GaussianBlur(e, (0, 0), 70 * q) * .75) * (1.0 if name != "close" else .45)
        base = Layer(np.dstack([v, v * .995, v * .985, np.full((h, w), 255)]).clip(0, 255).astype(np.uint8), True, 5)
        col = TEAL / 255
        lum = np.clip(g, 0, 1.25)[..., None]
        eye = lum * col + np.clip(lum - .75, 0, 1) * .9
        return base, Layer(np.dstack([np.clip(eye, 0, 1) * 255, np.full((h, w), 255)]).astype(np.uint8), True, 5)

    def eyemap(s, name):
        a = cv2.imread(str(ART / f"{name}.png"), -1)[..., 1]
        return cv2.resize(a, (270, 480), interpolation=cv2.INTER_AREA)

    def make_board(s):
        """a linen board: white cloth squares, squares of grey gauze sewn on, a stitched hem"""
        u, q = UP, SQ * UP
        n = 8 * q + 2 * MG * u
        op, Hh = Wv.weave(1024, 1024, 150, 150, fill=.80, seed=3, wobble=.10)
        tile = lambda a: np.tile(a, (n // 1024 + 1, n // 1024 + 1))[:n, :n]
        lin = tile(cv2.GaussianBlur(Hh, (0, 0), .8))
        op2, H2 = Wv.weave(1024, 1024, 104, 104, fill=.66, seed=5, wobble=.13)
        gz, go = tile(cv2.GaussianBlur(H2, (0, 0), .8)), tile(op2)
        X, Y = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32))
        m = MG * u
        ix, iy = ((X - m) // q).astype(int), ((Y - m) // q).astype(int)
        on = (ix >= 0) & (ix < 8) & (iy >= 0) & (iy < 8)
        dark = on & ((ix + iy) % 2 == 1)
        v = .905 + .085 * (lin - lin.mean()) / lin.std() * .45 + .018 * Wv.vn(n, n, 300, 9)
        d = .365 + .20 * gz * go + .020 * Wv.vn(n, n, 200, 11)
        e = np.minimum(np.minimum((X - m) % q, q - 1 - (X - m) % q), np.minimum((Y - m) % q, q - 1 - (Y - m) % q)) + 1.3 * Wv.vn(n, n, 9, 12)
        k = np.clip((e - 1) / 2.2, 0, 1)
        o = v * (1 - k * dark) + d * k * dark
        o = o * (1 - .10 * dark * np.exp(-np.maximum(e, 0) / 5)) - .05 * (~dark & on) * np.exp(-np.maximum(e, 0) / 6)
        fr = np.maximum(np.maximum(m - X, X - (m + 8 * q - 1)), np.maximum(m - Y, Y - (m + 8 * q - 1)))
        o = np.where((fr > 0) & (fr < 2.2 * u), o * .55, o)
        st = np.abs(fr - 13 * u) < 1.6 * u              # stitches
        along = np.where(np.maximum(m - X, X - (m + 8 * q - 1)) >= np.maximum(m - Y, Y - (m + 8 * q - 1)), Y, X)
        o = np.where(st & ((along // (7 * u)) % 2 == 0), .52, o)
        o = o * (1 - .16 * np.clip((fr - (MG - 7) * u) / (7 * u), 0, 1))
        im = skia.Image.fromarray(np.dstack([np.clip(o, 0, 1) * 255] * 3 + [np.full((n, n), 255)]).astype(np.uint8).copy(order="C"))
        sf = skia.Surface(n, n)
        c = sf.getCanvas()
        c.drawImage(im, 0, 0)
        f = skia.Font(s.words.tf, 20 * u)
        for i in range(8):
            for t, x, y, dk in (("abcdefgh"[i], m + (i + 1) * q - 16 * u, m + 8 * q - 7 * u, i % 2 == 0), (str(8 - i), m + 6 * u, m + i * q + 20 * u, i % 2 == 1)):
                c.drawString(t, x, y, f, skia.Paint(Color=skia.Color(*([232] * 3 if dk else [140] * 3)), AntiAlias=True))
        o = sf.toarray()[..., 0]
        al = np.clip(np.minimum(np.minimum(X, n - 1 - X), np.minimum(Y, n - 1 - Y)) - 3 + 3.0 * Wv.vn(n, n, 40, 14) + 1.5 * Wv.vn(n, n, 7, 15), 0, 1)
        s.boarda = (al * 255).astype(np.uint8)
        return Layer(np.dstack([o, o, o, s.boarda])), m

    def make_grid(s):
        """his board: hair lines, and the dark squares are fields of tiny dots"""
        u, q = UP, SQ * UP
        m = 60 * u
        n = 8 * q + 2 * m
        g = np.zeros((n, n), np.uint8)
        for i in range(9):
            w = 3 if i in (0, 8) else 2
            cv2.line(g, (m + i * q, m), (m + i * q, m + 8 * q), 255 if i in (0, 8) else 150, w, cv2.LINE_AA)
            cv2.line(g, (m, m + i * q), (m + 8 * q, m + i * q), 255 if i in (0, 8) else 150, w, cv2.LINE_AA)
        d = np.zeros((n, n), np.uint8)
        for r in range(8):
            for f in range(8):
                if (r + f) % 2 == 1:
                    for a in range(7):
                        for b in range(7):
                            cv2.circle(d, (int(m + (f + (a + .5) / 7) * q), int(m + (r + (b + .5) / 7) * q)), 3, 255, -1, cv2.LINE_AA)
        g, d = g.astype(np.float32) / 255, d.astype(np.float32) / 255
        gl = cv2.GaussianBlur(g, (0, 0), 9)
        v = .30 * g + .9 * gl + .34 * d + .20 * cv2.GaussianBlur(d, (0, 0), 6)
        sf = np.clip(v[..., None] * TEAL / 255 * .72, 0, 1) * 255
        return np.dstack([sf, np.full((n, n), 255)]).astype(np.uint8)

    # ------------------------------------------------------------ time: which world, which light
    def world(s, t):
        """'photo', 'day', 'mind' or 'both' with the edge between day and mind: (name, edge x or None, mind on the right)"""
        if t < T(3.72) or t >= T(57.22):
            return "photo", None, True
        if t < T(11.93):
            return "day", None, True
        if t < T(26.25) - .10:
            return "mind", None, True
        if t < T(31.45):                                # the worlds slide over each other, faster and faster
            for a, b, x0, x1, r in s.EDGES:
                if T(a) - .10 <= t < T(b) - .10:
                    k = whip((t - T(a) + .10) / .34, .30, .5)
                    x = lerp(x0, x1, k)
                    if k > .985 and x1 in (-260, 1340):
                        full = (x1 == -260) == r
                        return ("mind" if full else "day"), None, r
                    return "both", x, r
            return "day", None, True
        if t < T(31.93):
            return "mind", None, True
        for a, b, x0, x1 in ((40.62, 41.05, 1340, -260), (46.05, 46.5, -260, 1340)):
            if T(a) <= t < T(b):
                return "both", lerp(x0, x1, whip((t - T(a)) / (T(b) - T(a)), .45, .5)), True
        if T(41.05) <= t < T(46.05):
            return "mind", None, True
        return "day", None, True

    EDGES = [(26.25, 27, -260, 1340, True), (27, 28, 1340, 520, True), (28, 29, 520, 1340, True), (29, 29.5, -260, 560, False), (29.5, 30, 560, -260, False), (30, 30.5, 1340, -260, True),
             (30.5, 31, -260, 1340, True), (31, 32, 1340, -260, True)]

    def dusk(s, t):
        """0 = day, 1 = evening: only his pieces give light"""
        return 1.0 if t >= T(31.9) else 0.0

    def ambient(s, t, w=135, h=240):
        """window light on linen (day) or the last of it (evening), low resolution RGB"""
        X, Y = s.lx, s.ly
        a = -.42
        u, v = (X - .5) * math.cos(a) + (Y - .9) * math.sin(a), -(X - .5) * math.sin(a) + (Y - .9) * math.cos(a)
        n = math.floor((t - P.PHASE) / P.BEAT)          # clouds and hours pass: the light travels, a step on every beat
        st = n + whip((t - T(n) + .04) / P.BEAT, .24, .5) if t > 0 else 0.0
        u, v = u + .105 * st + .03 * math.sin(t * .9), v + .045 * st
        pane = lambda x, n, e: np.clip((n - np.abs(((x + 10) % (2 * n + .055)) - n - .027)) / e + .5, 0, 1)
        g = pane(u, .235, .05) * pane(v, .33, .07)
        g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.7)
        d = s.dusk(t)
        if d < .5:
            L = .79 + .30 * g
            for b, sg in ((5.5, 1), (9.4, -1), (28.2, 1)):    # somebody walks past the window
                k = (t - T(b)) / 1.5
                if 0 < k < 1:
                    x = lerp(-.5, 1.5, k if sg > 0 else 1 - k)
                    L = L * (1 - .30 * np.exp(-((X + .30 * (Y - .9) - x) / .16) ** 2))
            L = L * (1 + .35 * pulse(t, T(4.05), .22) + .16 * pulse(t, T(8), .12))
            L = np.repeat(L[..., None], 3, -1)
        else:
            # evening: a lamp swings over the board, there and back in four beats, brightest at the turning points' far side
            a = math.sin((t - T(32)) / (4 * P.BEAT) * 2 * math.pi + math.pi / 2)
            lx, ly = .5 + .50 * a, .86 + .10 * abs(a)
            L = (.185 + .02 * g + .43 * np.exp(-(((X - lx) / .40) ** 2 + ((Y - ly) / .62) ** 2)) + .05 * np.exp(-(((X - .5) / .6) ** 2 + ((Y - .92) / .5) ** 2)))[..., None] * np.array([.95, 1.0, 1.01], np.float32)
        return L.astype(np.float32)

    def wordy(s, t):
        k = 0.0
        for a, b, *_ in P.SUBS:
            k = max(k, smooth((t - T(a) + .3) / .25) * smooth((T(b) - t) / .2))
        return k

    # ------------------------------------------------------------ camera over the board
    # t0 start, t1 there, t2 leave, t3 back, zoom, file, rank, anchor x, y, turn, soft
    DIVES = [
        (7.05, 8, 9.5, 10.9, 1.58, 4.3, 4.4, 540, 1180, -1.6, 0),
        (19.2, 20, 20.4, 21.3, 1.36, 4.6, 4.6, 540, 1040, -1.8, 0),
        (23.25, 24, 24.7, 25.9, 1.09, 4.0, 3.9, 540, 1055, 1.2, 0),
        (28.6, 31.4, 31.45, 31.5, 1.07, 4.0, 4.1, 540, 990, -1.0, 1),
        (31.45, 32, 33.4, 34.7, 1.80, 5.05, 5.9, 540, 1090, 1.3, 0),
        (36.1, 37, 38.1, 39.5, 1.62, 4.75, 5.2, 540, 1080, -1.4, 0),
        (43.1, 44, 45.0, 46.3, 1.50, 4.9, 5.1, 540, 1080, 1.0, 0),
        (46.4, 47, 47.4, 48.3, 1.10, 4.0, 4.2, 540, 1000, -1.6, 0),
        (49.1, 50, 51.7, 53.0, .80, 4.0, 4.0, 540, 1312, .9, 0),
        (53.05, 54, 55.5, 56.7, 1.40, 5.42, 4.85, 540, 1080, -1.0, 0),
    ]

    def cam(s, t):
        lz, fx, fy, ax, ay, turn = 0.0, 4 * SQ, 4 * SQ, BX, BY, 0.0
        for t0, t1, t2, t3, zz, f, r, x, y, tn, soft in s.DIVES:
            t0, t1, t2, t3 = T(t0), T(t1), T(t2), T(t3)
            if t0 <= t <= t3:
                if soft:
                    k = smooth((t - t0) / (t1 - t0)) if t < t1 else 1 - smooth((t - t2) / (t3 - t2)) if t > t2 else 1.0
                else:
                    k = whip((t - t0) / (t1 - t0), .52, .5) if t < t1 else 1 - whip((t - t2) / (t3 - t2), .36, .5) if t > t2 else 1.0
                z2 = zz * (1 + .045 * clamp((t - t0) / (t2 - t0)))
                fx, fy, ax, ay = lerp(fx, f * SQ, k), lerp(fy, (8 - r) * SQ, k), lerp(ax, x, k), lerp(ay, y, k)
                lz, turn = lerp(lz, math.log(z2), k), lerp(turn, tn, k)
        if t < T(5.2):                                  # out of the gauze: the board comes up from the depth
            lz -= 1.5 * (1 - whip((t - T(3.60)) / (T(5.1) - T(3.60)), .22, .45))
        if T(10.9) < t < T(11.93):                      # into the knight's eye
            k = clamp((t - T(10.98)) / (T(11.94) - T(10.98)))
            e = k ** 2.6
            px, py = s.eyepos(t)
            fx, fy = lerp(fx, px, smooth(k * 1.5)), lerp(fy, py, smooth(k * 1.5))
            ax, ay = lerp(ax, 540, k), lerp(ay, 960, k)
            lz = lerp(lz, math.log(30), e)
        if T(11.93) <= t < T(19.4):                     # in the dark it looks for the piece that is called out
            o = 1 - whip((t - T(17.6)) / (T(19.1) - T(17.6)), .30, .5)
            px, py = 4 * SQ, 4 * SQ
            for i in range(8, 14):
                r = s.plies[i]
                a, b = s.foot(r["to"])
                e = whip((t - r["t"] + .26) / .5, .40, .5) if i > 8 else 1.0
                px, py = lerp(px, lerp(4 * SQ, a, .85), e), lerp(py, lerp(4 * SQ, b, .85), e)
            fx, fy, ax, ay, lz = lerp(fx, px, o), lerp(fy, py, o), lerp(ax, 540, o), lerp(ay, 1135, o), lerp(lz, math.log(1.50), o)
        k = s.five(t)
        if k > 0:
            j = [0.0, 0.0, 0.0]
            for b, *q in ((22, 62, 52, 3.4), (23, -56, 30, -3.2)):       # the five boards swing on the beat
                e = whip((t - T(b) + .06) / .42, .24, .5)
                j = [lerp(u, v, e) for u, v in zip(j, q)]
            s.swing = [v * k for v in j]
            lz, fx, fy, ax, ay, turn = lerp(lz, math.log(.56), k), lerp(fx, 4 * SQ, k), lerp(fy, 4 * SQ, k), lerp(ax, 540, k), lerp(ay, 985, k), lerp(turn, 0, k)
        if t >= T(56.6):                                # away from the board, back out of his eye
            k = clamp((t - T(56.6)) / (T(57.35) - T(56.6)))
            lz -= 3.0 * k ** 2.2
            ax, ay, fx, fy = lerp(ax, 540, k), lerp(ay, 960, k), lerp(fx, 4 * SQ, k), lerp(fy, 4 * SQ, k)
        if k > 0:
            ax, ay, turn = ax + s.swing[0], ay + s.swing[1], turn + s.swing[2]
        z = math.exp(lz) * (1.0 + .016 * noise1(t * .45, 1))
        ax += 15 * noise1(t * .50, 2)
        ay += 13 * noise1(t * .46, 6)
        rot = turn + .55 * noise1(t * .40, 7)
        n = math.floor((t - P.PHASE) / P.BEAT)          # the picture breathes with every beat
        if 4 <= n < 57:
            e = math.exp(-(t - T(n)) / .12)
            z *= 1 + (.011 if n < 32 else .021) * e
            if n >= 32:
                rot += (.5 if n % 2 else -.5) * e
        for r in s.plies:                               # every landing is felt
            d = t - r["t"]
            if 0 <= d < .6:
                a = {28: 3.2, 29: 2.2, 30: 2.6, 31: 1.6, 32: 1.8, 33: 1.6, 34: 3.0}.get(r["i"], 1.5 if r["cap"] else 1.1)
                ay += 7 * a * math.exp(-d / .06) * math.cos(d * 60)
                rot += .26 * a * math.exp(-d / .09) * math.sin(d * 48) * (1 if r["i"] % 2 else -1)
                z *= 1 + .016 * a * math.exp(-d / .11)
        for b in P.VAR:
            d = t - T(b)
            if 0 <= d < .6:
                z *= 1 + .03 * math.exp(-d / .11)
        return z, fx, fy, ax, ay, rot

    def five(s, t):
        """1 while all five boards are in the picture; on beat 24 they fall into one"""
        if not T(21.3) < t < T(24.3):
            return 0.0
        return whip((t - T(21.35)) / (T(22.7) - T(21.35)), .38, .5) * (1 - s.fuse(t))

    @staticmethod
    def fuse(t):
        return clamp((t - T(23.35)) / (T(24) - T(23.35))) ** 3.0

    def bmat(s, t):
        z, fx, fy, ax, ay, rot = s.cam(t)
        m = skia.Matrix()
        m.postTranslate(-fx, -fy)
        m.postScale(z, z)
        m.postRotate(rot)
        m.postTranslate(ax, ay)
        return m, z, rot

    @staticmethod
    def foot(sq):
        return (chess.square_file(sq) + .5) * SQ, (8 - chess.square_rank(sq)) * SQ - .135 * SQ

    def hero(s):
        return next(r for r in s.plies if r["i"] == 28)["pc"]

    def eyepos(s, t):
        """board px of the eye of the knight that lands on e4 on beat 12"""
        p = next(r for r in s.plies if r["i"] == 8)["pc"]
        x, y, lift, rot, sc = s.piece_at(p, t)
        k = SQ * sc
        return x + s.keye[0] * k, y - 10 * lift + s.keye[1] * k

    # ------------------------------------------------------------ pieces in motion
    def move_time(s, r):
        return {28: .46, 30: .30, 32: .26, 34: .34}.get(r["i"], .30 if r["pc"].pt == 2 else .24)

    def piece_at(s, p, t, var=False):
        """board px, lift, turn, scale.  var: the line that was not played"""
        if p.dead and t >= p.dead[0] - .012:
            return None
        x, y = s.foot(p.path[0][1])
        lift = rot = 0.0
        sc = 1.0
        path = list(p.path)
        for (ta, sa, _), (tb, sb, ply) in zip(path[:-1], path[1:]):
            r = s.plies[ply]
            if t >= tb:
                x, y = s.foot(sb)
                d = t - tb
                if d < .7:
                    dx = chess.square_file(sb) - chess.square_file(sa)
                    rot = -5.0 * (1 if dx >= 0 else -1) * math.exp(-d / .13) * math.cos(d * 30)
                continue
            D = s.move_time(r)
            if t > tb - D:
                k = (t - (tb - D)) / D
                e = clamp(k) ** (2.6 if r["cap"] or r["i"] in (28, 30, 34) else 1.7) if r["i"] != 28 else inout(k, 2.0) ** 1.3
                (x0, y0), (x1, y1) = s.foot(sa), s.foot(sb)
                x, y = lerp(x0, x1, e), lerp(y0, y1, e)
                h = math.sin(math.pi * clamp(e))
                kn = p.pt == 2
                lift = h * (1.7 if kn else .8)
                y -= h * SQ * (.62 if kn else .06)
                if r["i"] == 28:                        # the leap of the game: up towards us and down on the beat
                    y -= h * SQ * .8
                    sc = 1 + 1.15 * h
                    lift = 4 * h
                rot = clamp((x1 - x0) / SQ, -2.5, 2.5) * 4.5 * math.sin(math.pi * k)
            break
        return x, y, lift, rot, sc

    def variation(s, t):
        """16...Kxe6 17.Ng5 mate, shown in his head only: replaces the two pieces"""
        out = {}
        if not T(40.6) <= t < T(46.9):
            return out, False
        k = next(p for p in s.pcs if p.pt == 6 and not p.white)
        n = next(p for p in s.pcs if p.pt == 2 and p.white and not p.dead)
        q = s.plies[30]["pc"]
        back = smooth((t - T(46.05)) / .22)
        for p, a, b, tb in ((k, chess.F7, chess.E6, T(P.VAR[0])), (n, chess.F3, chess.G5, T(P.VAR[1]))):
            (x0, y0), (x1, y1) = s.foot(a), s.foot(b)
            e = clamp((t - tb + .30) / .30) ** 2 * (1 - back)
            h = math.sin(math.pi * clamp(e))
            out[p] = (lerp(x0, x1, e), lerp(y0, y1, e) - h * SQ * (.6 if p.pt == 2 else .05), h, 0.0, 1.0)
        return out, (T(P.VAR[0]) - .01 <= t and back < .5, q)

    def lit(s, p, t):
        """how much light one of his pieces gives in the evening world"""
        if not p.white:
            return 0.0
        v = 0.0
        for tb, sq, i in p.path[1:]:
            if i >= 28 and i % 2 == 0 and p.pt != 0:
                d = t - (tb - .30)
                if d > 0:
                    v = max(v, smooth(d / .22))
        if s.plies[34]["t"] <= t:                       # mate: everything that took part lights up
            if p.path[-1][1] in (chess.D3, chess.F4, chess.E6, chess.H4, chess.G4, chess.G1, chess.F1):
                v = max(v, .62 * smooth((t - s.plies[34]["t"] - .1) / .3))
        n = math.floor((t - P.PHASE) / P.BEAT)          # the lamps beat with the song
        v *= .92 + .42 * math.exp(-(t - T(n)) / .13)
        return v * (1 + .10 * noise1(t * 17, 3 + p.pt) + .5 * sum(pulse(t, q[0], .15) for q in p.path[1:] if q[2] >= 28))

    # ------------------------------------------------------------ drawing: day
    def put_(s, c, L, light=1.0, alpha=1.0):
        put(s.buf, c.getTotalMatrix(), L, light, alpha)

    def day_layer(s, key):
        if key in s.layers:
            return s.layers[key]
        while len(s.layers) > 18:
            s.layers.pop(next(iter(s.layers)))
        x0, y0 = -.8 * SQ, -.9 * SQ
        n = int(9.9 * SQ * UP)
        a, sf = surface(n, n)
        g = sf.getCanvas()
        g.clear(skia.ColorTRANSPARENT)
        g.scale(UP, UP)
        g.translate(-x0, -y0)
        for pt, w, x, y in key[1]:
            s.day[pt, w].shadow.draw(g, x, y, SQ * PSC, 0, skia.Paint(Alphaf=.50))
        for pt, w, x, y in key[1]:
            s.day[pt, w].draw(g, x, y, SQ * PSC)
        s.layers[key] = (Layer(a, True, 4), x0, y0)
        return s.layers[key]

    def mind_layer(s, key):
        if key in s.layers:
            return s.layers[key]
        while len(s.layers) > 18:
            s.layers.pop(next(iter(s.layers)))
        x0, y0 = -.8 * SQ, -.9 * SQ
        n = int(9.9 * SQ * UP)
        a = np.zeros((n, n, 4), np.uint8)
        a[..., 3] = 255
        for pt, w, x, y in key[1]:
            m = skia.Matrix()
            L = s.neon[pt, w]
            m.postTranslate(-L.w / 2, -L.h * .86)
            m.postTranslate((x - x0) * UP, (y - y0) * UP)
            if not w:                                   # a black piece hides what is behind it
                pass
            F.glow(a, m, L)
        s.layers[key] = (Layer(a, True, 4), x0, y0)
        return s.layers[key]

    def split(s, t, var):
        """resting pieces (as a hashable key) and moving ones"""
        rest, mov = [], []
        extra, flag = s.variation(t) if var else ({}, False)
        for p in s.pcs:
            a = extra.get(p) or s.piece_at(p, t)
            if a is None or (flag and flag[0] and p is flag[1]):
                continue
            if p not in extra and not a[2] and abs(a[3]) < .03 and a[4] == 1.0:
                rest.append((p.pt, p.white, a[0], a[1]))
            else:
                mov.append((p, a))
        rest.sort(key=lambda e: e[3])
        mov.sort(key=lambda e: (e[1][2] > .02, e[1][1]))
        return tuple(rest), mov

    def marks(s, c, t, mind):
        r = None
        for x in s.plies:
            if t >= x["t"] - .02:
                r = x
        if r is None:
            return
        if mind and T(40.62) <= t < T(46.5):
            return
        for sq, al in ((r["frm"], .5), (r["to"], 1.0)):
            x, y = chess.square_file(sq) * SQ, (7 - chess.square_rank(sq)) * SQ
            if mind:
                s.mask_rect.append((x + 5, y + 5, x + SQ - 5, y + SQ - 5, al))
            else:
                p = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=5, Color=skia.Color(0, 150, 132, int(215 * al)) if r["white"] else skia.Color(30, 32, 36, int(200 * al)))
                c.drawRect(skia.Rect(x + 5, y + 5, x + SQ - 5, y + SQ - 5), p)

    def draw_day(s, c, t):
        z, fx, fy, ax, ay, rot = s.cam(t)
        m = s.bmat(t)[0]
        k = (1 + (z - 1) * .55) * 1.02 if z >= 1 else max(.62, z ** .4)
        c.save()                                        # the sheet lies a little deeper than the board
        c.translate(540 + (ax - BX) * .5 - (fx - 4 * SQ) * .45 * z, 960 + (ay - BY) * .5 - (fy - 4 * SQ) * .45 * z)
        c.rotate(rot * .8)
        q = max(k, .80) * 1.0
        c.scale(q, q)
        c.translate(-s.sheet.w / 2, -s.sheet.h / 2)
        lo = s.loom(t)
        s.put_(c, s.sheet, 1 - lo)
        c.restore()
        if lo > 0:
            s.watcher(c, t, lo)
        c.save()
        c.concat(m)
        c.save()
        c.translate(20, 26)
        c.scale(4 / UP, 4 / UP)
        c.translate(-(s.bm + 160) / 4, -(s.bm + 160) / 4)
        s.put_(c, s.bshadow, 1.0, .62)
        c.restore()
        c.save()
        c.scale(1 / UP, 1 / UP)
        c.translate(-s.bm, -s.bm)
        s.put_(c, s.board)
        c.restore()
        f = skia.Font(s.words.tf, 25)                   # stamped on the sheet
        q = skia.Paint(Color=skia.Color(84, 88, 92, int(235 * (1 - s.loom(t)))), AntiAlias=True)
        c.drawString("alekhine \u2013 feldt, 1916", 0, 8 * SQ + MG + 40, f, q)
        c.drawString("CamefromXegave", 8 * SQ - f.measureText("CamefromXegave"), 8 * SQ + MG + 40, f, q)
        s.marks(c, t, False)
        rest, mov = s.split(t, False)
        L, x0, y0 = s.day_layer(("d", rest))
        c.save()
        c.translate(x0, y0)
        c.scale(1 / UP, 1 / UP)
        s.put_(c, L)
        c.restore()
        for p, (x, y, lift, r, sc) in mov:
            sp = s.day[p.pt, p.white]
            sp.shadow.draw(c, x + 30 * lift, y + 22 * lift, SQ * PSC * (1 + .05 * lift), r, skia.Paint(Alphaf=.50 / (1 + .5 * lift)))
            sp.draw(c, x, y - 10 * lift, SQ * PSC * sc * (1 + .05 * lift), r)
        s.thrown(c, t, False)
        c.restore()

    @staticmethod
    def loom(t):
        return smooth((t - T(49.3)) / .30) * (1 - smooth((t - T(52.75)) / .35))

    def watcher(s, c, t, lo):
        """the knight himself, in the dark behind the board"""
        d = t - T(50)
        op = whip((d + .05) / .30, .25, .5) * (1 - smooth((t - T(52.6)) / .16)) if d > -.05 else 0.0
        face = (.10 * lo + .52 * smooth(d / .55)) * (1 - smooth((t - T(52.6)) / .35))
        ex, ey = s.eye
        q = 1.03 + .06 * max(0, d) + sum(.022 * whip((t - T(b) + .05) / .4, .22, .5) for b in (51, 52))
        x, y = 470 + 7 * noise1(t * .5, 41), 672 + 7 * noise1(t * .45, 42)
        c.save()
        c.translate(x, y)
        c.scale(q, q)
        c.translate(-ex, -ey)
        put(s.buf, c.getTotalMatrix(), s.watch, face, lo)
        c.restore()
        if op > .01:
            c.save()
            c.translate(x, y)
            c.scale(q * (1 + .10 * math.exp(-max(0, d) / .1)), q * (.04 + .96 * op))
            c.translate(-ex, -ey)
            F.glow(s.buf, c.getTotalMatrix(), s.hook[1], (1.05 + 1.0 * pulse(t, T(50), .14) + .9 * sum(pulse(t, T(b), .14) for b in (51, 52))) * op ** .5)
            c.restore()

    def thrown(s, c, t, mind):
        for r in s.plies:
            p = r["cap"]
            d = t - (r["t"] - .012)
            if not p or not 0 <= d < 1.1:
                continue
            x0, y0 = s.foot(r["to"])
            xa, ya = s.foot(r["frm"])
            L = math.hypot(x0 - xa, y0 - ya) or 1
            vx, vy = (x0 - xa) / L * 1150, (y0 - ya) / L * 700 - 820
            if abs(vx) < 300:
                vx = 520 if r["i"] % 4 < 2 else -520
            x, y = x0 + vx * d, y0 + vy * d + 1750 * d * d
            rot = (1 if vx > 0 else -1) * 520 * d
            if mind:
                yield_ = s.neon[p.pt, p.white]
                s.neon_at(c, yield_, x, y, SQ * PSC * (1 + .4 * d), rot, max(0.0, 1 - d / .5), .4)
            else:
                sp = s.day[p.pt, p.white]
                sp.shadow.draw(c, x + 30, y + 40, SQ * PSC, rot, skia.Paint(Alphaf=.32), pivot=.4)
                sp.draw(c, x, y, SQ * PSC * (1 + .45 * d), rot, pivot=.4)

    # ------------------------------------------------------------ drawing: mind
    def neon_at(s, c, L, x, y, unit, rot, gain, pivot=0.0):
        k = unit / s.nu
        c.save()
        c.translate(x, y - pivot * unit)
        if rot:
            c.rotate(rot)
        c.translate(0, pivot * unit)
        c.scale(k, k)
        c.translate(-L.w / 2, -L.h * .86)
        F.glow(s.buf, c.getTotalMatrix(), L, gain)
        c.restore()

    def stage_sprite(s, pt, w, k):
        k = int(clamp(k) * 14)
        if (pt, w, k) not in s.stages:
            s.stages[pt, w, k] = Layer(neon_rgba(pt, w, int(s.nu), k / 14), True, 3)
        return s.stages[pt, w, k]

    def appear(s, t):
        """how much of the position he sees: 0 nothing, 1 everything"""
        if t < T(17.85):
            return 0.0
        return clamp((t - T(17.85)) / (T(19.7) - T(17.85)))

    def flick(s, t):
        return 1 + .05 * noise1(t * 21, 11) + .035 * noise1(t * 7, 12)

    def draw_mind(s, c, t):
        s.mask_rect = []
        m, z, rot = s.bmat(t)
        ap = s.appear(t) if t < T(24) else 1.0
        s.specks(c, t)
        fl = s.flick(t) * (1 + 1.0 * (pulse(t, T(18), .16) + pulse(t, T(24), .16)) * (t < T(26)) + .28 * sum(pulse(t, T(b), .10) for b in (19, 20, 21, 22, 23, 25, 41, 42, 43, 44, 45)))
        c.save()
        c.concat(m)
        dead = T(31.45) <= t < T(31.93)                 # one breath of darkness before the drop
        if ap > 0 and not dead:
            g = smooth(ap * 2.2)
            c.save()
            c.scale(1 / UP, 1 / UP)
            c.translate(-60 * UP, -60 * UP)
            F.glow(s.buf, c.getTotalMatrix(), s.grid, g * fl)
            c.restore()
        if dead:                                        # only the knight, on his way
            p = s.hero()
            x, y, lift, r, sc = s.piece_at(p, t)
            s.neon_at(c, s.neon[2, True], x, y - 10 * lift, SQ * PSC * sc * (1 + .05 * lift), r, 1.25)
            c.restore()
            s.arcs(m, z, t, True)
            return
        var = T(40.6) <= t < T(46.9)
        rest, mov = s.split(t, var)
        if ap >= 1:
            s.marks(c, t, True)
            L, x0, y0 = s.mind_layer(("m", rest))
            c.save()
            c.translate(x0, y0)
            c.scale(1 / UP, 1 / UP)
            F.glow(s.buf, c.getTotalMatrix(), L, fl)
            c.restore()
            for p, (x, y, lift, r, sc) in mov:
                s.neon_at(c, s.neon[p.pt, p.white], x, y - 10 * lift, SQ * PSC * sc * (1 + .05 * lift), r, fl * (1.25 if p.white else 1.35))
        else:
            cur = s.last(t)
            for p in s.pcs:
                a = s.piece_at(p, t)
                if a is None:
                    continue
                x, y, lift, r, sc = a
                g = 0.0
                for tb, sq, i in p.path[1:]:            # nothing but the piece that moves, and it goes out again
                    if T(11.95) <= tb < T(18):
                        d = t - (tb - .26)
                        if 0 <= d:
                            g = max(g, smooth(d / .08) * (1 if t < tb + .10 else math.exp(-(t - tb - .10) / .17)))
                if ap > 0:                              # memory: from the last square outwards, stroke by stroke
                    d = math.hypot(x - s.foot(cur)[0], y - s.foot(cur)[1]) / SQ
                    k = clamp((ap * 1.55 - d * .085) / .52)
                    if k > 0:
                        s.neon_at(c, s.stage_sprite(p.pt, p.white, k), x, y - 10 * lift, SQ * PSC, r, fl * (1 + .8 * (1 - k)))
                if T(14.9) < t < T(18.4):               # the sound of a move runs over the board and shows for a moment what stands there
                    h = 0.0
                    for i in (11, 12, 13):
                        q = s.plies[i]
                        d = t - q["t"]
                        if 0 < d < 1.0:
                            a, b = s.foot(q["to"])
                            h += .85 * math.exp(-((math.hypot(x - a, y - b) - 1150 * d) / 105) ** 2) * math.exp(-d / .55)
                    h *= smooth((m.mapXY(x, y - .9 * SQ).y() - 395) / 75)       # nothing lights up behind the words
                    if h > .02:
                        s.neon_at(c, s.neon[p.pt, p.white], x, y - 10 * lift, SQ * PSC, r, h * 1.5)
                if g > .02:
                    s.neon_at(c, s.neon[p.pt, p.white], x, y - 10 * lift, SQ * PSC * 1.06, r, g * (1.7 if p.white else 2.1) * (1 - smooth(ap * 3)))
        for _ in s.thrown(c, t, True) or ():
            pass
        c.restore()
        s.arcs(m, z, t, True)
        if s.five(t) > .001:
            s.others(c, t)

    def specks(s, c, t):
        """what one sees with closed eyes: faint specks at different depths, they show that the camera moves"""
        z, fx, fy, ax, ay, rot = s.cam(t)
        r = np.random.default_rng(12)
        k = 1.0 if t < T(19) else .62
        for x, y, d, a, q, ph in zip(r.uniform(-700, 1650, 210), r.uniform(-1100, 2050, 210), r.uniform(.35, 1.7, 210), r.uniform(.25, 1, 210), r.uniform(1.1, 3.4, 210), r.uniform(0, 6.3, 210)):
            zz = z ** d
            X, Y = 540 + (x - fx * d - 540 + 472 * d) * zz + (ax - 540) * d, 960 + (y - fy * d - 480 + 472 * d + 14 * math.sin(t * .7 + ph)) * zz + (ay - 985) * d
            if -10 < X < 1090 and -10 < Y < 1930:
                b = a * k * (.6 + .4 * math.sin(t * 2.3 + ph))
                c.drawCircle(X, Y, 1.25 * q * d ** .5, skia.Paint(Color=skia.Color(140, 225, 212, int(205 * b)), AntiAlias=True))

    def last(s, t):
        q = chess.E4
        for r in s.plies:
            if t >= r["t"] - .02:
                q = r["to"]
        return q

    # ------------------------------------------------------------ lines of light
    def arcs(s, m, z, t, mind):
        """trails of the moves; frames, rays and crosses of the mate; everything into two grey maps"""
        h, w = s.buf.shape[:2]
        R = w / W
        core = np.zeros((h // 2, w // 2), np.uint8)
        q = np.zeros((h // 2, w // 2), np.uint8)        # black's lines
        k2 = R * .5
        pt = lambda x, y: (lambda p: (int(p.x() * k2 * 16), int(p.y() * k2 * 16)))(m.mapXY(x, y))
        used = [False, False]

        def line(pts, wd, v, his=True):
            if v < 4 or len(pts) < 2:
                return
            a = core if his else q
            used[0 if his else 1] = True
            cv2.polylines(a, [np.array(pts, np.int32)], False, int(min(255, v)), max(1, int(round(wd * z ** .5 * k2 * 2 / 2))), cv2.LINE_AA, 4)
        if mind:
            for x0, y0, x1, y1, al in s.mask_rect:
                line([pt(x0, y0), pt(x1, y0), pt(x1, y1), pt(x0, y1), pt(x0, y0)], 3, 120 * al)
        for r in s.plies:                               # trail behind a moving piece
            D = s.move_time(r)
            t0, t1 = r["t"] - D, r["t"]
            if not (t0 < t < t1 + .55) or (T(4) > t):
                continue
            if not mind and not (r["i"] >= 28 and r["white"]):
                continue
            a = []
            for i in range(17):
                tt = min(t, t0 + D * i / 16)
                b = s.piece_at(r["pc"], tt)
                if b:
                    a.append(pt(b[0], b[1] - 10 * b[2] - .32 * SQ * b[4]))
                if t0 + D * i / 16 > t:
                    break
            v = 255 * (1 if t < t1 else math.exp(-(t - t1) / .16))
            for j, (f, g) in enumerate(((1.0, .35), (.5, .7))):
                line(a[int(len(a) * (1 - f)):], (9 if r["i"] in (28, 30, 34) else 5) * (1 - .3 * j), v * g, r["white"])
        if mind and T(14.9) < t < T(18.4):
            for i in (11, 12, 13):
                d = t - s.plies[i]["t"]
                if 0 < d < .9:
                    a, b = s.foot(s.plies[i]["to"])
                    q = np.linspace(0, 2 * math.pi, 72)
                    for o, g in ((0, 1.0), (55, .45)):
                        R_ = max(4, 1150 * d - o)
                        line([pt(a + R_ * math.cos(v), b - .3 * SQ + R_ * math.sin(v)) for v in q], 3, 150 * g * math.exp(-d / .35))
        if mind and T(40.6) <= t < T(46.9):
            s.mate_lines(line, pt, t, T(P.VAR[1]), chess.E6, chess.G5, s.varboard(), T(46.0))
        if t >= T(54) and not mind:
            s.mate_lines(line, pt, t, T(54), chess.G6, chess.H4, s.final, T(56.9))
        for on, a, col, kc, ks in ((used[0], core, TEAL / 255, 1.0, 1.9), (used[1], q, np.array([.62, .68, .70]), .7, .35)):
            if on:
                b = cv2.resize(a, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
                b = cv2.GaussianBlur(b, (0, 0), 3.2 * max(R, .5))
                F.addmask(s.buf, cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR), cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR), *(np.float32(v) for v in col), np.float32(kc), np.float32(ks))

    def varboard(s):
        b = chess.Board(s.plies[30]["fen"])
        b.push_san("Kxe6")
        b.push_san("Ng5")
        assert b.is_checkmate()
        return b

    def mate_lines(s, line, pt, t, t0, king, checker, b, t1):
        """crosses on the squares he cannot go to, a frame around the king, the line of the check"""
        d = t - t0
        if d < 0 or t > t1:
            return
        o = 1 - smooth((t - t1 + .25) / .25)
        n = 0
        for sq in chess.SquareSet(chess.BB_KING_ATTACKS[king]):
            p = b.piece_at(sq)
            if p and p.color == chess.BLACK:
                continue
            x, y = (chess.square_file(sq) + .5) * SQ, (7.5 - chess.square_rank(sq)) * SQ
            k = clamp((d - .10 - .045 * n) / .10)
            n += 1
            if k > 0:
                a = 25 * k
                v = 235 * o * (1 + .5 * (1 - k))
                line([pt(x - a, y - a), pt(x + a, y + a)], 6, v)
                line([pt(x + a, y - a), pt(x - a, y + a)], 6, v)
        x, y = chess.square_file(king) * SQ, (7 - chess.square_rank(king)) * SQ
        g = 1 + .35 * math.exp(-d / .08)
        cx, cy, q = x + SQ / 2, y + SQ / 2, SQ * .47 * g
        line([pt(cx - q, cy - q), pt(cx + q, cy - q), pt(cx + q, cy + q), pt(cx - q, cy + q), pt(cx - q, cy - q)], 7, 255 * o)

    # ------------------------------------------------------------ five games
    OTHER = [("r1bqkb1r/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 214, 560, -4), ("rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4", 868, 540, 3),
             ("r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 208, 1420, 3.5), ("rnbqk1nr/pppp1ppp/8/2b1p3/2B1P3/8/PPPP1PPP/RNBQK1NR w KQkq - 2 3", 874, 1436, -3)]
    REPLY = ["a7a6", "c1g5", "f8b4", "d2d4"]

    def others(s, c, t):
        """the other four boards of that evening (the positions are only examples)"""
        k = s.five(t)
        for i, (fen, x, y, r) in enumerate(s.OTHER):
            b = chess.Board(fen)
            key = ("o", tuple(sorted(((p.piece_type, p.color, *s.foot(q)) for q, p in b.piece_map().items()), key=lambda e: e[3])))
            L, x0, y0 = s.mind_layer(key)
            d = clamp((t - T(21.6) - .08 * i) / .25)
            u = s.fuse(t)
            k = whip((t - T(21.35)) / (T(22.7) - T(21.35)), .38, .5)
            g = k * d * (.85 + .9 * pulse(t, T(22 + i * .33), .2)) * s.flick(t + i) * (1 + .9 * u) * (t < T(24))
            z = lerp(.305 * (1 + 1.9 * (1 - k)) * (1 + .02 * noise1(t * .5, 30 + i)), .95, u)
            dx, dy = (x - 540) * (1 + 1.1 * (1 - k)) * (1 - u), (y - 985) * (1 + 1.1 * (1 - k)) * (1 - u)
            r = r * (1 - u)
            c.save()
            c.translate(540 + s.swing[0], 985 + s.swing[1])
            c.rotate(s.swing[2])
            c.translate(dx, dy)
            c.rotate(r)
            c.scale(z, z)
            c.translate(-4 * SQ, -4 * SQ)
            c.save()
            c.scale(1 / UP, 1 / UP)
            c.translate(-60 * UP, -60 * UP)
            F.glow(s.buf, c.getTotalMatrix(), s.grid, g)
            c.restore()
            c.translate(x0, y0)
            c.scale(1 / UP, 1 / UP)
            F.glow(s.buf, c.getTotalMatrix(), L, g)
            c.restore()

    # ------------------------------------------------------------ evening: his pieces are the lamps
    def evening(s, c, t):
        L = s.ambient(t)
        m, z, rot = s.bmat(t)
        lamps = []
        if s.dusk(t):
            for p in s.pcs:
                a = s.piece_at(p, t)
                g = s.lit(p, t) if a else 0.0
                if g > .01:
                    lamps.append((p, a, g))
                    q = m.mapXY(a[0], a[1] - .35 * SQ)
                    R = (1.55 + .5 * a[4]) * SQ * z / 1080 * (1.0 if p.pt != 1 else .8)
                    d2 = ((s.lx - q.x() / 1080) ** 2 + (s.ly - q.y() / 1080) ** 2) / R ** 2
                    L += (g * (.62 if p.pt != 1 else .46) * (np.exp(-d2) + .11 * np.exp(-d2 / 7)))[..., None] * (TEAL / 255 * .94 + .06)
            for r in s.plies:                           # the captured lamp goes out
                if r["i"] == 29 and 0 <= t - r["t"] < .5:
                    q = m.mapXY(*s.foot(r["to"]))
                    d2 = ((s.lx - q.x() / 1080) ** 2 + (s.ly - q.y() / 1080) ** 2) / .16 ** 2
                    L += (1.0 * math.exp(-(t - r["t"]) / .10) * (.6 + .4 * math.sin(t * 90)) * np.exp(-d2))[..., None] * TEAL / 255
            for b, sq, g in ((32, chess.F7, 1.25), (37, chess.E6, .9), (50, chess.G4, .55), (54, chess.H4, 1.05)):      # a wave of light runs over the cloth
                d = t - T(b)
                if 0 <= d < .9:
                    q = m.mapXY(s.foot(sq)[0], s.foot(sq)[1] - .3 * SQ)
                    R = 1.9 * d ** .75
                    D = np.sqrt((s.lx - q.x() / 1080) ** 2 + (s.ly - q.y() / 1080) ** 2)
                    wv = np.exp(-((D - R) / (.05 + .16 * d)) ** 2) + .55 * np.exp(-((D - R * .72) / (.05 + .12 * d)) ** 2)
                    L += (g * math.exp(-d / .30) * wv)[..., None] * (TEAL / 255 * .85 + .15)
                    L += g * .55 * math.exp(-d / .07)
            d = t - T(35)                               # the knight is taken: the room loses its light for a moment
            if d > 0:
                L *= 1 - .42 * math.exp(-d / .26)
            lo = s.loom(t)
            if lo > 0:                                  # above the board the picture keeps its own light
                e = m.mapXY(4 * SQ, -MG).y() / 1080
                k = (np.clip((e - s.ly) / .02 + .5, 0, 1) * smooth((lo - .55) / .45))[..., None]
                L = L * (1 - k) + 1.0 * k
            top = np.clip((.43 - s.ly) / .13, 0, 1)[..., None]      # words need a calm top
            L *= 1 - .86 * top * s.wordy(t)
        F.shine(s.buf, L.astype(np.float32))
        c.save()
        c.concat(m)
        if s.dusk(t):
            lit = {id(p) for p, _, g in lamps if g > .25}
            for p in s.pcs:
                a = s.piece_at(p, t) if p.white and id(p) not in lit else None
                if a:
                    s.neon_at(c, s.neon[p.pt, False], a[0], a[1] - 10 * a[2], SQ * PSC * a[4], a[3], .42 * smooth((t - T(32)) / .3))
        for p, (x, y, lift, r, sc), g in lamps:
            s.neon_at(c, s.neon[p.pt, True], x, y - 10 * lift, SQ * PSC * sc * (1 + .05 * lift), r, .95 * g)
        s.verdict(c, t)
        c.restore()
        if s.dusk(t):
            s.arcs(m, z, t, False)

    def verdict(s, c, t):
        """!! as two tubes of light"""
        for i, b, sq in ((28, 34.2, chess.F8), (30, 40.2, chess.D6), (32, 51.9, chess.G5)):       # empty squares next to the piece
            r = s.plies[i]
            assert chess.Board(r["fen"]).piece_at(sq) is None
            d = t - r["t"]
            if d < 0 or t > T(b):
                continue
            x, y = (chess.square_file(sq) + .5) * SQ, (7.5 - chess.square_rank(sq)) * SQ
            k = (1 + 1.5 * math.exp(-d / .045) - .14 * math.exp(-((d - .14) / .05) ** 2)) * (1 - smooth((t - T(b) + .16) / .16))
            if k < .02:
                continue
            g = 1.0 if d > .22 else (.5 if int(d * 60) % 3 == 1 else 1.25)           # the tubes catch
            c.save()
            c.translate(x, y - .02 * SQ)
            c.rotate(7 + 4 * math.exp(-d / .2) * math.sin(d * 40))
            c.scale(k * .335, k * .335)
            c.translate(-s.bang.w / 2, -s.bang.h * .47)
            F.glow(s.buf, c.getTotalMatrix(), s.bang, g)
            c.restore()

    def film(s):
        w, h = int(W * s.R), int(H * s.R)
        r = np.random.default_rng(3)
        g = r.normal(0, 1, (h + 256, w + 256)).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), .7 * max(s.R, .5))
        s.grain = (g / g.std() * .62).astype(np.float32)
        Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.hypot((X / w - .5) * 1.05, (Y / h - .5) * .95)
        s.vig = (1 - .30 * np.clip((d - .38) / .42, 0, 1) ** 1.7).astype(np.float32)
        s.ly, s.lx = np.mgrid[0:240, 0:135].astype(np.float32)
        s.lx, s.ly = s.lx / 134, s.ly / 239 * 16 / 9
        # the verdict sign
        n, m = 360, 400
        l = np.zeros((m, n), np.uint8)
        b = np.zeros((m, n), np.uint8)
        for ox in (-62, 62):
            cx = n / 2 + ox
            a = np.array([(cx - 36, 62), (cx + 36, 62), (cx + 19, 224), (cx - 19, 224)])
            cv2.polylines(l, [np.round(a * 16).astype(np.int32)], True, 255, 7, cv2.LINE_AA, 4)
            cv2.circle(l, (int(cx), 284), 27, 255, 7, cv2.LINE_AA)
            cv2.fillPoly(b, [np.round(a * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            cv2.circle(b, (int(cx), 284), 27, 255, -1, cv2.LINE_AA)
        l, b = l.astype(np.float32) / 255, b.astype(np.float32) / 255
        g = cv2.GaussianBlur(l, (0, 0), 6) * 1.6 + cv2.GaussianBlur(l, (0, 0), 20) * 2.0
        col = TEAL / 255
        im = g[..., None] * col * .62 + b[..., None] * col * .62 + l[..., None] * (col * .2 + .85)
        s.bang = Layer(np.dstack([np.clip(im, 0, 1) * 255, np.full((m, n), 255)]).astype(np.uint8), True, 3)
        a = np.clip(cv2.GaussianBlur(np.maximum(b, l), (0, 0), 9) * 1.7, 0, 1)
        s.bangb = Layer(np.dstack([np.zeros((m, n, 3)), a * 255]).astype(np.uint8), True, 3)

    # ------------------------------------------------------------ the portrait and the way through the gauze
    def gaze(s, t):
        """log zoom towards his eye: 0 = portrait, 5.9 = through a hole of the gauze"""
        if t < T(20):
            k = clamp((t - T(2.62)) / (T(4.0) - T(2.62)))
            steps = .085 * whip((t - T(1) + .05) / .45, .22, .5) + .105 * whip((t - T(2) + .05) / .45, .22, .5)
            return .05 * t / 1.5 + steps + 5.75 * k ** 2.3
        k = clamp((t - T(57.05)) / (T(58.8) - T(57.05)))
        steps = .022 * whip((t - T(60) + .05) / .5, .22, .5) + .022 * whip((t - T(61.6) + .05) / .5, .22, .5)
        return 5.9 * (1 - whip(k, .16, .42)) + .02 + .020 * max(0, t - T(58.6)) / 3 + steps

    def draw_photo(s, c, t):
        Z = s.gaze(t)
        end = t > T(20)
        z = math.exp(Z)
        ex, ey = s.eye
        lk = 1.0
        beat = .74 + .62 * sum(pulse(t, T(b), .16) for b in (0, 1, 2, 57, 58, 59, 60, 61, 62, 63)) + .10 * noise1(t * 9, 2)
        if end:
            out = smooth((t - T(63.25)) / .10)          # the light goes out
            lk = 1 - out
            beat *= 1 - smooth((t - T(63.42)) / .16)
        jx, jy = 13 * noise1(t * .5, 21), 14 * noise1(t * .45, 22)

        def lay(L, k, x, y, light, add_=False, alpha=1.0):
            c.save()
            c.translate(540 + (ex - 540) * math.exp(-Z * 1.2) + jx, 960 + (ey - 960) * math.exp(-Z * 1.2) + jy)
            c.scale(k, k)
            c.translate(-x, -y)
            if add_:
                F.glow(s.buf, c.getTotalMatrix(), L, light)
            else:
                put(s.buf, c.getTotalMatrix(), L, light, alpha)
            c.restore()
        c.clear(skia.Color(5, 6, 7))
        if Z < 3.4:
            f = s.fallframe(t) if end else None
            base, eye = f or s.hook
            q = W / base.w
            lay(base, z * q, ex / q, ey / q, lk)
            lay(eye, z * q, ex / q, ey / q, beat * (1 if Z < 1.5 else 1 + .5 * (Z - 1.5)), True)
            if s.close is not None and 1.25 < Z and not f:
                a = smooth((Z - 1.35) / .45)
                cb, ce = s.close
                q = W / cb.w * .205 / 1.24
                # the close-up shows the same place: eye light centre at its own spot
                lay(cb, z * q, s.closec[0], s.closec[1], lk * (1 - .35 * smooth((Z - 2.4) / 1)), False, a)
                lay(ce, z * q, s.closec[0], s.closec[1], beat * a, True)
        if Z < 1.2:
            L = np.full((240, 135), 1.0, np.float32)
            for a, b, sg, g in ((.35, 2.3, 1, .75), (58.7, 60.9, -1, .55), (61.0, 63.2, 1, .60)):
                k = (t - T(a)) / (T(b) - T(a))
                if 0 < k < 1:
                    x = lerp(-.45, 1.45, k if sg > 0 else 1 - k)
                    L += g * np.exp(-((s.lx + .35 * (s.ly - .9) - x) / .20) ** 2) - .16 * math.sin(math.pi * k)
            F.shine(s.buf, np.repeat(L[..., None], 3, -1))
        if end and Z < .5:
            s.crown(c, t, lk)
        return Z

    def fallframe(s, t):
        """bandage coming loose: rendered frames, 30 per second from beat 57.9 on"""
        i = int((t - T(58.35)) * 30)
        if i < 0:
            return None
        if s.nfall < 75:                                # frames not rendered yet: go straight to the last picture
            return s.after if i > 40 else None
        i = min(i, s.nfall - 1)
        if i not in s.falls:
            if len(s.falls) > 3:
                s.falls.pop(next(iter(s.falls)))
            s.falls[i] = s.photo(f"drop/{i:03d}", smooth((i - 11) / 11))
        return s.falls[i]

    def crown(s, c, t, lk):
        """11 years later: a crown of light"""
        k = clamp((t - T(60.9)) / .85)
        if k <= 0:
            return
        L = s.crowns[int(k * 20)]
        z = math.exp(s.gaze(t))
        ex, ey = s.eye
        c.save()
        c.translate(ex, ey)
        c.scale(z, z)
        c.translate(-ex, -ey)
        c.translate(s.crownat[0], s.crownat[1])
        c.rotate(12)
        c.scale(.72, .72)
        c.translate(-L.w / 2, -L.h / 2)
        F.glow(s.buf, c.getTotalMatrix(), L, s.flick(t) * (1 - smooth((t - T(63.35)) / .2)))
        c.restore()

    def gauzeway(s, c, t, Z):
        """threads fly past"""
        k = math.exp(Z) / 16.9
        a = smooth((Z - 2.45) / .55)
        if a <= 0 or k > 60:
            return
        c.save()
        c.translate(540, 960)
        c.rotate((Z - 3) * 4)
        c.scale(k * s.yk, k * s.yk)
        c.translate(-s.hole[0], -s.hole[1])
        l = .92 * (1 - .45 * smooth((Z - 3.6) / 1.2))
        put(s.buf, c.getTotalMatrix(), s.yarn, l, a * (1 - smooth((Z - 5.3) / .5)))
        c.restore()

    # ------------------------------------------------------------ one instant
    def draw(s, c, t):
        name, edge, right = s.world(t)
        Z = s.gaze(t) if (t < T(4.25) or t > T(57.0)) else 9
        if name == "photo":
            s.draw_photo(c, t)
            if Z > 2.9:                                 # behind the gauze: daylight, or the evening board
                k = smooth((Z - 3.0) / .7)
                if t < T(20):
                    s.buf[..., :3] = np.clip(s.buf[..., :3] * (1 - k) + 225 * k, 0, 255).astype(np.uint8)
                else:
                    s.buf[..., :3] = np.clip(s.buf[..., :3] * (1 - k) + np.array([8, 40, 36]) * k, 0, 255).astype(np.uint8)
            s.gauzeway(c, t, Z)
            return
        if name in ("day", "both"):
            g = int(200 * (1 - s.loom(t)))
            c.clear(skia.Color(g, g, g))
            for _ in s.draw_day(c, t) or ():
                pass
            s.evening(c, t)
            if T(11.0) < t < T(12):
                s.pupil(c, t)
        if name == "both":
            a = s.buf
            b, sf = s.second
            s.buf = b
            c2 = sf.getCanvas()
            c2.save()
            c2.setMatrix(c.getTotalMatrix())
            c2.clear(skia.Color(4, 5, 6))
            s.draw_mind(c2, t)
            c2.restore()
            s.buf = a
            R = a.shape[1] / W
            F.wipe(a, b, edge * R, -.10, right)
            s.edgeline(edge)
        if name == "mind":
            c.clear(skia.Color(4, 5, 6))
            s.draw_mind(c, t)
        if t < T(4.25):
            s.gauzeway(c, t, Z)
        if t > T(57.0):
            s.gauzeway(c, t, Z)

    def pupil(s, c, t):
        """close to the knight: a sharper picture of him, then the dark of his eye"""
        m, z, rot = s.bmat(t)
        p = next(r for r in s.plies if r["i"] == 8)["pc"]
        a = s.piece_at(p, t)
        if z > 3.0:
            c.save()
            c.concat(m)
            s.bigk.draw(c, a[0], a[1] - 10 * a[2], SQ * PSC * a[4] * (1 + .05 * a[2]), a[3], skia.Paint(Alphaf=smooth((z - 3.0) / 2), ColorFilter=skia.ColorFilters.Matrix([.93, 0, 0, 0, 0, 0, .93, 0, 0, 0, 0, 0, .93, 0, 0, 0, 0, 0, 1, 0])))
            c.restore()
        k = clamp((t - T(11.52)) / (T(11.93) - T(11.52)))
        if k > 0:
            q = m.mapXY(*s.eyepos(t))
            r = SQ * z * .022 * (.4 + .6 * smooth(k * 2)) + 1500 * k ** 5
            c.drawCircle(q.x(), q.y(), r * 1.0, skia.Paint(Color=skia.Color(4, 5, 6), AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2 + .05 * r)))

    def edgeline(s, x):
        h, w = s.buf.shape[:2]
        R = w / W
        a = np.zeros((h // 4, w // 4), np.uint8)
        p = lambda y: (int((x + -.10 * (y - 960)) * R / 4 * 16), int(y * R / 4 * 16))
        cv2.line(a, p(-50), p(1970), 255, max(1, int(3 * R)), cv2.LINE_AA, 4)
        b = cv2.GaussianBlur(a, (0, 0), 7 * R)
        F.addmask(s.buf, cv2.resize(a, (w, h)), cv2.resize(b, (w, h)), *(np.float32(v) for v in TEAL / 255), np.float32(1), np.float32(2.4))

    # ------------------------------------------------------------ frames
    def speed(s, t):
        e = 1 / 60
        v = 0.0
        if t < T(4.3) or t > T(57.0):
            v = abs(math.exp(s.gaze(t + e)) - math.exp(s.gaze(t - e))) / math.exp(s.gaze(t)) * 700
        name = s.world(t)[0]
        if name != "photo":
            m1, m2 = s.bmat(t - e)[0], s.bmat(t + e)[0]
            for q in ((0, 0), (944, 944), (944, 0), (0, 944), (472, 472)):
                a, b = m1.mapXY(*q), m2.mapXY(*q)
                if -900 < a.x() < 1980 and -900 < a.y() < 2820:
                    v = max(v, min(900, math.hypot(a.x() - b.x(), a.y() - b.y())))
            if s.world(t - e)[1] is not None and s.world(t + e)[1] is not None:
                v = max(v, abs(s.world(t - e)[1] - s.world(t + e)[1]))
            for r in s.plies:
                if r["t"] - s.move_time(r) - .02 < t < r["t"] + .02:
                    v = max(v, 60 if r["i"] == 28 else 30)
                if r["cap"] and r["t"] - .02 < t < r["t"] + .55:
                    v = max(v, 45)
                if r["i"] >= 28 and 0 <= t - r["t"] < .30:
                    v = max(v, 40)
        elif t > T(57.7):
            v = max(v, 0)
        return v

    def raw(s, t, R, n, shutter):
        w, h = int(W * R), int(H * R)
        if (w, h) not in s.surf:
            s.surf[w, h] = surface(h, w), surface(h, w)
        (s.buf, sf), s.second = s.surf[w, h]
        main = s.buf
        c = sf.getCanvas()
        acc = np.zeros((h, w, 3), np.float32)
        for j in range(n):
            tt = t + ((j + .5) / n - .5) * shutter / P.FPS if n > 1 else t
            c.save()
            c.scale(R, R)
            s.buf = main
            s.draw(c, max(tt, -.01))
            c.restore()
            accum(acc, main)
        return np.sqrt(acc / n)

    def frame(s, i, sub=True):
        t = i / P.FPS
        if i >= P.NF - 4:                               # the light is on again: this is the first frame
            t = 0.0
        R = s.R
        v = s.speed(t)
        n = 1 if v < 3 else int(clamp(math.ceil(v * .75 / 6), 4, 22))
        if v > 170 and R > .6:
            a = s.raw(t, R / 2, n, .80)
            a = cv2.resize(a, (int(W * R), int(H * R)), interpolation=cv2.INTER_CUBIC)
        else:
            a = s.raw(t, R, n, .74)
        gain = 1 + .012 * noise1(t * 13, 20)
        w, h = int(W * R), int(H * R)
        if "ov" not in s.surf:
            s.surf["ov"] = surface(h, w)
        o, sf = s.surf["ov"]
        c = sf.getCanvas()
        c.clear(skia.ColorTRANSPARENT)
        if sub:
            c.save()
            c.scale(R, R)
            s.words.draw(c, t)
            s.credit(c, t)
            s.called(c, t)
            c.restore()
        r = np.random.default_rng(i)
        gy, gx = int(r.integers(0, 256)), int(r.integers(0, 256))
        return finish(a, s.vig, np.float32(gain), o, s.grain[gy:gy + h, gx:gx + w])

    def called(s, c, t):
        """he only hears the move"""
        for i in range(8, 14):
            r = s.plies[i]
            d = t - r["t"]
            if -.05 < d < .52:
                q = s.bmat(t)[0].mapXY(*s.foot(r["to"]))
                k = smooth((d + .05) / .07) * (1 - smooth((d - .34) / .16))
                f = skia.Font(s.words.tf, 74)
                col = skia.Color(52, 232, 206) if r["white"] else skia.Color(214, 224, 226)
                p = skia.Paint(Color=col, AntiAlias=True)
                p.setAlpha(int(255 * k))
                c.drawString(r["san"], q.x() + 128, q.y() - 74, f, p)

    def credit(s, c, t):
        k = smooth((t - T(61.6)) / .2) * smooth((T(63.3) - t) / .12)
        if k > 0:
            f = skia.Font(s.words.tf, 28)
            for i, tx in enumerate(("alekhine \u2013 feldt, 1916", "CamefromXegave")):
                w = f.measureText(tx)
                c.drawString(tx, 60, 1568 + 34 * i, f, skia.Paint(Color=skia.Color(175, 186, 184, int(225 * k)), AntiAlias=True))


def _late(s):
    """things that need several pictures: close-up centre, falling frames, crown"""
    s.nfall = 0
    while (ART / f"drop/{s.nfall:03d}.png").exists():
        s.nfall += 1
    s.falls = {}
    if s.close is not None:
        b = s.close[0]
        # the portrait's eye point in the close-up: both cameras look along the same direction
        s.closec = (b.w / 2 + (s.eye[0] - s.closeat[0]) / W * b.w * 1.24 / .205, b.h / 2 + (s.eye[1] - s.closeat[1]) / H * b.h * 1.24 / .205)
    # crown: our own queen-free drawing, five points with beads
    n, m = 620, 330
    base = [(-190, 90), (-232, -46), (-118, 26), (-70, -86), (0, 14), (70, -86), (118, 26), (232, -46), (190, 90)]
    st = [np.array(base, float), np.array([(-190, 90), (-95, 108), (0, 114), (95, 108), (190, 90)], float), np.array([(-184, 62), (-92, 80), (0, 86), (92, 80), (184, 62)], float)]
    for x, y in ((-232, -62), (-70, -102), (70, -102), (232, -62)):
        a = np.linspace(0, 2 * math.pi, 20)
        st.append(np.c_[x + 16 * np.cos(a), y + 16 * np.sin(a)])
    st = [N.resample(q, 3.0)[0] for q in st]
    s.crowns = []
    for i in range(21):
        l = np.zeros((m, n), np.uint8)
        for j, q in enumerate(st):
            k = clamp((i / 20 - .05 * j) / (1 - .05 * len(st)))
            e = int(k * (len(q) - 1))
            if e >= 1:
                cv2.polylines(l, [np.round((q[:e + 1] + [n / 2, m / 2]) * 16).astype(np.int32)], False, 255, 6, cv2.LINE_AA, 4)
        l = l.astype(np.float32) / 255
        g = cv2.GaussianBlur(l, (0, 0), 6) * 1.6 + cv2.GaussianBlur(l, (0, 0), 20) * 2.0
        col = TEAL / 255
        s.crowns.append(Layer(np.dstack([np.clip(g[..., None] * col * .55 + l[..., None] * (col * .25 + .78), 0, 1) * 255, np.full((m, n), 255)]).astype(np.uint8), True, 3))
    s.crownat = (575, 634)


_init = Stage.__init__


def _full(s, R=1.0):
    s.closeat = (0.0, 0.0)
    _init(s, R)
    # where the close-up's centre lies in the portrait (from the two cameras)
    s.closeat = s.portrait_px(-.176 + .012, .866)
    _late(s)


def portrait_px(s, x, z):
    """portrait camera of portrait.py: a point on the plane y = 0 -> screen px"""
    view, lens, yaw, pitch, aim = 1.24, 66, math.radians(11), math.radians(1), (-.035, .895)
    fov = 2 * math.atan(18 / lens)
    D = view / 2 / math.tan(fov / 2)
    fw = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), -math.sin(pitch)])
    e = np.array([aim[0], 0, aim[1]]) - fw * D
    rt = np.cross(fw, [0, 0, 1.])
    rt /= np.linalg.norm(rt)
    up = np.cross(rt, fw)
    v = np.array([x, 0, z]) - e
    k = H / 2 / math.tan(fov / 2) / (v @ fw)
    return W / 2 + v @ rt * k, H / 2 - v @ up * k


Stage.portrait_px = portrait_px
Stage.__init__ = _full

if __name__ == "__main__":
    import time
    t0 = time.time()
    S = Stage(1.0)
    print("load", round(time.time() - t0, 1), "eye", S.eye, "fall frames", S.nfall)
    out = P.ROOT / "build/edits/blindfold/stills"
    out.mkdir(parents=True, exist_ok=True)
    for b in sys.argv[1:]:
        t0 = time.time()
        i = int(clamp(round(T(float(b)) * 30), 0, P.NF - 1))
        im = S.frame(i)
        cv2.imwrite(str(out / f"b{float(b):06.2f}.png"), im[..., ::-1])
        print(b, "frame", i, "%.2f s" % (time.time() - t0), flush=True)
