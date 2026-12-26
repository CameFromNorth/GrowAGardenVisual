"""The notebook page. Page pixels: 1080 wide, 2960 high. View A (hook, end) starts at y 0, view B (the game) at y 1000.

draw(n) paints drawing n (a quarter beat) of the page at SS times the output size; frame(i) puts the camera and the lamp on it.
"""
import math
from functools import lru_cache

import cv2
import numpy as np
import skia

import hand
import pieces
import plan
from hand import INK, LEAD, circle, cut, grain, layout, line, paint, path_of, seed, stroke, wobble
from plan import CAPS, END, FLOOD, H, LAND, Q, START, W

PW, PH = 1080, 2960
TOP_B = 1000
CELL = 108
BX, BY = 108, 1548                      # board: three squares of the paper per chess square
PAPER = (244, 241, 233)
NV = 5


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def sq_xy(s):
    return BX + (s % 8) * CELL, BY + (7 - s // 8) * CELL


def fmt(c):
    return f"{c // 3600}:{c // 60 % 60:02d}:{c % 60:02d}"


# ---- camera (per frame) -----------------------------------------------------------------------------------------------------
CAM = [(-64, 540, 960, 1.0), (-60.5, 540, 960, 1.0), (-57, 540, 1960, 1.0), (62, 540, 1960, 1.03), (66, 540, 1960, 1.03), (80, 550, 1920, 1.06),
       (109, 550, 1920, 1.06), (112.6, 540, 1960, 1.0), (120.0, 540, 1960, 1.0), (122.6, 540, 960, 1.0), (140, 540, 960, 1.0)]


def camera(k):
    for a, b in zip(CAM, CAM[1:]):
        if k <= b[0]:
            u = (k - a[0]) / (b[0] - a[0])
            u = u if a[0] == -57 else ease(u)
            return tuple(a[i] + (b[i] - a[i]) * u for i in (1, 2, 3))
    return CAM[-1][1:]


# ---- cached pictures --------------------------------------------------------------------------------------------------------
def record(w, h, fn):
    r = skia.PictureRecorder()
    fn(r.beginRecording(skia.Rect.MakeLTRB(-80, -200, w + 80, h + 200)))
    return r.finishRecordingAsPicture()


@lru_cache(None)
def text_pic(text, size, v, col, w, mono, heavy, alpha=1.0):
    L, wd = layout(text, size, mono)

    def f(cv):
        if heavy:                                                  # gone over again and again
            for j in range(heavy):
                stroke(cv, L, col, w, alpha * 0.8, size * 0.016, seed(text, v, j), True, False, size * 0.5)
        else:
            stroke(cv, L, col, w, alpha, size * 0.011, seed(text, v), True, True, size * 0.7)
    return record(wd, size, f), wd


def text(cv, s, x, y, size, v=0, col=LEAD, w=None, mono=False, heavy=0, alpha=1.0, right=False, center=False):
    w = w or max(2.0, size * 0.088)
    p, wd = text_pic(s, size, v, col, w, mono, heavy, alpha)
    x = x - wd if right else x - wd / 2 if center else x
    cv.save()
    cv.translate(x, y)
    cv.drawPicture(p)
    cv.restore()
    return wd


def write(cv, s, x, y, size, frac, v, heavy=0):
    """Partly written line; returns the pencil point."""
    L, _ = layout(s, size)
    part, tip = cut(L, frac)
    cv.save()
    cv.translate(x, y)
    w = size * 0.088
    if heavy:
        for j in range(heavy):
            stroke(cv, part, LEAD, w * 0.5, 0.8, size * 0.016, seed(s, v, j), True, False, size * 0.5)
    else:
        stroke(cv, part, LEAD, w, 1, size * 0.011, seed(s, v), True, True, size * 0.7)
    cv.restore()
    return None if tip is None else (x + tip[0], y + tip[1])


SPR = 1.5


@lru_cache(None)
def piece_img(sym, v, ss):
    n = int(CELL * 1.3 * ss)
    s = skia.Surface(n, n)
    c = s.getCanvas()
    c.scale(ss, ss)
    c.translate(CELL * 0.15, CELL * 0.2)
    pieces.draw(c, sym, CELL, v, 1.0)
    return s.makeImageSnapshot()


LIN = skia.SamplingOptions(skia.FilterMode.kLinear)


def put_piece(cv, sym, x, y, v, ss, alpha=1.0, rot=0.0):
    im = piece_img(sym, v, ss)
    p = skia.Paint(AntiAlias=True)
    p.setAlphaf(alpha)
    cv.save()
    cv.translate(x + CELL / 2, y + CELL)
    if rot:
        cv.rotate(rot)
    cv.translate(-CELL * 0.65, -CELL * 1.2)
    cv.scale(1 / ss, 1 / ss)
    cv.drawImage(im, 0, 0, LIN, p)
    cv.restore()


@lru_cache(None)
def board_img(stage, v, ss, soft=False):
    """Hatching of the dark squares and the frame; stage 0..3 = how often it has been gone over."""
    m = 24
    n = int((8 * CELL + 2 * m) * ss)
    s = skia.Surface(n, n)
    cv = s.getCanvas()
    cv.scale(ss, ss)
    cv.translate(m, m)
    a = [0.50, 0.56, 0.62, 0.68][stage] * (0.72 if soft else 1)
    for q in range(64):
        f, r = q % 8, q // 8
        if (f + r) % 2:
            continue
        x, y = f * CELL, (7 - r) * CELL
        cv.save()
        cv.clipRect(skia.Rect.MakeXYWH(x - 1.5, y - 1.5, CELL + 3, CELL + 3), skia.ClipOp.kIntersect, True)
        cv.drawRect(skia.Rect.MakeXYWH(x, y, CELL, CELL), paint((70, 72, 82), 0, 0.05 if soft else 0.17 + 0.035 * stage, False, True))
        for j in range(-6, 13):
            o = j * 9.6
            stroke(cv, [line((x + o - 2, y + CELL + 2), (x + o + 48, y - 2), 30)], (74, 76, 86), 3.4, a, 1.5, seed(q, v, j), True, False)
        if stage >= 2 and not soft:
            for j in range(0, 12):
                stroke(cv, [line((x - 2, y + j * 10.4), (x + CELL + 2, y + j * 10.4 - 16), 40)], (74, 76, 86), 1.8, 0.16 * stage, 1.5, seed(q, v, j, "x"), True, False)
        cv.restore()
    for i in range(9):
        for d in (0, 1):
            A, B = ((i * CELL, -3), (i * CELL, 8 * CELL + 3)) if d else ((-3, i * CELL), (8 * CELL + 3, i * CELL))
            edge = i in (0, 8)
            for g in range((2 + stage) if edge else 1):
                stroke(cv, [line(A, B, 40)], LEAD, 3.4 if edge else 1.7, 0.9 if edge else 0.55, 1.2 + 0.9 * g, seed(i, d, v, g), True, False, 160)
    return s.makeImageSnapshot()


def board(cv, stage, v, ss, soft=False):
    cv.save()
    cv.translate(BX - 24, BY - 24)
    cv.scale(1 / ss, 1 / ss)
    cv.drawImage(board_img(stage, v, ss, soft), 0, 0, LIN)
    cv.restore()


# ---- clutter ----------------------------------------------------------------------------------------------------------------
def make_scribbles():
    r = np.random.default_rng(5)
    out = []

    def zig(x, y, w, h, ang, n):
        t = np.arange(n)
        p = np.stack([np.where(t % 2, w, 0) + r.normal(0, w * .08, n), h * t / n + r.normal(0, 2, n)], 1) - [w / 2, h / 2]
        c, s = math.cos(ang), math.sin(ang)
        p = p @ np.array([[c, s], [-s, c]]) + [x, y]
        return np.concatenate([line(a, b, 12)[:-1] for a, b in zip(p, p[1:])])

    def coil(x, y, w, rad, n, ang):
        t = np.linspace(0, n * 2 * math.pi, n * 18)
        q = rad * np.interp(t, np.linspace(0, t[-1], n * 2), r.uniform(.45, 1.45, n * 2))
        x_ = w * np.interp(t, np.linspace(0, t[-1], n + 1), np.sort(r.uniform(-.5, .5, n + 1)))
        p = np.stack([x_ + q * np.cos(t), q * np.sin(t) + 6 * np.sin(t * .4)], 1)
        c, s = math.cos(ang), math.sin(ang)
        return p @ np.array([[c, s], [-s, c]]) + [x, y]
    # (x, y) spots round the edge of view B: first the corners, then the sides, always outside the board and the captions
    right = [(1040, y) for y in range(1500, 2560, 118)]
    top = [(x, 1052) for x in range(60, 1080, 128)]
    low = [(x, 2900) for x in range(80, 1080, 150)] + [(1040, 2600), (1036, 2720), (30, 2560), (34, 2470)]
    upr = [(1046, 1140), (1052, 1260), (1050, 1380), (26, 1130), (22, 1410)]
    spots = [top[7], right[8], top[0], right[0], upr[0], right[4], top[6], low[7], right[2], top[1], upr[3], right[6], low[0], top[5], right[1], upr[1],
             low[8], right[7], top[2], low[3], right[3], top[4], upr[4], low[9], right[5], upr[2], top[3], low[5], low[1], low[10], low[2], low[4], low[6]]
    n = len(spots)
    for i, (x, y) in enumerate(spots):
        b = -40 + 100 * (i / (n - 1)) ** 0.72
        side = x > 1000 or x < 40
        for rep in range(2 if i % 3 else 1):
            if (i + rep) % 3 == 0:
                p = coil(x + (10 if x > 1000 else 0), y, 10 if side else 110, 26 if side else 30, 5, 1.57 if side else r.normal(0, .15))
                if side:
                    p = coil(x + (14 if x > 1000 else -6), y, 84, 24, 6, 1.57)
            else:
                p = zig(x + (12 if x > 1000 else 0), y, 62 if side else 120, 104 if side else 74, r.normal(-.35, .3), 15)
            out.append((round((b + rep * 22) * 4) / 4, p, 3.0 + 1.6 * rep + 1.2 * i / n, 0.55 + 0.35 * i / n, i * 10 + rep))
    return [s for s in out if s[0] <= 61]


SCRIB = make_scribbles()


@lru_cache(None)
def scrib_pic(j, v):
    b, p, w, a, sd = SCRIB[j]
    return record(PW, PH, lambda cv: stroke(cv, [p], LEAD, w, a, 2.0, seed("scr", sd, v), True, False))


@lru_cache(None)
def tally_pic(i, v):
    g, j = divmod(i, 5)
    x, y = 30, BY + 26 + g * 70
    p = line((x + j * 12, y), (x + j * 12 - 2, y + 46)) if j < 4 else line((x - 10, y + 38), (x + 50, y + 8))
    return record(PW, PH, lambda cv: stroke(cv, [p], LEAD, 3.6, 0.9, 1.4, seed("tal", i, v), True, False))


@lru_cache(None)
def smudge_pic(i, x, y):
    r = np.random.default_rng(i)

    def f(cv):
        p = paint((96, 96, 106), 19, 0.115, False)
        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 8.0))
        for j in range(5):
            yy = y + 28 + j * 14 + r.normal(0, 3)
            cv.drawPath(path_of(wobble(line((x + 16 + r.normal(0, 8), yy + 8), (x + 94 + r.normal(0, 8), yy - 8)), 3, i * 9 + j)), p)
    return record(PW, PH, f)


@lru_cache(None)
def crumbs_pic(i, x, y, n=7):
    r = np.random.default_rng(1000 + i)

    def f(cv):
        for j in range(n):
            a = r.uniform(0, 6.28)
            d = 26 + abs(r.normal(0, 34))
            q = np.array([x + 54 + d * math.cos(a), y + 62 + d * math.sin(a) * .9])
            l = r.uniform(3, 8)
            b = r.uniform(0, 3.14)
            c = np.array([[-l, 0], [0, r.uniform(-3, 3)], [l, 0]]) @ np.array([[math.cos(b), math.sin(b)], [-math.sin(b), math.cos(b)]]) + q
            cv.drawPath(path_of(c + [1.5, 2]), paint((60, 58, 60), 4.2, .28, False))
            cv.drawPath(path_of(c), paint((150, 146, 146), 3.6, 1, False))
    return record(PW, PH, f)


@lru_cache(None)
def coffee():
    r = np.random.default_rng(3)

    def f(cv):
        cx, cy = 880, 2668
        p = paint((128, 112, 96), 9, 0.20, False)
        p.setBlendMode(skia.BlendMode.kMultiply)
        for j in range(9):
            a0, t = r.uniform(0, 6.28), r.uniform(.35, .95)
            p.setStrokeWidth(float(r.uniform(3, 13)))
            cv.drawPath(path_of(circle(cx, cy, 132 + r.normal(0, 2.5), t, a0)), p)
        p.setStrokeWidth(24.0)
        p.setAlphaf(.10)
        cv.drawPath(path_of(circle(cx, cy, 120, 1.0)), p)
        for j in range(6):
            a = r.uniform(0, 6.28)
            cv.drawCircle(cx + 175 * math.cos(a), cy + 165 * math.sin(a), float(r.uniform(2, 6)), paint((128, 112, 96), 0, .3, False, True))
    return record(PW, PH, f)


def pencil(cv, tip, ang, v):
    """A drawn pencil with its point at `tip`; ang = direction of the body in degrees."""
    cv.save()
    cv.translate(*tip)
    cv.rotate(ang)
    cv.scale(1.3, 1.3)
    L, w = 760, 25
    sh = paint((30, 28, 36), 0, .22, False, True)
    sh.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 12))
    cv.drawPath(path_of(np.array([[14, 10], [90, -w + 34], [L, -w + 48], [L, w + 48], [90, w + 34]]), True), sh)
    body = np.array([[86, -w], [L, -w], [L, w], [86, w]], float)
    cone = np.array([[0, 0], [86, -w], [92, -w * .33], [84, 0], [92, w * .33], [86, w]], float)
    cv.drawPath(path_of(body, True), paint((250, 248, 243), 0, 1, False, True))
    cv.drawPath(path_of(np.array([[86, w * .33], [L, w * .33], [L, w], [86, w]]), True), paint((120, 122, 134), 0, .55, False, True))
    cv.drawPath(path_of(np.array([[86, -w], [L, -w], [L, -w * .4], [86, -w * .4]]), True), paint((190, 190, 196), 0, .5, False, True))
    cv.drawPath(path_of(cone, True), paint((250, 248, 243), 0, 1, False, True))
    cv.drawPath(path_of(np.array([[0, 0], [30, -w * .35], [30, w * .35]]), True), paint(INK, 0, 1, False, True))
    e = lambda p, a=1.2, s=0: stroke(cv, [p], INK, 4, 1, a, seed("pen", v, s), False, False)
    for s, y in enumerate((-w, w)):
        e(line((86, y), (L, y)), 1.2, s)
        e(line((0, 0), (86, y)), .6, s + 2)
    for s, y in enumerate((-w * .36, w * .33)):
        stroke(cv, [line((92, y), (L, y))], INK, 2, .8, 1.2, seed("pen", v, s, "i"), False, False)
    stroke(cv, [np.array([[86, -w], [94, -w * .6], [84, 0], [94, w * .6], [86, w]])], INK, 2.4, .9, .8, seed("pen", v, "c"), False, False)
    cv.restore()


# ---- watercolour --------------------------------------------------------------------------------------------------------------
PAL = [(255, 208, 60), (248, 116, 84), (238, 104, 158), (72, 190, 196), (86, 134, 228), (138, 202, 104), (255, 160, 62), (150, 116, 214)]


@lru_cache(None)
def flood_static():
    r = np.random.default_rng(21)
    h, w = PH // 2, PW // 2
    n = lambda s: hand._norm(cv2.GaussianBlur(r.random((h, w)).astype(np.float32), (0, 0), s))
    big, mid, fine = n(34), n(9), n(1.1)
    blobs, cx, cy, last = [], 540, BY + 4 * CELL, -1
    for j, y in enumerate(range(60, PH, 260)):
        for x in range(60 + 120 * (j % 2), PW + 60, 300):
            X, Y = x + r.normal(0, 40), y + r.normal(0, 40)
            c = int(r.integers(0, len(PAL)))
            while c == last:
                c = int(r.integers(0, len(PAL)))
            last = c
            d = math.hypot(X - cx, Y - cy)
            blobs.append((X / 2, Y / 2, r.uniform(140, 200), PAL[c], FLOOD - .45 + d / 480, r.uniform(.75, .95)))
    blobs.sort(key=lambda b: b[4])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return big, mid, fine, blobs, xx, yy


def flood(k, y0, y1):
    """Colour transmission (float32, y0..y1 of the page at half size)."""
    big, mid, fine, blobs, xx, yy = flood_static()
    a, b = y0 // 2, (y1 + 1) // 2
    t = np.ones((b - a, PW // 2, 3), np.float32)
    s = np.s_[a:b]
    warp = 1 + .16 * big[s] + .05 * mid[s]
    for (x, y, R, c, k0, st) in blobs:
        if k <= k0:
            continue
        rad = R * 1.25 * (1 - math.exp(-(k - k0 + .3) / 1.35)) + 6
        if y + rad * 1.9 < a or y - rad * 1.9 > b:
            continue
        d = np.sqrt((xx[s] - x) ** 2 + (yy[s] - y) ** 2) * warp
        m = np.clip((rad - d) / 6, 0, 1)
        edge = np.exp(-((rad - d) / 5) ** 2) * .30
        D = np.clip(st * (.44 + .20 * np.clip(d / rad, 0, 1)) + edge + .045 * fine[s] + .06 * mid[s] + .05 * big[s], .05, 1)[..., None]
        m = (m * .86)[..., None]
        t = t * (1 - m) + (1 - D * (1 - np.array(c, np.float32) / 255)) * m
    # thin paint: patches of bare paper stay, more of them on the board; the dark squares take the same colour twice (no grey)
    cov = .34 + .66 * np.clip((big[s] * .8 + .55 * mid[s] + 1.05) / .7, 0, 1)
    yb, ye = max(0, BY // 2 - a), max(0, (BY + 8 * CELL) // 2 - a)
    cov[yb:ye, BX // 2:(BX + 8 * CELL) // 2] *= .80
    t = 1 - (1 - t) * cov[..., None]
    u = min(1.0, max(0.0, (k - FLOOD - .3) / 2.5))
    if u > 0:
        for q in range(64):
            if (q % 8 + q // 8) % 2 == 0:
                X, Y = sq_xy(q)
                p0, p1 = max(0, Y // 2 - a), max(0, (Y + CELL) // 2 - a)
                if p1 > p0:
                    t[p0:p1, X // 2:(X + CELL) // 2] **= 1 + 1.25 * u
    return t


# ---- the page -------------------------------------------------------------------------------------------------------------------
class Page:
    def __init__(self, ss=1.5):
        self.ss = ss
        self.g, _ = plan.game()
        self.base = self.make_paper()
        self.cache = {}
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.hypot((xx - 430) / 1.0, (yy - 860) / 1.55) / 1000
        op = .34 + .70 * np.exp(-(np.hypot((xx - 500) / 760, (yy - 900) / 1010)) ** 3.2)
        dk = .20 + .80 * np.exp(-(np.hypot((xx - 545) / 665, (yy - 910) / 800)) ** 2.6)
        tint = np.array([1.0, .965, .885], np.float32)
        br = .74 + .32 * np.exp(-(np.hypot((xx - 520) / 800, (yy - 860) / 1080)) ** 2.6)
        self.l_bright = np.clip(br, 0, 1)[..., None] * np.array([1.0, .985, .95], np.float32)
        self.l_open, self.l_dark = np.clip(op, 0, 1)[..., None] * tint, np.clip(dk, 0, 1)[..., None] * tint * .97

    def make_paper(self):
        s = self.ss
        h, w = int(PH * s), int(PW * s)
        r = np.random.default_rng(2)
        n = cv2.GaussianBlur(r.random((h, w)).astype(np.float32), (0, 0), .8 * s)
        n2 = cv2.GaussianBlur(cv2.resize(r.random((h // 16, w // 16)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 9)
        a = np.array(PAPER, np.float32) + (hand._norm(n) * 1.7 + hand._norm(n2) * 1.5)[..., None]
        g = np.zeros((h, w), np.float32)
        lw = max(1, round(1.1 * s))
        for i in range(0, PW + 1, 36):
            x = int(i * s)
            g[:, x:x + lw] = 1
        for i in range(0, PH + 1, 36):
            y = int(i * s)
            g[y:y + lw] = 1
        g *= .20 * (1 + .25 * hand._norm(n2))
        a = a * (1 - g[..., None]) + np.array((128, 138, 156), np.float32) * g[..., None]
        out = np.full((h, w, 4), 255, np.uint8)
        out[..., :3] = np.clip(a, 0, 255)
        return out

    # -- layers
    def header(self, cv, k, v):
        end = k >= 100
        text(cv, "Ding", 88, 392, 58, v % 3)
        text(cv, "Gukesh", 636, 392, 58, v % 3)
        S = 236
        text(cv, "6.5", 84, 690, S, v, w=13, heavy=5)
        text(cv, "–", 474, 690, 200, v, w=12, heavy=4)
        if k < 123.25:
            text(cv, "6.5", 632, 690, S, v, w=13, heavy=5, alpha=1.0 if k < 122.75 else .35)
        if k >= 122.75:
            for i, y in enumerate((455, 520, 585)):
                p = smudge_pic(900 + i, 0, 0)
                cv.save()
                cv.translate(632, y)
                cv.scale(3.2, 1.2)
                cv.drawPicture(p)
                cv.restore()
        tip = None
        if k >= 123.5:
            f = (k - 123.25) / 1.75
            tip = write(cv, "7.5", 632, 690, S, f, v, heavy=5)
        if not end:
            f = (k + 64.4) / 3.9
            t = write(cv, "One game left.", 88, 886, 112, max(0.0, f), v)
            tip = t or tip
        else:
            text(cv, "Singapore, 12 Dec 2024", 88, 846, 66, v % 3)
            text(cv, "The youngest undisputed champion ever.", 88, 942, 42, v % 3, w=4.6)
            text(cv, "CamefromXegave", 88, 262, 42, v % 3, w=4.0, alpha=.9)
        return tip

    def strips(self, cv, cnt, k, v):
        g = self.g
        for side, y in ((1, 1532), (0, 2478)):
            done = [i for i in range(cnt) if i % 2 == side]
            clk = g[done[-1]]["clk"] if done else 7200
            nm = ("Ding", "Gukesh")[side]
            wd = text(cv, nm, BX + 4, y, 46, v % 3)
            if cnt % 2 == side and cnt < len(g):
                stroke(cv, [line((BX, y + 15), (BX + wd + 10, y + 12))], INK, 5, .9, 1.5, seed("ul", v), False)
            if done:
                text(cv, g[done[-1]]["san"], 430, y, 46, v % 3, col=INK, w=4.6)
            text(cv, fmt(clk), 962, y, 46, v % 3, mono=True, right=True, w=4.6)
            cx, cy, r = 668, y - 23, 27
            stroke(cv, [circle(cx, cy, r)], LEAD, 3.4, 1, 1.0, seed("clk", side, v), True, False)
            fr = min(1.0, clk / 7200)
            ph = path_of(np.r_[[[cx, cy]], np.stack([cx + (r - 3) * np.sin(np.linspace(0, fr * 6.283, 30)), cy - (r - 3) * np.cos(np.linspace(0, fr * 6.283, 30))], 1)], True)
            cv.save()
            cv.clipPath(ph, skia.ClipOp.kIntersect, True)
            for j in range(-3, 9):
                stroke(cv, [line((cx - 40 + j * 7, cy + 30), (cx - 14 + j * 7, cy - 30))], LEAD, 4, .9, 1, seed("h", side, v, j), True, False)
            cv.restore()

    def sheet(self, cv, cnt):
        for i in range(cnt):
            m = i // 2
            c, r = divmod(m, 12)
            x, y = 64 + c * 194, 2554 + r * 31
            if i % 2 == 0:
                text(cv, f"{m + 1}.", x + 26, y, 17, 0, w=1.9, right=True, alpha=.9)
                text(cv, self.g[i]["san"], x + 34, y, 19, 0, col=INK, w=2.1)
            else:
                text(cv, self.g[i]["san"], x + 112, y, 19, 0, col=INK, w=2.1)
        if cnt == len(self.g) and True:
            c, r = divmod(58, 12)
            text(cv, "0-1", 64 + c * 194 + 34, 2554 + r * 31 + 6, 26, 0, col=INK, w=3)

    def clutter(self, cv, k, v):
        soft = k >= FLOOD
        if soft:
            cv.saveLayerAlpha(None, 120)
        for j, (b, p, w, a, sd) in enumerate(SCRIB):
            if k < b:
                break_ = True
                continue
            f = (k - b + .25) / 1.25
            if f >= 1:
                cv.drawPicture(scrib_pic(j, v % 3))
            else:
                q, _ = cut([p], f)
                stroke(cv, q, LEAD, w, a, 2.0, seed("scr", sd, v % 3), True, False)
        if soft:
            cv.restore()

    def moving(self, k, cnt):
        """(ply, progress 0..1) of the piece under way."""
        if cnt >= len(LAND):
            return None
        gap = LAND[cnt] - (LAND[cnt - 1] if cnt else -99)
        st = 2 if gap <= 1 else 3 if gap <= 1.5 else 4 if gap < 3 else 6
        left = round((LAND[cnt] - k) * Q)
        if left > st:
            return None
        pr = {2: [0, .80, .34], 3: [0, .87, .55, .2], 4: [0, .92, .7, .4, .13], 6: [0, .95, .82, .62, .4, .2, .07]}[st][left]
        return cnt, pr

    def position(self, cv, k, cnt, v):
        ss = self.ss
        g = self.g
        mv = self.moving(k, cnt)
        # board, first sketched square by square
        soft = k >= FLOOD + 1
        stage = 0 if k < -8 else 1 if k < 24 else 2 if k < 48 else 3
        if soft:
            stage = 1
        if k < -58:
            u = (k + 61.25) / 3.0
            cv.save()
            pb = skia.PathBuilder() if hasattr(skia, "PathBuilder") else skia.Path()
            for i in range(64):
                f, r = i % 8, i // 8
                if (r * 8 + f) / 64 < u * 1.05:
                    pb.addRect(skia.Rect.MakeXYWH(BX + f * CELL - 12, BY + r * CELL - 12, CELL + 14, CELL + 14))
            cv.clipPath(pb.detach() if hasattr(pb, "detach") else pb)
            board(cv, 0, v, ss)
            cv.restore()
        else:
            board(cv, stage, v, ss, soft)
        # traces of what was rubbed out
        caps = [(i, g[i]["cap"]) for i in range(cnt) if g[i]["cap"] is not None]
        fade = int(255 * (1 - .62 * ease((k - FLOOD) / 1.5)))
        if fade < 255:
            cv.saveLayerAlpha(None, fade)
        for n_, (i, s) in enumerate(caps):
            x, y = sq_xy(s)
            if sum(1 for _, z in caps[n_ + 1:] if z == s) < 2:           # at most two smears on a square
                cv.drawPicture(smudge_pic(i, x, y))
                if len(caps) - n_ <= 2:
                    cv.drawPicture(smudge_pic(i + 300, x, y))
            cv.drawPicture(crumbs_pic(i, x, y))
        if fade < 255:
            cv.restore()
        # the last move, drawn in ballpoint
        for back in (2, 1, 0):
            i = cnt - back
            if i < 0 or i >= len(g) or (back == 0 and not mv) or k >= FLOOD + 1:
                continue
            pr = mv[1] if back == 0 else 1.0
            al = {0: 1, 1: .45 if mv else 1, 2: .0 if mv else .22}[back]
            if al == 0:
                continue
            a, b = [np.array(sq_xy(s)) + CELL / 2 for s in (g[i]["a"], g[i]["b"])]
            L = [line(a, a + (b - a) * pr)]
            stroke(cv, L, PAPER, 12, .75 * al, 1.0, seed("mv", i, v), False, False)
            stroke(cv, L, INK, 5.2, .92 * al, 1.4, seed("mv", i, v), False, True)
            stroke(cv, [circle(*a, 13)], INK, 4, .92 * al, 1.2, seed("mo", i, v), False, False)
            if back == 1 and k < FLOOD:
                x, y = sq_xy(g[i]["b"])
                box = np.concatenate([line((x + 5, y + 6), (x + 103, y + 4))[:-1], line((x + 103, y + 4), (x + 104, y + 103))[:-1],
                                      line((x + 104, y + 103), (x + 4, y + 104))[:-1], line((x + 4, y + 104), (x + 6, y))])
                stroke(cv, [box], PAPER, 9, .7 * al, 1, seed("bx", i, v), False, False)
                stroke(cv, [box], INK, 4.6, .95 * al, 1.4, seed("bx", i, v), False, True)
        if k >= FLOOD:                                                      # rays round the champion's king
            c = np.array(sq_xy(36)) + [CELL / 2, CELL * .55]
            for j in range(16):
                a = j * math.pi / 8 + .1
                u_ = np.array([math.cos(a), math.sin(a)])
                l = 26 + 12 * (j % 2)
                f = ease((k - FLOOD) / 1.0)
                stroke(cv, [np.array([c + u_ * 72, c + u_ * (72 + l * f + 1)])], (222, 120, 20), 8, 1, 1.5, seed("ray", j, v), False, False)
        # pieces
        pos = dict(g[cnt]["before"] if cnt < len(g) else g[-1]["after"])
        files = 99 if k >= -57.25 else (k + 59.25) / 2.0 * 8
        skip = {}
        if mv:
            m, pr = g[mv[0]], mv[1]
            skip[m["a"]] = 1
            if m["rook"]:
                skip[m["rook"][0]] = 1
        for s in sorted(pos, key=lambda s: -(s // 8)):
            if s in skip or s % 8 > files:
                continue
            x, y = sq_xy(s)
            al = 1.0
            if mv and m["cap"] == s and pr > .3:
                al = .42 if pr > .7 else .7
            put_piece(cv, pos[s], x, y, (v + s) % NV, ss, al)
            if al < 1:
                for j in range(4):
                    yy = y + 24 + 22 * j
                    stroke(cv, [line((x + 8, yy + 10), (x + 100, yy - 8))], PAPER, 8, .8, 2, seed("er", s, v, j), True, False)
        if cnt and g[cnt - 1]["check"] and not mv:
            q = "K" if (cnt - 1) % 2 else "k"
            s = next(s for s, p in pos.items() if p == q)
            c = np.array(sq_xy(s)) + CELL / 2
            for j in range(12):
                a = j * math.pi / 6 + .2
                u_ = np.array([math.cos(a), math.sin(a)])
                if not BY - 6 < (c + u_ * 80)[1] < BY + 8 * CELL + 6:          # keep off the names and clocks
                    continue
                stroke(cv, [np.array([c + u_ * 60, c + u_ * 80])], INK, 5.5, 1, 1.4, seed("ck", j, v), False, False)
        if mv:
            for (a, b, p) in [(m["a"], m["b"], m["piece"])] + ([(m["rook"][0], m["rook"][1], "Rr"[mv[0] % 2])] if m["rook"] else []):
                A, B = np.array(sq_xy(a)), np.array(sq_xy(b))
                q = A + (B - A) * pr
                put_piece(cv, p, q[0], q[1] - 12 * math.sin(math.pi * pr), v, ss, 1, 3.5 * math.sin(math.pi * pr) * (1 if B[0] > A[0] else -1))

    def captions(self, cv, k, v):
        tip = None
        for ci, (a, b, L, S) in enumerate(CAPS):
            if k >= b:
                if ci < len(CAPS) - 1 and b > -100:
                    cv.save()
                    cv.translate(0, 0)
                    p = paint((96, 96, 106), 46, .030, False)
                    p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 17))
                    r = np.random.default_rng(ci)
                    for j in range(5):
                        x_, y_, l_ = r.uniform(80, 560), r.uniform(1180, 1400), r.uniform(160, 380)
                        cv.drawPath(path_of(wobble(line((x_, y_ + l_ * .16), (x_ + l_, y_ - l_ * .16)), 12, ci * 7 + j)), p)
                    cv.restore()
                continue
            if k < a:
                continue
            tot = 1.5 if a < 84 else 3.0
            if a == FLOOD:
                tot = 5.0
            n = [len(s.replace(" ", "")) for s in L]
            f = (k - a + .25) / tot
            y = 1146 + S[0]
            rub = b - k <= .5
            if a == FLOOD and k >= 116.5:                                   # highlighter
                u = min(1, (k - 116.25) / 1.0)
                yy = y + S[1] + 42 - S[1] * .34
                p = paint((255, 226, 40), 84, .85, False)
                p.setBlendMode(skia.BlendMode.kMultiply)
                p.setStrokeCap(skia.Paint.kButt_Cap)
                cv.drawPath(path_of(wobble(line((72, yy + 6), (72 + 900 * u, yy - 4)), 2.5, 4)), p)
            t0 = 0.0
            for i, s in enumerate(L):
                fr = min(1.0, max(0.0, (f - t0) * sum(n) / n[i]))
                t0 += n[i] / sum(n)
                if i:
                    y += S[i] + (46 if S[i] > 60 else 40)
                if fr >= 1:
                    text(cv, s, 84, y, S[i], v, alpha=1.0 if not rub else .35)
                elif fr > 0:
                    tip = write(cv, s, 84, y, S[i], fr, v)
            if rub:
                for j in range(5):
                    stroke(cv, [line((80, 1180 + j * 56), (900, 1150 + j * 56))], PAPER, 20, .8, 6, seed("rb", v, j), True, False)
        return tip

    def variant(self, n, k):
        if 81 <= k < 91:
            return 2
        if 63 <= k < 81:
            return (n // 4) % NV
        if 91 <= k < 108:
            return (n // 2) % NV
        return (n * 3 + n // 5) % NV

    def draw(self, n, y0, y1):
        """RGB raster of page rows y0..y1 (page px) at drawing n."""
        k = START + n / Q
        ss = self.ss
        v = self.variant(n, k)
        cnt = sum(1 for x in LAND if x <= k + 1e-6)
        a, b = int(round(y0 * ss)), int(round(y1 * ss))
        img = self.base[a:b].copy()
        if k >= FLOOD:
            t = flood(min(k, 124), y0, y1)
            t = cv2.resize(t, (img.shape[1], b - a), interpolation=cv2.INTER_LINEAR)
            img[..., :3] = np.clip(img[..., :3] * t, 0, 255)
        cv = skia.Canvas(img, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType) if False else None
        surf = skia.Surface.MakeRasterDirect(skia.ImageInfo.Make(img.shape[1], img.shape[0], skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType), img, img.strides[0])
        cv = surf.getCanvas()
        cv.translate(0, -a)
        cv.scale(ss, ss)
        tip = None
        if y0 < 1080:
            tip = self.header(cv, k, v)
        if y1 > 1960 and k >= -57.5:
            if k >= 16:
                cv.drawPicture(coffee())
            self.sheet(cv, cnt)
        if y1 > 1000 and k >= -58:
            self.clutter(cv, k, v)
            for i in range(cnt // 2):
                cv.drawPicture(tally_pic(i, v % 3))
        if y1 > BY and k >= -61.25:
            self.position(cv, k, cnt, v)
            if k >= -57.75:
                self.strips(cv, cnt, k, v)
        tb = self.captions(cv, k, v) if y1 > 1100 else None
        if tb:
            pencil(cv, tb, -62, v)
        elif tip:
            pencil(cv, tip, 48 if k < 0 else 40, v)
        surf.flushAndSubmit() if hasattr(surf, "flushAndSubmit") else None
        return img[..., :3]

    # -- frames
    def dark(self, k):
        if k < 63 or k > 116:
            return 0.0
        if k < 81:
            return .85 * ease((k - 63) / 14)
        if k < 104:
            return .85
        return .85 * (1 - ease((k - 106) / 6.5))

    def view(self, n, k):
        """Drawing n seen at beat k."""
        cx, cy, z = camera(k)
        key = n
        if key not in self.cache:
            ks = [START + n / Q - .3, START + n / Q + .1, START + (n + 1) / Q + .3]
            tops = [camera(x)[1] - 960 / camera(x)[2] for x in ks]
            bots = [camera(x)[1] + 960 / camera(x)[2] for x in ks]
            y0, y1 = max(0, int(min(tops)) - 2) // 2 * 2, min(PH, int(max(bots)) + 4)
            self.cache = {key: (self.draw(n, y0, y1), y0)}
        img, y0 = self.cache[key]
        s = self.ss
        M = np.array([[s / z, 0, (cx - 540 / z) * s], [0, s / z, (cy - 960 / z - y0) * s]], np.float32)
        out = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        d, u = round(self.dark(k), 2), round(ease((k - FLOOD + .25) / 1.1) * (1 - ease((k - 129) / 1.0)), 2)
        if getattr(self, "_ld", None) != (d, u):
            m = self.l_open * (1 - d) + self.l_dark * d
            self._ld, self._l = (d, u), np.clip((m * (1 - u) + self.l_bright * u) * 255, 0, 255).astype(np.uint8)
        return cv2.multiply(out, self._l, scale=1 / 255)

    def frame(self, i):
        n = min(plan.drawing(i), (END - START) * Q - 1)
        n = max(0, n)
        k = max(START, min(END, plan.k_of((i + .5) / plan.FPS)))
        if n < (130 - START) * Q:
            return self.view(n, k)
        # the page is turned back to a clean one
        j = n - (130 - START) * Q
        if not hasattr(self, "_first"):
            self._first = self.view(0, START)
        if j >= 7:
            return self._first
        if getattr(self, "_flip", (None,))[0] != j:
            self._flip = (j, turn(self.view(n, k), self._first, [.06, .17, .33, .52, .72, .88, .97][j]))
        return self._flip[1]


def turn(cur, nxt, p):
    """A page folding over from the right edge; p 0..1."""
    th = math.radians(-14 + 10 * p)
    ux, uy = math.cos(th), math.sin(th)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    s = (xx * ux + (yy - H) * uy) if uy > 0 else xx * ux + yy * uy
    s0, s1 = float(s.min()), float(s.max())
    F = s1 - (s1 - s0) * 1.02 * p
    lift = (s1 - F) * .62
    back = (s <= F) & (s > F - lift)
    out = np.where((s > F)[..., None], nxt, cur).astype(np.float32)
    sh = np.exp(-np.clip(s - F, 0, None) / 60) * .45 * (s > F)
    out *= (1 - sh)[..., None]
    sh = np.exp(-np.clip(F - lift - s, 0, None) / 70) * .38 * (s <= F - lift)
    out *= (1 - sh)[..., None]
    u = np.clip((F - s) / max(lift, 1), 0, 1)
    mx, my = xx + 2 * (F - s) * ux, yy + 2 * (F - s) * uy
    ghost = cv2.remap(cur, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    pap = np.array(PAPER, np.float32) * np.array([1, .965, .885], np.float32)
    shade = (.66 + .34 * np.clip(np.sin((.06 + .80 * u) * math.pi), 0, 1) ** .8)[..., None]
    leaf = (pap * .86 + ghost * .14) * shade
    return np.clip(np.where(back[..., None], leaf, out), 0, 255).astype(np.uint8)
