"""The film: skia draws every layer, sub-frames give the motion blur, a light finish (glow, grain, vignette) follows.

render.py --beats 5,16,19 [--sheet out.jpg] | --draft (half size) | full     [--workers 3] [--range 280,330]"""
import argparse
import math
import os
import subprocess
import sys
from functools import lru_cache

import chess
import cv2
import numpy as np
import skia

import plan as P
import scene as S
from plan import DUR, FPS, H, W, b_of, t_of

B = P.BUILD / "bake"
PX = 1.09                                               # size of the pieces, in squares per unit
FOOT = .80
F = 2600.0                                              # focal length in px
LIN = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
PLATE_PX, PLATE_M = 232, .95
clamp = lambda u: min(1.0, max(0.0, u))
smooth = lambda u: clamp(u) ** 2 * (3 - 2 * clamp(u))
out3 = lambda u: 1 - (1 - clamp(u)) ** 3
out5 = lambda u: 1 - (1 - clamp(u)) ** 5
in3 = lambda u: clamp(u) ** 3


def back(u, s=1.9):
    """ease out with overshoot"""
    u = clamp(u) - 1
    return 1 + (s + 1) * u ** 3 + s * u ** 2


def io(u, p=2.4):
    u = clamp(u)
    return u ** p / (u ** p + (1 - u) ** p)


def img(a, mip=True):
    a = np.ascontiguousarray(a)
    if a.shape[2] == 3:
        a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
    i = skia.Image.fromarray(a, colorType=skia.ColorType.kRGBA_8888_ColorType)
    i = i.makeRasterImage()
    return i.withDefaultMipmaps() if mip else i


def paint(alpha=1.0, add=False, col=None):
    p = skia.Paint(AntiAlias=True)
    if col is not None:
        p.setColor4f(skia.Color4f(col[0], col[1], col[2], alpha))
    else:
        p.setAlphaf(clamp(alpha))
    if add:
        p.setBlendMode(skia.BlendMode.kPlus)
    return p


def glow_sprite(n=128, pw=2.2, core=0.0):
    y, x = np.mgrid[:n, :n] - (n - 1) / 2
    r = np.hypot(x, y) / (n / 2)
    g = np.clip(1 - r, 0, 1) ** pw
    if core:
        g = np.maximum(g, np.exp(-(r / core) ** 2))
    a = (np.clip(g, 0, 1) * 255).astype(np.uint8)
    return np.dstack([np.full_like(a, 255)] * 3 + [a])


# ---- everything loaded once per worker --------------------------------------------------------------------------------------
class Kit:
    def __init__(self):
        self.moves, self.final = P.game()
        self.t = [m["t"] for m in self.moves]
        self.bg = {f"{w}{i}": img(S.rd(f"bg_{w}{i}"), False) for w in "ab" for i in range(4)}
        self.plate = {}
        for w in "ab":
            a = S.rd(f"plate_{w}")
            if w == "b":
                v = a[..., :3].astype(np.float32) / 255
                a[..., :3] = np.clip(v ** 1.18 * np.array((.95, .945, .96)) * 255, 0, 255)
            v = cv2.GaussianBlur(a[..., 3].astype(np.float32) / 255, (0, 0), 2.6)      # round off the steps of the height field
            v = np.clip((v - .5) * 2.6 + .5, 0, 1)
            a[..., 3] = (np.minimum(v, cv2.dilate(a[..., 3], np.ones((3, 3))) / 255.) * 255).astype(np.uint8)
            self.plate[w] = img(a)
        self.sp, self.sh, self.hat = {}, {}, {}
        for k in KIND.values():
            fx, fy, U = np.load(B / f"foot_{k}.npy")
            for n in ("cold_w", "cold_b", "warm_w", "warm_b", "hat_w", "hat_b"):
                a = S.rd(f"{n}_{k}")
                if n in ("warm_b", "hat_b"):            # lacquer, not bronze: deep black, highlights stay
                    v = a[..., :3].astype(np.float32) / 255
                    g = v.mean(2, keepdims=True)
                    d = (v * .55 + g * .45) * (.42 + .75 * np.clip(g * 1.25, 0, 1))
                    if n == "hat_b":
                        m = (np.load(B / f"hatmask_b_{k}.npy") / 255.)[..., None]
                        d = d * (1 - m) + v * m
                    a[..., :3] = np.clip(d * 255, 0, 255)
                self.sp[n, k] = self.contour(a, n) + (fx + 16, fy + 16, U)
                if n == "cold_b":                       # close up a thinner line is enough
                    self.sp["near", k] = self.contour(a, n, 2.8, .66) + (fx + 16, fy + 16, U)
                if n[:3] == "hat":
                    m = np.load(B / f"hatmask_{n[-1]}_{k}.npy")
                    h = a.copy()
                    h[..., 3] = np.minimum(a[..., 3], m)
                    self.hat[n[-1], k] = (img(np.pad(h, ((16, 16), (16, 16), (0, 0)))),)
            for w, n in (("a", "cold_w"), ("b", "hat_w")):
                self.sh[w, k] = self.shadow(S.rd(f"{n}_{k}")[..., 3], fx, fy, U, -1 if w == "a" else 1)
        fx, fy, U = np.load(B / "foot_box.npy")
        self.boxfoot = (fx, fy, U)
        self.wrap = [img(S.rd(f"wrap_{i:02d}")) for i in range(16)]
        self.box = [img(S.rd(f"box_{i}")) for i in range(4)]
        self.lid = img(S.rd("lid"))
        self.star = [img(S.rd(f"star_{i:02d}")) for i in range(13)]
        self.bulb = [img(S.rd(f"bulb_{c}")) for c in ("red", "gold", "green", "blue")]
        self.ball = [img(S.rd(f"ball_{c}")) for c in ("red", "gold", "green", "blue")]
        self.panel = {n: img(S.rd(f"panel_{n}")) for n in ("front", "back")}
        self.title = {n: (img(S.rd(f"title_{n}"), False), *np.load(B / f"title_{n}.npy")) for n in "12"}
        self.glow = img(glow_sprite())
        self.flake = [img(glow_sprite(64, .9)), img(glow_sprite(64, 1.5)), img(glow_sprite(64, .75))]
        self.bokeh = img(self.disc(128, True))
        self.face = skia.Typeface.MakeFromFile(S.FONT)
        r = np.random.default_rng(77)
        n = 420                                         # snow: x, y, depth, phase, size
        self.snow = np.c_[r.uniform(0, 1, n), r.uniform(0, 1, n), np.sort(r.uniform(0, 1, n)), r.uniform(0, 6.28, n), r.uniform(.7, 1.35, n)]
        m = 46
        self.bok = np.c_[r.uniform(-.1, 1.1, m), r.uniform(-.05, 1.0, m), r.uniform(.5, 1.5, m), r.uniform(0, 6.28, m), r.integers(0, 4, m)]
        self.conf = [self.burst(5, 210, (0, -.35)), self.burst(6, 240, (0, -.55), (.55, 1.05))]

    @staticmethod
    def disc(n, rim=False):
        y, x = np.mgrid[:n, :n] - (n - 1) / 2
        r = np.hypot(x, y) / (n / 2)
        a = np.clip((.90 - r) * n / 9, 0, 1) * ((.62 + .38 * np.clip(r / .9, 0, 1) ** 6) if rim else (1 - .35 * r))
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
        return np.dstack([np.full_like(a, 255)] * 3 + [a])

    @staticmethod
    def contour(a, n, wide=None, strong=None):
        """a thin line round the piece, dark on white pieces, light on black ones"""
        a = cv2.copyMakeBorder(a, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
        a[:16, :, 3] = a[-16:, :, 3] = a[:, :16, 3] = a[:, -16:, 3] = 0
        w = n.endswith("w")
        cold = n[:4] == "cold"
        col = ((8, 24, 62) if cold else (40, 24, 14)) if w else ((172, 208, 248) if cold else (255, 226, 178))
        wd, st = (4.6, .80) if w else ((5.6, .92) if cold else (3.8, .66))
        wd, st = wide or wd, strong or st
        al = a[..., 3].astype(np.float32) / 255
        d = cv2.distanceTransform((al < .5).astype(np.uint8), cv2.DIST_L2, 5)
        o = np.clip((wd - d) / 1.6 + .5, 0, 1) * st
        c = a[..., :3].astype(np.float32)
        A = al + o * (1 - al)
        c = (c * al[..., None] + np.array(col, np.float32) * (o * (1 - al))[..., None]) / np.maximum(A, 1e-3)[..., None]
        return (img(np.dstack([np.clip(c, 0, 255), A * 255]).astype(np.uint8)),)

    @staticmethod
    def shadow(a, fx, fy, U, side):
        """silhouette laid on the board away from the lamp, softer with distance, plus the dark line under the foot"""
        k = .5
        a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        fx, fy, U = fx * k, fy * k, U * k
        m = int(.95 * U)
        a = cv2.copyMakeBorder(a, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
        fx, fy = fx + m, fy + m
        o = np.zeros_like(a)
        y = np.arange(a.shape[0], dtype=np.float32)[:, None]
        for n in range(5):
            z = (n + .5) / 5
            w = np.clip(1 - np.abs((fy - y) / U / 1.25 - z) * 5, 0, 1)
            # x' = x + side * .62 * height, y' = foot + .20 * height
            b = cv2.warpAffine(a * w, np.float32([[1, -side * .62, side * .62 * fy], [0, -.20, 1.20 * fy]]), (a.shape[1], a.shape[0]))
            o = np.maximum(o, cv2.GaussianBlur(b, (0, 0), (.020 + .11 * z) * U) * (1 - .50 * z))
        yy, xx = np.mgrid[:a.shape[0], :a.shape[1]].astype(np.float32)
        ft = np.exp(-np.maximum(0, np.hypot((xx - fx - side * .03 * U) / .37, (yy - fy - .03 * U) / .17) / U - .80) ** 2 * 24)
        v = (np.maximum(np.clip(o, 0, 1) * .62, ft * .78) * 255).astype(np.uint8)
        return img(np.dstack([np.zeros_like(v)] * 3 + [v])), fx, fy, U

    @staticmethod
    def burst(seed, n, up, life=(1.5, 2.6)):
        r = np.random.default_rng(seed)
        a, v = r.uniform(0, 2 * np.pi, n), 1900 * r.uniform(.12, 1, n) ** .8
        return np.c_[np.cos(a) * v * .72, np.sin(a) * v * .85 + up[1] * 1300, r.uniform(9, 21, n), r.uniform(.45, 1.1, n), r.uniform(0, 6.28, n), r.uniform(4, 15, n), r.uniform(0, 6.28, n), r.uniform(3, 9, n), r.integers(0, 6, n), r.uniform(*life, n)]


K = None


# ---- camera -------------------------------------------------------------------------------------------------------------------
def shake(t):
    s = 0.0, 0.0, 0.0
    for b, a in ((P.BASS, 1.0), (P.MATE, .85)):
        d = t - t_of(b)
        if 0 <= d < .7:
            e = a * math.exp(-d * 8.5)
            s = s[0] + 15 * e * math.sin(d * 47), s[1] + 24 * e * math.cos(d * 41), s[2] + .012 * e * math.sin(d * 37)
    return s


def pose(t):
    b = b_of(t)
    c = P.CAM
    if b <= c[0][0]:
        q = c[0][1:6]
    else:
        q = c[-1][1:6]
        for k0, k1 in zip(c, c[1:]):
            if b < k1[0]:
                u = (b - k0[0]) / (k1[0] - k0[0])
                e = dict(io=smooth, out=out3, q=lambda v: 1 - (1 - v) ** 2)[k1[6]](u) if k1[6] != "in" else u ** 2.2 * (1 - .0 * u)
                q = [a + (z - a) * e for a, z in zip(k0[1:6], k1[1:6])]
                q[2] = k0[3] * (k1[3] / k0[3]) ** e
                break
    w = 2 * math.pi * t / DUR
    calm = 1 - .75 * smooth((b - 17) / 2) * (1 - smooth((b - 21) / 2))
    roll = calm * (.030 * math.sin(3 * w) + .010 * math.sin(7 * w + 1) - .0056)
    tx, ty = calm * (.085 * math.sin(2 * w + .6) + .03 * math.sin(5 * w)), calm * (.095 * math.sin(3 * w + 2.0) + .03 * math.sin(6 * w + 1))
    sx, sy, sr = shake(t)
    return dict(fx=q[0], fy=q[1], s=q[2], px=q[3] + sx, py=q[4] + sy, roll=roll + sr, tx=tx, ty=ty)


class Cam:
    def __init__(self, t):
        q = pose(t)
        self.__dict__.update(q)
        cr, sr, cx, sx, cy, sy = (f(v) for v in (q["roll"], q["tx"], q["ty"]) for f in (math.cos, math.sin))
        self.R = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
        s = self.s
        A = np.array([[s, 0, -s * self.fx], [0, s, -s * self.fy], [0, 0, 1.0]])
        r = self.R
        self.M = np.array([[F, 0, self.px * 1.0], [0, F, self.py], [0, 0, 1]]) @ np.array([[r[0, 0], r[0, 1], 0], [r[1, 0], r[1, 1], 0], [r[2, 0], r[2, 1], F]]) @ A
        self.mat = skia.Matrix.MakeAll(*self.M.ravel().tolist())

    def pt(self, x, y):
        """board point -> screen x, y and px a square there"""
        v = self.M @ (x, y, 1)
        return v[0] / v[2], v[1] / v[2], self.s * F / v[2]


# ---- the game on the board ------------------------------------------------------------------------------------------------------
def cell(s):
    return 7 - chess.square_file(s), chess.square_rank(s)


def foot(s):
    x, y = cell(s)
    return x + .5, y + FOOT


def dur(i):
    return {16: 1.0, 33: .20}.get(i, .27)


def state(t):
    m, k = K.moves, 0
    while k < len(m) and K.t[k] <= t:
        k += 1
    pos = m[k - 1]["after"] if k else m[0]["before"]
    if k < len(m) and k != 16 and t > K.t[k] - dur(k):
        return pos, k, k, (t - (K.t[k] - dur(k))) / dur(k)
    return pos, k, None, 0.0


def knight17(t):
    """9.Nxd8: rises, hangs over the present, comes down on the bass -> x, y, height, tilt"""
    b = b_of(t)
    (xa, ya), (xb, yb) = foot(chess.F7), foot(chess.D8)
    u = smooth((b - P.RISE) / (P.HANG - P.RISE))
    x, y = xa + (xb - xa) * u, ya + (yb - ya) * u
    hold = 1 - smooth((b - 19.6) / .5)
    z = 1.62 * smooth((b - P.RISE) / 1.3) + .045 * math.sin((b - 17) * math.pi) * hold + .22 * smooth((b - 19.9) / .75)
    rot = -.10 * math.sin(math.pi * u) + .035 * math.sin((b - 17) * math.pi * .5) * hold - .10 * smooth((b - 20.0) / .6)
    if b > P.STRIKE:
        d = in3((b - P.STRIKE) / (P.BASS - P.STRIKE))
        z, rot = z * (1 - d), rot * (1 - d)
    return x, y, z, rot


def where(m, u):
    (xa, ya), (xb, yb) = foot(m["a"]), foot(m["b"])
    e = io(u, 2.3)
    far = math.hypot(xb - xa, yb - ya)
    j = .55 if m["piece"] in "nN" else .15 + .035 * far
    return xa + (xb - xa) * e, ya + (yb - ya) * e, 4 * e * (1 - e) * j, .10 * math.sin(2 * math.pi * e) * (1 if xb > xa else -1)


def spr(c, im, fx, fy, U, x, y, px, rot=0.0, alpha=1.0, sx=1.0, sy=1.0, p=None):
    c.save()
    c.translate(x, y)
    c.rotate(math.degrees(rot))
    c.scale(px / U * sx, px / U * sy)
    c.drawImage(im, -fx, -fy, LIN, p or paint(alpha))
    c.restore()


def blob(c, x, y, r, col, a, im=None):
    """additive light"""
    p = skia.Paint(BlendMode=skia.BlendMode.kPlus, ColorFilter=skia.ColorFilters.Blend(skia.Color4f(*col, 1).toColor(), skia.BlendMode.kSrcIn))
    p.setAlphaf(clamp(a))
    c.drawImageRect(im or K.glow, skia.Rect.MakeXYWH(x - r, y - r, 2 * r, 2 * r), skia.SamplingOptions(skia.FilterMode.kLinear), p)


LAMP = [(1, .16, .12), (1, .74, .26), (.22, 1, .36), (.30, .55, 1)]


def snow_time(t):
    """everything holds its breath before the bass: the snow stops too; whole loops over the film"""
    a, b = t_of(19.7), t_of(21)
    slow = lambda q: q - .93 * (min(max(q, a), b) - a)
    return slow(t) / slow(DUR) if 0 <= t <= DUR else (t % DUR) / DUR


def draw_snow(c, cam, t, lo, hi, w, gain=1.0):
    u = snow_time(t)
    s = K.snow
    for x0, y0, d, ph, q in s[(s[:, 2] >= lo) & (s[:, 2] < hi)]:
        n = round(1.5 + 5.5 * d ** 1.5)                 # loops through the picture: near flakes fall faster
        r = q * (2.4 + 3.2 * d + 26 * max(0, d - .90) ** 1.0 * 6 * (d > .9))
        px = .04 + .35 * d
        x = (x0 * 1300 + (540 - cam.fx * cam.s) * px * .5 + 26 * math.sin(ph + 2 * math.pi * 3 * u + 4 * y0) - 110 * d * n * u * 0) % 1300 - 110
        y = (y0 * 2140 + 2140 * n * u + (cam.py - cam.fy * cam.s) * px * .5) % 2140 - 110
        a = (.55 + .4 * d if d <= .9 else .30) * gain
        k = K.flake[0 if d < .6 else 1 if d < .9 else 2]
        p = paint(a)
        c.drawImageRect(k, skia.Rect.MakeXYWH(x - r, y - r, 2 * r, 2 * r), skia.SamplingOptions(skia.FilterMode.kLinear), p)


def background(c, cam, t, w):
    cx, cy, _ = cam.pt(4, 4)
    for i, k in enumerate((.05, .13, .26, .42)):
        z = 1 + (cam.s / 112 - 1) * k * .55
        c.save()
        c.translate(540 + (cx - 540) * k, 1150 + (cy - 1150) * k)
        c.rotate(math.degrees(cam.roll) * (.25 + .2 * i))
        c.scale(z, z)
        c.translate(-540, -1150)
        c.drawImage(K.bg[f"{w}{i}"], -S.OX, -S.OY, skia.SamplingOptions(skia.FilterMode.kLinear), None)
        c.restore()
        if i == 2 and w == "b":
            b = b_of(t)
            for x0, y0, r, ph, q in K.bok:
                q = int(q)
                a = .30 + .16 * math.sin(ph + b * math.pi / 2)
                x, y = x0 * 1080 + (cx - 540) * (.2 + .2 * r), y0 * 1920 + (cy - 1150) * (.2 + .2 * r) + 14 * math.sin(ph + t * .7)
                blob(c, x, y, 46 * r, (LAMP[q][0], LAMP[q][1] * .9, LAMP[q][2] * .8), a, K.bokeh)


def on_board(c, cam):
    c.save()
    c.concat(cam.mat)


def square_light(c, x, y, col, a, add=False, hot=None):
    r = skia.Rect.MakeXYWH(x, y, 1, 1)
    p = skia.Paint(AntiAlias=True)
    if hot:
        p.setShader(skia.GradientShader.MakeRadial((x + .5, y + .5), .78, [skia.Color4f(*hot, a).toColor(), skia.Color4f(*col, a * .82).toColor()]))
    else:
        p.setColor4f(skia.Color4f(*col, a))
    if add:
        p.setBlendMode(skia.BlendMode.kPlus)
    c.drawRect(r, p)


@lru_cache(None)
def frame_lamps():
    o, n, L = .50, 17, []
    for side in range(4):
        for i in range(n):
            v = -.35 + 8.7 * (i + .5) / n
            x, y, a = [(v, -o, 0), (8 + o, v, 90), (8 - v, 8 + o, 180), (-o, 8 - v, 270)][side]
            L.append((x, y, a + 16 * math.sin(i * 2.4 + side), (i + side * n) % 4))
    return L


def lamps(c, cam, t, on):
    """fairy lights round the frame; on(distance) = how far each lamp is lit"""
    L = frame_lamps()
    on_board(c, cam)
    q = skia.Path()
    for i, (x, y, a, _) in enumerate(L + L[:1]):
        if i == 0:
            q.moveTo(x, y)
        else:
            x0, y0 = L[i - 1][:2]
            m = .06 * (1 if i % 2 else -1)
            q.quadTo((x + x0) / 2 + m, (y + y0) / 2 + m, x, y)
    c.drawPath(q, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=.034, Color=0xFF0B2A18))
    c.restore()
    b = b_of(t)
    for i, (x, y, a, k) in enumerate(L):
        sx, sy, s = cam.pt(x, y)
        if not (-120 < sx < W + 120 and -120 < sy < H + 120):
            continue
        f = b - math.floor(b)
        e = (.42 + .58 * (math.exp(-f * 2.2) if (i + math.floor(b)) % 2 == 0 else .25 + .2 * f)) * on(x, y)
        spr(c, K.bulb[k], 80, 80, 133, sx, sy, s * .46, math.radians(a) + cam.roll)
        if e > .02:
            blob(c, sx, sy, s * .80, LAMP[k], .46 * e)
            blob(c, sx, sy, s * .22, (1, .95, .85), .55 * e)


@lru_cache(None)
def king_curve():
    """dense points on the king's way, and the arc length at which every landing lies"""
    q = [(x, y) for _, x, y in P.KPATH]
    pts, knots, L = [q[0]], [0.0], 0.0
    for i in range(1, len(q)):
        (x0, y0), (x1, y1) = q[i - 1], q[i]
        n = 40
        for j in range(1, n + 1):
            u = j / n
            sag = .10 * math.sin(math.pi * u) * (1 if i % 2 else -1)
            d = math.hypot(x1 - x0, y1 - y0)
            p = (x0 + (x1 - x0) * u - (y1 - y0) / d * sag, y0 + (y1 - y0) * u + (x1 - x0) / d * sag)
            L += math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1])
            pts.append(p)
            if j == n:
                knots.append(L)
    p = np.array(pts)
    return p, np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))], knots


def king_way(c, cam, t):
    pts, s, kn = king_curve()
    Lr = 0.0
    for i, (b, _, _) in enumerate(P.KPATH):
        if b is None:
            continue
        T = t_of(b)
        if t >= T:
            Lr = kn[i]
        elif t > T - .27:
            Lr = kn[i - 1] + (kn[i] - kn[i - 1]) * io((t - T + .27) / .27, 2.3)
    if Lr <= .01:
        return
    n = int(np.searchsorted(s, Lr))
    on_board(c, cam)
    q = skia.Path()
    q.moveTo(*pts[0])
    for p in pts[1:n + 1]:
        q.lineTo(*p)
    c.save()
    c.translate(.03, .05)
    c.drawPath(q, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=.07, Color=0x55000000, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, .03)))
    c.restore()
    c.drawPath(q, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=.034, StrokeCap=skia.Paint.kRound_Cap, Color=0xFF14351F))
    c.restore()
    b, d = b_of(t), .245
    for i in range(int(Lr / d) + 1):
        v = i * d + .02
        if v > Lr:
            break
        x, y = np.interp(v, s, pts[:, 0]), np.interp(v, s, pts[:, 1])
        sx, sy, z = cam.pt(x, y)
        pop = back((Lr - v) / .5)
        f = b - math.floor(b)
        e = .55 + .45 * (math.exp(-f * 2.5) if (i + math.floor(b)) % 2 == 0 else .3)
        r = z * .118 * pop
        c.drawCircle(sx + r * .35, sy + r * .45, r * 1.02, skia.Paint(AntiAlias=True, Color=0x60000000, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(.5, r * .3))))
        spr(c, K.ball[i % 4], 80, 85, 160, sx, sy, r * 2.5, .5 * math.sin(i * 1.7))
        blob(c, sx, sy, r * 3.8, LAMP[i % 4], .50 * e)
        blob(c, sx, sy, r * 1.1, (1, .95, .85), .45 * e)


def pieces(c, cam, t, w):
    b = b_of(t)
    pos, k, mk, u = state(t)
    items = []
    for s, p in pos.items():
        x, y = foot(s)
        if s == chess.D8 and p == "q" and P.WRAP[0] <= b < P.BASS:
            continue
        if s == chess.F7 and p == "N" and k == 16 and b > P.RISE:
            items.append([y, *knight17(t), p, s, 1.0])
            continue
        if mk is not None:
            m = K.moves[mk]
            if s == m["a"]:
                e = where(m, u)
                items.append([max(e[1], foot(m["a"])[1], foot(m["b"])[1]) + .02 if e[2] > .06 else e[1] + .01, *e, p, s, 1.0])
                continue
        items.append([y, x, y, 0.0, 0.0, p, s, 1.0])
    # just taken: tips over and fades
    for i in range(max(0, k - 2), k):
        m = K.moves[i]
        if m["cap"] and i != 16 and t - K.t[i] < .22:
            v = (t - K.t[i]) / .22
            x, y = foot(m["b"])
            d = 1 if x >= foot(m["a"])[0] else -1
            items.append([y - .02, x + .55 * d * out3(v), y - .10 * v, .25 * math.sin(math.pi * min(1, v * .8)), d * 1.4 * out3(v), m["before"][m["b"]], None, 1 - v ** 1.6])
    items.sort(key=lambda q: q[0])
    sh = K.sh
    for y0, x, y, z, rot, p, s, a in items:
        im, fx, fy, U = sh[w, KIND[p.lower()]]
        sx, sy, q = cam.pt(x + (-.25 if w == "a" else .25) * z, y + .12 * z)
        spr(c, im, fx, fy, U, sx, sy, q * PX * (1 + .10 * z), cam.roll, a * (1 - .45 * min(1, z)))
    last = [m for m in K.moves[:k]]
    for y0, x, y, z, rot, p, s, a in items:
        kind, col = KIND[p.lower()], "w" if p.isupper() else "b"
        sx, sy, q = cam.pt(x, y)
        up = z * q
        sx, sy = sx + math.sin(cam.roll) * up, sy - math.cos(cam.roll) * up
        q *= PX * (1 + .10 * z)
        # landing: a small squash
        kx = ky = 1.0
        if s is not None and last and last[-1]["b"] == s and z == 0:
            d = t - last[-1]["t"]
            e = math.exp(-d * 17) * math.cos(d * 38) * (.12 if k in (17, 34) else .055)
            kx, ky = 1 + e * .7, 1 - e
        r = cam.roll + rot
        if w == "a":
            e = smooth((cam.s - 138) / 62) if col == "b" else 0
            if e > 0:
                spr(c, *K.sp["near", kind], sx, sy, q, r, a, kx, ky)
            if e < 1:
                spr(c, *K.sp[f"cold_{col}", kind], sx, sy, q, r, a * (1 - e), kx, ky)
        else:
            th = t_of(P.BASS) + .05 + math.hypot(x - 4.5, y - 7.8) / 17.0
            v = (t - th) / .20
            if s == chess.C5 and kind == "pawn" and b >= P.MATE:
                spr(c, *K.sp[f"warm_{col}", kind], sx, sy, q, r, a, kx, ky)
                d = t - t_of(P.MATE)
                if d < .75:
                    fx, fy, U = K.sp[f"hat_{col}", kind][1:]
                    c.save()
                    c.translate(sx - 420 * d, sy - .72 * q - 1150 * d + 1500 * d * d)
                    c.rotate(-430 * d)
                    spr(c, K.hat[col, kind][0], fx, fy - .72 * U, U, 0, 0, q, 0, clamp((.75 - d) * 5))
                    c.restore()
            elif v >= 1:
                d = t - th - .20
                e = math.exp(-d * 15) * math.cos(d * 34) * .06 if d < .5 else 0
                spr(c, *K.sp[f"hat_{col}", kind], sx, sy, q, r, a, kx * (1 + e * .6), ky * (1 - e))
            else:
                spr(c, *K.sp[f"warm_{col}", kind], sx, sy, q, r, a, kx, ky)
                if v > 0:
                    h = (1 - in3(v)) * q * 1.1
                    fx, fy, U = K.sp[f"hat_{col}", kind][1:]
                    spr(c, K.hat[col, kind][0], fx, fy, U, sx + math.sin(cam.roll) * h, sy - h, q, r + .35 * (1 - v), clamp(v * 3), 1.0, 1.0)
        # the little pawn lights up
        if kind == "pawn" and s == chess.C7 and P.GLOW - .2 < b < P.MATE:
            g = smooth((b - P.GLOW) / .5) * (.75 + .25 * math.sin((b - P.GLOW) * math.pi * 2))
            im, fx, fy, U = K.sp[f"hat_{col}", kind]
            pp = skia.Paint(ColorFilter=skia.ColorFilters.Blend(skia.Color4f(1, .70, .18, 1).toColor(), skia.BlendMode.kSrcIn), BlendMode=skia.BlendMode.kPlus)
            pp.setAlphaf(.40 * g)
            spr(c, im, fx, fy, U, sx, sy, q, r, p=pp)
            blob(c, sx, sy - .45 * q, q * 1.5, (1, .66, .18), .60 * g)


def present(c, cam, t):
    b = b_of(t)
    if not P.WRAP[0] <= b < P.BASS:
        return
    fx, fy, U = K.boxfoot
    x, y, q = cam.pt(4.5, 7.80)
    q *= PX
    u = (b - P.WRAP[0]) / (P.WRAP[1] - P.WRAP[0])
    r = cam.roll
    c.save()
    c.translate(x, y)
    c.scale(1, .42)
    c.drawCircle(-.10 * q, .02 * q, .72 * q, skia.Paint(AntiAlias=True, Color4f=skia.Color4f(.01, .03, .09, .55 * smooth(u * 1.6)), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, .13 * q)))
    c.restore()
    if u < 1:
        v = u * 15
        i = min(14, int(v))
        spr(c, K.wrap[i], fx, fy, U, x, y, q, r)
        spr(c, K.wrap[i + 1], fx, fy, U, x, y, q, r, v - i)
        return
    # trembling on every half beat, still at beat 20, light under the lid just before the bass
    f = (b * 2) % 1
    amp = math.exp(-f * 3.2) * (1 - smooth((b - 19.6) / .3)) + 1.3 * smooth((b - 20.55) / .4)
    e = amp * math.sin(b_of(t) * 2 * math.pi * 6.5)
    hop = .05 * amp * abs(math.sin(f * math.pi * 1.6)) * (b < 20)
    v = clamp((b - 20.35) / .6)
    if b < 20:
        i = 1 if amp > .55 and b > 17.9 else 0
    else:
        i = int(clamp(v) * 3.2) if v > 0 else 0
    land = math.exp(-(u - 1) * 9) * .07 * math.cos((u - 1) * 26)
    if i:
        blob(c, x, y - .62 * q, q * (1.3 + .5 * v), (1, .68, .22), .35 * i / 1.5 * (.7 + .3 * abs(e)))
    spr(c, K.box[min(i, 3)], fx, fy, U, x + .02 * q * e, y - hop * q, q, r + .035 * e, 1, 1 + land - .02 * v, 1 - land + .03 * v)


GOLDS = [(1, .80, .30), (.98, .62, .16), (1, .90, .62), (.86, .07, .10), (.98, .96, .90), (.10, .55, .26)]


def confetti(c, x0, y0, d, q, z=1.0):
    if not 0 <= d < 2.7:
        return
    for vx, vy, sz, asp, a, w, fl, wf, col, life in q:
        if d > life:
            continue
        k = 2.7
        e = (1 - math.exp(-k * d)) / k
        x = x0 + z * (vx * e) + 16 * math.sin(a + d * 5) * min(1, d)
        y = y0 + z * (vy * e + 250 * (d - e) * 1.5)
        s = math.cos(fl + wf * d * 2)
        g = .62 + .55 * abs(s) ** 2
        r, gg, b = (min(1, v * g) for v in GOLDS[int(col)])
        c.save()
        c.translate(x, y)
        c.rotate(math.degrees(a + w * d * .5))
        c.scale(1, max(.10, abs(s)))
        sz *= 1.45
        c.drawRect(skia.Rect.MakeXYWH(-sz / 2, -sz * asp / 2, sz, sz * asp), skia.Paint(AntiAlias=True, Color4f=skia.Color4f(r, gg, b, clamp((life - d) * 3))))
        c.restore()


def rot3(a, b, g):
    ca, sa, cb, sb, cg, sg = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(g), math.sin(g)
    return np.array([[cg, -sg, 0], [sg, cg, 0], [0, 0, 1]]) @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]) @ np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])


FLY = [(-1250, -120, 900, 3.0, 5.2, -1.6), (1150, 60, 700, -4.0, -4.4, 1.9), (-420, 760, 1200, 5.0, 2.0, 2.4), (560, -900, 1000, -3.4, 4.8, -2.2)]


def explosion(c, cam, t):
    d = t - t_of(P.BASS)
    if not 0 <= d < 2.8:
        return
    x, y, q = cam.pt(4.5, 7.80)
    y -= .4 * q
    if d < .5:
        blob(c, x, y, 800 * out3(d / .25) + 620, (1, .80, .42), 1.0 * (1 - d / .5) ** 1.6)
        blob(c, x, y, 520, (1, .97, .88), (1 - d / .26) if d < .26 else 0)
    confetti(c, x, y, d, K.conf[0], 1.35)
    if d < .62:                                         # the four sides and the lid
        e = (1 - math.exp(-2.0 * d)) / 2.0 + .035
        h = .43 * 330
        for vx, vy, vz, wa, wb, wg in FLY:
            R = rot3(wa * d + .5, wb * d, wg * d)
            C = np.array([x + vx * e * 2.3, y + vy * e * 2.3 + 600 * d * d, 0])
            z0 = vz * e * 1.8
            v = np.array([[-h, -h * .82, 0], [h, -h * .82, 0], [h, h * .82, 0], [-h, h * .82, 0]]) @ R.T
            s = 1500 / (1500 - np.clip(v[:, 2] + z0, -900, 1150))
            pts = [skia.Point(float(C[0] + v[i, 0] * s[i]), float(C[1] + v[i, 1] * s[i])) for i in range(4)]
            n = R @ (0, 0, 1)
            im = K.panel["front" if n[2] > 0 else "back"]
            M = skia.Matrix()
            if not M.setPolyToPoly([skia.Point(0, 0), skia.Point(400, 0), skia.Point(400, 330), skia.Point(0, 330)], pts):
                continue
            c.save()
            c.concat(M)
            l = .55 + .55 * abs(n @ np.array([-.3, -.5, .81]))
            p = skia.Paint(AntiAlias=True, ColorFilter=skia.ColorFilters.Matrix([l, 0, 0, 0, 0, 0, l, 0, 0, 0, 0, 0, l, 0, 0, 0, 0, 0, 1, 0]))
            p.setAlphaf(clamp((.62 - d) * 6))
            c.drawImage(im, 0, 0, LIN, p)
            c.restore()
        fx, fy, U = K.boxfoot
        spr(c, K.lid, fx, fy - .62 * U, U, x + 760 * e, y - .3 * q - 5200 * e + 700 * d * d, 330 * (1 + 2.4 * e), 4.6 * e, clamp((.62 - d) * 6))


def ring(c, cam, t, b0, sq, col):
    d = t - t_of(b0)
    if not 0 <= d < .7:
        return
    u = out3(d / .7)
    x, y, q = cam.pt(*sq)
    for w, a in ((60, .16), (22, .35), (6, .9)):
        c.drawCircle(x, y, 60 + 900 * u, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=w * (1 - .5 * u), BlendMode=skia.BlendMode.kPlus, Color4f=skia.Color4f(*col, a * (1 - u) ** 1.2)))


def mate_things(c, cam, t):
    b = b_of(t)
    if b < P.MATE:
        return
    d = t - t_of(P.MATE)
    off = 1 - smooth((b - 44.3) / .7)
    for i, n in enumerate(P.CROSS):                     # flight squares
        u = (d - .14 - .045 * i) / .24
        if u <= 0 or off <= 0:
            continue
        x, y = cell(chess.parse_square(n))
        sx, sy, q = cam.pt(x + .5, y + (.36 if n == "c4" else .5))
        r = .20 * q * back(u)
        for wd, col, o in ((.125, skia.Color4f(.12, .02, .02, .45 * off), .05), (.150, skia.Color4f(1, .97, .92, off), 0), (.092, skia.Color4f(.86, .05, .09, off), 0)):
            p = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeCap=skia.Paint.kRound_Cap, StrokeWidth=wd * q, Color4f=col)
            c.save()
            c.translate(sx + o * q, sy + o * q)
            c.rotate(math.degrees(cam.roll) + 25 * (1 - clamp(u)))
            c.drawLine(-r, -r, r, r, p)
            c.drawLine(-r, r, r, -r, p)
            c.restore()


def star(c, cam, t):
    b = b_of(t)
    if b < P.MATE:
        return
    d = t - t_of(P.MATE)
    x, y, q = cam.pt(*foot(chess.C5))
    q *= PX
    u = back(d / .42, 2.2)
    z = .80 + .55 * (1 - out3(d / .30))                # it settles on the pawn's head like on top of a tree
    yy = y - z * q
    e = (.8 + .2 * math.sin(d * 5)) * clamp(d * 6)
    c.save()                                            # rays
    c.translate(x, yy)
    c.rotate(14 * d)
    for i in range(10):
        c.rotate(36)
        e = (.8 + .2 * math.sin(d * 5)) * clamp(d * 6) * clamp(1.3 - 2 * math.sin(math.radians(14 * d + 36 * (i + 1))))     # none across the pawn
        L = q * (.95 + .30 * (i % 2)) * clamp(d * 4)
        p = skia.Path()
        p.moveTo(0, -.05 * q)
        p.lineTo(L, 0)
        p.lineTo(0, .05 * q)
        p.close()
        c.drawPath(p, skia.Paint(AntiAlias=True, BlendMode=skia.BlendMode.kPlus, Shader=skia.GradientShader.MakeLinear([skia.Point(0, 0), skia.Point(L, 0)], [skia.Color4f(1, .75, .3, .30 * e).toColor(), skia.Color4f(1, .7, .2, 0).toColor()])))
    c.restore()
    e = (.8 + .2 * math.sin(d * 5)) * clamp(d * 6)
    blob(c, x, yy, q * 1.1, (1, .66, .20), .50 * e)
    a = 27 * math.sin(d * 1.7 + 2.6)
    i = clamp((a + 60) / 120) * 12
    j = min(11, int(i))
    s = .54 * u
    spr(c, K.star[j], 210, 210, 365, x, yy, q * s, cam.roll)
    spr(c, K.star[j + 1], 210, 210, 365, x, yy, q * s, cam.roll, i - j)


def world(c, t, w, cam):
    """one of the two worlds, whole picture"""
    b = b_of(t)
    background(c, cam, t, w)
    draw_snow(c, cam, t, 0, .45, w)
    # shadow of the board on the night behind it
    on_board(c, cam)
    c.drawRect(skia.Rect.MakeLTRB(-.5, -.35, 8.5, 8.75), skia.Paint(Color4f=skia.Color4f(0, .01, .04, .55), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, .30)))
    c.save()
    c.scale(1 / PLATE_PX, 1 / PLATE_PX)
    c.drawImage(K.plate[w], -PLATE_M * PLATE_PX, -PLATE_M * PLATE_PX, LIN, None)
    c.restore()
    pos, k, mk, u = state(t)
    if k:
        m = K.moves[k - 1]
        a = (1 - .8 * clamp(u * 1.6) if mk is not None else 1) * clamp((t - m["t"]) / .05)
        if k == 16:
            a *= 1 - smooth((b - 16.6) / .5)
        for s in (m["a"], m["b"]):
            square_light(c, *cell(s), (.55, .86, 1.0) if w == "a" else (1.0, .80, .26), (.34 if w == "a" else .42) * a)
        if m["king"] is not None:
            f = b - m["land"]
            g = a * (.80 + .20 * math.cos(min(f, 9) * 2 * math.pi)) if mk is None or m["i"] == 33 else 1 - smooth(u * 1.5)
            if m["i"] == 33:
                g = .85 + .15 * math.cos(f * 2 * math.pi)
            x, y = cell(m["king"])
            square_light(c, x, y, (.80, .02, .05), .90 * g, hot=(1.0, .22, .16))
    if w == "b" and P.GLOW - .1 < b < P.MATE + .1:
        g = smooth((b - P.GLOW) / .4)
        square_light(c, *cell(chess.C7), (1, .66, .10), .75 * g, hot=(1, .90, .45))
        square_light(c, *cell(chess.C5), (1, .66, .10), .30 * g * (.6 + .4 * math.sin(b * 2 * math.pi)))
    c.restore()
    if m_red(k, w):
        x, y = cell(K.moves[k - 1]["king"])
        sx, sy, q = cam.pt(x + .5, y + .5)
        blob(c, sx, sy, q * 1.25, (1, .10, .08), .40)
    if w == "b":
        t0 = t_of(P.BASS)
        lamps(c, cam, t, lambda x, y: clamp((t - t0 - math.hypot(x - 4.5, y - 7.8) / 16) / .08))
        king_way(c, cam, t)
        if P.GLOW < b < P.MATE + .25:                   # everything steps back for the little pawn
            dim(c, cam, .50 * smooth((b - P.GLOW) / .6) * (1 - smooth((b - 39.8) / .4)), (5.5, 5.4), 2.0)
    if w == "a" and 17 < b < 21.3:
        dim(c, cam, .52 * smooth((b - 17.2) / 2.4), (4.4, 7.0), 2.1)
    pieces(c, cam, t, w)
    if w == "a":
        present(c, cam, t)
        if P.RISE < b < P.BASS:                         # the knight hangs in front of the box
            x, y, z, rot = knight17(t)
            sx, sy, q = cam.pt(x, y)
            sx, sy = sx + math.sin(cam.roll) * z * q, sy - math.cos(cam.roll) * z * q
            spr(c, *K.sp["cold_w", "knight"], sx, sy, q * PX * (1 + .10 * z), cam.roll + rot)


def m_red(k, w):
    return k and K.moves[k - 1]["king"] is not None


def dim(c, cam, a, at, r):
    x, y, q = cam.pt(*at)
    c.drawRect(skia.Rect.MakeWH(W, H), skia.Paint(Shader=skia.GradientShader.MakeRadial((x, y), 1500, [skia.Color4f(0, .01, .05, 0).toColor(), skia.Color4f(0, .01, .05, 0).toColor(), skia.Color4f(0, .01, .05, a).toColor()], [0, r * q * .45 / 1500, r * q * 1.5 / 1500])))


# ---- words ------------------------------------------------------------------------------------------------------------------------
COL = dict(w=(1.0, .985, .95), g=(1.0, .79, .27), r=(1.0, .22, .20))


def scrim(c, a, y1=620):
    if a > .01:
        c.drawRect(skia.Rect.MakeWH(W, y1), skia.Paint(Shader=skia.GradientShader.MakeLinear([skia.Point(0, 0), skia.Point(0, y1)], [skia.Color4f(0, .015, .05, a).toColor(), skia.Color4f(0, .015, .05, a * .85).toColor(), skia.Color4f(0, .015, .05, 0).toColor()], [0, .55, 1])))


def words(c, t):
    b = b_of(t)
    for b0, b1, lines, size, y0, lead, dark in P.TEXT:
        if not b0 - .1 < b < b1:
            continue
        go = smooth((b - b1 + .45) / .45)
        scrim(c, dark * smooth((b - b0 + .1) / .5) * (1 - go), y0 + max(0, len(lines) - 1) * lead + 250)
        f = skia.Font(K.face, size)
        f.setSubpixel(True)
        f.setEdging(skia.Font.Edging.kAntiAlias)
        sp = f.measureText(" ") * 1.05
        for i, ln in enumerate(lines):
            wd = [f.measureText(w) for w, _, _ in ln]
            x = 540 - (sum(wd) + sp * (len(ln) - 1)) / 2
            y = y0 + i * lead
            for (s, bw, col), q in zip(ln, wd):
                u = (t - t_of(bw) + .03) / .22
                if u > 0:
                    z = .55 + .45 * back(u, 2.4)
                    a = clamp(u * 3) * (1 - go)
                    c.save()
                    c.translate(x + q / 2, y - size * .33 - 26 * go)
                    c.scale(z, z)
                    c.translate(-q / 2, size * .33)
                    p = skia.Paint(AntiAlias=True, Color4f=skia.Color4f(0, .01, .05, .62 * a), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 13))
                    c.drawString(s, 0, 9, f, p)
                    r = COL[col]
                    for h in range(7, 0, -2):           # a little body
                        c.drawString(s, 0, h, f, skia.Paint(AntiAlias=True, Color4f=skia.Color4f(r[0] * .42, r[1] * .36, r[2] * .40, a)))
                    c.drawString(s, 0, 0, f, skia.Paint(AntiAlias=True, Color4f=skia.Color4f(*r, a)))
                    c.restore()
                x += q + sp
    if P.TITLE - .1 < b < P.LOOP[1]:
        go = smooth((b - P.LOOP[0]) / .6)
        scrim(c, .42 * smooth((b - 45) / 1.0) * (1 - go), 760)
        for n, bw, y in (("1", 45, 304), ("2", 46, 470)):
            im, ox, oy, q = K.title[n]
            u = (t - t_of(bw) + .03) / .30
            if u > 0:
                z = .5 + .5 * back(u, 2.2)
                a = clamp(u * 3) * (1 - go)
                c.save()
                c.translate(540, y - 60)
                c.scale(z, z)
                p = skia.Paint(ColorFilter=skia.ColorFilters.Blend(skia.Color4f(0, .01, .05, 1).toColor(), skia.BlendMode.kSrcIn), ImageFilter=skia.ImageFilters.Blur(12, 12))
                p.setAlphaf(.55 * a)
                c.drawImage(im, -q / 2 - ox, 60 - oy + 12, LIN, p)
                c.drawImage(im, -q / 2 - ox, 60 - oy, LIN, paint(a))
                c.restore()
        a = smooth((b - 47) / .6) * (1 - go)
        for s, y, size, r in (("CamefromXegave", 541, 46, (1, .985, .95)), ("reinisch - traxler, 1890", 583, 33, (.80, .86, .92))):
            f = skia.Font(K.face, size)
            f.setSubpixel(True)
            x = 540 - f.measureText(s) / 2
            c.drawString(s, x, y + 3, f, skia.Paint(AntiAlias=True, Color4f=skia.Color4f(0, .01, .05, .8 * a), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 4)))
            c.drawString(s, x, y, f, skia.Paint(AntiAlias=True, Color4f=skia.Color4f(*r, a)))


# ---- one picture --------------------------------------------------------------------------------------------------------------------
class Stage:
    def __init__(self, scale):
        self.k = scale
        self.w, self.h = int(W * scale), int(H * scale)
        self.a = np.zeros((self.h, self.w, 4), np.uint8)
        self.s = skia.Surface(self.a)
        y, x = np.mgrid[:self.h, :self.w].astype(np.float32)
        d = np.hypot((x / self.w - .5) / .75, (y / self.h - .5) / .80)
        self.vig = (1 - .42 * np.clip(d - .42, 0, 1) ** 1.6)[..., None].astype(np.float32)
        r = np.random.default_rng(9)
        g = r.normal(0, 1, (self.h + 64, self.w + 64)).astype(np.float32)
        self.grain = (g * .6 + cv2.GaussianBlur(g, (0, 0), .9) * 1.4) * 2.1

    def sub(self, t):
        c = self.s.getCanvas()
        c.save()
        c.scale(self.k, self.k)
        d = t - t_of(P.BASS)
        cam = Cam(t)
        R = 0
        if t < t_of(P.BASS):
            world(c, t, "a", cam)
        elif d < .60:
            x, y, _ = cam.pt(4.5, 7.5)
            R = 40 + 2300 * (d / .60) ** 1.25
            if d < .55:
                world(c, t, "a", cam)
            c.saveLayer(None, None)
            world(c, t, "b", cam)
            p = skia.Paint(BlendMode=skia.BlendMode.kDstIn, Shader=skia.GradientShader.MakeRadial((x, y), R, [0xFFFFFFFF, 0xFFFFFFFF, 0x00FFFFFF], [0, max(0, 1 - 70 / R), 1]))
            c.drawPaint(p)
            c.restore()
            for w, a in ((150, .20), (60, .35), (14, .9)):  # the ring of light that turns the world
                c.drawCircle(x, y, R - 30, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=w, BlendMode=skia.BlendMode.kPlus, Color4f=skia.Color4f(1, .80, .42, a * (1 - d / .60) ** .5), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, w * .3)))
        else:
            world(c, t, "b", cam)
        explosion(c, cam, t)
        if t > t_of(P.MATE):
            star(c, cam, t)
            x, y, q = cam.pt(5.5, 4.4)
            d = t - t_of(P.MATE)
            if d < .4:
                blob(c, x, y, 260 + 900 * out3(d / .3), (1, .78, .36), .80 * (1 - d / .4) ** 2)
            ring(c, cam, t, P.MATE, (5.5, 4.5), (1, .82, .42))
            mate_things(c, cam, t)
            confetti(c, x, y - .6 * q, d, K.conf[1], 1.25)
        draw_snow(c, cam, t, .45, 1.01, "a", .85)
        words(c, t)
        c.restore()
        self.s.flushAndSubmit()
        return self.a[..., :3]

    def speed(self, t):
        """largest movement of anything important during the shutter, in px"""
        h = .5 / FPS
        A, C = Cam(t), Cam(t + h)
        pts = [(4, 4), (0, 0), (8, 0), (0, 8), (8, 8)]
        v = 0.0
        for p in pts:
            a, b = A.pt(*p), C.pt(*p)
            if -300 < a[0] < W + 300 and -300 < a[1] < H + 300 or p == (4, 4):
                v = max(v, math.hypot(a[0] - b[0], a[1] - b[1]))
        for u in (t, t + h):
            _, k, mk, e = state(u)
            if mk is not None:
                p, q = where(K.moves[mk], e), where(K.moves[mk], clamp(e + h / dur(mk)))
                v = max(v, A.s * math.hypot(p[0] - q[0], p[1] - q[1] + q[2] - p[2]))
        b = b_of(t)
        if P.STRIKE < b < P.BASS:
            p, q = knight17(t), knight17(t + h)
            v = max(v, A.s * abs(p[2] - q[2]))
        for b0 in (P.BASS, P.MATE):
            d = t - t_of(b0)
            if -h <= d < .55:
                v = max(v, 30 * math.exp(-max(0, d) * 4))
        return v

    def frame(self, i, blur=True):
        t = i / FPS
        n = 1
        if blur:
            n = int(min(22, max(1, math.ceil(self.speed(t) * self.k / 2.6))))
        h = .5 / FPS
        if n == 1:
            x = self.sub(t).astype(np.float32)
        else:
            x = np.zeros((self.h, self.w, 3), np.float32)
            for j in range(n):
                cv2.accumulate(self.sub(t + h * j / n), x)
            x /= n
        b = b_of(t)
        if b > P.LOOP[0]:                               # back to the first night
            e = smooth((b - P.LOOP[0]) / (P.LOOP[1] - P.LOOP[0]))
            c = self.s.getCanvas()
            c.save()
            c.scale(self.k, self.k)
            q = Cam(t - DUR)
            world(c, t - DUR, "a", q)
            draw_snow(c, q, t, .45, 1.01, "a", .85)
            c.restore()
            self.s.flushAndSubmit()
            x = x * (1 - e) + self.a[..., :3].astype(np.float32) * e
        return self.finish(x, i, b)

    def finish(self, x, i, b):
        q = cv2.resize(x, (self.w // 4, self.h // 4), interpolation=cv2.INTER_AREA)
        l = q.max(2, keepdims=True)
        q = q * np.clip((l - 186) / 66, 0, 1)
        g = cv2.GaussianBlur(q, (0, 0), 14 * self.k) * .34 + cv2.GaussianBlur(q, (0, 0), 42 * self.k) * .26
        g = cv2.resize(g, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        x = x + g * (1 - x / 262)
        v = self.vig
        hush = smooth((b - 19.4) / .8) * (b < 21)
        if hush:
            v = v * (1 - .16 * hush)
        x = x * v
        r = np.random.default_rng(i)
        a, c = r.integers(0, 64, 2)
        s = self.grain[a:a + self.h, c:c + self.w]
        lum = x[..., 1:2] / 255
        x = x + (s * (1 if i % 2 else -1))[..., None] * (1.0 - .45 * lum)
        return np.clip(x + .5, 0, 255).astype(np.uint8)


ST = None


def init(scale):
    global K, ST
    cv2.setNumThreads(1)
    K = Kit()
    ST = Stage(scale)


def job(i):
    return ST.frame(i).tobytes()


def film(path, scale, workers, crf, preset, rng=None):
    import multiprocessing as mp
    w, h = int(W * scale), int(H * scale)
    fr = range(*(rng or (0, P.NF)))
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264",
                           "-crf", str(crf), "-preset", preset, "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    import time
    t0 = time.time()
    with mp.get_context("fork").Pool(workers, init, (scale,)) as p:
        for n, d in enumerate(p.imap(job, fr, chunksize=4)):
            ff.stdin.write(d)
            if n % 60 == 59:
                print(n + 1, "of", len(fr), "%.2f s a frame" % ((time.time() - t0) / (n + 1)), flush=True)
    ff.stdin.close()
    assert ff.wait() == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?")
    ap.add_argument("--beats")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--sheet")
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--range")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.beats:
        import time
        init(a.scale)
        r = []
        for b in a.beats.split(","):
            t0 = time.time()
            f = ST.frame(int(math.floor(t_of(float(b)) * FPS + .5)))
            print(b, "%.2f s" % (time.time() - t0), flush=True)
            r.append(f)
            if not a.sheet:
                cv2.imwrite(str(P.BUILD / f"still_{float(b):05.1f}.png"), f[..., ::-1])
        if a.sheet:
            while len(r) % a.cols:
                r.append(np.zeros_like(r[0]))
            cv2.imwrite(a.sheet, np.vstack([np.hstack(r[i:i + a.cols]) for i in range(0, len(r), a.cols)])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    elif a.draft:
        film(P.BUILD / "draft_v.mp4", .5, a.workers, 20, "veryfast", [int(v) for v in a.range.split(",")] if a.range else None)
    elif a.what == "full":
        film(P.BUILD / "full_v.mp4", 1.0, a.workers, 16, "medium", [int(v) for v in a.range.split(",")] if a.range else None)
