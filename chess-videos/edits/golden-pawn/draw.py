"""Drawing in linear light, three channels: sprites, masks, type, the pieces of the board, the board itself, the finish."""
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numba as nb
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import plan as P

HERE = Path(__file__).resolve().parent
W, H = P.W, P.H
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
PHOTO = P.ROOT / "build/edits/queen-for-king/sprites"   # white and black pieces, photographed for that film
GOLD = np.array([1.0, .60, .165], np.float32)
IVORY = np.array([.93, .90, .84], np.float32)
jit = nb.njit(cache=True, fastmath=True, nogil=True)


@jit
def _box(h, w, M, H_, W_):
    x0, x1, y0, y1 = 1e9, -1e9, 1e9, -1e9
    for sx in (0.0, float(w)):
        for sy in (0.0, float(h)):
            x, y = M[0, 0] * sx + M[0, 1] * sy + M[0, 2], M[1, 0] * sx + M[1, 1] * sy + M[1, 2]
            x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
    return max(0, int(x0) - 1), min(W_, int(x1) + 2), max(0, int(y0) - 1), min(H_, int(y1) + 2)


@jit
def sprite(I, S, M, alpha, t0, t1, t2, mode):
    """S = premultiplied RGBA; M maps source to picture; t = colour of the light on it.  mode 0 over, 1 add"""
    h, w = S.shape[0], S.shape[1]
    x0, x1, y0, y1 = _box(h, w, M, I.shape[0], I.shape[1])
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    ia, ib, ic, id_ = M[1, 1] / det, -M[0, 1] / det, -M[1, 0] / det, M[0, 0] / det
    for y in range(y0, y1):
        for x in range(x0, x1):
            dx, dy = x + .5 - M[0, 2], y + .5 - M[1, 2]
            sx, sy = ia * dx + ib * dy - .5, ic * dx + id_ * dy - .5
            i, j = int(math.floor(sx)), int(math.floor(sy))
            if i < 0 or j < 0 or i >= w - 1 or j >= h - 1:
                continue
            u, v = sx - i, sy - j
            c0, c1, c2, c3 = (1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v
            a = (S[j, i, 3] * c0 + S[j, i + 1, 3] * c1 + S[j + 1, i, 3] * c2 + S[j + 1, i + 1, 3] * c3) * alpha
            if a < .001:
                continue
            k = 1.0 if mode else 1 - a
            I[y, x, 0] = I[y, x, 0] * k + alpha * t0 * (S[j, i, 0] * c0 + S[j, i + 1, 0] * c1 + S[j + 1, i, 0] * c2 + S[j + 1, i + 1, 0] * c3)
            I[y, x, 1] = I[y, x, 1] * k + alpha * t1 * (S[j, i, 1] * c0 + S[j, i + 1, 1] * c1 + S[j + 1, i, 1] * c2 + S[j + 1, i + 1, 1] * c3)
            I[y, x, 2] = I[y, x, 2] * k + alpha * t2 * (S[j, i, 2] * c0 + S[j, i + 1, 2] * c1 + S[j + 1, i, 2] * c2 + S[j + 1, i + 1, 2] * c3)


@jit
def ink(I, A, M, alpha, r, g, b, mode):
    """a mask: mode 0 covers with the colour, 1 adds it, 2 multiplies (shadow)"""
    h, w = A.shape
    x0, x1, y0, y1 = _box(h, w, M, I.shape[0], I.shape[1])
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    ia, ib, ic, id_ = M[1, 1] / det, -M[0, 1] / det, -M[1, 0] / det, M[0, 0] / det
    for y in range(y0, y1):
        for x in range(x0, x1):
            dx, dy = x + .5 - M[0, 2], y + .5 - M[1, 2]
            sx, sy = ia * dx + ib * dy - .5, ic * dx + id_ * dy - .5
            i, j = int(math.floor(sx)), int(math.floor(sy))
            if i < 0 or j < 0 or i >= w - 1 or j >= h - 1:
                continue
            u, v = sx - i, sy - j
            a = alpha * ((A[j, i] * (1 - u) + A[j, i + 1] * u) * (1 - v) + (A[j + 1, i] * (1 - u) + A[j + 1, i + 1] * u) * v)
            if a < .001:
                continue
            if mode == 0:
                I[y, x, 0] += a * (r - I[y, x, 0])
                I[y, x, 1] += a * (g - I[y, x, 1])
                I[y, x, 2] += a * (b - I[y, x, 2])
            elif mode == 1:
                I[y, x, 0] += a * r
                I[y, x, 1] += a * g
                I[y, x, 2] += a * b
            else:
                I[y, x, 0] *= 1 - a * (1 - r)
                I[y, x, 1] *= 1 - a * (1 - g)
                I[y, x, 2] *= 1 - a * (1 - b)


def aff(sx, sy, x, y, rot=0.0, shear=0.0, ox=0.0, oy=0.0):
    c, s = math.cos(rot), math.sin(rot)
    a, b, d, e = sx, -shear * sy, 0.0, sy
    m00, m01, m10, m11 = c * a - s * d, c * b - s * e, s * a + c * d, s * b + c * e
    return np.array([[m00, m01, x - m00 * ox - m01 * oy], [m10, m11, y - m10 * ox - m11 * oy]], np.float64)


# ---- type -----------------------------------------------------------------------------------------------------------------
@lru_cache(None)
def line(s, size, ss=2):
    f = ImageFont.truetype(str(HERE / "fonts/YoungSerif-Regular.ttf"), size * ss)
    track = -.018 * size * ss
    x, xs = 0.0, []
    for i, c in enumerate(s):
        xs.append(x)
        x += (f.getlength(s[i:i + 2]) - f.getlength(s[i + 1:i + 2]) if i + 1 < len(s) else f.getlength(c)) + track
    pad, asc, dsc = int(.35 * size * ss), int(1.15 * size * ss), int(.60 * size * ss)
    im = Image.new("L", (int(x) + 2 * pad, asc + dsc), 0)
    d = ImageDraw.Draw(im)
    for c, q in zip(s, xs):
        d.text((pad + q, asc), c, font=f, fill=255, anchor="ls")
    m = np.asarray(im, np.float32) / 255
    return m, pad, asc, x / ss, ss, cv2.GaussianBlur(m, (0, 0), .055 * size * ss), cv2.GaussianBlur(m, (0, 0), .16 * size * ss)


def text(I, s, size, base, alpha=1.0, gold=0.0, zoom=1.0, dy=0.0, dark=.55):
    """a centred line: a soft dark bed under it, ivory or gold"""
    m, ox, oy, w, ss, sh, halo = line(s, size)
    M = lambda k, d=0.0: aff(k / ss, k / ss, W / 2, base + dy + d - .30 * size * (1 - 1) , ox=ox + w * ss / 2, oy=oy)
    ink(I, halo, M(zoom), alpha * dark, .02, .02, .05, 2)
    ink(I, sh, M(zoom, .03 * size), alpha * .75, .02, .02, .04, 2)
    c = IVORY * (1 - gold) + np.array([1.02, .585, .165], np.float32) * gold
    ink(I, m, M(zoom), alpha, *(float(v) for v in c), 0)


# ---- pieces ---------------------------------------------------------------------------------------------------------------
class Pieces:
    """w white, b black with a light edge, g gold; mip levels of premultiplied RGBA, and the shadows"""

    def __init__(self):
        self.s, self.sh = {}, {}
        for c in "wbg":
            for k in KIND.values():
                if c == "g" and k in ("king", "knight"):
                    continue
                if c == "g":
                    p = P.BUILD / f"sprites/g_{k}"
                    l = (cv2.imread(str(p) + ".png", -1)[..., ::-1].astype(np.float32) / 65535) ** 2 * 8 * np.array([1.18, 1.0, .80], np.float32)
                else:
                    p = PHOTO / f"{c}_{k}_c"
                    l = (cv2.imread(str(p) + ".png", -1).astype(np.float32) / 65535) ** 2 * 4
                a = cv2.imread(str(p) + "_m.png", -1).astype(np.float32) / 255
                fx, fy, U = np.load(str(p) + ".npy")
                if c == "w":                            # bright body, firm modelling, cool light
                    l = l * 1.95
                    l = np.where(l < .60, l * (.45 + .55 * l / .60), l)
                    l = np.where(l > .72, .72 + (1 - np.exp(-(l - .72) / .5)) * .45, l)
                    d = cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5)
                    l = l * (1 - .55 * np.exp(-(d / (.018 * U)) ** 1.5))
                    l = l[..., None] * np.array([.80, .90, 1.06], np.float32)
                elif c == "b":
                    l = l[..., None] * np.array([.62, .80, 1.20], np.float32) * 1.15
                wd, tone = dict(w=(.018, (.010, .014, .035)), b=(.031, (.46, .74, 1.25)), g=(.016, (.10, .045, .008)))[c]
                m = int(.06 * U)
                a = cv2.copyMakeBorder(a, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
                l = cv2.copyMakeBorder(l, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
                fx, fy = fx + m, fy + m
                d = cv2.distanceTransform((a < .5).astype(np.uint8), cv2.DIST_L2, 5)
                o = np.clip(wd * U - d + .5, 0, 1).astype(np.float32) * .94
                pm = l * a[..., None] + np.array(tone, np.float32) * (o * (1 - a))[..., None]
                q = np.dstack([pm, a + o * (1 - a)]).astype(np.float32)
                lev = []
                for n in range(4):
                    lev.append((np.ascontiguousarray(q), fx / 2 ** n, fy / 2 ** n, U / 2 ** n))
                    q = cv2.resize(q[:q.shape[0] // 2 * 2, :q.shape[1] // 2 * 2], (q.shape[1] // 2, q.shape[0] // 2), interpolation=cv2.INTER_AREA)
                self.s[c, k] = lev
        for k in KIND.values():                         # cast shadow: the silhouette laid over to the lower right, softer the farther it is from the foot
            q, fx, fy, U = self.s["b", k][1]
            A = q[..., 3]
            m = int(.9 * U)
            a = cv2.copyMakeBorder(A, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
            fx, fy = fx + m, fy + m
            out = np.zeros_like(a)
            for n in range(5):
                z = (n + .5) / 5
                hh = (fy - np.arange(a.shape[0])[:, None]) / U
                w = np.clip(1 - np.abs(hh / 1.05 - z) * 5, 0, 1).astype(np.float32)
                b = cv2.warpAffine(a * w, np.float32([[1, -.62, .62 * fy], [0, -.10, 1.10 * fy]]), (a.shape[1], a.shape[0]))
                out = np.maximum(out, cv2.GaussianBlur(b, (0, 0), (.022 + .10 * z) * U) * (1 - .55 * z))
            yy, xx = np.mgrid[:a.shape[0], :a.shape[1]].astype(np.float32)
            foot = np.exp(-np.maximum(0, np.hypot((xx - fx - .02 * U) / .36, (yy - fy - .035 * U) / .13) / U - .82) ** 2 * 26)
            self.sh[k] = (np.maximum(np.clip(out, 0, 1) * .80, foot * .92).astype(np.float32), fx, fy, U)

    def shadow(self, I, k, x, y, px, lift=0.0, alpha=1.0):
        m, fx, fy, U = self.sh[k]
        s = px / U
        ink(I, m, aff(s, s, x + lift * px * .5, y + lift * px * .16, ox=fx, oy=fy), alpha * (1 - .45 * min(1, lift * 1.6)), .05, .05, .08, 2)

    def draw(self, I, c, k, x, y, px, light, alpha=1.0, rot=0.0, shear=0.0, squash=0.0, mode=0):
        lev = self.s[c, k]
        q = 0
        while q < 3 and lev[q + 1][3] >= px * .95:
            q += 1
        S, fx, fy, U = lev[q]
        s = px / U
        sprite(I, S, aff(s * (1 + .5 * squash), s * (1 - squash), x, y, rot, shear, ox=fx, oy=fy), alpha, *(float(v) for v in light), mode)


# ---- the board: polished stone, midnight blue and black ------------------------------------------------------------------------------
def fbm(r, n, base, octaves, stretch=1.0):
    a = np.zeros((n, n), np.float32)
    for o in range(octaves):
        k = base * 2 ** o
        q = cv2.resize(r.normal(0, 1, (max(2, int(k * stretch)) + 3, k + 3)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
        a += q / 1.75 ** o
    return a / a.std()


@lru_cache(None)
def board_tex(k=2):
    """(RGBA premultiplied, gold leaf); k texture px per board px, a frame of 26 px round the squares"""
    rim, q = 26, int(P.SQ * k)
    n = 8 * q
    r = np.random.default_rng(5)
    vein = np.zeros((n, n), np.float32)
    A, D = fbm(r, n, 5, 6), fbm(r, n, 9, 6)
    y, x = np.mgrid[:n, :n].astype(np.float32) / n
    for ang, f, s in ((.6, 5.0, .85), (2.2, 7.0, .6), (1.2, 3.0, 1.0)):
        v = np.abs(np.sin(math.pi * (f * (x * math.cos(ang) + y * math.sin(ang)) + .55 * A + .25 * D * s)))
        vein += s * np.exp(-(v / .055) ** 1.0)
    i, j = np.minimum((x * 8).astype(int), 7), np.minimum((y * 8).astype(int), 7)
    light = ((i + j) % 2 == 0)[..., None]
    shift = r.normal(0, 1, (8, 8)).astype(np.float32)[j, i]              # every square is cut from another place of the stone
    lt = np.array([.078, .156, .335], np.float32) * (1 + .18 * A + .10 * shift)[..., None] + np.array([.07, .115, .19], np.float32) * vein[..., None] * .55
    dk = np.array([.017, .028, .072], np.float32) * (1 + .30 * D + .14 * shift)[..., None] + np.array([.020, .040, .095], np.float32) * vein[..., None] * .55
    c = np.where(light, lt, dk)
    u, v = (x * 8) % 1 * q, (y * 8) % 1 * q             # a fine bevel: lit from the upper left
    e = 3.2
    hi = np.exp(-np.minimum(u, v) / e)
    lo = np.exp(-np.minimum(q - u, q - v) / e)
    c = c * (1 - .55 * lo)[..., None] + hi[..., None] * np.where(light, .10, .035) * np.array([.75, .95, 1.25], np.float32)
    m = n + 2 * rim * k
    T = np.zeros((m, m, 4), np.float32)
    B = fbm(r, m, 7, 5)
    T[..., :3] = np.array([.010, .017, .045], np.float32) * (1 + .22 * B)[..., None]
    yy, xx = np.mgrid[:m, :m].astype(np.float32)
    o = np.minimum(np.minimum(xx, yy), np.minimum(m - 1 - xx, m - 1 - yy))
    T[..., :3] += (np.exp(-((o - 3) / 2.2) ** 2) * .20 + np.exp(-((o - rim * k + 5) / 2.0) ** 2) * .10)[..., None] * np.array([.45, .75, 1.3], np.float32)
    T[rim * k:rim * k + n, rim * k:rim * k + n, :3] = c
    T[..., 3] = np.clip(o / 2, 0, 1)
    T[..., :3] *= T[..., 3:]
    # gold inlay: a polished plate let into every square, a dark joint round it, a bevel, faint veins of the stone
    ex, ey = np.abs(u - q / 2), np.abs(v - q / 2)
    R, wd = 16.0, q / 2 - 8
    d = np.hypot(np.maximum(ex - wd + R, 0), np.maximum(ey - wd + R, 0)) + np.minimum(np.maximum(ex - wd + R, ey - wd + R), 0) - R
    w = (u + v) / (2 * q)
    sheen = .66 + .50 * np.exp(-((w - .34) / .17) ** 2) + .18 * np.exp(-((w - .80) / .10) ** 2) + .05 * A
    leaf = np.clip(sheen, .25, 1.5)[..., None] * np.array([.70, .375, .078], np.float32) * (1 - .16 * np.clip(vein, 0, 1))[..., None]
    edge = np.exp(np.minimum(d, 0) / 3.0)
    leaf = leaf + (edge * np.clip((.5 - w) * 2.2, -.45, 1))[..., None] * np.array([.75, .50, .18], np.float32)
    leaf = np.dstack([np.maximum(leaf, .01), np.clip(.5 - d, 0, 1)]).astype(np.float32)
    leaf[..., :3] *= leaf[..., 3:]
    return np.ascontiguousarray(T), leaf, rim * k, q


# ---- finish ---------------------------------------------------------------------------------------------------------------
N = 4096


def _curve():
    x = (np.arange(N) / (N - 1)) ** 2 * 4
    x = np.where(x < .60, x, .60 + (1 - np.exp(-(x - .60) / .46)) * .42)
    v = np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 1e-9, None) ** (1 / 2.4) - .055)
    v = v + .55 * (v - .45) * v * (1 - v)
    return (np.clip((v - .012) / (v[-1] - .012), 0, 1) * 255).astype(np.float32)


LUT = _curve()


@jit
def _develop(I, BL, gr, gx, gy, amp, ex, vig, lut, out):
    h, w = I.shape[0], I.shape[1]
    gh, gw = gr.shape
    bh, bw = BL.shape[0], BL.shape[1]
    for y in range(h):
        cy = (y - h / 2) / (h / 2)
        fy = min(max((y + .5) / 4 - .5, 0.0), bh - 1.001)
        j = int(fy)
        q = fy - j
        for x in range(w):
            cx = (x - w / 2) / (w / 2)
            v = ex * (1 - vig * (.45 * cx * cx + .75 * cy * cy * abs(cy)))
            fx = min(max((x + .5) / 4 - .5, 0.0), bw - 1.001)
            i = int(fx)
            p = fx - i
            n = gr[(y + gy) % gh, (x + gx) % gw]
            for c in range(3):
                b = (BL[j, i, c] * (1 - p) + BL[j, i + 1, c] * p) * (1 - q) + (BL[j + 1, i, c] * (1 - p) + BL[j + 1, i + 1, c] * p) * q
                l = max(0.0, (I[y, x, c] + b) * v) * .25
                d = lut[min(N - 1, int(math.sqrt(l) * (N - 1)))]
                k = d / 255.0
                d += n * amp * (.8 + 2.2 * k * (1 - k))
                out[y, x, c] = 0 if d < 0 else 255 if d > 255 else int(d + .5)


class Finish:
    def __init__(self):
        r = np.random.default_rng(7)
        a = cv2.GaussianBlur(r.normal(0, 1, (1100, 1100)).astype(np.float32), (0, 0), .8)
        self.gr = a / a.std()
        self.out = np.empty((H, W, 3), np.uint8)

    def __call__(self, I, i, ex=1.0, amp=1.5, vig=.34, bloom=1.0):
        s = cv2.resize(I, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        lum = s.max(-1, keepdims=True)
        s = s * np.clip((lum - .62) / np.maximum(lum, 1e-4), 0, 1)
        t = cv2.resize(s, (W // 16, H // 16), interpolation=cv2.INTER_AREA)
        far = cv2.resize(cv2.GaussianBlur(t, (0, 0), 7), (W // 4, H // 4), interpolation=cv2.INTER_LINEAR)
        BL = (cv2.GaussianBlur(s, (0, 0), 4) * .26 + far * .34) * bloom
        r = np.random.default_rng(5000 + i)
        _develop(I, BL.astype(np.float32), self.gr, int(r.integers(0, 1100)), int(r.integers(0, 1100)), amp, ex, vig, LUT, self.out)
        return self.out
