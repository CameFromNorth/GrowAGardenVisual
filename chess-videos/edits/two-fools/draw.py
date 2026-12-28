"""Drawing in linear light: two float32 planes (red; green = blue), numba kernels, poster type, piece sprites and their shadows."""
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numba as nb
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import plan

FONT = str(Path(__file__).resolve().parent / "fonts/LeagueGothic-Regular.ttf")
W, H = plan.W, plan.H
RED, BONE = (.66, .014), (.90, .90)
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
jit = nb.njit(cache=True, fastmath=True, nogil=True)


@jit
def _bil(A, x, y):
    h, w = A.shape
    if x < -1 or y < -1 or x > w or y > h:
        return 0.0
    i, j = int(math.floor(x)), int(math.floor(y))
    u, v = x - i, y - j
    a = A[j, i] if 0 <= i < w and 0 <= j < h else 0.0
    b = A[j, i + 1] if 0 <= i + 1 < w and 0 <= j < h else 0.0
    c = A[j + 1, i] if 0 <= i < w and 0 <= j + 1 < h else 0.0
    d = A[j + 1, i + 1] if 0 <= i + 1 < w and 0 <= j + 1 < h else 0.0
    return (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v


@jit
def _box(h, w, M, H_, W_):
    x0, x1, y0, y1 = 1e9, -1e9, 1e9, -1e9
    for sx in (0.0, float(w)):
        for sy in (0.0, float(h)):
            x = M[0, 0] * sx + M[0, 1] * sy + M[0, 2]
            y = M[1, 0] * sx + M[1, 1] * sy + M[1, 2]
            x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
    return max(0, int(x0) - 1), min(W_, int(x1) + 2), max(0, int(y0) - 1), min(H_, int(y1) + 2)


@jit
def sprite(R, G, PR, PG, A, M, alpha, gain):
    """premultiplied sprite over the picture; M maps source to screen"""
    h, w = A.shape
    x0, x1, y0, y1 = _box(h, w, M, R.shape[0], R.shape[1])
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    ia, ib, ic, id_ = M[1, 1] / det, -M[0, 1] / det, -M[1, 0] / det, M[0, 0] / det
    for y in range(y0, y1):
        for x in range(x0, x1):
            dx, dy = x + .5 - M[0, 2], y + .5 - M[1, 2]
            sx, sy = ia * dx + ib * dy - .5, ic * dx + id_ * dy - .5
            a = _bil(A, sx, sy) * alpha
            if a > .002:
                R[y, x] = R[y, x] * (1 - a) + _bil(PR, sx, sy) * alpha * gain
                G[y, x] = G[y, x] * (1 - a) + _bil(PG, sx, sy) * alpha * gain


@jit
def accum(BR, BG, BA, PR, PG, A, M, wt):
    x0, x1, y0, y1 = _box(A.shape[0], A.shape[1], M, BA.shape[0], BA.shape[1])
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    ia, ib, ic, id_ = M[1, 1] / det, -M[0, 1] / det, -M[1, 0] / det, M[0, 0] / det
    for y in range(y0, y1):
        for x in range(x0, x1):
            dx, dy = x + .5 - M[0, 2], y + .5 - M[1, 2]
            sx, sy = ia * dx + ib * dy - .5, ic * dx + id_ * dy - .5
            a = _bil(A, sx, sy)
            if a > .002:
                BA[y, x] += a * wt
                BR[y, x] += _bil(PR, sx, sy) * wt
                BG[y, x] += _bil(PG, sx, sy) * wt
    return x0, x1, y0, y1


@jit
def flush(R, G, BR, BG, BA, x0, x1, y0, y1, alpha, gain):
    for y in range(y0, y1):
        for x in range(x0, x1):
            a = min(1.0, BA[y, x]) * alpha
            if a > 0:
                R[y, x] = R[y, x] * (1 - a) + BR[y, x] * alpha * gain
                G[y, x] = G[y, x] * (1 - a) + BG[y, x] * alpha * gain
            BA[y, x] = BR[y, x] = BG[y, x] = 0


@jit
def ink(R, G, A, M, alpha, r, g, over):
    """a mask on what is there: over = 0 multiplies (shadow), 1 covers, 2 adds light"""
    h, w = A.shape
    x0, x1, y0, y1 = _box(h, w, M, R.shape[0], R.shape[1])
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    ia, ib, ic, id_ = M[1, 1] / det, -M[0, 1] / det, -M[1, 0] / det, M[0, 0] / det
    for y in range(y0, y1):
        for x in range(x0, x1):
            dx, dy = x + .5 - M[0, 2], y + .5 - M[1, 2]
            a = _bil(A, ia * dx + ib * dy - .5, ic * dx + id_ * dy - .5) * alpha
            if a > .002:
                if over == 1:
                    R[y, x] += a * (r - R[y, x])
                    G[y, x] += a * (g - G[y, x])
                elif over == 0:
                    R[y, x] *= 1 - a * (1 - r)
                    G[y, x] *= 1 - a * (1 - g)
                else:
                    R[y, x] += a * r
                    G[y, x] += a * g


def aff(sx, sy, x, y, rot=0.0, shear=0.0, ox=0.0, oy=0.0):
    """source point (ox, oy) goes to (x, y); scale, then shear (x += shear * height above the anchor), then rotation"""
    c, s = math.cos(rot), math.sin(rot)
    a, b, d, e = sx, -shear * sy, 0.0, sy
    m00, m01, m10, m11 = c * a - s * d, c * b - s * e, s * a + c * d, s * b + c * e
    return np.array([[m00, m01, x - m00 * ox - m01 * oy], [m10, m11, y - m10 * ox - m11 * oy]], np.float64)


# ---- type: wood letters, slightly worn ------------------------------------------------------------------------------------------
@lru_cache(None)
def font(px):
    return ImageFont.truetype(FONT, px)


ASC = .742                                              # height of a tall letter (h, l) in ems


def width(s, tall):
    return font(200).getlength(s) / 200 * tall / ASC


@lru_cache(None)
def _wear():
    r = np.random.default_rng(12)
    f = lambda s: cv2.GaussianBlur(r.normal(0, 1, (900, 2200)).astype(np.float32), (0, 0), s) * s * 3.5
    a = np.clip((f(1.1) * .5 + f(6) * .9 - 1.75) * 1.4, 0, 1)                                           # small bare spots
    g = cv2.GaussianBlur(r.normal(0, 1, (900, 2200)).astype(np.float32), (0, 0), sigmaX=.7, sigmaY=26)  # grain of the wood
    return (1 - .55 * a) * (1 + .045 * g / g.std())


@lru_cache(None)
def words(s, tall, ss=1.5):
    px = int(round(tall / ASC * ss))
    f = font(px)
    m, a, d = int(.06 * px), int(.98 * px), int(.26 * px)
    im = Image.new("L", (int(f.getlength(s)) + 2 * m, a + d), 0)
    ImageDraw.Draw(im).text((m, a), s, font=f, fill=255, anchor="ls")
    q = np.asarray(im, np.float32) / 255
    k = (len(s) * 97) % 380
    return np.ascontiguousarray(q * np.clip(_wear()[k:k + q.shape[0], k:k + q.shape[1]], 0, 1.08), dtype=np.float32), m, a, ss


def text(R, G, s, x, y, tall, col, alpha=1.0, light=1.0, zoom=1.0, cx=540., cy=400.):
    """left end of the baseline at (x, y); zoom about (cx, cy); a soft dark halo keeps the letters clear of the tent"""
    m, ox, oy, ss = words(s, tall)
    M = aff(zoom / ss, zoom / ss, cx + (x - cx) * zoom, cy + (y - cy) * zoom, ox=ox, oy=oy)
    ink(R, G, m, M, alpha, col[0] * light, col[1] * light, 1)


# ---- pieces ---------------------------------------------------------------------------------------------------------------------
def load(p):
    """(matte, red, green) of a rendered picture"""
    v = cv2.imread(str(p), -1).astype(np.float32) / 65535
    return v[..., 0], v[..., 2] ** 2 * 4, v[..., 1] ** 2 * 4


class Pieces:
    """w and b sprites as mip levels.  w has a thin dark contour, b a thin light keyline, so both stand out on every square"""
    LINE = dict(w=(.016, .020, .90), b=(.019, .80, .85))                # width in units, tone, strength

    def __init__(self, gain=dict(w=1.75, b=1.25)):
        self.s, self.sil, self.sh = {}, {}, {}
        for c in "wb":
            for k in KIND.values():
                a, r, g = load(plan.BUILD / f"sprites/{c}_{k}.png")
                fx, fy, U = np.load(plan.BUILD / f"sprites/{c}_{k}.npy")
                L = [r * gain[c], g * gain[c]]
                if c == "w":                            # bright body, firm modelling: shoulder on top, darker towards the edge
                    d = cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5)
                    for q in range(2):
                        l = L[q]
                        l = np.where(l < .55, l * (.55 + .45 * l / .55), l)
                        l = np.where(l > .80, .80 + (1 - np.exp(-(l - .80) / .50)) * .50, l)
                        L[q] = l * (1 - .50 * np.exp(-(d / (.016 * U)) ** 1.5))
                    self.sil[k] = (a, fx, fy, U)
                wd, tone, strong = self.LINE[c]
                m = int(.05 * U)
                a, *L = (cv2.copyMakeBorder(v, m, m, m, m, cv2.BORDER_CONSTANT, value=0) for v in (a, *L))
                fx, fy = fx + m, fy + m
                d = cv2.distanceTransform((a < .5).astype(np.uint8), cv2.DIST_L2, 5)
                o = np.clip(wd * U - d + .5, 0, 1).astype(np.float32) * strong
                L = [l * a + tone * o * (1 - a) for l in L]
                a = a + o * (1 - a)
                lev = []
                for q in range(4):
                    lev.append((*(np.ascontiguousarray(v, dtype=np.float32) for v in (*L, a)), fx / 2 ** q, fy / 2 ** q, U / 2 ** q))
                    h, w = a.shape[0] // 2, a.shape[1] // 2
                    a, *L = (cv2.resize(v[:2 * h, :2 * w], (w, h), interpolation=cv2.INTER_AREA) for v in (a, *L))
                self.s[c, k] = lev

    def level(self, c, k, px):
        lev = self.s[c, k]
        q = 0
        while q < 3 and lev[q + 1][5] >= px * .95:
            q += 1
        return lev[q]

    @lru_cache(None)
    def cast(self, k, u, v):
        """shadow on the board of a lamp above it: the silhouette laid down along (u, v) board units per unit of height, softer with the
        distance from the foot, and the dark contact line round the foot"""
        A, fx, fy, U = self.sil[k]
        A = cv2.resize(A, (A.shape[1] // 2, A.shape[0] // 2), interpolation=cv2.INTER_AREA)
        fx, fy, U = fx / 2, fy / 2, U / 2
        m = int(.62 * U)
        a = cv2.copyMakeBorder(A, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
        fx, fy = fx + m, fy + m
        out = np.zeros_like(a)
        hh = (fy - np.arange(a.shape[0])[:, None]) / U
        for n in range(5):
            z0, z1 = n / 5, (n + 1) / 5
            w = np.clip(1 - np.abs(hh / 1.05 - (z0 + z1) / 2) * 5, 0, 1).astype(np.float32)
            # a point at height hh goes to the foot line + (u, v) * hh; the piece keeps some thickness (.42 of its picture height)
            q = np.float32([[1, -u, u * fy], [0, -v + .04, fy - (-v + .04) * fy]])
            b = cv2.warpAffine(a * w, q, (a.shape[1], a.shape[0]))
            b = cv2.dilate(b, np.ones((max(1, int(.07 * U)),) * 2, np.uint8)) if abs(v) < .25 else b
            out = np.maximum(out, cv2.GaussianBlur(b, (0, 0), (.018 + .085 * (z0 + z1) / 2) * U) * (1 - .55 * (z0 + z1) / 2))
        yy, xx = np.mgrid[:a.shape[0], :a.shape[1]].astype(np.float32)
        foot = np.exp(-np.maximum(0, np.hypot((xx - fx - .10 * u * U) / .37, (yy - fy - (.030 + .06 * v) * U) / .135) / U - .80) ** 2 * 22)
        return np.maximum(np.clip(out, 0, 1) * .86, foot * .93).astype(np.float32), fx, fy, U

    def shadow(self, R, G, k, x, y, px, uv=(0., .3), alpha=1.0, lift=0.0, rot=0.0):
        m, fx, fy, U = self.cast(k, round(uv[0] * 8) / 8, round(uv[1] * 8) / 8)
        s = px / U
        ink(R, G, m, aff(s, s, x + lift * px * uv[0], y + lift * px * uv[1], rot, ox=fx, oy=fy), alpha * (1 - .45 * min(1, lift * 1.6)), .035, .035, 0)

    def draw(self, R, G, c, k, x, y, px, alpha=1.0, rot=0.0, shear=0.0, gain=1.0, pivot=(0.0, 0.0)):
        """foot of the piece at (x, y), px = pixels per board unit"""
        PR, PG, A, fx, fy, U = self.level(c, k, px)
        s = px / U
        sprite(R, G, PR, PG, A, aff(s, s, x + pivot[0] * px, y + pivot[1] * px, rot, shear, ox=fx + pivot[0] * U, oy=fy + pivot[1] * U), alpha, gain)
