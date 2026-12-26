"""Drawing in linear light on two float32 planes: L, the grey photograph, and E, the electric blue light (0 none, 1 full blue, above 1 it turns white).
Numba kernels, type, piece sprites, the blue contour of the hero."""
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numba as nb
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import plan

HERE = Path(__file__).resolve().parent
FONT = str(HERE / "fonts/Saira-CondensedBlackItalic.ttf")
W, H = plan.W, plan.H
WHITE_INK, BLUE_INK, DARK_INK = (.93, 0.0), (0.0, 1.06), (.012, 0.0)
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")

jit = nb.njit(cache=True, fastmath=True, nogil=True)


# ---- kernels --------------------------------------------------------------------------------------------------------------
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
    """bounding box of the source rectangle on screen; M maps source to screen"""
    x0, x1, y0, y1 = 1e9, -1e9, 1e9, -1e9
    for sx in (0.0, float(w)):
        for sy in (0.0, float(h)):
            x = M[0, 0] * sx + M[0, 1] * sy + M[0, 2]
            y = M[1, 0] * sx + M[1, 1] * sy + M[1, 2]
            x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
    return max(0, int(x0) - 1), min(W_, int(x1) + 2), max(0, int(y0) - 1), min(H_, int(y1) + 2)


@jit
def sprite(R, G, P, A, M, alpha, gain, ylim):
    """premultiplied sprite P with alpha A over the picture; nothing is drawn below row ylim"""
    h, w = A.shape
    x0, x1, y0, y1 = _box(h, w, M, R.shape[0], R.shape[1])
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    ia, ib, ic, id_ = M[1, 1] / det, -M[0, 1] / det, -M[1, 0] / det, M[0, 0] / det
    for y in range(y0, min(y1, ylim)):
        for x in range(x0, x1):
            dx, dy = x + .5 - M[0, 2], y + .5 - M[1, 2]
            sx, sy = ia * dx + ib * dy - .5, ic * dx + id_ * dy - .5
            a = _bil(A, sx, sy) * alpha
            if a > .002:
                p = _bil(P, sx, sy) * alpha * gain
                R[y, x] = R[y, x] * (1 - a) + p
                G[y, x] = G[y, x] * (1 - a)


@jit
def ink(R, G, A, M, alpha, r, g, ylim, over):
    """a mask printed on what is there: over = 0 multiplies (paint on the wall), 1 covers"""
    h, w = A.shape
    x0, x1, y0, y1 = _box(h, w, M, R.shape[0], R.shape[1])
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    ia, ib, ic, id_ = M[1, 1] / det, -M[0, 1] / det, -M[1, 0] / det, M[0, 0] / det
    for y in range(y0, min(y1, ylim)):
        for x in range(x0, x1):
            dx, dy = x + .5 - M[0, 2], y + .5 - M[1, 2]
            a = _bil(A, ia * dx + ib * dy - .5, ic * dx + id_ * dy - .5) * alpha
            if a > .002:
                if over:
                    R[y, x] += a * (r - R[y, x])
                    G[y, x] += a * (g - G[y, x])
                else:
                    R[y, x] *= 1 - a * (1 - r)
                    G[y, x] *= 1 - a * (1 - g)


@jit
def shine(E, A, M, k):
    """light through a mask: added to the blue plane"""
    h, w = A.shape
    x0, x1, y0, y1 = _box(h, w, M, E.shape[0], E.shape[1])
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    ia, ib, ic, id_ = M[1, 1] / det, -M[0, 1] / det, -M[1, 0] / det, M[0, 0] / det
    for y in range(y0, y1):
        for x in range(x0, x1):
            dx, dy = x + .5 - M[0, 2], y + .5 - M[1, 2]
            a = _bil(A, ia * dx + ib * dy - .5, ic * dx + id_ * dy - .5)
            if a > .001:
                E[y, x] += a * k


@jit
def beam(P, x0, y0, x1, y1, core, glow, k, kg):
    """a line of light from (x0, y0) to (x1, y1): half width of the core, reach of the glow, strength of both"""
    h, w = P.shape
    m = glow * 3 + core
    ex, ey = x1 - x0, y1 - y0
    l2 = ex * ex + ey * ey + 1e-6
    for y in range(max(0, int(min(y0, y1) - m)), min(h, int(max(y0, y1) + m) + 1)):
        for x in range(max(0, int(min(x0, x1) - m)), min(w, int(max(x0, x1) + m) + 1)):
            u = ((x + .5 - x0) * ex + (y + .5 - y0) * ey) / l2
            u = 0.0 if u < 0 else 1.0 if u > 1 else u
            d = math.hypot(x + .5 - x0 - u * ex, y + .5 - y0 - u * ey)
            if d < m:
                P[y, x] += k * min(1.0, max(0.0, core - d + .5)) + kg * math.exp(-(d / glow) ** 2)


@jit
def spot(P, cx, cy, r, k):
    """round pool of light, added"""
    h, w = P.shape
    m = r * 2.4
    for y in range(max(0, int(cy - m)), min(h, int(cy + m) + 1)):
        for x in range(max(0, int(cx - m)), min(w, int(cx + m) + 1)):
            P[y, x] += k * math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (r * r))


@jit
def veil(R, G, y0, y1, k):
    """darkens the picture from row y0 (nothing) to y1 (k) and below: ground for words"""
    h, w = R.shape
    for y in range(max(0, int(y0)) if y1 > y0 else 0, h if y1 > y0 else min(h, int(y0) + 1)):        # y1 above y0: the upper part
        u = min(1.0, max(0.0, (y - y0) / (y1 - y0)))
        f = 1 - k * u * u * (3 - 2 * u)
        for x in range(w):
            R[y, x] *= f
            G[y, x] *= f


def aff(sx, sy, x, y, rot=0.0, shear=0.0, ox=0.0, oy=0.0):
    """source point (ox, oy) goes to (x, y); scale, then shear (x += shear * height above the anchor), then rotation"""
    c, s = math.cos(rot), math.sin(rot)
    a, b, d, e = sx, -shear * sy, 0.0, sy
    m00, m01, m10, m11 = c * a - s * d, c * b - s * e, s * a + c * d, s * b + c * e
    return np.array([[m00, m01, x - m00 * ox - m01 * oy], [m10, m11, y - m10 * ox - m11 * oy]], np.float64)


# ---- type -----------------------------------------------------------------------------------------------------------------
@lru_cache(None)
def font(size, wght=800):
    return ImageFont.truetype(FONT, size)


@lru_cache(None)
def line(text, size, wght=800, track=-.012, ss=2):
    """mask of one line at ss x size, plus the x offset of every glyph; anchor = left end of the baseline -> (mask, ox, oy, width px, ss)"""
    f = font(size * ss, wght)
    x, xs = 0.0, []
    for i, c in enumerate(text):
        xs.append(x)
        k = f.getlength(text[i:i + 2]) - f.getlength(text[i + 1:i + 2]) if i + 1 < len(text) else f.getlength(c)
        x += k + track * size * ss
    x -= track * size * ss
    pad, asc, dsc = int(.12 * size * ss), int(.98 * size * ss), int(.32 * size * ss)
    im = Image.new("L", (int(x) + 2 * pad, asc + dsc), 0)
    d = ImageDraw.Draw(im)
    for c, q in zip(text, xs):
        d.text((pad + q, asc), c, font=f, fill=255, anchor="ls")
    return np.asarray(im, np.float32) / 255, pad, asc, x / ss, ss


def width(text, size, wght=800, track=-.012):
    return line(text, size, wght, track)[3]


@lru_cache(64)
def smear(text, size, wght, track, k):
    m, ox, oy, w, ss = line(text, size, wght, track)
    return cv2.blur(cv2.copyMakeBorder(m, 0, 0, k, k, cv2.BORDER_CONSTANT, value=0), (k, 1)), ox + k, oy, w, ss


def text(R, G, s, x, y, size, col=WHITE_INK, alpha=1.0, rot=0.0, wght=800, track=-.012, zoom=1.0, vx=0.0, ylim=H, over=True):
    """left end of the baseline at (x, y); vx = speed in px per frame (smears the letters)"""
    k = int(abs(vx) * .55 * 2)
    if k > 5:
        k = max(7, k // 8 * 8)
        m, ox, oy, w, ss = smear(s, size, wght, track, k)
    else:
        m, ox, oy, w, ss = line(s, size, wght, track)
    ink(R, G, m, aff(zoom / ss, zoom / ss, x, y, rot, ox=ox, oy=oy), alpha, col[0], col[1], ylim, over)


# ---- pieces ---------------------------------------------------------------------------------------------------------------
def srgb(x):
    return np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 1e-9, None) ** (1 / 2.4) - .055)


def load(p):
    return (cv2.imread(str(p), -1).astype(np.float32) / 65535) ** 2 * 4


class Pieces:
    """w, b, r sprites as mip levels, and their shadows.  w has a thin dark contour, b is lit from behind on both sides"""
    LINE = dict(w=(.016, .020, .85), b=(.007, .30, .70), r=None)        # width in units, tone, strength

    def __init__(self, gain=dict(w=2.10, b=1.15, r=1.0)):
        self.s, self.sh = {}, {}
        for c in "wbr":
            for k in KIND.values():
                p = plan.BUILD / f"sprites/{c}_{k}_c.png"
                a = cv2.imread(str(p)[:-4] + "_m.png", -1).astype(np.float32) / 255
                fx, fy, U = np.load(str(p)[:-4] + ".npy")
                l = load(p) * gain[c]
                if c == "w":                            # bright body, firm modelling: shoulder on top, darker towards the edge
                    l = np.where(l < .55, l * (.55 + .45 * l / .55), l)
                    l = np.where(l > .80, .80 + (1 - np.exp(-(l - .80) / .50)) * .50, l)
                    d = cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5)
                    l = l * (1 - .50 * np.exp(-(d / (.016 * U)) ** 1.5))
                if c == "b":                            # edge light: two lamps behind him, up on the left and lower on the right
                    m_ = (a > .5).astype(np.uint8)
                    d = cv2.distanceTransform(m_, cv2.DIST_L2, 5) / U
                    q = cv2.GaussianBlur(a, (0, 0), .030 * U)
                    gy, gx = np.gradient(q)
                    n = np.hypot(gx, gy) + 1e-6
                    nx, ny = -gx / n, -gy / n           # outwards
                    w = np.clip(-.80 * nx - .60 * ny, 0, 1) ** 1.2 * 1.0 + np.clip(.96 * nx - .28 * ny, 0, 1) ** 1.6 * .72 + .10
                    w = cv2.GaussianBlur(w.astype(np.float32), (0, 0), .012 * U)
                    l = l * 1.12 + w * (.92 * np.exp(-(d / .016) ** 1.7) + .16 * np.exp(-(d / .055) ** 1.3))
                l = np.ascontiguousarray(l, dtype=np.float32)
                if self.LINE[c]:
                    wd, tone, strong = self.LINE[c]
                    m = int(.05 * U)
                    a, l = (cv2.copyMakeBorder(v, m, m, m, m, cv2.BORDER_CONSTANT, value=0) for v in (a, l))
                    fx, fy = fx + m, fy + m
                    d = cv2.distanceTransform((a < .5).astype(np.uint8), cv2.DIST_L2, 5)
                    o = np.clip(wd * U - d + .5, 0, 1).astype(np.float32) * strong
                    la = l * a + tone * o * (1 - a)
                    a = a + o * (1 - a)
                    l = la / np.maximum(a, 1e-4)
                lev = []
                for q in range(4):
                    lev.append((np.ascontiguousarray(l * a, dtype=np.float32), np.ascontiguousarray(a, dtype=np.float32), fx / 2 ** q, fy / 2 ** q, U / 2 ** q))
                    h, w = a.shape
                    h, w = h // 2 * 2, w // 2 * 2
                    la, a = cv2.resize((l * a)[:h, :w], (w // 2, h // 2), interpolation=cv2.INTER_AREA), cv2.resize(a[:h, :w], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                    l = la / np.maximum(a, 1e-4)
                self.s[c, k] = lev
        for k in KIND.values():
            P, A, fx, fy, U = self.s["r", k][1]             # the silhouette without a line
            m = int(.9 * U)
            a = cv2.copyMakeBorder(A, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
            fx, fy = fx + m, fy + m
            # cast shadow: the silhouette laid over to the lower right, softer the farther it is from the foot
            out = np.zeros_like(a)
            for n in range(5):
                z0, z1 = n / 5, (n + 1) / 5
                y = np.arange(a.shape[0])[:, None]
                hh = (fy - y) / U
                w = np.clip(1 - np.abs(hh / 1.05 - (z0 + z1) / 2) * 5, 0, 1).astype(np.float32)
                b = cv2.warpAffine(a * w, np.float32([[1, -.62, .62 * fy], [0, -.10, 1.10 * fy]]), (a.shape[1], a.shape[0]))
                out = np.maximum(out, cv2.GaussianBlur(b, (0, 0), (.022 + .10 * (z0 + z1) / 2) * U) * (1 - .55 * (z0 + z1) / 2))
            yy, xx = np.mgrid[:a.shape[0], :a.shape[1]].astype(np.float32)
            foot = np.exp(-np.maximum(0, np.hypot((xx - fx - .02 * U) / .36, (yy - fy - .035 * U) / .13) / U - .82) ** 2 * 26)
            self.sh[k] = (np.maximum(np.clip(out, 0, 1) * .90, foot * .97).astype(np.float32), fx, fy, U)

        # the mirror image in the stone: upside down, gone after half a square
        self.mir = {}
        for (c, k), lev in self.s.items():
            P, A, fx, fy, U = self.s["r" if c == "b" else c, k][1]
            h = (fy - np.arange(A.shape[0])[:, None]) / U   # height above the foot
            f = (np.clip(1 - h / .62, 0, 1) ** 1.6 * (h > -.02)).astype(np.float32)
            b = lambda v: cv2.GaussianBlur(v, (0, 0), .012 * U)
            self.mir[c, k] = (np.ascontiguousarray(b(P * f)), np.ascontiguousarray(b(A * f)), fx, fy, U)
        # the contour of light: a thin line outside the silhouette, its glow, and a little of it on the edge of the piece itself
        self.halo, self.edge = {}, {}
        for k in KIND.values():
            P, A, fx, fy, U = self.s["r", k][1]
            m = int(.62 * U)
            a = cv2.copyMakeBorder(A, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
            d = cv2.distanceTransform((a < .5).astype(np.uint8), cv2.DIST_L2, 5) / U
            i = cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5) / U
            line_ = np.clip(1 - np.abs(d - .020) / .017, 0, 1) ** .7
            h = 1.15 * line_ + .52 * np.exp(-(d / .060) ** 1.3) + .20 * np.exp(-(d / .20) ** 1.5)
            # nothing at the border of the mask
            yy, xx = np.mgrid[:a.shape[0], :a.shape[1]].astype(np.float32)
            b = np.minimum(np.minimum(xx, a.shape[1] - 1 - xx), np.minimum(yy, a.shape[0] - 1 - yy)) / U
            self.halo[k] = ((h * np.clip(b / .18, 0, 1)).astype(np.float32), fx + m, fy + m, U)
            self.edge[k] = ((np.exp(-(i / .030) ** 1.4) * a * .60).astype(np.float32), fx + m, fy + m, U)

    def mirror(self, L, E, c, k, x, y, px, alpha, rot, gain, ylim=H):
        P, A, fx, fy, U = self.mir[c, k]
        s = px / U
        sprite(L, E, P, A, aff(s, -s, x, y + .012 * px, rot, 0.0, ox=fx, oy=fy), alpha * (.55 if c == "b" else 1), gain, ylim)

    def light(self, E, k, x, y, px, amt=1.0, rot=0.0, shear=0.0, inner=False):
        """the hero's contour: under the piece the halo, over it (inner) the light on its edge"""
        m, fx, fy, U = (self.edge if inner else self.halo)[k]
        s = px / U
        shine(E, m, aff(s, s, x, y, rot, shear, ox=fx, oy=fy), amt)

    def shadow(self, R, G, k, x, y, px, alpha=1.0, lift=0.0, ylim=H):
        m, fx, fy, U = self.sh[k]
        s = px / U
        ink(R, G, m, aff(s, s, x + lift * px * .5, y + lift * px * .16, ox=fx, oy=fy), alpha * (1 - .45 * min(1, lift * 1.6)), .04, .04, ylim, 0)

    def draw(self, R, G, c, k, x, y, px, alpha=1.0, rot=0.0, shear=0.0, gain=1.0, ylim=H, pivot=(0.0, 0.0)):
        """foot of the piece at (x, y), px = pixels per board unit"""
        lev = self.s[c, k]
        q = 0
        while q < 3 and lev[q + 1][4] >= px * .95:
            q += 1
        P, A, fx, fy, U = lev[q]
        s = px / U
        sprite(R, G, P, A, aff(s, s, x + pivot[0] * px, y + pivot[1] * px, rot, shear, ox=fx + pivot[0] * U, oy=fy + pivot[1] * U), alpha, gain, ylim)
