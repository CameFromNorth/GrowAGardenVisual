"""Drawing in linear light: two float32 planes (red, green = blue), numba kernels, tight lower-case type, piece sprites."""
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numba as nb
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import plan

HERE = Path(__file__).resolve().parent
FONT = str(HERE / "fonts/InterTight-VF.ttf")
W, H = plan.W, plan.H
BLACK_INK, RED_INK, WHITE_INK = (.022, .022), (.60, .012), (.93, .93)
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
                G[y, x] = G[y, x] * (1 - a) + p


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


def aff(sx, sy, x, y, rot=0.0, shear=0.0, ox=0.0, oy=0.0):
    """source point (ox, oy) goes to (x, y); scale, then shear (x += shear * height above the anchor), then rotation"""
    c, s = math.cos(rot), math.sin(rot)
    a, b, d, e = sx, -shear * sy, 0.0, sy
    m00, m01, m10, m11 = c * a - s * d, c * b - s * e, s * a + c * d, s * b + c * e
    return np.array([[m00, m01, x - m00 * ox - m01 * oy], [m10, m11, y - m10 * ox - m11 * oy]], np.float64)


# ---- type -----------------------------------------------------------------------------------------------------------------
@lru_cache(None)
def font(size, wght=800):
    f = ImageFont.truetype(FONT, size)
    f.set_variation_by_axes([wght])
    return f


@lru_cache(None)
def gap(a, b, wght=800, n=200):
    """smallest distance of two neighbouring letters at natural spacing, in units of the size"""
    f, out = font(n, wght), []
    for c in (a, b):
        im = Image.new("L", (3 * n, 2 * n), 0)
        ImageDraw.Draw(im).text((n, int(1.2 * n)), c, font=f, fill=255, anchor="ls")
        out.append(np.asarray(im) > 90)
    A = np.where(out[0].any(1), 3 * n - 1 - out[0][:, ::-1].argmax(1), -10 ** 6)
    B = np.where(out[1].any(1), out[1].argmax(1), 10 ** 6)
    r = int(.03 * n)
    near = np.array([B[max(0, y - r):y + r + 1].min() for y in range(len(B))])
    return float((near - A).min() + f.getlength(a + b) - f.getlength(b)) / n


TIGHT = .020                                            # what stays between two letters at least, in units of the size


@lru_cache(None)
def line(text, size, wght=800, track=-.045, ss=2):
    """mask of one line at ss x size, plus the x offset of every glyph; anchor = left end of the baseline -> (mask, ox, oy, width px, ss)"""
    f = font(size * ss, wght)
    x, xs = 0.0, []
    for i, c in enumerate(text):
        xs.append(x)
        k = f.getlength(text[i:i + 2]) - f.getlength(text[i + 1:i + 2]) if i + 1 < len(text) else f.getlength(c)
        q = track
        if i + 1 < len(text) and " " not in text[i:i + 2]:
            q = max(q, TIGHT + (.028 if size < 80 else 0) - gap(c, text[i + 1], wght))
        elif i + 1 == len(text):
            q = 0
        x += k + q * size * ss
    pad, asc, dsc = int(.12 * size * ss), int(.98 * size * ss), int(.32 * size * ss)
    im = Image.new("L", (int(x) + 2 * pad, asc + dsc), 0)
    d = ImageDraw.Draw(im)
    for c, q in zip(text, xs):
        d.text((pad + q, asc), c, font=f, fill=255, anchor="ls")
    return np.asarray(im, np.float32) / 255, pad, asc, x / ss, ss


def width(text, size, wght=800, track=-.045):
    return line(text, size, wght, track)[3]


@lru_cache(None)
def fit(text, wide, most):
    """largest size up to most at which the line is at most wide"""
    return min(most, int(200 * wide / width(text, 200)))


@lru_cache(64)
def smear(text, size, wght, track, k):
    m, ox, oy, w, ss = line(text, size, wght, track)
    return cv2.blur(cv2.copyMakeBorder(m, 0, 0, k, k, cv2.BORDER_CONSTANT, value=0), (k, 1)), ox + k, oy, w, ss


def text(R, G, s, x, y, size, col=BLACK_INK, alpha=1.0, rot=0.0, wght=800, track=-.045, zoom=1.0, vx=0.0, ylim=H, over=False):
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
    """w, b, r sprites as mip levels, and their shadows.  w has a thin dark contour, b a thin light keyline"""
    LINE = dict(w=(.018, .020, .92), b=(.026, .93, .95), r=None)        # width in units, tone, strength

    def __init__(self, gain=dict(w=2.35, b=1.05, r=1.0)):
        self.s, self.sh = {}, {}
        for c in "wbr":
            for k in KIND.values():
                p = plan.MODEL / f"sprites/{c}_{k}_c.png"
                a = cv2.imread(str(p)[:-4] + "_m.png", -1).astype(np.float32) / 255
                fx, fy, U = np.load(str(p)[:-4] + ".npy")
                l = load(p) * gain[c]
                if c == "w":                            # bright body, firm modelling: shoulder on top, darker towards the edge
                    l = np.where(l < .55, l * (.55 + .45 * l / .55), l)
                    l = np.where(l > .80, .80 + (1 - np.exp(-(l - .80) / .50)) * .50, l)
                    d = cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5)
                    l = l * (1 - .50 * np.exp(-(d / (.016 * U)) ** 1.5))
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
            self.sh[k] = (np.maximum(np.clip(out, 0, 1) * .80, foot * .90).astype(np.float32), fx, fy, U)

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


# ---- masks on a wall seen by a camera ---------------------------------------------------------------------------------------
@jit
def _ink_h(R, G, A, Q, occ, alpha, r, g, over, x0, x1, y0, y1):
    """mask A on a plane; Q maps screen px to mask px (homography); occ = matte of what stands in front"""
    for y in range(y0, y1):
        for x in range(x0, x1):
            X, Y = x + .5, y + .5
            w = Q[2, 0] * X + Q[2, 1] * Y + Q[2, 2]
            a = _bil(A, (Q[0, 0] * X + Q[0, 1] * Y + Q[0, 2]) / w - .5, (Q[1, 0] * X + Q[1, 1] * Y + Q[1, 2]) / w - .5) * alpha * (1 - occ[y, x])
            if a > .002:
                if over:
                    R[y, x] += a * (r - R[y, x])
                    G[y, x] += a * (g - G[y, x])
                else:
                    R[y, x] *= 1 - a * (1 - r)
                    G[y, x] *= 1 - a * (1 - g)


def on_plane(R, G, A, P2S, ppu, x, z, occ, ox=0, oy=0, alpha=1.0, col=BLACK_INK, over=0):
    """mask pixel (ox, oy) sits at plane point (x, z), ppu mask px per unit; P2S = homography plane -> screen"""
    S = np.array([[1 / ppu, 0, x - ox / ppu], [0, -1 / ppu, z + oy / ppu], [0, 0, 1.0]])
    M = P2S @ S
    h, w = A.shape
    c = M @ np.array([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1.0]])
    c = c[:2] / c[2]
    x0, x1, y0, y1 = max(0, int(c[0].min()) - 1), min(W, int(c[0].max()) + 2), max(0, int(c[1].min()) - 1), min(H, int(c[1].max()) + 2)
    if x1 > x0 and y1 > y0:
        _ink_h(R, G, A, np.linalg.inv(M), occ, alpha, col[0], col[1], over, x0, x1, y0, y1)


def text_on(R, G, s, P2S, x, z, size, occ, col=BLACK_INK, alpha=1.0, vx=0.0, wght=800, track=-.045, px=300, over=0):
    """a line of type on a plane; (x, z) left end of the baseline, size in units; vx in units per frame"""
    k = int(abs(vx) / size * px * 1.1)
    if k > 5:
        k = max(7, k // 8 * 8)
        m, ox, oy, w, ss = smear(s, px, wght, track, k)
    else:
        m, ox, oy, w, ss = line(s, px, wght, track)
    on_plane(R, G, m, P2S, px * ss / size, x, z, occ, ox, oy, alpha, col, over)
