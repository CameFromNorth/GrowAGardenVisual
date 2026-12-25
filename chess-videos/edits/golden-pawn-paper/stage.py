"""Fast laying of paper cut-outs: numba kernels, mip levels, real shadows, marker strokes that are drawn, pages that rip."""
import math

import cv2
import numba as nb
import numpy as np

import paper as A
from paper import H, W, noise

jit = nb.njit(cache=True, fastmath=True, nogil=True)


@jit
def _box(h, w, M):
    x0, x1, y0, y1 = 1e9, -1e9, 1e9, -1e9
    for sx in (0.0, float(w)):
        for sy in (0.0, float(h)):
            x, y = M[0, 0] * sx + M[0, 1] * sy + M[0, 2], M[1, 0] * sx + M[1, 1] * sy + M[1, 2]
            x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
    return x0, x1, y0, y1


@jit
def _lay(I, S, M, alpha):
    """premultiplied RGBA over the picture"""
    h, w = S.shape[0], S.shape[1]
    b = _box(h, w, M)
    x0, x1, y0, y1 = max(0, int(b[0]) - 1), min(I.shape[1], int(b[1]) + 2), max(0, int(b[2]) - 1), min(I.shape[0], int(b[3]) + 2)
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
            if a < .002:
                continue
            for k in range(3):
                I[y, x, k] = I[y, x, k] * (1 - a) + alpha * (S[j, i, k] * c0 + S[j, i + 1, k] * c1 + S[j + 1, i, k] * c2 + S[j + 1, i + 1, k] * c3)


@jit
def _dark(I, S, M, alpha):
    """a shadow mask multiplies the picture"""
    h, w = S.shape
    b = _box(h, w, M)
    x0, x1, y0, y1 = max(0, int(b[0]) - 1), min(I.shape[1], int(b[1]) + 2), max(0, int(b[2]) - 1), min(I.shape[0], int(b[3]) + 2)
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
            a = alpha * ((S[j, i] * (1 - u) + S[j, i + 1] * u) * (1 - v) + (S[j + 1, i] * (1 - u) + S[j + 1, i + 1] * u) * v)
            for k in range(3):
                I[y, x, k] *= 1 - a


@jit
def _mark(I, S, T, M, upto, r, g, b_):
    """a marker stroke, drawn as far as `upto` (0..1)"""
    h, w = S.shape
    b = _box(h, w, M)
    x0, x1, y0, y1 = max(0, int(b[0]) - 1), min(I.shape[1], int(b[1]) + 2), max(0, int(b[2]) - 1), min(I.shape[0], int(b[3]) + 2)
    z = M[0, 0]
    for y in range(y0, y1):
        for x in range(x0, x1):
            sx, sy = (x + .5 - M[0, 2]) / z - .5, (y + .5 - M[1, 2]) / z - .5
            i, j = int(math.floor(sx)), int(math.floor(sy))
            if i < 0 or j < 0 or i >= w - 1 or j >= h - 1 or T[j, i] > upto:
                continue
            u, v = sx - i, sy - j
            a = (S[j, i] * (1 - u) + S[j, i + 1] * u) * (1 - v) + (S[j + 1, i] * (1 - u) + S[j + 1, i + 1] * u) * v
            I[y, x, 0] += a * (r - I[y, x, 0])
            I[y, x, 1] += a * (g - I[y, x, 1])
            I[y, x, 2] += a * (b_ - I[y, x, 2])


@jit
def finish(I, V, G, gx, gy, ex, out):
    h, w = I.shape[0], I.shape[1]
    n = G.shape[0]
    for y in range(h):
        for x in range(w):
            k, q = V[y, x] * ex * 255.0, G[(y + gy) % n, (x + gx) % n]
            for c in range(3):
                v = I[y, x, c] * k + q
                out[y, x, c] = 0 if v < 0 else 255 if v > 255 else int(v + .5)


class Cut:
    """a piece of paper: rgb 0..255 and matte, foot = its anchor in px"""

    def __init__(self, rgb, a, foot=None, soft=7.0, levels=3):
        m = 3
        rgb = cv2.copyMakeBorder(np.asarray(rgb, np.float32), m, m, m, m, cv2.BORDER_REPLICATE)
        a = cv2.copyMakeBorder(np.asarray(a, np.float32), m, m, m, m, cv2.BORDER_CONSTANT, value=0)
        h, w = a.shape
        self.foot = (w / 2, h / 2) if foot is None else (foot[0] + m, foot[1] + m)
        q = np.dstack([rgb / 255 * a[..., None], a]).astype(np.float32)
        self.lev = [np.ascontiguousarray(q)]
        for _ in range(levels - 1):
            q = self.lev[-1]
            q = q[:q.shape[0] // 2 * 2, :q.shape[1] // 2 * 2]
            self.lev.append(np.ascontiguousarray(cv2.resize(q, (q.shape[1] // 2, q.shape[0] // 2), interpolation=cv2.INTER_AREA)))
        self.k, self.pad = 4, int(soft * 9 / 4) + 2      # shadows at a quarter of the size
        s = cv2.copyMakeBorder(cv2.resize(a, (max(2, w // 4), max(2, h // 4)), interpolation=cv2.INTER_AREA), *[self.pad] * 4, cv2.BORDER_CONSTANT, value=0)
        self.sh = [np.ascontiguousarray(cv2.GaussianBlur(s, (0, 0), soft * f / 4)) for f in (.55, 2.6)]
        self.kx, self.ky = w / max(2, w // 4), h / max(2, h // 4)

    def lay(self, I, x, y, s=1.0, rot=0.0, lift=0.0, alpha=1.0, shadow=1.0, unit=1.0):
        """lift 0 = stuck down, 1 = held well above the page; unit = size of the shadow's throw"""
        c, q = math.cos(math.radians(rot)) * s, math.sin(math.radians(rot)) * s
        fx, fy = self.foot
        if shadow:
            for S, d, k in ((self.sh[0], 3.5 + 20 * lift, .50 * (1 - .55 * lift)), (self.sh[1], 8 + 46 * lift, .42 * (1 - .25 * lift))):
                a, b = c * self.kx, q * self.ky
                e, f = q * self.kx, c * self.ky
                ox, oy = fx / self.kx + self.pad, fy / self.ky + self.pad
                _dark(I, S, np.array([[a, -b, x + d * unit * .8 - a * ox + b * oy], [e, f, y + d * unit - e * ox - f * oy]]), k * alpha * shadow)
        n = 0
        while n < len(self.lev) - 1 and s * 2 ** n < .62:
            n += 1
        t = 2 ** n
        _lay(I, self.lev[n], np.array([[c * t, -q * t, x - c * fx + q * fy], [q * t, c * t, y - q * fx - c * fy]]), alpha)


class Stroke:
    """a felt marker, chisel tip, slightly dry; pts in board or page px"""

    def __init__(self, pts, wd, col, seed=1, k=2, dry=.5):
        self.col, self.k = [v / 255 for v in col], k
        p = np.array(pts, np.float32)
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        n = max(8, int(d[-1] / 2))
        s = np.linspace(0, d[-1], n)
        x, y = (np.interp(s, d, p[:, i]) for i in (0, 1))
        sm = min(7.0, n / 12)
        x, y = (cv2.GaussianBlur(np.r_[2 * v[0] - v[20:0:-1], v, 2 * v[-1] - v[-2:-22:-1]].astype(np.float32)[None], (0, 0), sm)[0, 20:-20] if n > 45 else v for v in (x, y))
        m = wd + 6
        self.x0, self.y0 = float(x.min() - m), float(y.min() - m)
        w, h = int((x.max() - x.min() + 2 * m) * k), int((y.max() - y.min() + 2 * m) * k)
        a, T = np.zeros((h, w), np.uint8), np.full((h, w), 2.0, np.float32)
        q = 1 + .10 * noise(1, n, seed, 60, 3)[0]
        for i in range(n - 1):
            c, c2 = (np.array([(x[j] - self.x0) * k, (y[j] - self.y0) * k]) for j in (i, i + 1))
            e = np.array([math.cos(-.7), math.sin(-.7)]) * wd / 2 * q[i] * k
            hull = cv2.convexHull(np.float32([c - e, c + e, c2 + e, c2 - e]))
            t = np.zeros((h, w), np.uint8) if False else None
            for M, v in ((a, 255),):
                cv2.fillConvexPoly(M, (hull * 16).astype(np.int32), v, cv2.LINE_AA, 4)
                cv2.circle(M, tuple(int(v_ * 16) for v_ in c), int(wd * .30 * q[i] * 16 * k), v, -1, cv2.LINE_AA, 4)
        for i in range(n - 2, -1, -1):                  # when the pen is where: the earliest moment wins
            c, c2 = (np.array([(x[j] - self.x0) * k, (y[j] - self.y0) * k]) for j in (i, i + 1))
            e = np.array([math.cos(-.7), math.sin(-.7)]) * (wd / 2 * q[i] + 2) * k
            cv2.fillConvexPoly(T, (cv2.convexHull(np.float32([c - e, c + e, c2 + e, c2 - e])) * 16).astype(np.int32), i / n, cv2.LINE_8, 4)
            cv2.circle(T, tuple(int(v) for v in c), int((wd * .30 * q[i] + 2) * k), i / n, -1)
        a = a.astype(np.float32) / 255 * .97
        self.a = np.ascontiguousarray(a * (1 - dry * .5 * np.clip(noise(h, w, seed + 4, 8, 2) - 1.0, 0, 1)).astype(np.float32))
        self.T = T

    def draw(self, I, upto, pt, z):
        if upto > 0:
            x, y = pt(self.x0, self.y0)
            s = z / self.k
            _mark(I, self.a, self.T, np.array([[s, 0, x], [0, s, y]]), min(1.0, upto), *self.col)


def rip(img, x0, x1, seed, fibre=20):
    """a full page (0..255) torn from top (x0) to bottom (x1) -> left and right half"""
    y, x = np.mgrid[:H, :W].astype(np.float32)
    j = 30 * noise(1, H, seed, 260, 3)[0] + 9 * noise(1, H, seed + 1, 40, 4)[0]
    d = x - (x0 + (x1 - x0) * y / H + j[:, None])
    f = fibre * (1 + .5 * noise(H, W, seed + 2, 30, 3))
    out = []
    for s, w in ((-1, 1.0), (1, .45)):
        a = np.clip(s * d + .5 + (f * .6 if s < 0 else 0), 0, 1)
        e = np.clip(1 - (s * d + (f * .6 if s < 0 else 0) - f * w) / 2, 0, 1)[..., None]
        out.append(Cut(img * (1 - e) + (249 + 3 * noise(H, W, seed + 3, 8, 2)[..., None]) * e, a, (W * (.0 if s < 0 else 1.0), H * .5), soft=16, levels=1))
    return out
