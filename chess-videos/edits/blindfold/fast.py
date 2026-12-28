"""Fast affine layers: OpenCV warps the big pictures, numba blends them into the buffer that skia draws the small things into."""
import math

import cv2
import numba as nb
import numpy as np
import skia


@nb.njit(cache=True, fastmath=True, boundscheck=False)
def _over(d, s, li, al):
    """flat rows, 16.16 fixed point; two loops the compiler can vectorize"""
    h, w = d.shape
    n = w // 4
    k = np.empty(n, np.uint32)
    for y in range(h):
        D, S = d[y], s[y]
        for x in range(n):
            k[x] = np.uint32(65536) - np.uint32(S[4 * x + 3]) * al
        for x in range(n):
            q = k[x]
            v0 = (np.uint32(S[4 * x]) * li + np.uint32(D[4 * x]) * q + np.uint32(32768)) >> np.uint32(16)
            v1 = (np.uint32(S[4 * x + 1]) * li + np.uint32(D[4 * x + 1]) * q + np.uint32(32768)) >> np.uint32(16)
            v2 = (np.uint32(S[4 * x + 2]) * li + np.uint32(D[4 * x + 2]) * q + np.uint32(32768)) >> np.uint32(16)
            D[4 * x] = min(v0, np.uint32(255))
            D[4 * x + 1] = min(v1, np.uint32(255))
            D[4 * x + 2] = min(v2, np.uint32(255))


def over(dst, src, light, alpha):
    """premultiplied src over dst (uint8 RGBA views); light scales the picture's brightness, alpha its opacity"""
    h, w = dst.shape[:2]
    d = np.lib.stride_tricks.as_strided(dst, (h, w * 4), (dst.strides[0], 1))
    _over(d, src.reshape(h, w * 4), np.uint32(round(light * alpha * 65536)), np.uint32(int(alpha * 65536 / 255)))


@nb.njit(cache=True, fastmath=True)
def accum(acc, buf):
    """sum of squares: averages light, so highlights streak like on film"""
    for y in range(acc.shape[0]):
        for x in range(acc.shape[1]):
            for c in range(3):
                v = np.float32(buf[y, x, c])
                acc[y, x, c] += v * v


@nb.njit(cache=True, fastmath=True)
def finish(acc, vig, gain, ov, grain):
    """vignette, flicker, dust and subtitles (ov: premultiplied RGBA), film grain -> uint8 RGB"""
    h, w = acc.shape[:2]
    out = np.empty((h, w, 3), np.uint8)
    for y in range(h):
        for x in range(w):
            k = vig[y, x] * gain
            q = np.float32(1) - ov[y, x, 3] / np.float32(255)
            r, g, b = acc[y, x, 0] * k * q + ov[y, x, 0], acc[y, x, 1] * k * q + ov[y, x, 1], acc[y, x, 2] * k * q + ov[y, x, 2]
            l = min(np.float32(1), max(np.float32(0), (r + g + b) / np.float32(765)))
            n = grain[y, x] * (np.float32(2.6) + np.float32(6.0) * math.sqrt(l) * (np.float32(1) - np.float32(.55) * l)) + np.float32(.5)
            for c, v in ((0, r + n), (1, g + n), (2, b + n)):
                out[y, x, c] = 0 if v < 0 else 255 if v > 255 else int(v)
    return out


def premul(a):
    k = a[..., 3:].astype(np.float32) / 255
    return np.dstack([a[..., :3] * k, a[..., 3:].astype(np.float32)]).round().astype(np.uint8)


class Layer:
    """a big picture with its half sizes"""

    def __init__(s, a, pre=False, levels=5):
        s.lv = [a if pre else premul(a)]
        s.h, s.w = a.shape[:2]
        while min(s.lv[-1].shape[:2]) > 48 and len(s.lv) < levels:
            h, w = s.lv[-1].shape[:2]
            s.lv.append(cv2.resize(s.lv[-1], (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA))

    def width(s):
        return s.w

    def height(s):
        return s.h


def put(buf, m, L, light=1.0, alpha=1.0):
    """draw layer L with skia matrix m (picture px -> buffer px)"""
    H, W = buf.shape[:2]
    a, b, tx, d, e, ty = m.getScaleX(), m.getSkewX(), m.getTranslateX(), m.getSkewY(), m.getScaleY(), m.getTranslateY()
    sc, k = math.hypot(a, d), 0
    while k < len(L.lv) - 1 and sc <= .56:
        sc *= 2
        k += 1
    src = L.lv[k]
    h, w = src.shape[:2]
    fx, fy = L.w / w, L.h / h
    a, d, b, e = a * fx, d * fx, b * fy, e * fy
    xs = (tx, tx + a * w, tx + b * h, tx + a * w + b * h)
    ys = (ty, ty + d * w, ty + e * h, ty + d * w + e * h)
    x0, x1 = max(0, math.floor(min(xs)) - 1), min(W, math.ceil(max(xs)) + 1)
    y0, y1 = max(0, math.floor(min(ys)) - 1), min(H, math.ceil(max(ys)) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    M = np.array([[a, b, tx + .5 * (a + b) - .5 - x0], [d, e, ty + .5 * (d + e) - .5 - y0]], np.float64)
    r = cv2.warpAffine(src, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    over(buf[y0:y1, x0:x1], r, float(light), float(alpha))


def surface(h, w):
    """numpy buffer + skia surface on the same memory"""
    a = np.zeros((h, w, 4), np.uint8)
    return a, skia.Surface(a, colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)


# ---- light: additive layers, light map, wipe (blindfold) ------------------------------------------------------------
@nb.njit(cache=True, fastmath=True, boundscheck=False)
def _add(d, s, k):
    """d += s * k (16.16), rows of RGBA, alpha of d untouched"""
    h, w = d.shape
    for y in range(h):
        D, S = d[y], s[y]
        for x in range(w):
            v = np.uint32(D[x]) + ((np.uint32(S[x]) * k) >> np.uint32(16))
            D[x] = min(v, np.uint32(255))


def add(dst, src, gain=1.0):
    h, w = dst.shape[:2]
    d = np.lib.stride_tricks.as_strided(dst, (h, w * 4), (dst.strides[0], 1))
    _add(d, src.reshape(h, w * 4), np.uint32(max(0, round(gain * 65536))))


def glow(buf, m, L, gain=1.0):
    """additive put()"""
    H, W = buf.shape[:2]
    a, b, tx, d, e, ty = m.getScaleX(), m.getSkewX(), m.getTranslateX(), m.getSkewY(), m.getScaleY(), m.getTranslateY()
    sc, k = math.hypot(a, d), 0
    while k < len(L.lv) - 1 and sc <= .56:
        sc *= 2
        k += 1
    src = L.lv[k]
    h, w = src.shape[:2]
    fx, fy = L.w / w, L.h / h
    a, d, b, e = a * fx, d * fx, b * fy, e * fy
    xs, ys = (tx, tx + a * w, tx + b * h, tx + a * w + b * h), (ty, ty + d * w, ty + e * h, ty + d * w + e * h)
    x0, x1 = max(0, math.floor(min(xs)) - 1), min(W, math.ceil(max(xs)) + 1)
    y0, y1 = max(0, math.floor(min(ys)) - 1), min(H, math.ceil(max(ys)) + 1)
    if x1 <= x0 or y1 <= y0 or gain <= .003:
        return
    M = np.array([[a, b, tx + .5 * (a + b) - .5 - x0], [d, e, ty + .5 * (d + e) - .5 - y0]], np.float64)
    r = cv2.warpAffine(src, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    add(buf[y0:y1, x0:x1], r, gain)


@nb.njit(cache=True, fastmath=True, boundscheck=False)
def shine(buf, lm):
    """picture times light map (float32 RGB, lower resolution, bilinear)"""
    H, W = buf.shape[:2]
    h, w = lm.shape[:2]
    fy, fx = np.float32((h - 1) / (H - 1)), np.float32((w - 1) / (W - 1))
    row = np.empty((w, 3), np.float32)
    for y in range(H):
        v = y * fy
        j = min(int(v), h - 2)
        v = v - j
        for i in range(w):
            for c in range(3):
                row[i, c] = lm[j, i, c] * (1 - v) + lm[j + 1, i, c] * v
        for x in range(W):
            u = x * fx
            i = min(int(u), w - 2)
            u = u - i
            for c in range(3):
                q = buf[y, x, c] * (row[i, c] * (1 - u) + row[i + 1, c] * u) + np.float32(.5)
                buf[y, x, c] = 255 if q > 255 else int(q)


@nb.njit(cache=True, boundscheck=False)
def wipe(a, b, x0, slant, right):
    """copy b into a on one side of a slanted edge"""
    H, W = a.shape[:2]
    for y in range(H):
        e = int(x0 + slant * (y - H / 2))
        e = 0 if e < 0 else W if e > W else e
        if right:
            a[y, e:] = b[y, e:]
        else:
            a[y, :e] = b[y, :e]


@nb.njit(cache=True, fastmath=True, boundscheck=False)
def addmask(buf, core, soft, r, g, b, kc, ks):
    """two grey maps of the buffer's size added in a colour; the core tends to white"""
    H, W = buf.shape[:2]
    for y in range(H):
        for x in range(W):
            c, s = np.float32(core[y, x]) * kc, np.float32(soft[y, x]) * ks
            if c + s < 1:
                continue
            q = buf[y, x, 0] + c * (np.float32(.55) + np.float32(.45) * r) + s * r
            buf[y, x, 0] = 255 if q > 255 else int(q)
            q = buf[y, x, 1] + c * (np.float32(.55) + np.float32(.45) * g) + s * g
            buf[y, x, 1] = 255 if q > 255 else int(q)
            q = buf[y, x, 2] + c * (np.float32(.55) + np.float32(.45) * b) + s * b
            buf[y, x, 2] = 255 if q > 255 else int(q)
