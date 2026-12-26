"""light and matter added to a rendered frame with its depth: haze with beams, spray, blue fire, drawn lines, tone"""
import math

import cv2
import numba as nb
import numpy as np

H0 = 1920.0


class Cam:
    def __init__(s, loc, target, hfov, w, h, roll=0.0, fstop=None, focus=None):
        s.w, s.h = w, h
        s.o = np.array(loc, float)
        f = np.array(target, float) - s.o
        s.f = f / np.linalg.norm(f)
        r = np.cross(s.f, [0, 0, 1.0])
        r /= np.linalg.norm(r)
        u = np.cross(r, s.f)
        a = math.radians(roll)
        s.r, s.u = r * math.cos(a) + u * math.sin(a), u * math.cos(a) - r * math.sin(a)
        s.k = w / 2 / math.tan(math.radians(hfov / 2))
        s.ap = (0.02025 / 2 / math.tan(math.radians(hfov / 2)) / fstop) if fstop else 0.0     # aperture diameter in units
        s.fd = float(focus) if np.isscalar(focus) else (np.linalg.norm(np.array(focus, float) - s.o) if focus is not None else 10.0)

    def p(s, P):
        """-> x, y, depth along the axis"""
        d = np.atleast_2d(np.asarray(P, float)) - s.o
        z = d @ s.f
        q = np.maximum(z, 1e-3)
        return np.c_[s.w / 2 + s.k * (d @ s.r) / q, s.h / 2 - s.k * (d @ s.u) / q, z]

    def coc(s, z):
        """blur disc radius in pixels"""
        return .5 * s.ap * np.abs(z - s.fd) / np.maximum(z, 1e-3) / s.fd * s.k

    def rays(s):
        X, Y = np.meshgrid((np.arange(s.w) + .5 - s.w / 2) / s.k, -(np.arange(s.h) + .5 - s.h / 2) / s.k)
        return s.f[None, None] + X[..., None] * s.r + Y[..., None] * s.u

    def world(s, z):
        """depth pass (Cycles: distance along the axis) -> world position per pixel"""
        return (s.o + s.rays() * np.minimum(z, 200)[..., None]).astype(np.float32)


@nb.njit(parallel=True, fastmath=True, cache=True)
def _segs(img, Z, A, B, rad, col, soft):
    """additive soft segments; A, B: (n,3) screen x, y, depth; energy = col (peak brightness at rad)"""
    h, w = Z.shape
    nt = 16
    for t in nb.prange(nt):                               # horizontal bands: no write conflicts
        y0, y1 = h * t // nt, h * (t + 1) // nt
        for i in range(len(A)):
            r = rad[i]
            R = r * 2.6 + 1
            ax, ay, bx, by = A[i, 0], A[i, 1], B[i, 0], B[i, 1]
            if min(ay, by) - R > y1 or max(ay, by) + R < y0 or A[i, 2] < .02 or B[i, 2] < .02:
                continue
            if max(ax, bx) + R < 0 or min(ax, bx) - R > w:
                continue
            ya, yb = max(y0, int(min(ay, by) - R)), min(y1, int(max(ay, by) + R) + 1)
            xa, xb = max(0, int(min(ax, bx) - R)), min(w, int(max(ax, bx) + R) + 1)
            ex, ey = bx - ax, by - ay
            l2 = ex * ex + ey * ey + 1e-9
            for y in range(ya, yb):
                for x in range(xa, xb):
                    px, py = x + .5 - ax, y + .5 - ay
                    q = min(1.0, max(0.0, (px * ex + py * ey) / l2))
                    dx, dy = px - ex * q, py - ey * q
                    d2 = (dx * dx + dy * dy) / (r * r)
                    if d2 > 6.8:
                        continue
                    z = A[i, 2] + (B[i, 2] - A[i, 2]) * q
                    o = min(1.0, max(0.0, (Z[y, x] - z) / soft[i] + .5))
                    if o <= 0:
                        continue
                    g = math.exp(-d2) * o
                    for c in range(3):
                        img[y, x, c] += col[i, c] * g


@nb.njit(parallel=True, fastmath=True, cache=True)
def _solid(img, Z, A, B, rad, col, alpha):
    """opaque soft segments (turf, soil), drawn from far to near"""
    h, w = Z.shape
    nt = 16
    for t in nb.prange(nt):
        y0, y1 = h * t // nt, h * (t + 1) // nt
        for i in range(len(A)):
            r = rad[i]
            R = r + 1.5
            ax, ay, bx, by = A[i, 0], A[i, 1], B[i, 0], B[i, 1]
            if min(ay, by) - R > y1 or max(ay, by) + R < y0 or A[i, 2] < .05 or max(ax, bx) + R < 0 or min(ax, bx) - R > w:
                continue
            ya, yb = max(y0, int(min(ay, by) - R)), min(y1, int(max(ay, by) + R) + 1)
            xa, xb = max(0, int(min(ax, bx) - R)), min(w, int(max(ax, bx) + R) + 1)
            ex, ey = bx - ax, by - ay
            l2 = ex * ex + ey * ey + 1e-9
            for y in range(ya, yb):
                for x in range(xa, xb):
                    if Z[y, x] < A[i, 2]:
                        continue
                    px, py = x + .5 - ax, y + .5 - ay
                    q = min(1.0, max(0.0, (px * ex + py * ey) / l2))
                    dx, dy = px - ex * q, py - ey * q
                    a = min(1.0, max(0.0, r - math.sqrt(dx * dx + dy * dy) + .5)) * alpha[i]
                    if a <= 0:
                        continue
                    sh = .55 + .75 * min(1.0, max(0.0, -dy / (r + .01) * .5 + .5))       # lit from above
                    for c in range(3):
                        img[y, x, c] = img[y, x, c] * (1 - a) + col[i, c] * sh * a


def matter(img, Z, cam, P0, P1, rad, col):
    a, b = cam.p(P0), cam.p(P1)
    zm = np.maximum((a[:, 2] + b[:, 2]) / 2, .02)
    r = np.broadcast_to(np.asarray(rad, float), (len(a),)) * cam.k / zm
    r2 = np.maximum(np.sqrt(r * r + (cam.coc(zm)) ** 2), .55 * cam.h / H0)
    L = np.hypot(a[:, 0] - b[:, 0], a[:, 1] - b[:, 1])
    al = np.clip((r / r2) ** 1.0 * (2 * r + .35 * L * r / r2) / (2 * r2 * .5 + L), 0, 1) if False else np.clip((r / r2) ** 2 * (1 + L / (2 * r2)) / (1 + L / (2 * r)), .0, 1)
    al = np.clip(al * 1.6, 0, 1) * np.clip((zm - .7) / .8, 0, 1)
    o = np.argsort(-zm)
    _solid(img, Z, a[o], b[o], r2[o], np.broadcast_to(np.asarray(col, float), (len(a), 3))[o].copy(), al[o])


def segments(img, Z, cam, P0, P1, rad, col, soft=.02, minpx=.75, px=False, conserve=True, near=(.25, .8)):
    """P0, P1 world ends (motion of a drop, or a line); rad in units (or pixels when px); col (n,3) or (3,)"""
    a, b = cam.p(P0), cam.p(P1)
    zm = np.maximum((a[:, 2] + b[:, 2]) / 2, .02)
    n = len(a)
    r = np.broadcast_to(np.asarray(rad, float), (n,)).copy()
    if px:
        r = r * cam.h / H0
    else:
        r = r * cam.k / zm
    c = np.broadcast_to(np.asarray(col, float), (n, 3)).copy()
    r2 = np.maximum(np.sqrt(r * r + cam.coc(zm) ** 2 * .6), minpx * cam.h / H0)
    c *= np.clip((np.minimum(a[:, 2], b[:, 2]) - near[0]) / (near[1] - near[0]), 0, 1)[:, None]
    if conserve:                                          # a blurred or sub-pixel drop gets dimmer, not bigger and as bright
        L = np.hypot(a[:, 0] - b[:, 0], a[:, 1] - b[:, 1])
        c *= ((r / r2) * ((L + r) / (L + r2)))[:, None]
    _segs(img, Z, a, b, r2, c, np.broadcast_to(np.asarray(soft, float), (n,)).copy())


@nb.njit(cache=True, fastmath=True)
def _n1(x, s):
    i = math.floor(x)
    f = x - i
    f = f * f * (3 - 2 * f)
    a = math.sin(i * 127.1 + s * 311.7) * 43758.5453
    b = math.sin((i + 1) * 127.1 + s * 311.7) * 43758.5453
    return (a - math.floor(a)) * (1 - f) + (b - math.floor(b)) * f


@nb.njit(parallel=True, fastmath=True, cache=True)
def _volume(o, D, Z, Lp, La, Lc, Lw, steps, far, time):
    h, w = Z.shape
    out = np.zeros((h, w, 3), np.float32)
    for y in nb.prange(h):
        for x in range(w):
            d = D[y, x]
            ln = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
            tm = min(Z[y, x] * ln, far)
            ux, uy, uz = d[0] / ln, d[1] / ln, d[2] / ln
            j = math.sin(x * 12.9898 + y * 78.233) * 43758.5453
            j -= math.floor(j)
            dt = tm / steps
            for i in range(steps):
                t = (i + j) * dt
                px, py, pz = o[0] + ux * t, o[1] + uy * t, o[2] + uz * t
                if pz < 0:
                    continue
                dens = .35 + 1.0 * math.exp(-pz * .35)
                dens *= .75 + .5 * _n1(px * .5 + time * .2, 3.0) * _n1(py * .45 + pz * .7, 5.0) * 2
                for l in range(len(Lp)):
                    vx, vy, vz = px - Lp[l, 0], py - Lp[l, 1], pz - Lp[l, 2]
                    r2 = vx * vx + vy * vy + vz * vz + .4
                    r = math.sqrt(r2)
                    ca = (vx * La[l, 0] + vy * La[l, 1] + vz * La[l, 2]) / r
                    if ca < Lw[l]:
                        continue
                    b = min(1.0, (ca - Lw[l]) / (.88 * (1 - Lw[l])))
                    sh = 1.0
                    if Lw[l] < .9:
                        az = math.atan2(vx * La[l, 1] - vy * La[l, 0], ca * r) * 9.0
                        el = (vz / r) * 11.0
                        sh = .30 + 1.5 * _n1(az * 1.6 + 20, l + 1.0) ** 2 * (.5 + _n1(el * 1.3 + 9, l + 7.0))
                    mu = -(ux * vx + uy * vy + uz * vz) / r          # looking into the light: haze glows
                    ph = .25 + .9 * max(0.0, mu) ** 5
                    e = b * b * sh * ph * dens / (r2 * .02 + 1.0) * dt
                    for c in range(3):
                        out[y, x, c] += e * Lc[l, c]
    return out


def volume(cam, Z, lamps, amount=.05, steps=28, far=34.0, time=0.0, scale=4):
    """lamps: [(pos, target, colour)]"""
    w, h = cam.w // scale, cam.h // scale
    c = Cam(cam.o, cam.o + cam.f, 40, w, h)
    c.r, c.u, c.k = cam.r, cam.u, cam.k * w / cam.w
    z = cv2.resize(np.minimum(Z, 200).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    Lp = np.array([l[0] for l in lamps], float)
    La = np.array([l[1] for l in lamps], float) - Lp
    La /= np.linalg.norm(La, axis=1, keepdims=True)
    v = _volume(c.o, c.rays(), z, Lp, La, np.array([l[2] for l in lamps], float), np.array([l[3] if len(l) > 3 else .15 for l in lamps], float), steps, far, time)
    v = cv2.GaussianBlur(v, (0, 0), 2.2)
    return cv2.resize(v, (cam.w, cam.h), interpolation=cv2.INTER_CUBIC) * amount


def aces(x):
    a = np.array([[.59719, .35458, .04823], [.07600, .90834, .01566], [.02840, .13383, .83777]], np.float32)
    b = np.array([[1.60475, -.53108, -.07367], [-.10208, 1.10813, -.00605], [-.00327, -.07276, 1.07602]], np.float32)
    v = np.maximum(x, 0) @ a.T
    v = (v * (v + .0245786) - .000090537) / (v * (.983729 * v + .4329510) + .238081)
    return np.clip(v @ b.T, 0, 1)


def bloom(x, amount=1.0, thr=1.0, cap=30.0):
    h, w = x.shape[:2]
    lum = x.max(2, keepdims=True)
    hi = x * np.clip((lum - thr) / np.maximum(lum, 1e-6), 0, 1)
    hi = hi * np.minimum(1, cap / np.maximum(hi.max(2, keepdims=True), 1e-6))
    out = np.zeros_like(x)
    for s, k in ((.0022, .34), (.008, .22), (.028, .15), (.085, .10)):
        f = max(1, int(s * h / 4))
        q = cv2.resize(hi, (max(8, w // f), max(8, h // f)), interpolation=cv2.INTER_AREA)
        q = cv2.GaussianBlur(q, (0, 0), s * h / f, borderType=cv2.BORDER_CONSTANT)
        out += k * cv2.resize(q, (w, h), interpolation=cv2.INTER_CUBIC)
    return x + np.maximum(out, 0) * amount


def srgb(x):
    return np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)


def grade(x, exposure=1.0, sat=1.0, tint=(1, 1, 1), lift=(0, 0, 0), vignette=.25, grain=.012, seed=0, contrast=1.0):
    h, w = x.shape[:2]
    x = x * exposure * np.array(tint, np.float32)
    if vignette:
        X, Y = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
        x = x * (1 - vignette * np.clip((X * X * .6 + Y * Y * .7), 0, 1.2) ** 1.5)[..., None].astype(np.float32)
    if contrast != 1:
        x = .18 * (np.maximum(x, 0) / .18) ** contrast
    y = aces(x)
    l = (y @ np.array([.2126, .7152, .0722], np.float32))[..., None]
    y = srgb(np.clip(l + (y - l) * sat, 0, 1)) + np.array(lift, np.float32) * (1 - l)
    if grain:
        g = np.random.default_rng(seed).normal(0, 1, (h, w)).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), .6 * h / H0 + .25)
        y = y + g[..., None] * grain * 1.6 * (1 - .6 * l)
    return (np.clip(y, 0, 1) * 255 + .5).astype(np.uint8)
