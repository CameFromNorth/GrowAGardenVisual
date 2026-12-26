"""Fire and smoke, all of it computed: candle flames, a crown of fire, embers, threads of smoke.  Everything adds light to linear RGB."""
import math

import cv2
import numba as nb
import numpy as np

jit = nb.njit(cache=True, fastmath=True, nogil=True)


@jit
def _n1(x, s):
    """smooth 1D noise, -1..1"""
    i = math.floor(x)
    f = x - i
    f = f * f * (3 - 2 * f)
    a = math.sin((i + s * 17.13) * 127.1) * 43758.5453
    b = math.sin((i + 1 + s * 17.13) * 127.1) * 43758.5453
    a, b = a - math.floor(a), b - math.floor(b)
    return 2 * (a + (b - a) * f) - 1


@jit
def _n2(x, y, s):
    i, j = math.floor(x), math.floor(y)
    f, g = x - i, y - j
    f, g = f * f * (3 - 2 * f), g * g * (3 - 2 * g)

    def h(a, b):
        q = math.sin(a * 127.1 + b * 311.7 + s * 74.7) * 43758.5453
        return q - math.floor(q)
    return 2 * ((h(i, j) * (1 - f) + h(i + 1, j) * f) * (1 - g) + (h(i, j + 1) * (1 - f) + h(i + 1, j + 1) * f) * g) - 1


@jit
def flame(D, x0, y0, h, w, lean, t, seed, power, detail, warm=0.0):
    """one candle flame: foot at (x0, y0), h px high, w px half width, lean = sideways shift of the tip in heights.
    D: linear RGB picture, light is added"""
    if power <= .003 or h < 2 or w < .4:
        return
    H, W = D.shape[0], D.shape[1]
    ext = abs(lean) * h + w * 1.9 + 3
    xa, xb = max(0, int(x0 - ext)), min(W, int(x0 + ext) + 1)
    ya, yb = max(0, int(y0 - h * 1.12)), min(H, int(y0 + h * .10) + 2)
    for y in range(ya, yb):
        v = (y0 - y - .5) / h                           # 0 at the foot, 1 at the tip
        vv = max(0.0, v)
        sway = (.055 * _n1(vv * 1.6 - t * 1.9, seed) + .030 * _n1(vv * 3.4 - t * 3.6, seed + 3)) * vv
        cx = x0 + (lean * vv ** 1.7 + sway) * h
        # teardrop: round foot, belly at a quarter of the height, long tip
        vq = max(0.0, min(1.0, (v + .055) / 1.055))
        prof = 1.72 * vq ** .52 * (1 - vq) ** .92 * (1 + .55 * vq)
        hw = w * min(1.0, prof) * (1 + .10 * _n1(vv * 4.2 - t * 3.0, seed + 7) * vv)
        if hw < .25:
            continue
        for x in range(xa, xb):
            q = (x + .5 - cx) / hw
            a = abs(q)
            if a > 1.75:
                continue
            if detail > 0:
                a += detail * .10 * _n2(q * 1.5 + seed, v * 5 - t * 3.2, seed)
            edge = 1.0 / (1.0 + math.exp((a - .86) * (7.0 + min(9.0, hw * .22))))            # soft outer skin
            if edge < .004:
                continue
            core = max(0.0, 1 - (a / .80) ** 2)
            up = min(1.0, max(0.0, (v - .05) / .30))    # the wick end is dim and transparent
            tip = 1 - max(0.0, (v - .62) / .42) * .55
            hot = core ** 1.1 * (.22 + .78 * up) * tip
            r = edge * (.42 + .62 * up) + hot * 2.2
            g = edge * (.105 + .17 * up) + hot * 1.28
            b = edge * .014 + hot * hot * .62
            low = max(0.0, 1 - vv / .20) * edge * (1 - .6 * core)                             # the blue skirt, hardly visible
            D[y, x, 0] += r * power
            D[y, x, 1] += g * power * (1 - .20 * warm)
            D[y, x, 2] += (b * (1 - .55 * warm) + low * .05) * power


@jit
def glow(D, x0, y0, rad, r, g, b):
    """a round, soft light in the air"""
    H, W = D.shape[0], D.shape[1]
    for y in range(max(0, int(y0 - rad)), min(H, int(y0 + rad) + 1)):
        for x in range(max(0, int(x0 - rad)), min(W, int(x0 + rad) + 1)):
            q = ((x - x0) ** 2 + (y - y0) ** 2) / (rad * rad)
            if q < 1:
                k = (1 - q) ** 3 / (1 + 14 * q)
                D[y, x, 0] += r * k
                D[y, x, 1] += g * k
                D[y, x, 2] += b * k


@jit
def comet(D, X, Y, r0, t, power):
    """fire that flies: X, Y = its way, head first; r0 = radius of the head"""
    n = len(X)
    for k in range(n - 1, -1, -1):
        u = k / (n - 1)
        r = r0 * (1 - u) ** .75 * (1 + .16 * _n1(t * 9 + k * .23, 4.0)) + 3
        nx, ny = (Y[min(n - 1, k + 1)] - Y[max(0, k - 1)]), -(X[min(n - 1, k + 1)] - X[max(0, k - 1)])
        d = math.sqrt(nx * nx + ny * ny) + 1e-6
        w = r0 * .55 * u ** 1.2 * _n1(k * .16 - t * 7, 9.0)
        x, y = X[k] + nx / d * w, Y[k] + ny / d * w
        p = power * (1 - u) ** 1.1 * 15.0 / n
        glow(D, x, y, r * 2.0, 2.3 * p, 1.35 * p * (1 - .55 * u), .60 * p * (1 - u) ** 2)
    glow(D, X[0], Y[0], r0 * 2.1, 2.2 * power, 1.7 * power, 1.0 * power)


def smoke(M, x0, y0, age, life, size, seed, wind=0.0, strands=2):
    """thread of smoke that a dead wick leaves; M: coverage 0..1 (its own, coarser picture), size = px it climbs in the end"""
    u = age / life
    if not 0 <= u < 1:
        return
    r = np.random.default_rng(seed)
    ph = r.uniform(0, 6.28, (strands, 4))
    n = 46
    s = np.linspace(0, 1, n)
    climb = size * (1 - (1 - u) ** 1.7)
    base = size * max(0.0, u - .42) * .9                # the thread lets go of the wick
    y = y0 - base - (climb - base) * s
    H = (y0 - y) / size
    for k in range(strands):
        a, b, c, d = ph[k]
        amp = size * (.018 + .17 * H ** 1.35)
        x = x0 + amp * (.62 * np.sin(H * 9.5 - age * 3.1 + a) + .38 * np.sin(H * 17 - age * 4.7 + b)) * np.minimum(1, H * 5) + wind * size * H ** 1.4 + (k - (strands - 1) / 2) * size * .05 * H
        wd = size * (.010 + .040 * H * (1 + u))
        al = (1 - u) ** 1.25 * np.minimum(1, s * 9 + .25) * (1 - s ** 3) * (.80 - .42 * np.minimum(1, H))
        lay = np.zeros_like(M)
        for i in range(n - 1):
            cv2.line(lay, (int(x[i] * 16), int(y[i] * 16)), (int(x[i + 1] * 16), int(y[i + 1] * 16)), float(al[i]), max(1, int(round(wd[i]))), cv2.LINE_AA, 4)
        np.maximum(M, lay, out=M)


def embers(D, x0, y0, t, n, seed, spread, rise, power, life=1.6):
    """sparks that climb and go out"""
    r = np.random.default_rng(seed)
    H, W = D.shape[:2]
    for k in range(n):
        o, sp, ph, a, sz = r.uniform(0, life), r.uniform(.55, 1.3), r.uniform(0, 6.28), r.uniform(-1, 1), r.uniform(1.2, 2.9)
        u = ((t + o) % life) / life
        x = x0 + spread * a * (.4 + .8 * u) + 16 * math.sin(t * 2.2 * sp + ph) * u
        y = y0 - rise * sp * u
        p = power * (1 - u) ** 1.5 * min(1, u * 8)
        if p > .01 and 3 < x < W - 3 and 3 < y < H - 3:
            glow(D, x, y, sz * 3.2, 1.6 * p, .62 * p, .14 * p)


@jit
def band(D, x0, y0, w, q, th, t, r, g, b, front):
    """the burning rim of the crown: half an ellipse, w wide, squashed by q, th thick"""
    H, W = D.shape[0], D.shape[1]
    e = th * 3.2
    for y in range(max(0, int(y0 - w * q - e * 1.6)), min(H, int(y0 + w * q + e) + 1)):
        for x in range(max(0, int(x0 - w - e)), min(W, int(x0 + w + e) + 1)):
            u = (x + .5 - x0) / w
            if abs(u) >= 1.02:
                continue
            s = math.sqrt(max(0.0, 1 - u * u))
            yy = y0 + (w * q * s if front else -w * q * s)
            d = (y + .5 - yy) / th
            d = d * 1.0 if d > 0 else d * (.52 + .20 * _n2(x * .035, t * 3.0, 3.0))                  # it licks upwards
            k = math.exp(-d * d) * (1 + .22 * _n2(x * .02, t * 2.4, 8.0)) * min(1.0, (1.02 - abs(u)) / .10)
            if k > .004:
                D[y, x, 0] += r * k
                D[y, x, 1] += g * k ** 1.25
                D[y, x, 2] += b * k ** 2.0


def crown(D, x0, y0, g, w, h, t, power=1.0, h0=0.0):
    """the pawn's flame (wick at x0, y0) opens into a queen's crown of fire: a burning ring with tall points that lean outwards.
    g = 0..1; w = half width of the ring, h = height of the points"""
    e = lambda u: (lambda v: v * v * (3 - 2 * v))(max(0.0, min(1.0, u)))
    a = e(g * 1.25)                                     # the ring opens
    b = e((g - .12) / .88)                              # the points rise
    R, q = w * (.10 + .90 * a), .150
    yy = y0 - h * .17 * a
    n = 9
    fl = []
    for k in range(2 * n):
        th = math.pi / 2 + math.pi * k / n
        c, s, tall = math.cos(th), math.sin(th), k % 2 == 0
        hh = h * (b if tall else .46 * b) * (1.0 + .05 * _n1(t * 2.1, 30.0 + k))
        fl.append((s, c, hh, tall, k))
    on = e((a - .12) / .5)                              # the rim glows only once there is a ring
    tk = min(1.0, R / 110.0)
    if on > .01:
        band(D, x0, yy, R, q, (9.0 + .022 * w) * tk, t, .9 * on * power, .42 * on * power, .12 * on * power, False)
    m = (h0 or h * .8) * (1 - a) + h * .52 * a          # his own flame stays in the middle
    for s, c, hh, tall, k in sorted(fl):
        if s >= -1e-6 and m:
            flame(D, x0, y0 + h * .03, m, m * .155, .03 * math.sin(t * 2.3), t, 3.0, .92 * power, .8)
            m = 0
        if hh > 4:
            p = power * (.92 if s >= -1e-6 else .58)
            flame(D, x0 + c * R, yy + s * q * R + hh * .05, hh, hh * (.128 if tall else .20) * (.80 + .20 * abs(s)), c * .40, t * 1.05 + k * .37, 11.0 + k, p, .6)
    if on > .01:
        band(D, x0, yy, R, q, (11.0 + .030 * w) * tk, t + 2.0, 2.3 * on * power, 1.25 * on * power, .42 * on * power, True)
