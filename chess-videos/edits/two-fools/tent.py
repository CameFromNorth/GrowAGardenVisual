"""What is behind the board: the canvas of the tent in the dark, the cone of the lamp, the dust in it."""
import math

import cv2
import numpy as np

import plan as P
from draw import H, W, jit

AX, AY = 540.0, -430.0                                  # the top of the tent, above the picture
STEP = math.radians(10.4)                               # width of one stripe seen from there
h2, w2 = H // 2, W // 2


@jit
def _canvas(R, G, N, shift, z, oy, lo, glow):
    """half size; stripes, folds and stains turn together, the light on them stays"""
    h, w = R.shape
    nh, nw = N.shape
    for y in range(h):
        for x in range(w):
            X, Y = (x * 2 + 1 - 540.0) / z + 540.0, (y * 2 + 1 + oy - 400.0) / z + 400.0
            dx, dy = X - AX, Y - AY
            r = math.sqrt(dx * dx + dy * dy)
            f = math.atan2(dx, dy) / STEP + shift
            i = math.floor(f)
            u = f - i
            e = min(.5, 2.4 / (r * STEP))               # soft edge of a stripe
            s = 1.0 if i % 2 == 0 else 0.0
            if u < e:
                s = s * (.5 + .5 * u / e) + (1 - s) * (.5 - .5 * u / e)
            elif u > 1 - e:
                s = s * (.5 + .5 * (1 - u) / e) + (1 - s) * (.5 - .5 * (1 - u) / e)
            # folds: every breadth of canvas sags between its seams, smaller pleats open towards the bottom
            k = min(1.0, max(0.0, (r - 350) / 1500.0))
            p = f * 6.283185
            c = .30 * math.cos(p) + k * (.34 * math.sin(3 * p + 1.1 + .8 * math.sin(p * .37 + r * .0011)) + .22 * math.sin(7 * p + 2.0 + 1.3 * math.sin(p * .23) + r * .0016))
            q = N[int(r * .35) % nh, int(f * 64 + 4096) % nw]
            c = 1 + .80 * c + .20 * q
            c *= 1 - .55 * math.exp(-(min(u, 1 - u) * r * STEP / 5.0) ** 2)                 # seam
            l = lo + glow * math.exp(-(dx / 560.0) ** 2 - ((Y - 60) / 620.0) ** 2)
            c = max(0.0, c) * l
            R[y, x] = c * (.0075 + .092 * s)
            G[y, x] = c * (.0062 - .0045 * s)


@jit
def _cone(A, N, ax, ay, bx, by, r0, r1, k, t):
    """light in the air between the lamp (ax, ay) and a pool of radius r1 round (bx, by), half size"""
    h, w = A.shape
    nh, nw = N.shape
    L = by - ay
    for y in range(h):
        for x in range(w):
            X, Y = x * 2 + 1.0, y * 2 + 1.0
            v = (Y - ay) / L
            if v <= 0 or v > 1.35:
                continue
            c, r = ax + (bx - ax) * v, r0 + (r1 - r0) * v
            d = abs(X - c) / r
            if d > 1.5:
                continue
            e = min(1.0, max(0.0, (1.12 - d) / .34))
            e = e * e * (3 - 2 * e) * (.72 + .28 * d * d)
            g = math.exp(-1.5 * v) * (1 if v < .92 else math.exp(-((v - .92) / .13) ** 2))
            n = 1 + .30 * N[int(Y * .28 - t * 7 + 4096) % nh, int(X * .20 + t * 11 + 4096) % nw]
            A[y, x] += k * e * g * n


class Tent:
    def __init__(self):
        from board import noise_tile
        self.N = noise_tile(9, 512, ((2, .5), (9, .8), (34, 1.0))).astype(np.float32)
        self.S = noise_tile(10, 512, ((14, .5), (40, 1.0))).astype(np.float32)
        self.r, self.g, self.a = (np.zeros((h2, w2), np.float32) for _ in range(3))
        q = np.random.default_rng(4)
        n = 120                                         # dust: place, drift, size, tone
        self.d = np.stack([q.uniform(0, W, n), q.uniform(0, H, n), q.normal(10, 14, n), q.normal(9, 12, n), 1.0 + 4.6 * q.random(n) ** 3.2, q.uniform(.35, 1, n), q.uniform(0, 6.28, n)], 1)
        self.up = lambda A: cv2.resize(A, (W, H), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def shift(b):
        """one stripe per bar, a slow turn that starts with the bar"""
        k = math.floor(b / 3)
        u = min(1.0, max(0.0, (b / 3 - k) / .72))
        return k + u * u * (3 - 2 * u)

    def canvas(self, R, G, b, z=1.0, oy=0.0, lo=.16, glow=1.0):
        _canvas(self.r, self.g, self.N, self.shift(b), z, oy, lo, glow)
        R[:], G[:] = self.up(self.r), self.up(self.g)

    def air(self, R, G, t, cones, dust=1.0, front=None):
        """cones = [(foot x, foot y, radius there, strength)]"""
        self.a[:] = 0
        for bx, by, r1, k in cones:
            _cone(self.a, self.S, 540.0, -330.0, bx, by, 26.0, r1, k, t)
        base = self.a.copy()
        for x, y, vx, vy, s, l, f in self.d:            # dust shines where the light is
            X, Y = (x + vx * t + 9 * math.sin(.9 * t + f)) % W / 2, (y + vy * t + 7 * math.sin(1.1 * t + 2 * f)) % H / 2
            i, j = int(X), int(Y)
            k = float(base[min(h2 - 1, j), min(w2 - 1, i)])
            if k < .002:
                continue
            m = int(s * 1.6 + 3)
            x0, x1, y0, y1 = max(0, i - m), min(w2, i + m + 1), max(0, j - m), min(h2, j + m + 1)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            q = np.hypot(xx - X, yy - Y)
            g = np.exp(-(q / (.62 * s)) ** 2) if s < 2.4 else np.clip((s * .8 - q) / 1.2 + .5, 0, 1) * .16      # near ones are out of focus
            self.a[y0:y1, x0:x1] += (g * k * l * 5.5 * dust * (.7 + .3 * math.sin(3 * t + f))).astype(np.float32)
        a = self.up(self.a)
        if front is not None:                           # most of the light in the air is behind what stands in front
            a = a * (1 - .85 * front)
        R += a
        G += a * .97
