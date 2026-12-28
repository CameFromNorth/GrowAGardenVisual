"""Blue fire: a small fluid simulation behind a silhouette (hot gas, rising, curling, cooling), saved as strips of temperature.
.venv/bin/python fire.py portrait | run | piece  ->  art/fire_*.npz"""
import sys

import cv2
import numpy as np
from scipy import fft

from stadium import vn

cv2.setNumThreads(1)


class Gas:
    def __init__(s, h, w, seed=0):
        s.h, s.w = h, w
        s.u = np.zeros((h, w), np.float32)
        s.v = np.zeros((h, w), np.float32)
        s.T = np.zeros((h, w), np.float32)
        s.X, s.Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        ky, kx = np.fft.fftfreq(h)[:, None] * 2 * np.pi, np.fft.rfftfreq(w)[None] * 2 * np.pi
        k2 = kx ** 2 + ky ** 2
        k2[0, 0] = 1
        s.kx, s.ky, s.k2 = kx.astype(np.float32), ky.astype(np.float32), k2.astype(np.float32)
        s.r = np.random.default_rng(seed)
        s.n3 = [vn(h * 2, w, c, seed + 40 + i) for i, c in enumerate((26, 12, 6))]
        s.t = 0

    def adv(s, a, dt=1.0, sharp=False):
        """back along the flow; sharp: MacCormack, so that the licks stay crisp"""
        q = lambda f, g: cv2.remap(f, s.X - g * s.u * dt, s.Y - g * s.v * dt, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        b = q(a, 1)
        if not sharp:
            return b
        c = q(b, -1)
        d = b + .5 * (a - c)
        k = np.ones((3, 3), np.uint8)
        lo, hi = q(cv2.erode(a, k), 1), q(cv2.dilate(a, k), 1)
        return np.clip(d, lo, hi)

    def solve(s):
        U, V = fft.rfft2(s.u), fft.rfft2(s.v)
        d = (s.kx * U + s.ky * V) / s.k2
        s.u, s.v = fft.irfft2(U - s.kx * d, (s.h, s.w)).astype(np.float32), fft.irfft2(V - s.ky * d, (s.h, s.w)).astype(np.float32)

    def step(s, src, force=(0, -.42), curl=.32, c0=.012, c1=.055, drag=.985, amp=1.0):
        s.t += 1
        o = int(s.t * 1.7) % s.h
        n = .6 * s.n3[0][o:o + s.h] + .45 * s.n3[1][(o * 2) % s.h:(o * 2) % s.h + s.h] + .25 * s.n3[2][(o * 3) % s.h:(o * 3) % s.h + s.h]
        hot = src * np.clip(.62 + .75 * n * amp, 0, 1.15)
        s.T = np.maximum(s.T, hot)
        s.u += force[0] * s.T
        s.v += force[1] * s.T
        w = cv2.Sobel(s.v, cv2.CV_32F, 1, 0, scale=.125) - cv2.Sobel(s.u, cv2.CV_32F, 0, 1, scale=.125)
        a = np.abs(w)
        gx, gy = cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=.125)
        l = np.sqrt(gx * gx + gy * gy) + 1e-4
        s.u += curl * gy / l * w
        s.v -= curl * gx / l * w
        s.u *= drag
        s.v *= drag
        s.solve()
        u, v = s.adv(s.u), s.adv(s.v)
        s.T = s.adv(s.T, 1.0, True)
        s.u, s.v = u, v
        s.T = np.clip(s.T - c0 - c1 * s.T ** 3, 0, 1.2)
        e = 6
        for q in (s.u, s.v, s.T):
            q[:e] *= .7
            q[-e:] *= .7


def burn(mask, n, warm=70, sub=2, seed=0, edge=2.0, force=(0, -.3), **kw):
    """mask: silhouette 0..1, or a function of the frame that gives (silhouette, force) -> uint8 strip of temperatures"""
    f = mask if callable(mask) else (lambda i: (mask, force))
    g = Gas(*f(0)[0].shape, seed)
    out = np.zeros((n,) + f(0)[0].shape, np.uint8)
    for i in range(-warm, n):
        m, fo = f(max(0, i))
        src = np.clip(cv2.GaussianBlur(m, (0, 0), edge) * 1.6, 0, 1)
        for _ in range(sub):
            g.step(src, force=fo, **kw)
        if i >= 0:
            out[i] = np.clip(g.T, 0, 1) * 255
    return out


def loopable(a, k):
    """the last k pictures melt into the ones before the first: the strip can run round"""
    n = len(a) - k
    b = a[k:].astype(np.float32)
    for i in range(k):
        f = (i + 1) / (k + 1)
        b[n - k + i] = b[n - k + i] * (1 - f) + a[i].astype(np.float32) * f
    return b.astype(np.uint8)


def streaks(a, d, speed=9.0, fine=5.0, long=46.0, lo=.30, seed=0):
    """tongues: the gas is torn into threads along its way d"""
    n, h, w = a.shape
    d = np.array(d, float) / np.hypot(*d)
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    p, q = X * d[0] + Y * d[1], -X * d[1] + Y * d[0]
    N = np.clip(.5 + .52 * vn(1400, 1400, (long, fine), seed + 90) + .30 * vn(1400, 1400, (long * .5, fine * .5), seed + 91), 0, 1)
    out = np.empty_like(a)
    for i in range(n):
        f = cv2.remap(N, (q + 700).astype(np.float32), ((p + 700 - speed * i) % 1390).astype(np.float32), cv2.INTER_LINEAR)
        t = a[i].astype(np.float32) / 255
        out[i] = np.clip(t * (lo + (1.22 - lo) * f), 0, 1) * 255
    return out


if __name__ == "__main__":
    import time

    from low import masks
    from scene import ART
    for what in sys.argv[1:]:
        t0 = time.time()
        if what == "portrait":
            a = burn(masks("portrait"), 170, seed=3, force=(0, -.34), curl=.36, c0=.026, c1=.13, edge=1.4)
            a = loopable(streaks(a, (0, -1), 6.0, 7, 40, .42), 20)
        elif what == "run":                             # one picture for every frame of the shot
            at = masks("run")
            a = burn(at, 42, seed=8, curl=.44, c0=.020, c1=.24, edge=1.3)
            q = streaks(a, at(34)[1], 13.0, 6.5, 70, .34)
            k = np.clip((np.arange(42) - 16) / 10, 0, 1)[:, None, None]
            a = (a * (1 - k) + q * k).astype(np.uint8)
        else:
            a = {}
            for kind, m in masks("piece").items():
                a[kind] = loopable(burn(m, 60, seed=len(kind), force=(0, -.26), curl=.36, c0=.030, c1=.12, edge=1.2), 12)
        if isinstance(a, dict):
            np.savez_compressed(ART / f"fire_{what}.npz", **a)
        else:
            np.savez_compressed(ART / f"fire_{what}.npz", a=a)
        print(what, round(time.time() - t0, 1), "s")
