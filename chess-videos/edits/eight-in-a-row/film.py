"""The film: exposure flicker, halation, tone curve, grain, dust, scratches, gate weave.   grey plane L and blue light E -> uint8 RGB"""
import math

import cv2
import numba as nb
import numpy as np

import plan
from draw import H, W, jit

N = 4096


def _curve(contrast=.95):
    """film print: deep blacks, long soft shoulder; index = sqrt(linear / 2)"""
    x = (np.arange(N) / (N - 1)) ** 2 * 2
    x = np.where(x < .62, x, .62 + (1 - np.exp(-(x - .62) / .40)) * .40)          # shoulder
    v = np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 1e-9, None) ** (1 / 2.4) - .055)
    v = v + contrast * (v - .52) * v * (1 - v) * 1.15
    v = (v - .034) / (v[-1] - .034) * .985
    return (np.clip(v, 0, 1) * 255).astype(np.float32)


LUT = _curve()


@jit
def _u8(v):
    return 0 if v < 0 else 255 if v > 254.5 else int(v + .5)


@jit
def _develop(L, E, BL, BE, vig, gr, gx, gy, amp, ex, lut, hard, out):
    h, w = L.shape
    gh, gw = gr.shape
    for y in range(h):
        cy = (y - h / 2) / (h / 2)
        for x in range(w):
            cx = (x - w / 2) / (w / 2)
            v = ex * (1 - vig * (.55 * cx * cx + .75 * cy * cy * abs(cy)))
            l = max(0.0, (L[y, x] + BL[y >> 2, x >> 2] * .05) * v)
            d = lut[min(N - 1, int(math.sqrt(l * .5) * (N - 1)))]
            if hard > 0:                                # black and white, nothing in between
                q = min(1.0, max(0.0, (d - 92.0) / 34.0))
                d += hard * (q * q * (3 - 2 * q) * 246.0 - d)
            q = d / 255.0
            d += gr[(y + gy) % gh, (x + gx) % gw] * amp * (1.0 + 2.6 * q * (1 - q))
            d = 0.0 if d < 0 else 255.0 if d > 255 else d
            q = d / 255.0                               # warm where the lamp falls, cool where it does not
            t = (1 - hard) * 4 * q * (1 - q)
            dr, dg, db = d + t * (13.0 * q - 5.5), d + t * (4.0 * q - 1.0), d + t * (10.0 - 21.0 * q)
            e = max(0.0, E[y, x] + BE[y >> 2, x >> 2] * .38)
            if e > .002:
                a = min(1.0, e) ** .72
                k = min(1.0, max(0.0, (e - 1.0) / 1.5))
                r, g, b = a * (.122 + k * .75), a * (.361 + k * .58), a
                q = 1 - hard * a                        # on white paper the blue is ink, not light
                out[y, x, 0], out[y, x, 1], out[y, x, 2] = _u8(255 - (255 - dr * q) * (1 - r)), _u8(255 - (255 - dg * q) * (1 - g)), _u8(255 - (255 - db * q) * (1 - b))
            else:
                out[y, x, 0], out[y, x, 1], out[y, x, 2] = _u8(dr), _u8(dg), _u8(db)


def grain(seed=7, n=1400):
    r = np.random.default_rng(seed)
    a = r.normal(0, 1, (n, n)).astype(np.float32)
    a = .72 * cv2.GaussianBlur(a, (0, 0), .70) / .40 + .28 * cv2.GaussianBlur(r.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 1.3) / .22
    return a / a.std()


class Film:
    def __init__(self):
        self.gr = grain()
        r = np.random.default_rng(21)
        self.weave = np.stack([np.interp(np.arange(plan.NF), np.arange(0, plan.NF + 9, 3), r.normal(0, 1, (plan.NF + 11) // 3)) for _ in range(3)], 1)
        self.flick = np.interp(np.arange(plan.NF), np.arange(0, plan.NF + 5, 2), r.normal(0, 1, (plan.NF + 6) // 2))
        self.out = np.empty((H, W, 3), np.uint8)
        # scratches: (first frame, frames, x, drift, tone, width)
        self.scr, f = [], 6
        while f < plan.NF:
            self.scr.append((f, int(r.integers(4, 15)), float(r.uniform(40, W - 40)), float(r.uniform(-2.2, 2.2)), 1 if r.random() < .45 else -1, float(r.uniform(.8, 1.7))))
            f += int(r.integers(60, 170))

    def dirt(self, L, i):
        """dust and hairs on single frames, drawn into the linear picture"""
        r = np.random.default_rng(1000 + i)
        A = None
        for _ in range(int(r.poisson(.7))):
            x, y, s = r.uniform(0, W), r.uniform(0, H), r.uniform(1.2, 4.2)
            dark = r.random() < .62
            m = int(s * 7 + 6)
            x0, y0 = int(x) - m, int(y) - m
            q = np.zeros((2 * m, 2 * m), np.uint8)
            t = np.linspace(0, 2 * np.pi, 9)[:-1]
            pts = np.stack([m + s * r.uniform(.5, 1.7, 8) * np.cos(t), m + s * r.uniform(.4, 1.3, 8) * np.sin(t)], 1)
            cv2.fillPoly(q, [np.round(pts * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            self._mark(L, q, x0, y0, .05 if dark else 1.15, r.uniform(.55, .95))
        if r.random() < .10:                            # a hair
            m = 90
            q = np.zeros((2 * m, 2 * m), np.uint8)
            a, p, pts = r.uniform(0, 6.28), np.array([m, m], float), []
            k = r.uniform(-.16, .16)
            for _ in range(int(r.integers(14, 34))):
                pts.append(p.copy())
                p += 4.2 * np.array([math.cos(a), math.sin(a)])
                a += k + r.normal(0, .10)
            cv2.polylines(q, [np.round(np.array(pts) * 16).astype(np.int32)], False, 255, 2, cv2.LINE_AA, 4)
            self._mark(L, q, int(r.uniform(-m, W - m)), int(r.uniform(-m, H - m)), .05, .75)
        for f, n, x, d, tone, wd in self.scr:
            if f <= i < f + n:
                xx = x + d * (i - f) + r.normal(0, .5)
                y0, y1 = (0, H) if n > 11 else (int(H * r.uniform(0, .4)), int(H * r.uniform(.5, 1)))
                k = np.repeat(np.clip(r.normal(.7, .35, (y1 - y0 + 7) // 8), 0, 1), 8)[:y1 - y0, None] * .10
                for X in range(max(0, int(xx - 2)), min(W, int(xx + 3))):
                    c = max(0.0, 1 - abs(X + .5 - xx) / wd)
                    if c > 0:
                        a = (k[:, 0] * c).astype(np.float32)
                        L[y0:y1, X] += a * ((1.0 if tone > 0 else .02) - L[y0:y1, X])

    @staticmethod
    def _mark(L, q, x0, y0, v, a):
        h, w = q.shape
        u0, v0, u1, v1 = max(0, -x0), max(0, -y0), min(w, W - x0), min(h, H - y0)
        if u1 <= u0 or v1 <= v0:
            return
        k = q[v0:v1, u0:u1].astype(np.float32) * (a / 255)
        s = L[y0 + v0:y0 + v1, x0 + u0:x0 + u1]
        s += k * (v - s)

    def develop(self, L, E, i, ex=1.0, amp=2.2, vig=.30, weave=1.0, dirt=True, hard=0.0):
        wv = self.weave[i] * weave
        c, s = math.cos(wv[2] * .0005), math.sin(wv[2] * .0005)
        z = 1.003
        M = np.float32([[c * z, -s * z, W / 2 * (1 - c * z) + H / 2 * s * z + wv[0] * .7], [s * z, c * z, H / 2 * (1 - c * z) - W / 2 * s * z + wv[1] * .9]])
        w = lambda P: cv2.warpAffine(P, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        L, E = w(L), w(E)
        if dirt:
            self.dirt(L, i)
        BL = cv2.GaussianBlur(np.maximum(cv2.resize(L, (W // 4, H // 4), interpolation=cv2.INTER_AREA) - .55, 0), (0, 0), 9)
        S = cv2.resize(E, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        BE = .7 * cv2.GaussianBlur(S, (0, 0), 5) + .5 * cv2.GaussianBlur(S, (0, 0), 20)
        r = np.random.default_rng(5000 + i)
        _develop(L, E, BL, BE, vig, self.gr, int(r.integers(0, 1400)), int(r.integers(0, 1400)), amp, ex * (1 + .010 * self.flick[i]), LUT, hard, self.out)
        return self.out
