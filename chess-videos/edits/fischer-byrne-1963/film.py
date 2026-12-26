"""The film: exposure flicker, halation, tone curve, grain, dust, scratches, gate weave.   linear planes -> uint8 RGB"""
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
def _develop(R, G, B, BL, vig, gr, gx, gy, amp, ex, lut, tint, out):
    h, w = R.shape
    gh, gw = gr.shape
    for y in range(h):
        cy = (y - h / 2) / (h / 2)
        for x in range(w):
            cx = (x - w / 2) / (w / 2)
            v = ex * (1 - vig * (.55 * cx * cx + .75 * cy * cy * abs(cy)))
            bl = BL[y >> 2, x >> 2] * .05
            n = gr[(y + gy) % gh, (x + gx) % gw]
            for c in range(3):
                l = (R[y, x] if c == 0 else G[y, x] if c == 1 else B[y, x]) + bl
                l = max(0.0, l * v) * .5
                d = lut[min(N - 1, int(math.sqrt(l) * (N - 1)))]
                q = d / 255.0
                d += n * amp * (1.0 + 2.6 * q * (1 - q)) + tint[c]
                out[y, x, c] = 0 if d < 0 else 255 if d > 255 else int(d + .5)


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
        self.scr, f = [], 120                           # none in the first pictures
        while f < plan.NF:
            self.scr.append((f, int(r.integers(4, 15)), float(r.uniform(40, W - 40)), float(r.uniform(-2.2, 2.2)), 1 if r.random() < .45 else -1, float(r.uniform(.8, 1.7))))
            f += int(r.integers(26, 75))

    def dirt(self, R, G, B, i):
        """dust and hairs on single frames, drawn into the linear picture"""
        r = np.random.default_rng(1000 + i)
        A = None
        for _ in range(int(r.poisson(1.5))):
            x, y, s = r.uniform(0, W), r.uniform(0, H), r.uniform(1.2, 4.2)
            dark = r.random() < .62
            m = int(s * 7 + 6)
            x0, y0 = int(x) - m, int(y) - m
            q = np.zeros((2 * m, 2 * m), np.uint8)
            t = np.linspace(0, 2 * np.pi, 9)[:-1]
            pts = np.stack([m + s * r.uniform(.5, 1.7, 8) * np.cos(t), m + s * r.uniform(.4, 1.3, 8) * np.sin(t)], 1)
            cv2.fillPoly(q, [np.round(pts * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            self._mark(R, G, B, q, x0, y0, .05 if dark else 1.15, r.uniform(.55, .95))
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
            self._mark(R, G, B, q, int(r.uniform(-m, W - m)), int(r.uniform(-m, H - m)), .05, .75)
        for f, n, x, d, tone, wd in self.scr:
            if f <= i < f + n:
                xx = x + d * (i - f) + r.normal(0, .5)
                y0, y1 = (0, H) if n > 11 else (int(H * r.uniform(0, .4)), int(H * r.uniform(.5, 1)))
                k = np.repeat(np.clip(r.normal(.7, .35, (y1 - y0 + 7) // 8), 0, 1), 8)[:y1 - y0, None] * .21
                for X in range(max(0, int(xx - 2)), min(W, int(xx + 3))):
                    c = max(0.0, 1 - abs(X + .5 - xx) / wd)
                    if c > 0:
                        a = (k[:, 0] * c).astype(np.float32)
                        for P in ((R, G, B) if B is not G else (R, G)):
                            P[y0:y1, X] += a * ((1.0 if tone > 0 else .08) - P[y0:y1, X])

    @staticmethod
    def _mark(R, G, B, q, x0, y0, v, a):
        h, w = q.shape
        u0, v0, u1, v1 = max(0, -x0), max(0, -y0), min(w, W - x0), min(h, H - y0)
        if u1 <= u0 or v1 <= v0:
            return
        k = q[v0:v1, u0:u1].astype(np.float32) * (a / 255)
        for P in ((R, G, B) if B is not G else (R, G)):
            s = P[y0 + v0:y0 + v1, x0 + u0:x0 + u1]
            s += k * (v - s)

    def develop(self, R, G, B, i, ex=1.0, amp=2.3, vig=.16, weave=1.0, tint=(0., 0., 0.), dirt=True, slip=0.0):
        wv = self.weave[i] * weave
        c, s = math.cos(wv[2] * .0006), math.sin(wv[2] * .0006)
        z = 1.004
        dx, dy = wv[0] * .9, wv[1] * 1.3 + slip
        M = np.float32([[c * z, -s * z, W / 2 * (1 - c * z) + H / 2 * s * z + dx], [s * z, c * z, H / 2 * (1 - c * z) - W / 2 * s * z + dy]])
        w = lambda P: cv2.warpAffine(P, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        same = B is G
        R, G = w(R), w(G)
        B = G if same else w(B)
        if dirt:
            self.dirt(R, G, B, i)
        S = cv2.resize(G, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        BL = cv2.GaussianBlur(np.maximum(S - .55, 0), (0, 0), 9)
        r = np.random.default_rng(5000 + i)
        _develop(R, G, B, BL, vig, self.gr, int(r.integers(0, 1400)), int(r.integers(0, 1400)), amp, ex * (1 + .012 * self.flick[i]), LUT, np.array(tint, np.float32), self.out)
        return self.out
