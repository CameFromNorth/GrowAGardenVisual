"""Film look: halation, tone curve, vignette, grain, dust, gate weave.   Two linear planes (red, green) -> uint8 RGB; blue follows from both."""
import math

import cv2
import numpy as np

import plan
from draw import H, W, jit

N = 4096


def _curve():
    """hard print: deep blacks, clean paper white; index = sqrt(linear / 2)"""
    x = (np.arange(N) / (N - 1)) ** 2 * 2
    x = np.where(x < .66, x, .66 + (1 - np.exp(-(x - .66) / .36)) * .36)
    v = np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 1e-9, None) ** (1 / 2.4) - .055)
    v = v + 1.15 * (v - .50) * v * (1 - v)
    v = (v - .036) / (v[-1] - .036) * .992
    return (np.clip(v, 0, 1) * 255).astype(np.float32)


LUT = _curve()


@jit
def _develop(R, G, BL, vig, gr, gx, gy, amp, ex, neg, lut, out):
    h, w = R.shape
    gh, gw = gr.shape
    for y in range(h):
        cy = (y - h / 2) / (h / 2)
        for x in range(w):
            cx = (x - w / 2) / (w / 2)
            v = ex * (1 - vig * (.55 * cx * cx + .75 * cy * cy * abs(cy)))
            bl = BL[y >> 2, x >> 2] * .06
            n = gr[(y + gy) % gh, (x + gx) % gw]
            r, g = max(0.0, (R[y, x] + bl) * v), max(0.0, (G[y, x] + bl) * v)
            b = r + .26 * max(0.0, g - r)
            sat = min(1.0, 1.35 * (g - r) / (g + 1e-4)) if g > .02 else 0.0
            for c in range(3):
                l = (r if c == 0 else g if c == 1 else b) * .5
                d = lut[min(N - 1, int(math.sqrt(l) * (N - 1)))]
                if neg:
                    d = sat * d + (1 - sat) * (255 - lut[min(N - 1, int(math.sqrt((.35 * r + .65 * g) * .5) * (N - 1)))])            # black and white change places, green stays green
                q = d / 255.0
                d += n * amp * (1.0 + 2.6 * q * (1 - q))
                out[y, x, c] = 0 if d < 0 else 255 if d > 255 else int(d + .5)


def grain(seed=7, n=1400):
    r = np.random.default_rng(seed)
    a = .72 * cv2.GaussianBlur(r.normal(0, 1, (n, n)).astype(np.float32), (0, 0), .70) / .40 + .28 * cv2.GaussianBlur(r.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 1.3) / .22
    return a / a.std()


class Film:
    def __init__(s):
        s.gr = grain()
        s.out = np.empty((H, W, 3), np.uint8)

    def dirt(s, R, G, i, dark):
        """dust and a rare hair on single frames"""
        r = np.random.default_rng(1000 + i)
        for _ in range(int(r.poisson(1.3))):
            x, y, q = r.uniform(0, W), r.uniform(0, H), r.uniform(1.2, 3.6)
            t = np.linspace(0, 2 * np.pi, 9)[:-1]
            pts = np.stack([x + q * r.uniform(.5, 1.7, 8) * np.cos(t), y + q * r.uniform(.4, 1.3, 8) * np.sin(t)], 1)
            v = .75 if dark else .05
            for P in (R, G):
                cv2.fillPoly(P, [np.round(pts * 16).astype(np.int32)], v, cv2.LINE_AA, 4)
        if r.random() < .06:
            a, p, pts, k = r.uniform(0, 6.28), np.array([r.uniform(0, W), r.uniform(0, H)]), [], r.uniform(-.16, .16)
            for _ in range(int(r.integers(14, 30))):
                pts.append(p.copy())
                p = p + 4.2 * np.array([math.cos(a), math.sin(a)])
                a += k + r.normal(0, .10)
            for P in (R, G):
                cv2.polylines(P, [np.round(np.array(pts) * 16).astype(np.int32)], False, .6 if dark else .08, 2, cv2.LINE_AA, 4)

    def develop(s, R, G, i, ex=1.0, neg=False, vig=.16, amp=2.4, dark=False):
        s.dirt(R, G, i, dark)
        S = cv2.resize(G, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        BL = cv2.GaussianBlur(np.maximum(S - .5, 0), (0, 0), 9)
        r = np.random.default_rng(5000 + i)
        _develop(R, G, BL, vig, s.gr, int(r.integers(0, 1400)), int(r.integers(0, 1400)), amp, ex, neg, LUT, s.out)
        return s.out
