"""From light to picture: glare of the flames, tone curve, vignette, fine grain.   linear RGB -> uint8 RGB"""
import math

import cv2
import numpy as np

import plan
from fire import jit

W, H = plan.W, plan.H
N = 4096


def _curve():
    """deep blacks that still open early, soft shoulder; index = sqrt(linear / 3)"""
    x = (np.arange(N) / (N - 1)) ** 2 * 3
    y = np.where(x < .55, x, .55 + (1 - np.exp(-(x - .55) / .47)) * .47)
    v = np.where(y <= .0031308, 12.92 * y, 1.055 * np.clip(y, 1e-9, None) ** (1 / 2.4) - .055)
    v = v + 1.0 * (v - .40) * v * (1 - v)
    v = (v - .012) / (v[-1] - .012)
    return (np.clip(v, 0, 1) * 255).astype(np.float32)


LUT = _curve()


@jit
def _develop(D, S, L, vig, gr, gx, gy, amp, ex, lut, out):
    h, w = D.shape[0], D.shape[1]
    gh, gw = gr.shape
    for y in range(h):
        cy = (y - h * .53) / (h / 2)
        for x in range(w):
            cx = (x - w / 2) / (w / 2)
            v = ex * (1 - vig * (.45 * cx * cx + .80 * cy * cy * abs(cy)))
            n = gr[(y + gy) % gh, (x + gx) % gw]
            for c in range(3):
                l = (D[y, x, c] + S[y >> 1, x >> 1, c] * .09 + L[y >> 3, x >> 3, c] * .055) * v
                l = max(0.0, l) / 3
                d = lut[min(N - 1, int(math.sqrt(l) * (N - 1)))]
                q = d / 255.0
                d += n * amp * (.75 + 2.4 * q * (1 - q))
                out[y, x, c] = 0 if d < 0 else 255 if d > 255 else int(d + .5)


def grain(seed=7, n=1400):
    r = np.random.default_rng(seed)
    a = r.normal(0, 1, (n, n)).astype(np.float32)
    a = .75 * cv2.GaussianBlur(a, (0, 0), .72) / .39 + .25 * cv2.GaussianBlur(r.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 1.4) / .20
    return a / a.std()


class Film:
    def __init__(self):
        self.gr = grain()
        self.out = np.empty((H, W, 3), np.uint8)

    def develop(self, D, i, ex=1.0, amp=2.0, vig=.42):
        a = cv2.resize(D, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        S = cv2.GaussianBlur(a, (0, 0), 4.5)
        L = cv2.GaussianBlur(cv2.resize(a, (W // 8, H // 8), interpolation=cv2.INTER_AREA), (0, 0), 11)
        L = cv2.copyMakeBorder(L, 0, 1, 0, 1, cv2.BORDER_REPLICATE)
        r = np.random.default_rng(5000 + i)
        _develop(D, S, L, vig, self.gr, int(r.integers(0, 1400)), int(r.integers(0, 1400)), amp, ex, LUT, self.out)
        return self.out
