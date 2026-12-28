"""The film: halation, tone curve, warm red, grain, gate weave.   linear planes -> uint8 RGB"""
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
def _develop(R, G, BR, BG, vig, gr, gx, gy, amp, ex, lut, out):
    """blue follows green, a little less of it in the red: the one colour is a warm red"""
    h, w = R.shape
    gh, gw = gr.shape
    for y in range(h):
        cy = (y - h / 2) / (h / 2)
        for x in range(w):
            cx = (x - w / 2) / (w / 2)
            v = ex * (1 - vig * (.55 * cx * cx + .75 * cy * cy * abs(cy)))
            n = gr[(y + gy) % gh, (x + gx) % gw]
            r, g = max(0.0, R[y, x] + BR[y >> 2, x >> 2] * .10), max(0.0, G[y, x] + BG[y >> 2, x >> 2] * .10)
            s = max(0.0, (r - g) / (r + g + 1e-6))
            for c in range(3):
                l = (r if c == 0 else g if c == 1 else g * (1 - .45 * s)) * v * .5
                d = lut[min(N - 1, int(math.sqrt(l) * (N - 1)))]
                q = d / 255.0
                d += n * amp * (1.0 + 2.6 * q * (1 - q))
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
        self.out = np.empty((H, W, 3), np.uint8)

    def develop(self, R, G, i, ex=1.0, amp=2.6, vig=.13, weave=.55):
        wv = self.weave[i] * weave
        c, s, z = math.cos(wv[2] * .0006), math.sin(wv[2] * .0006), 1.004
        M = np.float32([[c * z, -s * z, W / 2 * (1 - c * z) + H / 2 * s * z + wv[0] * .9], [s * z, c * z, H / 2 * (1 - c * z) - W / 2 * s * z + wv[1] * 1.1]])
        R, G = (cv2.warpAffine(P, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) for P in (R, G))
        bl = [cv2.GaussianBlur(np.maximum(cv2.resize(P, (W // 4, H // 4), interpolation=cv2.INTER_AREA) - .42, 0), (0, 0), 9) for P in (R, G)]
        r = np.random.default_rng(5000 + i)
        _develop(R, G, *bl, vig, self.gr, int(r.integers(0, 1400)), int(r.integers(0, 1400)), amp, ex, LUT, self.out)
        return self.out
