"""EXR -> picture: bloom, haze, tone curve"""
import sys
from pathlib import Path

import cv2
import numpy as np
import OpenEXR

OUT = Path(__file__).resolve().parent.parent.parent / "build/edits/one-nil"


def load(path):
    f = OpenEXR.File(str(path))
    rgb = z = None
    for q in f.parts:
        for k, c in q.channels.items():
            if "Combined" in k and c.pixels.ndim == 3:
                rgb = c.pixels[..., :3].astype(np.float32)
            elif "Depth" in k or k.endswith(".Z") or k in ("Z", "V"):
                z = np.squeeze(c.pixels).astype(np.float32)
                z = z[..., 0] if z.ndim == 3 else z
    return rgb, z


def aces(x):
    """ACES fitted (Hill), input linear sRGB"""
    a = np.array([[.59719, .35458, .04823], [.07600, .90834, .01566], [.02840, .13383, .83777]], np.float32)
    b = np.array([[1.60475, -.53108, -.07367], [-.10208, 1.10813, -.00605], [-.00327, -.07276, 1.07602]], np.float32)
    v = np.maximum(x, 0) @ a.T
    v = (v * (v + .0245786) - .000090537) / (v * (.983729 * v + .4329510) + .238081)
    return np.clip(v @ b.T, 0, 1)


def bloom(x, amount=.12, thr=1.0):
    h, w = x.shape[:2]
    hi = np.maximum(x - thr, 0)
    hi = np.minimum(hi, 40)
    out = np.zeros_like(x)
    for s, k in ((.004, .30), (.012, .26), (.035, .24), (.10, .20)):
        f = max(1, int(s * h / 5))
        q = cv2.resize(hi, (max(8, w // f), max(8, h // f)), interpolation=cv2.INTER_AREA)
        q = cv2.GaussianBlur(q, (0, 0), s * h / f)
        out += k * cv2.resize(q, (w, h), interpolation=cv2.INTER_CUBIC)
    return x + np.maximum(out, 0) * amount * 8


def srgb(x):
    return np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        rgb, z = load(OUT / f"{n}.exr")
        print(n, rgb.shape, "mean", rgb.mean((0, 1)), "p99", np.percentile(rgb, 99))
        x = aces(bloom(rgb) * 1.0)
        cv2.imwrite(str(OUT / f"{n}.png"), (srgb(x)[..., ::-1] * 255 + .5).astype(np.uint8))
