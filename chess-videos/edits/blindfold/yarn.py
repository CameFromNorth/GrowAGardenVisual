"""Macro shot of the gauze: real twisted yarn, fibre by fibre (Mitsuba curves).  yarn.py [scale] [spp] -> art/macro.png (RGBA, holes transparent)"""
import math
import sys

import numpy as np

import portrait as P
from portrait import ART, M, R, cv2, mi

NX = 9                                                  # threads across the picture


def fibres(seed=4, n=NX, ny=17, nf=26, rad=.30):
    """plain weave; every thread = nf fibres twisted around it.  1 unit = one thread spacing"""
    r = np.random.default_rng(seed)
    pts = []
    L = ny / 2 + 1.5
    for vert in (True, False):
        cnt, half = (n + 3, L) if vert else (ny + 3, n / 2 + 1.5)
        for k in range(cnt):
            c = k - (cnt - 1) / 2 + r.normal(0, .07)
            t = np.arange(-half, half, .055)
            sgn = 1 if (k % 2 == 0) == vert else -1
            z = .27 * sgn * np.cos(np.pi * (t + (0 if (cnt % 2 == 1) else .5)))
            wob = .07 * np.sin(t * .9 + r.uniform(0, 6)) + .035 * np.sin(t * 2.3 + r.uniform(0, 6))
            thick = rad * r.uniform(.82, 1.12)
            tw = r.uniform(1.5, 2.1)
            for f in range(nf):
                a0, q = r.uniform(0, 2 * np.pi), math.sqrt(r.uniform(.05, 1)) * thick
                loose = r.random() < .12
                a = a0 + tw * t + .5 * np.sin(t * 1.3 + a0)
                rr = q * (1 + .16 * np.sin(t * r.uniform(1, 4) + a0))
                if loose:                               # a fibre that leaves the yarn for a while
                    m, w = r.uniform(-half, half), r.uniform(.3, .9)
                    rr = rr + r.uniform(.15, .5) * np.exp(-((t - m) / w) ** 2)
                u, v = c + wob + rr * np.cos(a), z + rr * .72 * np.sin(a)
                pts.append((np.c_[u, t, v] if vert else np.c_[t, u, v], r.uniform(.016, .030)))
            for f in range(3):                          # lint
                m, a = r.uniform(-half, half), r.uniform(0, 6.3)
                s = np.linspace(0, 1, 16)
                l = r.uniform(.5, 1.5)
                p = np.c_[np.full(16, c) + l * s * np.cos(a) + .2 * np.sin(s * 5 + a), m + l * s * np.sin(a) * .7, .2 + .35 * np.sin(s * 3)]
                pts.append((p if vert else p[:, [1, 0, 2]], r.uniform(.008, .014)))
    return pts


if __name__ == "__main__":
    q = float(sys.argv[1]) if len(sys.argv) > 1 else .5
    spp = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    f = P.B / "cloth/yarn.txt"
    with open(f, "w") as h:
        for p, w in fibres():
            h.write("\n".join(f"{a:.4f} {b:.4f} {c:.4f} {w:.4f}" for a, b, c in p) + "\n\n")
    w, hh = int(1080 * q), int(1920 * q)
    cam = dict(type="perspective", fov=2 * math.degrees(math.atan(.5 * NX * 1920 / 1080 / 26)), fov_axis="y", near_clip=.1, far_clip=200., to_world=M().look_at(origin=[0, 0, 26], target=[0, 0, 0], up=[0, 1, 0]),
               film=dict(type="hdrfilm", width=w, height=hh, pixel_format="luminance_alpha", rfilter=dict(type="box")), sampler=dict(type="independent", sample_count=16))
    L = {f"l{i}": dict(type="rectangle", to_world=M().look_at(origin=o, target=[0, 0, 0], up=[0, 1, .01]) @ M().scale([a, b, 1]), emitter=dict(type="area", radiance=dict(type="rgb", value=e)))
         for i, (o, a, b, e) in enumerate((([-14, 13, 12], 3, 3, 26), ([13, 5, 7], 2, 5, 9), ([2, -14, 5], 5, 2, 4)))}
    c = dict(yarn=dict(type="bsplinecurve", filename=str(f), bsdf=dict(type="diffuse", reflectance=dict(type="rgb", value=.78))))
    v, al = P.shoot(c, cam, L, spp, env=.05, gain=1.0, contrast=.8)
    cv2.imwrite(str(ART / "macro.png"), np.dstack([v * 255] * 3 + [al * 255]).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 2])
    print("yarn ok")
