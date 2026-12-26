"""The space round the board: a dark nebula, green-black with a gold heart, computed from 3D noise on the sphere.
light()  small map of the whole sphere for reflections and light;   patch()  sharp window for the picture itself (both cached in build/)."""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P                                        # noqa: E402

G = np.random.default_rng(5).normal(0, 1, (64, 64, 64)).astype(np.float32)


def noise(p, f):
    q = [(p[..., i] * f + 11.3 * i + f * 3.1).ravel() for i in range(3)]
    return map_coordinates(G, q, order=1 if f > 60 else 3 if f < 12 else 1, mode="grid-wrap", prefilter=False).reshape(p.shape[:-1])


def fbm(p, f, n, g=.52, ridged=False):
    s, a, w = 0, 1.0, 0.0
    for i in range(n):
        v = noise(p, f * 2.03 ** i)
        s = s + a * ((1 - np.abs(v) * 1.35) if ridged else v)
        w += a
        a *= g
    return s / w


def sky(d, n):
    """d: unit directions; -y is the way the camera of the walk looks.  -> linear rgb"""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    w = np.stack([fbm(d + k, 4.2, 5, .5) for k in (0, 3.7, -5.1)], -1)
    q = d + .055 * w
    cloud = fbm(q, 6.0, n, .56)                         # about +-.4
    fine = fbm(q + .012 * w, 17.0, n - 1, .6, True)     # filaments
    lane = fbm(q + 9, 8.5, n, .58)
    s = x * .95 - z * .32 + .035 + .10 * w[..., 0]      # a river of light that rises behind her, leaning to the right
    band = np.exp(-(s / .125) ** 2) + .16 * np.exp(-(s / .34) ** 2)
    dens = np.exp(3.4 * cloud + 1.1 * (fine - .1)) * .5
    dust = 1 / (1 + np.exp(-(lane + .03) * 12))         # dark dust in front of the light
    core = np.exp(-((s / .070) ** 2 + ((z - .16) / .17) ** 2)) * (y < 0) + .18 * np.exp(-((s / .10) ** 2 + ((z - .2) / .6) ** 2))
    veil = np.exp(2.6 * lane) * .16                     # faint green cloud everywhere
    a = np.minimum(band * dens, 5) * (.05 + .95 * dust) + veil * (.02 + .12 * band)
    b = core * (.25 + np.minimum(dens, 3)) * (.06 + .94 * dust)
    rim = (band + .05) * np.exp(-((lane + .10) / .11) ** 2) * np.minimum(dens, 3)      # lit edges of the dust
    c = a[..., None] * np.array([.013, .070, .052]) + b[..., None] * np.array([.46, .30, .11]) + rim[..., None] * np.array([.020, .026, .011])
    return (c + np.array([.0006, .0013, .0014])).astype(np.float32)


def light():
    f = P.BUILD / "sky_light.npy"
    if not f.exists():
        h, w = 512, 1024
        v, u = np.mgrid[:h, :w].astype(np.float32)
        th, ph = (v + .5) / h * np.pi - np.pi / 2, (u + .5) / w * 2 * np.pi - np.pi      # row 0 = down, as Blender wants it
        # Blender equirect: u = atan2(y, -x) / 2pi + .5
        d = np.stack([-np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), np.sin(th)], -1)
        np.save(f, sky(d, 5).astype(np.float16))
    return np.load(f).astype(np.float32)


ANG, PPD = 96, 30                                      # window: degrees, pixels a degree; azimuth from -y, elevation


def patch():
    f = P.BUILD / "sky_patch.npy"
    if not f.exists():
        n = ANG * PPD
        out = np.empty((n, n, 3), np.float16)
        el = np.radians((n / 2 - np.arange(n) - .5) / PPD)
        az = np.radians((np.arange(n) + .5 - n / 2) / PPD)
        for i in range(0, n, 290):
            e, a = np.meshgrid(el[i:i + 290], az, indexing="ij")
            d = np.stack([-np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)], -1).astype(np.float32)
            out[i:i + 290] = sky(d, 8)
        np.save(f, out)
    return np.load(f)


def stars(n=9000, seed=3):
    r = np.random.default_rng(seed)
    d = r.normal(0, 1, (n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    m = np.minimum(r.pareto(1.45, n) * .05 + .02, 2.6)
    t = r.random(n)[:, None]
    c = np.where(t < .45, [1.0, .86, .62], np.where(t < .8, [.92, 1.0, .96], [.66, 1.0, .84]))
    return d, m, c


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ANG, PPD = 44, 14
        P.BUILD = Path(sys.argv[1])
    light()
    p = patch().astype(np.float32)
    q = cv2.resize(p, (900, 900), interpolation=cv2.INTER_AREA)
    q = 1 - np.exp(-q * 3)
    cv2.imwrite(str(P.BUILD / "sky.png"), (q[..., ::-1] ** (1 / 2.2) * 255).astype(np.uint8))
