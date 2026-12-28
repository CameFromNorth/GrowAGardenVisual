"""Rendered light -> picture: space and stars behind it, sparks in the air, bloom, film curve, grain, words."""
import math
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numba as nb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P                                        # noqa: E402
import space                                            # noqa: E402

W, H = P.W, P.H


def load(path):
    """-> colour, coverage, depth"""
    import OpenEXR
    c = {}
    for part in OpenEXR.File(str(path), separate_channels=True).parts:
        for k, v in part.channels.items():
            n = k.split(".")
            c[(n[-2] + "." if len(n) > 1 else "") + n[-1]] = np.asarray(v.pixels, np.float32)
    if "Z" in c:                                        # compact picture of the film
        return np.stack([c[q] for q in "RGB"], -1), c["A"], c["Z"]
    return np.stack([c["Combined." + q] for q in "RGB"], -1), c["Combined.A"], next(v for k, v in c.items() if k.startswith("Depth."))


@lru_cache(1)
def sky_patch():
    return space.patch().astype(np.float32)


STARS = space.stars()


class View:
    def __init__(s, cam, h=H, w=W):
        s.M, s.h, s.w = cam["M"], h, w
        s.f = h / 2 / math.tan(math.radians(float(cam["vfov"])) / 2)
        s.I = np.linalg.inv(s.M)

    def project(s, p):
        q = np.asarray(p) @ s.I[:3, :3].T + s.I[:3, 3]
        z = -q[:, 2]
        zz = np.where(z > 1e-3, z, 1)
        return s.w / 2 + s.f * q[:, 0] / zz, s.h / 2 - s.f * q[:, 1] / zz, z

    def dirs(s):
        y, x = np.mgrid[:s.h, :s.w].astype(np.float32)
        d = np.stack([(x + .5 - s.w / 2) / s.f, -(y + .5 - s.h / 2) / s.f, -np.ones_like(x)], -1) @ s.M[:3, :3].T.astype(np.float32)
        return d / np.linalg.norm(d, axis=-1, keepdims=True)


def turn_sky(yaw, pitch):
    """rotation that brings the middle of the painted sky in front of the camera"""
    a, b = math.radians(yaw), math.radians(pitch)
    Z = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    X = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return X, Z


def backdrop(v, cam, twinkle=0.0):
    yaw, pitch = cam["sky"]
    X, Z = turn_sky(yaw, pitch)
    R = (X @ Z).astype(np.float32)
    small = View(cam, v.h // 2, v.w // 2)
    d = small.dirs() @ R.T
    az, el = np.degrees(np.arctan2(-d[..., 0], -d[..., 1])), np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1)))
    n = space.ANG * space.PPD
    im = cv2.remap(sky_patch(), (az * space.PPD + n / 2).astype(np.float32), (n / 2 - el * space.PPD).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    im = cv2.resize(im, (v.w, v.h), interpolation=cv2.INTER_CUBIC)
    sd, sm, sc = STARS
    x, y, z = v.project((sd @ R) * 1e4 + v.M[:3, 3])
    st = np.zeros((v.h, v.w, 3), np.float32)
    for i in np.nonzero((z > 0) & (x > 4) & (x < v.w - 5) & (y > 4) & (y < v.h - 5))[0]:
        a, b = int(x[i]), int(y[i])
        g = np.exp(-((np.arange(a - 3, a + 4) + .5 - x[i]) ** 2) / 1.5)[None] * np.exp(-((np.arange(b - 3, b + 4) + .5 - y[i]) ** 2) / 1.5)[:, None] if 3 < a < v.w - 4 and 3 < b < v.h - 4 else 0
        if np.ndim(g):
            st[b - 3:b + 4, a - 3:a + 4] += (g * sm[i])[..., None] * sc[i]
    hide = np.exp(-im.max(-1, keepdims=True) * 2.2)
    return im, st * hide


@nb.njit(cache=True, fastmath=True)
def _splat(out, z, x, y, d, size, col, foc, f, blur):
    H_, W_ = z.shape
    for i in range(len(x)):
        if d[i] < .3 or x[i] < -40 or y[i] < -40 or x[i] > W_ + 40 or y[i] > H_ + 40:
            continue
        a, b = min(W_ - 1, max(0, int(x[i]))), min(H_ - 1, max(0, int(y[i])))
        if z[b, a] < d[i] - .03:
            continue
        coc = blur * abs(1 / foc - 1 / d[i])
        s = max(.75, size[i] * f / d[i])
        r = math.sqrt(s * s + coc * coc)
        m = int(2.2 * r + 2)
        g = (s / r) ** 1.7
        for q in range(max(0, b - m), min(H_, b + m + 1)):
            for p in range(max(0, a - m), min(W_, a + m + 1)):
                e = math.hypot(p + .5 - x[i], q + .5 - y[i])
                k = math.exp(-(e / s) ** 2) if coc < s else 1 / (1 + math.exp(min(40., max(-40., (e - r) * 3 / (1 + .15 * r)))))
                for c in range(3):
                    out[q, p, c] += k * g * col[i, c]


def sparks(v, cam, P3, size, col, z, focus, blur=60.0):
    """points of light in the air, hidden by what stands in front of them, out of focus where the lens is"""
    out = np.zeros((v.h, v.w, 3), np.float32)
    x, y, d = v.project(P3)
    _splat(out, z, x, y, d, np.asarray(size, float), np.asarray(col, float), float(focus), v.f, blur * v.h / 1920)
    return out


def bloom(x, amount=1.0, thr=.85):
    h, w = x.shape[:2]
    hi = np.minimum(np.maximum(x - thr, 0), 9)
    out = np.zeros_like(x)
    for s, k in ((.0022, .20), (.008, .13), (.025, .080), (.075, .045)):
        f = max(1, int(s * h / 4))
        q = cv2.GaussianBlur(cv2.resize(hi, (w // f, h // f), interpolation=cv2.INTER_AREA), (0, 0), max(.6, s * h / f))
        out += k * cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR)
    return x + out * amount


def curve(x):
    """ACES fitted (Hill), linear in, display out"""
    a = np.array([[.59719, .35458, .04823], [.07600, .90834, .01566], [.02840, .13383, .83777]], np.float32)
    b = np.array([[1.60475, -.53108, -.07367], [-.10208, 1.10813, -.00605], [-.00327, -.07276, 1.07602]], np.float32)
    v = np.maximum(x, 0) @ a.T
    v = (v * (v + .0245786) - .000090537) / (v * (.983729 * v + .4329510) + .238081)
    v = np.clip(v @ b.T, 0, 1)
    return np.where(v <= .0031308, v * 12.92, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - .055)


def hold(b):
    """the air stands still at the mate and is blown away by the wave"""
    return 48.0 if 48 <= b < 50 else b - 2.0 if b >= 50 else b


def air(cam, n=2600, seed=6):
    """dust that hangs in the light: fixed in the room, slowly rising; positions, sizes, colours"""
    r = np.random.default_rng(seed)
    b, sp = float(cam["beat"]), float(cam["space"])
    t = hold(b)
    c = float(cam["her"][1]) if b < 11 else 0.0
    x = r.normal(0, 1.35 if b < 36 else 3.0, n)
    y = (r.uniform(0, 12, n) - c + (5 if b >= 36 else 0)) % 12
    fade = np.clip(np.minimum(y, 12 - y) / .8, 0, 1)
    p = np.stack([x + .10 * np.sin(t * .5 + 9 * r.random(n)), y + c - (8.4 if b < 36 else 6), (r.random(n) * 4.6 + t * .06 * r.uniform(.4, 1.6, n)) % 4.6], -1)
    size = np.minimum(.0016 * (1 + r.pareto(2.4, n)), .010)
    warm = r.random(n)[:, None]
    col = np.where(warm < .62, [1.0, .70, .30], [.25, 1.0, .52]) * (r.random(n)[:, None] ** 2 * 1.6 + .08) * fade[:, None] * (.75 + .25 * np.sin(t * 2.2 * r.random(n) + 6 * r.random(n)))[:, None]
    return _blown(p, b), size, col * (.38 + .72 * sp)


def _blown(p, b):
    if b < 50:
        return p
    q = p - E7
    d = np.linalg.norm(q[:, :2], axis=1)
    f = 3.6 * (b - 50) ** 1.05                          # the wave: what it reaches flies outwards and up
    k = np.clip((f - d) / 3, 0, None)
    return p + np.stack([q[:, 0] / (d + .4), q[:, 1] / (d + .4), 0 * d + .35], -1) * (k * 1.5)[:, None]


F6, D6, E7 = np.array([1.5, 1.5, 0]), np.array([-.5, 1.5, 0]), np.array([.5, 2.5, 0])


@lru_cache(1)
def _burst():
    q = np.load(P.BUILD / "burst.npz")
    r = np.random.default_rng(31)
    n = len(q["q"])
    return q["q"].astype(float), q["n"].astype(float), q["f"].astype(float), q["b"].astype(float), r.normal(0, 1, (n, 6)), r.random((n, 4))


def burst(b):
    """the queen as sparks: she bursts, hangs in the air, and sinks into the bishop on d6"""
    p0, n0, f, tgt, g, u = _burst()
    t = hold(b)
    a = t - (P.HITB(42) - .42 + .70 * f)                # beats since this point came loose
    on = a > 0
    a = np.maximum(a, 0)
    out = (n0 * (.45 + .55 * np.abs(g[:, :1])) + .30 * g[:, 1:4] + [0, 0, .28]) * (1 - np.exp(-1.5 * a))[:, None] * .85
    sw = .09 * np.stack([np.sin(a * 1.3 + 6 * u[:, 0]), np.cos(a * 1.1 + 6 * u[:, 1]), np.sin(a * .9 + 6 * u[:, 2])], -1) * np.minimum(a, 1.5)[:, None]
    p = F6 + p0 + out + sw
    stay = u[:, 3] < .24                                # some never leave: they hang there at the mate
    k = np.clip((t - (43.2 + 2.1 * u[:, 0])) / 1.35, 0, 1)
    k = np.where(stay, 0, k ** 2 * (3 - 2 * k))
    side = np.stack([.0 * a, .35 * g[:, 4], .30 + .25 * np.abs(g[:, 5])], -1) * np.sin(np.pi * k)[:, None]
    p = p + (D6 + tgt * [1.02, 1.02, 1.0] - p) * k[:, None] + side
    lum = np.exp(-a / .5) * 2.2 + .55 + .9 * np.sin(np.pi * k)
    done = np.clip((k - .97) / .03, 0, 1)
    lum = lum * (1 - done) * on
    size = .0026 * (1 + 1.6 * u[:, 1] ** 5)
    col = np.where(u[:, 2:3] < .68, [1.0, .70, .28], [.25, 1.0, .50]) * lum[:, None]
    m = lum > .01
    return _blown(p, b)[m], size[m], col[m]


def smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def finish(path, b=None, words=True, ex=1.0, zoom=1.0, shift=0.0, seed=0, out=None):
    """one picture without or with its words; b = beat (what hangs in the air may be later than the rendered moment)"""
    rgb, al, z = load(path)
    cam = {k: v for k, v in np.load(str(path)[:-4] + "_cam.npz").items()}
    b = float(cam["beat"]) if b is None else b
    cam["beat"] = b
    al = cv2.GaussianBlur(cv2.medianBlur(al.astype(np.float32), 5), (0, 0), .9)     # few samples: the soft edges of the coverage are grainy
    if rgb.shape[0] != H:
        rgb, al = (cv2.resize(q, (W, H), interpolation=cv2.INTER_CUBIC) for q in (rgb, al))
        z = cv2.resize(z, (W, H), interpolation=cv2.INTER_NEAREST)
        rgb, al = np.maximum(rgb, 0), np.clip(al, 0, 1)
        lo = cv2.GaussianBlur(rgb, (0, 0), 1.7)         # a little of the edge that enlarging takes away; bounded, so nothing rings
        rgb = np.clip(rgb + .55 * (rgb - lo), .72 * lo, 1.35 * lo)
    v = View(cam)
    sp = float(cam["space"])
    im, st = backdrop(v, cam)
    flare = 1 + 1.1 * math.exp(-(b - 50) / .9) if b >= 50 else 1                    # the space answers the wave
    bg = (im * 2.6 * (1 + .45 * (flare - 1)) + st * .9 * flare ** 2) * sp
    # haze: what is far away takes the colour of the space behind it
    far = 1 - np.exp(-np.maximum(np.minimum(z, 60) - 5.5, 0) / 26)
    if b >= 47:
        far = far * (1 - smooth((b - 50) / 2.0))        # not between us and the board when the camera is high
    far = (cv2.GaussianBlur(far.astype(np.float32), (0, 0), 2.6) * al)[..., None]
    soft = cv2.resize(cv2.GaussianBlur(cv2.resize(im, (W // 8, H // 8), interpolation=cv2.INTER_AREA), (0, 0), 14), (W, H), interpolation=cv2.INTER_CUBIC)
    x = rgb * (1 - .6 * far * sp) + soft * far * 1.1 * sp + bg * (1 - al[..., None])
    foc = max(.6, float(cam["focus"]) or 4.0)
    p, s, c = air(cam)
    x = x + sparks(v, cam, p, s, c, z, foc, 34)
    if b > 41:
        p, s, c = burst(b)
        x = x + sparks(v, cam, p, s, c, z, foc, 26)
    x = bloom(x * ex)
    if zoom != 1 or shift:
        x = cv2.warpAffine(x, np.float32([[zoom, 0, W / 2 * (1 - zoom)], [0, zoom, 1060 * (1 - zoom) + shift]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    x = x * (1 - .34 * ((xx / W - .5) ** 2 * 1.4 + (yy / H - .54) ** 2 * 1.9))[..., None]
    x = x * (1 - .62 * behind(b) * (1 - np.clip((yy - 470) / 230, 0, 1)))[..., None]
    y = curve(x) * 255
    g = np.random.default_rng(seed or int(b * 100) + 9).normal(0, 1, (H, W)).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), .75) / .38
    m = y.mean(-1) / 255
    y = y + (g * (1.2 + 8.8 * m * (1 - m)))[..., None]
    y = np.clip(y, 0, 255).astype(np.float32)
    if words:
        y = write(y, b)
    y = np.clip(y + .5, 0, 255).astype(np.uint8)
    if out:
        cv2.imwrite(str(out), y[..., ::-1])
    return y


def behind(b):
    """how quiet the picture is behind the words"""
    return max([(1.0 if q[0] == 0 or q[0] == 36 else smooth((b - q[0] + .15) / .3)) * smooth((q[1] - b) / .3) for q in P.CAPS if q[0] - .15 <= b < q[1]] or [0.0])


def write(y, b):
    for b0, b1, lines in P.CAPS:
        if (b0 <= b < b1) or (b0 == 0 and b < 0):
            hit = 1 if b0 == 0 else 1 + .13 * math.exp(-(b - b0) * P.BEAT / .05)
            y = say(y, lines, min(1.0, (b1 - b) / .15), zoom=hit)
    if b >= 53:
        y = say(y, [P.SIGN], .9 * smooth((b - 53) / .3), 640, -.03)
    return y


INK = dict(k=(244, 243, 240), g=(104, 226, 146))


def say(y, lines, alpha=1.0, wght=800, track=-.058, zoom=1.0):
    from draw import text, width
    y = y.astype(np.float32)
    for s, a, b, size, c in lines:
        A, B = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        text(A, B, s, a - width(s, size) * (zoom - 1) / 2, b + size * .35 * (zoom - 1), size, (1.0, 1.0), alpha, over=True, wght=wght, track=track, zoom=zoom)
        r = slice(max(0, b - int(1.3 * size)), min(H, b + int(.6 * size)))
        sh = cv2.GaussianBlur(A[r], (0, 0), 14)[..., None] * .45
        m = A[r][..., None]
        y[r] = y[r] * (1 - sh) * (1 - m) + m * np.array(INK[c], np.float32)
    return y


if __name__ == "__main__":
    for f in sys.argv[2:]:
        finish(f, out=Path(sys.argv[1]) / (Path(f).stem + ".png"))
