"""Everything after the 3D: light over time, heart, monitor line, mist by depth, film look, words. All light is added in linear."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2                                              # noqa: E402
import numpy as np                                      # noqa: E402
import skia                                             # noqa: E402

import look as L                                        # noqa: E402
import plan as P                                        # noqa: E402

cv2.setNumThreads(1)
FONT = {k: skia.Typeface.MakeFromFile(str(P.ROOT / f"edits/glass-heart/fonts/InstrumentSerif-{n}.ttf")) for k, n in dict(r="Regular", i="Italic").items()}
RED = np.array([1.0, .022, .022], np.float32)
ICE = np.array([.40, .74, 1.0], np.float32)
ICY = np.array([1.05, 1.25, 1.70], np.float32)               # the squares he cannot go to
sm = lambda x: x * x * (3 - 2 * x)
st = lambda x, a, b: sm(min(1.0, max(0.0, (x - a) / (b - a))))


# ------------------------------------------------------------------------------------------------ time
HB = P.beats_of_heart()


def heart(b):
    """(light, size) of the heart at beat b"""
    level = .50 + .30 * st(b, P.FLEE - .3, P.FLEE + 3) + .15 * st(b, 21, 22) - .28 * (st(b, 22.3, 22.9) - st(b, 25.7, 26))
    amp = .70 + .45 * st(b, P.FLEE - .2, P.FLEE + 1)
    p = 0.0
    for k in HB:
        d = (b - k) * P.BEAT
        if -.06 < d < 1.0:
            for o, a in ((0, 1.0), (.155, .55)):
                q = d - o
                p = max(p, a * (math.exp(-(q / .032) ** 2) if q < 0 else math.exp(-q / .13)))
    v = level + amp * p
    if b > P.MATE + .1:                                  # the light sinks, one last beat, then it goes out
        d, e = (b - P.MATE) * P.BEAT, (b - P.LAST) * P.BEAT
        v = 1.95 * math.exp(-d / .42) if e < -.05 else .06 + 1.25 * p * math.exp(-max(0, e) / .30) + .55 * math.exp(-max(0, e) / .42)
        v *= 1 - st(e, .55, 1.15)
    return max(0.0, v), p


# ------------------------------------------------------------------------------------------------ monitor line
def pulse(u):
    """one heartbeat on the monitor, u in beats round the move"""
    g = lambda c, w, a: a * math.exp(-((u - c) / w) ** 2)
    return g(-.20, .055, .10) - g(-.055, .022, .16) + g(0, .030, 1.0) - g(.060, .026, .30) + g(.25, .080, .20)


def trace(b, n=1500):
    """points on the far glass bar up to beat b"""
    X0, X1 = -3.92, 3.92
    u = np.linspace(0, max(.001, b), n)
    y = np.zeros(n)
    for k in P.LAND:
        a = .62 if k < P.FLEE else .84 if k < 26 else 1.0
        m = abs(u - k) < .6
        y[m] += [a * pulse(v - k) for v in u[m]]
    for k in P.KICKS:
        m = abs(u - k) < .5
        y[m] += [.20 * pulse(v - k) for v in u[m]]
    return np.c_[X0 + (X1 - X0) * u / P.END, 4.58 + .40 * y, np.full(n, .0015)]


def line_layer(cam, b, w, h):
    """the trace as light: thin core, soft glow, bright pen"""
    p = cam.px(trace(b), w)
    im = np.zeros((h, w), np.float32)
    s = w / 1080
    y0, y1 = max(0, int(p[:, 1].min() - 60 * s)), min(h, int(p[:, 1].max() + 60 * s))
    if y1 <= y0:
        return None
    su = skia.Surface(w, y1 - y0)
    c = su.getCanvas()
    c.clear(0xFF000000)
    path = skia.Path()
    path.moveTo(*map(float, p[0] - [0, y0]))
    for q in p[1:]:
        path.lineTo(float(q[0]), float(q[1] - y0))
    pt = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=2.6 * s, Color=0xFFFFFFFF, StrokeJoin=skia.Paint.kRound_Join, StrokeCap=skia.Paint.kRound_Cap)
    c.drawPath(path, pt)
    a = su.toarray(colorType=skia.kRGBA_8888_ColorType)[..., 0].astype(np.float32) / 255
    fade = np.clip((np.arange(w) - p[0, 0]) / max(1, p[-1, 0] - p[0, 0]), 0, 1) ** 1.2 * .65 + .35            # older light is weaker
    a = a * fade.astype(np.float32)
    g = a + .55 * cv2.GaussianBlur(a, (0, 0), 4 * s) + .8 * cv2.GaussianBlur(a, (0, 0), 14 * s)
    im[y0:y1] = g
    if b < P.END - .5:
        x, y = p[-1]
        yy, xx = np.mgrid[y0:y1, :w].astype(np.float32)
        im[y0:y1] += 1.6 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (4.5 * s) ** 2) + .35 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (17 * s) ** 2)
    return im


# ------------------------------------------------------------------------------------------------ mist
def _tile(n=512, seed=3, beta=1.75):
    r = np.random.default_rng(seed)
    f = np.fft.fft2(r.normal(size=(n, n)))
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n))) * n
    k[0, 0] = 1
    a = np.fft.ifft2(f / k ** beta * (k > 1.2)).real
    a = (a - a.mean()) / a.std()
    return np.clip(.5 + .27 * a, 0, 1).astype(np.float32)


TILE = [_tile(seed=3), _tile(seed=8, beta=1.45)]


def tile(i, x, y, size):
    n = TILE[i].shape[0]
    return cv2.remap(TILE[i], (x * (n / size)).astype(np.float32) % n, (y * (n / size)).astype(np.float32) % n, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


class Mist:
    """fog that lies on the glass and round the board; found from the depth of every pixel, so the pieces stand in it"""
    def __init__(s, cam, z, step=2):
        h, w = z.shape
        s.w, s.h, s.k = w, h, step
        z = z[::step, ::step]
        r = cam.rays(w, h)[::step, ::step]
        q = cam.loc.astype(np.float32) + np.minimum(z, 200)[..., None] * r
        fl = q[..., 2] < -.45                            # the floor is flat: exact place instead of the rounded depth, or the mist shows steps
        q[fl] = cam.loc.astype(np.float32) + (r * ((-.9 - cam.loc[2]) / np.minimum(r[..., 2:], -1e-3)).astype(np.float32))[fl]
        s.x, s.y, zz = q[..., 0], q[..., 1], q[..., 2]
        slope = np.linalg.norm(r, axis=-1) / np.maximum(.08, -r[..., 2])
        out = np.maximum(np.abs(s.x) - 4.32, np.maximum(np.abs(s.y - .37) - 4.72, 0))
        s.on = np.minimum(.13 * slope, .5) * np.exp(-np.maximum(zz, 0) / .13) * (zz > -.25)
        s.off = np.minimum(slope, 3.0) * np.clip(-zz / .9, 0, 1) * np.exp(-out / 5.5)
        s.on *= .45 + .55 * np.clip(np.maximum(abs(s.x), abs(s.y)) / 4.3, 0, 1) ** 2                 # thinner in the middle: the board stays clear
        far = np.exp(-np.maximum(z - 2.2 * np.linalg.norm(cam.loc), 0) / 12)
        s.on, s.off = (v.astype(np.float32) * far for v in (s.on, s.off))
        if cam.f:                                        # behind the focus the depth is noisy
            s.on, s.off = (cv2.GaussianBlur(cv2.medianBlur(v.astype(np.float32), 5), (0, 0), 7 * w / 1080) for v in (s.on, s.off))

    def light(s, t, key, h, at, dens=1.0):
        """at: where the heart is (x, y)"""
        n = .6 * tile(0, s.x + .30 * t, s.y + .10 * t, 9.0) + .4 * tile(1, s.x - .22 * t, s.y + .16 * t, 4.3)
        n = np.clip((n - .20) * 1.35, 0, 1.2)
        f = (s.on * n * .16 + s.off * (n * .24 + .035)) * dens
        d2 = (s.x - at[0]) ** 2 + (s.y - at[1]) ** 2
        red = h * (1.1 / (1 + d2 * 1.3) + .10 / (1 + d2 * .10))
        c = f[..., None] * (np.array([.075, .150, .270], np.float32) * key + red[..., None] * RED * .55)
        return cv2.resize(c, (s.w, s.h), interpolation=cv2.INTER_LINEAR), None


# ------------------------------------------------------------------------------------------------ picture
def swell(im, c, r, k):
    """the heart grows by k round c (pixels) inside radius r"""
    x0, y0, x1, y1 = (int(v) for v in (max(0, c[0] - 1.6 * r), max(0, c[1] - 1.6 * r), min(im.shape[1], c[0] + 1.6 * r), min(im.shape[0], c[1] + 1.6 * r)))
    if k < .004 or x1 - x0 < 4 or y1 - y0 < 4:
        return im
    y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.hypot(x - c[0], y - c[1]) / r
    f = 1 - k * np.clip(1.6 - d, 0, .6) / .6
    im = im.copy()
    im[y0:y1, x0:x1] = cv2.remap(im, np.float32(c[0] + (x - c[0]) * f), np.float32(c[1] + (y - c[1]) * f), cv2.INTER_LINEAR)
    return im


def tone(x):
    x = np.maximum(x, 0)
    n = np.clip(x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14), 0, 1)               # per channel: the red stays red
    return L.srgb(.45 * L.aces(x) + .55 * n * .97)


def mix(lay, g):
    out = 0
    for k, v in g.items():
        if k in lay and np.any(v):
            out = out + lay[k] * np.float32(v)
    return out


def grade(x, seed, vig=.35, glow=1.0, grain=.012):
    x = L.bloom(x, glow)
    h, w = x.shape[:2]
    y0, x0 = np.ogrid[-1:1:h * 1j, -1:1:w * 1j]
    x = x * (1 - vig * np.clip((x0 ** 2 * .55 + y0 ** 2 * .75), 0, 1.3) ** 1.5)[..., None].astype(np.float32)
    y = tone(x)
    r = np.random.default_rng(seed)
    n = cv2.GaussianBlur(r.normal(0, 1, (h, w)).astype(np.float32), (0, 0), .8 * w / 1080) * 1.8
    return np.clip(y + (n * grain * (.35 + .65 * (1 - y.mean(-1))))[..., None], 0, 1)


def finish(y, seed):
    """the flat board gets a breath of glow and a little grain, nothing else"""
    y = np.clip(y, 0, 1)
    g = cv2.resize(np.maximum(y - .78, 0), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    g = cv2.resize(cv2.GaussianBlur(g, (0, 0), 3), (y.shape[1], y.shape[0]), interpolation=cv2.INTER_LINEAR)
    y = 1 - (1 - y) * (1 - np.clip(.5 * g, 0, 1))
    n = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 1, y.shape[:2]).astype(np.float32), (0, 0), .8) * 1.8
    return np.clip(y + (n * .008)[..., None], 0, 1).astype(np.float32)


# ------------------------------------------------------------------------------------------------ words
COL = dict(w=(238, 246, 255), r=(255, 52, 44))


def words(im, b, texts, w0=1080, top=272, size=156, lead=138):
    """words come up out of the mist one by one: blur, rise, light"""
    h, w = im.shape[:2]
    s = w / w0
    for a, e, lines in texts:
        if not a - .01 <= b < e:
            continue
        su = skia.Surface(w, h)
        c = su.getCanvas()
        c.clear(0)
        c.scale(s, s)
        out = 1 - st(b, e - .45, e)
        f = skia.Font(FONT["r"], size)
        wide = max(f.measureText(" ".join(q[0] for q in ln)) for ln in lines)
        f.setSize(size * min(1, 930 / wide))
        f.setEdging(skia.Font.Edging.kAntiAlias)
        f.setSubpixel(True)
        for j, ln in enumerate(lines):
            sp = f.measureText(" ") * .95
            wd = [f.measureText(q[0]) for q in ln]
            x = w0 / 2 - (sum(wd) + sp * (len(ln) - 1)) / 2
            for (q, at, col), ww in zip(ln, wd):
                u = 1.0 if at <= a + .01 and (a, e, lines) == texts[0] else st(b, at - .12, at + .42)            # the question stands in the first frame
                if u > 0:
                    y = top + j * lead + 16 * (1 - u)
                    al = u * out
                    C = COL[col]
                    bl = 9 * (1 - u) + 5 * (1 - out)
                    gl = skia.Paint(AntiAlias=True, Color=skia.Color(*(C if col == "r" else (90, 150, 215)), int((150 if col == "r" else 80) * al)), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 22))
                    c.drawString(q, x, y, f, gl)
                    pt = skia.Paint(AntiAlias=True, Color=skia.Color(*C, int(255 * al)))
                    if bl > .3:
                        pt.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, bl))
                    c.drawString(q, x, y, f, pt)
                x += ww + sp
        im = paste(im, su)
    return im


def credit(im, b, a=38.05, y=292):
    if b < a:
        return im
    h, w = im.shape[:2]
    s = w / 1080
    su = skia.Surface(w, h)
    c = su.getCanvas()
    c.clear(0)
    c.scale(s, s)
    al = st(b, a, a + .6)
    for q, f, yy, k in (("Zukertort – Anderssen, Breslau 1865", skia.Font(FONT["i"], 54), y, .95), ("CamefromXegave", skia.Font(FONT["r"], 42), y + 66, .75)):
        f.setSubpixel(True)
        c.drawString(q, 540 - f.measureText(q) / 2, yy, f, skia.Paint(AntiAlias=True, Color=skia.Color(226, 238, 250, int(255 * al * k))))
    return paste(im, su)


def paste(im, su):
    a = su.toarray(colorType=skia.kRGBA_8888_ColorType)
    ys = np.where(a[..., 3].any(1))[0]
    if len(ys) == 0:
        return im
    y0, y1 = ys[0], ys[-1] + 1
    q = a[y0:y1].astype(np.float32) / 255                # unpremultiplied
    im = im.copy()
    im[y0:y1] = im[y0:y1] * (1 - q[..., 3:]) + q[..., :3] * q[..., 3:]
    return im


def view(x, w, h, z=1.0, cx=.5, cy=.5, dx=0, dy=0, rot=0):
    """2D camera: zoom z round (cx, cy) (parts of the picture), result w x h"""
    H, W = x.shape[:2]
    k = W / w / z
    M = cv2.getRotationMatrix2D((0, 0), rot, 1)[:, :2] * k
    c = np.array([cx * W, cy * H])
    o = c - M @ np.array([cx * w + dx, cy * h + dy])
    fl = cv2.INTER_AREA if k > 1.35 else cv2.INTER_CUBIC if k < .98 else cv2.INTER_LINEAR
    return cv2.warpAffine(x, np.c_[M, o], (w, h), flags=(fl if fl != cv2.INTER_AREA else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


# ------------------------------------------------------------------------------------------------ a still camera that moves: every pixel is moved by its depth
def moved(cam, push=0.0, side=0.0, rise=0.0):
    loc = cam.loc + cam.fw * push + cam.rt * side + cam.up * rise
    return P.Cam(loc, cam.to, cam.lens, cam.w, cam.h, cam.f, cam.focus)


def dolly(x, z, cam, c2, step=2):
    """picture x with depth z, seen by c2 instead of cam"""
    h, w = z.shape
    d = np.minimum(z, float(np.median(z)) * 1.9)                                           # smooth depth: the picture bends like a sheet, no edge ever tears
    q = 8
    d = cv2.resize(cv2.erode(d, np.ones((9, 9), np.uint8)), (w // q, h // q), interpolation=cv2.INTER_AREA)
    d = cv2.resize(cv2.GaussianBlur(d, (0, 0), 30 * w / 1080 / q), (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    r1, r2 = cam.rays(w, h), c2.rays(w, h)[::step, ::step]
    pz = cam.loc.astype(np.float32) + d[..., None] * r1                                    # where every pixel is in the room
    yy, xx = np.mgrid[0:h:step, 0:w:step].astype(np.float32)
    t = d[::step, ::step].copy()
    k = cam.lens / 36 * w
    fw, rt, up = (v.astype(np.float32) for v in (cam.fw, cam.rt, cam.up))
    for _ in range(5):
        q = (c2.loc - cam.loc).astype(np.float32) + t[..., None] * r2
        qz = np.maximum(q @ fw, .05)
        u, v = w / 2 + k * (q @ rt) / qz - .5, h / 2 - k * (q @ up) / qz - .5
        p = cv2.remap(pz, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        t = (p - c2.loc.astype(np.float32)) @ c2.fw.astype(np.float32)
    u, v = (cv2.resize(a - g, (w, h), interpolation=cv2.INTER_LINEAR) for a, g in ((u, xx), (v, yy)))
    gy, gx = np.mgrid[:h, :w].astype(np.float32)
    return cv2.remap(x, gx + u, gy + v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


# ------------------------------------------------------------------------------------------------ the film
class Film:
    def __init__(s, w=1080, film="glass-heart"):
        s.film = film
        s.k = P.FILMS[film]
        s.t0 = s.k["start"] + s.k["first"]               # beat on which the first picture is over
        s.texts = P.text(film)
        s.w, s.h = w, w * 16 // 9
        s.v = {}

    def shot(s, b):
        return s.k["view"] if b < s.t0 - 1e-6 else [n for a, n in P.SHOTS if b >= a - 1e-6][-1]

    def still(s, name):
        if name not in s.v:
            s.v[name] = L.read(P.BUILD / f"{name}.lay")
        return s.v[name]

    def common(s, lay, cam, b, g, at, line=1.0, dens=1.0, swellat=None):
        h, w = lay["z"].shape
        hv, pu = heart(b)
        if swellat is not None and pu > .02:
            c, r = cam.px([swellat], w)[0], .34 * cam.lens / 36 * w / np.linalg.norm(np.array(swellat) - cam.loc)
            lay = lay | {k: swell(lay[k], c, r, .12 * pu) for k in ("heart", "key")}
        mi = Mist(cam, lay["z"])
        red = lay["heart"] * np.float32(g.get("heart", 1) * hv)
        red = red / (1 + .32 * red.max(-1, keepdims=True))                                 # he may shine, but he stays red and keeps his vessels
        x = mix(lay, {k: v for k, v in g.items() if k not in ("key", "heart")}) + red + lay["key"] * np.float32(g["key"])
        if line and "rim" in lay:
            l = line_layer(cam, b, w, h)
            if l is not None:
                if cam.f:                                # out of focus like the glass it runs in
                    l = cv2.GaussianBlur(l, (0, 0), 2.4 * w / 1080) * 1.1
                r = lay["rim"] if lay["rim"].ndim == 3 else lay["rim"][..., None]
                x = x + np.minimum(r, 1.2) * l[..., None] * (np.array([1.0, .10, .08], np.float32) * line)
        return x + mi.light(b * P.BEAT, g.get("key", 1), hv, at, dens)[0]

    def linear(s, f):
        b = P.b_of(f / P.FPS)
        n = s.shot(b)
        a0 = s.k["start"] if b < s.t0 - 1e-6 else next(a for a, m in P.SHOTS if m == n)
        d = b - a0
        u = d / s.k["first"]
        if n == "home":                                  # his heart
            cam = P.CAMS["home"]
            lay = s.still("stills/home")
            x = s.common(lay, cam, b, dict(key=.50 + .25 * st(d, .0, .5), heart=.75, edge=.05), (.5, 3.5), .8, swellat=(.5, 3.47, .85))
            x = dolly(x, lay["z"], cam, moved(cam, push=.50 - .36 * sm(u), side=-.05 + .08 * u, rise=.03 * u))
            return view(x, s.w, s.h)
        if n == "now":                                   # the same heart on e7, two moves before the end: closer, so that the lower part of that render stays outside
            cam = P.CAMS["king"]
            lay = s.still("views/king0")
            x = s.common(lay, cam, b, dict(key=.62, heart=1.0, edge=.05), (.5, 2.5), .8, swellat=(.5, 2.47, .85))
            x = dolly(x, lay["z"], cam, moved(cam, push=.14 + .10 * u, side=.03 - .06 * u))
            return view(x, s.w, s.h, 1.40, .47, .46, 0, .095 * s.h)
        if n == "why":                                   # she hangs in the air in splinters, his heart behind her
            f = P.frame_of(P.BREAK) + 17 + (f - P.frame_of(s.k["start"])) // 1
            x = s.common(s.brk(f), P.CAMS["face"], b, dict(key=.90, heart=1.3, edge=.05), (.5, 2.5), 0, swellat=(.5, 2.47, .85))
            return view(x, s.w, s.h, 1.05 + .07 * u, .46, .44)
        if n == "face":
            cam = P.CAMS["face"]
            lay = s.still("views/face")
            f0 = P.frame_of(P.BREAK) - P.GLIDE + 1
            if f >= f0:
                lay = s.brk(f)
            x = s.common(lay, cam, b, dict(key=.80, heart=1.1, edge=.05, hlb=.25 * (1 - st(b, 24.4, 25.5)), hl=0), (.5, 2.5), swellat=(.5, 2.47, .85))
            return s.push(x, b)
        if n == "break":
            cam = P.CAMS["face"]
            lay = s.brk(f)
            fl = .55 * math.exp(-max(0, f - P.frame_of(P.BREAK)) / 3.5) + .5 * math.exp(-max(0, f - P.frame_of(P.MATE)) / 4) * (f >= P.frame_of(P.MATE))
            x = s.common(lay, cam, b, dict(key=.85 + fl, heart=1.25 + fl, edge=.05), (.5, 2.5), swellat=(.5, 2.47, .85))
            return s.push(x, b)
        if n in ("king", "after"):
            cam = P.CAMS["king"]
            c0, c1 = P.CRACK
            p = st(b, c0, c1) if n == "king" else 1.0
            lay = s.still("stills/king") if p >= 1 else s.still("views/king0")
            if 0 < p < 1:
                lay = s.crack(p)
            x = s.common(lay, cam, b, dict(key=.72 if n == "king" else .72 * (1 - .75 * st(b, 39.0, P.END)), heart=1.0, edge=.05), (.5, 2.5), .8, swellat=(.5, 2.47, .85))
            c2 = moved(cam, push=.14 + .13 * d, side=-.05 + .03 * d) if n == "king" else moved(cam, push=.46 - .13 * d, side=.04 - .03 * d)
            return view(dolly(x, lay["z"], cam, c2), s.w, s.h)

    def brk(s, f):
        """layers of a frame of the splinters; between two rendered frames the picture is moved along its own flow"""
        d = P.BUILD / "break"
        have = lambda q: (d / f"{q}.lay").exists()
        if have(f):
            return s.big(L.read(d / f"{f}.lay"))
        p, q = (next((f + k * i for i in range(1, 17) if have(f + k * i)), None) for k in (-1, 1))
        if p is None or q is None:
            return s.big(L.read(d / f"{p or q}.lay"))
        A, C = (L.read(d / f"{i}.lay") for i in (p, q))
        a = (f - p) / (q - p)
        if q - p > 4:                                    # draft
            return s.big(A if f - p <= q - f else C)
        g = [(np.clip(tone(cv2.resize(v["key"] + v["heart"], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)), 0, 1).mean(-1) * 255).astype(np.uint8) for v in (A, C)]
        o = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        h, w = A["key"].shape[:2]
        y, x = np.mgrid[:h, :w].astype(np.float32)
        out = {"z": A["z"], "rim": A["rim"]} if "rim" in A else {"z": A["z"]}
        fl = [cv2.resize(o.calc(g[i], g[1 - i], None), (w, h), interpolation=cv2.INTER_LINEAR) * 2 for i in (0, 1)]
        for k in ("key", "heart"):
            out[k] = sum(c * cv2.remap(v[k], np.float32(x - e * m[..., 0]), np.float32(y - e * m[..., 1]), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for v, m, c, e in ((A, fl[0], 1 - a, a), (C, fl[1], a, 1 - a)))
        return s.big(out)

    def big(s, lay):
        """the splinters are rendered smaller than the film: enlarge, bring the edges back"""
        h, w = lay["key"].shape[:2]
        if w >= 1080 or s.w <= w:
            return lay
        out = {}
        for k, v in lay.items():
            v = cv2.resize(v, (1080, 1920), interpolation=cv2.INTER_NEAREST if k == "z" else cv2.INTER_CUBIC)
            if k in ("key", "heart"):
                v = np.maximum(v + .55 * (v - cv2.GaussianBlur(v, (0, 0), 1.3)), 0)
            out[k] = v
        return out

    def push(s, x, b):
        """slow push over face and break, with the shake of the two blows"""
        u = (b - 24) / 7.5
        z = 1.0 + .16 * u + .10 * math.exp(-(b - 24) / .22) + (.55 * max(0, (b - 31.2) / .3) ** 2 if b > 31.2 else 0)
        sh = sum(a * math.exp(-(b - q) / .28) for q, a in ((P.BREAK, 9), (P.MATE, 7)) if b >= q)
        return view(x, s.w, s.h, z, .46, .44, sh * math.sin(b * 61) * s.w / 1080, sh * math.cos(b * 47) * s.w / 1080)

    def crack(s, p):
        """the crack runs: it is uncovered along its way from the heart outwards"""
        a, c = s.still("views/king0"), s.still("stills/king")
        h, w = a["z"].shape
        o = P.CAMS["king"].px([(.5 - .16, 2.5 - .22, .86)], w)[0]
        y, x = np.mgrid[:h, :w].astype(np.float32)
        r = np.hypot(x - o[0], (y - o[1]) * .8) / (.47 * w)
        m = np.clip((p * 1.08 - r) / .035, 0, 1)
        out = {}
        for k in a:
            q = m if a[k].ndim == 2 else m[..., None]
            out[k] = a[k] * (1 - q) + c.get(k, a[k]) * q
        return out

    def frame(s, f):
        b = P.b_of(f / P.FPS)
        n = s.shot(b)
        if n in ("board", "above"):                      # the chessboard is always flat, seen straight from above
            import flat
            if "flat" not in s.v:
                s.v["flat"] = flat.Flat(heart, TILE[0])
            y = finish(s.v["flat"].frame(f, s.t0 if n == "board" else None), f)
            if s.w != 1080:
                y = cv2.resize(y, (s.w, s.h), interpolation=cv2.INTER_AREA)
        else:
            y = grade(s.linear(f).astype(np.float32), f)
        return credit(words(y, b, s.texts), b)


def complete():
    """is every render of the film there?"""
    miss = [f"break/{f}" for f in P.break_frames() if not (P.BUILD / f"break/{f}.lay").exists()]
    miss += [n for n in ("stills/home", "stills/king", "views/face", "views/king0") if not (P.BUILD / f"{n}.lay").exists()]
    miss += [n for n in ("pieces", "heart") if not (P.BUILD / f"flat/{n}.npz").exists()]
    return miss


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "at":                               # at width beat beat ...
        F = Film(int(a[1]))
        for q in a[2:]:
            f = P.frame_of(float(q))
            cv2.imwrite(str(P.BUILD / f"t/at_{f:03d}.png"), (F.frame(f)[..., ::-1] * 255 + .5).astype(np.uint8))
        sys.exit()
