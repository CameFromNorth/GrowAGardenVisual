"""rendered pictures -> film frames: haze, beams, water, turf, blue fire, drawn lines, the screen, words, tone

  python finish.py TAG pieces [size=1080] [range=0-851] [procs=2]                    all frames, encoded in pieces of 40, resumable
  python finish.py TAG join OUT.mp4 [size=1080] [sound=wav]                          film
  python finish.py TAG png 120 300 ...  [size=1080]                                  single frames -> build/.../TAG_0120.png
"""
import json
import math
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fx
import plan as P
from comp import beams, bug, flame, ground, lamps, line, path3, screen, seg_dist, words, write, ttf
from look import load
from plan import G, HERO, SEC, bt, clamp, fr, smooth, sq

cv2.setNumThreads(1)
ICE = np.array([.95, 1.0, 1.1])
F32 = lambda *a: np.array(a, np.float32)
BLUE = F32(.03, .20, 1.0)
WARM = np.array([1, .965, .92])
DIR = META = None
W0, H0 = 1080, 1920
BEAM = [beams(26.0)]


def setup(tag, size):
    global DIR, META, W0, H0
    DIR = P.OUT / tag
    META = json.loads((DIR / "regions.json").read_text())
    W0, H0 = size, size * 16 // 9


# ------------------------------------------------------------------------------------------------ pictures from disk
def fit(rgb, Z, w, h):
    if rgb.shape[1] != w or rgb.shape[0] != h:
        up = w > rgb.shape[1]
        a = np.log1p(np.maximum(rgb, 0) * 4)
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LANCZOS4 if up else cv2.INTER_AREA)
        if up:                                            # a little crispness back after enlarging
            a = a + (a - cv2.GaussianBlur(a, (0, 0), 1.3 * w / 1080)) * .45
        rgb = np.maximum(np.expm1(a) / 4, 0)
        Z = cv2.resize(Z, (w, h), interpolation=cv2.INTER_NEAREST)
    return rgb.astype(np.float32), Z.astype(np.float32)


def patch(base, name):
    """lay a rendered part over a whole picture, only where the picture has really changed"""
    rgb, Z = base[0].copy(), base[1].copy()
    q = load(DIR / f"{name}.exr")
    box = META[name]
    k = W0 / 1080
    x0, y0, x1, y1 = (int(round(v * k)) for v in box)
    a, z = fit(*q, x1 - x0, y1 - y0)
    o = rgb[y0:y1, x0:x1]
    s = 5 * k
    d = np.abs(np.log1p(a * 6) - np.log1p(o * 6)).max(2)
    m = cv2.GaussianBlur(d, (0, 0), s)
    m = np.clip((m - .055) / .05, 0, 1)
    m = cv2.GaussianBlur(cv2.dilate(m, np.ones((int(9 * k) | 1,) * 2)), (0, 0), s)
    e = np.ones_like(m)                                   # soft edge of the box, except at the picture's border
    n = int(14 * k)
    r = np.linspace(0, 1, n)
    if x0 > 0: e[:, :n] *= r
    if x1 < W0 - 1: e[:, -n:] *= r[::-1]
    if y0 > 0: e[:n] *= r[:, None]
    if y1 < H0 - 1: e[-n:] *= r[::-1][:, None]
    m = np.clip(m * 1.2, 0, 1) * e
    if name + "_parts" in META:                           # statues at rest beside the path stay exactly as they were
        g = np.zeros_like(m)
        for q in META[name + "_parts"]:
            a0, b0, a1, b1 = (int(round(v * k)) for v in q)
            g[max(b0 - y0, 0):max(b1 - y0, 0), max(a0 - x0, 0):max(a1 - x0, 0)] = 1
        m *= np.clip(cv2.GaussianBlur(g, (0, 0), 5 * k) * 1.6, 0, 1)
    rgb[y0:y1, x0:x1] = o * (1 - m[..., None]) + a * m[..., None]
    zo = Z[y0:y1, x0:x1]
    Z[y0:y1, x0:x1] = np.where(m > .5, z, zo)
    return rgb, Z


PL = {}


def plate(p):
    """high camera, position after ply p"""
    if p in PL:
        return PL[p]
    if p in (0, 33):
        r = fit(*load(DIR / f"plate_{p:02d}.exr"), W0, H0)
    else:
        r = patch(plate(p - 1), f"plate_{p:02d}")
    PL[p] = r
    for q in [q for q in PL if isinstance(q, str) or q < p - 1]:
        if q != 0:
            PL.pop(q)
    return r


def picture(f):
    n = P.shot(f)[1]
    if (DIR / f"whole_{f:04d}.exr").exists():             # single test pictures of the high camera
        return fit(*load(DIR / f"whole_{f:04d}.exr"), W0, H0)
    if n == "S":
        return fit(*load(DIR / "plate_S.exr"), W0, H0)
    if n == "H":
        return plate(33)
    if n in "FGI":
        if n not in PL:
            for q in [q for q in PL if isinstance(q, str)]:
                PL.pop(q)
            PL[n] = fit(*load(DIR / f"plate_{n}.exr"), W0, H0)
        a = min(f, fr(P.REST)) if n == "I" else f
        while a > fr(P.shot(f)[2]):
            if (DIR / f"f_{a:04d}.exr").exists():
                return patch(PL[n], f"f_{a:04d}")
            a -= 1
        return PL[n]
    if n == "T":
        base = plate(P.ply_state(bt(f)))
        a = f
        while a > f - 6 and P.moving(bt(f)):
            if (DIR / f"f_{a:04d}.exr").exists():
                return patch(base, f"f_{a:04d}")
            a -= 1
        return base
    a = f
    while a >= 0 and not (DIR / f"f_{a:04d}.exr").exists():
        a -= 1
    return fit(*load(DIR / f"f_{a:04d}.exr"), W0, H0)


def frame_cam(f):
    if P.shot(f)[1] not in "THSFGI":                         # previews: use the camera of the picture that was found
        while f > 0 and not (DIR / f"f_{f:04d}.exr").exists():
            f -= 1
    c = P.camera(f)
    return fx.Cam(c["loc"], c["target"], c["hfov"], W0, H0, c["roll"], c["fstop"], c["focus"])


# ------------------------------------------------------------------------------------------------ weather, water, turf
def rain_clock(b):
    """seconds of rain; stands still in the vision"""
    s = b * SEC
    if b > 41.36:
        t = (min(b, 43.34) - 41.36) * SEC
        s -= t - .10 * (1 - math.exp(-t / .10))
    return s


def rain(x, Z, cam, b, n, seed, col, lo, hi, rad=.0022, v=9.0, rate=1.0, near=(.6, 1.6)):
    r = np.random.default_rng(seed)
    lo, hi = np.array(lo, float), np.array(hi, float)
    p = r.uniform(lo, hi, (n, 3))
    H = hi[2] - lo[2]
    c = rain_clock(b)
    p[:, 2] = lo[2] + (p[:, 2] - lo[2] - v * c * r.uniform(.85, 1.15, n)) % H
    L = np.maximum(v * rate / 50, .012) * r.uniform(.7, 1.3, n)
    q = p + np.c_[L * .06, L * .02, L]
    fx.segments(x, Z, cam, p, q, rad * r.uniform(.6, 1.4, n), np.array(col)[None] * r.lognormal(-.2, .7, n)[:, None], soft=.02, minpx=.65, near=near)


def burst(x, Z, cam, t, at, way, power, seed, keep=None, turf=1.0, shutter=1 / 90, bright=.7):
    """water and torn grass thrown up by a blow, t seconds after it; way = direction of the thrust (0 = all round)"""
    if t <= 0 or t > .95:
        return
    r = np.random.default_rng(seed)
    at = np.array([at[0], at[1]], float)
    way = np.array(way, float)
    n = int(9000 * min(power, 1.3))
    g, drag = 4.9, 1.6
    fade = clamp((.95 - t) / .4)

    def fly(n, s0, u0):
        a = r.uniform(0, 2 * np.pi, n)
        s, u = r.gamma(2.6, .42, n) * s0, r.gamma(2.0, .55, n) * u0
        d = np.c_[np.cos(a), np.sin(a)] + way * .9
        q = (1 - math.exp(-drag * t)) / drag
        p = np.c_[at + np.c_[np.cos(a), np.sin(a)] * .34 + d * (s * q)[:, None], .02 + u * q - g * t * t * .8]
        v = np.c_[d * (s * math.exp(-drag * t))[:, None], u * math.exp(-drag * t) - 2 * g * .8 * t]
        k = p[:, 2] > .012
        if keep is not None:
            k &= keep(a, r.random(n))
        return p[k], v[k], k
    p, v, k = fly(int(1300 * turf * power), 1.7 * power ** .6, 2.1 * power ** .6)
    m = len(p)
    clod = r.random(m) < .4
    size = np.where(clod, r.gamma(2.0, .0013, m) + .0012, .0013)
    d = r.normal(0, 1, (m, 3))
    d *= (np.where(clod, 0, r.uniform(.008, .022, m)) / np.linalg.norm(d, axis=1))[:, None]
    col = np.where(clod[:, None], [[.040, .026, .014]], [[.10, .24, .035]]) * r.uniform(.5, 1.7, (m, 1))
    fx.matter(x, Z, cam, p - v * shutter / 3 - d, p + v * shutter / 3 + d, size, col)
    p, v, k = fly(n, 1.9 * power ** .6, 2.2 * power ** .6)
    m = len(p)
    c = ICE[None] * r.lognormal(-.2, .9, m)[:, None] * bright * fade
    fx.segments(x, Z, cam, p - v * shutter / 2, p + v * shutter / 2, r.gamma(1.5, .0006, m) + .0004, c, soft=.02, minpx=.65, near=(.7, 1.7))
    n = int(260 * power)                                  # mist
    a = r.uniform(0, 2 * np.pi, n)
    s = .3 + r.gamma(3, .16, n) * (1 - math.exp(-5 * t)) * power ** .5
    q = np.c_[at + (np.c_[np.cos(a), np.sin(a)] + way * .6) * s[:, None], r.gamma(2, .08, n) * (.4 + 1.4 * min(t * 3, 1)) * power ** .5]
    fx.segments(x, Z, cam, q, q + r.normal(0, .05, (n, 3)), r.uniform(.04, .13, n) * (1 + t), F32(.0044, .0050, .0062) * fade * bright * 1.4, soft=.25, conserve=False)


def dust(x, Z, cam, t, at, h, seed, col, power=1.0):
    """fine stone powder where a statue breaks"""
    if t <= 0 or t > .5:
        return
    r = np.random.default_rng(seed)
    n = 240
    d = r.normal(0, 1, (n, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    q = np.array([at[0], at[1], h * .45]) + d * [.25, .25, h * .4] + d * (r.gamma(2, .22, n) * (1 - math.exp(-6 * t)))[:, None]
    q[:, 2] = np.maximum(q[:, 2], .02)
    fx.segments(x, Z, cam, q, q + r.normal(0, .02, (n, 3)), r.uniform(.03, .09, n) * (1 + 2 * t), np.array(col) * power * (1 - t / .5) ** 1.5, soft=.15, conserve=False)
    n = 700
    d = r.normal(0, 1, (n, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    v = d * r.gamma(2, .9, n)[:, None] + [0, 0, .6]
    q = np.array([at[0], at[1], h * .45]) + d * .2 + v * (1 - math.exp(-3 * t)) / 3 - [0, 0, 4.9 * t * t]
    k = q[:, 2] > .01
    fx.segments(x, Z, cam, q[k] - v[k] / 200, q[k] + v[k] / 200, .0022, np.array(col) * 30 * power * (1 - t / .5), soft=.02, minpx=.6)


def wake(x, Z, cam, b, n=9000, seed=21, bright=.6):
    """water and grass behind the running rook: every drop leaves his foot at its own moment"""
    r = np.random.default_rng(seed)
    e = 46 + 2 * r.random(n) ** .55
    t = (min(b, 60) - e) * SEC if b <= 48 else P.world_time(b) + (48 - e) * SEC
    k = (t > 0) & (t < .55)
    e, t = e[k], t[k]
    n = len(e)
    if n == 0:
        return
    u = (e - 46) / 2
    y = -3.5 + 7 * u ** 2.35
    sp = 7 * 2.35 * u ** 1.35 / (2 * SEC)                 # units per second
    side = r.choice([-1, 1], n)
    f = np.clip(sp / 9, .05, 1.1)
    v0 = np.c_[side * r.gamma(2.4, .55, n) * f, -r.gamma(2, .5, n) * f + sp * .25, r.gamma(2.2, .75, n) * f]
    q = (1 - np.exp(-1.5 * t)) / 1.5
    p = np.c_[-.5 + side * r.uniform(.15, .38, n), y + r.uniform(-.3, .1, n), np.full(n, .02)] + v0 * q[:, None]
    p[:, 2] -= 4.0 * t * t
    v = v0 * np.exp(-1.5 * t)[:, None]
    v[:, 2] -= 8 * t
    k = p[:, 2] > .012
    p, v, t = p[k], v[k], t[k]
    n = len(p)
    grass = r.random(n) < .16
    d = r.normal(0, .011, (n, 3))
    col = np.where((r.random(n) < .4)[:, None], [[.040, .026, .014]], [[.10, .24, .035]]) * r.uniform(.5, 1.7, (n, 1))
    fx.matter(x, Z, cam, (p - v / 220 - d)[grass], (p + v / 220 + d)[grass], .0016, col[grass])
    w = ~grass
    c = ICE[None] * (r.lognormal(-.2, .9, n) * bright * np.clip((.55 - t) / .3, 0, 1))[:, None]
    fx.segments(x, Z, cam, (p - v / 180)[w], (p + v / 180)[w], (r.gamma(1.5, .0006, n) + .0004)[w], c[w], soft=.02, minpx=.65)


def net_spray(x, Z, cam, t, seed=31, bright=.55):
    if t <= 0:
        return
    r = np.random.default_rng(seed)
    n = 5200
    q = r.normal(0, 1, (n, 3))
    q /= np.linalg.norm(q, axis=1)[:, None]
    c = np.array([P.HIT[0], 5.02, P.HIT[1]])
    late = r.random(n) * .10
    tt = np.maximum(t - late, 0)
    v = q * r.gamma(2.2, .75, n)[:, None] + [0, r.choice([1.6, -.6], p=[.7, .3]), .4]
    p = c + q * [.55, .12, .50] * r.random(n)[:, None] ** .5 + v * ((1 - np.exp(-1.8 * tt)) / 1.8)[:, None] - np.c_[tt * 0, tt * 0, 4.2 * tt * tt]
    k = (tt > 0) & (p[:, 2] > .02)
    vv = v * np.exp(-1.8 * tt)[:, None] - np.c_[tt * 0, tt * 0, 8.4 * tt]
    c = ICE[None] * r.lognormal(-.2, .9, n)[:, None] * bright * clamp((1.2 - t) / .5)
    fx.segments(x, Z, cam, (p - vv / 200)[k], (p + vv / 200)[k], (r.gamma(1.5, .0006, n) + .0004)[k], c[k], soft=.02, minpx=.65)


def crowd_light(x, W, b, power=1.0):
    """the stands: slow warm and cool light over the blocks, phones that breathe; keeps their detail"""
    X, Y, H = W[..., 0], W[..., 1], W[..., 2]
    m = np.clip((H - .55) / .3, 0, 1) * (np.maximum(np.abs(X) - 5.6, np.abs(Y) - 6.1) > .9) * (H < 8.3) * ((np.abs(X) > 3.45) | (H < 7.0) | (Y < 14.6) | (Y > 15.6))
    if m.max() <= 0:
        return x
    a = np.arctan2(Y, X)
    s = b * SEC
    q = .5 + .5 * np.sin(a * 7 + H * .55 + s * .9)
    w = .5 + .5 * np.sin(a * 5 - H * .40 - s * .7 + 2.1)
    k = (1.0 * q ** 3)[..., None] * F32(.05, .42, 1.55) + (1.0 * w ** 3)[..., None] * F32(1.35, .62, .14)
    l = x.mean(2, keepdims=True)
    y = x * .85 + l * k * .85 * power
    c = np.floor(X * 9) * 12.9898 + np.floor(Y * 9) * 78.233 + np.floor(H * 9) * 37.719       # every lamp has its own rhythm, tied to its seat
    h = np.sin(c) * 43758.5453
    h = h - np.floor(h)
    y = y * np.where(l > .35, 1 + .55 * np.sin(s * (1.5 + 3.0 * h[..., None]) + h[..., None] * 40), 1).astype(np.float32)
    m = m[..., None].astype(np.float32)
    return (x * (1 - m) + y * m).astype(np.float32)


def flashes(x, Z, cam, f, n, seed, power=9.0, back=True, hold=2):
    """flash guns in the stands; hold = frames until they are out"""
    r = np.random.default_rng(seed)
    a = r.uniform(-13, 13, n)
    yy = 12.0 + r.uniform(0, 5, n)
    p = np.c_[a, yy if back else -yy, r.uniform(1.2, 7.2, n)]
    when = r.integers(0, 40, n)
    age = (f - when) % 40
    k = age < hold
    g = power * r.lognormal(0, .7, n) * np.clip(1 - age / hold, 0, 1) ** 1.4
    if k.any():
        fx.segments(x, Z + 3, cam, p[k], p[k] + [0, 0, .001], r.uniform(.012, .03, n)[k], np.array([1.0, 1.02, 1.06])[None] * g[k][:, None], soft=3.0)


# ------------------------------------------------------------------------------------------------ drawing
def squares(X, Y, name, w=.5, soft=.03):
    c = sq(name)
    q = np.maximum(np.abs(X - c[0]), np.abs(Y - c[1]))
    return np.clip((w - q) / soft, 0, 1), q


def tracker(x, Z, cam, name, kind, k, col, px=1.4, grow=0.0):
    """one flat bracket around a statue, like a camera that has locked on to it -> its box in pixels"""
    c = sq(name)
    r, h = (P.RAD[kind] if kind else .36) + .05, (P.TOPZ[kind] if kind else .92) + .05
    q = cam.p([(c[0] + a * r, c[1] + b * r, z) for a in (-1, 1) for b in (-1, 1) for z in (0, h)])
    x0, y0, x1, y1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
    g = grow * (x1 - x0)
    x0, y0, x1, y1 = x0 - g, y0 - g, x1 + g, y1 + g
    L = .22 * min(x1 - x0, y1 - y0)
    A, B = [], []
    for X, sx in ((x0, 1), (x1, -1)):
        for Y, sy in ((y0, 1), (y1, -1)):
            A += [(X, Y, 1), (X, Y, 1)]
            B += [(X + sx * L, Y, 1), (X, Y + sy * L, 1)]
    if k > 0:
        n = len(A)
        fx._segs(x, np.full(Z.shape, 1e3, np.float32), np.array(A, float), np.array(B, float), np.full(n, px * W0 / 1080), np.tile(np.array(col, float) * k, (n, 1)), np.full(n, .05))
    return x0, y0, x1, y1


def grow_line(x, Z, cam, C, k, px, col, glow=None):
    """draw the first part k of a curve, with a bright head"""
    n = int(len(C) * clamp(k))
    if n < 2:
        return
    line(x, Z, cam, C[:n], px, col)
    if glow is not None:
        line(x, Z, cam, C[:n], px * 3.6, glow)
    if k < 1:
        fx.segments(x, Z, cam, C[n - 1:n], C[n - 1:n] + [0, 0, .001], px * 3.0, np.array(col) * 1.6, soft=.05, px=True, conserve=False)


def text_in(im, f):
    """the film's words; they rise a little and are sharp after four frames"""
    b = bt(f)
    it = []
    for a, z, rows, x, y, size in P.WORDS:
        if not a <= b < z:
            continue
        k = smooth((f - fr(a) + 1) / 5) * smooth((fr(z) - f) / 4)
        for (t, x0, y0, s, fo, c, an, tr) in words(rows, x, y + (1 - k) * 22, size):
            it.append((t, x0, y0, s, fo, (*c, int(255 * k)), an, tr))
    return write(im, it) if it else im


def scoreboard(im, f):
    b = bt(f)
    n = P.shot(f)[1]
    if n not in "TLMDH":
        return im
    p = P.ply_state(b)
    return bug(im, max(1, (p + 1) // 2) if n != "H" else 17, "1 - 0" if n == "H" else "0 - 0")


# ------------------------------------------------------------------------------------------------ the shots
VOL = {}


def haze(cam, Z, key, *a, **k):
    """volume light; kept while the camera stands still"""
    if key in VOL:
        return VOL[key]
    v = fx.volume(cam, Z, *a, **k)
    if key:
        VOL.clear()
        VOL[key] = v
    return v


def after_moves(x, Z, cam, W, b, strength=1.0):
    """light on the grass that explains the last moves, and the water they throw up"""
    X, Y = W[..., 0], W[..., 1]
    L = np.zeros(x.shape, np.float32)
    P_ = [p for p in P.LAND if P.LAND[p] - P.DUR[p] < b < P.LAND[p] + 1.15 and p != 33]
    for p in P_:
        m = G.plies[p - 1]
        a, z = sq(m.from_square), sq(m.to_square)
        d = b - P.LAND[p]
        k = clamp((d + P.DUR[p]) / .12) if d < 0 else math.exp(-max(0, d - .45) * 5.0)
        i = G.at[p][__import__("chess").square_name(m.to_square)]
        blue = i == HERO
        c = F32(.10, .36, 1.0) if blue else F32(1, .97, .85)
        ma, _ = squares(X, Y, m.from_square)
        mz, q = squares(X, Y, m.to_square)
        on = 1 if d >= 0 else .45                         # the target is lit while he is on his way
        hit = 1.6 * math.exp(-max(d, 0) * 7) if d >= 0 else 0
        L += (ma * .030 * k + mz * (.050 * k * on + .09 * hit) * (.55 + .9 * np.clip(q / .5, 0, 1) ** 3))[..., None] * c
        if p in P.G.dead.values() and 0 <= d < .8:        # a capture: a ring runs through the grass
            R = np.hypot(X - z[0], Y - z[1])
            L += (np.exp(-((R - .35 - 2.2 * (1 - math.exp(-3.2 * d))) / .055) ** 2) * .30 * (1 - d / .8) ** 1.5)[..., None] * c
        here = P.pose(i, b)[0][:2]
        if d < .25 and np.linalg.norm(here - a) > .05:    # his track in the wet grass
            s, u = seg_dist(W, a, here)
            f_ = 1 if d < 0 else 1 - d / .25
            L += (np.exp(-(s / .11) ** 2) * (.02 + .10 * u ** 2) * f_)[..., None] * c
    if P_:
        x = ground(x, W, L * strength)
    for p in P_:
        m = G.plies[p - 1]
        a, z = sq(m.from_square), sq(m.to_square)
        t = (b - P.LAND[p]) * SEC + .03
        w = (z - a) / np.linalg.norm(z - a)
        cap = p in G.dead.values()
        burst(x, Z, cam, t, z, w * .8, .75 if cap else .38, 100 + p, bright=.55)
        if cap:
            i = next(i for i, q in G.dead.items() if q == p)
            at = P.pose(i, P.LAND[p] - P.DUR[p])[0]
            white = G.kind[i].isupper()
            dust(x, Z, cam, t + .02, at, P.TOPZ[G.kind[i].lower()], 200 + p, (.030, .030, .029) if white else (.010, .011, .013), 1.0)
    return x


def high(x, Z, cam, f, b, W, n):
    v = haze(cam, Z, "T", lamps(.20) + BEAM[0], .016, 40)
    x = x * np.exp(-np.clip(Z, 0, 60)[..., None] * .008)
    far = np.maximum(np.abs(W[..., 0]), np.abs(W[..., 1])) - 4.1
    x = x * (1 - .50 * np.clip(far / 2.6, 0, 1) ** .8 * (W[..., 2] < 1.6))[..., None]
    if n == "T":
        x = after_moves(x, Z, cam, W, b)
    else:
        x = explain(x, Z, cam, W, b)
    x = x + v
    flashes(x, Z, cam, f, 60 if n == "T" else 200, 5, 5.0)
    rain(x, Z, cam, b, 3400, 3, (.070, .073, .077), (-7, -4, .1), (7, 11, 7), .0022)
    x = fx.bloom(x, 1.0, 1.1)
    return fx.grade(x, 1.85, 1.06, (1.0, 1.0, 1.0), (.006, .007, .010), .26, .010, f, 1.06)


def explain(x, Z, cam, W, b):
    """why it is mate, drawn in light on the grass"""
    X, Y = W[..., 0], W[..., 1]
    L = np.zeros(x.shape, np.float32)
    k1, k2, k3 = smooth((b - 52.55) / .35), smooth((b - 53.0) / .5), smooth((b - 53.55) / .3)
    pulse = .75 + .25 * math.sin((b - 53) * 2 * math.pi)
    for s, k in (("d8", k1 * .9), ("e8", k1 * 1.5 * pulse), ("d7", k3 * .8), ("e7", k3 * .8)):
        m, q = squares(X, Y, s, .48, .02)
        edge = np.exp(-((q - .45) / .022) ** 2)
        L += ((m * .13 + edge * 1.1) * k)[..., None] * F32(.08, .36, 1.0)
    d, u = seg_dist(W, sq("d1"), sq("d1") + (sq("d8") - sq("d1")) * max(k1, 1e-3))
    L += ((np.exp(-(d / .035) ** 2) * .55 + np.exp(-d / .14) * .10) * (k1 > 0))[..., None] * F32(.05, .28, 1.0)
    e = sq("g5") + (sq("d8") - sq("g5")) * max(k2, 1e-3)
    d, u = seg_dist(W, sq("g5"), e)
    L += ((np.exp(-(d / .030) ** 2) * .55 + np.exp(-d / .12) * .07) * (k2 > 0))[..., None] * F32(.95, .97, 1.0)
    return ground(x, W, L)


def low(x, Z, cam, f, b, W, n):
    """match light, camera at the height of the grass"""
    v = haze(cam, Z, None, lamps(.45) + beams(30.0, n=9), .026, 30)
    x = after_moves(x * np.exp(-np.clip(Z, 0, 60)[..., None] * .010), Z, cam, W, b, .8) + v
    flashes(x, Z, cam, f, 70, 5, 6.0)
    rain(x, Z, cam, b, 2200, 3, (.12, .125, .135), (-6, -5, .05), (6, 11, 7), .0016)
    x = fx.bloom(x, 1.1, 1.0)
    return fx.grade(x, 1.45, 1.06, (1, 1, 1.01), (.004, .007, .014), .28, .010, f, 1.08)


def vision(x, Z, cam, f, b, W, n):
    X, Y = W[..., 0], W[..., 1]
    e = smooth((b - 41.36) / .30)
    lum = x.mean(2, keepdims=True)
    y = x * .62 + lum * F32(.10, .30, .80) * .75
    y = y * (1 + 1.3 * np.clip((.06 - W[..., 2]) / .03, 0, 1) * (np.maximum(np.abs(X), np.abs(Y)) < 4.4))[..., None].astype(np.float32)
    x = x * (1 - e) + y * e
    blue = F32(.08, .24, .85)
    v = haze(cam, Z, None, lamps(.8, np.array(blue)) + beams(12.0, np.array(blue), 7), .028, 30)
    x = x * np.exp(-np.clip(Z, 0, 60) * .012)[..., None] + v * (.3 + .7 * e)
    b3, b8, d7, d1, d8 = (sq(s) for s in ("b3", "b8", "d7", "d1", "d8"))
    hero = path3([(*d1, .10), (-.5, 0, .10), (-.5, 3.3, .12), (-.10, 4.05, .42), (P.HIT[0], 5.0, P.HIT[1])], 60)
    queen = path3([(*b3, .10), (-2.5, 1, .10), (*b8, .10)], 60)
    t = np.linspace(0, 1, 90)[:, None]
    knight = np.c_[d7 * (1 - t) + b8 * t, .12 + 1.75 * t * (1 - t) * 1.25]
    kq, kn, kh = smooth((b - 41.72) / .32), smooth((b - 41.98) / .30), smooth((b - 42.24) / .42)
    L = np.zeros(x.shape, np.float32)
    R = np.hypot(X - d1[0], Y - d1[1])                    # the moment time stops: a ring runs over the pitch
    q = (b - 41.36) / .75
    if q < 1.2:
        L += (np.exp(-((R - 11 * q) / .30) ** 2) * .55 * (1 - q / 1.2))[..., None] * F32(.12, .45, 1.0)
    d, _ = seg_dist(W, d1, d1 + (d8 + [0, .5] - d1) * max(kh * 1.15, .001))
    L += ((np.exp(-(d / .030) ** 2) * .55 + np.exp(-d / .16) * .12) * (kh > 0))[..., None] * F32(.05, .26, 1.0)
    d, _ = seg_dist(W, b3, b3 + (b8 - b3) * max(kq, .001))
    L += ((np.exp(-(d / .022) ** 2) * .22 + np.exp(-d / .12) * .025) * (kq > 0))[..., None] * F32(.65, .82, 1.0)
    for s, k in (("b8", kq), ("d8", kh)):
        m, q = squares(X, Y, s, .44, .02)
        L += ((np.exp(-((q - .44) / .016) ** 2) * .35 + m * .03) * k)[..., None] * F32(.12, .42, 1.0)
    x = ground(x, W, L)
    grow_line(x, Z, cam, queen, kq, 1.2, (.55, .75, 1.1))
    grow_line(x, Z, cam, knight, kn, 1.2, (.55, .75, 1.1))
    grow_line(x, Z, cam, hero, kh, 1.7, (.35, .9, 3.0), (.004, .03, .16))
    names = []
    w = np.array((.62, .74, .98))
    for s, p, a in (("d1", "r", 41.50), ("b3", "q", 41.58), ("b8", "", 41.78), ("d7", "n", 41.66), ("e8", "k", 41.86)):
        k = smooth((b - a) / .10)
        if k <= 0:
            continue
        g = .5 * (1 - smooth((b - a) / .16))
        flick = 1.8 if b - a < .10 else 1.0
        box = tracker(x, Z, cam, s, p, k * flick * (1.7 if s == "e8" else 1.0), w, 1.6 if s in ("e8", "d1") else 1.3, g)
        names.append((s, box, k))
    for s, p in (("g5", "b"), ("f8", "b"), ("h8", "r"), ("a7", "p"), ("g7", "p")):
        tracker(x, Z, cam, s, p, .13 * e, w, 1.0)
    rate = math.exp(-(b - 41.36) * SEC / .10)
    rain(x, Z, cam, b, 3200, 3, F32(.30, .46, .82), (-6, -5, .05), (6, 10, 7), .0040, rate=rate, near=(1.6, 2.8))
    x = fx.bloom(x, 1.15, .75)
    im = fx.grade(x, 1.45 + .85 * e, 1.0, tuple(np.array([1, 1, 1]) * (1 - e) + np.array([.92, .98, 1.10]) * e), (.004, .010, .030), .34, .010, f, 1.08).astype(np.float32)
    it = []
    S, M = "SairaExtraCondensed-Bold.ttf", "SairaExtraCondensed-Medium.ttf"
    k_ = 1080 / W0
    for s, (x0, y0, x1, y1), k in names:
        c = sq(s)
        sc = np.clip((x1 - x0) * k_ / 105, .85, 1.35)
        xx, yy = max(x0 * k_, 40), y0 * k_ - 10
        a = int(255 * k)
        it += [(s, xx, yy, 46 * sc, S, (255, 255, 255, a), "l", 1), (f"x {int(c[0] + 4.5)}  y {int(c[1] + 4.5)}", xx + 48 * sc, yy, 25 * sc, M, (170, 200, 245, a), "l", .5)]
    return write(im, it)


def tail(b, n=60, back=.42):
    """where the rook has been"""
    y = np.array([P.pose(HERO, max(46, b - back * (1 - i / (n - 1))))[0][1] for i in range(n)])
    return np.c_[np.full(n, -.5), y - .10, .16 + .12 * np.linspace(0, 1, n)]


def hero_shot(x, Z, cam, f, b, W, n):
    """the run, the goal, slow motion behind the net"""
    c = np.array([-.5, 3.5])
    t = P.world_time(b)
    behind = n == "G"
    hot = smooth((b - 47.3) / .7)
    v = haze(cam, Z, None, lamps(.45 + .15 * hot) + beams(22.0 + 14 * hot, n=11), .028 + .010 * hot * math.exp(-max(0, b - 48) * 3), 30)
    if behind:                                            # light from the far side hangs in the wet air: the king stands dark before it
        far = [((x_, -12.0, 9.0), (x_ * .1, 2.0, 0), WARM * k_, .15) for x_, k_ in ((-8.5, 1.0), (2.0, 1.1), (9.5, .9))]
        v = v * .4 + fx.volume(cam, Z, far, .050, 30)
    x = x * np.exp(-np.clip(Z, 0, 60) * .010)[..., None] + v
    if not behind:
        x = screen(x, Z, cam, "1 - 0" if b >= 48 - 1e-6 else "0 - 0", 1.5 * (1 + 1.2 * math.exp(-max(0, b - 48) * 6) * (b >= 48)))
    L = np.zeros(x.shape, np.float32)
    y = P.pose(HERO, b)[0][1]
    d, q = seg_dist(W, np.array([-.5, -3.5]), np.array([-.5, max(y, -3.49)]))
    k = clamp((b - 46.4) / .8) * (1 if b < 48 else .35 + .65 * math.exp(-(b - 48) * 1.5))
    L += ((np.exp(-(d / .30) ** 4) * .16 + np.exp(-(d / .07) ** 2) * .22) * k * (.10 + .90 * q ** 2.5))[..., None] * F32(.03, .20, 1.0)
    if t > 0:                                             # shock ring
        R = np.hypot(W[..., 0] - c[0], W[..., 1] - c[1])
        r0 = .40 + 5.2 * (1 - math.exp(-2.6 * t)) / 2.6 * 1.6
        L += ((np.exp(-((R - r0) / .07) ** 2) * .8 + np.exp(-((R - r0 + .16) / .16) ** 2) * .20) * math.exp(-t * 3.0))[..., None] * F32(.30, .55, 1.0)
    x = ground(x, W, L)
    if b >= 47.7:                                         # the ball stays the brightest thing in the net for its first half second
        k = 1 - smooth((b - 48.95) / .7) if not behind else .25
        c_ = P.ball(b)[0]
        (u, w_, dz), = cam.p([c_])
        rr = P.BR * cam.k / max(dz, .05)
        yy, xx = np.ogrid[0:x.shape[0], 0:x.shape[1]]
        d_ = np.hypot(xx - u, yy - w_) / rr
        on = np.clip((1.06 - d_) / .08, 0, 1) * (np.abs(Z - dz) < P.BR * 1.6)
        ring = np.exp(-((d_ - 1.0) / 1.7) ** 2) * (d_ > 1.0) * (Z > dz - P.BR)
        x = x * (1 + 1.5 * k * on - .42 * k * ring)[..., None].astype(np.float32)
    if 46.35 < b < 48.5:
        k = smooth((b - 46.4) / .9) * (1 if b < 48 else math.exp(-(b - 48) * 6))
        flame(x, Z, cam, tail(min(b, 48)), .20, (.02, .16, 1.15), (.35, .65, 1.4), 220, 3, .10 * k, .9)
    if b > P.SHOT and t < .30:                            # the ball's own line
        k = 1 if t <= 0 else math.exp(-t * 14)
        B = np.array([P.ball(P.SHOT + (min(b, 48.12) - P.SHOT) * u)[0] for u in np.linspace(0, 1, 50)])
        B = B[np.r_[True, np.abs(np.diff(B, axis=0)).sum(1) > 1e-4]]
        B = B[cam.p(B)[:, 2] > 1.3]
        if len(B) > 6:
            flame(x, Z, cam, B, .085, (.02, .18, 1.3), (.6, .9, 1.5), 110, 5, .12 * k, .8, .8, near=(1.6, 3.2))
            q = B[:-4]
            z = np.clip((cam.p(q)[:, 2] - 1.6) / 1.6, 0, 1)[1:, None] * np.linspace(0, 1, len(q) - 1)[:, None]
            fx.segments(x, Z, cam, q[:-1], q[1:], 1.6, np.array([[.12, .36, 1.4]]) * k * z, soft=.05, px=True, conserve=False)
    wake(x, Z, cam, b)
    if t > 0:
        away = lambda a, r: (np.sin(a) > -.15) | (r < .22) if not behind else (np.sin(a) < .2) | (r < .30)
        burst(x, Z, cam, t + .012, c, (-.35, .1), 1.35, 11, away, 1.2, 1 / 120, .75)
        net_spray(x, Z, cam, t)
    flashes(x, Z, cam, f, int(60 + 420 * (b >= 48)), 9, 8.0, not behind, 2 if b < 48 else 9)
    rate = 1.0 if b < 48.2 else .28
    rb = b if b < 48.2 else 48.2 + (P.world_time(b) - P.world_time(48.2)) / SEC
    rain(x, Z, cam, rb, 2200, 3, (.17, .175, .19), (-5, -5, .05), (5, 11, 8), .0014, rate=max(rate, .3))
    raw = x
    x = fx.bloom(x, 1.2 + .8 * math.exp(-max(0, b - 48) * 5) * (b >= 48), .95)
    boom = math.exp(-(b - 48) * 5) if b >= 48 else 0
    i = f - fr(48)
    if i in (0, 1):                                       # two frames of pure contrast
        l = raw.mean(2, keepdims=True)
        s = np.clip((np.log2(np.maximum(l, 1e-4)) + (2.6 if i == 0 else 2.2)) / 1.1, 0, 1)
        s = s * s * (3 - 2 * s)
        b_ = np.clip((raw[..., 2:] - 1.15 * raw[..., :1]) / np.maximum(l, .02), 0, 1)
        ink, paper = F32(.001, .004, .020), F32(3.2, 3.3, 3.5)
        y = ink * (1 - s) + (paper * (1 - b_) + F32(.10, .55, 4.0) * b_) * s
        x = y if i == 0 else y * .55 + x * .45
    return fx.grade(x, 1.20 + .25 * boom, 1.06, (1, 1, 1.02), (.004, .008, .018), .28, .010, f, 1.10)


def fallen(x, Z, cam, f, b, W, n):
    v = haze(cam, Z, None, lamps(.5) + beams(26.0, n=9), .026, 30)
    x = x * np.exp(-np.clip(Z, 0, 60)[..., None] * .010) + v
    t = (b - P.FALL1) * SEC
    for q, p, s in ((.55, .55, 61), (1.15, .7, 62)):
        burst(x, Z, cam, t + .02, np.array([.5, 3.5]) + P.FALL * (P.RAD["k"] + q), P.FALL * .4, p, s, bright=.6)
    flashes(x, Z, cam, f, 200, 9, 7.0, True, 6)
    rain(x, Z, cam, b, 2200, 3, (.15, .155, .17), (-5, -5, .05), (5, 11, 8), .0014)
    x = fx.bloom(x, 1.15, 1.0)
    return fx.grade(x, 1.14, 1.05, (1, 1, 1.02), (.004, .008, .018), .30, .010, f, 1.10)


def stadium(x, Z, cam, f, b, W, n):
    """the screen: 0 - 0 in the first frame, 1 - 0 in the last"""
    last = n == "S"
    B = beams(22.0, n=9)
    if last:                                              # the show lights sweep and breathe
        B = [(p, (t[0] + 1.6 * math.sin(b * .9 + i * 1.7), t[1], t[2]), c * (1 + .5 * math.sin(b * 1.6 + i * 2.3)), w) for i, (p, t, c, w) in enumerate(B)]
    v = haze(cam, Z, None, lamps(.5) + B, .024, 30)
    x = x * np.exp(-np.clip(Z, 0, 60)[..., None] * .008) + v
    k = 1.0
    if last:
        k = 0 if b < 58.42 else (.25 if int((b - 58.42) * 24) % 2 and b < 58.65 else 1.0) * (1 + 1.5 * math.exp(-(b - 58.65) * 4) * (b > 58.65))
    if last or b < 10.4:
        x = screen(x, Z, cam, "1 - 0" if last else "0 - 0", 1.7 * k)
    else:                                                 # the camera is flying: the picture on the screen is smeared like the rest
        for g in np.linspace(-.25, .25, 7):
            c = P.camera(f + g)
            x = screen(x, Z, fx.Cam(c["loc"], c["target"], c["hfov"], W0, H0, c["roll"]), "0 - 0", 1.7 / 7)
    flashes(x, Z, cam, f, 360 if last else 60, 9, 6.0, True, 7 if last else 2)
    rain(x, Z, cam, b, 2600, 3, (.10, .105, .112), (-7, 0, .1), (7, 14, 12), .0020)
    x = fx.bloom(x, 1.15, 1.0)
    e = smooth((b - 10.5) / 1.2) if not last else 0
    im = fx.grade(x, 1.35 + .5 * e, 1.06, (1, 1, 1.01), (.005, .007, .013), .28, .010, f, 1.06)
    if last:
        a = int(255 * smooth((b - 59.1) / .4) * smooth((62 - b) / .25))
        S, M = "SairaExtraCondensed-Bold.ttf", "SairaExtraCondensed-Medium.ttf"
        im = write(im.astype(np.float32), [("CamefromXegave", 540, 1190, 84, S, (250, 250, 248, a), "m", 1.5), ("morphy, 1858", 540, 1262, 52, M, (200, 205, 214, a), "m", 1.5)])
    return im


SHOT = dict(T=high, H=high, L=low, M=low, D=low, V=vision, E=hero_shot, F=hero_shot, G=hero_shot, I=fallen, A=stadium, S=stadium)


def frame(f):
    b = bt(f)
    n = P.shot(f)[1]
    x, Z = picture(f)
    cam = frame_cam(f)
    x = np.ascontiguousarray(x.copy())
    W = cam.world(Z)
    if n != "V":
        x = crowd_light(x, W, b)
    im = SHOT[n](x, Z, cam, f, b, W, n)
    im = im.astype(np.float32)
    mv = P.frame_move(f)                                  # slow push where the 3-D camera rests, done on the finished picture
    if mv:
        s, cx, cy, dx, dy = mv
        im = cv2.warpAffine(im, np.float32([[s, 0, (cx * (1 - s) + dx) * W0], [0, s, cy * H0 * (1 - s) + dy * W0]]), (W0, H0), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    im = scoreboard(im, f)
    im = text_in(im, f)
    return np.clip(im + .5, 0, 255).astype(np.uint8)


def work(a):
    f, tag, size = a
    if DIR is None:
        setup(tag, size)
        import numba
        numba.set_num_threads(1)
    return frame(f).tobytes()


X264 = ["-c:v", "libx264", "-profile:v", "high", "-preset", "slow", "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]


def segments(tag, size, a, z, procs, crf, step=40):
    """finished frames go straight into short pieces of film (first and only encoding); pieces that exist are kept"""
    out = P.OUT / f"{tag}_seg{size}"
    out.mkdir(exist_ok=True)
    h = size * 16 // 9
    with Pool(procs) as pool:
        for s in range(a, z, step):
            e = min(s + step, z)
            q = out / f"{s:04d}_{e:04d}.mp4"
            if q.exists():
                continue
            tmp = out / f"tmp_{q.name}"
            enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size}x{h}", "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                                    *X264, "-crf", crf, "-g", "40", "-video_track_timescale", "15360", str(tmp)], stdin=subprocess.PIPE)
            for raw in pool.imap(work, [(f, tag, size) for f in range(s, e)], chunksize=2):
                enc.stdin.write(raw)
            enc.stdin.close()
            assert enc.wait() == 0
            tmp.rename(q)
            print("piece", q.name, flush=True)
    print("pieces done", flush=True)


def join(tag, size, dst, sound=None):
    """put the pieces together without encoding them again, add the sound"""
    src = P.OUT / f"{tag}_seg{size}"
    L = src / "list.txt"
    L.write_text("".join(f"file '{q.name}'\n" for q in sorted(src.glob("[0-9]*.mp4"))))
    snd = ["-i", str(sound), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "320k", "-ar", "48000"] if sound else ["-an"]
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(L), *snd, "-c:v", "copy", "-movflags", "+faststart", str(dst)], check=True)


if __name__ == "__main__":
    tag = sys.argv[1]
    opt = dict(a.split("=") for a in sys.argv[2:] if "=" in a)
    pos = [a for a in sys.argv[2:] if "=" not in a]
    size = int(opt.get("size", 1080))
    if pos[0] == "png":
        setup(tag, size)
        for f in map(int, pos[1:]):
            cv2.imwrite(str(P.OUT / f"{tag}_{f:04d}.png"), frame(f)[..., ::-1])
    elif pos[0] == "pieces":
        a, z = (int(v) for v in opt.get("range", f"0-{P.N}").split("-"))
        segments(tag, size, a, z, int(opt.get("procs", 2)), opt.get("crf", "16"))
    else:                                                 # join OUT.mp4 [sound=wav]
        join(tag, size, pos[1], opt.get("sound"))
