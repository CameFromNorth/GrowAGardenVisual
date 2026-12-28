"""Where everything is at second t: pieces, lamp, light, camera. Numbers only, shared by the renderer (render.py) and the water (comp.py)."""
import math
from functools import lru_cache

import chess
import numpy as np

import plan as P

R = .62
TOP = dict(p=.94 * .90, n=1.17 * .98, b=1.44 * .86, r=1.12 * .92, q=1.69 * .86, k=2.12 * .84)
clamp = lambda u: min(1.0, max(0.0, u))
smooth = lambda u: clamp(u) ** 2 * (3 - 2 * clamp(u))
smoother = lambda u: clamp(u) ** 3 * (clamp(u) * (6 * clamp(u) - 15) + 10)
lerp = lambda a, b, u: np.asarray(a, float) * (1 - u) + np.asarray(b, float) * u
io = lambda u, p=2.2: clamp(u) ** p / (clamp(u) ** p + (1 - clamp(u)) ** p + 1e-12)
at = lambda q: np.array((chess.square_file(q) + .5, chess.square_rank(q) + .5, chess.square_rank(q) * R))
tread = lambda y: max(0, min(8, math.floor(y))) * R
G, FINAL = P.game()
CROSS = TOP["k"] * .905                                 # height of the lamp on the king
G1 = at(chess.G1)
QREST = (np.array((5.72, -.86, .02)), 96.0, 166.0)       # the white queen on the sea floor: place, lean, turn
SWAP = 1.98                                             # hook: the last position is changed for the first one, in the dark


# ================================================================================================================ pieces
def glide(m):
    """how long a move is on its way"""
    i = m["i"]
    if i < 16:
        return .44
    if i < 20:
        return .52
    return 1.05 if m["piece"] == "k" else .74 if i < 34 else 1.25


def path(m, u, q=None, a=None, b=None):
    """a move in water: it lifts, drifts and settles"""
    a, b = at(m["a"] if a is None else a), at(m["b"] if b is None else b)
    dz, d = b[2] - a[2], math.hypot(*(b - a)[:2])
    knight = m["piece"] in "nN"
    if dz > .01:
        h, v = io((u - .10) / .90, 2.1), io(u / .72, 2.0)
    elif dz < -.01:
        h, v = io(u / .82, 2.0), io((u - .12) / .88, 1.9)
    else:
        h, v = io(u, 2.1), 0.0
    p = lerp(a, b, h)
    z = a[2] + dz * v
    lift = (.42 if knight else .20) + .03 * d
    z += lift * math.sin(math.pi * clamp(u)) ** 1.1
    for e in (-.34, 0, .34):                            # never through a step
        z = max(z, min(tread(p[1] + e), max(a[2], b[2])) + (.05 * math.sin(math.pi * u) if .02 < u < .98 else 0))
    p[2] = z
    s = math.sin(2 * math.pi * clamp(u)) * .5 + .5 * math.sin(math.pi * clamp(u))
    k = (b - a)[:2] / max(d, 1e-6) * min(.24, .05 + .05 * d) * s
    return p, (float(k[0]), float(k[1]))                 # place and lean: against the water


_names = {}


@lru_cache(None)
def track():
    """identity of every piece: list of (id, symbol, [(ply index, from, to)], captured at ply or None)"""
    pos = {q: (f"{p}_{chess.square_name(q)}", p) for q, p in G[0]["before"].items()}
    T = {n: dict(sym=p, home=q, moves=[], gone=None) for q, (n, p) in pos.items()}
    for m in G:
        if m["cap"]:
            n, _ = pos.pop(m["b"])
            T[n]["gone"] = m["i"]
        n, p = pos.pop(m["a"])
        T[n]["moves"].append((m["i"], m["a"], m["b"]))
        pos[m["b"]] = (n, p)
        if m["rook"]:
            n, p = pos.pop(m["rook"][0])
            T[n]["moves"].append((m["i"], *m["rook"]))
            pos[m["rook"][1]] = (n, p)
    return T


WQ = "Q_d1"
FOAM = .40                                              # seconds in which a taken piece turns to foam


def pieces(t):
    """{id: dict(sym, loc, lean (x, y radians), spin, foam 0..1)}; a piece that is gone is left out"""
    out = {}
    hook = t < SWAP
    tt = P.DUR if hook else t
    for n, d in track().items():
        loc, lean, spin, foam, go = at(d["home"]), (0.0, 0.0), 0.0, 0.0, None
        for i, a, b in d["moves"]:
            m = G[i]
            g = glide(m)
            u = (tt - (P.LAND[i] - g)) / g
            if u <= 0:
                break
            if u >= 1:
                loc, go = at(b), None
            else:
                loc, lean = path(m, u, None, a, b)
                go = i
        if d["gone"] is not None:
            c = P.LAND[d["gone"]] - .30
            if n == WQ:
                if tt > P.LAND[d["gone"]] - .58:
                    loc, lean, spin = queen_falls(tt)
            elif tt > c:
                foam = (tt - c) / FOAM
                if foam >= 1:
                    continue
        out[n] = dict(sym=d["sym"], loc=loc, lean=lean, spin=spin, foam=foam, go=go)
    return out


def queen_falls(t):
    """he takes her; she tips over the edge and sinks beside the stairs, always deeper than he is"""
    t0 = P.LAND[21] - .58
    u = t - t0
    if t > 30:
        c, lean, turn = QREST
        return c, (math.radians(lean) * math.cos(math.radians(turn)), -math.radians(lean) * math.sin(math.radians(turn))), .4
    s = 1 - math.exp(-u * 1.6)
    y = 6.5 - .5 * s - 1.05 * max(0, u - .45) ** 1.05
    x = 7.5 + .24 * s + .12 * math.sin(u * 1.5)
    z = max(6 * R * (1 - .0) + .75 * smooth(u / .5) - .72 * max(0, u - .55) ** 1.06, 0 if y > 0 else -3)
    return np.array((x, y, z)), (1.15 * s + .25 * math.sin(u * 1.3), .55 * smooth(u / 3) + .2 * math.sin(u * .9)), .5 * u


# ================================================================================================================ king and lamp
def king(t):
    p = pieces(max(t, SWAP + .01))["k_e8"]
    return p["loc"], p["lean"]


def depth(t):
    """rank the king is at, smooth, 7 ... 0"""
    return king(t)[0][2] / R


@lru_cache(None)
def _slow():
    """the same, without steps: what light and camera follow"""
    ts = np.arange(0, P.DUR + 2, 1 / 30)
    d = np.array([king(min(v, P.DUR))[0] for v in ts])
    k = np.exp(-(np.arange(-45, 46) / 17.0) ** 2)
    k /= k.sum()
    return ts, np.stack([np.convolve(np.pad(c, 45, mode="edge"), k, "valid") for c in d.T], -1)


def slow_king(t):
    ts, d = _slow()
    return np.array([np.interp(t, ts, c) for c in d.T])


def lamp(t):
    """place of the flame, and its strength 0..1. Hook: it leaves the king on the first kick and rises to the surface"""
    f = 1 + .05 * math.sin(t * 9.1) + .04 * math.sin(t * 13.7 + 1)
    a = G1 + (0, 0, CROSS)
    b = at(chess.E8) + (0, 0, CROSS)
    if t < P.LIFT:
        return a, f
    if t < P.TOPT:
        u = (t - P.LIFT) / (P.TOPT - P.LIFT)
        e = io(u, 2.0)
        p = lerp(a, b, e)
        return p + ((1 - e) * .5 * math.sin(e * 5), -1.6 * math.sin(math.pi * e), .5 * math.sin(math.pi * e)), f
    p, l = king(t)
    c = np.array((math.sin(l[0]), math.sin(l[1]), math.cos(math.hypot(*l)))) * CROSS
    return p + c, f


# ================================================================================================================ camera
def cam(tx, ty, tz, el, d, az=0.0, fov=44.0, roll=0.0):
    e, a = math.radians(el), math.radians(az)
    t = np.array((tx, ty, tz), float)
    return np.r_[t + d * np.array((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))), t, fov, roll]


DEEP = np.r_[(4.45, -6.05, 1.02), (5.72, .60, 2.20), 49.0, 0.0]                 # hook and last picture: his height, looking up the stairs
TOPV = cam(4.0, 4.30, 2.75, 39, 21.6)
KEYS = [                                                # second, camera, easing to it
    (0.0, DEEP + np.r_[(-.10, -.10, .02), (0, 0, 0), 0, 0], "io"),
    (P.LIFT, DEEP, "io"),
    (P.TOPT, TOPV, "lift"),
    (17.62, TOPV, "io"),
    (P.SAC, cam(4.90, 5.00, 3.35, 35.5, 16.6), "in"),
    (P.KICK(1), cam(5.20, 5.15, 3.40, 35, 15.4), "io"),
    (P.KICK(3), cam(5.30, 4.55, 2.95, 34, 14.6), "lin"),
    (P.KICK(5), cam(5.20, 3.85, 2.62, 33, 14.3), "lin"),
    (P.KICK(7), cam(5.00, 3.25, 2.24, 32.5, 14.0), "lin"),
    (P.KICK(9), cam(5.00, 2.68, 1.92, 32.5, 13.9), "lin"),
    (P.KICK(11), cam(5.05, 2.28, 1.70, 32.5, 14.1), "lin"),
    (P.KICK(13), cam(4.60, 2.42, 1.72, 33.5, 16.2), "io"),
    (P.MATE, cam(3.93, 2.75, 1.85, 35, 18.7), "io"),
    (45.60, cam(3.93, 2.75, 1.85, 34.3, 18.4), "lin"),
    (47.40, DEEP + np.r_[(-.25, -.45, .05), (0, 0, .1), 0, 0], "io"),
    (P.DUR, DEEP + np.r_[(-.10, -.10, .02), (0, 0, 0), 0, 0], "out"),
]


@lru_cache(None)
def _spline():
    """the sinking part as one smooth line"""
    from scipy.interpolate import PchipInterpolator
    k = [q for q in KEYS if P.SAC <= q[0] <= P.MATE]
    return PchipInterpolator([q[0] for q in k], np.stack([q[1] for q in k]))


DEEPB = np.r_[(3.02, -3.55, .42), (5.70, .25, 1.12), 50.0, 0.0]                # the other first picture: the queen on the sea floor, he behind her
HOOK = "a"                                              # which first picture; set by render.py and comp.py


def camera(t):
    """eye, target, fov (vertical degrees), roll"""
    t = max(0.0, t)
    if P.SAC <= t <= P.MATE:
        c = _spline()(t)
    else:
        for (a, p, _), (b, q, w) in zip(KEYS, KEYS[1:]):
            if a <= t <= b or b == KEYS[-1][0]:
                if HOOK == "b" and a < P.TOPT:
                    p, q = (DEEPB + np.r_[(-.05, -.05, 0), (0, 0, 0), 0, 0], DEEPB) if a == 0 else (DEEPB, q)
                u = clamp((t - a) / (b - a))
                e = dict(io=smooth(u), lin=u, out=1 - (1 - u) ** 2.2, lift=io(u, 2.1), **{"in": u ** 2.6})[w]
                c = lerp(p, q, e)
                break
    return c[:3], c[3:6], float(c[6]), float(c[7])


DRIFT = False                                           # comp.py: True


def drift(t):
    """a slow push and sway through the opening; it is not rendered, warp.py moves the finished pictures"""
    a, b = P.TOPT, 17.60
    if not DRIFT or not a < t < b:
        return np.zeros(3), np.zeros(3)
    u = (t - a) / (b - a)
    e = smooth(u / .10) * smooth((1 - u) / .14)
    f = np.array((0, .777, -.629))                       # the way the camera looks
    return e * (f * (.25 + .60 * smooth(u)) + (.28 * math.sin(2 * math.pi * u * 1.15), 0, .16 * math.sin(2 * math.pi * u * .8 + 1))), e * np.array((.07 * math.sin(2 * math.pi * u * 1.15), 0, 0))


class Proj:
    """world -> px in a picture of w x h; true: as rendered"""
    def __init__(s, t, w=P.W, h=P.H, true=False):
        s.eye, s.target, fov, roll = camera(t)
        if not true:
            a, b = drift(t)
            s.eye, s.target = s.eye + a, s.target + b
        f = s.target - s.eye
        s.f = f / np.linalg.norm(f)
        r = np.cross(s.f, (0, 0, 1.0))
        r /= np.linalg.norm(r)
        u = np.cross(r, s.f)
        c, q = math.cos(roll), math.sin(roll)
        s.r, s.u = r * c + u * q, u * c - r * q
        s.k, s.w, s.h = h / 2 / math.tan(math.radians(fov) / 2), w, h

    def __call__(s, p):
        v = np.asarray(p, float) - s.eye
        z = v @ s.f
        return s.w / 2 + (v @ s.r) / z * s.k, s.h / 2 - (v @ s.u) / z * s.k, z


# ================================================================================================================ light
def light(t):
    """strength of every lamp of the scene; sink 0 at the surface, 1 at the bottom"""
    if t < P.SAC:
        s = 1.0 if t < SWAP else 0.0
    else:
        s = 1 - slow_king(t)[2] / (7 * R)
    k = np.array((0, .14, .28, .43, .57, .71, .86, 1.0))
    f = lambda *v: float(np.interp(s, k, v))
    return dict(sink=s, sun=f(1, .95, .70, .40, .10, .03, .01, .005), sky=f(1, .95, .75, .48, .27, .22, .20, .19), side=f(.0, .2, .6, .9, 1, 1, 1, 1), lamp=f(.40, .5, .7, .9, 1, 1, 1, 1))
