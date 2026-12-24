"""Tools for the acting: time, curves, running, ready poses.  Places in metres; goal line y = 19.2, middle of the goal x = 9.6, a real goal (7.32 x 2.44).  Beats of the song."""
import math
from functools import lru_cache

import numpy as np

import moves as M
import tempo as P
from moves import J, NECK, SPINE, posed                 # noqa: F401

S = 2.4                                                 # metres a square of the pitch
GX, GW, GH, GY = 9.6, 7.32, 2.44, 19.2
RB = .15                                                # the ball of light


def frame(b):
    return math.ceil(P.T(b) * P.FPS - 1e-6)


def beat(i):
    return P.B_IN + i / P.FPS / P.BEAT


def sec(b, b0):
    return (b - b0) * P.BEAT


def sm(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def ramp(b, a, z):
    return sm((b - a) / (z - a))


V = lambda *a: np.array(a, float)
_c = {}


def key(b, name, pts):
    """smooth curve through (beat, value) points that never swings over"""
    from scipy.interpolate import PchipInterpolator
    if name not in _c:
        t = np.array([p[0] for p in pts], float)
        v = np.array([p[1] for p in pts], float)
        _c[name] = (PchipInterpolator(t, v, axis=0, extrapolate=False), t[0], t[-1], v[0], v[-1])
    f, a, z, va, vz = _c[name]
    return va if b <= a else vz if b >= z else f(b)


@lru_cache(None)
def cycle(kind, take, t0, period, pitch, legs, arms, n=48):
    """one double step of a take as a table: leaning, pushed, on the floor; -> (R[n], height[n], metres per cycle)"""
    m = M.take(take, 60, kind)
    h = M.heading(m, t0, t0 + period)
    a, z = M.sample(m, t0)[1], M.sample(m, t0 + period)[1]
    way = float(np.hypot(*(z - a)[:2]))
    Rs, zs = [], []
    p0 = M.sample(m, t0)
    for i in range(n):
        u = i / n
        R, r = M.sample(m, t0 + u * period)
        if u > .75:                                     # the end melts into the beginning
            q = M.sample(m, t0 + (u - 1) * period) if t0 + (u - 1) * period > 0 else p0
            R = M.slerp(R, q[0], (u - .75) / .25 * .9)
        R, r = M.turned((R, r), -h)
        R, r = M.stretch((R, r), M.group(legs=legs, arms=arms, spine=1.0, head=1.0, hips=1.0))
        R, r = M.lean((R, r), pitch, foot=False, kind=kind)
        R, _ = M.bend((R, r), NECK, pitch=-pitch * .75)
        Rs.append(R)
        zs.append(r[2])
    Rs, zs = np.array(Rs), np.array(zs)
    zs = zs - zs.mean()
    need = max(-zs[i] + M.on_ground((Rs[i], np.zeros(3)), kind=kind)[1][2] for i in range(n))
    return Rs, zs + need - .02, way


def run(kind, dist, pos, yaw, take="78_12", t0=.0, period=.53, pitch=16, legs=1.12, arms=1.35, phase=0.0, stride=1.18):
    """runner after `dist` metres at place pos, heading yaw"""
    R, z, way = cycle(kind, take, t0, period, pitch, legs, arms)
    n = len(R)
    u = (dist / (way * stride) + phase) % 1 * n
    i, k = int(u) % n, u % 1
    p = M.slerp(R[i], R[(i + 1) % n], k), V(0, 0, z[i] * (1 - k) + z[(i + 1) % n] * k)
    R, r = M.turned(p, yaw)
    return R, r + V(pos[0], pos[1], 0)


WAY = {}


def along(b, name):
    """place on the path WAY[name] = [(beat, (x, y)), ...], heading, metres run"""
    pts = WAY[name]
    f = lambda t: np.asarray(key(t, "way " + name, pts), float)
    d = .012
    v = f(b + d) - f(b - d)
    if (name, "len") not in _c:
        t = np.linspace(pts[0][0], pts[-1][0], 400)
        q = np.array([f(x) for x in t])
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        yaw = np.degrees(np.unwrap(-np.arctan2(np.gradient(q[:, 0]), np.gradient(q[:, 1]) + 1e-9)))
        _c[name, "len"] = t, L, yaw
    t, L, yaw = _c[name, "len"]
    return f(b), float(np.interp(b, t, yaw)) if np.hypot(*v) > 1e-5 else float(np.interp(b, t, yaw)), float(np.interp(b, t, L))


def runs(b, name, kind="rook", lean=1.0, **kw):
    """runs along his path and leans into the curves"""
    p, yaw, d = along(b, name)
    y1, y0 = along(b + .04, name)[1], along(b - .04, name)[1]
    bank = max(-24, min(24, (y1 - y0) * .55)) * lean
    q = run(kind, d, p, yaw, **kw)
    return M.lean(q, 0, -bank, kind=kind) if abs(bank) > .5 else q


def dribble(b, name, ph=0.0, far=.62, side=.10):
    """the light in front of his feet, touched at every step"""
    p, yaw, d = along(b, name)
    a = math.radians(yaw)
    u = (d / 1.75 + ph) % 1
    f = far + .42 * math.sin(math.pi * u)
    s_ = side * (1 if (d / 1.75 + ph) % 2 < 1 else -1)
    return V(p[0] - math.sin(a) * f + math.cos(a) * s_, p[1] + math.cos(a) * f + math.sin(a) * s_, RB)


# ------------------------------------------------------------------ poses
SLIDE = dict(pitch=-46, roll=-10, sp=26, sr=8, st=-10, hp=22, rf=64, ra=6, rk=4, rp=16, lf=58, la=34, lr=40, lk=122, lp=30, Lf=-62, La=8, Le=8, Rf=20, Ra=78, Re=40)
FLY = dict(pitch=82, roll=0, sp=-14, hp=-46, lf=-10, la=10, lk=18, lp=50, rf=2, ra=6, rk=44, rp=50, Lf=158, La=16, Le=10, Rf=164, Ra=10, Re=6, fist=8)
STARE = dict(pitch=-6, sp=-10, hp=-52, lf=4, la=8, lk=8, rf=-4, ra=8, rk=6, Lf=-6, La=22, Le=18, Rf=2, Ra=20, Re=16, fist=20)
GUARD = dict(pitch=24, sp=16, hp=-34, lf=48, la=26, lk=62, rf=48, ra=26, rk=62, Lf=34, La=44, Le=52, Rf=34, Ra=44, Re=52, fist=10)
WALL = dict(pitch=2, sp=2, hp=-2, lf=2, la=11, lk=2, rf=-2, ra=11, rk=2, Lf=8, La=17, Le=22, Rf=8, Ra=17, Re=22, fist=60)
CROUCH = dict(pitch=38, sp=22, hp=-40, lf=70, lk=88, rf=-6, rk=52, rp=40, Lf=-40, La=16, Le=70, Rf=60, Ra=14, Re=60)
KNEES = dict(yaw=0, pitch=-10, sp=-22, hp=-14, lf=2, la=17, lk=97, lp=62, rf=8, ra=21, rk=103, rp=62, Lf=-38, La=70, Le=16, Rf=-42, Ra=76, Re=14, fist=95)
NONE = dict(yaw=0, pitch=0, roll=0, sp=0, sr=0, st=0, hp=0, hy=0, hr=0, lf=0, la=4, lr=0, lk=4, lp=0, rf=0, ra=4, rr=0, rk=4, rp=0, Lf=0, La=10, Lt=0, Le=12, Lw=0, Rf=0, Ra=10, Rt=0, Re=12, Rw=0, fist=30)


def full(**kw):
    """a pose with every angle written out, for keys that must not forget one"""
    return {**NONE, **kw}


def blend(a, z, k):
    return {q: a.get(q, NONE.get(q, 0)) + (z.get(q, NONE.get(q, 0)) - a.get(q, NONE.get(q, 0))) * k for q in {**a, **z}}


def frozen(kind, x, y, yaw, base, **kw):
    return posed(kind=kind, x=x, y=y, yaw=yaw, **{**base, **kw})
