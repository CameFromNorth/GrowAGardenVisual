"""The 3D pictures: geometry, light and camera path, shared by the renderer (photo.py) and the compositor (render.py).

One unit = one board square.  Wall y = 0 (camera on the -y side), floor z = 0.
"""
import math
from pathlib import Path

import numpy as np

import plan as P

BUILD = P.BUILD
KINDS = ("pawn", "knight", "bishop", "rook", "queen", "king")
FOV = 31.5


def clamp(u):
    return min(1.0, max(0.0, u))


def io(u, p=2.6):
    u = clamp(u)
    return u ** p / (u ** p + (1 - u) ** p)


def mix(a, b, u):
    return tuple(x + (y - x) * u for x, y in zip(a, b))


# ---- camera maths ---------------------------------------------------------------------------------------------------------
def frame(c):
    o, t, up = np.array(c["o"], float), np.array(c["t"], float), np.array(c.get("up", (0, 0, 1)), float)
    f = t - o
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    return o, r, np.cross(r, f), f, P.H / 2 / math.tan(math.radians(c["fov"] / 2))


def project(c, p):
    o, r, u, f, k = frame(c)
    v = np.array(p, float) - o
    return P.W / 2 + v @ r / (v @ f) * k, P.H / 2 - v @ u / (v @ f) * k


def plane(c, y=0.0):
    """homography: (x, z) on the plane y = const -> screen px"""
    o, r, u, f, k = frame(c)
    cols = []
    for e in (np.array([1., 0, 0]), np.array([0, 0, 1.]), np.array([0, y, 0]) - o):
        cols.append([e @ r * k + e @ f * P.W / 2, -(e @ u) * k + e @ f * P.H / 2, e @ f])
    return np.array(cols).T


def window(ph, o, t, w, h, e, nx=2, nz=3, bar=.07):
    """a window of nx x nz panes at o, facing t: its panes show up in the lacquer"""
    o, t = np.array(o, float), np.array(t, float)
    f = (t - o) / np.linalg.norm(t - o)
    r = np.cross(f, [0, 0, 1.])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    pw, pz = (w - bar * (nx - 1)) / nx, (h - bar * (nz - 1)) / nz
    out = {}
    for i in range(nx):
        for j in range(nz):
            c = o + r * ((i + .5) * pw + i * bar - w / 2) + u * ((j + .5) * pz + j * bar - h / 2)
            out[f"win{i}{j}"] = ph.lamp(c.tolist(), (c + f).tolist(), pw / 2, pz / 2, e)
    return out


FOOT = dict(rook=(.3849, 99.0), king=(.4249, 97.0), pawn=(.3449, 101.0))      # radius of the foot, first guess of the angle at which it lies


def rest(ph, kind):
    """the angle at which a piece lies on the floor, tipped over the edge of its foot"""
    v, r = ph.verts(kind)[::3], FOOT[kind][0]
    lo, hi = 80.0, 125.0                                # past the right angle the head comes down: find where it touches
    for _ in range(40):
        m = (lo + hi) / 2
        a = math.radians(m)
        z = -(v[:, 0] - r) * math.sin(a) + v[:, 2] * math.cos(a)
        lo, hi = (m, hi) if z.min() > -.004 else (lo, m)
    return lo


def fallen(ph, kind, x, y, az, spin=0.0, th=None, s=1.0):
    """a piece tipped by th degrees (None: until it lies) over the edge of its foot towards azimuth az; (x, y) is where it stood"""
    r, a = FOOT[kind][0], math.radians(az)
    ax, ay = math.cos(a), math.sin(a)
    th = rest(ph, kind) if th is None else th
    return ph.M().translate([x, y, 0]) @ ph.M().scale([s, s, s]) @ ph.M().translate([r * ax, r * ay, 0]) @ ph.M().rotate([-ay, ax, 0], th) @ ph.M().translate([-r * ax, -r * ay, 0]) @ ph.M().rotate([0, 0, 1], spin)


def topple(b, hit, end):
    """angle of a falling piece: tips slowly, falls, bounces twice"""
    t = (b - hit) * P.T
    if t < 0:
        return min(end, end * math.exp(5.2 * t)) if t > -1.9 else 0.0
    return end - 7.0 * abs(math.sin(math.pi * t / .22)) * math.exp(-t / .10) if t < .5 else end


# ---- 1. both rooks for one king: one black rook lies on the floor, the other one falls, the white king stands behind them -----------------
class Hook:
    F0, F1, DEPTH = 0, int(P.f_of(P.HOOK[1])) + 1, 6
    WALL = 2.6
    KING = (.05, .85)
    LIE = (.50, -1.55, 187, 20)                        # x, y, azimuth, turn
    ROOK = (1.08, -.45, 178, 24)                        # the one that falls
    S = 1.18                                            # the rooks are the heroes of this picture: larger than life

    @classmethod
    def cam(cls, i):
        u = P.b_of(i / P.FPS) / 5.6
        t = (.02, 0, 1.92 - .03 * u)
        an, D = math.radians(-5 + 9 * u), 10.4 - .8 * u
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 2.35 - .1 * u), t=t, fov=FOV)

    @staticmethod
    def still(i):
        return round(topple(P.b_of(i / P.FPS), P.FALL, 100.0), 3)

    @classmethod
    def build(cls, ph, i):
        c, b = cls.cam(i), P.b_of(i / P.FPS)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.17)), **window(ph, (-6.2, -5.4, 3.8), (.0, 0, 1.0), 3.4, 4.6, 15.),
                 top=ph.lamp((.5, -3.0, 9.0), (.2, .4, 0), 3.6, 2.6, 4.6), strip=ph.lamp((4.8, -3.4, 1.8), (.4, 0, .8), .34, 1.9, 9.0),
                 wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([30, 30, 1]), bsdf=ph.dif(.84)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([30, 30, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.42), roughness=.32, specular=.40)))
        x, y, az, spin = cls.LIE
        k = dict(king=ph.piece("king", "w", ph.M().translate([*cls.KING, 0]) @ ph.M().scale([1.12] * 3) @ ph.M().rotate([0, 0, 1], 8)),
                 r1=ph.piece("rook", "b", fallen(ph, "rook", x, y, az, spin, s=cls.S)))
        x, y, az, spin = cls.ROOK
        k["r2"] = ph.piece("rook", "b", fallen(ph, "rook", x, y, az, spin, th=topple(b, P.FALL, rest(ph, "rook")), s=cls.S))
        yield "", dict(d, **k), k, c


# ---- 2. his brother's team needed a fourth player: three at the chess table, a small pawn beside them ------------------------------------
class Team:
    F0, F1, DEPTH = int(P.f_of(P.TEAM[0])), int(P.f_of(P.TEAM[1])) + 2, 6
    WALL = 2.4
    BIG = [(-1.22, .10), (-.33, .10), (.56, .10)]
    BOY = (1.16, -.75, .68)                             # x, y, size

    @classmethod
    def cam(cls, i):
        u = (i - cls.F0) / (cls.F1 - cls.F0)
        an, D = math.radians(8 - 15 * u), 12.1 - 1.0 * u
        t = (.0, 0, 1.96 - .05 * u)
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 1.75 - .15 * u), t=t, fov=FOV)

    @staticmethod
    def still(i):
        return 0

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.22)), **window(ph, (-5.8, -5.0, 4.2), (0, 0, 1.1), 3.0, 4.2, 13.),
                 top=ph.lamp((.6, -2.4, 8.5), (0, .4, .6), 3.4, 2.4, 4.4), strip=ph.lamp((4.8, -2.4, 1.8), (0, 0, 1.1), .30, 1.9, 6.0),
                 wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([30, 30, 1]), bsdf=ph.dif(.84)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([30, 30, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.42), roughness=.34, specular=.4)))
        q = {f"p{n}": ph.piece("bishop", "b", ph.M().translate([x, y, 0]) @ ph.M().scale([1.22] * 3) @ ph.M().rotate([0, 0, 1], 20 + 25 * n)) for n, (x, y) in enumerate(cls.BIG)}
        x, y, k = cls.BOY
        q["boy"] = ph.piece("pawn", "b", ph.M().translate([x, y, 0]) @ ph.M().scale([k] * 3))
        yield "", dict(d, **q), q, c


# ---- 3. they only needed a fourth player: the small pawn stands in front of the fallen white king, evening ------------------------------------
class Last:
    F0, F1, DEPTH = 0, int(P.f_of(P.C3) - P.f_of(P.C2)) + 12, 6             # its own frame numbers
    KING = (1.80, .02, 188, 12)
    BOY = (-1.06, -.25, .95)

    @classmethod
    def cam(cls, i):
        u = i / 90
        an, D = math.radians(-1 - 7 * u), 10.6 - .7 * u
        t = (.05, 0, 1.70)
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 1.35), t=t, fov=FOV)

    @staticmethod
    def still(i):
        return 0

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        base = dict(wall=dict(type="rectangle", to_world=ph.M().translate([0, 1.05, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([14, 14, 1]), bsdf=ph.dif(.82)),
                    floor=dict(type="rectangle", to_world=ph.M().scale([14, 14, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.40), roughness=.30, specular=.45)),
                    skirt=ph.box(-14, 14, 1.0, 1.05, 0, .13, ph.dif(.70)))
        x, y, k = cls.BOY
        q = dict(king=ph.piece("king", "w", fallen(ph, "king", *cls.KING)), boy=ph.piece("pawn", "b", ph.M().translate([x, y, 0]) @ ph.M().scale([k] * 3)))
        sun = {}
        o, tg = np.array([9.5, -11.0, 5.6]), np.array([.2, 1.0, 1.35])        # low sun through a window
        f = (tg - o) / np.linalg.norm(tg - o)
        sun["sun"] = ph.lamp((o - f * 9).tolist(), tg.tolist(), .55, .55, 900.)
        rr = np.cross(f, [0, 0, 1.])
        rr /= np.linalg.norm(rr)
        uu = np.cross(rr, f)
        m = o + f * 6.5                                 # the frame of that window throws its cross on the wall
        fr = ph.M(np.array([[rr[0], f[0], uu[0], m[0]], [rr[1], f[1], uu[1], m[1]], [rr[2], f[2], uu[2], m[2]], [0, 0, 0, 1.0]]))
        dk = ph.dif(.02)
        W2, H2, B = 1.55, 2.15, .055
        for k, (x0, x1, z0, z1) in enumerate([(-3.3, -W2, -3.6, 3.6), (W2, 3.3, -3.6, 3.6), (-W2, W2, H2, 3.6), (-W2, W2, -3.6, -H2), (-B, B, -H2, H2), (-W2, W2, .55, .55 + 2 * B), (-W2, W2, -1.0, -1.0 + 2 * B)]):
            sun[f"fr{k}"] = dict(type="cube", to_world=fr @ ph.M().translate([(x0 + x1) / 2, 0, (z0 + z1) / 2]) @ ph.M().scale([(x1 - x0) / 2, .01, (z1 - z0) / 2]), bsdf=dk)
        yield "", dict(base, **q, **sun), q, c
        sky = dict(env=dict(type="constant", radiance=ph.rgb(.20)), soft=ph.lamp((-5.5, -5.5, 4.4), (0, 0, .9), 2.2, 2.2, 3.4), rim=ph.lamp((-3.6, .2, 2.2), (0, 0, .9), .25, 1.4, 6.0))
        yield "s", dict(base, **q, **sky), None, c


def keys(sh):
    """frames that are really rendered: every eighth, all of them while the rook falls fast (the rest is interpolated)"""
    k = {*range(sh.F0, sh.F1, 8), sh.F1 - 1}
    if sh is Hook:
        h = int(P.f_of(P.FALL))
        k |= {*range(h - 24, h - 9, 3), *range(h - 9, h + 9), h + 11}
    return sorted(k)


SHOTS = dict(Hook=Hook, Team=Team, Last=Last)
