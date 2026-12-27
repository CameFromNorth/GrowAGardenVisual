"""The 3D pictures: geometry, light and camera path, shared by the renderer (photo.py) and the compositor (render.py).

One unit = one board square.  Wall y = 0 (camera on the -y side), floor z = 0.
"""
import math
from pathlib import Path

import numpy as np

import plan as P

BUILD, MODEL = P.BUILD, P.MODEL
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


def lean_T(ph, kind, th, az, x, spin=0.0, wall=-.002):
    """a piece tipped by th degrees towards azimuth az (0 = left along the wall, 90 = into the wall): foot on the floor, head on the wall"""
    a = math.radians(az)
    ax = np.cross([0, 0, 1.], [-math.cos(a), math.sin(a), 0.0])
    T = ph.M().rotate(ax.tolist(), th) @ ph.M().rotate([0, 0, 1], spin)
    v = ph.verts(kind)[::5] @ np.array(T.matrix)[:3, :3].T
    return ph.M().translate([x, wall - v[:, 1].max(), -v[:, 2].min()]) @ T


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


def shadow_foot(o, x, y, wall=0.0):
    """where the middle of the shadow of a piece standing at (x, y) meets the wall, for a lamp at o"""
    return x + (x - o[0]) * (wall - y) / (y - o[1])


# ---- 1. the pawn that throws the shadow of a king --------------------------------------------------------------------------------
class Hook:
    F0, F1, DEPTH = 0, int(P.f_of(P.HOOK[1])) + 1, 5
    PX, PY = -.50, -1.45                                # the pawn
    KEY = (-2.75, -7.0, 1.75)                           # the lamp, low on the left
    SHADOW = ("king", 1.10)                             # what its shadow is, and how large

    @classmethod
    def cam(cls, i):
        u = (P.b_of(i / P.FPS) - P.HOOK[0]) / 9.6
        return dict(o=(.46 - .62 * u, -9.75 + .55 * u, 1.62 + .05 * u), t=(.04 - .02 * u, 0, 1.97 - .02 * u), fov=FOV)

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.13)),
                 key=ph.lamp(cls.KEY, (cls.PX, cls.PY, .5), .26, .26, 520.),
                 top=ph.lamp((.3, -4.0, 9.0), (.2, -.6, 0), 3.6, 2.6, 2.4),
                 strip=ph.lamp((4.4, -4.0, 1.5), (cls.PX, cls.PY, .5), .30, 1.5, 3.4),
                 wall=dict(type="rectangle", to_world=ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([14, 14, 1]), bsdf=ph.dif(.84)),
                 floor=dict(type="rectangle", to_world=ph.M().translate([0, -10, 0]) @ ph.M().scale([14, 10, 1]), 
                            bsdf=dict(type="principled", base_color=ph.rgb(.022), roughness=.26, specular=.25)))
        k = dict(pawn=ph.piece("pawn", "w", ph.M().translate([cls.PX, cls.PY, 0])))
        yield "", dict(d, **k), k, c
        yield "e", d, None, c


# ---- 2. seventeen strokes on the blackboard ----------------------------------------------------------------------------------------
class Tally:
    F0, F1, DEPTH = int(P.f_of(P.TALLY[0])), int(P.f_of(P.TALLY[1])) + 1, 5
    BY, Z0, Z1 = -.07, .50, 2.36                        # front, lower and upper edge of the blackboard
    PX, PY = .62, -1.75

    @classmethod
    def cam(cls, i):
        u = (P.b_of(i / P.FPS) - P.TALLY[0]) / (P.TALLY[1] - P.TALLY[0])
        return dict(o=(-.40 + .72 * u, -9.9 + .75 * u, 1.72), t=(-.03 + .05 * u, 0, 1.98), fov=FOV)

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        a, b = cls.Z0, cls.Z1
        d = dict(env=dict(type="constant", radiance=ph.rgb(.20)),
                 **window(ph, (-6.2, -5.4, 3.4), (.3, 0, 1.2), 3.4, 4.6, 15.),
                 top=ph.lamp((.5, -4.6, 9.0), (.2, -1.0, 0), 3.6, 2.6, 5.2),
                 strip=ph.lamp((4.6, -4.2, 1.6), (.3, 0, .8), .35, 1.7, 5.0),
                 wall=dict(type="rectangle", to_world=ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([14, 14, 1]), bsdf=ph.dif(.84)),
                 floor=dict(type="rectangle", to_world=ph.M().translate([0, -10, 0]) @ ph.M().scale([14, 10, 1]),
                            bsdf=dict(type="principled", base_color=ph.rgb(.012), roughness=.24, specular=.22)),
                 skirt=ph.box(-14, 14, -.035, 0, 0, .12, ph.dif(.040)),
                 board=ph.box(-9, 9, cls.BY, 0, a, b, ph.dif(.042)),
                 rail=ph.box(-9, 9, -.10, 0, a - .055, a, ph.dif(.62)), rail2=ph.box(-9, 9, -.10, 0, b, b + .055, ph.dif(.62)),
                 tray=ph.box(-9, 9, -.24, -.07, a - .06, a - .03, ph.dif(.62)),
                 chalk1=dict(type="cylinder", p0=[-.92, -.18, a - .005], p1=[-.66, -.165, a - .005], radius=.025, bsdf=ph.dif(.85)),
                 chalk2=dict(type="cylinder", p0=[-.52, -.15, a - .005], p1=[-.40, -.19, a - .005], radius=.025, bsdf=ph.dif(.85)))
        k = dict(pawn=ph.piece("pawn", "w", ph.M().translate([cls.PX, cls.PY, 0])))
        yield "", dict(d, **k), k, c


# ---- 3. the king that throws the shadow of a pawn, evening ---------------------------------------------------------------------------
class Last:
    F0, F1, DEPTH = int(P.f_of(P.LAST[0])), int(P.f_of(P.LAST[1])) + 1, 5
    PX, PY = .62, -1.35
    KEY = (7.6, -9.5, 2.6)
    SHADOW = ("pawn", 1.42)

    @classmethod
    def cam(cls, i):
        b = P.b_of(i / P.FPS)
        u = (b - P.LAST[0]) / (P.LAST[1] - P.LAST[0])
        an = math.radians(5 - 9 * u)
        D = 10.4 - .9 * u
        t = (.02, 0, 1.98)
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 1.55), t=t, fov=FOV)

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        base = dict(wall=dict(type="rectangle", to_world=ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([14, 14, 1]), bsdf=ph.dif(.82)),
                    floor=dict(type="rectangle", to_world=ph.M().translate([0, -10, 0]) @ ph.M().scale([14, 10, 1]), bsdf=ph.dif(.40)))
        q = dict(king=ph.piece("king", "w", ph.M().translate([cls.PX, cls.PY, 0]) @ ph.M().rotate([0, 0, 1], 12)))
        sun = {}
        o, tg = np.array(cls.KEY), np.array([.0, 0.0, 1.5])                        # low sun through a window
        f = (tg - o) / np.linalg.norm(tg - o)
        sun["sun"] = ph.lamp((o - f * 9).tolist(), tg.tolist(), .55, .55, 900.)
        rr = np.cross(f, [0, 0, 1.])
        rr /= np.linalg.norm(rr)
        uu = np.cross(rr, f)
        m = o + f * 5.0                                 # the frame of that window throws its cross on the wall
        fr = ph.M(np.array([[rr[0], f[0], uu[0], m[0]], [rr[1], f[1], uu[1], m[1]], [rr[2], f[2], uu[2], m[2]], [0, 0, 0, 1.0]]))
        dk = ph.dif(.02)
        W2, H2, B = 1.35, 2.35, .045
        for k, (x0, x1, z0, z1) in enumerate([(-4, -W2, -5, 5), (W2, 4, -5, 5), (-W2, W2, H2, 5), (-W2, W2, -5, -H2), (.55, .55 + 2 * B, -H2, H2), (-W2, W2, 1.15, 1.15 + 2 * B)]):
            sun[f"fr{k}"] = dict(type="cube", to_world=fr @ ph.M().translate([(x0 + x1) / 2, 0, (z0 + z1) / 2]) @ ph.M().scale([(x1 - x0) / 2, .01, (z1 - z0) / 2]), bsdf=dk)
        yield "", dict(base, **q, **sun), q, c
        yield "e", dict(base, **sun), None, c
        sky = dict(env=dict(type="constant", radiance=ph.rgb(.20)), soft=ph.lamp((-5.5, -5.5, 4.4), (0, 0, .9), 2.2, 2.2, 3.4), rim=ph.lamp((-3.6, .2, 2.2), (0, 0, .9), .25, 1.4, 6.0))
        yield "s", dict(base, **q, **sky), None, c


def keys(sh):
    """frames that are really rendered; the rest is mixed from its neighbours (render.py: plate, between)"""
    return sorted({*range(sh.F0, sh.F1, 6), sh.F1 - 1})


SHOTS = dict(Hook=Hook, Tally=Tally, Last=Last)
