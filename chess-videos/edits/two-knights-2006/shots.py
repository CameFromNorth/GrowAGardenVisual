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


def tipped(ph, kind, x, y, az, th, spin=0.0, k=1.0, r=.40):
    """a piece of size k, tipped by th degrees over the edge of its foot towards azimuth az; (x, y) is where it stood; it never sinks into the floor"""
    a = math.radians(az)
    ax, ay = math.cos(a), math.sin(a)
    T = ph.M().translate([r * k * ax, r * k * ay, 0]) @ ph.M().rotate([-ay, ax, 0], th) @ ph.M().translate([-r * k * ax, -r * k * ay, 0]) @ ph.M().rotate([0, 0, 1], spin) @ ph.M().scale([k] * 3)
    m = np.array(T.matrix)
    z = (ph.verts(kind)[::7] @ m[2, :3] + m[2, 3]).min()
    return ph.M().translate([x, y, -float(z)]) @ T


def fallen(ph, x, y, az, spin=0.0, th=95.4):
    """a king tipped by th degrees over the edge of its foot towards azimuth az; (x, y) is where it stood"""
    r, a = .412, math.radians(az)
    ax, ay = math.cos(a), math.sin(a)
    return ph.M().translate([x + r * ax, y + r * ay, 0]) @ ph.M().rotate([-ay, ax, 0], th) @ ph.M().translate([-r * ax, -r * ay, 0]) @ ph.M().rotate([0, 0, 1], spin)


# ---- 1. the knight he gave: a black knight goes over in front of the white queen ------------------------------------------------------
class Hook:
    F0, F1, DEPTH = 0, int(P.f_of(P.HOOK[1])) + 1, 6
    WALL = 2.9
    KNIGHT = (-.86, -.35, 0, 0, 1.42)                    # x, y, falls towards, turn, size
    QUEEN = (.62, 1.35, 1.26)
    REST = 97.0

    @classmethod
    def cam(cls, i):
        u = P.b_of(i / P.FPS) / 6.6
        t = (.03, 0, 1.70 - .03 * u)
        an, D = math.radians(-6 + 8 * u), 9.7 - .8 * u
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 2.35 - .1 * u), t=t, fov=FOV)

    @classmethod
    def angle(cls, i):
        """already losing its balance on the first frame; the floor on beat FALL, two small bounces"""
        t = (P.b_of(i / P.FPS) - P.FALL) * P.T
        if t < 0:
            u = 1 + t / (P.FALL * P.T)
            return 15 + 13 * u + (cls.REST - 28) * math.exp(6.0 * t)
        return cls.REST - 6.0 * abs(math.sin(math.pi * t / .20)) * math.exp(-t / .10) if t < .5 else cls.REST

    @classmethod
    def still(cls, i):
        return round(cls.angle(i), 2)

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.17)), **window(ph, (-6.2, -5.4, 3.8), (.0, 0, 1.2), 3.4, 4.6, 14.),
                 top=ph.lamp((.5, -3.0, 9.0), (.2, .4, 0), 3.6, 2.6, 4.6), strip=ph.lamp((4.6, -2.6, 1.8), (0, 0, 1.0), .30, 1.8, 7.0),
                 wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([30, 30, 1]), bsdf=ph.dif(.84)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([30, 30, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.035), roughness=.26, specular=.30)))
        x, y, az, spin, k = cls.KNIGHT
        a, b, q = cls.QUEEN
        k = dict(knight=ph.piece("knight", "b", tipped(ph, "knight", x, y, az, cls.angle(i), spin, k)),
                 queen=ph.piece("queen", "w", ph.M().translate([a, b, 0]) @ ph.M().scale([q] * 3)))
        yield "", dict(d, **k), k, c


# ---- 2. his mother taught him: a black queen and a very small pawn at a chess table ----------------------------------------------------------
class Mother:
    F0, F1, DEPTH = 0, int(P.f_of(P.MOTHER[1]) - P.f_of(P.MOTHER[0])) + 2, 6             # its own frame numbers: 0 is the first frame on screen
    WALL = 2.4
    QUEEN = (-1.02, .08, 1.20)
    BOY = (.98, .0, .66, .40)                            # x, y, size, height of his stool

    @classmethod
    def cam(cls, i):
        u = i / 95
        an, D = math.radians(7 - 13 * u), 10.6 - 1.0 * u
        t = (-.02, 0, 1.80 - .05 * u)
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 1.95 - .12 * u), t=t, fov=FOV)

    @staticmethod
    def squares():
        a = np.full((400, 400), 226, np.uint8)
        for j in range(8):
            for i in range(8):
                if (i + j) % 2:
                    a[j * 50:j * 50 + 50, i * 50:i * 50 + 50] = 40
        return a

    @staticmethod
    def still(i):
        return 0

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        wood = dict(type="principled", base_color=ph.rgb(.045), roughness=.30, specular=.35)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.22)), **window(ph, (-5.8, -5.0, 4.2), (0, 0, 1.1), 3.0, 4.2, 13.),
                 top=ph.lamp((.6, -2.4, 8.5), (0, .4, .6), 3.4, 2.4, 4.4), strip=ph.lamp((4.8, -2.4, 1.8), (0, 0, 1.1), .30, 1.9, 6.0),
                 wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([30, 30, 1]), bsdf=ph.dif(.84)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([30, 30, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.42), roughness=.34, specular=.4)))
        z, w = .74, .56
        q = dict(top_=ph.box(-w, w, -w, w, z - .06, z, wood))
        for n, (x, y) in enumerate(((-w + .07, -w + .07), (w - .07, -w + .07), (-w + .07, w - .07), (w - .07, w - .07))):
            q[f"leg{n}"] = dict(type="cylinder", p0=[x, y, 0], p1=[x, y, z - .05], radius=.04, bsdf=wood)
        s = .118                                        # the little board
        q["plate"] = ph.box(-4 * s - .03, 4 * s + .03, -4 * s - .03, 4 * s + .03, z, z + .035, ph.dif(.03))
        q["face"] = dict(type="rectangle", to_world=ph.M().translate([0, 0, z + .037]) @ ph.M().scale([4 * s, 4 * s, 1]), bsdf=dict(type="diffuse", reflectance=ph.tex(cls.squares, "squares")))
        men = dict(b=[("rook", 0, 0), ("king", 0, 4), ("queen", 0, 3), ("bishop", 0, 5), ("rook", 0, 7), ("pawn", 1, 0), ("pawn", 1, 1), ("pawn", 1, 5), ("pawn", 1, 6), ("pawn", 3, 3), ("knight", 2, 2), ("pawn", 1, 7)],
                   w=[("rook", 7, 0), ("king", 7, 4), ("queen", 6, 3), ("bishop", 5, 5), ("rook", 7, 7), ("pawn", 6, 0), ("pawn", 6, 1), ("pawn", 6, 5), ("pawn", 6, 6), ("pawn", 4, 3), ("knight", 5, 2), ("pawn", 6, 7)])
        for col, l in men.items():
            for n, (k, f, r) in enumerate(l):
                T = ph.M().translate([(f - 3.5) * s, (r - 3.5) * s, z + .037]) @ ph.M().scale([.146] * 3) @ ph.M().rotate([0, 0, 1], 180 if col == "b" else 0)
                q[f"m{col}{n}"] = ph.piece(k, col, T)
        x, y, k = cls.QUEEN
        q["mother"] = ph.piece("queen", "b", ph.M().translate([x, y, 0]) @ ph.M().scale([k] * 3))
        x, y, k, h = cls.BOY
        q["boy"] = ph.piece("pawn", "b", ph.M().translate([x, y, h]) @ ph.M().scale([k] * 3))
        q["seat"] = dict(type="cylinder", p0=[x, y, h - .07], p1=[x, y, h], radius=.32, bsdf=wood)
        q["seatc"] = dict(type="disk", to_world=ph.M().translate([x, y, h]) @ ph.M().scale([.32, .32, 1]), bsdf=wood)
        for n in range(3):
            a = math.radians(90 + 120 * n)
            q[f"st{n}"] = dict(type="cylinder", p0=[x + .27 * math.cos(a), y + .27 * math.sin(a), 0], p1=[x + .2 * math.cos(a), y + .2 * math.sin(a), h - .04], radius=.032, bsdf=wood)
        yield "", dict(d, **q), q, c


# ---- 3. what was left: his queen and his rook, the white king has fallen; evening --------------------------------------------------------------
class Last:
    F0, F1, DEPTH = 0, int(P.f_of(P.LAST[1]) - P.f_of(P.LAST[0])) + 3, 6                 # its own frame numbers
    KING = (1.40, -.70, 197, 12)
    QUEEN, ROOK = (-1.0, .22), (.02, .36)

    @classmethod
    def cam(cls, i):
        u = i / 68
        an, D = math.radians(5 - 7 * u), 10.0 - .6 * u
        t = (.0, 0, 1.62)
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 1.55), t=t, fov=FOV)

    @staticmethod
    def still(i):
        return 0

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        base = dict(wall=dict(type="rectangle", to_world=ph.M().translate([0, 1.05, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([14, 14, 1]), bsdf=ph.dif(.82)),
                    floor=dict(type="rectangle", to_world=ph.M().scale([14, 14, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.40), roughness=.30, specular=.45)),
                    skirt=ph.box(-14, 14, 1.0, 1.05, 0, .13, ph.dif(.70)))
        q = dict(king=ph.piece("king", "w", fallen(ph, *cls.KING)), queen=ph.piece("queen", "b", ph.M().translate([*cls.QUEEN, 0])), rook=ph.piece("rook", "b", ph.M().translate([*cls.ROOK, 0])))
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
    """frames that are really rendered: every sixth or eighth, more while the knight falls fast (the rest is interpolated)"""
    k = {*range(sh.F0, sh.F1, 8 if sh is Last else 6), sh.F1 - 1}
    if sh is Hook:
        h = int(P.f_of(P.FALL))
        k |= {*range(h - 21, h - 9, 3), *range(h - 9, h + 9), h + 11}
    return sorted(k)


SHOTS = dict(Hook=Hook, Mother=Mother, Last=Last)
