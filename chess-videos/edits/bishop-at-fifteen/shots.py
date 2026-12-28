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


def fallen(ph, x, y, az, spin=0.0, th=95.4, r=.412):
    """a king tipped by th degrees over the edge of its foot towards azimuth az; (x, y) is where it stood"""
    a = math.radians(az)
    ax, ay = math.cos(a), math.sin(a)
    return ph.M().translate([x + r * ax, y + r * ay, 0]) @ ph.M().rotate([-ay, ax, 0], th) @ ph.M().translate([-r * ax, -r * ay, 0]) @ ph.M().rotate([0, 0, 1], spin)


def topple(b, hit, end):
    """angle of a falling king: tips slowly, falls, bounces twice"""
    t = (b - hit) * P.T
    if t < 0:
        return min(end, end * math.exp(4.6 * t)) if t > -1.6 else 0.0
    return end - 7.0 * abs(math.sin(math.pi * t / .22)) * math.exp(-t / .10) if t < .5 else end


# ---- 1. the bishop he gave: it falls in front of the black king ------------------------------------------------------------------------
class Hook:
    F0, F1, DEPTH = 0, int(P.f_of(P.HOOK[1])) + 1, 6
    WALL = 2.8
    KING = (.80, .85)
    BISHOP = (-.98, -.95, 338, -20)                    # x, y, where it falls to, turn
    PAWNS = [(-1.95, 1.05), (-.62, 1.35), (2.25, 1.25), (3.6, .9), (-3.3, 1.2)]

    @classmethod
    def cam(cls, i):
        u = P.b_of(i / P.FPS) / 8
        t = (.02, 0, 1.68 - .03 * u)
        an, D = math.radians(6 - 9 * u), 11.0 - .9 * u
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 2.9 - .1 * u), t=t, fov=FOV)

    @staticmethod
    def still(i):
        return round(topple(P.b_of(i / P.FPS), P.DROP, 98.8), 3)

    @classmethod
    def build(cls, ph, i):
        c, b = cls.cam(i), P.b_of(i / P.FPS)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.16)), **window(ph, (-6.2, -5.4, 3.8), (.0, 0, 1.2), 3.4, 4.6, 14.),
                 top=ph.lamp((.5, -3.0, 9.0), (.2, .4, 0), 3.6, 2.6, 4.6), strip=ph.lamp((4.6, -2.6, 1.8), (0, 0, 1.0), .30, 1.8, 7.0),
                 wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([30, 30, 1]), bsdf=ph.dif(.84)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([30, 30, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.035), roughness=.26, specular=.30)))
        k = dict(king=ph.piece("king", "b", ph.M().translate([*cls.KING, 0]) @ ph.M().rotate([0, 0, 1], 8)))
        for n, q in enumerate(cls.PAWNS):
            k[f"p{n}"] = ph.piece("pawn", "b", ph.M().translate([*q, 0]))
        k["bishop"] = ph.piece("bishop", "w", fallen(ph, *cls.BISHOP, th=topple(b, P.DROP, 98.8), r=.365))
        yield "", dict(d, **k), k, c


# ---- 2. he played against himself: one pawn on both sides of a little chess table, as in a double exposure --------------------
class Alone:
    F0, F1, DEPTH = int(P.f_of(P.ALONE[0])), int(P.f_of(P.ALONE[1])) + 2, 6
    WALL = 1.6
    BOY = (1.14, .02, 1.22)                             # x, y, size

    @classmethod
    def cam(cls, i):
        u = (i - cls.F0) / (cls.F1 - cls.F0)
        an, D = math.radians(-9 + 15 * u), 11.6 - 1.1 * u
        t = (.0, 0, 1.92 - .06 * u)
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 2.35 - .1 * u), t=t, fov=FOV)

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
                 wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([30, 30, 1]), bsdf=ph.dif(.60)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([30, 30, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.30), roughness=.34, specular=.4)))
        q = {}
        z, s, by = .98, .125, 0.0                       # the table, its board
        q["top_"] = ph.box(-.66, .66, by - .62, by + .62, z - .07, z, wood)
        for n, (x, v) in enumerate(((-.58, -.54), (.58, -.54), (-.58, .54), (.58, .54))):
            q[f"leg{n}"] = dict(type="cylinder", p0=[x, by + v, 0], p1=[x, by + v, z - .05], radius=.045, bsdf=wood)
        q["plate"] = ph.box(-4 * s - .03, 4 * s + .03, by - 4 * s - .03, by + 4 * s + .03, z, z + .035, ph.dif(.03))
        q["face"] = dict(type="rectangle", to_world=ph.M().translate([0, by, z + .037]) @ ph.M().scale([4 * s, 4 * s, 1]), bsdf=dict(type="diffuse", reflectance=ph.tex(cls.squares, "squares")))
        men = dict(w=[("rook", 0, 0), ("king", 4, 0), ("queen", 3, 0), ("bishop", 5, 0), ("knight", 6, 0), ("pawn", 0, 1), ("pawn", 1, 1), ("pawn", 5, 1), ("pawn", 6, 1), ("pawn", 4, 3), ("bishop", 2, 3), ("pawn", 7, 1)],
                   b=[("rook", 0, 7), ("king", 4, 7), ("queen", 3, 7), ("bishop", 5, 7), ("rook", 7, 7), ("pawn", 0, 6), ("pawn", 1, 6), ("pawn", 5, 6), ("pawn", 6, 6), ("pawn", 4, 4), ("knight", 2, 5), ("pawn", 7, 6)])
        for col, l in men.items():
            for n, (k, u, r) in enumerate(l):
                m = ph.M().translate([(r - 3.5) * s, by + (3.5 - u) * s, z + .037]) @ ph.M().scale([.155] * 3) @ ph.M().rotate([0, 0, 1], 0 if col == "w" else 180)
                q[f"m{col}{n}"] = ph.piece(k, col, m)
        x, y, k = cls.BOY
        boy = lambda x: ph.piece("pawn", "w", ph.M().translate([x, y, 0]) @ ph.M().scale([k] * 3))
        yield "", dict(d, **q, boy=boy(-x)), dict(q, boy=boy(-x)), c
        yield "e", dict(d, **q, boy=boy(-x), again=boy(x)), None, c


# ---- 3. the black king falls, the boy stands; then the evening sun ---------------------------------------------------------------------
class King:
    F0, F1, DEPTH = int(P.f_of(P.KING[0])), P.NF, 6
    KING = (1.17, -.05, 199, 12)                        # he falls to the left, in front of the pawn
    BOY = (-1.05, .42)
    ANGLE = 95.4

    @classmethod
    def cam(cls, i):
        u = (i - cls.F0) / (cls.F1 - cls.F0)
        an, D = math.radians(9 - 15 * u), 11.7 - 1.4 * u
        t = (.05, 0, 1.80)
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 1.45), t=t, fov=FOV)

    @classmethod
    def still(cls, i):
        return round(topple(P.b_of(i / P.FPS), P.FALL, cls.ANGLE), 3)

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        base = dict(wall=dict(type="rectangle", to_world=ph.M().translate([0, 1.05, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([16, 16, 1]), bsdf=ph.dif(.82)),
                    floor=dict(type="rectangle", to_world=ph.M().scale([16, 16, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.40), roughness=.30, specular=.45)),
                    skirt=ph.box(-16, 16, 1.0, 1.05, 0, .13, ph.dif(.70)))
        q = dict(king=ph.piece("king", "b", fallen(ph, *cls.KING, th=cls.still(i))), boy=ph.piece("pawn", "w", ph.M().translate([*cls.BOY, 0])))
        sky = dict(env=dict(type="constant", radiance=ph.rgb(.20)), soft=ph.lamp((-5.5, -5.5, 4.4), (0, 0, .9), 2.2, 2.2, 3.4), rim=ph.lamp((-3.6, .2, 2.2), (0, 0, .9), .25, 1.4, 6.0))
        yield "", dict(base, **q, **sky), q, c
        if i < P.f_of(P.SUN) - 12:
            return
        sun = {}
        o, tg = np.array([9.5, -11.0, 5.6]), np.array([.6, 1.0, 1.35])        # low sun through a window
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
        yield "e", dict(base, **q, **sun), None, c


def keys(sh):
    """frames that are really rendered: every sixth or eighth, all of them while a piece falls fast (the rest is interpolated)"""
    k = {*range(sh.F0, sh.F1, 8 if sh is King else 6), sh.F1 - 1}
    if sh is not Alone:
        h = int(P.f_of(P.DROP if sh is Hook else P.FALL))
        k |= {*range(h - 24, h - 9, 3), *range(h - 9, h + 9), h + 11}
    if sh is King:                                      # the sunlight begins on a frame of its own
        k = {i for i in k if i < h + 12 or (i - h - 12) % 8 == 0} | {sh.F1 - 1} | {int(P.f_of(P.SUN)) - 10}
    return sorted(k)


SHOTS = dict(Hook=Hook, Alone=Alone, King=King)
