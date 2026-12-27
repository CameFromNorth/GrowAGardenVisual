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


def fallen(ph, x, y, az, spin=0.0, th=95.4):
    """a king tipped by th degrees over the edge of its foot towards azimuth az; (x, y) is where it stood"""
    r, a = .412, math.radians(az)
    ax, ay = math.cos(a), math.sin(a)
    return ph.M().translate([x + r * ax, y + r * ay, 0]) @ ph.M().rotate([-ay, ax, 0], th) @ ph.M().translate([-r * ax, -r * ay, 0]) @ ph.M().rotate([0, 0, 1], spin)


def topple(b, hit, end=95.4):
    """angle of a falling king: tips slowly, falls, bounces twice"""
    t = (b - hit) * P.T
    if t < 0:
        return min(end, end * math.exp(4.6 * t)) if t > -1.6 else 0.0
    return end - 7.0 * abs(math.sin(math.pi * t / .22)) * math.exp(-t / .10) if t < .5 else end


# ---- 1. eight years: one black king still stands, eight white ones lie round him ---------------------------------------------------
class Hook:
    F0, F1, DEPTH = 0, int(P.f_of(P.HOOK[1])) + 1, 6
    WALL = 2.6
    KING = (.10, 0.0)
    LIE = [(-1.95, -.75, 20, 10), (1.75, -1.05, 165, 40), (-.55, -1.75, 196, 70), (2.3, 1.6, 172, 25), (-2.4, 1.75, 3, 60), (2.5, .10, 60, 0), (.55, -2.35, 8, 33)]      # x, y, azimuth, turn
    EIGHTH = (-1.22, .72, -3, -14)

    @classmethod
    def cam(cls, i):
        u = P.b_of(i / P.FPS) / 5.6
        t = (.02, 0, 1.68 - .03 * u)
        an, D = math.radians(-5 + 9 * u), 9.6 - .9 * u
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 2.75 - .1 * u), t=t, fov=FOV)

    @staticmethod
    def still(i):
        return round(topple(P.b_of(i / P.FPS), P.FALL), 3)

    @classmethod
    def build(cls, ph, i):
        c, b = cls.cam(i), P.b_of(i / P.FPS)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.16)), **window(ph, (-6.2, -5.4, 3.8), (.0, 0, 1.2), 3.4, 4.6, 14.),
                 top=ph.lamp((.5, -3.0, 9.0), (.2, .4, 0), 3.6, 2.6, 4.6), strip=ph.lamp((4.6, -2.6, 1.8), (0, 0, 1.0), .30, 1.8, 7.0),
                 wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([30, 30, 1]), bsdf=ph.dif(.84)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([30, 30, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.035), roughness=.26, specular=.30)))
        k = dict(king=ph.piece("king", "b", ph.M().translate([*cls.KING, 0]) @ ph.M().rotate([0, 0, 1], 8)))
        for n, q in enumerate(cls.LIE):
            k[f"w{n}"] = ph.piece("king", "w", fallen(ph, *q))
        k["w8"] = ph.piece("king", "w", fallen(ph, *cls.EIGHTH, th=topple(b, P.FALL)))
        yield "", dict(d, **k), k, c


# ---- 2. the boy who only watched: two kings at a chess table, a small pawn in front of it ----------------------------------------------
class Father:
    F0, F1, DEPTH = 203, 309, 6                         # its own frame numbers: 203 is the first frame on screen
    WALL = 2.4
    BOY = (-.18, -1.55, .72)                            # x, y, size

    @classmethod
    def cam(cls, i):
        u = (i - 203) / 105
        an, D = math.radians(8 - 15 * u), 11.9 - 1.0 * u
        t = (-.02, 0, 1.92 - .06 * u)
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 1.95 - .15 * u), t=t, fov=FOV)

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
        z = .98
        q = dict(top_=ph.box(-.66, .66, -.62, .62, z - .07, z, wood))
        for n, (x, y) in enumerate(((-.58, -.54), (.58, -.54), (-.58, .54), (.58, .54))):
            q[f"leg{n}"] = dict(type="cylinder", p0=[x, y, 0], p1=[x, y, z - .05], radius=.045, bsdf=wood)
        s = .125                                        # the little board
        q["plate"] = ph.box(-4 * s - .03, 4 * s + .03, -4 * s - .03, 4 * s + .03, z, z + .035, ph.dif(.03))
        q["face"] = dict(type="rectangle", to_world=ph.M().translate([0, 0, z + .037]) @ ph.M().scale([4 * s, 4 * s, 1]), bsdf=dict(type="diffuse", reflectance=ph.tex(cls.squares, "squares")))
        men = dict(b=[("rook", 0, 0), ("king", 0, 4), ("queen", 0, 3), ("bishop", 0, 5), ("rook", 0, 7), ("pawn", 1, 0), ("pawn", 1, 1), ("pawn", 1, 5), ("pawn", 1, 6), ("pawn", 3, 3), ("knight", 2, 2), ("pawn", 1, 7)],
                   w=[("rook", 7, 0), ("king", 7, 4), ("queen", 6, 3), ("bishop", 5, 5), ("rook", 7, 7), ("pawn", 6, 0), ("pawn", 6, 1), ("pawn", 6, 5), ("pawn", 6, 6), ("pawn", 4, 3), ("knight", 5, 2), ("pawn", 6, 7)])
        for col, l in men.items():
            for n, (k, f, r) in enumerate(l):
                T = ph.M().translate([(f - 3.5) * s, (r - 3.5) * s, z + .037]) @ ph.M().scale([.155, .155, .155]) @ ph.M().rotate([0, 0, 1], 180 if col == "b" else 0)
                q[f"m{col}{n}"] = ph.piece(k, col, T)
        q["father"] = ph.piece("king", "b", ph.M().translate([-1.17, .05, 0]) @ ph.M().scale([1.12] * 3) @ ph.M().rotate([0, 0, 1], 24))
        q["friend"] = ph.piece("king", "w", ph.M().translate([1.13, .05, 0]) @ ph.M().scale([1.12] * 3) @ ph.M().rotate([0, 0, 1], -24))
        x, y, k = cls.BOY
        q["boy"] = ph.piece("pawn", "b", ph.M().translate([x, y, 0]) @ ph.M().scale([k] * 3))
        yield "", dict(d, **q), q, c


# ---- 3. his queen: the portrait of queen-for-king, mirrored (its plates are read from there) -------------------------------------------
class Queen:
    WALL = 2.6
    A, HIT = 169.35, 173.9                              # its own beats: first frame, the white king hits the floor

    @classmethod
    def own(cls, b):
        """beat of this film -> beat of that film, both 0.388 s long there: the king hits the floor on beat KNOCK"""
        return cls.HIT + (P.t_of(b) - P.t_of(P.KNOCK)) / .38842

    @classmethod
    def index(cls, b):
        """-> frame number of its plate (30 fps, beat 88 at 0.030 s)"""
        return int(round((.030 + (cls.own(b) - 88) * .38842) * P.FPS))

    @classmethod
    def cam(cls, b):
        q = cls.own(b)
        v = max(0.0, q - 175.6)
        w = io((q - 171.75) / 2.0, 2.2)
        an = math.radians(-20 + 3.776 * (min(q, 175.6) - cls.A + 1.3 * (1 - math.exp(-v / 1.3))))
        D = 4.55 - .55 * clamp((q - 169.2) / 3.0) + 7.9 * w - .034 * v * v
        t = (.0 + .70 * w, .10 * w, 1.46 - .20 * w)
        return dict(o=(-(t[0] + D * math.sin(an)), t[1] - D * math.cos(an), t[2] + .34 + .25 * w), t=(-t[0], t[1], t[2]), fov=FOV)


# ---- 4. down to earth: the king has fallen, the boy he was stands by him, evening ------------------------------------------------------------
class Last:
    F0, F1, DEPTH = 1196, 1360, 6                       # its own frame numbers; the film shows them from START on
    START = 1276
    KING = (1.36, -.05, 199, 12)
    BOY = (-1.10, .34)

    @classmethod
    def cam(cls, i):
        u = (i - 1196) / 164
        an, D = math.radians(9 - 13 * u), 10.6 - 1.1 * u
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
        q = dict(king=ph.piece("king", "b", fallen(ph, *cls.KING)), boy=ph.piece("pawn", "b", ph.M().translate([*cls.BOY, 0])))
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
    """frames that are really rendered: every sixth or eighth, all of them while the king falls fast (the rest is interpolated)"""
    k = {*range(sh.F0, sh.F1, 8 if sh is Last else 6), sh.F1 - 1}
    if sh is Hook:
        h = int(P.f_of(P.FALL))
        k |= {*range(h - 24, h - 9, 3), *range(h - 9, h + 9), h + 11}
    return sorted(k)


SHOTS = dict(Hook=Hook, Father=Father, Last=Last)
