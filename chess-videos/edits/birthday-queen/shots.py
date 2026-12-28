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


def lean_T(ph, kind, th, az, x, spin=0.0, wall=-.002, k=1.0):
    """a piece tipped by th degrees towards azimuth az (0 = left along the wall, 90 = into the wall): foot on the floor, head on the wall"""
    a = math.radians(az)
    ax = np.cross([0, 0, 1.], [-math.cos(a), math.sin(a), 0.0])
    T = ph.M().rotate(ax.tolist(), th) @ ph.M().rotate([0, 0, 1], spin) @ ph.M().scale([k] * 3)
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


# ---- the room of all three pictures: white wall above a black panel, black polished floor ---------------------------------------------
WALL, PANEL = 1.5, 2.36                                 # where the wall stands, height of the panel


def room(ph, wall=.84, panel=.030, floor=.030):
    return dict(wall=dict(type="rectangle", to_world=ph.M().translate([0, WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([30, 30, 1]), bsdf=ph.dif(wall)),
                panel=ph.box(-14, 14, WALL - .05, WALL, 0, PANEL, dict(type="principled", base_color=ph.rgb(panel), roughness=.34, specular=.35)),
                rail=ph.box(-14, 14, WALL - .10, WALL, PANEL, PANEL + .07, ph.dif(.80)),
                floor=dict(type="rectangle", to_world=ph.M().scale([30, 30, 1]), bsdf=dict(type="principled", base_color=ph.rgb(floor), roughness=.22, specular=.42)))


def cake(ph, x, y, k=1.0, lit=9.0, turn=0.0):
    """a round cake with 26 candles, one for every year: (what it is made of, its flames); k = size"""
    ice, dark = dict(type="principled", base_color=ph.rgb(.78), roughness=.42, specular=.35), dict(type="principled", base_color=ph.rgb(.03), roughness=.3, specular=.4)
    r, h = .66 * k, .50 * k
    cyl = lambda x, y, z0, z1, r, b: dict(type="cylinder", p0=[x, y, z0], p1=[x, y, z1], radius=r, bsdf=dict(type="twosided", m=b))
    disk = lambda x, y, z, r, b: dict(type="disk", to_world=ph.M().translate([x, y, z]) @ ph.M().scale([r, r, 1]), bsdf=dict(type="twosided", m=b))
    q = dict(foot=cyl(x, y, 0, .035 * k, r * 1.17, dark), foot_=disk(x, y, .035 * k, r * 1.17, dark), body=cyl(x, y, .035 * k, h, r, ice), top_=disk(x, y, h, r, ice))
    for n in range(34):                                 # piped cream round the foot and round the edge
        a = 2 * math.pi * n / 34
        q[f"c{n}"] = dict(type="sphere", center=[x + r * 1.0 * math.cos(a), y + r * 1.0 * math.sin(a), .075 * k], radius=.062 * k, bsdf=ice)
        q[f"e{n}"] = dict(type="sphere", center=[x + r * .97 * math.cos(a), y + r * .97 * math.sin(a), h], radius=.044 * k, bsdf=ice)
    fl, wax = {}, ph.dif(.72)
    for n in range(26):
        ring, m, i = (.80, 16, n) if n < 16 else (.44, 10, n - 16)
        a = 2 * math.pi * (i + .5) / m + turn
        X, Y, z = x + r * ring * math.cos(a), y + r * ring * math.sin(a), h + .34 * k
        q[f"k{n}"] = cyl(X, Y, h, z, .019 * k, wax)
        fl[f"f{n}"] = dict(type="ply", filename=str(BUILD / "mesh/flame.ply"), to_world=ph.M().translate([X, Y, z + .006 * k]) @ ph.M().scale([.17 * k] * 3), bsdf=ph.dif(.0), emitter=dict(type="area", radiance=ph.rgb(lit)))
    return q, fl


def lamps(ph, k=1.0):
    """window from the left, a soft lamp above, a strip that draws the right edges"""
    return dict(env=dict(type="constant", radiance=ph.rgb(.13 * k)), **window(ph, (-6.2, -6.4, 4.4), (.0, 0, 1.3), 3.4, 4.6, 14. * k),
                top=ph.lamp((.5, -3.0, 9.0), (.2, .4, 0), 3.6, 2.6, 4.6 * k), strip=ph.lamp((5.0, -2.2, 1.8), (0, 0, 1.0), .30, 1.8, 7.0 * k))


# ---- 1. his queen, tipped against the wall, and the cake ---------------------------------------------------------------------------------
class Hook:
    F0, F1, DEPTH, DIRECT = 0, int(P.f_of(P.HOOK[1])) + 1, 6, True
    CAKE = (.735, -.62, .71)

    @classmethod
    def cam(cls, i):
        u = P.b_of(i / P.FPS) / 8.8
        t = (.0, 0, 1.96 - .03 * u)
        an, D = math.radians(-5 + 9 * u), 9.0 - .8 * u
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 2.35 - .1 * u), t=t, fov=FOV)

    @staticmethod
    def still(i):
        return 0

    @classmethod
    def build(cls, ph, i):
        T = lean_T(ph, "queen", 27, 22, -.10, 8, wall=WALL - .055, k=1.31)
        q, fl = cake(ph, *cls.CAKE)
        q["queen"] = ph.piece("queen", "w", T)
        yield "", dict(room(ph), **lamps(ph), **q, **fl), q, cls.cam(i)


# ---- 2. his big sister: a tall queen and a small king at a chess table ---------------------------------------------------------------------
class Sister:
    F0, F1, DEPTH, DIRECT = 0, int(P.f_of(P.SISTER[1]) - P.f_of(P.SISTER[0])) + 2, 6, False
    BIG, BOY = (-.86, .10, 1.10), (.80, -.02, .56)      # x, y, size

    @classmethod
    def cam(cls, i):
        u = i / cls.F1
        an, D = math.radians(6 - 11 * u), 9.0 - .8 * u
        t = (.0, 0, 1.96 - .03 * u)
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 2.35 - .1 * u), t=t, fov=FOV)

    squares = staticmethod(lambda: np.kron(np.where(np.indices((8, 8)).sum(0) % 2, 40, 226), np.ones((50, 50))).astype(np.uint8))

    @staticmethod
    def still(i):
        return 0

    @classmethod
    def build(cls, ph, i):
        wood = dict(type="principled", base_color=ph.rgb(.42), roughness=.34, specular=.35)
        z, s, q = .52, .105, {}
        q["top_"] = ph.box(-.50, .50, -.50, .50, z - .06, z, wood)
        for n, (x, y) in enumerate(((-.43, -.43), (.43, -.43), (-.43, .43), (.43, .43))):
            q[f"leg{n}"] = dict(type="cylinder", p0=[x, y, 0], p1=[x, y, z - .05], radius=.040, bsdf=wood)
        q["plate"] = ph.box(-4 * s - .025, 4 * s + .025, -4 * s - .025, 4 * s + .025, z, z + .03, ph.dif(.03))
        q["face"] = dict(type="rectangle", to_world=ph.M().translate([0, 0, z + .032]) @ ph.M().scale([4 * s, 4 * s, 1]), bsdf=dict(type="diffuse", reflectance=ph.tex(cls.squares, "squares")))
        back = ("rook", "knight", "bishop", "queen", "king", "bishop", "knight", "rook")
        for col, f0, f1 in (("b", 0, 1), ("w", 7, 6)):
            for r in range(8):
                for k, f in ((back[r], f0), ("pawn", f1)):
                    T = ph.M().translate([(f - 3.5) * s, (r - 3.5) * s, z + .032]) @ ph.M().scale([.118] * 3) @ ph.M().rotate([0, 0, 1], 180 if col == "b" else 0)
                    q[f"m{col}{f}{r}"] = ph.piece(k, col, T)
        for n, k, (x, y, a), sp in (("big", "queen", cls.BIG, 20), ("boy", "king", cls.BOY, -20)):
            q[n] = ph.piece(k, "w", ph.M().translate([x, y, 0]) @ ph.M().scale([a] * 3) @ ph.M().rotate([0, 0, 1], sp))
        yield "", dict(room(ph), **lamps(ph), **q), q, cls.cam(i)


# ---- 3. the evening: the king, his queen and the cake, in colour ----------------------------------------------------------------------------
class Last:
    F0, F1, DEPTH, DIRECT = 0, int(P.f_of(P.LAST[1]) - P.f_of(P.LAST[0])) + 2, 6, True
    KING, QUEEN, CAKE = (-1.0, .42, 14), (1.0, .50, -10), (.0, -.60, .90)

    @classmethod
    def cam(cls, i):
        u = i / cls.F1
        an, D = math.radians(5 - 9 * u), 8.9 - .7 * u
        t = (.02, 0, 1.96)
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 2.3), t=t, fov=FOV)

    @staticmethod
    def still(i):
        return 0

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        q, fl = cake(ph, *cls.CAKE, lit=16.)
        q["king"] = ph.piece("king", "w", ph.M().translate([*cls.KING[:2], 0]) @ ph.M().scale([1.16] * 3) @ ph.M().rotate([0, 0, 1], cls.KING[2]))
        q["queen"] = ph.piece("queen", "w", ph.M().translate([*cls.QUEEN[:2], 0]) @ ph.M().scale([1.16] * 3) @ ph.M().rotate([0, 0, 1], cls.QUEEN[2]))
        r = room(ph, wall=.80, panel=.05, floor=.06)
        low = ph.lamp((3.5, -7.0, 4.6), (0, .6, 2.2), 1.1, 1.1, 24.)              # the warm lamp of the room
        yield "", dict(r, **q, **fl, low=low), q, c
        yield "s", dict(r, **q, **lamps(ph, .8)), None, c


def keys(sh):
    """frames that are really rendered: every eighth (the rest is interpolated)"""
    return sorted({*range(sh.F0, sh.F1, 8), sh.F1 - 1})


SHOTS = dict(Hook=Hook, Sister=Sister, Last=Last)
