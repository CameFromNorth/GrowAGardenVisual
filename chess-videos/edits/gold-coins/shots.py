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


# ---- 1. three enemies: his black queen, two white pawns and the white queen, who step closer one after the other ---------------------------
class Hook:
    F0, F1, DEPTH = 0, int(P.f_of(P.HOOK[1])) + 1, 6
    WALL = 2.6
    QUEEN = (.06, 0.0)
    FOES = [("pawn", -.66, -1.42, 1, 30), ("pawn", .94, -.55, 2, -20), ("queen", -.98, .85, 3, 15)]        # kind, x, y, beat of the step, turn
    STEP = .34                                          # how far they stood back before

    @classmethod
    def cam(cls, i):
        u = P.b_of(i / P.FPS) / P.HOOK[1]
        t = (.02, 0, 1.72 - .03 * u)
        an, D = math.radians(-6 + 11 * u), 9.3 - .8 * u
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 2.75 - .1 * u), t=t, fov=FOV)

    @classmethod
    def foes(cls, i):
        t, out = i / P.FPS, []
        for k, x, y, b, a in cls.FOES:
            e = 1 - io((t - P.t_of(b)) / .34 + 1, 2.2)
            n = math.hypot(x, y)
            out.append((k, round(x + x / n * cls.STEP * e, 4), round(y + y / n * cls.STEP * e, 4), a))
        return out

    @classmethod
    def still(cls, i):
        return tuple(q[1] for q in cls.foes(i))

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.16)), **window(ph, (-6.2, -5.4, 3.8), (.0, 0, 1.2), 3.4, 4.6, 14.),
                 top=ph.lamp((.5, -3.0, 9.0), (.2, .4, 0), 3.6, 2.6, 4.6), strip=ph.lamp((4.6, -2.6, 1.8), (0, 0, 1.0), .30, 1.8, 7.0),
                 wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([30, 30, 1]), bsdf=ph.dif(.84)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([30, 30, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.035), roughness=.26, specular=.30)))
        k = dict(her=ph.piece("queen", "b", ph.M().translate([*cls.QUEEN, 0]) @ ph.M().rotate([0, 0, 1], 8)))
        for n, (kind, x, y, a) in enumerate(cls.foes(i)):
            k[f"w{n}"] = ph.piece(kind, "w", ph.M().translate([x, y, 0]) @ ph.M().rotate([0, 0, 1], a))
        yield "", dict(d, **k), k, c


# ---- 2. the champion: a black king on the highest step, two white men below him ------------------------------------------------------------
class Father:
    F0, F1, DEPTH = 203, 325, 6                         # its own frame numbers: 203 is the first frame on screen
    WALL = 2.4
    STEPS = [(0.0, 1.02), (-1.16, .60), (1.16, .34)]    # x, height

    @classmethod
    def cam(cls, i):
        u = (i - 203) / 118
        an, D = math.radians(10 - 17 * u), 12.3 - 1.1 * u
        t = (-.0, 0, 2.02 - .05 * u)
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 2.35 - .15 * u), t=t, fov=FOV)

    @staticmethod
    def still(i):
        return 0

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        stone = dict(type="principled", base_color=ph.rgb(.27), roughness=.42, specular=.35)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.22)), **window(ph, (-5.8, -5.0, 4.6), (0, 0, 1.5), 3.0, 4.2, 13.),
                 top=ph.lamp((.6, -2.4, 9.0), (0, .4, 1.0), 3.4, 2.4, 4.4), strip=ph.lamp((4.8, -2.4, 2.4), (0, 0, 1.7), .30, 1.9, 6.0),
                 wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([30, 30, 1]), bsdf=ph.dif(.84)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([30, 30, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.30), roughness=.34, specular=.4)))
        q = {}
        for n, (x, h) in enumerate(cls.STEPS):
            q[f"step{n}"] = ph.box(x - .572, x + .572, -.60, .60, 0, h - .05, stone)
            q[f"slab{n}"] = ph.box(x - .578, x + .578, -.63, .63, h - .05, h, dict(type="principled", base_color=ph.rgb(.70), roughness=.30, specular=.45))
        q["king"] = ph.piece("king", "b", ph.M().translate([0, 0, cls.STEPS[0][1]]) @ ph.M().rotate([0, 0, 1], 10))
        q["second"] = ph.piece("knight", "w", ph.M().translate([cls.STEPS[1][0], 0, cls.STEPS[1][1]]) @ ph.M().rotate([0, 0, 1], -50))
        q["third"] = ph.piece("bishop", "w", ph.M().translate([cls.STEPS[2][0], 0, cls.STEPS[2][1]]) @ ph.M().rotate([0, 0, 1], 20))
        yield "", dict(d, **q), q, c


# ---- 3. the white king falls before her; then, as the story goes, the gold ---------------------------------------------------------------
class Coins:
    """where every coin lies, when it lands, and how it falls (slowed down: a table seen from close by, at a quarter of its speed)"""
    R, THICK, G = .235, .052, 46.0
    REST = [(-1.22, .42), (-.62, .62), (1.12, .62), (1.55, .05), (-1.42, -.32), (-1.05, -1.62), (-.50, -1.42), (.05, -1.70), (.55, -1.38), (1.05, -1.62),
            (-.72, -2.05), (.34, -2.12), (.84, -2.02), (1.46, -1.12), (-1.40, -1.18), (-.18, -2.42), (1.22, -2.30)]

    @classmethod
    def lands(cls, n):
        r = np.random.default_rng(300 + n)
        if n in (8, 4, 2):
            return P.t_of(P.COINS[0]) + {8: 0.0, 4: .10, 2: .21}[n]
        return P.t_of(P.COINS[1]) + (0.0 if n in (6, 12, 14) else float(r.uniform(-.10, .26)))

    @classmethod
    def pose(cls, n, t):
        """-> x, y, z of the centre, tilt (degrees), axis of the tilt; None while it is far above the picture"""
        r = np.random.default_rng(500 + n)
        x, y = cls.REST[n]
        dx, dy, ax, spin, off = r.uniform(-.7, .7), r.uniform(-.25, .25), r.uniform(0, 360), r.choice([-1, 1]) * r.uniform(500, 900), r.uniform(12, 26)
        d, h = t - cls.lands(n), cls.THICK / 2
        if d < 0:
            z = .5 * cls.G * d * d + 5.2 * -d
            return (x + dx * -d, y + dy * -d, h + z, off + spin * d, ax) if z < 6.5 else None
        z, v, q = 0.0, 3.6 * (1 + .3 * r.random()), d   # two bounces
        for k in range(2):
            T = 2 * v / cls.G
            if q < T:
                z = v * q - .5 * cls.G * q * q
                break
            q -= T
            v *= .42
        th = off * math.exp(-d / .085) * math.cos(d * 38)
        if abs(th) < .12:
            th = 0.0
        return x, y, h + z + cls.R * abs(math.sin(math.radians(th))), th, ax + 160 * min(d, .5)


class Last:
    F0, F1, DEPTH = 0, int(P.f_of(P.C3)) - int(P.f_of(P.C1)) + 3, 6      # its own frame numbers: 0 is the first frame on screen
    OFF = int(P.f_of(P.C1))
    KING = (-.88, -.72, 4, 12)
    QUEEN = (.42, .30)

    @classmethod
    def cam(cls, i):
        u = i / cls.F1
        an, D = math.radians(-9 + 13 * u), 10.4 - .9 * u
        t = (.08, 0, 1.62)
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 2.75), t=t, fov=FOV)

    @classmethod
    def king(cls, i):
        return round(topple(P.b_of((cls.OFF + i + .5) / P.FPS), P.KNOCK), 3)

    @classmethod
    def coins(cls, i):
        t = (cls.OFF + i + .5) / P.FPS
        return [Coins.pose(n, t) for n in range(len(Coins.REST))]

    @classmethod
    def still(cls, i):
        return cls.king(i), str([tuple(round(v, 3) for v in q) if q else None for q in cls.coins(i)])

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        base = dict(wall=dict(type="rectangle", to_world=ph.M().translate([0, 1.25, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([14, 14, 1]), bsdf=ph.dif(.82)),
                    floor=dict(type="rectangle", to_world=ph.M().scale([14, 14, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.36), roughness=.30, specular=.45)),
                    skirt=ph.box(-14, 14, 1.2, 1.25, 0, .13, ph.dif(.70)))
        q = dict(king=ph.piece("king", "w", fallen(ph, *cls.KING, th=cls.king(i))), queen=ph.piece("queen", "b", ph.M().translate([*cls.QUEEN, 0]) @ ph.M().rotate([0, 0, 1], 20)))
        gold = {}
        for n, k in enumerate(cls.coins(i)):
            if k:
                x, y, z, th, ax = k
                a = math.radians(ax)
                gold[f"coin{n}"] = ph.coin(ph.M().translate([x, y, z]) @ ph.M().rotate([math.cos(a), math.sin(a), 0], th) @ ph.M().rotate([0, 0, 1], n * 47))
        q.update(gold)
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
        W2, H2, B = 1.75, 2.35, .055
        for k, (x0, x1, z0, z1) in enumerate([(-3.5, -W2, -3.8, 3.8), (W2, 3.5, -3.8, 3.8), (-W2, W2, H2, 3.8), (-W2, W2, -3.8, -H2), (-B, B, -H2, H2), (-W2, W2, .75, .75 + 2 * B), (-W2, W2, -1.0, -1.0 + 2 * B)]):
            sun[f"fr{k}"] = dict(type="cube", to_world=fr @ ph.M().translate([(x0 + x1) / 2, 0, (z0 + z1) / 2]) @ ph.M().scale([(x1 - x0) / 2, .01, (z1 - z0) / 2]), bsdf=dk)
        yield "", dict(base, **q, **sun), q, c
        sky = dict(env=dict(type="constant", radiance=ph.rgb(.20)), soft=ph.lamp((-5.5, -5.5, 4.4), (0, 0, .9), 2.2, 2.2, 3.4), rim=ph.lamp((-3.6, .2, 2.2), (0, 0, .9), .25, 1.4, 6.0))
        yield "s", dict(base, **q, **sky), None, c
        if gold:
            yield "c", dict(base, **q), gold, c


def keys(sh):
    """frames that are really rendered: every sixth, more of them while something moves (the rest is interpolated), all of them while coins fall"""
    k = {*range(sh.F0, sh.F1, 6), sh.F1 - 1}
    if sh is Hook:
        for q in Hook.FOES:
            h = int(P.f_of(q[3]))
            k |= {*range(h - 10, h + 3, 2)}
    if sh is Last:
        h = int(P.f_of(P.KNOCK)) - Last.OFF
        k |= {*range(max(0, h - 24), h - 9, 3), *range(max(0, h - 9), h + 12)}
        t = [Coins.lands(n) for n in range(len(Coins.REST))]
        k |= {*range(int((min(t) - .46) * P.FPS) - Last.OFF, int((max(t) + .55) * P.FPS) - Last.OFF)}
    return sorted(v for v in k if sh.F0 <= v < sh.F1)


SHOTS = dict(Hook=Hook, Father=Father, Last=Last)
