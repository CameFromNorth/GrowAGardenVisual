"""The 3D pictures: geometry, light and camera path, shared by the renderer (photo.py) and the compositor (render.py).

One unit = one board square.  Wall y = 0 (camera on the -y side), floor z = 0.
"""
import json
import math
from pathlib import Path

import numpy as np

import plan as P

BUILD = P.BUILD
LITE = "lite"                                           # the same pieces with 60 000 faces, for the 3D board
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


def floor_plane(c):
    """homography: (x, y) on the board, z = 0 -> screen px"""
    o, r, u, f, k = frame(c)
    cols = []
    for e in (np.array([1., 0, 0]), np.array([0, 1., 0]), -o):
        cols.append([e @ r * k + e @ f * P.W / 2, -(e @ u) * k + e @ f * P.H / 2, e @ f])
    return np.array(cols).T


# ---- the dark room with the door ajar -------------------------------------------------------------------------------------------------
class Dark:
    WALL, SC = 4.2, 1.50                                # the back wall carries the type; how much larger than life the pieces are
    DOOR = (.86, 2.10, 6.6)                             # left and right edge, height of the gap
    AT = (-.10, .0)                                      # where the king stands
    DEPTH = 6

    @classmethod
    def base(cls, ph, beam=1.0):
        x0, x1, h = cls.DOOR
        y, w = cls.WALL, ph.dif(.045)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.016)),
                 left=ph.box(-40, x0, y, y + .25, 0, 40, w), right=ph.box(x1, 40, y, y + .25, 0, 40, w), over=ph.box(x0, x1, y, y + .25, h, 40, w),
                 floor=dict(type="rectangle", to_world=ph.M().scale([40, 40, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.34), roughness=.26, specular=.5)),
                 beyond=dict(type="rectangle", to_world=ph.M().translate([1.2, y + 7, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([9, 14, 1]), bsdf=ph.dif(.9)),
                 bulb=ph.lamp((1.2, y + 3.0, 9.0), (1.2, y + 6.8, 2.5), 2.0, 1.0, 26. * beam),
                 sun=ph.lamp((5.6, y + 9.5, 9.6), (-.10, .2, .3), .8, .8, 620. * beam),          # through the gap to the floor in front
                 front=ph.lamp((-4.6, -6.4, 5.4), (-.1, 0, 1.4), 1.1, 1.5, 38.))
        return d

    @classmethod
    def cam(cls, i):
        u = i / P.FPS / 3.4
        return dict(o=(-.34 + .30 * u, -11.2 + .55 * u, 1.10), t=(.0, 0, 2.10), fov=FOV)


def topple(ph, kind, sc, x, y, th, spin=0.0, to=180.0, slide=1.95):
    """a large piece tipped by th degrees over the edge of its foot, towards azimuth `to` (180 = to the left); the foot slips the other way"""
    r = {"queen": .412, "king": .42}[kind] * sc
    a = math.radians(to)
    ax, ay = math.cos(a), math.sin(a)
    k = slide * (1 - math.cos(math.radians(min(th, 90))))
    x, y = x - ax * k, y - ay * k
    return ph.M().translate([x, y, 0]) @ ph.M().translate([r * ax, r * ay, 0]) @ ph.M().rotate([-ay, ax, 0], th) @ ph.M().translate([-r * ax, -r * ay, 0]) @ ph.M().rotate([0, 0, 1], spin) @ ph.M().scale(sc)


def fall(t, end=95.4):
    """angle of a falling king, t seconds from the blow"""
    if t < 0:
        return end * math.exp(5.4 * t) if t > -1.0 else 0.0
    return end - 6.0 * abs(math.sin(math.pi * t / .20)) * math.exp(-t / .10) if t < .5 else end


class Hook(Dark):
    F0, F1 = 0, int(P.f_of(P.SCENES[1][0])) + 1
    FAST = P.f_of(P.TIP)

    @classmethod
    def build(cls, ph, i):
        q = dict(king=ph.piece("king", "w", topple(ph, "king", cls.SC, *cls.AT, fall((i - cls.FAST) / P.FPS), -14, 188), LITE))
        yield "", dict(cls.base(ph), **q), q, cls.cam(i)


# ---- next door: two of them in the doorway, looking the other way ---------------------------------------------------------------------------
class Next:
    F0, F1, DEPTH = int(P.f_of(8)), int(P.f_of(15.4)) + 1, 5
    WALL, FAST = 3.2, None

    @classmethod
    def cam(cls, i):
        u = (i - cls.F0) / (cls.F1 - cls.F0)
        return dict(o=(.22 - .30 * u, -10.4 + .9 * u, 1.35), t=(.0, 0, 2.30), fov=FOV)

    @classmethod
    def build(cls, ph, i):
        y, h, x = cls.WALL, 3.35, 1.62
        w = ph.dif(.10)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.012)),
                 left=ph.box(-40, -x, y, y + .3, 0, 40, w), right=ph.box(x, 40, y, y + .3, 0, 40, w), over=ph.box(-x, x, y, y + .3, h, 40, w),
                 floor=dict(type="rectangle", to_world=ph.M().scale([60, 60, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.42), roughness=.24, specular=.5)),
                 beyond=dict(type="rectangle", to_world=ph.M().translate([0, y + 13, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([20, 20, 1]), bsdf=ph.dif(.9)),
                 top=ph.lamp((0, y + 7.5, 11.), (0, y + 9.0, 0), 4.0, 2.5, 7.5), sun=ph.lamp((1.4, y + 12.5, 8.0), (0, -1.0, 0), .8, .8, 190.), rim=ph.lamp((-3.6, 1.2, 4.2), (0, 1.6, 1.8), .3, 1.6, 6.))
        for k in range(4):                              # a small table far away: he sits there and is winning, they think
            d[f"leg{k}"] = ph.box(-.62 + 1.1 * (k % 2), -.48 + 1.1 * (k % 2), y + 7.0 + 1.0 * (k // 2), y + 7.14 + 1.0 * (k // 2), 0, .92, ph.dif(.05))
        d["table"] = ph.box(-.74, .74, y + 6.9, y + 8.3, .92, 1.04, ph.dif(.05))
        s = .20
        far = [("king", "w", -.34, 7.2), ("queen", "b", .30, 7.9), ("king", "b", .02, 8.0), ("rook", "w", -.10, 7.3), ("bishop", "w", .14, 7.25), ("knight", "b", -.30, 7.85)]
        for k, (kind, c, fx, fy) in enumerate(far):
            d[f"f{k}"] = ph.piece(kind, c, ph.M().translate([fx, y + fy, 1.04]) @ ph.M().scale(s * 2.1), LITE)
        n = .012 * math.sin((i - cls.F0) * .13)         # one of them leans over to the other
        q = dict(a=ph.piece("king", "b", ph.M().translate([-.80, y - .75, 0]) @ ph.M().rotate([0, 1, 0], 2.0 + 90 * n) @ ph.M().scale(1.52), LITE),
                 b=ph.piece("bishop", "b", ph.M().translate([.72, y - .60, 0]) @ ph.M().rotate([0, 0, 1], 60) @ ph.M().scale(1.72), LITE))
        yield "", dict(d, **q), q, cls.cam(i)


# ---- Qg2 mate on a real board, at night --------------------------------------------------------------------------------------------------------
xy = lambda s: (int(s) % 8 - 3.5, int(s) // 8 - 3.5)
FROM, TO, KSQ = 23, 14, 6                               # h3, g2, g1


class Mate:
    """from the corner behind the h pawn: the queen comes past it and stops in front of the king; far behind her stands the bishop that guards her"""
    F0, F1, DEPTH = int(P.f_of(42)), int(P.f_of(45.3)) + 1, 6
    FAST = P.f_of(44)

    @classmethod
    def cam(cls, i):
        t = (i + .5 - cls.FAST) / P.FPS
        u = min(1.0, (t + .80) / 1.75)
        k = .035 * math.exp(-t / .10) * math.sin(t * 60) if t > 0 else 0
        return dict(o=(6.75 - .40 * u, -7.75 + .55 * u, .98 + .06 * u + k), t=(2.70, -2.90, 1.42 + k), fov=FOV)

    @classmethod
    def queen(cls, t):
        u = clamp((t + .36) / .36)
        e = u ** 2.1
        (x0, y0), (x1, y1) = xy(FROM), xy(TO)
        return x0 + (x1 - x0) * e, y0 + (y1 - y0) * e, .30 * 4 * u * (1 - u) * (1 - .35 * u) if t < 0 else .07 * math.sin(math.pi * clamp(t / .13))

    @classmethod
    def build(cls, ph, i):
        """i may be a fraction of a frame: the renderer averages a few of them while the queen flies"""
        pos = {int(k): v for k, v in json.load(open(BUILD / "game.json"))["mate"].items()}
        t = (i + .5 - cls.FAST) / P.FPS
        q = {}
        names = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
        for c in {*pos.values()}:
            q["g_" + ("w" if c.isupper() else "b") + c.lower()] = dict(type="shapegroup", m=ph.piece(names[c.lower()], "w" if c.isupper() else "b", ph.M(), LITE))
        hx, hy = xy(TO)
        for s, c in pos.items():
            x, y = xy(s)
            z, T = 0.0, ph.M()
            r = math.hypot(x - hx, y - hy)
            v = (t - .012 * r) / .22
            if s == FROM:
                x, y, z = cls.queen(t)
            elif s == KSQ and t > 0:                    # the king is thrown back, rocks and comes to rest
                th = 12 * math.exp(-t / .22) * math.sin(2 * math.pi * t / .38)
                e = -.40 if th > 0 else .40
                T = ph.M().translate([0, e, 0]) @ ph.M().rotate([1, 0, 0], th) @ ph.M().translate([0, -e, 0])
            elif 0 < v < 1:
                a = .15 * math.exp(-r / 3.0)
                z = 4 * a * v * (1 - v)
                T = ph.M().rotate([-(y - hy), x - hx, 0], 55 * a * math.sin(2 * math.pi * v) * (1 - v))
            turn = {"n": 118, "N": -60, "k": 20, "K": 44, "q": 20}.get(c, 0)
            q[f"p{s}"] = dict(type="instance", to_world=ph.M().translate([x, y, z]) @ T @ ph.M().rotate([0, 0, 1], turn), g=dict(type="ref", id="g_" + ("w" if c.isupper() else "b") + c.lower()))
        c = (2.6, -2.8, .8)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.012)), key=ph.lamp((8.6, -4.0, 5.2), c, 1.1, 1.3, 19.), rim=ph.lamp((-5.2, -1.2, 3.4), c, .7, 2.4, 40.),
                 rim2=ph.lamp((3.4, 4.4, 3.4), c, .6, 2.4, 26.), front=ph.lamp((3.0, -10.5, 2.4), c, .8, 1.8, 6.),
                 squares=dict(type="rectangle", to_world=ph.M().scale([4, 4, 1]), bsdf=dict(type="principled", base_color=ph.tex(cls.checker, "checker"), roughness=.20, specular=.5, clearcoat=.6, clearcoat_gloss=.93)),
                 slab=ph.box(-4.16, 4.16, -4.16, 4.16, -.40, -.004, dict(type="principled", base_color=ph.rgb(.010), roughness=.25, specular=.5, clearcoat=.5, clearcoat_gloss=.9)))
        yield "", dict(d, **q), q, cls.cam(i)

    @staticmethod
    def checker():
        """a1 dark: the first row of the picture is the first rank"""
        n = 256
        a = np.zeros((8 * n, 8 * n), np.float32)
        for j in range(8):
            for i in range(8):
                a[j * n:j * n + n, i * n:i * n + n] = .030 if (i + j) % 2 == 0 else .76
        return np.clip(a * 255, 0, 255).astype(np.uint8)


def keys(sh):
    """frames that are really rendered: all of them while something moves, every few where only the camera creeps (the rest is optical flow)"""
    r = lambda a, b, n=1: [*range(a, b, n)]
    h = int(sh.FAST) if getattr(sh, "FAST", None) else 0
    if sh is Hook:
        k = r(0, h - 30, 5) + r(h - 30, h + 14) + r(h + 14, sh.F1, 4)
    elif sh is Mate:
        k = r(sh.F0, h - 12, 3) + r(h - 12, h + 14) + r(h + 14, sh.F1, 3)
    else:
        k = r(sh.F0, sh.F1, 6)
    return sorted({*k, sh.F1 - 1})


SHOTS = dict(Hook=Hook, Next=Next, Mate=Mate)
