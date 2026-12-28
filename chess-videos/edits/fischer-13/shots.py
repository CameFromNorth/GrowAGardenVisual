"""The 3D pictures: geometry, light and camera path, shared by the renderer (photo.py) and the compositor (render.py).

One unit = one board square.  Wall y = 0 (camera on the -y side), floor z = 0.
"""
import json
import math
from pathlib import Path

import numpy as np

import plan as P

BUILD = P.BUILD
# The pictures have their own clock, so that they fit any song: frames of a reference film.  render.py shifts it to the film (Show.ref).
CRASH, HIT, LAST = 75.0, 1255.395, 1402                 # the queen hits the floor; the rook lands; the frame after the last one of End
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


# ---- the white room of the first and the last picture -------------------------------------------------------------------------------
class Room:
    WALL, SC = 3.4, 1.80                                # the wall carries the type; how much larger than the boy the grown-ups are
    BOY = (-.98, -1.75)                                 # he stands on the same spot in both pictures
    F0, F1, DEPTH = 0, 1, 6

    @classmethod
    def base(cls, ph):
        return dict(env=dict(type="constant", radiance=ph.rgb(.13)), **window(ph, (-6.8, -4.6, 5.0), (.2, 0, 1.4), 3.0, 4.2, 14.),
                    top=ph.lamp((.4, -1.6, 10.5), (.3, .4, 0), 4.4, 3.2, 2.0), strip=ph.lamp((5.6, -2.4, 2.6), (0, 0, 1.6), .22, 2.6, 9.),
                    wash=ph.lamp((-1.0, -2.0, 8.5), (0, cls.WALL, 3.6), 3.0, 1.2, 6.5),
                    wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([40, 40, 1]), bsdf=ph.dif(.86)),
                    floor=dict(type="rectangle", to_world=ph.M().scale([40, 40, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.66), roughness=.24, specular=.45)))

    @classmethod
    def boy(cls, ph):
        return ph.piece("pawn", "b", ph.M().translate([*cls.BOY, 0]) @ ph.M().scale(.98), LITE)


def topple(ph, kind, sc, x, y, th, spin=0.0, to=180.0, end=-.60):
    """a large piece tipped by th degrees over the edge of its foot, towards azimuth `to` (180 = to the left);
    the foot slips away under it, so that the head comes to rest at x = end, beside the boy"""
    r = {"queen": .412, "king": .42}[kind] * sc
    a = math.radians(to)
    ax, ay = math.cos(a), math.sin(a)
    x += (end + sc * {'queen': 1.69, 'king': 1.94}[kind] + r - x) * (1 - math.cos(math.radians(min(th, 90)))) ** 1.0
    return ph.M().translate([x, y, 0]) @ ph.M().translate([r * ax, r * ay, 0]) @ ph.M().rotate([-ay, ax, 0], th) @ ph.M().translate([-r * ax, -r * ay, 0]) @ ph.M().rotate([0, 0, 1], spin) @ ph.M().scale(sc)


REST = dict(queen=95.6, king=95.4)


# ---- 1. he was 13. he gave away his queen. -------------------------------------------------------------------------------------------
class Hook(Room):
    F0, F1 = 0, 93
    QX, QY = .62, .15                                   # she falls behind him

    @classmethod
    def fall(cls, t):
        """her angle, t seconds from the blow"""
        end = REST["queen"]
        if t < 0:
            return end * math.exp(5.4 * t) if t > -1.0 else 0.0
        return end - 6.0 * abs(math.sin(math.pi * t / .20)) * math.exp(-t / .10) if t < .5 else end

    @classmethod
    def cam(cls, i):
        u = i / P.FPS / 3.1
        return dict(o=(.10 - .16 * u, -11.0 + .50 * u, 1.18), t=(.0, 0, 2.06), fov=FOV)

    @classmethod
    def build(cls, ph, i):
        q = dict(queen=ph.piece("queen", "b", topple(ph, "queen", cls.SC, cls.QX, cls.QY, cls.fall((i - CRASH) / P.FPS), 20, 176), LITE), pawn=cls.boy(ph))
        yield "", dict(cls.base(ph), **q), q, cls.cam(i)


# ---- 1b. the other first picture: the queen alone in the dark, very close ---------------------------------------------------------------
class HookB(Room):
    F0, F1 = 0, 93

    @classmethod
    def cam(cls, i):
        u = i / P.FPS / 3.1
        an = math.radians(-14 + 12 * u)
        D = 5.7 - .45 * u
        return dict(o=(D * math.sin(an), -D * math.cos(an), 1.02), t=(0, 0, 1.46), fov=FOV)

    @classmethod
    def build(cls, ph, i):
        q = dict(queen=ph.piece("queen", "b", ph.M().rotate([0, 0, 1], 20), LITE))
        yield "", dict(env=dict(type="constant", radiance=ph.rgb(.012)), a=ph.lamp((-3.4, 2.0, 2.2), (0, 0, 1), .5, 2.4, 30.), b=ph.lamp((3.6, 1.4, 2.0), (0, 0, 1), .45, 2.4, 26.),
                       top=ph.lamp((.2, -.6, 5.2), (0, 0, .8), .8, .8, 9.), front=ph.lamp((-3.2, -4.6, 3.2), (0, 0, 1.1), .5, 1.6, 7.),
                       floor=dict(type="rectangle", to_world=ph.M().scale([40, 40, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.02), roughness=.22, specular=.5)), **q), q, cls.cam(i)


# ---- 2. 41...Rc2 mate on a real board --------------------------------------------------------------------------------------------------
xy = lambda s: (int(s) % 8 - 3.5, int(s) // 8 - 3.5)
A2, C2SQ, C1SQ = 8, 10, 2


class Mate:
    """camera low beside the white king, looking along the first two ranks: the rook comes from a2 and stops in his face"""
    F0, F1, DEPTH = 1212, 1298, 6
    WALL = -10.5

    @classmethod
    def cam(cls, i):
        t = (i + .5 - HIT) / P.FPS
        u = min(1.0, (t + .62) / 2.05)                  # the camera is already on its way when the picture opens
        k = .035 * math.exp(-t / .10) * math.sin(t * 60) if t > 0 else 0
        w = io((t + .62) / 1.0, 2.0)
        return dict(o=(4.9 - .75 * u, -4.55 + .45 * u, .92 + .10 * u + k), t=(-1.5, -2.98 + .06 * w, 1.24 + k), fov=FOV)

    @classmethod
    def rook(cls, t):
        """place and height of the rook, t seconds from the landing"""
        u = clamp((t + .40) / .40)
        e = u ** 2.1
        x0, y0 = xy(A2)
        return x0 + 2.0 * e, y0, .34 * 4 * u * (1 - u) * (1 - .35 * u) if t < 0 else .07 * math.sin(math.pi * clamp(t / .13))

    @classmethod
    def build(cls, ph, i):
        """i may be a fraction of a frame: the renderer averages a few of them while the rook flies"""
        pos = {int(k): v for k, v in json.load(open(BUILD / "game.json"))["mate"].items()}
        t = (i + .5 - HIT) / P.FPS
        q = {}
        names = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
        for c in {*pos.values()}:
            q["g_" + ("w" if c.isupper() else "b") + c.lower()] = dict(type="shapegroup", m=ph.piece(names[c.lower()], "w" if c.isupper() else "b", ph.M(), LITE))
        hx, hy = xy(C2SQ)
        for s, c in pos.items():
            x, y = xy(s)
            z, T = 0.0, ph.M()
            r = math.hypot(x - hx, y - hy)
            v = (t - .012 * r) / .22
            if s == A2:
                x, y, z = cls.rook(t)
            elif s == C1SQ and t > 0:                   # the white king is thrown back, rocks and comes to rest
                th = 13 * math.exp(-t / .22) * math.sin(2 * math.pi * t / .38)
                e = -.40 if th > 0 else .40
                T = ph.M().translate([0, e, 0]) @ ph.M().rotate([1, 0, 0], th) @ ph.M().translate([0, -e, 0])
            elif 0 < v < 1:
                a = .15 * math.exp(-r / 3.0)
                z = 4 * a * v * (1 - v)
                T = ph.M().rotate([-(y - hy), x - hx, 0], 55 * a * math.sin(2 * math.pi * v) * (1 - v))
            turn = {"n": 118, "N": -60, "k": 20, "K": 74, "Q": 20}.get(c, 0)
            q[f"p{s}"] = dict(type="instance", to_world=ph.M().translate([x, y, z]) @ T @ ph.M().rotate([0, 0, 1], turn), g=dict(type="ref", id="g_" + ("w" if c.isupper() else "b") + c.lower()))
        d = dict(env=dict(type="constant", radiance=ph.rgb(.13)), key=ph.lamp((1.6, -9.0, 5.4), (-1.5, -2.6, .7), 1.6, 1.8, 13.), rim=ph.lamp((-3.4, 4.6, 4.2), (-1.5, -2.6, .8), .8, 2.6, 15.),
                 side=ph.lamp((3.8, 3.8, 3.0), (-1.5, -2.6, .8), .6, 2.4, 13.), wash=ph.lamp((-6.0, -2.4, 7.5), (cls.WALL, -2.6, 3.0), 4.5, 1.6, 5.0),
                 squares=dict(type="rectangle", to_world=ph.M().scale([4, 4, 1]), bsdf=dict(type="principled", base_color=ph.tex(cls.checker, "checker"), roughness=.20, specular=.5, clearcoat=.6, clearcoat_gloss=.93)),
                 slab=ph.box(-4.16, 4.16, -4.16, 4.16, -.40, -.004, dict(type="principled", base_color=ph.rgb(.010), roughness=.25, specular=.5, clearcoat=.5, clearcoat_gloss=.9)),
                 wall=dict(type="rectangle", to_world=ph.M().translate([cls.WALL, 0, 0]) @ ph.M().rotate([0, 1, 0], 90) @ ph.M().scale([40, 40, 1]), bsdf=ph.dif(.86)),
                 floor=dict(type="rectangle", to_world=ph.M().translate([0, 0, -.40]) @ ph.M().scale([40, 40, 1]), bsdf=ph.dif(.80)))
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


# ---- 3. the boy and the fallen king -----------------------------------------------------------------------------------------------------
class End(Room):
    F0, F1 = 1336, LAST

    @classmethod
    def cam(cls, i):
        return Hook.cam(i - LAST)                       # runs into the first frame of the film

    @classmethod
    def build(cls, ph, i):
        q = dict(king=ph.piece("king", "w", topple(ph, "king", 1.62, Hook.QX, Hook.QY, REST["king"], -14, 176), LITE), pawn=cls.boy(ph))
        yield "", dict(cls.base(ph), **q), q, cls.cam(i)


def keys(sh):
    """frames that are really rendered: all of them while something moves, every few where only the camera creeps (the rest is optical flow)"""
    r = lambda a, b, n=1: [*range(a, b, n)]
    if sh is Hook:
        h = int(CRASH)
        k = r(0, h - 30, 4) + r(h - 30, h + 14) + r(h + 14, sh.F1, 4)
    elif sh is Mate:
        k = r(sh.F0, 1236, 8) + r(1236, 1269) + r(1269, sh.F1, 3)
    else:
        k = r(sh.F0, sh.F1, 5)
    return sorted({*k, sh.F1 - 1})


SHOTS = dict(Hook=Hook, HookB=HookB, Mate=Mate, End=End)
