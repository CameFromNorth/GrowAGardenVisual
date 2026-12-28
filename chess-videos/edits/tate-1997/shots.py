"""The 3D pictures: a table at night under one hard lamp that swings with the song.  Shared by photo.py (render) and render.py (type, haze).

One unit = one board square.  The camera looks along +y, floor z = 0.
"""
import json
import math

import numpy as np

import plan as P

BUILD = P.BUILD
LITE = "lite"                                           # the pieces with 60 000 faces
FOV = 31.5
clamp = lambda u: min(1.0, max(0.0, u))
ease = lambda u: clamp(u) ** 2 * (3 - 2 * clamp(u))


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


def swing(b, amp=.12, ph=0.0):
    """angle of the lamp: once to and fro in 8 beats; 112 beats are 14 swings, so the last frame meets the first"""
    return amp * math.sin(2 * math.pi * (b + ph) / 8)


def shade(ph, piv, L, a, r=.62, h=.62):
    """a black tin lamp on a cable: a cone, its white inside, a bulb and the light.  -> scene parts, centre of its mouth"""
    s, c = math.sin(a), math.cos(a)
    m = (piv[0] + L * s, piv[1], piv[2] - L * c)
    T = ph.M().translate(list(m)) @ ph.M().rotate([0, 1, 0], -math.degrees(a))
    return dict(tin=dict(type="ply", filename=ph.cone(r, .10, h, "shade_out"), to_world=T, bsdf=dict(type="twosided", b=dict(type="principled", base_color=ph.rgb(.02), roughness=.3, specular=.5))),
                inn=dict(type="ply", filename=ph.cone(r * .97, .09, h * .97, "shade_in"), to_world=T, bsdf=dict(type="twosided", b=ph.dif(.85))),
                cable=dict(type="cylinder", p0=[m[0] - h * s, m[1], m[2] + h * c], p1=list(piv), radius=.018, bsdf=ph.dif(.03)),
                bulb=dict(type="sphere", center=[m[0] - .16 * s, m[1], m[2] + .16 * c], radius=.15, bsdf=ph.dif(.95))), m


def spot(ph, m, a, e, cut=33, beam=27):
    """the hard light itself: a small source with a clean edge"""
    d = (-math.sin(a) * -1, 0, -math.cos(a))
    t = (m[0] + d[0], m[1], m[2] + d[2])
    return dict(type="spot", to_world=ph.M().look_at(origin=list(m), target=list(t), up=[0, 1, 0]), intensity=ph.rgb(e), cutoff_angle=cut, beam_width=beam)


def table(ph):
    return dict(type="rectangle", to_world=ph.M().scale([60, 60, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.16), roughness=.30, specular=.5, clearcoat=.35, clearcoat_gloss=.9))


# ---- 1. the white knight under the lamp; then the light finds the kings behind it --------------------------------------------------------
class Hook:
    F0, F1, DEPTH = 0, int(P.f_of(P.C1)) + 1, 6
    N, SC, PIV, L = (.10, 0.0), 2.05, (.0, .1, 9.2), 3.75
    KINGS = [(-1.55, 2.3, 1.62), (1.75, 2.5, 1.62), (-3.0, 4.6, 1.62), (3.1, 4.9, 1.62), (.35, 5.4, 1.62)]

    @classmethod
    def cam(cls, i):
        u = i / P.FPS / 3.0
        return dict(o=(-.55 + .42 * u, -10.4 + .62 * u, 1.35 + .10 * u), t=(.0, 0, 2.58), fov=FOV)

    @classmethod
    def lamp(cls, i):
        return swing(P.b_of(i / P.FPS), .13)

    @classmethod
    def pieces(cls, ph):
        return dict(kn=ph.piece("knight", "w", ph.M().translate([*cls.N, 0]) @ ph.M().rotate([0, 0, 1], 24) @ ph.M().scale(cls.SC)))

    @classmethod
    def build(cls, ph, i):
        a = cls.lamp(i)
        q, m = shade(ph, cls.PIV, cls.L, a)
        kings = {f"k{n}": ph.piece("king", "b", ph.M().translate([x, y, 0]) @ ph.M().rotate([0, 0, 1], 15 * n) @ ph.M().scale(s), LITE) for n, (x, y, s) in enumerate(cls.KINGS)}
        base = dict(cls.pieces(ph), floor=table(ph), **kings)
        yield "", dict(base, **q, env=dict(type="constant", radiance=ph.rgb(.0012)), key=spot(ph, m, a, 210.), fill=ph.lamp((-5.5, -5.0, 3.0), (0, 0, 1.8), .5, 2.2, 1.5)), cls.cam(i)
        if i % 6 == 0 or i == cls.F1 - 1:                # the second light: behind the kings, steady
            yield "_k", dict(base, l=ph.lamp((-5.5, 7.0, 4.6), (0, 2.5, 1.6), .7, 2.6, 26.), r=ph.lamp((5.5, 7.5, 4.6), (0, 2.5, 1.6), .7, 2.6, 26.)), cls.cam(i)


# ---- 1b. the other first picture: a small black king, and the shadow of a knight on the wall ------------------------------------------------
class HookB(Hook):
    WALL = 3.4

    @classmethod
    def cam(cls, i):
        u = i / P.FPS / 3.0
        return dict(o=(.10 - .2 * u, -10.4 + .62 * u, 1.9), t=(.0, 0, 2.75), fov=FOV)

    @classmethod
    def build(cls, ph, i):
        b = P.b_of(i / P.FPS)
        u = ease(b / 7.5)
        a = .9 * math.sin(2 * math.pi * b / 8)
        # a low lamp in front, a knight between lamp and wall and outside the picture: it comes nearer to the lamp and its shadow grows
        l = (3.3 + .12 * a, -7.6, .16)
        k = .235 - .055 * u
        w = (.55, cls.WALL, 0.0)
        n = tuple(l[j] + (w[j] - l[j]) * k for j in range(3))
        yield "", dict(env=dict(type="constant", radiance=ph.rgb(.002)), key=dict(type="spot", to_world=ph.M().look_at(origin=list(l), target=[.15, cls.WALL, 2.3], up=[0, 0, 1]), intensity=ph.rgb(230.), cutoff_angle=19.5, beam_width=6),
                       wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([40, 40, 1]), bsdf=ph.dif(.55)), floor=table(ph),
                       king=ph.piece("king", "b", ph.M().translate([-.95, .4, 0]) @ ph.M().rotate([0, 0, 1], 20) @ ph.M().scale(.92), LITE),
                       kn=ph.piece("knight", "w", ph.M().translate([n[0], n[1], .02]) @ ph.M().rotate([0, 0, 1], 12) @ ph.M().scale(.72))), cls.cam(i)


# ---- 2. the black king falls -----------------------------------------------------------------------------------------------------------------
def topple(ph, sc, x, y, th, to, spin=0.0):
    r = .42 * sc
    a = math.radians(to)
    ax, ay = math.cos(a), math.sin(a)
    return ph.M().translate([x, y, 0]) @ ph.M().translate([r * ax, r * ay, 0]) @ ph.M().rotate([-ay, ax, 0], th) @ ph.M().translate([-r * ax, -r * ay, 0]) @ ph.M().rotate([0, 0, 1], spin) @ ph.M().scale(sc)


REST = 95.4


class Fall:
    F0, F1, DEPTH = int(P.f_of(P.C2)), int(P.f_of(P.C3)) + 1, 6
    PIV, L, SC = (.0, .0, 9.2), 4.45, 1.2

    @classmethod
    def th(cls, t):
        if t < 0:
            return max(8.0, REST * math.exp(6.2 * t))
        return REST - 7.0 * abs(math.sin(math.pi * t / .19)) * math.exp(-t / .10) if t < .5 else REST

    @classmethod
    def cam(cls, i):
        t = i / P.FPS - P.t_of(P.CRASH)
        k = .05 * math.exp(-t / .12) * math.sin(t * 55) if t > 0 else 0
        u = (i - cls.F0) / (cls.F1 - cls.F0)
        return dict(o=(.55 - .5 * u, -10.2 + .7 * u, 1.75 + k), t=(.0, 0, 2.10 + k), fov=FOV)

    @classmethod
    def lamp(cls, i):
        t = i / P.FPS - P.t_of(P.CRASH)
        return swing(P.b_of(i / P.FPS), .13) + (.06 * math.exp(-t / .5) * math.sin(t * 9) if t > 0 else 0)

    @classmethod
    def build(cls, ph, i):
        a = cls.lamp(i)
        q, m = shade(ph, cls.PIV, cls.L, a)
        t = (i + .5) / P.FPS - P.t_of(P.CRASH)
        yield "", dict(q, floor=table(ph), env=dict(type="constant", radiance=ph.rgb(.0012)), key=spot(ph, m, a, 210.), fill=ph.lamp((-5.5, -5.0, 3.0), (0, 0, 1.0), .5, 2.2, 1.8),
                       rim=ph.lamp((3.8, 5.0, 4.2), (0, 0, .8), .6, 2.4, 9.), king=ph.piece("king", "b", topple(ph, cls.SC, 1.70 - 1.35 * (1 - min(cls.th(t), REST) / REST) ** .8, .1, cls.th(t), 187, 16))), cls.cam(i)


# ---- 3. mate on a real board: she stands beside the king -----------------------------------------------------------------------------------------
xy = lambda s: (int(s) % 8 - 3.5, int(s) // 8 - 3.5)


class Mate:
    F0, F1, DEPTH = int(P.f_of(P.C4)), int(P.f_of(P.C5)) + 1, 6
    PIV, L = (2.95, 4.5, 8.6), 4.0

    @classmethod
    def cam(cls, i):
        u = (i - cls.F0) / (cls.F1 - cls.F0)
        an = math.radians(100 - 16 * u)
        D = 6.7 - .55 * u
        return dict(o=(2.95 + D * math.cos(an), 3.5 + D * math.sin(an), 1.15), t=(2.95, 3.5, 1.62), fov=FOV)

    @classmethod
    def lamp(cls, i):
        return swing(P.b_of(i / P.FPS), .11)

    @classmethod
    def build(cls, ph, i):
        pos = {int(k): v for k, v in json.load(open(BUILD / "game.json"))["final"].items()}
        a = cls.lamp(i)
        q, m = shade(ph, cls.PIV, cls.L, a)
        names = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
        for c in {*pos.values()}:
            q["g_" + ("w" if c.isupper() else "b") + c.lower()] = dict(type="shapegroup", m=ph.piece(names[c.lower()], "w" if c.isupper() else "b", ph.M(), LITE))
        for s, c in pos.items():
            x, y = xy(s)
            turn = {"n": 118, "N": -60, "k": 20, "K": 74, "Q": 20}.get(c, 0)
            q[f"p{s}"] = dict(type="instance", to_world=ph.M().translate([x, y, 0]) @ ph.M().rotate([0, 0, 1], turn), g=dict(type="ref", id="g_" + ("w" if c.isupper() else "b") + c.lower()))
        yield "", dict(q, env=dict(type="constant", radiance=ph.rgb(.0015)), key=spot(ph, m, a, 130., 42, 34), fill=ph.lamp((7.5, 9.5, 3.4), (3, 3.5, .9), .5, 2.2, 7.),
                       rim=ph.lamp((-3.0, -2.0, 4.6), (3, 3.5, .9), .7, 2.6, 16.),
                       squares=dict(type="rectangle", to_world=ph.M().scale([4, 4, 1]), bsdf=dict(type="principled", base_color=ph.tex(cls.checker, "checker"), roughness=.20, specular=.5, clearcoat=.6, clearcoat_gloss=.93)),
                       slab=ph.box(-4.16, 4.16, -4.16, 4.16, -.40, -.004, dict(type="principled", base_color=ph.rgb(.02), roughness=.25, specular=.5, clearcoat=.5, clearcoat_gloss=.9)),
                       floor=dict(type="rectangle", to_world=ph.M().translate([0, 0, -.40]) @ ph.M().scale([60, 60, 1]), bsdf=ph.dif(.06))), cls.cam(i)

    @staticmethod
    def checker():
        """a1 dark: the first row of the picture is the first rank"""
        n = 256
        a = np.zeros((8 * n, 8 * n), np.float32)
        for j in range(8):
            for i in range(8):
                a[j * n:j * n + n, i * n:i * n + n] = .045 if (i + j) % 2 == 0 else .72
        return np.clip(a * 255, 0, 255).astype(np.uint8)


# ---- 4. the knight again, the king at its feet; runs into the first frame of the film ---------------------------------------------------------------
class End(Hook):
    F0, F1 = int(P.f_of(P.C5)), P.NF + 1

    @classmethod
    def cam(cls, i):
        return Hook.cam(i - P.NF)

    @classmethod
    def build(cls, ph, i):
        a = cls.lamp(i)
        q, m = shade(ph, cls.PIV, cls.L, a)
        yield "", dict(cls.pieces(ph), **q, floor=table(ph), env=dict(type="constant", radiance=ph.rgb(.0012)), key=spot(ph, m, a, 210.), fill=ph.lamp((-5.5, -5.0, 3.0), (0, 0, 1.8), .5, 2.2, 1.5),
                       rim=ph.lamp((4.5, 5.0, 3.6), (0, -.6, .6), .6, 2.4, 9.),
                       king=ph.piece("king", "b", topple(ph, .95, 1.0, -1.75, REST, 176, -14), LITE)), cls.cam(i)


def keys(sh):
    """the lamp swings, so the shadows move: every second frame, all of them while the king falls; between them optical flow"""
    k = [*range(sh.F0, sh.F1, 2)]
    if sh is Fall:
        h = int(P.f_of(P.CRASH))
        k += [*range(h - 11, h + 12)]
    return sorted({q for q in k if sh.F0 <= q < sh.F1} | {sh.F1 - 1})


SHOTS = dict(Hook=Hook, HookB=HookB, Fall=Fall, Mate=Mate, End=End)
