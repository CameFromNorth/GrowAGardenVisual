"""The 3D pictures: a white room with two huge rooks, and the board at the end with the way the king came.  Shared by photo.py (render) and render.py (type).

One unit = one board square.  The camera looks along +y, floor z = 0.  build() yields (tag, scene, what stands in front of the wall, pieces only, camera)."""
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


def floor_plane(c):
    """homography: (x, y) on the board, z = 0 -> screen px"""
    o, r, u, f, k = frame(c)
    cols = []
    for e in (np.array([1., 0, 0]), np.array([0, 1., 0]), -o):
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


# ---- 1. two rooks and the king between them -----------------------------------------------------------------------------------------------------
class Hook:
    F0, F1, DEPTH = 0, int(P.f_of(P.C1)) + 1, 6
    WALL, HIT, SC = 3.2, 2.5, 1.72                      # the second rook stops on this beat

    @classmethod
    def cam(cls, i):
        t = i / P.FPS - P.t_of(cls.HIT)
        k = .07 * math.exp(-t / .11) * math.sin(t * 60) if t > 0 else 0
        u = i / P.FPS / 3.5
        return dict(o=(-.35 + .5 * u, -10.8 + .65 * u, 1.05 + k), t=(0, 0, 2.28 + k), fov=FOV)

    @classmethod
    def slide(cls, t):
        """the second rook comes in from the right along the table: distance left to go, and how far it nods when it stops"""
        return (12.0 * -t, 0.0) if t < 0 else (0.0, 7.0 * math.exp(-t / .13) * abs(math.sin(math.pi * t / .20)))

    @classmethod
    def build(cls, ph, i):
        t = (i + .5) / P.FPS - P.t_of(cls.HIT)
        hop = .16 * 4 * (t / .24) * (1 - t / .24) if 0 < t < .24 else 0
        far, nod = cls.slide(t)
        r = .42 * cls.SC
        q = dict(r1=ph.piece("rook", "w", ph.M().translate([-.90, .5, 0]) @ ph.M().scale(cls.SC)), r2=ph.piece("rook", "w", ph.M().translate([.92 + min(far, 6), .3, 0]) @ ph.M().translate([-r, 0, 0]) @ ph.M().rotate([0, 1, 0], -nod) @ ph.M().translate([r, 0, 0]) @ ph.M().rotate([0, 0, 1], 20) @ ph.M().scale(cls.SC)),
                 king=ph.piece("king", "b", ph.M().translate([.02, -2.0, hop]) @ ph.M().rotate([1, 0, 0], 40 * hop) @ ph.M().rotate([0, 0, 1], 18) @ ph.M().scale(.66)))
        d = dict(env=dict(type="constant", radiance=ph.rgb(.13)), **window(ph, (-6.4, -5.2, 5.4), (0, 0, 1.2), 2.6, 4.0, 19.),
                 strip=ph.lamp((5.8, -1.2, 2.8), (0, 0, 1.4), .22, 2.6, 9.), wash=ph.lamp((-1.0, -2.0, 8.5), (0, cls.WALL, 3.6), 3.0, 1.2, 7.5),
                 wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([40, 40, 1]), bsdf=ph.dif(.86)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([40, 40, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.022), roughness=.17, specular=.5, clearcoat=.5, clearcoat_gloss=.95)))
        yield "", dict(d, **q), q, None, cls.cam(i)


# ---- 2. the king falls on e1; the camera rises and shows the way he came ----------------------------------------------------------------------------------
xy = lambda s: (int(s) % 8 - 3.5, int(s) // 8 - 3.5)
E1, REST = 4, 95.4


class End:
    F0, F1, DEPTH = int(P.f_of(P.C2)), P.NF + 1, 6
    TO = 58.0                                           # azimuth of the fall: over f2 towards f3

    @classmethod
    def th(cls, t):
        if t < 0:
            return max(7.0, REST * math.exp(6.2 * t))
        return REST - 7.0 * abs(math.sin(math.pi * t / .19)) * math.exp(-t / .10) if t < .5 else REST

    @classmethod
    def cam(cls, i):
        t = i / P.FPS - P.t_of(P.CRASH)
        k = .05 * math.exp(-t / .12) * math.sin(t * 55) if t > 0 else 0
        b = P.b_of(i / P.FPS)
        v = clamp((b - P.C2) / (P.B1 - P.C2))
        u = clamp((b - P.WAY + 1.0) / 2.5)
        u = u ** 2.2 / (u ** 2.2 + (1 - u) ** 2.2) if 0 < u < 1 else u
        m = lambda p, q, w: tuple(x + (y - x) * w for x, y in zip(p, q))
        o, a = m((2.6, -10.2, 1.7), (-.70, -12.6, 11.4), u), m((.9, -3.1, 1.95), (-.66, .25, 1.5), u)
        o = m(o, (0, 0, 1.5), .035 * v)
        return dict(o=(o[0], o[1], o[2] + k), t=(a[0], a[1], a[2] + k), fov=FOV + 11.5 * u)

    @classmethod
    def build(cls, ph, i):
        j = json.load(open(BUILD / "game.json"))
        pos, way = {int(k): v for k, v in j["final"].items()}, j["path"]
        t = (i + .5) / P.FPS - P.t_of(P.CRASH)
        names = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
        q = {}
        for c in {*pos.values()}:
            q["g_" + ("w" if c.isupper() else "b") + c.lower()] = dict(type="shapegroup", m=ph.piece(names[c.lower()], "w" if c.isupper() else "b", ph.M(), LITE))
        for s, c in pos.items():
            x, y = xy(s)
            T = ph.M().translate([x, y, 0]) @ ph.M().rotate([0, 0, 1], {"K": 74, "Q": 20}.get(c, 0))
            if s == E1:
                r, a = .42, math.radians(cls.TO)
                ax, ay = math.cos(a), math.sin(a)
                T = ph.M().translate([x + r * ax, y + r * ay, 0]) @ ph.M().rotate([-ay, ax, 0], cls.th(t)) @ ph.M().translate([-r * ax, -r * ay, 0]) @ ph.M().rotate([0, 0, 1], 16)
            q[f"p{s}"] = dict(type="instance", to_world=T, g=dict(type="ref", id="g_" + ("w" if c.isupper() else "b") + c.lower()))
        slab = dict(squares=dict(type="rectangle", to_world=ph.M().scale([4, 4, 1]), bsdf=dict(type="principled", base_color=ph.tex(lambda: cls.checker(way), "checker_way"), roughness=.22, specular=.5, clearcoat=.5, clearcoat_gloss=.93)),
                    slab=ph.box(-4.16, 4.16, -4.16, 4.16, -.40, -.004, dict(type="principled", base_color=ph.rgb(.012), roughness=.25, specular=.5, clearcoat=.5, clearcoat_gloss=.9)))
        d = dict(env=dict(type="constant", radiance=ph.rgb(.16)), **window(ph, (-7.5, -8.0, 7.5), (0, -1.0, 0), 3.0, 4.2, 26.), strip=ph.lamp((7.4, 1.5, 4.0), (0, -2, .6), .3, 3.0, 10.),
                 top=ph.lamp((0, 1.0, 11.), (0, 1.2, 0), 4.0, 3.0, 2.6),
                 wall=dict(type="rectangle", to_world=ph.M().translate([0, 9.0, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([60, 60, 1]), bsdf=ph.dif(.80)),
                 floor=dict(type="rectangle", to_world=ph.M().translate([0, 0, -.40]) @ ph.M().scale([60, 60, 1]), bsdf=ph.dif(.74)))
        yield "", dict(d, **q, **slab), dict(q, **slab), q, cls.cam(i)

    @staticmethod
    def checker(way):
        """a1 dark: the first row of the picture is the first rank; the squares of the king's way are mid grey and get their red in render.py"""
        n = 256
        a = np.zeros((8 * n, 8 * n), np.float32)
        for j in range(8):
            for i in range(8):
                a[j * n:j * n + n, i * n:i * n + n] = .62 if 8 * j + i in way else .035 if (i + j) % 2 == 0 else .76
        return np.clip(a * 255, 0, 255).astype(np.uint8)


def keys(sh):
    """rendered frames; between them optical flow"""
    if sh is Hook:
        h = int(P.f_of(sh.HIT))
        k = [*range(0, h - 10, 4), *range(h - 10, h + 12), *range(h + 12, sh.F1, 4)]
    else:
        h = int(P.f_of(P.CRASH))
        k = [*range(sh.F0, h + 13), *range(h + 13, sh.F1, 2)]
    return sorted({q for q in k if sh.F0 <= q < sh.F1} | {sh.F1 - 1})


SHOTS = dict(Hook=Hook, End=End)
