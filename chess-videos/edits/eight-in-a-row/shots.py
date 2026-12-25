"""The three photographs in 3D: geometry, light and camera path, shared by the renderer (photo.py) and the compositor (render.py).

One unit = one board square, floor z = 0, the camera looks towards +y.  Every shot is rendered twice: white lamps, and the blue lamps round the rook alone."""
import math

import numpy as np

import plan as P

BUILD = P.BUILD
MEN = ("pawn", "bishop", "pawn", "pawn", "knight", "pawn", "pawn", "pawn")
clamp = lambda u: min(1.0, max(0.0, u))
ease = lambda u: u * u * (3 - 2 * u)


def mix(a, b, u):
    return tuple(x + (y - x) * u for x, y in zip(a, b))


def frame(c):
    o, t = np.array(c["o"], float), np.array(c["t"], float)
    f = t - o
    f /= np.linalg.norm(f)
    r = np.cross(f, (0, 0, 1.0))
    r /= np.linalg.norm(r)
    return o, r, np.cross(r, f), f, P.H / 2 / math.tan(math.radians(c["fov"] / 2))


def project(c, p):
    """-> screen x, y, pixels per unit there"""
    o, r, u, f, k = frame(c)
    v = np.array(p, float) - o
    return P.W / 2 + v @ r / (v @ f) * k, P.H / 2 - v @ u / (v @ f) * k, k / (v @ f)


def floor(ph):
    """a polished board of marble in the dark, 16 x 16 squares"""
    return dict(board=dict(type="rectangle", to_world=ph.M().scale([8, 8, 1]), bsdf=dict(type="principled", base_color=ph.tex(None, "marble"), roughness=.22, specular=.5)))


def lying(ph, k, x, y, yaw):
    """a man on his side: foot and head touch the floor"""
    v = ph.verts(k)[::7].astype(float)
    top = v[:, 2].max()
    lo = v[:, 2] < .4 * top
    best = None
    for d in np.linspace(60, 100, 81):
        z = -v[:, 0] * math.sin(math.radians(d)) + v[:, 2] * math.cos(math.radians(d))
        g = abs(z[lo].min() - z[~lo].min())
        if best is None or g < best[0]:
            best = (g, d, z.min())
    return ph.M().translate([x, y, -best[2]]) @ ph.M().rotate([0, 0, 1], yaw) @ ph.M().rotate([0, 1, 0], best[1])


def blue(ph, x, y, k=1.0):
    """the light of the rook: points of light low round him (points are never seen themselves)"""
    d = {}
    for i in range(6):
        a = i * math.pi / 3 + .3
        d[f"ring{i}"] = dict(type="point", position=[x + .74 * math.cos(a), y + .74 * math.sin(a), .30], intensity=ph.rgb(.030 * k))
    for i, s in enumerate((-1, 1)):
        d[f"back{i}"] = dict(type="point", position=[x + s * .85, y + .60, 1.0], intensity=ph.rgb(.16 * k))
    return d


class Shot:
    DEPTH = 5

    @classmethod
    def u(cls, i):
        return clamp((P.b_of(i / P.FPS) - cls.SPAN[0]) / (cls.SPAN[1] - cls.SPAN[0]))

    @classmethod
    def F(cls):
        return int(math.ceil(P.f_of(cls.SPAN[0]) - 1e-6)), min(P.NF, int(math.ceil(P.f_of(cls.SPAN[1]) - 1e-6)))

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        things, hero = cls.stage(ph)
        h = dict(hero=ph.piece("rook", "w", ph.M().translate([*hero, 0]) @ ph.M().rotate([0, 0, 1], 12)))
        base = dict(floor(ph), **things, **h)
        yield "", dict(base, **cls.white(ph)), h, c
        yield "e", dict(base, **blue(ph, *hero, cls.BLUE)), None, c


class Hook(Shot):
    """the rook before the king in his corner"""
    SPAN, STEP, BLUE = P.HOOK, 2, 1.0
    HERO, KING = (-.62, -2.2), (1.62, 4.6)

    @classmethod
    def cam(cls, i):
        u = ease(cls.u(i)) * .4 + cls.u(i) * .6
        o = mix((-1.55, -6.9, 1.42), (-1.15, -6.0, 1.30), u)
        return dict(o=o, t=(.36, 1.5, o[2] - .46), fov=31.5)

    @classmethod
    def stage(cls, ph):
        return dict(king=ph.piece("king", "b", ph.M().translate([*cls.KING, 0]) @ ph.M().rotate([0, 0, 1], -14))), cls.HERO

    @classmethod
    def white(cls, ph):
        x, y = cls.HERO
        q = (*cls.KING, 1.1)
        return dict(env=dict(type="constant", radiance=ph.rgb(.006)), key=ph.lamp((-4.8, -5.0, 4.6), (x, y, .8), .9, .9, 14), rim=ph.lamp((2.6, -.6, 2.6), (x, y, .9), .25, .9, 11),
                    k1=ph.lamp((6.4, 5.6, 2.6), q, .45, 1.8, 60), k2=ph.lamp((-3.4, 6.6, 2.6), q, .45, 1.8, 70), kf=ph.lamp((-.2, 2.4, 6.4), q, .7, .7, 34))


class Row(Shot):
    """a glide along the eight"""
    SPAN, STEP, BLUE = P.ROW, 1, 1.0
    HERO = (6.2, .55)

    @classmethod
    def cam(cls, i):
        u = cls.u(i)
        u = .75 * u + .25 * ease(u)
        x = -6.45 + 3.7 * u
        return dict(o=(x, -1.95 + .12 * u, 1.10), t=(x + 6, -.12, 1.04), fov=50)

    @classmethod
    def stage(cls, ph):
        return {f"m{k}": ph.piece(m, "b", ph.M().translate([k - 3.5, 0, 0]) @ ph.M().rotate([0, 0, 1], -34)) for k, m in enumerate(MEN)}, cls.HERO

    @classmethod
    def white(cls, ph):
        d = dict(env=dict(type="constant", radiance=ph.rgb(.006)))
        for k in range(5):
            x = -4 + 2 * k
            d[f"b{k}"] = ph.lamp((x, 4.6, 8.6), (x - .2, 0, .8), 1.2, 1.4, 17)
            d[f"f{k}"] = ph.lamp((x - 1.2, -2.6, 3.0), (x, 0, .7), .35, .35, 10)
        d["side"] = ph.lamp((-3, 7.5, 2.4), (0, 0, .7), 2.6, 1.0, 9)
        d["h"] = ph.lamp((5.2, -3.4, 3.4), (*cls.HERO, .7), .6, .6, 16)
        return d


class End(Shot):
    """they lie in a row, he stands"""
    SPAN, STEP, BLUE = P.END, 4, 1.35
    HERO = (-4.50, -2.06)
    GAP = 1.15
    YAW = (-128, -146, -134, -150, -138, -126, -145, -133)                            # heads towards us: nobody hides another

    @classmethod
    def cam(cls, i):
        u = 1 - (1 - cls.u(i)) ** 1.8
        o = mix((-7.45, -4.15, 2.65), (-8.24, -4.78, 3.30), u)
        return dict(o=o, t=mix((-1.75, .18, .34), (-1.94, .15, .42), u), fov=56.5)

    @classmethod
    def stage(cls, ph):
        return {f"m{k}": ph.piece(m, "b", lying(ph, m, (k - 3.5) * cls.GAP, .55 + .05 * (-1) ** k, cls.YAW[k])) for k, m in enumerate(MEN)}, cls.HERO

    @classmethod
    def white(cls, ph):
        x, y = cls.HERO
        d = dict(env=dict(type="constant", radiance=ph.rgb(.007)))
        for k in range(4):                              # high over the row, out of the picture
            d[f"b{k}"] = ph.lamp((-3.9 + 2.6 * k, 1.6, 7.5), (-3.9 + 2.6 * k, .2, .2), .9, .9, 9)
        d["left"] = ph.lamp((-8.5, 5.5, 2.2), (-1, 0, .3), 1.6, 1.0, 15)
        d["right"] = ph.lamp((8.0, -3.0, 2.4), (1, 0, .3), 1.6, 1.0, 13)
        d["key"] = ph.lamp((-8.0, .6, 5.6), (x, y, .6), .9, .9, 9.5)
        d["rim"] = ph.lamp((.6, -5.4, 3.2), (x, y, .8), .4, .9, 9)
        return d


# ---- the mate: the real position on a real board, h8 at (0, 0), the seventh rank at y = -1 -------------------------------------------------------------
IMPACT = int(math.ceil(P.f_of(148) - 1e-6))             # first picture with the rook on h8
FELL = int(round(P.f_of(152.45)))                       # the king's head hits the stone


class Mate(Shot):
    STEP, BLUE, HERO = 1, 1.5, (0.0, 0.0)

    @staticmethod
    def height(i):
        """the rook comes down like a hammer"""
        d = IMPACT - i
        return .088 * d * d if d > 0 else 0.0

    @staticmethod
    def king(i):
        """(hop, tilt in degrees towards White)"""
        d = i - IMPACT
        hop = max(0.0, .085 * math.sin(math.pi * d / 5)) if 0 < d < 5 else max(0.0, .022 * math.sin(math.pi * (d - 5) / 3)) if 5 <= d < 8 else 0.0
        a = 3.4 * math.sin(d * .80) * math.exp(-d / 6.0) if d > 0 else 0.0
        f0 = int(P.f_of(P.TOPPLE[0]))
        if i >= f0 - 2:
            u = clamp((i - f0 + 2) / (FELL - f0 + 2))
            a = 94 * (.06 * u + .94 * u ** 3.4)
            if i > FELL:
                q = i - FELL
                a = 94 - max(0.0, 7.0 * math.sin(math.pi * q / 6)) * (q < 6) - max(0.0, 2.0 * math.sin(math.pi * (q - 6) / 4)) * (6 <= q < 10)
        return hop, a

    @classmethod
    def build(cls, ph, i):
        import json
        c, d = cls.cam(i), {}
        kinds = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
        rows = json.load(open(P.HERE / "moves.json"))[62]["fen"].split()[0].split("/")
        men = []
        for r, row in enumerate(rows):
            f = 0
            for q in row:
                if q.isdigit():
                    f += int(q)
                else:
                    men.append((f - 7.0, -float(r), kinds[q.lower()], "w" if q.isupper() else "b"))
                    f += 1
        for j, (x, y, k, col) in enumerate(men):
            if (x, y) == (0.0, 0.0):
                hero = dict(hero=ph.piece(k, "w", ph.M().translate([x, y, cls.height(i)]) @ ph.M().rotate([0, 0, 1], 12)))
                continue
            T = ph.M().translate([x, y, 0])
            if k == "king" and col == "b":
                hop, a = cls.king(i)
                v = ph.verts(k)
                r = np.hypot(v[:, 0], v[:, 1]).max()
                T = ph.M().translate([x, y - r, hop]) @ ph.M().rotate([1, 0, 0], a) @ ph.M().translate([0, r, 0])
                m = np.array(T.matrix)
                T = ph.M().translate([0, 0, -min(0.0, (v[::9] @ m[:3, :3].T + m[:3, 3])[:, 2].min())]) @ T
            if k == "knight":
                T = T @ ph.M().rotate([0, 0, 1], 25 if col == "w" else 205)
            d[f"p{j}"] = ph.piece(k, col, T)
        top = dict(type="rectangle", to_world=ph.M().translate([-3.5, -3.5, 0]) @ ph.M().scale([4, 4, 1]), bsdf=dict(type="principled", base_color=ph.tex(None, "board8"), roughness=.20, specular=.55))
        rim = dict(type="principled", base_color=ph.rgb(.02), roughness=.25, specular=.5)
        base = dict(d, **hero, top=top, slab=ph.box(-7.62, .62, -7.62, .62, -.42, -.004, rim))
        yield "", dict(base, **cls.white(ph)), hero, c
        bl = {f"r{j}": dict(type="point", position=[1.0 * math.cos(t), 1.0 * math.sin(t), .35 + cls.height(i)], intensity=ph.rgb(.10 * cls.BLUE)) for j, t in enumerate((-.3, -1.3, -2.4, 2.6, 1.4))}
        yield "e", dict(base, **bl), dict(d, **hero), c


class Slam(Mate):
    """the king alone, a shadow grows, the rook"""
    SPAN = P.SLAM

    @classmethod
    def cam(cls, i):
        d = max(0, i - IMPACT)
        u = 1 - math.exp(-d / 9)
        o = mix((3.35, -2.95, .62), (3.05, -3.10, .82), u)
        s = .075 * math.exp(-d / 2.6) * (i >= IMPACT)
        return dict(o=(o[0], o[1], o[2] + s * math.cos(d * 2.5)), t=(-.62, .05, .82 + .9 * s * math.cos(d * 2.5 + .6)), fov=46)

    @classmethod
    def white(cls, ph):
        return dict(env=dict(type="constant", radiance=ph.rgb(.005)), top=ph.lamp((.9, .5, 7.4), (-.3, 0, 0), .55, .55, 62), key=ph.lamp((6.2, .9, 3.4), (-.6, 0, .8), .9, 1.1, 22),
                    left=ph.lamp((-3.2, -6.4, 4.4), (-1, 0, .9), .8, 1.2, 17), back=ph.lamp((-6.5, 5.2, 2.6), (-1.5, 0, .9), 1.0, 1.6, 30))


class Topple(Mate):
    """the king falls, the rook stands"""
    SPAN = P.TOPPLE

    @classmethod
    def cam(cls, i):
        u = ease(cls.u(i))
        d = i - FELL
        s = .030 * math.exp(-d / 2.4) * math.cos(d * 2.4) if d >= 0 else 0.0
        return dict(o=mix((2.75, -4.70, 1.55), (2.45, -4.35, 1.40), u), t=(-.50, -.35, .72 + s), fov=46)

    @classmethod
    def white(cls, ph):
        return Slam.white(ph)


def keys(sh):
    a, b = sh.F()
    return sorted({*range(a, b, sh.STEP), b - 1})
