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


# ---- 1. two kings, leaning on each other over a chess clock ------------------------------------------------------------------------
def dial(h, m, seed=0):
    """clock face"""
    import cv2
    n = 512
    a = np.full((n, n), 232, np.uint8)
    c = n / 2
    for k in range(60):
        t = math.radians(6 * k)
        r0, wd = (188, 13) if k % 5 == 0 else (214, 5)
        cv2.line(a, *[(int(c + r * math.sin(t)), int(c - r * math.cos(t))) for r in (r0, 234)], 20, wd, cv2.LINE_AA)
    for ang, r, wd in ((30 * h + m / 2, 122, 22), (6 * m, 196, 14)):
        t = math.radians(ang)
        cv2.line(a, (int(c - 26 * math.sin(t)), int(c + 26 * math.cos(t))), (int(c + r * math.sin(t)), int(c - r * math.cos(t))), 14, wd, cv2.LINE_AA)
    cv2.circle(a, (int(c), int(c)), 20, 14, -1, cv2.LINE_AA)
    return a


def disc():
    import cv2
    a = np.zeros((512, 512), np.uint8)
    cv2.circle(a, (256, 256), 240, 255, -1, cv2.LINE_AA)
    return a


class Hook:
    F0, F1, DEPTH = 0, int(P.f_of(P.HOOK[1])) + 1, 6
    TH, WALL = 23.0, 2.0

    @classmethod
    def cam(cls, i):
        u = P.b_of(i / P.FPS) / 7
        return dict(o=(.75 - 1.0 * u, -8.75 + .35 * u, 1.05 + .05 * u), t=(.02, 0, 1.72 - .05 * u), fov=FOV)

    @classmethod
    def lean(cls, ph, s):
        """a king tipped by TH degrees towards x = 0 about the edge of its foot; s = -1 stands left"""
        r = .412
        T = ph.M().rotate([0, 1, 0], -s * cls.TH) @ ph.M().rotate([0, 0, 1], 10 * s)
        v = ph.verts("king")[::3] @ np.array(T.matrix)[:3, :3].T
        x = -v[:, 0].max() if s < 0 else -v[:, 0].min()
        return ph.M().translate([x - s * .012, 0, -v[:, 2].min()]) @ T

    @classmethod
    def clock(cls, ph, x, y):
        d = {}
        M = ph.M().translate([x, y, 0])
        dark = dict(type="principled", base_color=ph.rgb(.05), roughness=.35, specular=.5)
        d["ckb"] = dict(type="cube", to_world=M @ ph.M().translate([0, 0, .27]) @ ph.M().scale([.50, .16, .23]), bsdf=dark)
        d["ckf"] = dict(type="cube", to_world=M @ ph.M().translate([0, 0, .025]) @ ph.M().scale([.54, .20, .025]), bsdf=dark)
        for k, (sx, h, m) in enumerate(((-.235, 4, 58), (.235, 4, 41))):
            q = M @ ph.M().translate([sx, -.166, .275]) @ ph.M().rotate([1, 0, 0], 90)
            d[f"ckr{k}"] = dict(type="cylinder", p0=[0, 0, -.02], p1=[0, 0, .03], radius=.205, to_world=q, bsdf=ph.dif(.55))
            d[f"ckd{k}"] = dict(type="rectangle", to_world=q @ ph.M().translate([0, 0, .034]) @ ph.M().scale([.205, .205, 1]),
                                bsdf=dict(type="mask", opacity=ph.tex(disc(), "disc"), nested=dict(type="twosided", bsdf=dict(type="diffuse", reflectance=ph.tex(dial(h, m), f"dial{k}")))))
            d[f"ckp{k}"] = dict(type="cylinder", p0=[0, 0, .49], p1=[0, 0, .57 - .035 * k], radius=.045, to_world=M @ ph.M().translate([sx * 1.1, 0, 0]), bsdf=ph.dif(.6))
        return d

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.17)), **window(ph, (-6.2, -5.4, 3.4), (.0, 0, 1.0), 3.4, 4.6, 12.),
                 top=ph.lamp((.5, -4.0, 9.0), (.0, .2, 0), 3.6, 2.6, 5.0), strip=ph.lamp((4.6, -3.2, 1.6), (.3, 0, .8), .35, 1.7, 7.0),
                 wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([24, 24, 1]), bsdf=ph.dif(.60)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([24, 24, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.012), roughness=.24, specular=.22)),
                 skirt=ph.box(-24, 24, cls.WALL - .035, cls.WALL, 0, .12, ph.dif(.040)))
        k = dict(kw=ph.piece("king", "w", cls.lean(ph, -1)), kb=ph.piece("king", "b", cls.lean(ph, 1)), **cls.clock(ph, 0, .10))
        yield "", dict(d, **k), k, c


# ---- 2. the score: five white pawns against three black ones; one still, moved in the plane ----------------------------------------------
class Score:
    F0, F1, DEPTH, WALL = 0, 1, 6, 2.4
    KX = .80                                            # his king stands behind his three pawns

    @classmethod
    def cam(cls, i):
        return dict(o=(.0, -10.5, 1.75), t=(-.07, 0, 1.78), fov=FOV)

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.15)), **window(ph, (-6.2, -5.4, 3.4), (.0, 0, .8), 3.4, 4.6, 12.),
                 top=ph.lamp((.5, -3.0, 9.0), (.0, .4, 0), 3.6, 2.6, 5.0), strip=ph.lamp((4.6, -3.2, 1.6), (.3, 0, .8), .35, 1.7, 8.0),
                 wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([24, 24, 1]), bsdf=ph.dif(.60)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([24, 24, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.42), roughness=.32, specular=.4)))
        k = dict(king=ph.piece("king", "b", ph.M().translate([cls.KX, .55, 0]) @ ph.M().rotate([0, 0, 1], -8)))
        k["kingw"] = ph.piece("king", "w", ph.M().translate([-.80, .55, 0]) @ ph.M().rotate([0, 0, 1], 8))
        for n, (x, y) in enumerate(((-1.38, -.55), (-.84, -.55), (-.30, -.55), (-1.12, -1.35), (-.50, -1.35))):
            k[f"w{n}"] = ph.piece("pawn", "w", ph.M().translate([x, y, 0]))
        for n, (x, y) in enumerate(((.36, -.55), (.90, -.55), (.62, -1.35))):
            k[f"b{n}"] = ph.piece("pawn", "b", ph.M().translate([x, y, 0]))
        yield "", dict(d, **k), k, c


# ---- 3. the knight steps aside, the white king falls -------------------------------------------------------------------------------------
class Fall:
    F0, F1, DEPTH = int(P.f_of(P.FALL[0])), int(P.f_of(P.FALL[1])) + 1, 6
    WALL = 2.6
    KX, KY, HIT = .93, -.20, 69.0                      # the white king falls to the left at his feet and hits the floor on this beat
    BK = (-.75, .75)                                    # the black king

    @classmethod
    def fall(cls, b):
        """angle of the white king: tips slowly, falls, bounces twice"""
        t = (b - cls.HIT) * P.T
        end = 95.4
        if t < 0:
            return min(end, end * math.exp(4.6 * t)) if t > -1.6 else 0.0
        return end - 7.0 * abs(math.sin(math.pi * t / .22)) * math.exp(-t / .10) if t < .5 else end

    @classmethod
    def knight(cls, b):
        """he starts in front of the king and slides out to the left"""
        e = io((b - 65.9) / 1.9, 2.3)
        return -.62 - 2.6 * e, -1.7 + .15 * e

    @classmethod
    def cam(cls, i):
        b = P.b_of(i / P.FPS)
        w = io((b - 65.6) / 2.9, 2.0)                   # from the knight's face back to the two kings
        v = b - 65
        an = math.radians(-13 + 13 * w + .5 * v)
        D = 4.3 + 6.0 * w - .06 * v
        t = (-.62 + .70 * w, -1.7 * (1 - w), 1.12 + .42 * w)
        return dict(o=(t[0] + D * math.sin(an), t[1] - D * math.cos(an), t[2] + .10 + .42 * w), t=t, fov=FOV)

    @classmethod
    def pieces(cls, ph, th, kn):
        az = 180 + 12.0
        r = .412
        ax, ay = math.cos(math.radians(az)), math.sin(math.radians(az))
        T = ph.M().translate([cls.KX, cls.KY, 0]) @ ph.M().translate([r * ax, r * ay, 0]) @ ph.M().rotate([-ay, ax, 0], th) @ ph.M().translate([-r * ax, -r * ay, 0])
        q = dict(king=ph.piece("king", "b", ph.M().translate([*cls.BK, 0]) @ ph.M().rotate([0, 0, 1], 14)), kw=ph.piece("king", "w", T @ ph.M().rotate([0, 0, 1], -14)))
        if kn:
            q["knight"] = ph.piece("knight", "b", ph.M().translate([*kn, 0]) @ ph.M().rotate([0, 0, 1], KNIGHT_YAW))
        return q

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        b = P.b_of(i / P.FPS)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.12)), **window(ph, (-5.6, -5.0, 3.4), (0, 0, 1.1), 3.0, 4.2, 11.),
                 top=ph.lamp((1.0, -1.0, 8.5), (1.0, 1.2, 0), 3.4, 2.4, 2.7), strip=ph.lamp((4.6, -1.6, 1.8), (0, 0, 1.1), .16, 1.9, 11.),
                 wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([30, 30, 1]), bsdf=ph.dif(.84)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([30, 30, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.50), roughness=.34, specular=.4)))
        q = cls.pieces(ph, cls.fall(b), cls.knight(b))
        yield "", dict(d, **q), q, c


KNIGHT_YAW = 150


# ---- 4. the same two kings, evening: he stands, the other one lies ---------------------------------------------------------------------------
class Last:
    F0, F1, DEPTH = int(P.f_of(P.LAST[0])), int(P.f_of(P.LAST[1])) + 1, 6
    WALL = 1.05

    @classmethod
    def cam(cls, i):
        b = P.b_of(i / P.FPS)
        u = (b - P.LAST[0]) / (P.LAST[1] - P.LAST[0])
        an = math.radians(9 - 12 * u)
        D = 9.6 - .9 * u
        t = (.0, 0, 1.52)
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 1.18), t=t, fov=FOV)

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        base = dict(wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([14, 14, 1]), bsdf=ph.dif(.82)),
                    floor=dict(type="rectangle", to_world=ph.M().scale([14, 14, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.40), roughness=.30, specular=.45)),
                    skirt=ph.box(-14, 14, 1.0, 1.05, 0, .13, ph.dif(.70)))
        T = ph.M().translate([1.12, -.62, .425]) @ ph.M().rotate([0, 0, 1], 14) @ ph.M().rotate([0, 1, 0], -90 - 5.4) @ ph.M().rotate([0, 0, 1], 20)
        v = ph.verts("king")[::5] @ np.array(T.matrix)[:3, :3].T
        T = ph.M().translate([0, 0, -.425 - v[:, 2].min()]) @ T
        q = dict(king=ph.piece("king", "b", ph.M().translate([-.42, .05, 0]) @ ph.M().rotate([0, 0, 1], 16)), kw=ph.piece("king", "w", T))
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
    """frames that are really rendered; between them the pictures are moved along the optical flow"""
    a, b = sh.F0, sh.F1
    if sh is Score:
        return [0]
    if sh is Fall:                                      # every frame while the knight leaves and while the king comes down
        h = int(P.f_of(sh.HIT))
        return sorted({a, a + 4, *range(a + 8, a + 46), *range(a + 46, h - 8, 3), *range(h - 8, h + 9), *range(h + 9, b, 8), b - 1})
    return sorted({*range(a, b, 8), b - 1})


SHOTS = dict(Hook=Hook, Score=Score, Fall=Fall, Last=Last)
