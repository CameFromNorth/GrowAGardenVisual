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


# ---- 1. the king under the blackboard -----------------------------------------------------------------------------------------
class Hook:
    F0, F1, DEPTH = 0, int(P.f_of(P.HOOK[1])) + 1, 6
    TRAY, BY = 3.08, -.07                               # lower edge and front of the blackboard
    LEFT = -1.72
    DIA = (-.28, 3.93, 0.98)                            # chalk diagram: centre x, z, size
    POSE = (57, 28, .74, 12)                            # tilt, azimuth, x, turn

    @classmethod
    def cam(cls, i):
        b = P.b_of(i / P.FPS)
        u = (b - 88) / 8
        slow = dict(o=(.62 - .85 * u, -9.75 + .62 * u, 1.62 + .05 * u), t=(.05 - .02 * u, 0, 1.93 - .02 * u))
        k = P.H / 2 / math.tan(math.radians(FOV / 2))
        x, z, s = cls.DIA
        n = 8 * P.SQ                                    # the last frame of the dive shows the diagram exactly where the board will be
        D = k * s / n
        ex, ez = x + (P.W / 2 - (P.BX + n / 2)) * s / n, z + (P.BY + n / 2 - P.H / 2) * s / n
        end = dict(o=(ex, cls.BY - D, ez), t=(ex, 0, ez))
        e = io((b - 94.9) / 1.55, 2.8)
        return dict(o=mix(slow["o"], end["o"], e), t=mix(slow["t"], end["t"], e), fov=FOV)

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        T, L = cls.TRAY, cls.LEFT
        d = dict(env=dict(type="constant", radiance=ph.rgb(.17)),
                 **window(ph, (-6.2, -5.4, 3.4), (.3, 0, 1.2), 3.4, 4.6, 17.),
                 top=ph.lamp((.5, -4.6, 9.0), (.2, -1.0, 0), 3.6, 2.6, 5.2),
                 strip=ph.lamp((4.6, -4.2, 1.6), (.3, 0, .8), .35, 1.7, 5.0),
                 wall=dict(type="rectangle", to_world=ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([14, 14, 1]), bsdf=ph.dif(.84)),
                 floor=dict(type="rectangle", to_world=ph.M().translate([0, -10, 0]) @ ph.M().scale([14, 10, 1]),
                            bsdf=dict(type="principled", base_color=ph.rgb(.012), roughness=.24, specular=.22)),
                 skirt=ph.box(-14, 14, -.035, 0, 0, .12, ph.dif(.040)),
                 board=ph.box(L, 7, cls.BY, 0, T, 7.0, ph.dif(.042)),
                 rail=ph.box(L - .08, 7, -.10, 0, T - .075, T, ph.dif(.62)),
                 tray=ph.box(L - .08, 7, -.24, -.07, T - .085, T - .055, ph.dif(.62)),
                 railv=ph.box(L - .08, L, -.10, 0, T - .075, 7.0, ph.dif(.62)),
                 chalk1=dict(type="cylinder", p0=[-.92, -.18, T - .030], p1=[-.66, -.165, T - .030], radius=.025, bsdf=ph.dif(.85)),
                 chalk2=dict(type="cylinder", p0=[-.52, -.15, T - .030], p1=[-.40, -.19, T - .030], radius=.025, bsdf=ph.dif(.85)),
                 duster=ph.box(1.00, 1.36, -.21, -.09, T - .055, T + .05, ph.dif(.10)))
        k = dict(king=ph.piece("king", "b", lean_T(ph, "king", *cls.POSE)))
        yield "", dict(d, **k), k, c


# ---- 2. the queen in front of the white house ---------------------------------------------------------------------------------
def prism(ph, x0, x1, y0, y1, z0, z1, b):
    """a gable: triangle x0..x1, peak z1, from y0 to y1"""
    f = BUILD / "tex/gable.ply"
    f.parent.mkdir(exist_ok=True)
    m = (x0 + x1) / 2
    v = [(x0, y0, z0), (x1, y0, z0), (m, y0, z1), (x0, y1, z0), (x1, y1, z0), (m, y1, z1)]
    t = [(0, 1, 2), (4, 3, 5), (0, 2, 5), (0, 5, 3), (1, 4, 5), (1, 5, 2), (0, 3, 4), (0, 4, 1)]
    f.write_text("ply\nformat ascii 1.0\nelement vertex 6\nproperty float x\nproperty float y\nproperty float z\nelement face 8\nproperty list uchar int vertex_indices\nend_header\n" +
                 "".join("%g %g %g\n" % q for q in v) + "".join("3 %d %d %d\n" % q for q in t))
    return dict(type="ply", filename=str(f), face_normals=True, bsdf=b)


class Mother:
    F0, F1, DEPTH = int(P.f_of(P.MOTHER[0])), int(P.f_of(P.MOTHER[1])) + 1, 5
    QX, QY = -.62, -15.2                                # where she stands

    @classmethod
    def cam(cls, i):
        b = P.b_of(i / P.FPS)
        u = (b - P.MOTHER[0]) / (P.MOTHER[1] - P.MOTHER[0])
        return dict(o=(.85 - .95 * u, -28.2 + 1.7 * u, 1.22 + .10 * u), t=(.02, 0, 3.72 - .10 * u), fov=FOV)

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        st, wl = ph.dif(.72), ph.dif(.62)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.80)),
                 sun=ph.lamp((-34, 30, 33), (-2, -12, 1), 1.7, 1.7, 520.),
                 floor=dict(type="rectangle", to_world=ph.M().scale([90, 90, 1]), bsdf=ph.dif(.60)),
                 back=ph.box(-4.4, 4.4, .55, .9, 0, 4.6, wl))
        for k in range(4):                              # steps
            d[f"st{k}"] = ph.box(-4.55 - .22 * (3 - k), 4.55 + .22 * (3 - k), -1.5 - .24 * (3 - k), .9, .11 * k, .11 * (k + 1), st)
        for k in range(6):                              # columns
            x = -3.75 + 1.5 * k
            d[f"c{k}"] = dict(type="cylinder", p0=[x, -.95, .50], p1=[x, -.95, 4.12], radius=.27, bsdf=st)
            d[f"cb{k}"] = ph.box(x - .36, x + .36, -1.31, -.59, .44, .56, st)
            d[f"cc{k}"] = ph.box(x - .38, x + .38, -1.33, -.57, 4.10, 4.24, st)
            if k < 5:                                   # door and windows between them
                m = x + .75
                g = ph.dif(.10)
                d[f"w{k}"] = ph.box(m - .23, m + .23, .52, .60, .44 if k == 2 else 1.05, 2.25, g)
                d[f"v{k}"] = ph.box(m - .23, m + .23, .52, .60, 2.85, 3.70, g)
        d.update(ent=ph.box(-4.45, 4.45, -1.42, .9, 4.24, 4.86, st), cor=ph.box(-4.65, 4.65, -1.62, .95, 4.86, 5.00, st),
                 gable=prism(ph, -4.65, 4.65, -1.58, .9, 5.0, 6.35, st))
        for k in range(9):                              # a line of white pawns guards it
            d[f"g{k}"] = ph.piece("pawn", "w", ph.M().translate([-4.0 + 1.0 * k, -4.6, 0]))
        ink = dict(type="principled", base_color=ph.rgb(.006), roughness=.26, specular=.22, clearcoat=.45, clearcoat_gloss=.9)      # the open sky would turn the lacquer grey
        q = dict(queen=dict(ph.piece("queen", "b", ph.M().translate([cls.QX, cls.QY, 0])), bsdf=ink))
        x, y, h, w, sh = cls.QX + .74, cls.QY + .05, 2.62, .58, .40
        T = ph.M().translate([x, y, 0]) @ ph.M().rotate([0, 1, 0], 7)
        sign = ph.tex(cls.sign, "sign")
        q["pole"] = dict(type="cylinder", p0=[0, 0, 0], p1=[0, 0, h], radius=.022, to_world=T, bsdf=ph.dif(.10))
        q["foot"] = dict(type="cube", to_world=T @ ph.M().scale([.16, .16, .03]), bsdf=ph.dif(.05))
        q["sign"] = dict(type="cube", to_world=T @ ph.M().translate([0, -.03, h - .22]) @ ph.M().scale([w, .018, sh]), bsdf=ph.dif(.05))
        q["face"] = dict(type="rectangle", to_world=T @ ph.M().translate([0, -.052, h - .22]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([w - .03, sh - .03, 1]),
                         bsdf=dict(type="diffuse", reflectance=sign))
        yield "", dict(d, **q), q, c

    @staticmethod
    def sign():
        """a chessboard to carry"""
        a = np.full((200, 300), 225, np.uint8)
        for j in range(4):
            for i in range(6):
                if (i + j) % 2:
                    a[j * 50:j * 50 + 50, i * 50:i * 50 + 50] = 12
        return a


# ---- 3. a queen for the king ----------------------------------------------------------------------------------------------------
class Queen:
    F0, F1, DEPTH = int(P.f_of(P.QUEEN[0])), int(P.f_of(P.QUEEN[1])) + 1, 6
    WALL = 2.6                                          # the type stands on this plane
    KX, KY, HIT = 1.72, -.30, 173.9                     # the white king falls at her feet and hits the floor on this beat

    @classmethod
    def fall(cls, b):
        """angle of the white king: tips slowly, falls, bounces twice"""
        t = (b - cls.HIT) * P.T
        end = 95.4
        if t < 0:
            return min(end, end * math.exp(4.6 * t)) if t > -1.6 else 0.0
        return end - 7.0 * abs(math.sin(math.pi * t / .22)) * math.exp(-t / .10) if t < .5 else end

    @classmethod
    def cam(cls, i):
        b = P.b_of(i / P.FPS)
        v = max(0.0, b - 175.6)                          # from here on the turn runs out and the camera creeps closer
        w = io((b - 171.75) / 2.0, 2.2)                  # from her face back to the two of them
        an = math.radians(-20 + 3.776 * (min(b, 175.6) - P.QUEEN[0] + 1.3 * (1 - math.exp(-v / 1.3))))
        D = 4.55 - .55 * clamp((b - 169.2) / 3.0) + 7.9 * w - .034 * v * v
        t = (.0 + .70 * w, .10 * w, 1.46 - .20 * w)
        return dict(o=(t[0] + D * math.sin(an), t[1] - D * math.cos(an), t[2] + .34 + .25 * w), t=t, fov=FOV)

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        b = P.b_of(i / P.FPS)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.12)), **window(ph, (-5.6, -5.0, 3.4), (0, 0, 1.1), 3.0, 4.2, 11.),
                 top=ph.lamp((1.0, -1.0, 8.5), (1.0, 1.2, 0), 3.4, 2.4, 2.7), strip=ph.lamp((4.6, -1.6, 1.8), (0, 0, 1.1), .16, 1.9, 11.),
                 wall=dict(type="rectangle", to_world=ph.M().translate([0, cls.WALL, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([30, 30, 1]), bsdf=ph.dif(.84)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([30, 30, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.50), roughness=.34, specular=.4)))
        th = cls.fall(b)
        az = 180 + 21.0                                 # falls to the left, a little towards us
        r = .412
        ax, ay = math.cos(math.radians(az)), math.sin(math.radians(az))
        T = ph.M().translate([cls.KX, cls.KY, 0]) @ ph.M().translate([r * ax, r * ay, 0]) @ ph.M().rotate([-ay, ax, 0], th) @ ph.M().translate([-r * ax, -r * ay, 0])
        q = dict(queen=ph.piece("queen", "b", ph.M().rotate([0, 0, 1], 20)), king=ph.piece("king", "w", T @ ph.M().rotate([0, 0, 1], -14)))
        yield "", dict(d, **q), q, c


# ---- 4. the pawn and the queen, evening ------------------------------------------------------------------------------------------
class Last:
    F0, F1, DEPTH = int(P.f_of(P.LAST[0])), int(P.f_of(P.LAST[1])) + 1, 6
    PX, TILT = .765, 30.0

    @classmethod
    def cam(cls, i):
        b = P.b_of(i / P.FPS)
        u = (b - P.LAST[0]) / (P.LAST[1] - P.LAST[0])
        an = math.radians(9 - 13 * u)
        D = 10.6 - 1.1 * u
        t = (.12, 0, 1.62)
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 1.18), t=t, fov=FOV)

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        base = dict(wall=dict(type="rectangle", to_world=ph.M().translate([0, 1.05, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([14, 14, 1]), bsdf=ph.dif(.82)),
                    floor=dict(type="rectangle", to_world=ph.M().scale([14, 14, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.40), roughness=.30, specular=.45)),
                    skirt=ph.box(-14, 14, 1.0, 1.05, 0, .13, ph.dif(.70)))
        r = .333
        T = ph.M().translate([cls.PX - r, -.10, 0]) @ ph.M().rotate([0, 1, 0], -cls.TILT) @ ph.M().translate([r, 0, 0])
        q = dict(queen=ph.piece("queen", "b", ph.M().rotate([0, 0, 1], 20)), pawn=ph.piece("pawn", "b", T))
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
    """frames that are really rendered: all of them, except where the camera hardly moves (the rest is interpolated)"""
    a = int(P.f_of(175.6)) if sh is Queen else sh.F1 if sh is not Last else sh.F0
    return sorted({*range(sh.F0, a), *range(a, sh.F1, 4 if sh is Last else 3), sh.F1 - 1})


SHOTS = dict(Hook=Hook, Mother=Mother, Queen=Queen, Last=Last)
