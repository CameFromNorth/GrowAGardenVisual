"""The five 3D pictures: geometry, light and camera path, shared by the renderer (photo.py) and the compositor (render.py).

One unit = one board square.  Floor z = 0, camera on the -y side.  u = 0..1 runs through SHOT seconds of slow camera move.
box: where the words stand (left, top, right, bottom, in the 1920 x 1080 world); wall: depth of the plane they are painted on (None: on the picture)
into: the dark place a dive goes into and comes out of; dark: white or black type.
"""
import math

import numpy as np

import layout as L

BUILD = L.BUILD
LITE = "lite"                                           # the pieces with 60 000 faces
KINDS = ("pawn", "knight", "bishop", "rook", "queen", "king")
FOV = 31.5


def clamp(u):
    return min(1.0, max(0.0, u))


# ---- camera maths ---------------------------------------------------------------------------------------------------------
def frame(c):
    o, t, up = np.array(c["o"], float), np.array(c["t"], float), np.array(c.get("up", (0, 0, 1)), float)
    f = t - o
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    return o, r, np.cross(r, f), f, L.H0 / 2 / math.tan(math.radians(c["fov"] / 2))


def project(c, p):
    """world point -> px of the 1920 x 1080 world"""
    o, r, u, f, k = frame(c)
    v = np.array(p, float) - o
    return L.W0 / 2 + v @ r / (v @ f) * k, L.H0 / 2 - v @ u / (v @ f) * k


def plane(c, y=0.0):
    """homography: (x, z) on the plane y = const -> px of the 1920 x 1080 world"""
    o, r, u, f, k = frame(c)
    cols = []
    for e in (np.array([1., 0, 0]), np.array([0, 0, 1.]), np.array([0, y, 0]) - o):
        cols.append([e @ r * k + e @ f * L.W0 / 2, -(e @ u) * k + e @ f * L.H0 / 2, e @ f])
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


def lacquer(ph, v, rough=.24):
    return dict(type="principled", base_color=ph.rgb(v), roughness=rough, specular=.5)


def checker():
    """a1 dark: the first row of the picture is the first rank"""
    n = 256
    a = np.zeros((8 * n, 8 * n), np.float32)
    for j in range(8):
        for i in range(8):
            a[j * n:j * n + n, i * n:i * n + n] = .030 if (i + j) % 2 == 0 else .76
    return np.clip(a * 255, 0, 255).astype(np.uint8)


def table(ph, e=4.0):
    """the board as an object: lacquered squares in a dark frame"""
    return dict(squares=dict(type="rectangle", to_world=ph.M().scale([e, e, 1]), bsdf=dict(type="principled", base_color=ph.tex(checker, "checker"), roughness=.20, specular=.5, clearcoat=.6, clearcoat_gloss=.93)),
                slab=ph.box(-4.22, 4.22, -4.22, 4.22, -.40, -.004, dict(type="principled", base_color=ph.rgb(.012), roughness=.25, specular=.5, clearcoat=.5, clearcoat_gloss=.9)))


# ---- the boy and the king: a white room -----------------------------------------------------------------------------------------
class boy_king:
    dark, wall, DEPTH = False, 5.2, 6
    box = (96, 150, 900, 760)
    into = lambda c: project(c, (2.5, 1.0, 2.6))

    @staticmethod
    def cam(u):
        return dict(o=(-1.30 + .75 * u, -11.6 + 1.1 * u, .62 + .12 * u), t=(-.55 + .10 * u, 0, 2.30 + .10 * u), fov=FOV)

    @staticmethod
    def build(ph, u):
        q = dict(king=ph.piece("king", "b", ph.M().translate([2.55, 1.0, 0]) @ ph.M().rotate([0, 0, 1], -14) @ ph.M().scale(3.1)),
                 boy=ph.piece("pawn", "w", ph.M().translate([1.62, -2.6, 0]) @ ph.M().scale(1.0)))
        d = dict(env=dict(type="constant", radiance=ph.rgb(.12)), **window(ph, (-7.6, -6.6, 6.2), (1.2, 0, 2.2), 3.4, 4.8, 15.),
                 top=ph.lamp((1.4, -2.6, 13.), (1.4, .8, 0), 4.4, 3.2, 1.6), strip=ph.lamp((8.4, -2.4, 3.6), (2.4, 0, 2.6), .25, 3.4, 12.),
                 wash=ph.lamp((-3.4, .6, 11.), (-2.6, 5.2, 3.4), 3.6, 1.4, 6.5),
                 wall=dict(type="rectangle", to_world=ph.M().translate([0, 5.2, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([60, 60, 1]), bsdf=ph.dif(.80)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([60, 60, 1]), bsdf=lacquer(ph, .50)))
        return dict(d, **q), q


# ---- a king alone in a dark room, a door ajar ----------------------------------------------------------------------------------------
class lone_king:
    dark, wall, DEPTH = True, 5.0, 7
    box = (96, 140, 1010, 700)
    into = lambda c: project(c, (.1, 5.0, 1.6))

    @staticmethod
    def cam(u):
        return dict(o=(-1.10 + .80 * u, -13.6 + 1.7 * u, 1.55), t=(-.70 + .15 * u, 0, 2.02), fov=FOV)

    @staticmethod
    def build(ph, u):
        x0, x1, h, y = 3.35, 4.65, 5.0, 5.0             # the gap
        w = ph.dif(.050)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.014)),
                 left=ph.box(-60, x0, y, y + .25, 0, 40, w), right=ph.box(x1, 60, y, y + .25, 0, 40, w), over=ph.box(x0, x1, y, y + .25, h, 40, w),
                 floor=dict(type="rectangle", to_world=ph.M().scale([60, 60, 1]), bsdf=lacquer(ph, .30, .30)),
                 beyond=dict(type="rectangle", to_world=ph.M().translate([3.6, y + 7, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([12, 14, 1]), bsdf=ph.dif(.9)),
                 bulb=ph.lamp((4.2, y + 3.0, 9.0), (4.2, y + 6.8, 2.5), 2.0, 1.0, 22.),
                 sun=ph.lamp((7.3, y + 6.4, 6.6), (1.15, -.5, .5), .5, .5, 1700.),               # through the gap to the floor in front of him
                 front=ph.lamp((-5.6, -5.4, 5.0), (1.3, 0, 1.2), 1.0, 1.5, 26.))
        # the door itself, open towards us
        d["door"] = dict(type="cube", to_world=ph.M().translate([x1, y - .03, 0]) @ ph.M().rotate([0, 0, 1], -38) @ ph.M().translate([.62, 0, h / 2]) @ ph.M().scale([.62, .05, h / 2]), bsdf=ph.dif(.10))
        q = dict(king=ph.piece("king", "w", ph.M().translate([1.05, -.4, 0]) @ ph.M().rotate([0, 0, 1], -14) @ ph.M().scale(1.85)))
        return dict(d, **q), q


# ---- the queen, very close ------------------------------------------------------------------------------------------------------------
class queen:
    dark, wall, DEPTH = True, None, 6
    box = (104, 170, 960, 910)
    into = lambda c: project(c, (0, 0, .75))

    @staticmethod
    def cam(u):
        a = math.radians(-15 + 22 * u)
        D = 3.95 - .40 * u
        r = np.array([math.cos(a), math.sin(a)])        # she stands right of the middle: look past her to the left
        o = np.array([D * math.sin(a), -D * math.cos(a)])
        s = -.80
        return dict(o=(*(o + s * r), .92), t=(*(s * r), .92), fov=FOV)

    @staticmethod
    def build(ph, u):
        q = dict(queen=ph.piece("queen", "b", ph.M().rotate([0, 0, 1], 20)))
        d = dict(env=dict(type="constant", radiance=ph.rgb(.012)), a=ph.lamp((-8.0, 2.6, 3.6), (0, 0, 1), 1.0, 4.4, 42.), b=ph.lamp((8.4, 2.4, 3.2), (0, 0, 1), .9, 4.4, 40.),
                 top=ph.lamp((.2, -.6, 5.2), (0, 0, .8), .8, .8, 11.), front=ph.lamp((-3.2, -4.6, 3.2), (0, 0, 1.1), .5, 1.6, 10.),
                 floor=dict(type="rectangle", to_world=ph.M().scale([40, 40, 1]), bsdf=lacquer(ph, .02, .22)))
        return dict(d, **q), q


# ---- a game nobody plays ---------------------------------------------------------------------------------------------------------------
class set_board:
    dark, wall, DEPTH = True, None, 5
    box = (104, 80, 1130, 430)
    into = lambda c: project(c, (.5, 3.5, .4))

    @staticmethod
    def cam(u):
        a = math.radians(-33 + 15 * u)
        D = 14.6 - 1.3 * u
        return dict(o=(D * math.sin(a), -D * math.cos(a), 3.9 - .25 * u), t=(.1, 0, 1.35), fov=FOV)

    @staticmethod
    def build(ph, u):
        q = {}
        names = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
        for c in "wb":
            for k in names:
                q[f"g_{c}{k}"] = dict(type="shapegroup", m=ph.piece(names[k], c, ph.M(), LITE))
        for f, k in enumerate("rnbqkbnr"):
            for c, r0, r1, turn in (("w", 0, 1, -52), ("b", 7, 6, 60)):
                for r, kk in ((r0, k), (r1, "p")):
                    q[f"p{c}{r}{f}"] = dict(type="instance", to_world=ph.M().translate([f - 3.5, r - 3.5, 0]) @ ph.M().rotate([0, 0, 1], turn if kk == "n" else 0), g=dict(type="ref", id=f"g_{c}{kk}"))
        o = (0, 0, .6)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.014)), key=ph.lamp((-10.5, 3.5, 9.5), o, 1.4, 1.6, 78.), rim=ph.lamp((7.0, 6.4, 11.0), o, 1.6, 1.2, 95.),
                 front=ph.lamp((3.0, -11.5, 5.0), o, 1.2, 1.2, 13.), floor=dict(type="rectangle", to_world=ph.M().translate([0, 0, -.42]) @ ph.M().scale([60, 60, 1]), bsdf=lacquer(ph, .030, .30)), **table(ph))
        return dict(d, **q), q


# ---- the sixty-four squares, nothing on them -------------------------------------------------------------------------------------------
class sixty_four:
    dark, wall, DEPTH = True, None, 5
    box = (104, 150, 800, 930)
    into = lambda c: project(c, (.5, .5, 0))

    @staticmethod
    def cam(u):
        a = math.radians(-9 + 11 * u)                   # turns slowly and comes to rest almost straight
        D = 18.6 - 1.7 * u
        up = np.array([math.sin(a), math.cos(a), 0])
        r = np.array([math.cos(a), -math.sin(a), 0])
        m = -3.35 * r                                   # the board on the right, where it always is
        return dict(o=(m[0], m[1], D), t=(m[0], m[1], 0), up=up.tolist(), fov=FOV)

    @staticmethod
    def build(ph, u):
        q = {}
        fl = dict(type="rectangle", to_world=ph.M().translate([0, 0, -.42]) @ ph.M().scale([60, 60, 1]), bsdf=ph.dif(.045))
        x = -11.5 + 3.0 * u                             # low light through a window, wandering across the squares
        d = dict(env=dict(type="constant", radiance=ph.rgb(.05)), sun=ph.lamp((x * 2.1, 9.0, 10.5), (0, 0, 0), .42, .42, 5200.),
                 soft=ph.lamp((7.5, -6.0, 9.0), (0, 0, 0), 2.0, 2.0, 5.5), floor=fl, **table(ph))
        o, t = np.array([x * 2.1, 9.0, 10.5]), np.zeros(3)
        f = (t - o) / np.linalg.norm(t - o)
        rr = np.cross(f, [0, 0, 1.])
        rr /= np.linalg.norm(rr)
        uu = np.cross(rr, f)
        m = o + f * (np.linalg.norm(o) * .52)
        T = ph.M(np.array([[rr[0], f[0], uu[0], m[0]], [rr[1], f[1], uu[1], m[1]], [rr[2], f[2], uu[2], m[2]], [0, 0, 0, 1.0]]))
        W2, H2, B = 2.15, 1.75, .10
        for k, (x0, x1, z0, z1) in enumerate([(-9, -W2, -9, 9), (W2, 9, -9, 9), (-W2, W2, H2, 9), (-W2, W2, -9, -H2), (-B, B, -H2, H2), (-W2, W2, -B, B)]):
            d[f"fr{k}"] = dict(type="cube", to_world=T @ ph.M().translate([(x0 + x1) / 2, 0, (z0 + z1) / 2]) @ ph.M().scale([(x1 - x0) / 2, .01, (z1 - z0) / 2]), bsdf=ph.dif(.0))
        return d, q


SHOTS = dict(boy_king=boy_king, lone_king=lone_king, queen=queen, set_board=set_board, sixty_four=sixty_four)
NFR = int(L.SHOT * L.FPS)


def keys():
    return sorted({*range(0, NFR, L.STEP), NFR - 1})
