"""The five 3D pictures of this film (boy_king comes from edits/fischer-story): geometry, light and camera path, shared by the renderer (photo.py) and the compositor (render.py).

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
    return o, r, np.cross(r, f), f, L.PH / 2 / math.tan(math.radians(c["fov"] / 2))


def project(c, p):
    """world point -> px of the 1920 x 1080 world"""
    o, r, u, f, k = frame(c)
    v = np.array(p, float) - o
    return L.PW / 2 + v @ r / (v @ f) * k, L.PH / 2 - v @ u / (v @ f) * k


def plane(c, y=0.0):
    """homography: (x, z) on the plane y = const -> px of the 1920 x 1080 world"""
    o, r, u, f, k = frame(c)
    cols = []
    for e in (np.array([1., 0, 0]), np.array([0, 0, 1.]), np.array([0, y, 0]) - o):
        cols.append([e @ r * k + e @ f * L.PW / 2, -(e @ u) * k + e @ f * L.PH / 2, e @ f])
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


# ---- the ward: a white room, a white bed, a king beside it --------------------------------------------------------------------------------
def bed(ph, board=False):
    """iron bed with a thin mattress, head to the right"""
    x0, x1, y0, y1, h = 1.75, 5.35, 1.0, 2.75, .92
    iron, sheet, wool = lacquer(ph, .55, .30), ph.dif(.78), ph.dif(.42)
    tube = lambda a, b, r=.045: dict(type="cylinder", p0=a, p1=b, radius=r, bsdf=iron)
    q = dict(mattress=ph.box(x0 + .05, x1 - .05, y0 + .05, y1 - .05, h - .30, h, sheet),
             blanket=ph.box(x0 + .02, x1 - 1.35, y0 + .01, y1 - .01, h - .26, h + .055, wool), fold=ph.box(x1 - 1.35, x1 - 1.02, y0 + .01, y1 - .01, h - .24, h + .075, sheet),
             pillow=dict(type="cube", to_world=ph.M().translate([x1 - .56, (y0 + y1) / 2, h + .19]) @ ph.M().rotate([0, 1, 0], -17) @ ph.M().scale([.44, .68, .10]), bsdf=sheet))
    for n, (x, top) in enumerate(((x0, 1.75), (x1, 2.45))):
        for k, y in enumerate((y0, y1)):
            q[f"post{n}{k}"] = tube([x, y, 0], [x, y, top], .055)
            q[f"knob{n}{k}"] = dict(type="sphere", center=[x, y, top], radius=.09, bsdf=iron)
        q[f"rail{n}"] = tube([x, y0, top - .08], [x, y1, top - .08])
        q[f"low{n}"] = tube([x, y0, h - .1], [x, y1, h - .1])
        for k in range(1, 6):
            y = y0 + (y1 - y0) * k / 6
            q[f"bar{n}{k}"] = tube([x, y, h - .1], [x, y, top - .08], .024)
    for k, y in enumerate((y0, y1)):
        q[f"side{k}"] = tube([x0, y, h - .30], [x1, y, h - .30], .05)
    if board:                                           # a chess set on the blanket
        q["sq"] = dict(type="rectangle", to_world=ph.M().translate([2.95, 1.72, h + .16]) @ ph.M().scale([.56, .56, 1]), bsdf=dict(type="principled", base_color=ph.tex(checker, "checker"), roughness=.3, specular=.4))
        q["slab"] = ph.box(2.36, 3.54, 1.13, 2.31, h + .05, h + .157, dict(type="principled", base_color=ph.rgb(.012), roughness=.3, specular=.5))
        for n, (k, c, i, j) in enumerate((("king", "w", 4, 0), ("king", "b", 6, 7), ("rook", "w", 3, 1), ("rook", "b", 0, 6), ("pawn", "w", 5, 2), ("pawn", "b", 5, 5), ("knight", "w", 3, 4), ("bishop", "b", 1, 4), ("pawn", "w", 1, 2), ("pawn", "b", 7, 6))):
            q[f"set{n}"] = ph.piece(k, c, ph.M().translate([2.95 + (i - 3.5) * .14, 1.72 + (j - 3.5) * .14, h + .16]) @ ph.M().scale(.15), LITE)
    return q


class ward:
    dark, wall, DEPTH = False, 5.2, 7
    box = (96, 150, 900, 760)
    into = lambda c: project(c, (1.05, -1.1, 1.5))
    who, board = (("king", "b", (1.05, -1.1), 1.62, -20),), False

    @staticmethod
    def cam(u):
        return dict(o=(-1.45 + .80 * u, -11.9 + 1.1 * u, 1.05 + .10 * u), t=(-.60 + .10 * u, 0, 2.22 + .05 * u), fov=FOV)

    @classmethod
    def build(cls, ph, u):
        q = bed(ph, cls.board)
        for n, (k, c, (x, y), s, turn) in enumerate(cls.who):
            q[f"who{n}"] = ph.piece(k, c, ph.M().translate([x, y, 0]) @ ph.M().rotate([0, 0, 1], turn) @ ph.M().scale(s))
        d = dict(env=dict(type="constant", radiance=ph.rgb(.16)), **window(ph, (-7.6, -6.6, 6.2), (1.2, 0, 1.6), 3.4, 4.8, 13.),
                 top=ph.lamp((1.4, -2.6, 13.), (1.4, .8, 0), 4.4, 3.2, 1.8), wash=ph.lamp((-3.4, .6, 11.), (-2.6, 5.2, 3.4), 3.6, 1.4, 5.5),
                 skirt=ph.box(-60, 60, 5.12, 5.2, 0, .30, ph.dif(.62)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([60, 60, 1]), bsdf=lacquer(ph, .46)))
        # the back wall with a tall window over the bed: nothing but light outside
        x0, x1, z0, z1, y, w, fr = 3.15, 5.15, 2.75, 6.1, 5.2, ph.dif(.80), ph.dif(.55)
        d.update(w0=ph.box(-60, x0, y, y + .5, -1, 40, w), w1=ph.box(x1, 60, y, y + .5, -1, 40, w), w2=ph.box(x0, x1, y, y + .5, z1, 40, w), w3=ph.box(x0, x1, y, y + .5, -1, z0, w),
                 sill=ph.box(x0 - .12, x1 + .12, y - .18, y + .3, z0 - .09, z0, ph.dif(.72)), v0=ph.box((x0 + x1) / 2 - .05, (x0 + x1) / 2 + .05, y + .28, y + .36, z0, z1, fr),
                 h0=ph.box(x0, x1, y + .28, y + .36, z0 + 1.1, z0 + 1.2, fr), h1=ph.box(x0, x1, y + .28, y + .36, z0 + 2.2, z0 + 2.3, fr),
                 sky=dict(type="rectangle", to_world=ph.M().translate([4.2, y + 5, 4]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([9, 9, 1]), bsdf=ph.dif(.95)),
                 bulb=ph.lamp((4.2, y + 2.2, 12.), (4.2, y + 5, 4.5), 3., 1., 30.))
        return dict(d, **q), q


class visit(ward):
    """somebody has come, and there is a chess set on the bed"""
    who, board = (("king", "b", (3.55, -.9), 1.50, -20), ("king", "w", (1.15, -.5), 1.62, -20)), True
    into = lambda c: project(c, (2.4, 0, 1.2))


class empty(ward):
    """nobody"""
    who = ()
    into = lambda c: project(c, (3.4, 1.8, 1.0))


# ---- a knight, left where a pawn can take it ---------------------------------------------------------------------------------------------
class knight:
    dark, wall, DEPTH = True, None, 6
    box = (104, 110, 960, 690)
    into = lambda c: project(c, (.5, .5, .8))

    @staticmethod
    def cam(u):
        a = math.radians(-20 + 16 * u)
        D = 5.7 - .55 * u
        r = np.array([math.cos(a), math.sin(a)])        # the knight stands right of the middle
        o = np.array([.5 + D * math.sin(a), .5 - D * math.cos(a)])
        m = np.array([.5, .5])
        s = -1.12
        return dict(o=(*(o + s * r), 1.15), t=(*(m + s * r), .72), fov=FOV)

    @staticmethod
    def build(ph, u):
        q = dict(knight=ph.piece("knight", "w", ph.M().translate([.5, .5, 0]) @ ph.M().rotate([0, 0, 1], -28)))
        far = {}
        for n, (k, x, y) in enumerate((("pawn", 1.5, 1.5), ("king", 2.5, 3.5), ("rook", 3.5, 3.5))):
            far[f"b{n}"] = ph.piece(k, "b", ph.M().translate([x, y, 0]))
        # one pool of light, and the rest of the board goes into the dark: the words stand there
        d = dict(env=dict(type="constant", radiance=ph.rgb(.006)), pool=dict(type="spot", to_world=ph.M().look_at(origin=[-1.0, -2.2, 8.5], target=[1.0, .9, 0], up=[0, 0, 1]), intensity=ph.rgb(150.), cutoff_angle=13.5, beam_width=5.0),
                 rim=ph.lamp((6.4, 3.6, 5.6), (.6, .6, .8), .5, 1.4, 34.), floor=dict(type="rectangle", to_world=ph.M().translate([0, 0, -.42]) @ ph.M().scale([60, 60, 1]), bsdf=lacquer(ph, .02, .30)), **table(ph))
        return dict(d, **q, **far), q


SHOTS = dict(ward=ward, visit=visit, empty=empty, knight=knight, boy_king=boy_king)
NFR = int(L.SHOT * L.FPS)


def keys():
    return sorted({*range(0, NFR, L.STEP), NFR - 1})
