"""The 3D pictures: geometry, light and camera path, shared by the renderer (photo.py) and the compositor (render.py).

One unit = one board square.  Wall y = 0 (camera on the -y side), floor z = 0.
"""
import math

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
    x = P.W / 2 + v @ r / (v @ f) * k
    return (P.W - x if c.get("flip") else x), P.H / 2 - v @ u / (v @ f) * k


def plane(c, y=0.0):
    """homography: (x, z) on the plane y = const -> screen px.  A mirrored picture (flip) has x running the other way"""
    o, r, u, f, k = frame(c)
    cols = []
    for e in (np.array([1., 0, 0]), np.array([0, 0, 1.]), np.array([0, y, 0]) - o):
        cols.append([e @ r * k + e @ f * P.W / 2, -(e @ u) * k + e @ f * P.H / 2, e @ f])
    M = np.array(cols).T
    return np.array([[-1, 0, P.W], [0, 1, 0], [0, 0, 1.0]]) @ M @ np.diag([-1.0, 1, 1]) if c.get("flip") else M


def lying(ph, x, y, az, th=95.4, r=.412):
    """a king on his side: head towards azimuth az (180 = left, 270 = towards us)"""
    ax, ay = math.cos(math.radians(az)), math.sin(math.radians(az))
    return ph.M().translate([x, y, 0]) @ ph.M().translate([r * ax, r * ay, 0]) @ ph.M().rotate([-ay, ax, 0], th) @ ph.M().translate([-r * ax, -r * ay, 0])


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


def wall(ph, y=0.0, v=.84):
    return dict(type="rectangle", to_world=ph.M().translate([0, y, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([30, 30, 1]), bsdf=ph.dif(v))


def letters(s, w, h, size, fg, bg, wght=700):
    from PIL import Image, ImageDraw, ImageFont
    from pathlib import Path
    f = ImageFont.truetype(str(Path(__file__).resolve().parent / "fonts/InterTight-VF.ttf"), size)
    f.set_variation_by_axes([wght])
    im = Image.new("L", (w, h), bg)
    ImageDraw.Draw(im).text((w / 2, h / 2), s, font=f, fill=fg, anchor="mm")
    return np.asarray(im)[::-1].copy()                  # the rectangle is textured from below


# ---- 1. the king who lay down -----------------------------------------------------------------------------------------
class Hook:
    F0, F1, DEPTH, STEP = 0, int(P.f_of(P.HOOK[1])) + 1, 6, 6
    AT = (1.24, -1.20)

    @classmethod
    def cam(cls, i):
        u = P.b_of(i / P.FPS) / 9.2
        return dict(o=(.42 - .62 * u, -10.3 + 1.0 * u, 1.46 + .10 * u), t=(.02 - .02 * u, 0, 1.76 - .04 * u), fov=FOV)

    @classmethod
    def build(cls, ph, i):
        d = dict(env=dict(type="constant", radiance=ph.rgb(.15)),
                 **window(ph, (-6.2, -5.4, 3.4), (.0, -1, .6), 3.4, 4.6, 19.),
                 top=ph.lamp((.5, -4.6, 9.0), (.2, -1.0, 0), 3.6, 2.6, 5.0),
                 strip=ph.lamp((4.6, -3.6, 1.4), (.0, -1, .4), .35, 1.7, 7.0),
                 wall=wall(ph), skirt=ph.box(-14, 14, -.035, 0, 0, .12, ph.dif(.040)),
                 floor=dict(type="rectangle", to_world=ph.M().translate([0, -10, 0]) @ ph.M().scale([14, 10, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.05), roughness=.20, specular=.30)))
        k = dict(king=ph.piece("king", "b", lying(ph, *cls.AT, 180 + 17) @ ph.M().rotate([0, 0, 1], -35)))
        yield "", dict(d, **k), k, cls.cam(i)


# ---- 2. the king at the lawyer's door ---------------------------------------------------------------------------------
class Office:
    F0, F1, DEPTH, STEP = int(P.f_of(P.OFFICE[0])), int(P.f_of(P.OFFICE[1])) + 1, 6, 6
    KX, KY = -.42, -2.1

    @classmethod
    def cam(cls, i):
        u = (P.b_of(i / P.FPS) - P.OFFICE[0]) / (P.OFFICE[1] - P.OFFICE[0])
        return dict(o=(1.05 - 1.35 * u, -14.4 + 1.5 * u, 1.25 + .10 * u), t=(.05, 0, 2.42 - .06 * u), fov=FOV)

    @classmethod
    def build(cls, ph, i):
        dr, fr = ph.dif(.20), ph.dif(.80)
        d = dict(env=dict(type="constant", radiance=ph.rgb(.30)), top=ph.lamp((-5.0, -8.5, 9.0), (0, -.6, 1.2), 2.0, 2.0, 26.), strip=ph.lamp((4.8, -4.6, 1.8), (0, -1.8, 1.0), .35, 1.9, 8.0),
                 wall=wall(ph, 0, .80), skirt=ph.box(-14, 14, -.05, 0, 0, .30, ph.dif(.55)),
                 floor=dict(type="rectangle", to_world=ph.M().scale([30, 30, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.34), roughness=.36, specular=.35)),
                 door=ph.box(-1.0, 1.0, -.05, .02, 0, 3.72, dr), jl=ph.box(-1.24, -1.0, -.17, 0, 0, 3.96, fr), jr=ph.box(1.0, 1.24, -.17, 0, 0, 3.96, fr),
                 jt=ph.box(-1.24, 1.24, -.17, 0, 3.72, 3.96, fr), cor=ph.box(-1.36, 1.36, -.26, 0, 3.96, 4.08, fr), step=ph.box(-1.5, 1.5, -.75, 0, 0, .10, ph.dif(.62)),
                 knob=dict(type="sphere", center=[.80, -.17, 1.86], radius=.085, bsdf=dict(type="principled", base_color=ph.rgb(.75), roughness=.18, metallic=1.0)),
                 plate=ph.box(.72, .88, -.07, 0, 1.55, 2.12, ph.dif(.5)))
        for k, (x0, x1) in enumerate(((-.82, -.07), (.07, .82))):       # raised panels in the lower half
            d[f"p{k}"] = ph.box(x0, x1, -.085, 0, .40, 1.42, ph.dif(.25))
        d["bead"] = ph.box(-.84, .84, -.075, 0, 2.22, 3.52, ph.dif(.10))
        d["glass"] = dict(type="rectangle", to_world=ph.M().translate([0, -.080, 2.87]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([.78, .59, 1]),
                          bsdf=dict(type="diffuse", reflectance=ph.tex(lambda: letters("law", 780, 590, 400, 8, 236, 800), "glass")))
        q = dict(king=ph.piece("king", "b", ph.M().translate([cls.KX, cls.KY, 0]) @ ph.M().rotate([0, 0, 1], 12)))
        yield "", dict(d, **q), q, cls.cam(i)


# ---- 3. a queen for a bishop, and the white king falls: pictures of edits/queen-for-king, mirrored ------------------------------------
class Queen:
    WALL, HIT = 2.6, 1001.9                             # frame of that film in which the king hits the floor

    @staticmethod
    def index(b):
        """frame of the other film for step b of this one"""
        if b < P.C6 - 3:                                # her face, turning slowly
            return 949.0 + 25.0 * (b - P.C4) / (P.C5 - P.C4)
        return min(1077.0, Queen.HIT + (P.t_of(b) - P.t_of(P.CRASH)) * P.FPS)

    @staticmethod
    def cam(i):
        b = 88 + (i / 30 - .030) / .38842
        v = max(0.0, b - 175.6)
        w = io((b - 171.75) / 2.0, 2.2)
        an = math.radians(-20 + 3.776 * (min(b, 175.6) - 169.35 + 1.3 * (1 - math.exp(-v / 1.3))))
        D = 4.55 - .55 * clamp((b - 169.2) / 3.0) + 7.9 * w - .034 * v * v
        t = (.0 + .70 * w, .10 * w, 1.46 - .20 * w)
        return dict(o=(t[0] + D * math.sin(an), t[1] - D * math.cos(an), t[2] + .34 + .25 * w), t=t, fov=FOV, flip=True)


# ---- 4. the king on the law books, evening ------------------------------------------------------------------------------------------
class Last:
    F0, F1, DEPTH, STEP = int(P.f_of(P.LAST[0])), min(P.NF, int(P.f_of(P.LAST[1])) + 1), 6, 8
    TOP = 1.02
    WALL = 1.35

    @classmethod
    def cam(cls, i):
        u = (P.b_of(i / P.FPS) - P.LAST[0]) / (P.LAST[1] - P.LAST[0])
        an = math.radians(9 - 14 * u)
        D = 11.8 - 1.2 * u
        t = (.05, 0, 2.02)
        return dict(o=(t[0] + D * math.sin(an), -D * math.cos(an), 1.62), t=t, fov=FOV)

    @classmethod
    def build(cls, ph, i):
        c = cls.cam(i)
        base = dict(wall=wall(ph, cls.WALL, .82), skirt=ph.box(-14, 14, cls.WALL - .05, cls.WALL, 0, .13, ph.dif(.70)),
                    floor=dict(type="rectangle", to_world=ph.M().scale([14, 14, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.40), roughness=.30, specular=.45)))
        z, q = 0.0, {}
        for n, (w, dp, h, rot, dx, cv) in enumerate(((2.35, 1.55, .42, 4, 0, .035), (2.10, 1.45, .32, -7, .06, .22), (1.95, 1.35, .28, 9, -.05, .055))):
            R = ph.M().translate([dx, 0, z]) @ ph.M().rotate([0, 0, 1], rot)
            bx = lambda x0, x1, y0, y1, z0, z1, m: dict(type="cube", to_world=R @ ph.M().translate([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]) @ ph.M().scale([(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2]), bsdf=m)
            m = dict(type="principled", base_color=ph.rgb(cv), roughness=.5, specular=.3)
            q[f"lo{n}"], q[f"up{n}"] = bx(-w / 2, w / 2, -dp / 2, dp / 2, 0, .035, m), bx(-w / 2, w / 2, -dp / 2, dp / 2, h - .035, h, m)
            q[f"sp{n}"] = bx(-w / 2, w / 2, -dp / 2, -dp / 2 + .05, 0, h, m)                       # the spine looks at us
            q[f"pg{n}"] = bx(-w / 2 + .05, w / 2 - .05, -dp / 2 + .05, dp / 2 - .05, .035, h - .035, ph.dif(.78))
            for k, x in enumerate((-.36, .36)):                                                 # bands on the spine
                q[f"b{n}{k}"] = bx(x * w - .022, x * w + .022, -dp / 2 - .012, -dp / 2, 0, h, ph.dif(.45))
            if n == 0:
                q["title"] = dict(type="rectangle", to_world=R @ ph.M().translate([0, -dp / 2 - .004, h / 2]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([.70, h / 2 - .03, 1]),
                                  bsdf=dict(type="diffuse", reflectance=ph.tex(lambda: letters("L A W", 1400, 360, 250, 205, 10, 640), "spine")))
            z += h
        assert abs(z - cls.TOP) < 1e-6
        q["king"] = ph.piece("king", "b", ph.M().translate([.02, 0, z]) @ ph.M().rotate([0, 0, 1], 10))
        sun = {}
        o, tg = np.array([9.5, -11.0, 6.2]), np.array([.2, cls.WALL, 1.9])       # low sun through a window
        f = (tg - o) / np.linalg.norm(tg - o)
        sun["sun"] = ph.lamp((o - f * 9).tolist(), tg.tolist(), .55, .55, 900.)
        rr = np.cross(f, [0, 0, 1.])
        rr /= np.linalg.norm(rr)
        uu = np.cross(rr, f)
        m = o + f * 6.5                                 # the frame of that window throws its cross on the wall
        fr = ph.M(np.array([[rr[0], f[0], uu[0], m[0]], [rr[1], f[1], uu[1], m[1]], [rr[2], f[2], uu[2], m[2]], [0, 0, 0, 1.0]]))
        dk = ph.dif(.02)
        W2, H2, B = 1.75, 2.45, .055
        for k, (x0, x1, z0, z1) in enumerate([(-3.6, -W2, -3.9, 3.9), (W2, 3.6, -3.9, 3.9), (-W2, W2, H2, 3.9), (-W2, W2, -3.9, -H2), (-B, B, -H2, H2), (-W2, W2, .75, .75 + 2 * B), (-W2, W2, -.9, -.9 + 2 * B)]):
            sun[f"fr{k}"] = dict(type="cube", to_world=fr @ ph.M().translate([(x0 + x1) / 2, 0, (z0 + z1) / 2]) @ ph.M().scale([(x1 - x0) / 2, .01, (z1 - z0) / 2]), bsdf=dk)
        yield "", dict(base, **q, **sun), q, c
        sky = dict(env=dict(type="constant", radiance=ph.rgb(.20)), soft=ph.lamp((-5.5, -5.5, 4.4), (0, 0, 1.4), 2.2, 2.2, 3.4), rim=ph.lamp((-3.6, .2, 3.0), (0, 0, 1.8), .25, 1.6, 6.0))
        yield "s", dict(base, **q, **sky), None, c


def keys(sh):
    """frames that are really rendered; the camera moves slowly, the rest is interpolated along the optical flow"""
    return sorted({*range(sh.F0, sh.F1, sh.STEP), sh.F1 - 1})


SHOTS = dict(Hook=Hook, Office=Office, Last=Last)
