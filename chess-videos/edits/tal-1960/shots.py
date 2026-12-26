"""The two 3D pictures: two kings in a dark room, and the same room when the white king lies on the floor.  One unit = one board square."""
import math

import numpy as np

import plan as P

BUILD = P.BUILD
LITE, FOV, SC = "lite", 31.5, 1.36
REST = 96.5                                             # degrees: foot rim and crown touch the floor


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


class Room:
    F0, DEPTH = 0, 6

    @classmethod
    def base(cls, ph):
        return dict(env=dict(type="constant", radiance=ph.rgb(.006)),
                    a=ph.lamp((-4.4, 2.6, 3.6), (-.4, 0, 1.2), .7, 2.8, 46.), b=ph.lamp((4.4, 2.4, 3.2), (.4, 0, 1.2), .7, 2.8, 46.),
                    top=ph.lamp((.0, -1.2, 7.4), (0, 0, .8), 1.0, .9, 13.), front=ph.lamp((-3.6, -6.4, 4.6), (-.6, 0, 1.2), .7, 2.2, 13.),
                    wash=ph.lamp((0, 3.2, 8.6), (0, 5.2, 2.6), 2.6, .5, 5.),
                    wall=dict(type="rectangle", to_world=ph.M().translate([0, 5.2, 0]) @ ph.M().rotate([1, 0, 0], 90) @ ph.M().scale([40, 40, 1]), bsdf=ph.dif(.030)),
                    floor=dict(type="rectangle", to_world=ph.M().scale([40, 40, 1]), bsdf=dict(type="principled", base_color=ph.rgb(.016), roughness=.16, specular=.5)))

    @classmethod
    def cam(cls, i):
        u = i / (cls.F1 - 1)
        x, d = cls.PATH[0] + (cls.PATH[1] - cls.PATH[0]) * u, cls.PATH[2] + (cls.PATH[3] - cls.PATH[2]) * u
        return dict(o=(x, -d, 1.15), t=(0, 0, cls.AIM), fov=FOV)


def stand(ph, col, x, y, turn):
    return ph.piece("king", col, ph.M().translate([x, y, 0]) @ ph.M().rotate([0, 0, 1], turn) @ ph.M().scale(SC), LITE)


class Kings(Room):
    """the challenger stands a little closer to us"""
    F1, PATH, AIM = 75, (.9, .1, 11.5, 10.5), 1.72

    @classmethod
    def build(cls, ph, i):
        q = dict(w=stand(ph, "w", -.90, .55, -16), b=stand(ph, "b", .86, -.35, 16))
        yield "", dict(cls.base(ph), **q), q, cls.cam(i)


class End(Room):
    F1, PATH, AIM = 175, (-.45, .15, 13.0, 11.9), 2.05

    @classmethod
    def build(cls, ph, i):
        r, x, y = .42 * SC, -1.88, -1.05                # the white king lies across the front, head to the right
        w = ph.M().translate([x + r, y, 0]) @ ph.M().rotate([0, 1, 0], REST) @ ph.M().translate([-r, 0, 0]) @ ph.M().rotate([0, 0, 1], 14) @ ph.M().scale(SC)
        q = dict(w=ph.piece("king", "w", w, LITE), b=stand(ph, "b", -.30, .55, -12))
        yield "", dict(cls.base(ph), **q), q, cls.cam(i)


def keys(sh):
    return sorted({*range(0, sh.F1, 7), sh.F1 - 1})


SHOTS = dict(Kings=Kings, End=End)
