"""The two 3D pictures: two kings in a dark room, and the same kings when the black one bows to the white one.  One unit = one board square."""
import math

import numpy as np

import plan as P

BUILD = P.BUILD
LITE, FOV, SC = "lite", 31.5, 1.36
BOW, BOW_AT = 17.0, 45                                  # degrees, and the frame of the last insert on which he begins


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
    F1, PATH, AIM = 60, (-.5, .4, 11.4, 10.5), 1.72

    @classmethod
    def build(cls, ph, i):
        q = dict(w=stand(ph, "w", -.84, 0, -16), b=stand(ph, "b", .84, 0, 16))
        yield "", dict(cls.base(ph), **q), q, cls.cam(i)


class End(Room):
    F1, PATH, AIM = 96, (.40, -.10, 11.0, 9.9), 1.80

    @staticmethod
    def bow(i):
        u = min(1.0, max(0.0, (i - BOW_AT) / 15))
        return BOW * u * u * (3 - 2 * u)

    @classmethod
    def build(cls, ph, i):
        r = .42 * SC                                    # he tips over the edge of his foot, towards the winner
        b = ph.M().translate([.92 - r, 0, 0]) @ ph.M().rotate([0, -1, 0], cls.bow(i)) @ ph.M().translate([r, 0, 0]) @ ph.M().rotate([0, 0, 1], 16) @ ph.M().scale(SC)
        q = dict(w=stand(ph, "w", -.92, 0, -16), b=ph.piece("king", "b", b, LITE))
        yield "", dict(cls.base(ph), **q), q, cls.cam(i)


def keys(sh):
    k = {*range(0, sh.F1, 5), sh.F1 - 1}
    return sorted(k | {*range(BOW_AT, BOW_AT + 16, 3)} if sh is End else k)


SHOTS = dict(Kings=Kings, End=End)
