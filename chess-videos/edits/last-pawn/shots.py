"""The 3D pictures of last-pawn: geometry, light, camera.  One unit = one board square; floor z = 0, camera on the -y side.

The pawn always stands at the origin.  The three that die for him stay where they lie: the last picture (and the first one, it is the
same) shows him between them.  Every picture is rendered in separate light passes, so that each flame can flicker, grow and go out later:
  f  the hero's flame     v  the flame of the piece that falls     c  the crown of fire at the end     r  a faint edge light
  1 2 3  small flames on the three that lie round him (the first second, and again the last one)
"""
import math

import numpy as np

import plan as P

BUILD = P.BUILD
KINDS = ("pawn", "knight", "bishop", "rook", "queen", "king")
TOP = dict(pawn=.94, knight=1.17, bishop=1.44, rook=1.12, queen=1.69, king=1.95)
RAD = dict(pawn=.334, knight=.373, bishop=.354, rook=.373, queen=.402, king=.412)
REST = dict(rook=93.0, bishop=97.5, pawn=98.5)          # lying on the floor: foot rim and head touch it
WALL, WICK = 1.60, .065


def sub(i, n):
    """instants averaged in frame i of n: as many as the falling piece needs to blur smoothly"""
    return 1 if n == 1 or i == n - 1 else (2, 2, 2, 3, 3, 3, 4, 4, 5, 6, 7, 8, 10, 11, 12, 4)[min(i, 15)] if i < 16 else 2


def camera(cx=0.0, z=2.35, d=8.0, k=420.0, foot=1545.0):
    """level horizon line, pawn's foot at screen y = foot, k px per unit at the pawn"""
    zt = 1.0
    for _ in range(40):
        c = dict(o=(cx, -d, z), t=(cx, 0, zt), fov=2 * math.degrees(math.atan(960 / k / math.hypot(d, z - zt))))
        zt += (foot - project(c, (cx, 0, 0))[1]) / k * .7
    return c


def frame(c):
    o, t = np.array(c["o"], float), np.array(c["t"], float)
    f = t - o
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    return o, r, np.cross(r, f), f, P.H / 2 / math.tan(math.radians(c["fov"] / 2))


def project(c, p):
    """screen x, y and px per unit at that depth"""
    o, r, u, f, k = frame(c)
    v = np.array(p, float) - o
    return P.W / 2 + v @ r / (v @ f) * k, P.H / 2 - v @ u / (v @ f) * k, k / (v @ f)


def tip(x, y, kind, az, th, spin=0.0):
    """matrix of a piece standing at (x, y) that has tipped by th degrees towards azimuth az (0 = right, 180 = left, 270 = to us)"""
    r = RAD[kind]
    a = math.radians(az)
    ax, ay = math.cos(a), math.sin(a)
    c, s = math.cos(math.radians(th)), math.sin(math.radians(th))
    k = np.array([-ay, ax, 0.0])
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + s * K + (1 - c) * K @ K
    p = np.array([x + r * ax, y + r * ay, 0.0])
    q = math.radians(spin)
    Z = np.array([[math.cos(q), -math.sin(q), 0], [math.sin(q), math.cos(q), 0], [0, 0, 1.0]])
    M = np.eye(4)
    M[:3, :3] = R @ Z
    M[:3, 3] = p + R @ (np.array([x, y, 0.0]) - p)
    return M


def _fall(rest, th0=2.0, w0=1.15, hit=P.T, n=4000):
    """angle over time of a tall thing that has been pushed: topples like a pendulum, meets the floor after one beat, two small bounces"""
    def run(k):
        th, w, dt = math.radians(th0), w0, hit / n
        for _ in range(n):
            w += k * math.sin(th) * dt
            th += w * dt
        return th, w
    lo, hi = 1.0, 200.0
    for _ in range(50):
        k = (lo + hi) / 2
        if run(k)[0] < math.radians(rest):
            lo = k
        else:
            hi = k
    th, w, dt, t = math.radians(th0), w0, .0005, 0.0
    T, A = [0.0], [th0]
    while t < 1.6:
        w += k * math.sin(min(th, math.pi / 2)) * dt
        th += w * dt
        if th >= math.radians(rest):
            th, w = math.radians(rest), (-.24 * w if w > .8 else 0.0)
        t += dt
        T.append(t)
        A.append(math.degrees(th))
    return np.array(T), np.array(A)


_cache = {}


def angle(kind, t):
    """degrees, t in seconds after the blow"""
    if kind not in _cache:
        _cache[kind] = _fall(REST[kind])
    T, A = _cache[kind]
    return float(np.interp(t, T, A))


# the dead, as they lie in the last picture: (kind, x, y of the foot when it stood, direction of the fall, turn round the own axis)
DEAD = dict(rook=("rook", -1.86, -.62, 0, 20), bishop=("bishop", 1.04, .95, 180, 0), pawn=("pawn", 1.74, -.55, 180, 0))


def lying(name):
    k, x, y, az, spin = DEAD[name]
    return k, tip(x, y, k, az, REST[k], spin)


class Solo:
    """the pawn between his three dead: first and last picture"""
    N, OUT = 1, 0
    PASSES = "fcr123"
    CAM = camera()
    LYING = ("rook", "bishop", "pawn")
    HEAD = (0, 0, TOP["pawn"] + WICK)

    @classmethod
    def ember(cls, n):
        """the end of the wick of the n-th fallen piece"""
        k, M = lying(cls.LYING[n])
        return (M @ [0, 0, TOP[k] + WICK, 1])[:3]

    @classmethod
    def build(cls, ph, i, p, s=0):
        d = dict(ph.room(), **ph.standing("hero", "pawn"))
        for n in cls.LYING:
            k, M = lying(n)
            d.update(ph.standing("d" + n, k, M))
        if p == "f":
            d.update(ph.flame((0, 0, cls.HEAD[2] + .05), "h"))
        elif p == "c":
            for k in range(7):
                a = (k - 3) / 3
                d.update(ph.flame((.50 * a, -.10 * (1 - a * a), cls.HEAD[2] + .12 + .05 * (1 - abs(a))), f"c{k}", 1.0))
        elif p in "123":
            q = cls.ember(int(p) - 1)
            d.update(ph.flame((q[0], q[1], max(.10, q[2] + .04)), "s"))
        else:
            d.update(ph.edge())
        return d


class Death:
    """one piece falls; frame i is i/30 s after the blow.  Frames with nothing moving any more are not rendered"""
    N = 27
    OUT = 15                                            # from this frame on the flame of the fallen piece is out
    PASSES = "fvr"
    KIND, X, Y, AZ, SPIN = "rook", 0, 0, 0, 0
    CAM, LYING = camera(), ()
    HEAD = Solo.HEAD

    @classmethod
    def matrix(cls, t):
        return tip(cls.X, cls.Y, cls.KIND, cls.AZ, angle(cls.KIND, max(0.0, t)), cls.SPIN)

    @classmethod
    def wick(cls, t):
        """where the flame of the falling piece sits, world"""
        return (cls.matrix(t) @ [0, 0, TOP[cls.KIND] + WICK, 1])[:3]

    @classmethod
    def time(cls, i, s):
        return (i + (s + .5) / sub(i, cls.N) * .55) / P.FPS if i < cls.N - 1 else 1.5

    @classmethod
    def build(cls, ph, i, p, s=0):
        t = cls.time(i, s)
        d = dict(ph.room(), **ph.standing("hero", "pawn"), **ph.standing("dead", cls.KIND, cls.matrix(t)))
        for n in cls.LYING:
            k, M = lying(n)
            d.update(ph.standing("d" + n, k, M))
        if p == "f":
            d.update(ph.flame((0, 0, cls.HEAD[2] + .05), "h"))
        elif p == "v":
            w = cls.wick(t)
            d.update(ph.flame((w[0], w[1], max(.10, w[2] + .05)), "v"))
        else:
            d.update(ph.edge())
        return d


class Rook(Death):
    X, Y, AZ, SPIN = -.93, -.85, 0, 20
    CAM = camera(-.26)


class Bishop(Death):
    KIND, X, Y, AZ, SPIN = "bishop", 1.04, .95, 180, 0
    CAM, LYING = camera(.10), ("rook",)


class Brother(Death):
    KIND, X, Y, AZ, SPIN = "pawn", .92, -.30, 208, 0
    CAM, LYING = camera(.30), ("rook", "bishop")


SHOTS = dict(Solo=Solo, Rook=Rook, Bishop=Bishop, Brother=Brother)
