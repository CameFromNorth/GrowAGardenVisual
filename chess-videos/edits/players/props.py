"""Props in the same ink as the players: a pistol built out of the six chess pieces, and a cartridge case that is a pawn.

toon.render([(gun, M), (gun, (M, cock, turn)), (case, M), (baked, i), ...], P, ...)
M      3 x 4: rotation (may hold a scale) and place in metres
Gun    barrel along +y, up +z, hip end at the origin, muzzle at y = 1;  cock 0..1: hammer pulled back;  turn: by how many chambers the drum has turned
Case   stands on z = 0 like a pawn, 0.12 m high, a little hollow where the shot was
side   "w": porcelain and blue, "b": ebony and white

muzzle = rook, front sight = king's cross, crown round the barrel = queen, rod under the barrel = bishop, hammer = knight, cartridges = six pawns, grip = the foot of a piece"""
import math

import numpy as np

import heads as H
from players import assets
from skin import rot

METAL, ACCENT, PAWN, GRIP, BORE, CHECK, GLOW, FRAME = range(9, 17)
DRUM = -.061                                            # height of the drum's axis: the upper pawn lies in line with the barrel
LAY = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]])    # a turned piece lies down: its axis z becomes +y, its front looks down


class Solid(H.Mesh):
    """a mesh of several materials and moving parts, built in a frame of its own (R, t)"""

    def __init__(self):
        super().__init__()
        self.M, self.P, self.A = [], [], []
        self.mat, self.part, self.R, self.t, self.paint = METAL, 0, np.eye(3), np.zeros(3), None

    def frame(self, R=None, t=(0, 0, 0)):
        self.R, self.t = np.eye(3) if R is None else np.asarray(R, float), np.asarray(t, float)

    def add(self, v, f):
        v, f = np.asarray(v, float).reshape(-1, 3), np.asarray(f, np.int64).reshape(-1, 3)
        self.A.append(v if self.paint is None else self.paint)
        self.M.append(np.full(len(f), self.mat, np.uint8))
        self.P.append(np.full(len(v), self.part, np.int32))
        return super().add(v @ self.R.T + self.t, f)


def rounded(p, r, n=5):
    """polygon with round corners"""
    p = np.asarray(p, float)
    out = []
    for i in range(len(p)):
        a, b, c = p[i - 1], p[i], p[(i + 1) % len(p)]
        u, v = a - b, c - b
        k = min(r, .45 * np.linalg.norm(u), .45 * np.linalg.norm(v))
        q0, q1 = b + u / np.linalg.norm(u) * k, b + v / np.linalg.norm(v) * k
        t = np.linspace(0, 1, n)[:, None]
        out.append((1 - t) ** 2 * q0 + 2 * t * (1 - t) * b + t * t * q1)
    return np.concatenate(out)


def dense(p, h):
    out = []
    for a, b in zip(p, np.roll(p, -1, 0)):
        k = max(1, int(np.linalg.norm(b - a) / h))
        out.append(a + (b - a) * np.arange(k)[:, None] / k)
    return np.concatenate(out)


def inside(p, q):
    """points q inside the polygon p"""
    x, y = q[:, 0], q[:, 1]
    r = np.zeros(len(q), bool)
    for (x0, y0), (x1, y1) in zip(p, np.roll(p, -1, 0)):
        c = (y0 > y) != (y1 > y)
        r ^= c & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-15) + x0)
    return r


def area(p):
    x, y = p[:, 0], p[:, 1]
    return .5 * (x * np.roll(y, -1) - np.roll(x, -1) * y).sum()


def inward(p, k):
    """polygon moved to its inside by k (counter-clockwise polygons)"""
    d = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    return p + k * np.stack([-d[:, 1], d[:, 0]], 1)


def plate(m, outer, holes=(), half=.03, bevel=.005, h=.008):
    """a flat piece: outline in (y, z), thickness 2 * half along x, chamfered edge"""
    from scipy.spatial import Delaunay
    loops = [dense(np.asarray(outer, float), h)] + [dense(np.asarray(q, float), h) for q in holes]
    loops[0] = loops[0] if area(loops[0]) > 0 else loops[0][::-1]
    loops[1:] = [q if area(q) < 0 else q[::-1] for q in loops[1:]]
    small = [inward(q, bevel) for q in loops]
    P = np.concatenate(small)
    T = Delaunay(P).simplices
    c = P[T].mean(1)
    ok = inside(small[0], c)
    for q in small[1:]:
        ok &= ~inside(q, c)
    T = T[ok]
    u, v = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
    a = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    T[a < 0] = T[a < 0][:, ::-1]
    for s in (1, -1):                                   # (y, z) counter-clockwise looks to +x
        m.add(np.c_[np.full(len(P), s * half), P], T if s > 0 else T[:, ::-1])
    for q, k in zip(loops, small):
        n = len(q)
        i, j = np.arange(n), (np.arange(n) + 1) % n
        for s in (1, -1):
            o = m.add(np.concatenate([np.c_[np.full(n, s * half), k], np.c_[np.full(n, s * (half - bevel)), q]]), np.concatenate([np.stack([i, i + n, j], 1), np.stack([j, i + n, j + n], 1)])[:, ::s])
            m.line(o + n + i, True)
        m.add(np.concatenate([np.c_[np.full(n, half - bevel), q], np.c_[np.full(n, bevel - half), q]]), np.concatenate([np.stack([i, i + n, j], 1), np.stack([j, i + n, j + n], 1)]))


def sweep(m, c, a, b, n=28, lines=(0, 0)):
    """tube along points c (y, z): half widths a in the plane, b across"""
    c = np.asarray(c, float)
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    t = np.arange(n) * 2 * np.pi / n
    k = len(c)
    a, b = np.broadcast_to(a, k), np.broadcast_to(b, k)
    nrm = np.stack([-d[:, 1], d[:, 0]], 1)
    q = c[:, None] + (a[:, None] * np.cos(t))[..., None] * nrm[:, None]
    v = np.concatenate([(b[:, None] * np.sin(t))[..., None], q], 2).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(k - 1), np.arange(n), indexing="ij")
    p, q_, r, s = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
    f = np.concatenate([np.stack([p, r, q_], -1).reshape(-1, 3), np.stack([q_, r, s], -1).reshape(-1, 3)])
    e = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if (e * (v[f].mean(1) - np.repeat(np.c_[np.zeros(k), c], n, 0)[f[:, 0]])).sum() < 0:
        f = f[:, ::-1]
    s_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    m.paint = np.stack([np.tile(t, k), np.repeat(s_, n), np.zeros(k * n)], 1)
    o = m.add(v, f)
    m.paint = None
    for on, w in zip(lines, (0, k - 1)):
        if on:
            m.line(o + w * n + np.arange(n), True)


def spline(p, n=40):
    from scipy.interpolate import CubicSpline
    p = np.asarray(p, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    return CubicSpline(s, p)(np.linspace(0, s[-1], n))


def cross(m, h, w, a, f, d):
    """flared cross in the plane y-z, standing on z = 0, thickness 2 d"""
    s = np.linspace(0, 1, 6)
    arm = lambda L: np.stack([L * s, a + f * (L * s) ** 2], 1)
    up, side = arm(h)[1:], arm(w)[1:]
    right = np.concatenate([np.stack([side[:, 0], -side[:, 1]], 1), np.stack([side[::-1, 0], side[::-1, 1]], 1)])
    top = np.concatenate([np.stack([up[:, 1], up[:, 0]], 1), np.stack([-up[::-1, 1], up[::-1, 0]], 1)])
    plate(m, np.concatenate([right, top, -right, -top]) + [0, h], half=d, bevel=d * .3, h=1)


def pawn(m, h, hollow=False):
    """a pawn on z = 0, h high;  with the rim of a cartridge at the foot"""
    q = lambda p: np.asarray(p, float) * h
    H.lathe(m, q([(0, 0), (.150, 0)]), ())
    H.lathe(m, q([(.150, 0), (.196, .008), (.205, .022), (.205, .052), (.196, .066)]), (1, -1))
    H.lathe(m, q([(.196, .066), (.168, .072), (.168, .096)]), ())                               # the groove of a cartridge
    H.lathe(m, q([(.168, .096), (.196, .104), (.200, .122), (.188, .142)]), (0,))
    H.lathe(m, H.smooth(q([(.180, .142), (.150, .182), (.112, .250), (.088, .350), (.078, .460), (.084, .560)])), (0,))
    H.ring(m, .092 * h, .560 * h, .616 * h, .046 * h)
    r, z = .180, .815
    if not hollow:
        t = np.linspace(math.asin(.092 / r), np.pi, 26)
        H.lathe(m, q(np.c_[r * np.sin(t), z - r * np.cos(t)]), (0,))
    else:                                               # fired: the ball is open at the top
        t = np.linspace(math.asin(.092 / r), 2.42, 22)
        H.lathe(m, q(np.c_[r * np.sin(t), z - r * np.cos(t)]), (0, -1))
        a, b = r * math.sin(2.42), z - r * math.cos(2.42)
        k = m.mat
        m.mat = BORE
        H.lathe(m, q([(a, b), (a * .84, b - .004)]), ())
        H.lathe(m, q([(a * .84, b - .004), (a * .80, b - .12), (0, b - .16)]), (0,))
        m.mat = k


def pistol():
    m = Solid()
    # ---- frame: one piece with a window for the drum
    win = rounded([(.146, -.156), (.350, -.156), (.350, .034), (.146, .034)], .014)
    out = rounded([(.002, -.030), (.008, .012), (.030, .046), (.070, .060), (.140, .066), (.352, .066), (.388, .054), (.402, .024), (.402, -.092), (.386, -.140), (.354, -.180), (.170, -.186), (.128, -.182), (.108, -.158), (.100, -.120), (.040, -.130), (.012, -.080)], .020, 7)
    m.mat = FRAME                                       # flat: no highlights, they would jump from one picture to the next
    plate(m, out, (win,), half=.034, bevel=.0065)
    m.mat = CHECK                                       # a small chess board let into the frame
    for s in (1, -1):
        m.frame(np.diag([s, 1.0, 1.0]) if s > 0 else np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1.0]]), (s * .0345, .078, -.036))
        q = .0165 * 2
        g = np.linspace(-q, q, 9)
        Y, Z = np.meshgrid(g, g, indexing="ij")
        v = np.stack([np.full(Y.size, .0012), Y.ravel(), Z.ravel()], 1)
        m.paint = np.stack([Y.ravel() + 1, Z.ravel() + 1, np.zeros(Y.size)], 1)
        i, j = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
        a_, b_, c_, d_ = (i * 9 + j).ravel(), (i * 9 + j + 1).ravel(), ((i + 1) * 9 + j).ravel(), ((i + 1) * 9 + j + 1).ravel()
        f = np.concatenate([np.stack([a_, c_, b_], 1), np.stack([b_, c_, d_], 1)])
        o = m.add(v, f if s > 0 else f[:, ::-1])
        m.paint = None
        m.line([o, o + 8, o + 80, o + 72], True)
    m.mat = ACCENT
    for y, z in ((.376, -.112), (.376, .040), (.146, -.172)):                               # pins
        for s in (1, -1):
            m.frame(np.array([[0, 0, s], [1, 0, 0], [0, s, 0.0]]), (s * .033, y, z))
            H.lathe(m, [(.0085, 0), (.0085, .003), (.0065, .005), (0, .006)], (0,), 20)
    m.frame()
    # ---- barrel: the shaft of a turned piece, out of a queen's crown, into a rook's tower
    m.frame(LAY)
    m.mat = METAL
    H.ring(m, .054, .402, .424, .010)
    H.lathe(m, H.smooth([(.056, .424), (.0520, .455), (.0475, .520), (.0440, .600), (.0425, .690), (.0430, .770), (.0465, .822)]), (0,))
    H.ring(m, .050, .822, .843, .013)
    H.ring(m, .048, .843, .855, .008)
    H.lathe(m, H.smooth([(.050, .855), (.0525, .864), (.062, .878), (.0705, .886)]), (0,))
    H.lathe(m, [(.0705, .886), (.0735, .888)], ())
    H.lathe(m, [(.0735, .888), (.0745, .908), (.0765, .940)])
    H.lathe(m, [(.0765, .940), (.0860, .943)], ())
    H.lathe(m, [(.0860, .943), (.0870, .953)], (0,))
    n, gap = 6, math.radians(23)
    for k in range(n):
        c = 2 * np.pi * k / n
        w = np.pi / n - gap / 2
        H.merlon(m, c - w, c + w, .0870, .0890, .062, .953, 1.0)
        a = np.linspace(c + w, c + w + gap, 5)
        H.grid(m, np.stack([H.at(np.full(5, r), a, .953) for r in (.062, .0870)]), (0, 1, 0, 0))
    H.lathe(m, [(.062, .953), (.062, .942)], ())
    H.lathe(m, [(.062, .942), (.034, .942)], ())
    m.mat = BORE
    H.lathe(m, [(.034, .942), (.033, .880)], (0,))
    m.mat = GLOW
    H.lathe(m, [(.033, .880), (0, .876)], ())
    # three slits on each side, fire behind them
    for s in (1, -1):
        for k, y in enumerate((.560, .628, .696)):
            r = np.interp(y, (.455, .520, .600, .690, .770), (.0520, .0475, .0440, .0425, .0430)) + .0006
            for mat, L_, w_ in ((BORE, .0245, .0115), (GLOW, .0195, .0068)):
                m.mat = mat
                u = np.linspace(-1, 1, 13)
                half = w_ * np.sqrt(np.clip(1 - np.abs(u) ** 4, 0, 1)) + 1e-4
                V = np.linspace(-1, 1, 5)
                e = .0004 if mat == GLOW else 0
                pts = np.stack([H.at(np.full(5, r + e), np.pi / 2 * s + V * hh / r, np.full(5, y + L_ * uu)) for uu, hh in zip(u, half)])
                m.paint = np.full((65, 3), -1.0)        # blue fire, not white
                H.grid(m, pts[::-1], (0, 0, 0, 0))
                m.paint = None
    m.mat = ACCENT
    H.crown_wall(m, .060, .089, .408, .028, .044, 9, .008)
    # ---- the bishop: rod under the barrel
    m.frame(LAY, (0, 0, -.078))
    m.mat = METAL
    H.ring(m, .021, .402, .420, .007)
    H.lathe(m, H.smooth([(.020, .420), (.0160, .460), (.0145, .560), (.0155, .650)]), (0,))
    H.ring(m, .017, .650, .662, .009)
    m.mat = ACCENT
    H.lathe(m, H.smooth([(.019, .662), (.0255, .684), (.0280, .708), (.0235, .738), (.0135, .764), (.0060, .774)]), (0,))
    H.ball(m, (0, 0, .7815), .0085, 16, 9)
    # ---- front sight: the king's cross
    m.frame(t=(0, .914, .074))
    cross(m, .034, .030, .0076, 9.5, .0085)
    # ---- drum: six pawns between two plates
    m.part = 1
    ax = np.array([0, 0, DRUM])
    a = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    for y0, y1 in ((.152, .169), (.323, .340)):
        r = .0855 + .0072 * np.cos(6 * a)
        m.frame(LAY @ np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0.0]]), ax + [0, (y0 + y1) / 2, 0])
        m.mat = FRAME
        plate(m, np.stack([r * np.sin(a), r * np.cos(a)], 1), half=(y1 - y0) / 2, bevel=.0030, h=1)
    m.frame(LAY, ax)
    m.mat = METAL
    H.lathe(m, [(.014, .169), (.014, .323)], ())
    m.mat = PAWN
    for k in range(6):
        t = 2 * np.pi * k / 6
        m.frame(LAY, ax + .061 * np.array([math.sin(t), 0, math.cos(t)]) + [0, .169, 0])
        pawn(m, .153)
    # ---- hammer: the knight
    m.part = 2
    z = assets("knight")
    m.mat = ACCENT
    m.frame(rot((1, 0, 0), 12) * .37, (0, .068, .096))
    m.add(z["small_V"], z["small_F"])
    m.mat = GLOW                                        # his eyes
    for s in (1, -1):
        H.ball(m, (s * .0600, .098, .128), .0165, 12, 8)
    # ---- grip and foot
    m.part = 0
    m.frame()
    c = spline([(.066, -.094), (.055, -.150), (.030, -.222), (-.006, -.300)], 44)
    s = np.linspace(0, 1, 44)
    m.mat = GRIP
    sweep(m, c, .0455 - .0085 * np.sin(np.pi * np.clip(s * 1.15, 0, 1)) - .002 * s, .0365 + .0030 * np.sin(np.pi * s) - .001 * s)
    d = c[-1] - c[-3]
    d /= np.linalg.norm(d)
    R = np.stack([[1.0, 0, 0], np.cross([0, *d], [1.0, 0, 0]), [0, *d]], 1)
    m.frame(R, (0, *c[-1]))
    m.mat = ACCENT
    H.ring(m, .041, -.004, .014, .012)
    H.lathe(m, H.smooth([(.043, .014), (.045, .024), (.055, .036), (.065, .042)]), (0,))
    H.lathe(m, [(.065, .042), (.069, .046), (.069, .060), (.065, .064)], (1, 2))
    H.lathe(m, [(.065, .064), (0, .064)], ())
    # ---- trigger and guard
    m.frame()
    m.mat = METAL
    t = np.radians(np.linspace(-14, 194, 34))
    sweep(m, np.stack([.176 + .056 * np.cos(t), -.186 - .060 * np.sin(t)], 1), .0078, .0105, 12)
    m.mat = ACCENT
    q = spline([(.188, -.174), (.181, -.200), (.186, -.226)], 12)
    sweep(m, q, .0080 - .004 * np.linspace(0, 1, 12), .0070, 10)
    return m


class Prop:
    """behaves like a baked player in toon.render"""
    kind, square, build = "prop", "", "prop"

    def __init__(self, m, side):
        V, F, L = m.done()
        self.side, self.player, self.part = side, self, np.concatenate(m.P)
        n = len(V)
        no = lambda *s: np.zeros(s, np.float32)
        self.a = dict(V=V.astype(np.float32), F=F, mat=np.concatenate(m.M), grp=np.full(len(F), 30, np.uint8), A=np.hstack([np.concatenate(m.A), np.zeros((n, 1))]).astype(np.float32), B=no(n), L=L, LT=np.full(len(L), 2, np.uint8),
                      REST=np.zeros((31, 3)), ink_o=np.zeros(1, np.int32), ink_wd=no(0))
        for g in ("shirt", "shorts"):
            self.a |= {g + "_V": no(0, 3), g + "_F": np.zeros((0, 3), np.int32), g + "_i4": np.zeros((0, 4), np.int16), g + "_w4": no(0, 4), g + "_e": no(0)}

    def pose(self, *k):
        return self.a["V"]

    def at(self, i, *_):
        M, *k = i if isinstance(i, tuple) else (i,)
        M = np.asarray(M, float)
        V = self.pose(*k) @ M[:3, :3].T + M[:3, 3]
        e = np.zeros((0, 3), np.float32)
        return dict(skin=V.astype(np.float32), shirt=e, shorts=e, ink=e, inkn=e)

    def before(self, i):
        """the pose of the picture before, when it was given: (M, ..., dict(prev=(M, ...)))"""
        if isinstance(i, tuple) and isinstance(i[-1], dict):
            return i[-1]["prev"]
        return i


class Gun(Prop):
    pen = .80                                           # a finer pen than on the big men

    def __init__(self, side="w"):
        super().__init__(pistol(), side)

    def pose(self, cock=0.0, turn=0.0, *_):
        V = self.a["V"].astype(float).copy()
        cock = 0.0 if isinstance(cock, dict) else float(cock)
        turn = 0.0 if isinstance(turn, dict) else float(turn)
        if cock:
            m, c = self.part == 2, np.array([0, .064, .040])
            V[m] = (V[m] - c) @ rot((1, 0, 0), 40 * cock).T + c
        if turn % 6:
            m, c = self.part == 1, np.array([0, 0, DRUM])
            V[m] = (V[m] - c) @ rot((0, 1, 0), 60 * turn).T + c
        return V


class Case(Prop):
    pen = .50

    def __init__(self, side="w"):
        m = Solid()
        m.mat = PAWN
        pawn(m, .12, True)
        super().__init__(m, side)
