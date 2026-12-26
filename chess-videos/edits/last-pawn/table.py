"""The board in the dark.  Every flame lights the squares, the pieces round it and the wall behind the board, and throws shadows."""
import math

import chess
import cv2
import numpy as np

import fire as FR
import plan
from fire import jit

W, H = plan.W, plan.H
SQ, X0, Y0 = plan.SQ, plan.BX, plan.BY
YW = Y0 - 14                                            # here the board ends and the wall begins
PX = SQ * 1.10                                          # px per unit of the pieces at zoom 1
FOOT = .835
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
LQ = 4                                                  # the light maps are this much coarser than the picture
LX, LY, LW, LH = -160, 420, 1400, 1420                  # light on the board: part of the world it covers
WX, WY, WW, WH = -420, -760, 1920, 1360                 # light on the wall
WARM = (1.0, .48, .145)
COOL = (.93, .96, 1.04)

clamp = lambda u: min(1.0, max(0.0, u))
ease = lambda u: u * u * (3 - 2 * u)
out3 = lambda u: 1 - (1 - clamp(u)) ** 3
out5 = lambda u: 1 - (1 - clamp(u)) ** 5
in3 = lambda u: clamp(u) ** 3


def io(u, p=2.6):
    u = clamp(u)
    return u ** p / (u ** p + (1 - u) ** p)


def sq_xy(s):
    """foot of a piece on square s (world px); Black sits at the bottom, h1 is top left"""
    return X0 + (7 - chess.square_file(s) + .5) * SQ, Y0 + (chess.square_rank(s) + FOOT) * SQ


def cell(s):
    return 7 - chess.square_file(s), chess.square_rank(s)


class Cam:
    def __init__(self, x=W / 2, y=H / 2, z=1.0, rot=0.0, px=W / 2, py=H / 2, lx=None):
        self.x, self.y, self.z, self.rot, self.px, self.py = x, y, z, rot, px, py
        self.lx = x if lx is None else lx               # the pieces lean away from this file

    def pt(self, x, y):
        c, s = math.cos(self.rot) * self.z, math.sin(self.rot) * self.z
        dx, dy = x - self.x, y - self.y
        return self.px + c * dx - s * dy, self.py + s * dx + c * dy

    def mat(self):
        c, s = math.cos(self.rot) * self.z, math.sin(self.rot) * self.z
        return np.array([[c, -s, self.px - c * self.x + s * self.y], [s, c, self.py - s * self.x - c * self.y], [0, 0, 1.0]])


# ---- light ------------------------------------------------------------------------------------------------------------------
@jit
def _light(E, F, lit, blk, n, m, hl):
    """E: irradiance on the board from n flames (x, y, power, own blocker), with the shadows of m pieces (x, y, radius, height).
    F: what the polished squares mirror of the flames.  World px"""
    E[:] = 0
    F[:] = 0
    h, w = E.shape
    rad = 3.4 * SQ
    for i in range(n):
        lx, ly, p, own = lit[i, 0], lit[i, 1], lit[i, 2], int(lit[i, 3])
        if p <= .004:
            continue
        xa, xb = max(0, int((lx - rad - LX) / LQ)), min(w, int((lx + rad - LX) / LQ) + 1)
        ya, yb = max(0, int((ly - rad - LY) / LQ)), min(h, int((ly + rad - LY) / LQ) + 1)
        near = np.empty(m, np.int64)
        q = 0
        for j in range(m):
            if j != own and (blk[j, 0] - lx) ** 2 + (blk[j, 1] - ly) ** 2 < (rad + SQ) ** 2:
                near[q] = j
                q += 1
        ry = lit[i, 4]                                  # the flame's mirror image lies this far below the foot
        for y in range(ya, yb):
            wy = LY + (y + .5) * LQ
            for x in range(xa, xb):
                wx = LX + (x + .5) * LQ
                dx, dy = wx - lx, (wy - ly) * 1.06
                a, b = (wx - lx) / (.115 * SQ), (wy - ly - ry) / (.36 * SQ)
                a = a * a + b * b
                if a < 9:
                    F[y, x] += p * math.exp(-a)
                d2 = dx * dx + dy * dy
                if d2 > rad * rad:
                    continue
                k = 1 - d2 / (rad * rad)
                e = p * hl * hl * hl / (d2 + hl * hl) ** 1.5 * k
                if own >= 0:                            # the dark ring under one's own candle
                    r = blk[own, 2]
                    u = (math.sqrt(d2) - .50 * r) / (1.15 * r)
                    u = 0.0 if u < 0 else 1.0 if u > 1 else u
                    e *= .22 + .78 * u * u * (3 - 2 * u)
                for a_ in range(q):
                    j = near[a_]
                    bx, by = blk[j, 0] - lx, (blk[j, 1] - ly) * 1.06
                    if d2 < 1:
                        continue
                    t = (bx * dx + by * dy) / d2
                    if t < .05 or t > 1.15:
                        continue
                    t1 = min(1.0, t)
                    c = math.hypot(bx - dx * t1, by - dy * t1)
                    r = blk[j, 2]
                    if c > r * 1.45:
                        continue
                    z = hl * (1 - t)                    # height of the ray where it passes the piece
                    s = (r * 1.40 - c) / (r * .80)
                    s = 1.0 if s > 1 else s
                    v = (blk[j, 3] - z) / (.35 * hl)
                    if v <= 0:
                        continue
                    v = 1.0 if v > 1 else v
                    e *= 1 - .86 * s * v
                E[y, x] += e


@jit
def _wall(V, lit, n, hl):
    """light of the flames on the wall that stands along the far edge of the board"""
    h, w = V.shape
    V[:] = 0
    for i in range(n):
        lx, d, p = lit[i, 0], max(.55 * SQ, (lit[i, 1] - YW) * .95), lit[i, 2]
        if p <= .004:
            continue
        for y in range(h):
            z = YW - (WY + (y + .5) * 8) - hl * 1.25
            for x in range(w):
                dx = WX + (x + .5) * 8 - lx
                q = dx * dx + z * z + d * d
                V[y, x] += p * d * d * SQ * .30 / (q * math.sqrt(q)) * (d if d < 1.6 * SQ else 1.6 * SQ) / d


@jit
def _scene(D, E, F, V, T, U, I, amb, z, tone, hot, wall):
    """squares and wall in their light; around the board the black table"""
    H_, W_ = D.shape[0], D.shape[1]
    eh, ew = E.shape
    vh, vw = V.shape
    th, tw = T.shape
    S = 8 * SQ
    e0 = .5 / z
    for y in range(H_):
        for x in range(W_):
            dx, dy = x + .5 - I[6], y + .5 - I[7]
            wx, wy = I[0] * dx + I[1] * dy + I[2], I[3] * dx + I[4] * dy + I[5]
            if wy < YW:                                 # wall
                u, v = (wx - WX) / LQ - .5, (wy - WY) / LQ - .5
                l = 0.0
                if 0 <= u < vw - 1 and 0 <= v < vh - 1:
                    i, j = int(u), int(v)
                    f, g = u - i, v - j
                    l = (V[j, i] * (1 - f) + V[j, i + 1] * f) * (1 - g) + (V[j + 1, i] * (1 - f) + V[j + 1, i + 1] * f) * g
                a = .30 * U[int(wy * 1.1 + 9000) % th, int(wx * 1.1 + 9000) % tw]
                k = (YW - wy) / 26.0
                if k < 1:                               # dark joint between wall and board
                    a *= .35 + .65 * k
                am = amb * wall
                D[y, x, 0] = a * (l * WARM[0] + am * COOL[0])
                D[y, x, 1] = a * (l * WARM[1] + am * COOL[1])
                D[y, x, 2] = a * (l * WARM[2] + am * COOL[2])
                continue
            u, v = (wx - LX) / LQ - .5, (wy - LY) / LQ - .5
            l = s = 0.0
            if 0 <= u < ew - 1 and 0 <= v < eh - 1:
                i, j = int(u), int(v)
                f, g = u - i, v - j
                l = (E[j, i] * (1 - f) + E[j, i + 1] * f) * (1 - g) + (E[j + 1, i] * (1 - f) + E[j + 1, i + 1] * f) * g
                s = (F[j, i] * (1 - f) + F[j, i + 1] * f) * (1 - g) + (F[j + 1, i] * (1 - f) + F[j + 1, i + 1] * f) * g
            bx, by = wx - X0, wy - Y0
            tx = T[int(wy * .8 + 5000) % th, int(wx * .8 + 5000) % tw]
            o = max(max(-bx, bx - S), max(-by, by - S))
            a, am = .022 * tx, amb * .35
            if o < 14 + e0:
                am = amb
                if o > 0:                               # a worn edge of dark wood with a lighter bevel
                    a = .050 * tx + (.10 if 9.5 < o < 12.5 else 0.0)
                else:
                    fx, fy = min(max(bx, 0.0), S - 1e-6) / SQ, min(max(by, 0.0), S - 1e-6) / SQ
                    i, j = int(fx), int(fy)
                    p, q = (fx - i) * SQ, (fy - j) * SQ
                    lt, dk = .43, .066
                    a = dk if (i + j) % 2 else lt
                    b = lt if (i + j) % 2 else dk
                    m = min(min(p, SQ - p), min(q, SQ - q))
                    if m < e0:
                        a = a * (.5 + .5 * m / e0) + b * (.5 - .5 * m / e0)
                    a *= tone[j, i] * tx
                    l += hot[j, i]
                s *= .115
            else:
                s *= .03
            D[y, x, 0] = a * (l * WARM[0] + am * COOL[0]) + s * WARM[0]
            D[y, x, 1] = a * (l * WARM[1] + am * COOL[1]) + s * WARM[1]
            D[y, x, 2] = a * (l * WARM[2] + am * COOL[2]) + s * WARM[2]


@jit
def _piece(D, S, M, wt, amb, alpha):
    """a piece in its light: S = pictures t l r b f a, alpha, keyline; wt = power of the five flames' lights, sixth = keyline"""
    h, w = S.shape[0], S.shape[1]
    H_, W_ = D.shape[0], D.shape[1]
    x0, x1, y0, y1 = 1e9, -1e9, 1e9, -1e9
    for sx in (0.0, float(w)):
        for sy in (0.0, float(h)):
            x = M[0, 0] * sx + M[0, 1] * sy + M[0, 2]
            y = M[1, 0] * sx + M[1, 1] * sy + M[1, 2]
            x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    ia, ib, ic, id_ = M[1, 1] / det, -M[0, 1] / det, -M[1, 0] / det, M[0, 0] / det
    c = np.zeros(8, np.float32)
    for y in range(max(0, int(y0) - 1), min(H_, int(y1) + 2)):
        for x in range(max(0, int(x0) - 1), min(W_, int(x1) + 2)):
            dx, dy = x + .5 - M[0, 2], y + .5 - M[1, 2]
            u, v = ia * dx + ib * dy - .5, ic * dx + id_ * dy - .5
            if u < 0 or v < 0 or u >= w - 1 or v >= h - 1:
                continue
            i, j = int(u), int(v)
            f, g = u - i, v - j
            k0, k1, k2, k3 = (1 - f) * (1 - g), f * (1 - g), (1 - f) * g, f * g
            a = S[j, i, 6] * k0 + S[j, i + 1, 6] * k1 + S[j + 1, i, 6] * k2 + S[j + 1, i + 1, 6] * k3
            if a < .003:
                continue
            for q in range(8):
                c[q] = S[j, i, q] * k0 + S[j, i + 1, q] * k1 + S[j + 1, i, q] * k2 + S[j + 1, i + 1, q] * k3
            l = c[0] * wt[0] + c[1] * wt[1] + c[2] * wt[2] + c[3] * wt[3] + c[4] * wt[4] + c[7] * wt[5]
            m = c[5] * amb + c[7] * wt[6]
            a *= alpha
            D[y, x, 0] = D[y, x, 0] * (1 - a) + alpha * (l * WARM[0] + m * COOL[0])
            D[y, x, 1] = D[y, x, 1] * (1 - a) + alpha * (l * WARM[1] + m * COOL[1])
            D[y, x, 2] = D[y, x, 2] * (1 - a) + alpha * (l * WARM[2] + m * COOL[2])


def aff(sx, sy, x, y, rot=0.0, shear=0.0, ox=0.0, oy=0.0):
    """source point (ox, oy) goes to (x, y); scale, then shear, then rotation"""
    c, s = math.cos(rot), math.sin(rot)
    a, b, d, e = sx, -shear * sy, 0.0, sy
    m00, m01, m10, m11 = c * a - s * d, c * b - s * e, s * a + c * d, s * b + c * e
    return np.array([[m00, m01, x - m00 * ox - m01 * oy], [m10, m11, y - m10 * ox - m11 * oy]], np.float64)


def load(p):
    return (cv2.imread(str(p), -1).astype(np.float32) / 65535) ** 2 * 4


class Pieces:
    GAIN = dict(w=dict(t=1.1, l=1.45, r=1.45, b=1.2, f=1.35, a=1.85), b=dict(t=1.2, l=1.5, r=1.5, b=1.6, f=1.0, a=1.7))
    WAX = dict(w=.80, b=.075)                           # the flame shines a little way into the top of a piece, as into a candle

    def __init__(self):
        self.s, self.top = {}, {}
        for c in "wb":
            for k in KIND.values():
                p = plan.BUILD / f"sprites/{c}_{k}"
                a = cv2.imread(f"{p}_m.png", -1).astype(np.float32) / 255
                fx, fy, U, top = np.load(f"{p}.npy")
                L = [np.minimum(load(f"{p}_{n}.png"), 3.0) * self.GAIN[c][n] for n in "tlrbfa"]
                y = (np.arange(a.shape[0]) - (fy - top * U * .9613)) / U
                L[0] = L[0] + self.WAX[c] * np.exp(-np.maximum(0, y) / .19)[:, None].astype(np.float32)
                m = int(.05 * U)
                a, *L = (cv2.copyMakeBorder(v, m, m, m, m, cv2.BORDER_CONSTANT, value=0) for v in (a, *L))
                fx, fy = fx + m, fy + m
                d = cv2.distanceTransform((a < .5).astype(np.uint8), cv2.DIST_L2, 5)
                w = (.024 if c == "b" else .019) * U
                o = np.clip(w - d + .5, 0, 1).astype(np.float32) * (1 - a)               # a line round the piece: light on black, dark on white
                S = np.dstack([v * a for v in L] + [a + o, o * (1.0 if c == "b" else 0.0)]).astype(np.float32)
                lev = []
                for _ in range(3):
                    lev.append((np.ascontiguousarray(S), fx, fy, U))
                    h, w_ = S.shape[0] // 2 * 2, S.shape[1] // 2 * 2
                    S = np.dstack([cv2.resize(S[:h, :w_, q], (w_ // 2, h // 2), interpolation=cv2.INTER_AREA) for q in range(8)])
                    fx, fy, U = fx / 2, fy / 2, U / 2
                self.s[c, k], self.top[k] = lev, top

    def draw(self, D, c, k, x, y, px, wt, amb, alpha=1.0, rot=0.0, shear=0.0, pivot=0.0):
        lev = self.s[c, k]
        q = 0
        while q < 2 and lev[q + 1][3] >= px * .95:
            q += 1
        S, fx, fy, U = lev[q]
        _piece(D, S, aff(px / U, px / U, x + pivot * px, y, rot, shear, ox=fx + pivot * U, oy=fy), wt, amb, alpha)


def tile(seed, parts, n=1024):
    r = np.random.default_rng(seed)
    a = np.zeros((n, n), np.float32)
    for sx, sy, k in parts:
        q = cv2.GaussianBlur(np.tile(r.normal(0, 1, (n, n)).astype(np.float32), (3, 3)), (0, 0), sigmaX=sx, sigmaY=sy)[n:2 * n, n:2 * n]
        a += k * (q - q.mean()) / q.std()
    return a / a.std()


class Table:
    HL = .98 * SQ                                       # how high above the board the flames burn, for the light

    def __init__(self):
        self.moves, self.final = plan.game()
        self.pc = Pieces()
        self.wood = np.clip(1 + .085 * tile(3, ((1, 1, .4), (22, 1.6, .8), (60, 3, .8), (90, 40, .7))), .6, 1.4).astype(np.float32)
        self.plaster = np.clip(1 + .10 * tile(4, ((1, 1, .35), (6, 5, .5), (40, 34, 1.0), (120, 110, 1.0))), .6, 1.4).astype(np.float32)
        self.E, self.F = (np.zeros((LH // LQ, LW // LQ), np.float32) for _ in range(2))
        self.V8 = np.zeros((WH // 8, WW // 8), np.float32)
        self.sil = {k: cv2.imread(str(plan.BUILD / f"sprites/sil_{k}.png"), 0).astype(np.float32) / 255 for k in KIND.values()}
        self.t = [plan.t_of(m["land"]) for m in self.moves]
        self.deaths = [(self.t[i], m["before"][m["cap"]], m["cap"], i) for i, m in enumerate(self.moves) if m["cap"] is not None]
        self.falls = [(q[0], q[1], q[2], self.side(self.moves[q[3]])) for q in self.deaths] + [(plan.t_of(plan.RESIGN), "K", chess.G1, 1)]
        self.track()

    def track(self):
        """follow every piece through the game: id by square before each ply; the hero is one of them"""
        ids = {s: k for k, s in enumerate(sorted(self.moves[0]["before"]))}
        self.ids = []
        self.hero = ids[chess.D7]
        self.king = ids[chess.E1]
        for m in self.moves:
            self.ids.append(dict(ids))
            if m["cap"] is not None:
                ids.pop(m["cap"])
            if m["rook"]:
                ids[m["rook"][1]] = ids.pop(m["rook"][0])
            ids[m["b"]] = ids.pop(m["a"])
        self.ids.append(dict(ids))
        for s, n in {"d5": 4, "c4": 56, "c3": 64, "c2": 70}.items():
            assert self.ids[n][chess.parse_square(s)] == self.hero, (s, n)

    def dur(self, i):
        gap = self.t[i] - (self.t[i - 1] if i else -9)
        return min(.36, gap * .78)

    def state(self, t):
        k = 0
        while k < len(self.moves) and self.t[k] <= t:
            k += 1
        pos = self.moves[k - 1]["after"] if k else self.moves[0]["before"]
        if k < len(self.moves) and t > self.t[k] - self.dur(k):
            return pos, k, (t - (self.t[k] - self.dur(k))) / self.dur(k)
        return pos, None, 0.0

    def alive(self, t):
        return 32 - sum(q[0] <= t for q in self.deaths)

    def where(self, m, u):
        (xa, ya), (xb, yb) = sq_xy(m["a"]), sq_xy(m["b"])
        e = io(u, 2.3)
        far = math.hypot(xb - xa, yb - ya) / SQ
        return xa + (xb - xa) * e, ya + (yb - ya) * e, 4 * e * (1 - e) * (.50 if m["piece"] in "nN" else .14 + .03 * far)

    def speed(self, t):
        """px per second of the piece that moves now"""
        _, k, u = self.state(t)
        if k is None:
            return 0.0
        a, b = self.where(self.moves[k], clamp(u - .04)), self.where(self.moves[k], clamp(u + .04))
        return math.hypot(b[0] - a[0], b[1] - a[1] - (b[2] - a[2]) * SQ) / (.08 * self.dur(k))

    def scene(self, t, resign=0.0):
        """everything that stands or falls at time t"""
        pos, k, u = self.state(t)
        ids = self.ids[k if k is not None else sum(q <= t for q in self.t)]
        out = []
        for s, p in pos.items():
            x, y = sq_xy(s)
            q = dict(x=x, y=y, z=0.0, p=p, id=ids[s], vx=0.0, vy=0.0, tip=0.0, side=1, order=y, on=1.0)
            if k is not None:
                m = self.moves[k]
                if s == m["a"]:
                    q["x"], q["y"], q["z"] = self.where(m, u)
                    a, b = self.where(m, clamp(u - .04)), self.where(m, clamp(u + .04))
                    q["vx"], q["vy"] = (b[0] - a[0]) / (.08 * self.dur(k)), (b[1] - a[1]) / (.08 * self.dur(k))
                    q["order"] = 1e6
                elif m["rook"] and s == m["rook"][0]:
                    xb, _ = sq_xy(m["rook"][1])
                    q["x"] = x + (xb - x) * io(clamp(u * 1.25 - .25), 2.3)
                elif s == m["cap"]:
                    q["tip"] = .10 * clamp((u - .84) / .16)
                    q["on"] = 1 - clamp((u - .80) / .20) * .7                            # it ducks before the blow
                    q["side"] = self.side(m)
            if resign > 0 and p == "K":                 # White lays his king down
                e = resign - .85                        # it meets the board at .85, one small bounce, and the flame is out
                q["tip"], q["side"], q["on"] = in3(clamp(resign / .85)) * 1.02 - (.085 * abs(math.sin(math.pi * e / .34)) * math.exp(-e * 3.2) if 0 < e < 1.02 else 0), 1, 1 - clamp((resign - .82) / .10)
                q["vx"] = 2600.0 * clamp(resign / .85) ** 2 * (resign < .85)
            out.append(q)
        for td, p, s, i in self.deaths:                 # just captured: pushed over, dark
            v = (t - td) / .36
            if 0 <= v < 1:
                x, y = sq_xy(s)
                out.append(dict(x=x, y=y, z=0.0, p=p, id=self.ids[i][s], vx=0.0, vy=0.0, tip=.10 + .90 * v, side=self.side(self.moves[i]), order=y - .3, on=.3 * (1 - clamp(v / .22)), fade=1 - in3(v) ** .8))
        return out

    @staticmethod
    def side(m):
        (xa, _), (xb, _) = sq_xy(m["a"]), sq_xy(m["b"])
        return 1 if xb > xa or (xb == xa and chess.square_file(m["b"]) < 4) else -1

    def wall(self, t, L, n, amp=1.0, sweeps=()):
        """light on the wall; a piece that has just died throws its shadow there once more, large, and it falls.
        sweeps = shadows that only pass by: (u 0..1, kind, x from, x to)"""
        _wall(self.V8, L, n, self.HL)
        V = cv2.resize(self.V8, (WW // LQ, WH // LQ), interpolation=cv2.INTER_LINEAR)
        y, x = self.__dict__.setdefault("_g", np.mgrid[:WH // LQ, :WW // LQ].astype(np.float32))
        for td, p, s, side in self.falls:
            u = (t - td + .02) / (.62 if p != "K" else .95)
            if 0 <= u < 1 and amp > 0:
                k = KIND[p.lower()]
                m = self.sil[k]
                xs, _ = sq_xy(s)
                xc = 205.0 if xs < 528 else 868.0       # beside the counter, on the side of the blow
                a = amp * min(1.0, u * 14) * (1 - u) ** 1.5
                size = 640.0 / 1.95 / 300 * (1.0 if k in ("queen", "king") else 1.10 if k != "pawn" else 1.35)
                th = side * 1.15 * u ** 2.0
                z = size / LQ
                M = aff(z, z, (xc - WX) / LQ, (YW + 60 - WY) / LQ, th, ox=m.shape[1] / 2, oy=m.shape[0])
                q = cv2.warpAffine(m, M[:2], (V.shape[1], V.shape[0]), flags=cv2.INTER_AREA)
                q = cv2.GaussianBlur(q, (0, 0), 1.6 + 7 * u)
                d2 = ((x * LQ + WX - xc) / 620) ** 2 + ((y * LQ + WY - (YW - 330)) / 520) ** 2
                V = V * (1 - .75 * a * q) + a * 1.25 / (1 + d2 * 1.9) ** 1.7 * (1 - .965 * q)
        for u, k, xa, xb in sweeps:
            m = self.sil[k]
            xc = xa + (xb - xa) * ease(u)
            a = math.sin(math.pi * u) ** .8
            z = 640.0 / 1.95 / 300 * (1.0 if k in ("queen", "king") else 1.12) / LQ
            M = aff(z, z, (xc - WX) / LQ, (YW + 60 - WY) / LQ, .05 * math.sin(u * 9), ox=m.shape[1] / 2, oy=m.shape[0])
            q = cv2.GaussianBlur(cv2.warpAffine(m, M[:2], (V.shape[1], V.shape[0]), flags=cv2.INTER_AREA), (0, 0), 2.6)
            d2 = ((x * LQ + WX - xc) / 620) ** 2 + ((y * LQ + WY - (YW - 330)) / 520) ** 2
            V = V * (1 - .75 * a * q) + a * .72 / (1 + d2 * 1.9) ** 1.7 * (1 - .965 * q)
        return V

    def draw(self, D, t, cam, amb=.12, power=1.0, wind=None, lit=None, flick=.11, flames=True, hero=1.8, fire=1.0, resign=0.0, flare=1.0, wall=.12, others=1.0, sweeps=()):
        """lit(id, x, y) -> 0..1: how far that flame burns yet;  wind(x) -> (lean, how much a gust blows the flame down)"""
        ps = self.scene(t, resign)
        n = len(ps)
        L, B = np.zeros((n, 5)), np.zeros((n, 4))
        for j, q in enumerate(ps):
            k = KIND[q["p"].lower()]
            h = q["id"] == self.hero
            f = 1 + flick * (.6 * FR._n1(t * 3.1, q["id"] + .5) + .4 * FR._n1(t * 8.3, q["id"] + 40.5))
            q["wind"], low = wind(q["x"]) if wind else (0.0, 0.0)
            q["pow"] = power * f * q["on"] * (hero if h else others) * (1 - .74 * low) * (lit(q["id"], q["x"], q["y"]) if lit else 1.0)
            q["kind"], q["c"] = k, "w" if q["p"].isupper() else "b"
            top = self.pc.top[k]
            L[j] = q["x"], q["y"] - q["z"] * SQ * .5, .62 * q["pow"], j, (top * 1.02 + .22) * SQ
            B[j] = q["x"], q["y"], .30 * SQ * (1.0 if k == "pawn" else 1.12), top * 1.1 * SQ * (0 if q["tip"] > .2 else 1)
        _light(self.E, self.F, L, B, n, n, self.HL)
        V = self.wall(t, L, n, flare, sweeps)
        b = np.linalg.inv(cam.mat())
        I = np.array([b[0, 0], b[0, 1], cam.x, b[1, 0], b[1, 1], cam.y, cam.px, cam.py])
        tone, hot = np.ones((8, 8)), np.zeros((8, 8))
        last = [i for i in range(len(self.moves)) if self.t[i] <= t]
        if last:
            m = self.moves[last[-1]]
            for s in (m["a"], m["b"]):                  # the last move: its two squares glow a little
                x, y = cell(s)
                hot[y, x] = (.16 * math.exp(-(t - self.t[last[-1]]) / .55) + .07) * min(1.0, power)
        _scene(D, cv2.GaussianBlur(self.E, (0, 0), 1.0), self.F, V, self.wood, self.plaster, I, amb, cam.z, tone, hot, wall)
        px = PX * cam.z
        lean = lambda x: .085 * (x - cam.lx) / 540 * min(1.3, cam.z)
        for j in sorted(range(n), key=lambda i: ps[i]["order"]):
            q = ps[j]
            wt = np.zeros(7)
            wt[0] = .62 * q["pow"]
            for i, r in enumerate(ps):                  # light of the others: from the left, the right, behind, in front
                if i == j or r["pow"] < .01:
                    continue
                dx, dy = (r["x"] - q["x"]) / SQ, (r["y"] - q["y"]) / SQ
                d2 = dx * dx + dy * dy
                if d2 > 14:
                    continue
                e = .62 * r["pow"] / (.45 + d2)
                d = math.sqrt(d2) + 1e-6
                wt[1] += e * max(0, -dx / d)
                wt[2] += e * max(0, dx / d)
                wt[3] += e * max(0, -dy / d)
                wt[4] += e * max(0, dy / d) * .8
            wt[5] = .05 + .06 * min(2.0, wt[1:5].sum()) + .05 * q["pow"]
            wt[6] = .035 + .20 * amb
            x, y = cam.pt(q["x"], q["y"] - q["z"] * SQ)
            s = q["side"]
            e = q["tip"] ** 2 * .6 + q["tip"] * .4
            am = amb * (1 + 1.9 * clamp((resign - .45) / .4)) if q["p"] == "K" and resign > 0 else amb                       # the fallen king stays visible without his flame
            self.pc.draw(D, q["c"], q["kind"], x + s * e * .62 * SQ * cam.z, y + (.30 * e * e - .05 * e) * SQ * cam.z, px * (1 + .07 * q["z"]), wt, am, q.get("fade", 1.0),
                         cam.rot + s * 1.45 * e, lean(q["x"]) if not q["tip"] else 0.0, pivot=s * .30 if q["tip"] else 0.0)
            q["wick"] = self.tip(q, x, y, cam)
        if flames:
            self.flames(D, ps, t, cam, hero, fire)
        return ps

    def tip(self, q, x, y, cam):
        """screen place of a piece's wick"""
        top = self.pc.top[q["kind"]] * .9613 + (.09 if q["kind"] != "knight" else .06)
        px = PX * cam.z
        s, e = q["side"], q["tip"] ** 2 * .6 + q["tip"] * .4
        a = cam.rot + s * 1.45 * e
        if q["tip"]:                                    # the piece turns about its rim
            x, y = x + s * e * .62 * SQ * cam.z + s * .30 * px * (1 - math.cos(a)), y + (.30 * e * e - .05 * e) * SQ * cam.z - s * .30 * px * math.sin(a)
        x, y = x + math.sin(a) * top * px, y - math.cos(a) * top * px
        if not q["tip"]:
            x += .085 * (q["x"] - cam.lx) / 540 * min(1.3, cam.z) * top * px
        return x - (.02 * px if q["kind"] == "knight" else 0), y

    def flames(self, D, ps, t, cam, hero, fire):
        for q in sorted(ps, key=lambda q: q["id"] == self.hero):
            if q["pow"] < .02:
                continue
            h = q["id"] == self.hero
            x, y = q["wick"]
            g = max(.15, min(1.35, q["pow"] / (hero if h else 1.0)))
            hh = SQ * cam.z * .365 * (.42 + .58 * g) * (2.05 * fire if h else 1.0)
            lean = float(np.clip(q["wind"] - q["vx"] / 5200.0 + .05 * math.sin(t * 2.1 + q["id"]), -1.0, 1.0))
            FR.flame(D, x, y + hh * .06, hh, hh * (.160 if h else .172), lean, t, float(q["id"] % 17), .85 * min(1.0, g + .2), .35 if cam.z > 1.4 else 0.0, 1.0 if h else 0.0)
            r = SQ * cam.z * (1.55 * fire if h else .80)
            k = (.23 if h else .060) * g
            FR.glow(D, x, y - hh * .35, r, 1.35 * k, (.46 if h else .54) * k, (.07 if h else .12) * k)
