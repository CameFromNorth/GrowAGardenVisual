"""The board: flat, from the front, photographed pieces standing on it, seen from White's side; big type stands behind it."""
import math

import chess
import cv2
import numba as nb
import numpy as np

import plan
from strands import walk
from draw import H, KIND, W, Pieces, _bil, _box, aff, ink, jit

SQ, X0, Y0 = plan.SQ, plan.BX, plan.BY                   # the layout at zoom 1
PX = SQ * 1.10                                          # pixels per unit of the pieces
FOOT = .835                                             # where in its square a piece stands
WHITE_SQ, GREY_SQ, WALL = .60, .098, .86                # paper white and a deep grey that black pieces with a light keyline stand out from

ease = lambda u: u * u * (3 - 2 * u)
clamp = lambda u: min(1.0, max(0.0, u))
out3 = lambda u: 1 - (1 - clamp(u)) ** 3
out5 = lambda u: 1 - (1 - clamp(u)) ** 5
in3 = lambda u: clamp(u) ** 3


def io(u, p=2.6):
    u = clamp(u)
    return u ** p / (u ** p + (1 - u) ** p)


def sq_xy(s):
    """foot point of a square (world px); White sits at the bottom: a8 is top left"""
    return X0 + (chess.square_file(s) + .5) * SQ, Y0 + (7 - chess.square_rank(s) + FOOT) * SQ


def cell(s):
    return chess.square_file(s), 7 - chess.square_rank(s)


# ---- camera ---------------------------------------------------------------------------------------------------------------
class Cam:
    def __init__(self, x=W / 2, y=H / 2, z=1.0, rot=0.0, px=W / 2, py=H / 2, lx=None):
        self.x, self.y, self.z, self.rot, self.px, self.py = x, y, z, rot, px, py
        self.lx = x if lx is None else lx               # the pieces lean away from this file

    def mat(self):
        """world -> screen, 3 x 3"""
        c, s = math.cos(self.rot) * self.z, math.sin(self.rot) * self.z
        return np.array([[c, -s, self.px - c * self.x + s * self.y], [s, c, self.py - s * self.x - c * self.y], [0, 0, 1.0]])

    def pt(self, x, y):
        c, s = math.cos(self.rot) * self.z, math.sin(self.rot) * self.z
        dx, dy = x - self.x, y - self.y
        return self.px + c * dx - s * dy, self.py + s * dx + c * dy

    def inv(self):
        c, s = math.cos(self.rot) / self.z, math.sin(self.rot) / self.z
        return np.array([c, s, self.x, -s, c, self.y, self.px, self.py], np.float64)


# ---- wall and squares -----------------------------------------------------------------------------------------------------
@jit
def _wall(R, G, T, I, lum):
    h, w = R.shape
    th, tw = T.shape
    for y in range(h):
        for x in range(w):
            dx, dy = x + .5 - I[6], y + .5 - I[7]
            wx, wy = I[0] * dx + I[1] * dy + I[2], I[3] * dx + I[4] * dy + I[5]
            i, j = int(wx * .5 + 4096) % tw, int(wy * .5 + 4096) % th
            v = lum * T[j, i] * (1.06 - .16 * (wx / 1080.0 - .15) ** 2 - .10 * (wy / 1920.0 - .12) ** 2)
            R[y, x] = v
            G[y, x] = v


@jit
def _plate(R, G, T, I, z, white, grey, line_, tone, red, x0, y0, sq):
    """squares with anti-aliased edges, a hairline round them, and the shadow the plate throws on the wall"""
    h, w = R.shape
    th, tw = T.shape
    e = .5 / z
    S = 8 * sq
    for y in range(h):
        for x in range(w):
            dx, dy = x + .5 - I[6], y + .5 - I[7]
            bx, by = I[0] * dx + I[1] * dy + I[2] - x0, I[3] * dx + I[4] * dy + I[5] - y0
            if bx < -60 or by < -60 or bx > S + 60 or by > S + 60:
                continue
            ox, oy = max(-bx, bx - S), max(-by, by - S)
            d = max(ox, oy)
            if d > 3 + e:                               # shadow on the wall
                qx, qy = max(0.0, max(-(bx - 7), bx - 7 - S)), max(0.0, max(-(by - 13), by - 13 - S))
                q = math.sqrt(qx * qx + qy * qy)
                s = 1 - .34 * math.exp(-(q / 17.0) ** 2) - .20 * math.exp(-(q / 5.0) ** 2)
                R[y, x] *= s
                G[y, x] *= s
                continue
            fx, fy = min(max(bx, 0.0), S - 1e-6) / sq, min(max(by, 0.0), S - 1e-6) / sq
            i, j = int(fx), int(fy)
            u, v = (fx - i) * sq, (fy - j) * sq
            a = grey if (i + j) % 2 else white
            b = white if (i + j) % 2 else grey
            m = min(min(u, sq - u), min(v, sq - v))
            c = a * tone[j, i]
            if m < e:                                   # blend with the neighbour across the edge
                c = c * (.5 + .5 * m / e) + b * (.5 - .5 * m / e)
            tx, ty = int(bx * .5 + 5000) % tw, int(by * .5 + 5000) % th
            c *= T[ty, tx] * (1.05 - .085 * bx / S - .055 * by / S)
            r, g = c, c
            k = red[j, i]
            if k > 0:
                r, g = c + k * (.60 - c), c + k * (.012 - c)
            if d > 0:
                k = min(1.0, max(0.0, (3 - d) / (2 * e) + .5))
                k0 = min(1.0, d / (2 * e))
                r, g = r * (1 - k0) + line_ * k0, g * (1 - k0) + line_ * k0
                R[y, x] = R[y, x] * (1 - k) + r * k
                G[y, x] = G[y, x] * (1 - k) + g * k
            else:
                R[y, x], G[y, x] = r, g


@jit
def _accum(PA, AA, P, A, M, wt):
    from_h, from_w = A.shape
    x0, x1, y0, y1 = _box(from_h, from_w, M, PA.shape[0], PA.shape[1])
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    ia, ib, ic, id_ = M[1, 1] / det, -M[0, 1] / det, -M[1, 0] / det, M[0, 0] / det
    for y in range(y0, y1):
        for x in range(x0, x1):
            dx, dy = x + .5 - M[0, 2], y + .5 - M[1, 2]
            sx, sy = ia * dx + ib * dy - .5, ic * dx + id_ * dy - .5
            a = _bil(A, sx, sy)
            if a > .002:
                AA[y, x] += a * wt
                PA[y, x] += _bil(P, sx, sy) * wt
    return x0, x1, y0, y1





@jit
def _flush(R, G, PA, AA, x0, x1, y0, y1, alpha):
    for y in range(y0, y1):
        for x in range(x0, x1):
            a = min(1.0, AA[y, x]) * alpha
            if a > 0:
                R[y, x] = R[y, x] * (1 - a) + PA[y, x] * alpha
                G[y, x] = G[y, x] * (1 - a) + PA[y, x] * alpha
            AA[y, x] = 0
            PA[y, x] = 0


def noise_tile(seed, n=1024):
    r = np.random.default_rng(seed)
    a = np.zeros((n, n), np.float32)
    for s, k in ((.8, .35), (3, .30), (14, .6), (60, 1.0)):
        q = cv2.GaussianBlur(np.tile(r.normal(0, 1, (n, n)).astype(np.float32), (2, 2)), (0, 0), s)[n // 2:n // 2 + n, n // 2:n // 2 + n] if s < 20 else \
            cv2.resize(cv2.GaussianBlur(np.tile(r.normal(0, 1, (n // 8, n // 8)).astype(np.float32), (3, 3)), (0, 0), s / 8)[n // 8:n // 4, n // 8:n // 4], (n, n), interpolation=cv2.INTER_CUBIC)
        a += k * (q - q.mean()) / q.std()
    return a / a.std()


class Board:
    def __init__(self):
        self.moves, self.final = plan.game()
        self.pc = Pieces()
        self.wall = (1 + .007 * noise_tile(3)).astype(np.float32)
        self.paper = (1 + .006 * noise_tile(4)).astype(np.float32)
        self.PA, self.AA = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        self.t = [plan.t_of(m["land"]) for m in self.moves]

    # ---- the position at time t: list of (foot x, foot y, colour, kind, dict)
    def dur(self, i):
        gap = self.t[i] - (self.t[i - 1] if i else -9)
        if self.moves[i]["ply"] == 33:
            return self.t[i] - plan.t_of(self.moves[i]["land"] - plan.STEPS_R)
        return self.t[i] - plan.t_of(self.moves[i]["land"] - plan.STEPS) if i == plan.KEY else min(.42, gap * .78)

    def state(self, t):
        """(position before the ply in the air or standing, index of that ply or None, its progress 0..1)"""
        k = 0
        while k < len(self.moves) and self.t[k] <= t:
            k += 1
        pos = self.moves[k - 1]["after"] if k else self.moves[0]["before"]
        if k < len(self.moves) and t > self.t[k] - self.dur(k):
            if self.moves[k]["ply"] in (31, 33):        # the walks run on the pulses of the song
                n = plan.STEPS if self.moves[k]["ply"] == 31 else plan.STEPS_R
                return pos, k, min(1.0, max(0.0, (plan.b_of(t) - self.moves[k]["land"] + n) / n))
            return pos, k, (t - (self.t[k] - self.dur(k))) / self.dur(k)
        return pos, None, 0.0

    def where(self, m, u):
        """foot of the moving piece and its height above the board"""
        (xa, ya), (xb, yb) = sq_xy(m["a"]), sq_xy(m["b"])
        if m["ply"] in (31, 33):                          # the two walks: no jump, one square a pulse
            e = walk(u, plan.STEPS if m["ply"] == 31 else plan.STEPS_R)
            return xa + (xb - xa) * e, ya + (yb - ya) * e, 0.0
        e = io(u, 2.3)
        far = math.hypot(xb - xa, yb - ya) / SQ
        jump = .50 if m["piece"] in "nN" else .16 + .03 * far
        z = 4 * e * (1 - e) * jump
        return xa + (xb - xa) * e, ya + (yb - ya) * e, z

    def draw(self, R, G, t, cam, back=None, white=WHITE_SQ, grey=GREY_SQ, dark=False, under=None):
        """back(R, G, cam): what stands on the wall behind the board"""
        I = cam.inv()
        _wall(R, G, self.wall, I, .011 if dark else WALL)
        if back:
            back(R, G, cam)
        tone, red = np.ones((8, 8)), np.zeros((8, 8))
        pos, k, u = self.state(t)
        last = [i for i in range(len(self.moves)) if self.t[i] <= t]
        if last:                                        # the two squares of the last move, a shade darker
            m = self.moves[last[-1]]
            a = clamp((t - self.t[last[-1]]) / .08 + 1)
            if k is not None:
                a *= 1 - .7 * clamp(u * 2)
            sq = (m["a"], m["b"])
            for s, q in ((sq[0], .17), (sq[1], .17)):
                x, y = cell(s)
                tone[y, x] = 1 - q * a
            if sq[1] == m["b"]:                         # the light of the blow on the square, gone in a moment
                x, y = cell(m["b"])
                tone[y, x] += 1.5 * math.exp(-(t - self.t[last[-1]]) / .075)
        for q, b0, b1, *how in plan.RED:                      # the squares the story is about
            x, y = cell(chess.parse_square(q))
            red[y, x] = max(red[y, x], clamp((t - plan.t_of(b0) + .02) / .06) * clamp((plan.t_of(b1) - t) / .10) * (how[0] if how else 1.0))
        _plate(R, G, self.paper, I, cam.z, white, grey, .20 if dark else .03, tone, red, X0, Y0, SQ)
        if under:                                       # light that lies on the squares, under the pieces
            under(R, G, cam)
        items, mv = [], None
        for s, p in pos.items():
            x, y = sq_xy(s)
            if k is not None:
                m = self.moves[k]
                if s == m["a"]:
                    mv = (p, *self.where(m, u))
                    continue
                if m["rook"] and s == m["rook"][0]:
                    xb, yb = sq_xy(m["rook"][1])
                    e = io(clamp(u * 1.25 - .25), 2.3)
                    items.append((y - .1, x + (xb - x) * e, p, 1.0))
                    continue
                if s == m["cap"] and m["ply"] != 32:
                    e = clamp((u - .86) / .14)          # the capturing piece arrives: the other one starts to tip
                    items.append((y - .2, x, p, ("tip", e * .10, m)))
                    continue
            if p == "Q" and s == chess.B8:              # she is taken: she dissolves, b8 is empty until the knight lands
                e = clamp((plan.b_of(t) - plan.GONE[0]) / (plan.GONE[1] - plan.GONE[0]))
                if e > 0:
                    if e < 1:
                        items.append((y, x, p, ("ghost", ease(e))))
                    continue
            items.append((y, x, p, 1.0))
        b = plan.b_of(t)
        for p, qa, qb, b0 in plan.SPIRITS:              # the gifts come back as pale figures
            v = b - b0
            if 0 < v < 2.6:
                (xa, ya), (xb, yb) = sq_xy(chess.parse_square(qa)), sq_xy(chess.parse_square(qb))
                e = ease(clamp(v / 1.1))
                items.append((ya + (yb - ya) * e, xa + (xb - xa) * e, p, ("spirit", .80 * clamp(v / .10) * (1 - ease(clamp((v - (1.0 if p == "Q" else 1.4)) / (.5 if p == "Q" else 1.1)))))))
        for i in last:                                  # just captured: pushed over, behind the piece that took it
            if self.moves[i]["cap"] is not None and self.moves[i]["ply"] != 32 and t - self.t[i] < .34:
                m = self.moves[i]
                x, y = sq_xy(m["cap"])
                items.append((y - .3, x, m["before"][m["cap"]], ("fall", (t - self.t[i]) / .34, m)))
        px = PX * cam.z
        items.sort(key=lambda q: q[0])
        for y, x, p, a in items:
            if a == 1.0 or a[0] == "tip":
                self.pc.shadow(R, G, KIND[p.lower()], *cam.pt(x, y), px)
        if mv:
            p, x, y, z = mv
            self.pc.shadow(R, G, KIND[p.lower()], *cam.pt(x, y), px, lift=z)
        lean = lambda x: .085 * (x - cam.lx) / 540 * min(1.3, cam.z)
        since = t - self.t[last[-1]] if last else 9.0
        if last:
            hx, hy = sq_xy(self.moves[last[-1]]["b"])
            heavy = 1.0 if self.moves[last[-1]]["cap"] is None else 1.7
        for y, x, p, a in items:
            c = "w" if p.isupper() else "b"
            hop, sq = 0.0, 0.0
            if since < .30:                             # the piece lands with weight, its neighbours jump
                far = math.hypot(x - hx, y - hy) / SQ
                if far < .1:
                    sq = .13 * heavy ** .5 * math.exp(-since / .055) * math.cos(since * 26)
                else:
                    v = clamp((since - .012 * far) / .17)
                    hop = 4 * v * (1 - v) * .115 * heavy * math.exp(-far / 1.7) * SQ
            sx, sy = cam.pt(x, y - hop)
            if a == 1.0:
                self.pc.draw(R, G, c, KIND[p.lower()], sx, sy, px, 1.0, cam.rot, lean(x), squash=sq)
            elif a[0] == "spirit":
                self.pc.draw(R, G, c, KIND[p.lower()], sx, sy, px, a[1], cam.rot, lean(x))
            elif a[0] == "ghost":
                self.pc.draw(R, G, c, KIND[p.lower()], sx, sy - .35 * a[1] * SQ * cam.z, px, 1 - a[1], cam.rot, lean(x), squash=-.18 * a[1])
            elif a[0] == "tip":
                self._tip(R, G, a[1], a[2], p, c, sx, sy, px, cam, 1.0)
            else:
                self._tip(R, G, .10 + .90 * a[1], a[2], p, c, sx, sy, px, cam, 1 - in3(a[1]) ** .8)
        if mv:
            p, x, y, z = mv
            c, kind = "w" if p.isupper() else "b", KIND[p.lower()]
            du = 1 / plan.FPS / self.dur(k) * .55       # shutter
            (xa, ya, za), (xb, yb, zb) = self.where(self.moves[k], clamp(u - du / 2)), self.where(self.moves[k], clamp(u + du / 2))
            n = int(min(26, max(7, math.hypot(xb - xa, yb - ya - (zb - za) * SQ) * cam.z / 3.0)))      # one step every 3 px
            x0, x1, y0, y1 = W, 0, H, 0
            lev = self.pc.s[c, kind]
            q = 0
            while q < 3 and lev[q + 1][4] >= px * .95:
                q += 1
            P, A, fx, fy, U = lev[q]
            for j in range(n):
                xx, yy, zz = self.where(self.moves[k], clamp(u + du * (j / (n - 1) - .5)))
                sx, sy = cam.pt(xx, yy - zz * SQ)
                s = px / U * (1 + .07 * zz)
                b = _accum(self.PA, self.AA, P, A, aff(s, s, sx, sy, cam.rot, lean(xx), ox=fx, oy=fy), 1 / n)
                x0, x1, y0, y1 = min(x0, b[0]), max(x1, b[1]), min(y0, b[2]), max(y1, b[3])
            _flush(R, G, self.PA, self.AA, x0, x1, y0, y1, 1.0)

    def _tip(self, R, G, v, m, p, c, sx, sy, px, cam, alpha):
        """a captured piece is pushed over, away from the piece that takes it"""
        (xa, _), (xb, _) = sq_xy(m["a"]), sq_xy(m["b"])
        s = 1 if xb > xa or (xb == xa and chess.square_file(m["b"]) < 4) else -1
        e = v * v * .6 + v * .4
        if c == "b" and alpha < 1:
            c = "r"                                     # without the keyline, which would stay visible while the piece fades
        self.pc.draw(R, G, c, KIND[p.lower()], sx + s * e * .62 * SQ * cam.z, sy + (.30 * e * e - .05 * e) * SQ * cam.z, px, alpha,
                     cam.rot + s * 1.45 * e, pivot=(s * .30, 0.0))
