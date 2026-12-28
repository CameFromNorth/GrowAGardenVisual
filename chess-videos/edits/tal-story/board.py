"""The board: flat, seen straight from above, photographed pieces standing on it.  All places are in the 1920 x 1080 world; the camera brings in the scale K."""
import math

import chess
import cv2
import numba as nb
import numpy as np

import layout as L
from draw import H, K, KIND, W, Pieces, _bil, _box, aff, ink, jit

SQ, X0, Y0 = L.SQ, L.BX, L.BY                   # the layout at zoom 1
PX = SQ * 1.10                                          # pixels per unit of the pieces
RIM = 13.0                                              # the dark frame round the squares
FOOT = .835                                             # where in its square a piece stands
WHITE_SQ, GREY_SQ, WALL = .74, .092, .80                # paper white and a deep grey that black pieces with a light keyline stand out from

ease = lambda u: u * u * (3 - 2 * u)
clamp = lambda u: min(1.0, max(0.0, u))
out3 = lambda u: 1 - (1 - clamp(u)) ** 3
out5 = lambda u: 1 - (1 - clamp(u)) ** 5
in3 = lambda u: clamp(u) ** 3


def io(u, p=2.6):
    u = clamp(u)
    return u ** p / (u ** p + (1 - u) ** p)


def cell(s, flip):
    f, r = chess.square_file(s), chess.square_rank(s)
    return (7 - f, r) if flip else (f, 7 - r)


def sq_xy(s, flip):
    """foot point of a square"""
    i, j = cell(s, flip)
    return X0 + (i + .5) * SQ, Y0 + (j + FOOT) * SQ


# ---- camera ---------------------------------------------------------------------------------------------------------------
class Cam:
    def __init__(self, x=960., y=540., z=1.0, rot=0.0, px=960., py=540., lx=None):
        self.x, self.y, self.z, self.rot, self.px, self.py = x, y, z * K, rot, px * K, py * K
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
            v = lum * T[j, i] * (1.06 - .15 * (wx / 1920.0 - .22) ** 2 - .24 * (wy / 1080.0 - .30) ** 2)
            R[y, x] = v
            G[y, x] = v


@jit
def _plate(R, G, T, I, z, white, grey, line_, tone, red, x0, y0, sq, rim):
    """squares with anti-aliased edges, a hairline round them, and the shadow the plate throws on the wall"""
    h, w = R.shape
    th, tw = T.shape
    e = .5 / z
    S = 8 * sq
    for y in range(h):
        for x in range(w):
            dx, dy = x + .5 - I[6], y + .5 - I[7]
            bx, by = I[0] * dx + I[1] * dy + I[2] - x0, I[3] * dx + I[4] * dy + I[5] - y0
            if bx < -76 or by < -76 or bx > S + 76 or by > S + 76:
                continue
            ox, oy = max(-bx, bx - S), max(-by, by - S)
            d = max(ox, oy)
            if d > rim + e:                               # shadow on the wall
                qx, qy = max(0.0, max(-(bx - 6 + rim), bx - 6 - rim - S)), max(0.0, max(-(by - 14 + rim), by - 14 - rim - S))
                q = math.sqrt(qx * qx + qy * qy)
                s = 1 - .40 * math.exp(-(q / 22.0) ** 2) - .22 * math.exp(-(q / 6.0) ** 2)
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
            # stone, not paint: every square is cut from another place of the slab
            tx, ty = int(bx * .8 + 5000 + 137 * i + 311 * j) % tw, int(by * .8 + 5000 + 211 * i + 97 * j) % th
            n = T[ty, tx] - 1
            c = c * (1 + n * (1.0 if (i + j) % 2 == 0 else 7.0)) * (1.05 - .085 * bx / S - .055 * by / S)
            if m > e and m < e + 1.6:                   # a fine bevel
                c *= 1 + (.10 if min(u, v) == m else -.10)
            r, g = c, c
            k = red[j, i]
            if k > 0:
                r, g = c + k * (.60 - c), c + k * (.012 - c)
            if d > 0:
                k = min(1.0, max(0.0, (rim - d) / (2 * e) + .5))
                k0 = min(1.0, d / (2 * e))
                v = line_                               # a dark lacquered frame: light runs along its inner and outer edge
                q = (d - 2.0) / 1.1
                v += (.30 - .16 * bx / S - .10 * by / S) * math.exp(-q * q)
                q = (d - rim + 1.6) / 1.2
                v += (.14 if ox > oy and bx < 0 or oy >= ox and by < 0 else .0) * math.exp(-q * q)
                r, g = r * (1 - k0) + v * k0, g * (1 - k0) + v * k0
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
        self.pc = Pieces()
        self.wall = (1 + .009 * noise_tile(3)).astype(np.float32)
        self.paper = (1 + .010 * noise_tile(4)).astype(np.float32)
        self.PA, self.AA = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)

    def use(self, run):
        self.run, self.moves, self.flip = run, run.moves, run.flip
        self.t = [m["t"] for m in run.moves]

    # ---- the position at time t
    def dur(self, i):
        """how long the piece of move i is in the air"""
        gap = self.t[i] - (self.t[i - 1] if i else self.run.t0 - .1)
        return max(.12, min(.52 if self.moves[i]["emph"] in ("key", "sac", "mate") else .42, gap * .78))

    def state(self, t):
        """(position before the ply in the air or standing, index of that ply or None, its progress 0..1)"""
        k = 0
        while k < len(self.moves) and self.t[k] <= t:
            k += 1
        pos = self.moves[k - 1]["after"] if k else self.run.start
        if k < len(self.moves) and t > self.t[k] - self.dur(k):
            return pos, k, (t - (self.t[k] - self.dur(k))) / self.dur(k)
        return pos, None, 0.0

    def where(self, m, u):
        """foot of the moving piece and its height above the board"""
        (xa, ya), (xb, yb) = sq_xy(m["a"], self.flip), sq_xy(m["b"], self.flip)
        e = io(u, 2.3)
        far = math.hypot(xb - xa, yb - ya) / SQ
        jump = .50 if m["piece"] in "nN" else .16 + .03 * far
        z = 4 * e * (1 - e) * jump
        return xa + (xb - xa) * e, ya + (yb - ya) * e, z

    def back(self, R, G, dark, dx=0.0):
        """the wall behind everything"""
        _wall(R, G, self.wall, Cam(960 + dx, 540).inv(), .016 if dark else WALL)

    def draw(self, R, G, t, cam, dark=False, ghost=False):
        """ghost: a line that was not played: a blackboard instead of the board, the pieces that move are half there"""
        I = cam.inv()
        white, grey = (.115, .018) if ghost else (WHITE_SQ, GREY_SQ)
        tone, red = np.ones((8, 8)), np.zeros((8, 8))
        pos, k, u = self.state(t)
        last = [i for i in range(len(self.moves)) if self.t[i] <= t]
        if not last and self.run.prev and k is None:    # the move before the first one we see
            for s in self.run.prev:
                x, y = cell(s, self.flip)
                tone[y, x] = .83
        if last:                                        # the two squares of the last move, a shade darker
            m = self.moves[last[-1]]
            a = clamp((t - self.t[last[-1]]) / .08 + 1)
            if k is not None:
                a *= 1 - .7 * clamp(u * 2)
            sq = (m["a"], m["b"])
            for s in sq:
                x, y = cell(s, self.flip)
                tone[y, x] = 1 + (1.1 if ghost else -.19) * a
            if sq[1] == m["b"]:                         # the light of the blow on the square, gone in a moment
                x, y = cell(m["b"], self.flip)
                tone[y, x] += 1.5 * math.exp(-(t - self.t[last[-1]]) / .075)
            if m["check"] and t < self.t[last[-1]] + .75:                                   # check: his square glows
                x, y = cell(m["king"], self.flip)
                red[y, x] = .95 * (1 - ease(clamp((t - self.t[last[-1]] - .30) / .35))) * (1 - clamp(u * 2.5) if k is not None else 1)
            if m["emph"] == "sac":                      # given away: the square burns for a while
                x, y = cell(m.get("given", m["b"]), self.flip)
                red[y, x] = max(red[y, x], 1 - ease(clamp((t - self.t[last[-1]] - .9) / .5)))
            if m["mate"]:
                x, y = cell(m["king"], self.flip)
                red[y, x] = 1.0
        for q in self.run.marks:
            if q.get("type") == "square" and q["t0"] <= t < q["t1"]:
                x, y = cell(chess.parse_square(q["from"]), self.flip)
                red[y, x] = max(red[y, x], ease(clamp((t - q["t0"]) / .12)) * clamp((q["t1"] - t) / .2))
            elif q.get("type", "arrow") == "arrow" and not ghost and q["t0"] + .2 <= t < q["t1"]:       # what it points at
                x, y = cell(chess.parse_square(q["to"]), self.flip)
                red[y, x] = max(red[y, x], ease(clamp((t - q["t0"] - .2) / .12)) * clamp((q["t1"] - t) / .2))
        _plate(R, G, self.paper, I, cam.z, white, grey, .060 if dark else .020, tone, red, X0, Y0, SQ, RIM)
        if ghost:
            self.arrows(R, G, t, cam, ghost)
        items, mv = [], None
        for s, p in pos.items():
            x, y = sq_xy(s, self.flip)
            if k is not None:
                m = self.moves[k]
                if s == m["a"]:
                    mv = (p, *self.where(m, u))
                    continue
                if m["rook"] and s == m["rook"][0]:
                    xb, yb = sq_xy(m["rook"][1], self.flip)
                    e = io(clamp(u * 1.25 - .25), 2.3)
                    items.append((y - .1, x + (xb - x) * e, p, 1.0))
                    continue
                if s == m["cap"]:
                    e = clamp((u - .86) / .14)          # the capturing piece arrives: the other one starts to tip
                    items.append((y - .2, x, p, ("tip", e * .10, m)))
                    continue
            items.append((y, x, p, 1.0))
        for i in last:                                  # just captured: pushed over, behind the piece that took it
            if self.moves[i]["cap"] is not None and t - self.t[i] < .34:
                m = self.moves[i]
                x, y = sq_xy(m["cap"], self.flip)
                items.append((y - .3, x, m["before"][m["cap"]], ("fall", (t - self.t[i]) / .34, m)))
        px = PX * cam.z
        items.sort(key=lambda q: q[0])
        for y, x, p, a in items:
            if a == 1.0 or a[0] == "tip":
                self.pc.shadow(R, G, KIND[p.lower()], *cam.pt(x, y), px)
        if mv:
            p, x, y, z = mv
            self.pc.shadow(R, G, KIND[p.lower()], *cam.pt(x, y), px, lift=z)
        lean = lambda x: .070 * (x - cam.lx) / 540 * min(1.3, cam.z / K)
        ga = .62 if ghost else 1.0
        since = t - self.t[last[-1]] if last else 9.0
        if last:
            hx, hy = sq_xy(self.moves[last[-1]]["b"], self.flip)
            heavy = 2.0 if self.moves[last[-1]]["emph"] in ("sac", "mate") else 1.0 if self.moves[last[-1]]["cap"] is None else 1.7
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
                self.pc.draw(R, G, c, KIND[p.lower()], sx, sy, px, 1.0, cam.rot, lean(x), squash=sq, gain=.80 if ghost else 1.0)
            elif a[0] == "tip":
                self._tip(R, G, a[1], a[2], p, c, sx, sy, px, cam, 1.0)
            else:
                self._tip(R, G, .10 + .90 * a[1], a[2], p, c, sx, sy, px, cam, 1 - in3(a[1]) ** .8)
        if mv:
            p, x, y, z = mv
            c, kind = "w" if p.isupper() else "b", KIND[p.lower()]
            du = 1 / L.FPS / self.dur(k) * .55       # shutter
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
            _flush(R, G, self.PA, self.AA, x0, x1, y0, y1, ga)
        if not ghost:
            self.arrows(R, G, t, cam, ghost)

    def _tip(self, R, G, v, m, p, c, sx, sy, px, cam, alpha):
        """a captured piece is pushed over, away from the piece that takes it"""
        (xa, _), (xb, _) = sq_xy(m["a"], self.flip), sq_xy(m["b"], self.flip)
        s = 1 if xb > xa or (xb == xa and (xb < X0 + 4 * SQ)) else -1
        e = v * v * .6 + v * .4
        if c == "b" and alpha < 1:
            c = "r"                                     # without the keyline, which would stay visible while the piece fades
        self.pc.draw(R, G, c, KIND[p.lower()], sx + s * e * .62 * SQ * cam.z, sy + (.30 * e * e - .05 * e) * SQ * cam.z, px, alpha,
                     cam.rot + s * 1.45 * e, pivot=(s * .30, 0.0))

    def arrows(self, R, G, t, cam, ghost):
        """broad red arrows, drawn in one stroke, over the pieces; those of a line that was not played lie under them"""
        q = [(k["from"], k["to"], clamp((t - k["t0"]) / .30), clamp((k["t1"] - t) / .22), 1.0, False) for k in self.run.marks if k.get("type", "arrow") == "arrow" and k["t0"] <= t < k["t1"]]
        if ghost:                                       # every move of a line that was not played leaves a dashed trail
            last = [i for i in range(len(self.moves)) if self.t[i] - self.dur(i) <= t][-2:]
            for i in last:
                m = self.moves[i]
                q.append((chess.square_name(m["a"]), chess.square_name(m["b"]), clamp((t - self.t[i] + self.dur(i)) / self.dur(i)), 1.0 if i == last[-1] else .35, .62, True))
        for a, b, u, out, wd, dash in q:
            (i0, j0), (i1, j1) = cell(chess.parse_square(a), self.flip), cell(chess.parse_square(b), self.flip)
            e = out3(u)
            n = 64                                      # mask px per square
            m = 40
            ox, oy = min(i0, i1) * n - m, min(j0, j1) * n - m
            M = np.zeros(((abs(j1 - j0) + 1) * n + 2 * m, (abs(i1 - i0) + 1) * n + 2 * m), np.uint8)
            p0, p1 = np.array([(i0 + .5) * n - ox, (j0 + .5) * n - oy]), np.array([(i1 + .5) * n - ox, (j1 + .5) * n - oy])
            d = p1 - p0
            ln = float(np.hypot(*d))
            if ln < 1:
                continue
            d /= ln
            if not dash:                                # leave both pieces to be seen: from the edge of one to the edge of the other
                p0, p1 = p0 + d * .24 * n, p1 - d * .20 * n
                ln -= .44 * n
            s = np.array([-d[1], d[0]])
            end = p0 + d * (ln * e)
            head = min(.50 * n * wd ** .5, ln * e)
            hw, w0, w1 = .31 * n * wd ** .5, .070 * n * wd, .125 * n * wd
            neck = end - d * head
            pt = lambda *q: np.round(np.array(q) * 16).astype(np.int32)
            if dash:
                x, L_ = .30 * n, float(np.hypot(*(neck - p0)))
                while x < L_:
                    y = min(L_, x + .20 * n)
                    cv2.line(M, tuple(int(v) for v in pt(p0 + d * x)[0]), tuple(int(v) for v in pt(p0 + d * y)[0]), 255, 7, cv2.LINE_AA, 4)
                    x += .34 * n
            else:
                st = p0
                cv2.fillPoly(M, [pt(st - s * w0, st + s * w0, neck + d * 3 + s * w1, neck + d * 3 - s * w1)], 255, cv2.LINE_AA, 4)
            cv2.fillPoly(M, [pt(neck - s * hw, end, neck + s * hw, neck)], 255, cv2.LINE_AA, 4)
            k = SQ / n
            x, y = cam.pt(X0 + ox * k, Y0 + oy * k)
            A = M.astype(np.float32) / 255
            z = cam.z * k
            if not ghost:                               # it lies a little above the squares
                ink(R, G, cv2.GaussianBlur(A, (0, 0), 3.0), aff(z, z, x + 4 * z, y + 6 * z, cam.rot), .45 * out, .03, .03, H, 0)
            ink(R, G, A, aff(z, z, x, y, cam.rot), 1.0 * out, .60, .012, H, 1)
