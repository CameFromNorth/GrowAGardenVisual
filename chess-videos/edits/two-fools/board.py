"""The board: flat, from above, photographed pieces standing on it, seen from Black's side, under one lamp."""
import math

import chess
import cv2
import numpy as np

import plan as P
from draw import H, KIND, W, Pieces, accum, aff, flush, ink, jit

SQ, X0, Y0 = P.SQ, P.BX, P.BY
PX = SQ * 1.12                                          # pixels per unit of the pieces
FOOT = .835                                             # where in its square a piece stands
LIGHT_SQ, DARK_SQ = .56, .205
FRAME = 13.0                                            # black lacquered edge of the board

ease = lambda u: u * u * (3 - 2 * u)
clamp = lambda u: min(1.0, max(0.0, u))
out3 = lambda u: 1 - (1 - clamp(u)) ** 3
out5 = lambda u: 1 - (1 - clamp(u)) ** 5


def io(u, p=2.6):
    u = clamp(u)
    return u ** p / (u ** p + (1 - u) ** p)


def cell(s):
    """column and row on screen; Black sits at the bottom: h1 is top left"""
    return 7 - chess.square_file(s), chess.square_rank(s)


def sq_xy(s, foot=FOOT):
    x, y = cell(s)
    return X0 + (x + .5) * SQ, Y0 + (y + foot) * SQ


class Cam:
    """world point (x, y) stands at screen (px, py)"""
    def __init__(self, x, y, z, rot, px, py):
        self.x, self.y, self.z, self.rot, self.px, self.py = x, y, z, rot, px, py

    def mat(self):
        c, s = math.cos(self.rot) * self.z, math.sin(self.rot) * self.z
        return np.array([[c, -s, self.px - c * self.x + s * self.y], [s, c, self.py - s * self.x - c * self.y], [0, 0, 1.0]])

    def pt(self, x, y):
        c, s = math.cos(self.rot) * self.z, math.sin(self.rot) * self.z
        dx, dy = x - self.x, y - self.y
        return self.px + c * dx - s * dy, self.py + s * dx + c * dy

    def inv(self):
        c, s = math.cos(self.rot) / self.z, math.sin(self.rot) / self.z
        return np.array([c, s, self.x, -s, c, self.y, self.px, self.py], np.float64)


@jit
def _plate(R, G, T, I, z, light, dark, tone, red, x0, y0, sq, fr):
    """squares with anti-aliased edges, the lacquered edge with its highlight, and a glow of the lamp on the ground around it"""
    h, w = R.shape
    th, tw = T.shape
    e = .5 / z
    S = 8 * sq
    for y in range(h):
        for x in range(w):
            dx, dy = x + .5 - I[6], y + .5 - I[7]
            bx, by = I[0] * dx + I[1] * dy + I[2] - x0, I[3] * dx + I[4] * dy + I[5] - y0
            d = max(max(-bx, bx - S), max(-by, by - S))
            if d > fr + e:
                q = math.exp(-((d - fr) / 26.0) ** 2) * .75 + math.exp(-((d - fr) / 90.0) ** 2) * .20     # the board stands in front of the tent
                R[y, x] *= 1 - q
                G[y, x] *= 1 - q
                continue
            fx, fy = min(max(bx, 0.0), S - 1e-6) / sq, min(max(by, 0.0), S - 1e-6) / sq
            i, j = int(fx), int(fy)
            u, v = (fx - i) * sq, (fy - j) * sq
            a = dark if (i + j) % 2 else light
            b = light if (i + j) % 2 else dark
            m = min(min(u, sq - u), min(v, sq - v))
            tx, ty = int(bx * .8 + 5000) % tw, int(by * .8 + 5000) % th
            n = T[ty, tx] if (i + j) % 2 else T[(ty + 311) % th, (tx + 173) % tw]
            c = a * tone[j, i] * n
            if m < e:
                c = c * (.5 + .5 * m / e) + b * (.5 - .5 * m / e)
            c *= 1 - .10 * math.exp(-m / 1.6)           # the inlaid edge between two squares
            r, g = c, c
            k = red[j, i]
            if k > 0:
                q = k * (.62 + .38 * min(1.0, m / (.22 * sq)))
                r, g = c + q * (.10 + 1.0 * c - c), c + q * (.05 * c - c)
            if d > 0:
                t = d / fr                              # lacquer: a line of light on the inner and the upper edge
                l = .010 + .20 * math.exp(-((t - .30) / .16) ** 2) * (.35 + .65 * (1 - by / S)) + .05 * math.exp(-((t - .86) / .10) ** 2)
                k0 = min(1.0, d / (2 * e))
                r, g = r * (1 - k0) + l * k0, g * (1 - k0) + l * k0
                k = min(1.0, max(0.0, (fr - d) / (2 * e) + .5))
                R[y, x] = R[y, x] * (1 - k) + r * k
                G[y, x] = G[y, x] * (1 - k) + g * k
            else:
                R[y, x], G[y, x] = r, g


@jit
def _beam(R, G, I, ax, ay, bx, by, u0, u1, core, glow, k, hot):
    """a thin line of red light on the board from (ax, ay) to the share u1 of the way to (bx, by), beginning at the share u0; hot = white in its core"""
    h, w = R.shape
    ex, ey = bx - ax, by - ay
    L = math.sqrt(ex * ex + ey * ey)
    ex, ey = ex / L, ey / L
    for y in range(h):
        for x in range(w):
            dx, dy = x + .5 - I[6], y + .5 - I[7]
            wx, wy = I[0] * dx + I[1] * dy + I[2] - ax, I[3] * dx + I[4] * dy + I[5] - ay
            d = abs(wx * ey - wy * ex)
            if d > 4 * glow:
                continue
            s = wx * ex + wy * ey
            o = max(L * u0 - s, s - L * u1, 0.0)
            q = math.exp(-(d * d + o * o) / (glow * glow)) * k
            c = min(1.0, max(0.0, core - math.sqrt(d * d + o * o) + .8)) * k
            n = hot * min(1.0, max(0.0, .45 * core - math.sqrt(d * d + o * o) + .8)) * k
            R[y, x] = R[y, x] * (1 - .85 * c) + .86 * c + (.17 + .22 * hot) * q + .5 * n
            G[y, x] = G[y, x] * (1 - c) * (1 - .45 * q) + .022 * c + .75 * n


@jit
def lightmap(R, G, I, cx, cy, rad, soft, amb, full, x0, y0, S):
    """the lamp: a round pool about (cx, cy) in world px with soft edge; full = the whole board lit, falling off to the corners"""
    h, w = R.shape
    for y in range(h):
        for x in range(w):
            dx, dy = x + .5 - I[6], y + .5 - I[7]
            wx, wy = I[0] * dx + I[1] * dy + I[2], I[3] * dx + I[4] * dy + I[5]
            d = math.sqrt((wx - cx) ** 2 + ((wy - cy) * 1.16) ** 2)
            q = min(1.0, max(0.0, (rad + soft - d) / (2 * soft)))
            q = q * q * (3 - 2 * q)
            u, v = (wx - x0) / S - .5, (wy - y0) / S - .46
            f = 1.17 - 1.02 * (u * u + v * v)
            f = max(f, .25)
            g = full * f + (1 - full) * (amb + (1.12 - amb) * q)
            R[y, x] *= g
            G[y, x] *= g


def noise_tile(seed, n=1024, spec=((.8, .35), (3, .30), (14, .6), (60, 1.0))):
    r = np.random.default_rng(seed)
    a = np.zeros((n, n), np.float32)
    for s, k in spec:
        m = n // 8 if s >= 20 else n
        q = np.tile(r.normal(0, 1, (m, m)).astype(np.float32), (3, 3))[m // 2:m // 2 + 2 * m, m // 2:m // 2 + 2 * m]
        q = cv2.GaussianBlur(q, (0, 0), s / (n // m))[m // 2:m // 2 + m, m // 2:m // 2 + m]
        q = cv2.resize(q, (n, n), interpolation=cv2.INTER_CUBIC) if m != n else q
        a += k * (q - q.mean()) / q.std()
    return a / a.std()


class Board:
    def __init__(self):
        self.moves, self.final = P.game()
        self.pc = Pieces()
        self.paper = (1 + .016 * noise_tile(4)).astype(np.float32)
        self.B = [np.zeros((H, W), np.float32) for _ in range(3)]
        self.t = [P.t_of(m["land"]) for m in self.moves]
        k = 96                                          # the small cross: white with a dark edge
        a = np.zeros((k, k), np.float32)
        for p, q in (((26, 26), (70, 70)), ((70, 26), (26, 70))):
            cv2.line(a, p, q, 1.0, 10, cv2.LINE_AA)
        a = np.clip(cv2.GaussianBlur(a, (0, 0), .8), 0, 1)
        self.cross = a, np.clip(cv2.GaussianBlur(cv2.dilate(a, np.ones((7, 7), np.uint8)), (0, 0), 1.6), 0, 1)

    def dur(self, i):
        gap = self.t[i] - (self.t[i - 1] if i else -9)
        return .25 if gap < .5 else .33 if i == P.QUEEN else .30 if i == P.OPEN else .34

    def state(self, t):
        k = 0
        while k < len(self.moves) and self.t[k] <= t:
            k += 1
        pos = self.moves[k - 1]["after"] if k else self.moves[0]["before"]
        if k < len(self.moves) and t > self.t[k] - self.dur(k):
            return pos, k, (t - (self.t[k] - self.dur(k))) / self.dur(k)
        return pos, None, 0.0

    def where(self, m, u):
        (xa, ya), (xb, yb) = sq_xy(m["a"]), sq_xy(m["b"])
        e = 1 - (1 - clamp(u)) ** 2 if m["i"] == P.MATE else u ** 1.9 if m["i"] == P.QUEEN else io(u, 2.2)
        if m["i"] == P.MATE:
            e = io(u, 1.9)
        far = math.hypot(xb - xa, yb - ya) / SQ
        jump = .50 if m["piece"] in "nN" else .02 if m["i"] == P.MATE else .13 + .025 * far
        return xa + (xb - xa) * e, ya + (yb - ya) * e, 4 * e * (1 - e) * jump

    def queen_at(self, t):
        """foot of the black queen, for the lamp that follows her"""
        m = self.moves[P.QUEEN]
        t0 = self.t[P.QUEEN] - self.dur(P.QUEEN)
        if t < t0:
            return sq_xy(m["a"])
        return self.where(m, clamp((t - t0) / self.dur(P.QUEEN)))[:2]

    @staticmethod
    def shade(x, y, rad):
        """direction of the cast shadow: away from the lamp above the middle of the board, a little towards us"""
        return .80 * (x - X0 - 4 * SQ) / (4 * SQ), .22 + .36 * (y - Y0 - 3.6 * SQ) / (4 * SQ)

    def draw(self, R, G, t, cam, look):
        """look: lines = [(from, to, reach, strength, heat)], red = {square: strength}, crosses = [(square, alpha)], fall = 0..1, gain"""
        I = cam.inv()
        tone, red = np.ones((8, 8)), np.zeros((8, 8))
        pos, k, u = self.state(t)
        last = [i for i in range(len(self.moves)) if self.t[i] <= t]
        if last:                                        # the two squares of the last move, a shade darker
            m = self.moves[last[-1]]
            a = 1 - .7 * clamp(u * 2) if k is not None else 1.0
            for s in (m["a"], m["b"]):
                x, y = cell(s)
                tone[y, x] = 1 - .20 * a
        for s, a in look["red"].items():
            x, y = cell(s)
            red[y, x] = a
        _plate(R, G, self.paper, I, cam.z, LIGHT_SQ, DARK_SQ, tone, red, X0, Y0, SQ, FRAME)
        for a, b, u0, u1, k1, hot in look["lines"]:
            if k1 > .01:
                _beam(R, G, I, *sq_xy(a, .5), *sq_xy(b, .5), clamp(u0), clamp(u1), 2.4 + 2.6 * hot, 15.0 + 9 * hot, k1, hot)
        px = PX * cam.z
        items, mv = [], None
        for s, p in pos.items():
            x, y = sq_xy(s)
            if k is not None:
                m = self.moves[k]
                if s == m["a"]:
                    mv = (p, *self.where(m, u))
                    continue
                if m["rook"] and s == m["rook"][0]:
                    xb = sq_xy(m["rook"][1])[0]
                    items.append((y - .1, x + (xb - x) * io(clamp(u * 1.25 - .25), 2.3), p, None))
                    continue
            items.append((y, x, p, None))
        for i in last:                                  # taken: the piece goes out of the light
            m = self.moves[i]
            d = .62 if i == P.OPEN else .36
            if m["cap"] is not None and t - self.t[i] < d:
                x, y = sq_xy(m["cap"])
                items.append((y + (900 if i == P.OPEN else -.3), x, m["before"][m["cap"]], ((t - self.t[i]) / d, m)))
        items.sort(key=lambda q: q[0])
        for y, x, p, a in items:
            if a is None and not (look["fall"] > 0 and p == "K"):
                self.pc.shadow(R, G, KIND[p.lower()], *cam.pt(x, y), px, self.shade(x, y, 0), rot=cam.rot)
        if mv:
            p, x, y, z = mv
            self.pc.shadow(R, G, KIND[p.lower()], *cam.pt(x, y), px, self.shade(x, y, 0), lift=z, rot=cam.rot)
        for s, a in look["crosses"]:
            q = (.80 + .5 * (1 - a)) * SQ / 96 * cam.z * .70
            for m, col in zip(self.cross[::-1], ((.012, .012), (.95, .95))):
                ink(R, G, m, aff(q, q, *cam.pt(*sq_xy(s, .5)), cam.rot, ox=48, oy=48), clamp(a * 1.4), *col, 1)
        for y, x, p, a in items:
            c, kind = "w" if p.isupper() else "b", KIND[p.lower()]
            if a is not None:
                self.leave(R, G, cam, c, kind, x, y if a[1]["i"] != P.OPEN else y - 900, px, *a)
            elif p == "K" and look["fall"] > 0:
                self.topple(R, G, cam, look["fall"], x, y, px)
            else:
                self.pc.draw(R, G, c, kind, *cam.pt(x, y), px, 1.0, cam.rot)
        for a, b, u0, u1, k1, hot in look["over"]:       # the end of the line lies on the king himself
            if k1 > .01:
                _beam(R, G, I, *sq_xy(a, .5), *sq_xy(b, .5), clamp(u0), clamp(u1), 2.4 + 2.6 * hot, 15.0 + 9 * hot, k1, hot)
        if mv:
            p, *_ = mv
            m = self.moves[k]
            c, kind = "w" if p.isupper() else "b", KIND[p.lower()]
            du = 1 / P.FPS / self.dur(k) * .55          # shutter
            (xa, ya, za), (xb, yb, zb) = self.where(m, clamp(u - du / 2)), self.where(m, clamp(u + du / 2))
            n = int(min(26, max(7, math.hypot(xb - xa, yb - ya - (zb - za) * SQ) * cam.z / 3.0)))
            box = (W, 0, H, 0)
            PR, PG, A, fx, fy, U = self.pc.level(c, kind, px)
            for j in range(n):
                xx, yy, zz = self.where(m, clamp(u + du * (j / (n - 1) - .5)))
                s = px / U * (1 + .07 * zz)
                b = accum(*self.B, PR, PG, A, aff(s, s, *cam.pt(xx, yy - zz * SQ), cam.rot, ox=fx, oy=fy), 1 / n)
                box = min(box[0], b[0]), max(box[1], b[1]), min(box[2], b[2]), max(box[3], b[3])
            flush(R, G, *self.B, *box, 1.0, 1.0)

    def leave(self, R, G, cam, c, kind, x, y, px, u, m):
        """a taken piece bows out: it slides on, away from the piece that takes it, and the light leaves it"""
        (xa, ya), (xb, yb) = sq_xy(m["a"]), sq_xy(m["b"])
        if m["i"] == P.OPEN:                            # the queen is thrown out of the light, towards us and to the left
            def at(v):
                return x - 1250 * v ** .9, y - 330 * v + 900 * v * v, 1 + 1.0 * v, -3.4 * v
            n = 9
            box = (W, 0, H, 0)
            PR, PG, A, fx, fy, U = self.pc.level(c, kind, px * 1.6)
            for j in range(n):
                xx, yy, zz, r = at(max(0, u + (j / (n - 1) - .5) * .035))
                s = px / U * zz
                M = aff(s, s, *cam.pt(xx, yy - .45 * SQ), cam.rot + r, ox=fx, oy=fy - .45 * U)
                b = accum(*self.B, PR, PG, A, M, 1 / n)
                box = min(box[0], b[0]), max(box[1], b[1]), min(box[2], b[2]), max(box[3], b[3])
            flush(R, G, *self.B, *box, 1 - clamp((u - .6) / .4), 1 - .8 * u)
            return
        d = np.array([xb - xa, yb - ya]) / math.hypot(xb - xa, yb - ya)
        out = np.array([x - X0 - 4 * SQ, .3 * (y - Y0 - 4 * SQ)]) / (4 * SQ)
        d = d * .75 + out * .6
        s = 1 if d[0] >= 0 else -1
        e = out3(u)
        self.pc.draw(R, G, c, kind, *cam.pt(x + d[0] * e * .95 * SQ, y + d[1] * e * .55 * SQ), px * (1 + .05 * e), (1 - clamp((u - .15) / .85)) ** 1.1, cam.rot + s * .62 * e,
                     gain=1 - .75 * u, pivot=(s * .30, 0.0))

    def topple(self, R, G, cam, u, x, y, px):
        """the white king tips over to the free square beside him and lies there; it bounces once"""
        e = 1.53 * (u ** 2.4 if u < 1 else 1 - .055 * math.sin(min(1, (u - 1) * 4) * math.pi))
        m = min(1, u ** 2.4)
        if not hasattr(self, "soft"):
            a, fx, fy, U = self.pc.sil["king"]
            p = int(.2 * U)
            self.soft = cv2.GaussianBlur(cv2.copyMakeBorder(a, p, p, p, p, cv2.BORDER_CONSTANT, value=0), (0, 0), .035 * U), fx + p, fy + p, U
        a, fx, fy, U = self.soft
        v, X, Y, s = .30 * (1 - .2 * m), *cam.pt(x, y - .07 * m * SQ), px / U
        self.pc.shadow(R, G, "king", *cam.pt(x, y), px, (.3, .12), 1 - m, rot=cam.rot)
        ink(R, G, a, aff(s, s, X + v * px + 3 * m, Y + 9 * m, cam.rot + e, ox=fx + v * U, oy=fy), .75 * m, .035, .035, 0)
        self.pc.draw(R, G, "w", "king", X, Y, px, 1.0, cam.rot + e, pivot=(v, 0.0))
