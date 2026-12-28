"""The board at night: photographed pieces on a lacquered board seen from White's side, one hanging lamp over it.
Every piece throws a long hard shadow away from the lamp, so when the lamp swings all shadows swing."""
import math

import chess
import cv2
import numpy as np

import plan
from draw import H, KIND, W, Pieces, _bil, _box, aff, jit

SQ, X0, Y0 = plan.SQ, plan.BX, plan.BY
PX = SQ * 1.10                                          # pixels per unit of the pieces
FOOT = .835                                             # where in its square a piece stands
WHITE_SQ, DARK_SQ, WALL = .47, .062, .024

ease = lambda u: u * u * (3 - 2 * u)
clamp = lambda u: min(1.0, max(0.0, u))
out3 = lambda u: 1 - (1 - clamp(u)) ** 3
out5 = lambda u: 1 - (1 - clamp(u)) ** 5
in3 = lambda u: clamp(u) ** 3


def io(u, p=2.6):
    u = clamp(u)
    return u ** p / (u ** p + (1 - u) ** p)


def cell(s):
    return chess.square_file(s), 7 - chess.square_rank(s)


def sq_xy(s):
    """foot point of a square (world px); White sits at the bottom: a8 is top left"""
    i, j = cell(s)
    return X0 + (i + .5) * SQ, Y0 + (j + FOOT) * SQ


class Cam:
    def __init__(self, x=W / 2, y=H / 2, z=1.0, rot=0.0, px=W / 2, py=H / 2, lx=None):
        self.x, self.y, self.z, self.rot, self.px, self.py = x, y, z, rot, px, py
        self.lx = x if lx is None else lx               # the pieces lean away from this file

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


class Lamp:
    """x, y world px under the lamp; r radius of the pool in squares; g strength; amb what is left in the dark"""
    HEIGHT = 2.7                                        # squares above the board: sets the length of the shadows

    def __init__(self, x, y, r=7.0, g=1.0, amb=.10):
        self.x, self.y, self.r, self.g, self.amb = x, y, r, g, amb

    def par(self):
        return np.array([self.x, self.y, self.r, self.g, self.amb], np.float64)

    def at(self, x, y):
        return _lit(x, y, self.par())


@jit
def _lit(x, y, L):
    d = math.sqrt((x - L[0]) ** 2 + (y - L[1]) ** 2) / SQ
    e = .13 * L[2]
    k = min(1.0, max(0.0, (L[2] + e - d) / (2 * e)))
    return L[4] + L[3] * k * k * (3 - 2 * k) / (1 + (d / 4.4) ** 2)


@jit
def _wall(R, G, T, I, L, lum):
    h, w = R.shape
    th, tw = T.shape
    for y in range(h):
        for x in range(w):
            dx, dy = x + .5 - I[6], y + .5 - I[7]
            wx, wy = I[0] * dx + I[1] * dy + I[2], I[3] * dx + I[4] * dy + I[5]
            v = lum * T[int(wy * .5 + 4096) % th, int(wx * .5 + 4096) % tw] * _lit(wx, wy, L)
            R[y, x] = v
            G[y, x] = v


@jit
def _plate(R, G, T, N, I, L, z, tone, red, x0, y0, sq):
    """lacquered squares under the lamp, a black frame with one bright edge"""
    h, w = R.shape
    th, tw = T.shape
    e = .5 / z
    S = 8 * sq
    F = 15.0
    for y in range(h):
        for x in range(w):
            dx, dy = x + .5 - I[6], y + .5 - I[7]
            wx, wy = I[0] * dx + I[1] * dy + I[2], I[3] * dx + I[4] * dy + I[5]
            bx, by = wx - x0, wy - y0
            if bx < -F - 2 or by < -F - 2 or bx > S + F + 2 or by > S + F + 2:
                continue
            q = _lit(wx, wy, L)
            d = max(max(-bx, bx - S), max(-by, by - S))
            if d > 0:
                k = min(1.0, max(0.0, (F - d) / (2 * e) + .5))
                c = (.016 + .34 * math.exp(-((d - F + 1.6) / 1.1) ** 2) + .16 * math.exp(-((d - 1.4) / .9) ** 2)) * q
                R[y, x] = R[y, x] * (1 - k) + c * k
                G[y, x] = G[y, x] * (1 - k) + c * k
                continue
            fx, fy = min(max(bx, 0.0), S - 1e-6) / sq, min(max(by, 0.0), S - 1e-6) / sq
            i, j = int(fx), int(fy)
            u, v = (fx - i) * sq, (fy - j) * sq
            o = (i + j) % 2
            tx, ty = int(bx * .8 + 700 * ((i * 5 + j * 3) % 7)) % tw, int(by * .8 + 370 * ((i * 3 + j * 5) % 5)) % th
            n = N[ty, tx]
            a = DARK_SQ * (1 + .16 * n) if o else WHITE_SQ * (1 + .030 * n)
            m = min(min(u, sq - u), min(v, sq - v))
            c = a * tone[j, i] * (1 - .30 * math.exp(-(m / 1.3) ** 2))
            g = math.sqrt((wx - L[0]) ** 2 + (wy - L[1] + 120) ** 2) / sq         # the lamp in the lacquer
            sheen = L[3] * (.040 * math.exp(-(g / 1.5) ** 2) + .020 * math.exp(-(g / 3.4) ** 2))
            c = c * q + sheen
            r, gg = c, c
            k = red[j, i]
            if k > 0:
                r, gg = c + k * ((.70 if o == 0 else .55) * (.35 + .65 * q) - c), c + k * (.010 - c)
            R[y, x], G[y, x] = r, gg


@jit
def _shade(D, A, M, a_):
    """shadow mask into the shadow picture; overlapping shadows do not add up"""
    h, w = A.shape
    x0, x1, y0, y1 = _box(h, w, M, D.shape[0], D.shape[1])
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    if abs(det) < 1e-6:
        return
    ia, ib, ic, id_ = M[1, 1] / det, -M[0, 1] / det, -M[1, 0] / det, M[0, 0] / det
    for y in range(y0, y1):
        for x in range(x0, x1):
            dx, dy = x + .5 - M[0, 2], y + .5 - M[1, 2]
            a = _bil(A, ia * dx + ib * dy - .5, ic * dx + id_ * dy - .5) * a_
            if a > D[y, x]:
                D[y, x] = a


@jit
def _dim(R, G, D):
    h, w = D.shape
    for y in range(h):
        for x in range(w):
            k = 1 - D[y, x]
            R[y, x] *= k
            G[y, x] *= k
            D[y, x] = 0


@jit
def _accum(PA, AA, P, A, M, wt):
    x0, x1, y0, y1 = _box(A.shape[0], A.shape[1], M, PA.shape[0], PA.shape[1])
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
def _flush(R, G, PA, AA, x0, x1, y0, y1, gain):
    for y in range(y0, y1):
        for x in range(x0, x1):
            a = min(1.0, AA[y, x])
            if a > 0:
                R[y, x] = R[y, x] * (1 - a) + PA[y, x] * gain
                G[y, x] = G[y, x] * (1 - a) + PA[y, x] * gain
            AA[y, x] = 0
            PA[y, x] = 0


def noise_tile(seed, n=1024, stretch=1):
    r = np.random.default_rng(seed)
    a = np.zeros((n, n), np.float32)
    for s, k in ((.8, .35), (3, .45), (12, .7), (45, .8)):
        q = cv2.GaussianBlur(np.tile(r.normal(0, 1, (n, n)).astype(np.float32), (2, 2)), (0, 0), sigmaX=min(s * stretch, 120), sigmaY=s)[n // 2:n // 2 + n, n // 2:n // 2 + n]
        a += k * (q - q.mean()) / q.std()
    return a / a.std()


class Board:
    def __init__(self):
        self.moves, self.final = plan.game()
        Pieces.LINE = dict(w=(.018, .012, .92), b=(.022, .62, .95), r=None)
        self.pc = Pieces(gain=dict(w=2.20, b=1.35, r=1.0))
        self.wall = (1 + .10 * noise_tile(3)).astype(np.float32)
        self.wood = noise_tile(4, stretch=9).astype(np.float32)
        self.PA, self.AA, self.D = (np.zeros((H, W), np.float32) for _ in range(3))
        self.t = [plan.t_of(m["land"]) for m in self.moves]
        self.flat = {}
        for k in KIND.values():                         # silhouettes for the shadows: sharp at the foot, softer towards the head
            P, A, fx, fy, U = self.pc.s["r", k][1]
            m = int(.3 * U)
            a = cv2.copyMakeBorder(A, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
            fx, fy = fx + m, fy + m
            hh = np.clip((fy - np.arange(a.shape[0], dtype=np.float32)[:, None]) / U, 0, 2)
            lo, hi = cv2.GaussianBlur(a, (0, 0), .012 * U), cv2.GaussianBlur(a, (0, 0), .055 * U)
            t = np.clip(hh / 1.5, 0, 1)
            self.flat[k] = (np.ascontiguousarray((lo * (1 - t) + hi * t) * (1 - .22 * t), dtype=np.float32), fx, fy, U)

    def dur(self, i):
        gap = self.t[i] - (self.t[i - 1] if i else -9)
        return min(.40, gap * .78)

    def state(self, t):
        """(position before the ply in the air or standing, index of that ply or None, its progress 0..1)"""
        k = 0
        while k < len(self.moves) and self.t[k] <= t:
            k += 1
        pos = self.moves[k - 1]["after"] if k else self.moves[0]["before"]
        if k < len(self.moves) and t > self.t[k] - self.dur(k):
            return pos, k, (t - (self.t[k] - self.dur(k))) / self.dur(k)
        return pos, None, 0.0

    def where(self, m, u):
        (xa, ya), (xb, yb) = sq_xy(m["a"]), sq_xy(m["b"])
        e = io(u, 2.3)
        far = math.hypot(xb - xa, yb - ya) / SQ
        jump = .55 if m["piece"] in "nN" else .16 + .03 * far
        return xa + (xb - xa) * e, ya + (yb - ya) * e, 4 * e * (1 - e) * jump

    def cast(self, kind, x, y, px, cam, L, lift=0.0, alpha=1.0):
        """the shadow of a piece: its silhouette laid on the board, away from the lamp"""
        vx, vy = (x - L.x) / SQ / L.HEIGHT, (y - L.y) / SQ / L.HEIGHT
        n = math.hypot(vx, vy)
        n1 = min(1.15, max(n, .30))                     # directly under the lamp a short one is left
        vx, vy = (vx / n * n1, vy / n * n1) if n > 1e-3 else (.30, .10)
        c, s = math.cos(cam.rot), math.sin(cam.rot)
        vx, vy = c * vx - s * vy, s * vx + c * vy
        fx_, fy_ = cam.pt(x, y)
        fx_, fy_ = fx_ + vx * lift * px * 1.6, fy_ + vy * lift * px * 1.6
        m, fx, fy, U = self.flat[kind]
        k = px / U
        n = math.hypot(vx, vy)
        p = (-vy / n, vx / n)
        a = p[0] * k * .92, -vx * k, p[1] * k * .92, -vy * k
        M = np.array([[a[0], a[1], fx_ - a[0] * fx - a[1] * fy], [a[2], a[3], fy_ - a[2] * fx - a[3] * fy]])
        _shade(self.D, m, M, alpha * .84 * (1 - .35 * min(1, lift * 1.5)))

    def draw(self, R, G, t, cam, L, back=None):
        I, par = cam.inv(), L.par()
        _wall(R, G, self.wall, I, par, WALL)
        if back:
            back(R, G, cam)
        tone, red = np.ones((8, 8)), np.zeros((8, 8))
        pos, k, u = self.state(t)
        last = [i for i in range(len(self.moves)) if self.t[i] <= t]
        if last:                                        # the two squares of the last move
            m, ago = self.moves[last[-1]], t - self.t[last[-1]]
            a = 1.0 if k is None else 1 - .7 * clamp(u * 2)
            for s in (m["a"], m["b"]):
                x, y = cell(s)
                tone[y, x] = 1 + (.9 if (x + y) % 2 else -.20) * a
            x, y = cell(m["b"])
            tone[y, x] += 1.3 * math.exp(-ago / .075)
            if m["check"]:
                x, y = cell(m["king"])
                red[y, x] = 1.0 if m["ply"] == plan.MATE else .92 * math.exp(-max(0, ago - .12) / .30)
        _plate(R, G, self.wall, self.wood, I, par, cam.z, tone, red, X0, Y0, SQ)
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
                    items.append((y - .1, x + (xb - x) * io(clamp(u * 1.25 - .25), 2.3), p, 1.0))
                    continue
                if s == m["cap"]:
                    items.append((y - .2, x, p, ("tip", clamp((u - .86) / .14) * .10, m)))
                    continue
            items.append((y, x, p, 1.0))
        for i in last:                                  # just captured: pushed over, behind the piece that took it
            if self.moves[i]["cap"] is not None and t - self.t[i] < .34:
                m = self.moves[i]
                x, y = sq_xy(m["cap"])
                items.append((y - .3, x, m["before"][m["cap"]], ("fall", (t - self.t[i]) / .34, m)))
        px = PX * cam.z
        items.sort(key=lambda q: q[0])
        for y, x, p, a in items:
            f = 1.0 if a == 1.0 or a[0] == "tip" else 1 - a[1]
            self.cast(KIND[p.lower()], x, y, px, cam, L, alpha=f)
        if mv:
            self.cast(KIND[mv[0].lower()], mv[1], mv[2], px, cam, L, lift=mv[3])
        _dim(R, G, self.D)
        lean = lambda x: .085 * (x - cam.lx) / 540 * min(1.3, cam.z)
        gain = lambda c, x, y: (.10 + .98 * L.at(x, y)) if c == "w" else .22 + .95 * L.at(x, y)       # black pieces keep a little of the room's light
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
                self.pc.draw(R, G, c, KIND[p.lower()], sx, sy, px, 1.0, cam.rot, lean(x), gain=gain(c, x, y), squash=sq)
            elif a[0] == "tip":
                self._tip(R, G, a[1], a[2], p, c, sx, sy, px, cam, 1.0, gain(c, x, y))
            else:
                self._tip(R, G, .10 + .90 * a[1], a[2], p, c, sx, sy, px, cam, 1 - in3(a[1]) ** .8, gain(c, x, y))
        if mv:
            p, x, y, z = mv
            c, kind = "w" if p.isupper() else "b", KIND[p.lower()]
            du = 1 / plan.FPS / self.dur(k) * .55       # shutter
            (xa, ya, za), (xb, yb, zb) = self.where(self.moves[k], clamp(u - du / 2)), self.where(self.moves[k], clamp(u + du / 2))
            n = int(min(26, max(7, math.hypot(xb - xa, yb - ya - (zb - za) * SQ) * cam.z / 3.0)))
            x0, x1, y0, y1 = W, 0, H, 0
            lev, q = self.pc.s[c, kind], 0
            while q < 3 and lev[q + 1][4] >= px * .95:
                q += 1
            P, A, fx, fy, U = lev[q]
            for j in range(n):
                xx, yy, zz = self.where(self.moves[k], clamp(u + du * (j / (n - 1) - .5)))
                sx, sy = cam.pt(xx, yy - zz * SQ)
                s = px / U * (1 + .09 * zz)
                b = _accum(self.PA, self.AA, P, A, aff(s, s, sx, sy, cam.rot, lean(xx), ox=fx, oy=fy), 1 / n)
                x0, x1, y0, y1 = min(x0, b[0]), max(x1, b[1]), min(y0, b[2]), max(y1, b[3])
            _flush(R, G, self.PA, self.AA, x0, x1, y0, y1, gain(c, x, y))

    def _tip(self, R, G, v, m, p, c, sx, sy, px, cam, alpha, gain):
        """a captured piece is pushed over, away from the piece that takes it"""
        (xa, _), (xb, _) = sq_xy(m["a"]), sq_xy(m["b"])
        s = 1 if xb > xa or (xb == xa and chess.square_file(m["b"]) > 3) else -1
        e = v * v * .6 + v * .4
        if c == "b" and alpha < 1:
            c = "r"                                     # without the keyline, which would stay visible while the piece fades
        self.pc.draw(R, G, c, KIND[p.lower()], sx, sy, px, alpha, cam.rot + s * 1.15 * e, 0.0, gain=gain, pivot=(s * .30, 0.0))
