"""The edit.   render.py --beats 26,62.3,..   |  --draft  |  (full)   [--workers N] [--range f0,f1] [--dst name]"""
import argparse
import math
import multiprocessing as mp
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import chess
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import draw as D                                        # noqa: E402
import plan as P                                        # noqa: E402
from draw import H, KIND, W, aff, ink, sprite           # noqa: E402

SQ, BX, BY = P.SQ, P.BX, P.BY
PX, FOOT = SQ * 1.11, .835                              # px per unit of the pieces; where in its square a piece stands
clamp = lambda u: min(1.0, max(0.0, u))
ease = lambda u: clamp(u) ** 2 * (3 - 2 * clamp(u))
WARM = np.array([1.0, .56, .17], np.float32)
F8, F7, E8, D6, F1 = chess.F8, chess.F7, chess.E8, chess.D6, chess.F1


def io(u, p=2.4):
    u = clamp(u)
    return u ** p / (u ** p + (1 - u) ** p)


def sq_xy(s):
    return BX + (chess.square_file(s) + .5) * SQ, BY + (7 - chess.square_rank(s) + FOOT) * SQ


def mid(s):
    x, y = sq_xy(s)
    return x, y - (FOOT - .5) * SQ


class Cam:
    def __init__(self, x, y, z, sx, sy, rot=0.0):
        self.x, self.y, self.z, self.sx, self.sy, self.rot = x, y, z, sx, sy, rot
        c, s = math.cos(rot) * z, math.sin(rot) * z
        self.m = np.array([[c, -s, sx - c * x + s * y], [s, c, sy - s * x - c * y], [0, 0, 1.0]])

    def pt(self, x, y):
        return self.m[0, 0] * x + self.m[0, 1] * y + self.m[0, 2], self.m[1, 0] * x + self.m[1, 1] * y + self.m[1, 2]


@lru_cache(None)
def glow(n=256, p=2.0):
    y, x = np.mgrid[:n, :n].astype(np.float32)
    r = np.hypot(x - n / 2 + .5, y - n / 2 + .5) / (n / 2)
    return (np.clip(1 - r, 0, 1) ** p).astype(np.float32)


@lru_cache(None)
def bar():
    """a beam of light on the floor, 400 x 100, soft across and at its head"""
    y, x = np.mgrid[:100, :400].astype(np.float32)
    v = np.exp(-(((y - 49.5) / 24) ** 4)) * (.75 + .5 * np.exp(-((y - 49.5) / 9) ** 2))
    return (v * np.clip(x / 26, 0, 1) * np.clip((399 - x) / 40, 0, 1)).astype(np.float32)


class Show:
    def __init__(self):
        self.moves, self.final = P.game()
        self.t = [P.t_of(m["land"]) for m in self.moves]
        self.pc, self.fin = D.Pieces(), D.Finish()
        T, leaf, self.rim, self.q = D.board_tex()
        self.tex = [T, cv2.resize(T, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)]
        self.leaf = leaf
        self.qy, self.qx = np.mgrid[2:H:4, 2:W:4].astype(np.float32)
        r = np.random.default_rng(3)
        self.mist = cv2.GaussianBlur(r.normal(0, 1, (120, 200)).astype(np.float32), (0, 0), 14)
        self.mist = cv2.resize(self.mist / np.abs(self.mist).max(), (W // 2, H // 3), interpolation=cv2.INTER_CUBIC)
        self.sp = r.uniform(0, 1, (700, 6))
        self._c, self._have = {}, {}

    # ---- the position ----------------------------------------------------------------------------------------------------------------
    def dur(self, i):
        gap = self.t[i] - (self.t[i - 1] if i else -9)
        return min({P.PROMO: .62, P.MATE: .50}.get(i, .40), gap * .78)

    def state(self, t):
        k = 0
        while k < len(self.moves) and self.t[k] <= t:
            k += 1
        pos = self.moves[k - 1]["after"] if k else self.moves[0]["before"]
        if k < len(self.moves) and t > self.t[k] - self.dur(k):
            return pos, k, (t - self.t[k]) / self.dur(k) + 1
        return pos, None, 0.0

    def where(self, m, u):
        (xa, ya), (xb, yb) = sq_xy(m["a"]), sq_xy(m["b"])
        e = io(u, 2.3)
        jump = .50 if m["piece"] in "nN" else .16 + .03 * math.hypot(xb - xa, yb - ya) / SQ
        if m["ply"] == P.PROMO + 1:
            jump, e = .42, clamp(u) ** 2.1              # he comes down with full weight
        return xa + (xb - xa) * e, ya + (yb - ya) * e, 4 * e * (1 - e) * jump

    def him(self, t):
        """his foot on the board and height, or None once he is gone"""
        k = sum(q <= t for q in self.t)
        s = self.moves[k - 1]["him"] if k else chess.E2
        if s is None:
            return None
        if k < len(self.moves) and self.moves[k]["a"] == s and t > self.t[k] - self.dur(k):
            return self.where(self.moves[k], (t - self.t[k]) / self.dur(k) + 1)
        return *sq_xy(s), 0.0

    # ---- camera ------------------------------------------------------------------------------------------------------------------
    def cam(self, b):
        x, y, z, sx, sy = P.at(P.CAM, b, ease)
        for q0, q1 in ((96.9, 97.8), (118.6, 120)):     # the dives speed up all the way
            if q0 < b < q1:
                p, q = [k for k in P.CAM if k[0] <= b][-1], [k for k in P.CAM if k[0] > b][0]
                u = ((b - p[0]) / (q[0] - p[0]))
                e = u ** 2.6
                z = p[3] * (q[3] / p[3]) ** e
                x, y, sx, sy = (p[n] + (q[n] - p[n]) * ease(u ** 1.2) for n in (1, 2, 4, 5))
        t = P.t_of(b)
        kick = 0.0
        for i, t0 in enumerate(self.t):
            d = t - t0
            if -.03 < d < .8:
                k = P.kind(self.moves[i], i)
                on = clamp((d + .03) / .03)
                z *= 1 + P.PUNCH[k] * on * math.exp(-max(0, d) / .13)
                q = P.SHAKE[k] * on * math.exp(-max(0, d) / .10)
                sx, sy = sx + .6 * q * math.sin(d * 71 + i), sy + q * abs(math.cos(d * 58)) * (1 if k in ("key", "mate") else .6)
                kick += (-1) ** i * P.PUNCH[k] * .16 * on * math.exp(-max(0, d) / .15)
        return Cam(x, y, z, sx, sy, .0035 * math.sin(b * .21) + kick)

    # ---- the board ---------------------------------------------------------------------------------------------------------------------
    def lights(self, b, cam):
        moon, his = P.at(P.LIGHT, b)
        beat = math.exp(-(b % 2) / .45) if b < 96 else math.exp(-(b % 1) / .35)
        his *= 1 + .16 * beat
        return moon * (1 + .045 * beat), his

    def board(self, b):
        t = P.t_of(b)
        c = self.cam(b)
        moon, his = self.lights(b, c)
        me = self.him(t)
        his = his if me else 0.0
        self.now = b
        I = np.empty((H, W, 3), np.float32)
        inv = np.linalg.inv(c.m)
        wx, wy = inv[0, 0] * self.qx + inv[0, 1] * self.qy + inv[0, 2], inv[1, 0] * self.qx + inv[1, 1] * self.qy + inv[1, 2]
        gx, gy = me[:2] if me else (0, 0)
        gy -= .32 * SQ
        far = lambda x, y, r: 1 / (1 + (((x - gx) ** 2 + (y - gy) ** 2) / (r * SQ) ** 2)) ** 1.45
        warm = (his * far(wx, wy, 1.35)).astype(np.float32)
        # wall: velvet blue dark, a soft light above, slow mist
        m = cv2.warpAffine(self.mist, np.float32([[1, 0, -40 - 26 * math.sin(b * .045)], [0, 1, -60 + .9 * (b - 70)]]), (W // 4, H // 4), borderMode=cv2.BORDER_REFLECT)
        top = np.exp(-((self.qx - 540) / 620) ** 2 - ((self.qy - 380) / 520) ** 2)
        s = (.10 + .90 * top) * (1 + .75 * m)
        wall = s[..., None] * np.array([.0085, .0190, .060], np.float32) * (.25 + .75 * min(moon, 1.1)) + (warm * .055 + .010 * his * top)[..., None] * WARM
        out = np.maximum(np.maximum(BX - 26 - wx, wx - BX - 8 * SQ - 26), np.maximum(BY - 26 - wy, wy - BY - 8 * SQ - 26))
        wall = wall * (1 - .72 * np.exp(-(np.maximum(out - 4, 0) / 34) ** 1.3))[..., None]
        L = moon * (1.18 - .30 * (wx - BX) / 960 - .34 * (wy - BY) / 960) * (1 + .22 * m)
        light = np.maximum(L, .02)[..., None] * np.array([.92, 1.0, 1.10], np.float32) + warm[..., None] * WARM * np.array([3.1, 2.1, 1.0], np.float32)
        up = lambda a: cv2.resize(a.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        lev = 0 if c.z > .8 else 1
        k = 2.0 if lev == 0 else 1.0
        A = c.m @ np.array([[1 / k, 0, BX - self.rim / 2 * (1 if lev == 0 else 1)], [0, 1 / k, BY - self.rim / 2], [0, 0, 1.0]])
        tex = cv2.warpAffine(self.tex[lev], A[:2].astype(np.float32), (W, H), flags=cv2.INTER_AREA if c.z < 1.3 else cv2.INTER_LINEAR, borderValue=0)
        a = tex[..., 3:]
        I[:] = up(wall) * (1 - a) + tex[..., :3] * up(light) + a * up(warm[..., None] ** 1.3 * WARM * .040)
        self.floor(I, b, t, c, moon, his, far)
        self.sparks(I, b, t, c, (96,))
        self.pieces(I, b, t, c, moon, his, far, me)
        self.sparks(I, b, t, c, (0, 103, 108))
        self.words(I, b)
        return I

    def tile(self, I, c, s, colour, alpha):
        """a square of light"""
        x, y = mid(s)
        ink(I, self._tile(), aff(c.z * SQ / 100, c.z * SQ / 100, *c.pt(x, y), c.rot, ox=60, oy=60), alpha, *colour, 1)

    @staticmethod
    @lru_cache(None)
    def _tile():
        a = np.zeros((120, 120), np.float32)
        a[11:109, 11:109] = 1
        return cv2.GaussianBlur(a, (0, 0), 1.0)

    def floor(self, I, b, t, c, moon, his, far):
        pos, k, u = self.state(t)
        n = sum(q <= t for q in self.t)
        for s, b0 in P.TRACK.items():                   # his track
            if b < b0:
                continue
            s = chess.parse_square(s)
            x, y = mid(s)
            a = ease((b - b0) / .5)
            f = 1.6 * math.exp(-(b - b0) / .8) + (1.5 * ease((b - 111) / .4) * (.75 + .25 * math.cos((b - 111) * math.pi)) if s == F7 and b > 111 else 0)
            w = his * float(far(x, y, 1.35)) * 1.1
            l = np.array([.62, .62, .66]) * min(1.0, moon + .10) + w * np.array([.16, .13, .10]) + .22 + f
            fx, r = chess.square_file(s), 7 - chess.square_rank(s)
            q = self.q
            S = self.leaf[r * q:(r + 1) * q, fx * q:(fx + 1) * q]
            sprite(I, np.ascontiguousarray(S), aff(c.z / 2, c.z / 2, *c.pt(x, y), c.rot, ox=q / 2, oy=q / 2), a, *(float(v) for v in l), 0)
            if f > .05:
                ink(I, glow(), aff(c.z * 2.6 * SQ / 256, c.z * 2.6 * SQ / 256, *c.pt(x, y), ox=128, oy=128), .30 * f, 1.0, .55, .15, 1)
        if n:                                           # the last move: two squares a little lighter, the blow on the square
            m = self.moves[n - 1]
            d = t - self.t[n - 1]
            a = 1 - .7 * clamp(u * 2) if k is not None else 1.0
            for s in (m["a"], m["b"]):
                self.tile(I, c, s, (.030, .062, .135), a * min(1.2, moon + .1))
            self.tile(I, c, m["b"], (.35, .50, .80), .8 * math.exp(-d / .08))
            if m["check"] and n - 1 != P.MATE:
                self.tile(I, c, m["king"], (.42, .62, 1.0), .85 * math.exp(-d / .42))
        if b >= 107.9:                                  # double check: two beams meet at the king
            for a, z, b0, d, wd in ((D6, F8, 107.95, .7, .62), (F1, F8, 109.0, 1.0, .74)):
                e = io((b - b0) / d, 1.8)
                if e <= .02:
                    continue
                (x0, y0), (x1, y1) = mid(a), mid(z)
                an = math.atan2(y1 - y0, x1 - x0)
                ln = (math.hypot(x1 - x0, y1 - y0) + .30 * SQ) * e
                x0, y0 = c.pt(x0, y0)
                ink(I, bar(), aff(ln * c.z / 400, wd * SQ * c.z / 100, x0, y0, an + c.rot, ox=0, oy=49.5), .50 + .9 * math.exp(-(b - b0 - d) / .5 if b > b0 + d else 0) * .5, 1.0, .53, .13, 1)
            if b > 110:                                 # light runs through the open door on every second beat
                (x0, y0), (x1, y1) = mid(F1), mid(F8)
                v = (b % 2) / 1.5
                if v < 1:
                    ink(I, glow(), aff(c.z * .8 * SQ / 256, c.z * 3.0 * SQ / 256, *c.pt(x0, y0 + (y1 - y0) * v ** 1.3), ox=128, oy=128), .75 * math.sin(math.pi * v) ** .6, 1.0, .62, .22, 1)
            a = ease((b - 108) / .3)
            self.tile(I, c, F8, (.95, .47, .10), a * (.62 + .22 * math.exp(-(b % 1) / .35)))

    def pieces(self, I, b, t, c, moon, his, far, me):
        pos, k, u = self.state(t)
        n = sum(q <= t for q in self.t)
        last = self.moves[n - 1] if n else None
        since = t - self.t[n - 1] if n else 9.0
        him = last["him"] if n else chess.E2
        px = PX * c.z
        items, mv = [], None
        for s, p in pos.items():
            x, y = sq_xy(s)
            tip = None
            if k is not None:
                m = self.moves[k]
                if s == m["a"]:
                    mv = (p, s)
                    continue
                if m["rook"] and s == m["rook"][0]:
                    e = io(u * 1.25 - .25, 2.3)
                    x += (sq_xy(m["rook"][1])[0] - x) * e
                if s == m["cap"]:
                    tip = (clamp((u - .86) / .14) * .10, m, 1.0)
            items.append((y, x, p, s == him, tip, s))
        if n and last["cap"] is not None and since < .36:
            x, y = sq_xy(last["cap"])
            v = since / .36
            items.append((y - .3, x, last["before"][last["cap"]], last["cap"] == last["him0"], (.10 + .9 * v, last, 1 - clamp(v) ** 2.2), None))
        items.sort(key=lambda q: q[0])
        for y, x, p, g, tip, s in items:
            self.pc.shadow(I, KIND[p.lower()], *c.pt(x, y), px, alpha=1 if tip is None else tip[2])
        if mv:
            x, y, z = self.where(self.moves[k], u)
            self.pc.shadow(I, KIND[mv[0].lower()], *c.pt(x, y), px, lift=z)
        hx, hy = sq_xy(last["b"]) if n else (0, 0)
        heavy = (1.0 if last["cap"] is None else 1.7) if n else 1

        def lit(x, y, g, white):
            if g:                                       # he shines by himself
                q = .52 + .30 * min(his, 2.4)
                return np.array([q, q, q])
            w = his * float(far(x, y - .3 * SQ, 1.35))
            mo = moon * (1.10 - .22 * (y - BY) / 960) + .035
            return mo * np.array([.94, 1.0, 1.06]) + w * np.array([1.9, 1.15, .42]) * (1 if white else 1.15)
        for y, x, p, g, tip, s in items:
            col = "g" if g else "w" if p.isupper() else "b"
            hop = sqz = rot = 0.0
            al = 1.0
            if since < .30 and tip is None:
                r = math.hypot(x - hx, y - hy) / SQ
                if r < .1:
                    sqz = .13 * heavy ** .5 * math.exp(-since / .055) * math.cos(since * 26)
                else:
                    v = clamp((since - .012 * r) / .17)
                    hop = 4 * v * (1 - v) * .10 * heavy * math.exp(-r / 1.7) * SQ
            if s == F8 and b > 108:                     # the king shivers in the light
                rot = .05 * math.exp(-(b - 108) / 1.2) * math.sin((b - 108) * 9)
            if tip:
                m = tip[1]
                e = tip[0] ** 2 * .6 + tip[0] * .4
                q = 1 if sq_xy(m["b"])[0] >= sq_xy(m["a"])[0] else -1
                x, y, rot, al = x + q * e * .62 * SQ, y + (.30 * e * e - .05 * e) * SQ, q * 1.45 * e, tip[2]
                if g:                                   # the queen he became does not fall: she goes up in light
                    x, y, rot = sq_xy(m["cap"])[0], sq_xy(m["cap"])[1] - .5 * SQ * e, 0
            sx, sy = c.pt(x, y - hop)
            l = lit(x, y, g, p.isupper())
            self.pc.draw(I, col, KIND[p.lower()], sx, sy, px, l, al, c.rot + rot, 0, sqz)
            gb = {D6: 108.0, F1: 109.0, chess.E1: 110.0, chess.C4: 110.0}.get(s) if b > 107.95 and p.isupper() else None
            if gb and b > gb:                           # his light goes over to the pieces that give mate
                q = .78 + 1.3 * math.exp(-(b - gb) / .7)
                self.pc.draw(I, "g", KIND[p.lower()], sx, sy, px, (q, q, q), ease((b - gb) / .5), c.rot + rot, 0, sqz)
        if mv:
            m = self.moves[k]
            g = mv[1] == him
            kd, col = KIND[mv[0].lower()], "g" if g else "w" if mv[0].isupper() else "b"
            du = 1 / P.FPS / self.dur(k) * .55
            p0, p1 = self.where(m, u - du / 2), self.where(m, u + du / 2)
            N = int(min(20, max(1, math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * c.z / 4)))
            x, y, z = self.where(m, u)
            l = lit(x, y, g, mv[0].isupper())
            if N == 1:
                self.pc.draw(I, col, kd, *c.pt(x, y - z * SQ), px * (1 + .07 * z), l, 1, c.rot)
            else:                                       # shutter: the mean of N positions, drawn on a cut-out
                x0, x1 = c.pt(min(p0[0], p1[0]), 0)[0] - .8 * px, c.pt(max(p0[0], p1[0]), 0)[0] + .8 * px
                y0, y1 = c.pt(x, min(p0[1], p1[1]) - z * SQ)[1] - 1.5 * px, c.pt(x, max(p0[1], p1[1]))[1] + .4 * px
                x0, x1, y0, y1 = max(0, int(x0)), min(W, int(x1)), max(0, int(y0)), min(H, int(y1))
                if x1 > x0 and y1 > y0:
                    base = I[y0:y1, x0:x1].copy()
                    acc = np.zeros_like(base)
                    for j in range(N):
                        xx, yy, zz = self.where(m, u + du * (j / (N - 1) - .5))
                        J = base.copy()
                        sx, sy = c.pt(xx, yy - zz * SQ)
                        self.pc.draw(J, col, kd, sx - x0, sy - y0, px * (1 + .07 * zz), l, 1, c.rot)
                        acc += J
                    I[y0:y1, x0:x1] = acc / N
        if me and his:                                  # a breath of light round him
            x, y = c.pt(me[0], me[1] - (.36 + me[2]) * SQ)
            s = c.z * SQ * 3.4 / 256
            ink(I, glow(256, 3.0), aff(s, s, x, y, ox=128, oy=128), .10 * his, 1.0, .54, .15, 1)

    def sparks(self, I, b, t, c, which):
        """embers that rise from him, and three bursts"""
        R = self.sp
        def dot(x, y, r, a):
            s = r * c.z ** .5 / 32
            x, y = c.pt(x, y)
            a *= clamp((y - 575) / 60) if not 96.9 < b < 98 else 1.0       # never over the words
            if a > .01:
                ink(I, glow(64, 1.6), aff(s, s, x, y, ox=32, oy=32), a, 1.5, .80, .22, 1)
        for k in range(max(0, int((t - 1.9) * 9)), int(t * 9) + 1) if 0 in which else ():
            t0 = k / 9
            h = self.him(t0)
            a = t - t0
            if h is None or not 0 < a < 1.9:
                continue
            q = R[k % 700]
            dot(h[0] + (q[0] - .5) * 70 + 16 * math.sin(a * 3 + q[1] * 6), h[1] - 20 - a * (60 + 80 * q[2]), 7 + 7 * q[3], 1.1 * math.sin(math.pi * a / 1.9) ** 1.5)
        for b0, s, n, v, off in ((96, E8, 90, 620, 0), (103, E8, 130, 460, 100), (108, F8, 70, 420, 250)):
            a = t - P.t_of(b0)
            if b0 in which and 0 < a < 1.7:
                x0, y0 = sq_xy(s)
                for q in R[off:off + n]:
                    an, sp = q[0] * 2 * math.pi, v * (.25 + q[1] ** 2)
                    d = 26 + 30 * q[4] + sp * (1 - math.exp(-a * 3.2)) / 3.2
                    f = clamp(1 - a / (.7 + q[2])) ** 1.3
                    if f > 0:
                        dot(x0 + math.cos(an) * d, y0 - 45 + math.sin(an) * d * .85 + (150 if b0 != 103 else -90) * a * a, 6 + 9 * q[3], (1.2 if b0 != 108 else .8) * f)

    # ---- words ---------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def words(I, b):
        for b0, b1, ls in P.CAPS:
            if not b0 - .02 <= b < b1:
                continue
            for s, size, base, gold, on in ls:
                u = (b - on) / .55
                if u <= 0:
                    continue
                e = 1 - (1 - clamp(u)) ** 3
                out = ease((b1 - b) / .45) if b1 - b < .45 and b1 not in (19,) else 1.0
                big = s == "mate."
                D.text(I, s, size, base, clamp(u * 1.6) * out, gold, 1 + (.30 if big else .05) * (1 - e), (0 if big else 26) * (1 - e) - 14 * (1 - out), dark=.35)

    # ---- pictures --------------------------------------------------------------------------------------------------------------------
    def _load(self, shot, i):
        if (shot, i) not in self._c:
            while len(self._c) > 3:
                self._c.pop(next(iter(self._c)))
            a = (cv2.imread(str(P.BUILD / "plates" / shot / f"{i:05d}.png"), -1)[..., ::-1].astype(np.float32) / 65535) ** 2 * 8
            self._c[shot, i] = a if a.shape[0] == H else cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC)
        return self._c[shot, i]

    def plate(self, shot, i):
        """between two rendered pictures both are moved along the optical flow and mixed"""
        q = self._have.setdefault(shot, sorted(int(x.name[:5]) for x in (P.BUILD / "plates" / shot).glob("*.png") if "tmp" not in x.name))
        a, z = max([v for v in q if v <= i], default=q[0]), min([v for v in q if v >= i], default=q[-1])
        if a == z:
            return self._load(shot, a).copy()
        A, B = self._load(shot, a), self._load(shot, z)
        if self.__dict__.get("_fk") != (shot, a, z):
            g = [np.round(255 * np.sqrt(np.clip(cv2.resize(v, (W // 2, H // 2), interpolation=cv2.INTER_AREA).mean(-1), 0, 1))).astype(np.uint8) for v in (A, B)]
            f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g[0], g[1], None)
            self._f, self._fk = 2 * cv2.resize(cv2.GaussianBlur(f, (0, 0), 3), (W, H), interpolation=cv2.INTER_LINEAR), (shot, a, z)
        f, t = self._f, (i - a) / (z - a)
        y, x = np.mgrid[:H, :W].astype(np.float32)
        w = lambda S, s: cv2.remap(S, x - s * f[..., 0], y - s * f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return w(A, t) * (1 - t) + w(B, t - 1) * t

    @staticmethod
    def zoom(b):
        """scale of the pictures and the point they grow about: into him and out of him"""
        if b < P.C1:
            u = clamp((b - 22.2) / (P.C1 - 22.2))
            return 4.2 ** (u ** 2.4) * (1 + .055 * (b - P.B0) / 8 + .014 * math.exp(-((b - 1) % 2) / .4) * clamp((b - 16) * 9)), 532, 1490
        if b >= P.C4:
            u = clamp((b - P.C4) / 1.4)
            return 4.2 ** ((1 - u) ** 3) * (1 + .07 * (P.B1 - b) / 6), 532, 1490
        u, v = clamp((b - P.CROWN0) / 1.1), clamp((b - 101.3) / (P.CROWN1 - 101.3))
        return 1.9 ** ((1 - u) ** 3) * 3.4 ** (v ** 2.4), 540, 1150

    def picture(self, i, b):
        if b < P.C1:
            I = self.plate("Hall", i)
        elif b >= P.C4:
            I = self.plate("Hall", max(-60, i - P.NF))
        else:
            I = self.plate("Crown", max(0, min(48, i - P.f_of(P.CROWN0))))
        db = .5 / P.FPS / P.BEAT / 2
        z0, z1 = self.zoom(b - db)[0], self.zoom(b + db)[0] if not b < P.C1 <= b + db else self.zoom(b)[0]
        z, x, y = self.zoom(b)
        if z > 1.002:
            n = int(min(24, max(1, abs(z1 - z0) / z * 260)))
            J = np.zeros_like(I)
            for k in range(n):
                s = z0 + (z1 - z0) * (k + .5) / n
                J += cv2.warpAffine(I, np.float32([[s, 0, x - s * x], [0, s, y - s * y]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
            I = J / n
        g = np.clip((np.arange(H, dtype=np.float32) - 330) / 430, 0, 1)
        v = np.clip((np.arange(H, dtype=np.float32) - 1640) / 220, 0, 1)
        I = I * ((.42 + .58 * g * g * (3 - 2 * g)) * (1 - .78 * v))[:, None, None]             # the wall is darker behind the words
        self.words(I, b)
        if b >= P.C4:
            s, size, base, on = P.SIGN
            D.text(I, s, size, base, .85 * ease((b - on) / 1.2) * ease((P.B1 - b) / .5), 0, dark=.2)
        return I

    def frame(self, i):
        b = P.b_of((i + .5) / P.FPS)
        if b < P.C1 or b >= P.C4 or P.CROWN0 <= b < P.CROWN1:
            I = self.picture(i, b)
            ex = 1.10 * (1 + .07 * math.exp(-((b - 1) % 2) / .45) * (b > 16))
        else:
            I = self.board(b)
            ex = 1.12
            db = .5 / P.FPS / P.BEAT / 2                # motion blur of the camera: the picture as seen from several moments of the shutter
            lo, hi = max(b - db, P.C1 if b < 50 else P.CROWN1 if b > P.CROWN1 else 0), min(b + db, P.CROWN0 if b < P.CROWN0 else P.C4)
            A = [self.cam(q).m @ np.linalg.inv(self.cam(b).m) for q in (lo, hi)]
            v = max(np.abs((A[1] - A[0]) @ [x, y, 1])[:2].max() for x in (40, 1040) for y in (640, 1580))
            if v > 4:
                n = int(min(18, 3 + v / 6))
                J = np.zeros_like(I)
                base = self.cam(b).m
                for k in range(n):
                    M = self.cam(lo + (hi - lo) * (k + .5) / n).m @ np.linalg.inv(base)
                    J += cv2.warpAffine(I, M[:2].astype(np.float32), (W, H), borderMode=cv2.BORDER_REPLICATE)
                J /= n
                e = np.clip((np.arange(H, dtype=np.float32) - 560) / 50, 0, 1)[:, None, None] if b < 96.9 or 103 < b < 118.6 else 1.0       # the words stand still
                I = J * e + I * (1 - e)
        for b0, a, l in ((P.C1, 1.3, .45), (96, .8, .6), (P.CROWN0, 1.0, .35), (P.CROWN1, 1.2, .35), (108, .8, .5), (P.C4, 1.1, .4)):
            if b0 <= b < b0 + 4:
                ex *= 1 + a * math.exp(-(b - b0) / l)
        for b0 in (P.C1, P.CROWN0, P.CROWN1, P.C4):     # gold light at the end of a dive
            if b0 - .5 < b < b0:
                ex *= 1 + 1.3 * ((b - b0 + .5) / .5) ** 2
        return self.fin(I.astype(np.float32), i, ex=ex)


_s = None


def _init():
    global _s
    cv2.setNumThreads(1)
    _s = Show()


def _one(a):
    i, scale = a
    im = _s.frame(i)
    return (im if scale == 1 else cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beats")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--range")
    ap.add_argument("--name", default="s")
    ap.add_argument("--dst")
    a = ap.parse_args()
    if a.beats:
        _init()
        ims = []
        for q in a.beats.split(","):
            t = time.time()
            ims.append(_s.frame(max(0, min(P.NF - 1, int(P.f_of(float(q)))))).copy())
            print(q, "%.2f s" % (time.time() - t), flush=True)
        if len(ims) == 1:
            cv2.imwrite(str(P.BUILD / f"stills/{a.name}.png"), ims[0][..., ::-1])
        else:
            cv2.imwrite(str(P.BUILD / f"stills/{a.name}.jpg"), np.hstack([cv2.resize(m, (432, 768), interpolation=cv2.INTER_AREA) for m in ims])[..., ::-1], [1, 92])
        return
    scale = .5 if a.draft else 1
    dst = P.BUILD / (a.dst or ("draft_v.mp4" if a.draft else "film.mp4"))
    r0, r1 = (int(x) for x in a.range.split(",")) if a.range else (0, P.NF)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{int(W * scale)}x{int(H * scale)}", "-r", "30", "-i", "-",
                           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast" if a.draft else "medium", "-crf", "24" if a.draft else "18",
                           "-maxrate", "12M", "-bufsize", "24M", "-x264-params", "keyint=150", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
    t = time.time()
    with mp.Pool(a.workers, _init) as pool:
        for n, q in enumerate(pool.imap(_one, [(i, scale) for i in range(r0, r1)], chunksize=6)):
            ff.stdin.write(q)
            if n % 60 == 59:
                print(r0 + n + 1, "/", r1, f"{(n + 1) / (time.time() - t):.2f} fps", flush=True)
    ff.stdin.close()
    assert ff.wait() == 0
    print("done", dst, f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
