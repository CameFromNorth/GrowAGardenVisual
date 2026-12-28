"""The edit.   render.py --beats 40,56.2,.. --name s | --draft | (full)   [--workers N] [--range f0,f1] [--dst name]"""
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
import paper as A                                       # noqa: E402
import plan as P                                        # noqa: E402
import stage as S                                       # noqa: E402
from paper import H, W, YEL, font, foot, mid, noise     # noqa: E402
from stage import Cut, Stroke                           # noqa: E402

SQ, BX, BY = P.SQ, P.BX, P.BY
BLACK, WHITE, YELLOW = (12, 12, 12), (248, 247, 244), tuple(int(v) for v in YEL)
clamp = lambda u: min(1.0, max(0.0, u))
STEP = 1 / 15                                           # stop motion: a new pose every second frame


def rnd(*k):
    return float(np.random.default_rng([int(v) + 1000 for v in k]).uniform(-1, 1))


def slap(b, on):
    """something is put down on beat `on`: (visible, scale, extra turn, lift), in poses"""
    k = math.floor((P.t_of(b) - P.t_of(on)) / STEP + 2.001)
    if k < 0:
        return False, 1, 0, 0
    return (True, *((1.34, 6.0, 1.0), (1.13, 2.2, .45), (.972, -.8, 0.0), (1.0, 0.0, 0.0))[min(k, 3)])


def pose(b, b0, d):
    """progress 0..1 in poses, d in beats"""
    t, n = (P.t_of(b) - P.t_of(b0)) / STEP, max(1, round(d * P.BEAT / STEP))
    return clamp(math.floor(t + 1.001) / n) if t > -1 else 0.0


def load(name, fn):
    """baked once, kept on disk"""
    f = P.BUILD / "bake" / f"{name}.npy"
    if not f.exists():
        np.save(str(f)[:-4] + f".{__import__("os").getpid()}.npy", fn())
        Path(str(f)[:-4] + f".{__import__("os").getpid()}.npy").replace(f)
    return np.load(f)


# ---- pages ---------------------------------------------------------------------------------------------------------------------
def ground(seed):
    pg = A.Page()
    A.ground(pg, seed)
    return pg.I


def black_page():
    """dark photo paper with a printed burst of rays round the queen"""
    y, x = np.mgrid[:H, :W].astype(np.float32)
    a, r = np.arctan2(y - 1160, x - 540), np.hypot(x - 540, y - 1160)
    ray = np.clip(np.sin(a * 13) * r / 34 + .5, 0, 1)
    v = (.055 + ray * (.10 + .42 * np.exp(-((r - 420) / 520) ** 2))) * (1 + .08 * noise(H, W, 4, 160))
    v = 14 + 205 * (.75 * A.dots(np.clip(v, 0, 1), 12, 20, .22) * np.clip(v * 2.2, 0, 1) + .25 * v)
    return np.repeat(v[..., None], 3, -1)


class Show:
    def __init__(self):
        self.moves, self.final, self.pos = P.game()
        self.t = [P.t_of(m["land"]) for m in self.moves]
        self.ground = [load(f"ground{s}", lambda s=s: np.clip(ground(s), 0, 255).astype(np.uint8)).astype(np.float32) / 255 for s in (1, 5)]
        y, x = np.mgrid[:H, :W].astype(np.float32)
        self.vig = (1.03 - .12 * (((x - 420) / 760) ** 2 + ((y - 800) / 1300) ** 2) / 1.6).astype(np.float32)
        self.gr = np.random.default_rng(9).normal(0, 2.0, (700, 700)).astype(np.float32)
        self.out = np.empty((H, W, 3), np.uint8)
        self.sheet = self._sheet()
        self.tape = [self._tape(190, 54, s) for s in (3, 5)]
        self.marks()

    # ---- cut-outs ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _grab(fn, h, w):
        """what a function lays on a page -> rgb, matte"""
        v = []
        for tone in (0, 255):
            pg = A.Page(tone)
            fn(pg)
            v.append(pg.I[:h, :w])
        a = np.clip(1 - (v[1] - v[0]).mean(-1) / 255, 0, 1)
        return np.clip(v[0] / np.maximum(a, 1e-3)[..., None], 0, 255), a

    def _sheet(self):
        def fn(pg):
            m, n = 40, int(8 * SQ)
            N = n + 2 * m
            v = A.paper(N, N, 31, 243, dirt=.6)[..., 0]
            y, x = np.mgrid[:n, :n].astype(np.float32)
            k = cv2.GaussianBlur(((x // SQ + y // SQ) % 2 == 1).astype(np.float32), (0, 0), .7)
            t = .30 + .055 * noise(n, n, 33, 160, 4) + .10 * (y / n - .5)
            q = np.zeros((N, N), np.float32)
            q[m:m + n, m:m + n] = k * (1 - .80 * A.dots(np.clip(t, 0, 1), 6.2, 45, .30)) * .93
            cv2.rectangle(q, (m - 6, m - 6), (m + n + 5, m + n + 5), .92, 3)
            pg.sheet(np.repeat((v * (1 - q) + 24 * q)[..., None], 3, -1), 37, BX + 4 * SQ, BY + 4 * SQ, 0, amp=3, fibre=5, shadow=0)
        y0 = int(BY) - 60
        q = load("sheet", lambda: np.dstack(self._grab(fn, H, W))[y0:y0 + 1080].astype(np.float16)).astype(np.float32)
        return Cut(q[..., :3], q[..., 3], (0, 60), soft=12, levels=2)

    def _tape(self, w, h, seed):
        rgb, a = self._grab(lambda pg: A.tape(pg, 120, 60, w, h, 0, seed), 120, 240)
        return Cut(rgb, a, (120, 60), levels=1)

    @lru_cache(None)
    def patch(self, seed):
        def fn():
            n = int(SQ + 38)
            v = YEL * A.paper(n, n, seed, 250, dirt=1.2) / 250
            return np.dstack(self._grab(lambda pg: pg.sheet(v, seed, 100, 100, 0, amp=2.6, fibre=4, shadow=0), 200, 200))
        q = load(f"patch{seed}", fn)
        return Cut(q[..., :3], q[..., 3], (100, 100), soft=5, levels=1)

    @lru_cache(None)
    def word(self, s, size, yellow, seed):
        def fn():
            pad = (20, 16) if size < 125 else (30, 20)
            return np.dstack(self._grab(lambda pg: A.word(pg, s, size, 30, 300, 0, bool(yellow), seed, pad=pad), 600, W))
        q = load(f"word{seed}_{size}", fn)
        x = np.where(q[..., 3].max(0) > .02)[0]
        return Cut(q[:, :x[-1] + 8, :3], q[:, :x[-1] + 8, 3], (30, 300), soft=8, levels=1)

    @lru_cache(None)
    def leaf(self, n):
        """the counter: a leaf of a block, "move" and a large number"""
        def fn():
            w, h = 262, 372
            g = A.paper(h, w, 130 + n, 248, dirt=.8)
            from PIL import Image, ImageDraw
            m = Image.new("L", (2 * w, 2 * h), 0)
            d = ImageDraw.Draw(m)
            d.text((w, 2 * 92), "move", font=font(2 * 76), fill=255, anchor="ms")
            d.rectangle((60, 2 * 110, 2 * w - 60, 2 * 117), fill=255)
            d.text((w, 2 * 330), str(n), font=font(2 * 262), fill=255, anchor="ms")
            m = cv2.resize(np.asarray(m, np.float32) / 255, (w, h), interpolation=cv2.INTER_AREA)[..., None]
            return np.dstack(self._grab(lambda pg: pg.sheet(g * (1 - m) + 14 * m, 130 + n, 200, 250, 0, amp=4, fibre=6, shadow=0), 500, 400))
        q = load(f"leaf{n}", fn)
        return Cut(q[..., :3], q[..., 3], (200, 250), soft=8, levels=1)

    @lru_cache(None)
    def piece(self, p, yellow):
        (c, a, f), U = A.piece(p, yellow)
        return Cut(c, a, f, soft=9), U

    @lru_cache(None)
    def half(self, p, side):
        """the yellow queen torn in two"""
        (c, a, f), U = A.piece(p, True)
        h, w = a.shape
        d = (np.arange(w)[None] - f[0] - 14 * noise(1, h, 7, 40, 3)[0][:, None] - .16 * (np.arange(h)[:, None] - h / 2)) * side
        e = np.clip(1 - (d - 9) / 2, 0, 1)[..., None]
        return Cut(c * (1 - e) + 249 * e, a * np.clip(d + .5, 0, 1), f, soft=9), U

    @lru_cache(None)
    def big(self, name):
        kind, colour, size, kw, soft = dict(
            queen=("queen", "white", 1120, dict(gain=.95, gamma=1.2, light="side", margin=22, dot=13), 16), rook=("rook", "black", 700, dict(yaw=10, gain=1.3, gamma=.75, margin=18), 14),
            knight=("knight", "black", 620, dict(yaw=180, gain=1.3, gamma=.75, margin=18), 14), pawn=("pawn", "white", 600, dict(yellow=True, gain=.86, margin=20, dot=11), 14),
            crown=("queen", "white", 1230, dict(yellow=True, gain=.95, margin=26, dot=13), 20))[name]
        c, a, f = A.big(kind, colour, size, compact=True, **kw)
        return Cut(c, a, f, soft=soft, levels=2)

    def marks(self):
        """every marker line of the film: (from, beats it takes to draw, until, over the pieces?, stroke)"""
        def ring(x, y, rx, ry, wd, col, seed):
            t = np.linspace(-2.2, -2.2 + 2 * math.pi * 1.09, 70)
            g = 1 + .05 * np.linspace(-1, 1, 70) + .018 * noise(1, 70, seed, 20, 2)[0]
            return Stroke(np.stack([x + rx * g * np.cos(t), y + ry * g * np.sin(t)], 1), wd, col, seed)

        def head(p0, p1, wd, col, n, seed):
            a = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            return Stroke([(p1[0] + n * math.cos(a + 2.5), p1[1] + n * math.sin(a + 2.5)), p1, (p1[0] + n * math.cos(a - 2.5), p1[1] + n * math.sin(a - 2.5))], wd, col, seed, dry=.2)
        e4, e6, f7, f8, d6, f1 = (mid(getattr(chess, q)) for q in ("E4", "E6", "F7", "F8", "D6", "F1"))
        tip = (f7[0] - 62, f7[1] + 62)
        a = Stroke([(e4[0], e4[1] + 40), (e4[0] - 5, (e4[1] + e6[1]) / 2), (e6[0] - 2, e6[1] + 20), (e6[0] + 16, e6[1] - 16), tip], 14, BLACK, 6)
        up, dg = (f8[0], f8[1] + 38), (f8[0] - 30, f8[1] + 34)           # both lines end at the foot of the king
        k = (f8[0], f8[1] - 8)
        self.lines = [(70.4, .9, 75.4, 1, ring(f7[0], f7[1] - 6, 84, 86, 17, WHITE, 4)), (70.4, .9, 75.4, 1, ring(f7[0], f7[1] - 6, 84, 86, 11, BLACK, 4)),
                      (71.6, .9, 75.4, 1, a), (72.5, .2, 75.4, 1, head((e6[0] + 16, e6[1] - 16), tip, 14, BLACK, 46, 7)),
                      *[(on, d, 200, 0, fn(w, c)) for w, c in ((11, BLACK), (0, YELLOW)) for on, d, fn in (           # yellow with a black edge
                          (108.0, .5, lambda w, c: Stroke([(d6[0] + 20, d6[1] - 20), dg], 25 + w, c, 9, dry=.2)),
                          (108.5, .7, lambda w, c: Stroke([(f1[0], f1[1] - 30), (f1[0] + 4, (f1[1] + f8[1]) / 2), up], 25 + w, c, 8, dry=.2)))],
                      (80.0, .9, 88.7, 0, ring(*k, 96, 104, 21, WHITE, 15)), (80.0, .9, 88.7, 0, ring(*k, 96, 104, 13, BLACK, 15)),        # the king stands in his way
                      (109.5, .8, 200, 0, ring(*k, 96, 104, 21, WHITE, 12)), (109.5, .8, 200, 0, ring(*k, 96, 104, 13, BLACK, 12))]
        self.hook_ring = [ring(520, 1500, 232, 322, wd, col, 14) for wd, col in ((27, BLACK), (18, YELLOW))]

    # ---- the board -----------------------------------------------------------------------------------------------------------------
    def dur(self, i):
        gap = self.t[i] - (self.t[i - 1] if i else -9)
        return .56 if self.moves[i]["ply"] == 35 else min(.40, gap * .72)

    def state(self, t):
        """(position, index of the ply in the air or None, progress), without the sheets"""
        k = 0
        while k < len(self.moves) and self.t[k] <= t + 1e-6:
            k += 1
        pos = self.moves[k - 1]["after"] if k else self.pos[0]
        if k == 2 and t > P.t_of(min(P.SHEETS)) - 1e-6:
            n = max(v for b, v in P.SHEETS.items() if P.t_of(b) <= t + 1e-6)
            pos = self.pos[2 * n]
        if k < len(self.moves) and t > self.t[k] - self.dur(k):
            return pos, k, (t - self.t[k]) / self.dur(k) + 1
        return pos, None, 0.0

    def yellow(self, k, b):
        """squares of the yellow pieces after k shown plies"""
        h = self.moves[k - 1]["him"] if k else chess.E2
        return {h} if h is not None else set()

    def group(self, b):
        cx, z, sx = P.at(P.CAM, b)
        for m in self.moves:                            # a small jolt on every landing
            d = P.t_of(b) - P.t_of(m["land"])
            if 0 <= d < .4:
                z *= 1 + (.022 if m["ply"] in (23, 35, 37) else .012 if m["cap"] is not None or m["check"] else .005) * math.exp(-d / .09)
        return lambda x, y: (sx + (x - cx) * z, BY + (y - BY) * z), z

    def put(self, I, G, p, sq, yel, seed, b, lift=0.0, xy=None, turn=0.0, size=1.0, alpha=1.0):
        c, U = self.piece(p, yel)
        pt, z = G
        x, y = pt(*(xy or foot(sq)))
        s = SQ * 1.10 / U * z * size
        c.lay(I, x, y, s, 1.9 * rnd(seed) + .55 * rnd(seed, int(b)) + turn, lift, alpha, 1.25, unit=z * .8)

    def board(self, I, b, pos=None, k=None, u=0.0, G=None, plain=False):
        """the sheet with everything on it"""
        G = G or self.group(b)
        pt, z = G
        self.sheet.lay(I, *pt(0, BY), z, 0, .12)
        t = P.t_of(b)
        n = sum(q <= t + 1e-6 for q in self.t)
        for j, (s, on) in enumerate(P.TRACK.items()):
            ok, sc, r, lift = slap(b, on)
            if ok:
                x, y = mid(chess.parse_square(s))
                self.patch(50 + j).lay(I, *pt(x + 2 * rnd(j, 1), y + 2 * rnd(j, 2)), z * sc, 2.2 * rnd(j, 3) + r, lift * .5, unit=z)
        if not plain:
            for on, d, off, over, st in self.lines:
                if not over and on <= b < off:
                    st.draw(I, (b - on) / d, pt, z)
        last = self.moves[n - 1] if n else None
        yel = self.yellow(n, b)
        gone = t - self.t[n - 1] if n else 9
        mate = b >= 108
        for q, p in sorted(pos.items(), key=lambda v: -chess.square_rank(v[0])):
            if k is not None and q == self.moves[k]["a"]:
                continue
            if k is not None and q == self.moves[k]["cap"] and u > .90:
                continue
            j = 0.0                                     # the neighbours jump when a piece is put down
            if last and gone < .27 and not plain:
                x0, y0 = foot(last["b"])
                x1, y1 = foot(q)
                r = math.hypot(x1 - x0, y1 - y0) / SQ
                v = pose(b, last["land"], .8)
                j = 0 if r < .1 else .16 * math.exp(-r / 1.6) * (1.6 if last["cap"] is not None else 1) * math.sin(math.pi * v)
            self.put(I, G, p, q, q in yel, q + 5, b, lift=j, size=1 + .25 * j)
            on = {chess.D6: 108.25, chess.F1: 108.75}.get(q)
            if mate and on:                             # his yellow goes over to the two that give mate
                ok, sc, r, lift = slap(b, on)
                if ok:
                    self.put(I, G, p, q, True, q + 5, b, lift * .5, turn=r, size=sc)
        if last and last["cap"] is not None and gone < .60 and not plain:          # the captured piece is flicked away
            v = pose(b, last["land"], 1.8)
            x, y = foot(last["cap"])
            f, w = chess.square_file(last["cap"]), chess.square_rank(last["cap"])           # to the emptier side
            full = lambda e: sum(chess.square(f + e, w + g) in pos for g in (-1, 0, 1) if 0 <= f + e < 8 and 0 <= w + g < 8) + (3 * (chess.square(f + e, w) in pos) if 0 <= f + e < 8 else 5)
            d = 1 if full(1) < full(-1) else -1
            if last["cap"] == last["him0"]:
                for s in (-1, 1):
                    c, U = self.half("Q", s)
                    c.lay(I, *pt(x + s * (24 + 130 * v), y - 60 * math.sin(math.pi * v * .8) + 170 * v * v), SQ * 1.10 / U * z * 1.06, s * 62 * v, .3 + .5 * v, clamp(3 * (1 - v)), unit=z)
            else:
                self.put(I, G, last["before"][last["cap"]], None, False, 77, b, .25 + .6 * v, (x + d * 1.25 * SQ * v ** .8, y - 40 * math.sin(math.pi * v) + 60 * v * v), d * 75 * v, 1.05, clamp(2.6 * (1 - v)))
                q, p = last["b"], last["after"][last["b"]]          # the piece that took it stays on top
                self.put(I, G, p, q, q in yel, q + 5, b)
        if k is not None:
            m = self.moves[k]
            v = clamp((math.floor((t - self.t[k]) / STEP + 1e-3) * STEP) / self.dur(k) + 1)              # poses, counted back from the landing
            e = v * v * (3 - 2 * v) if m["ply"] != 35 else v ** 1.9
            (xa, ya), (xb, yb) = foot(m["a"]), foot(m["b"])
            h = math.sin(math.pi * min(1, v * .96 + .02)) * (.55 if m["piece"] in "nN" else .36 if m["ply"] != 35 else .95)
            self.put(I, G, m["piece"], m["a"], m["a"] == m["him0"], (m["a"] if v < .5 else m["b"]) + 5, b, h, (xa + (xb - xa) * e, ya + (yb - ya) * e - 34 * h), 7 * h * rnd(k, 9), 1 + .22 * h)
        for (x, y, r), c in zip(((118, 612, -38), (966, 612, 36)), self.tape):
            c.lay(I, *pt(x, y), z, r, 0, shadow=.45)
        if not plain:
            for on, d, off, over, st in self.lines:
                if over and on <= b < off:
                    st.draw(I, (b - on) / d, pt, z)

    @lru_cache(9)
    def page(self, n):
        """a loose board sheet: the position after move n"""
        G = (lambda x, y: (x, y), 1.0)
        v = []
        for tone in (0.0, 1.0):
            I = np.full((H, W, 3), tone, np.float32)
            self.board(I, 44.0 + n * .001, self.pos[2 * n], G=G, plain=True)
            v.append(I)
        a = np.clip(1 - (v[1] - v[0]).mean(-1), 0, 1)
        y0 = int(BY) - 60
        a, c = a[y0:y0 + 1080], v[0][y0:y0 + 1080]
        a = np.where(a > .93, 1, np.clip((a - .5) * 0, 0, 1)) if False else np.clip((a - .80) / .18, 0, 1)
        return Cut(np.clip(c / np.maximum(a, .02)[..., None], 0, 1) * 255, a, (W / 2, 60), soft=16, levels=1)

    def scene(self, b, words=True):
        """newsprint, board, counter, strips"""
        i = int(b // 2) % 2
        I = self.ground[i].copy()
        pos, k, u = self.state(P.t_of(b))
        self.board(I, b, pos, k, u)
        for b0, n in P.SHEETS.items():                  # the sheet before is torn off and thrown away
            v = pose(b, b0, 1.5)
            if b0 <= b + .15 and 0 < v < 1:
                d = 1 if n % 2 else -1
                self.page(n - 1).lay(I, W / 2 + d * 1250 * v ** 1.7, BY + 40 * v - 260 * v * (1 - v), 1 + .10 * v, d * 26 * v, .25 + .7 * v)
        if min(P.SHEETS) - .5 <= b < 60.2:
            v = ((b - 51.9) / .8 if b > 51.9 else 0)
            v = clamp(v) ** 2 * (3 - 2 * clamp(v))
            out = pose(b, 59.4, .8)
            for on, n in P.COUNT.items():
                ok, sc, r, lift = slap(b, on)
                if ok and b < on + 1.4 or n == max(q for o, q in P.COUNT.items() if o <= max(b, min(P.SHEETS))):
                    if ok:
                        self.leaf(n).lay(I, 902 + 600 * out ** 2, 330 + 112 * v, (1 - .26 * v) * sc, 3.0 * rnd(n, 4) + r * (1 if n % 2 else -1) + 20 * out, lift)
        if words:
            self.words(I, b)
        return I

    # ---- words -----------------------------------------------------------------------------------------------------------------------
    def words(self, I, b, only=None):
        for j, (b0, b1, s, size, y, yel, tilt) in enumerate(P.WORDS):
            ok, sc, r, lift = slap(b, b0)
            if not ok or b >= b1 or (b0 < P.RIP1 <= b):
                continue
            v = pose(b, b1 - .5, .5) if b1 - .5 < b and b1 not in (34, 38.4, 95.9, 113.75) else 0.0
            w = self.word(s, size, yel, 200 + j)
            hw = (w.lev[0].shape[1] - w.foot[0]) / 2
            c, q = math.cos(math.radians(tilt + r)), math.sin(math.radians(tilt + r))
            x, y = 48 - hw * (sc - 1), y + 150 * lift * 0   # grows about its middle
            w.lay(I, x - 1300 * v ** 2, y - q * hw * .5 * 0, sc, tilt + r * (1 if j % 2 else -1) + .35 * rnd(j, int(b)) - 9 * v, lift)
        b0, b1, s, size, x, y = P.SIGN
        ok, sc, r, lift = slap(b, b0)
        if ok and b < b1:
            self.word(s, size, 0, 261).lay(I, x, y, sc, 1.5 + r, lift)

    # ---- the first page, the queen ------------------------------------------------------------------------------------------------------
    @lru_cache(1)
    def hook_ground(self):
        def fn():
            pg = A.Page()
            A.ground(pg, 3)
            v = np.repeat((26 + 5 * noise(1180, 900, 3, 200))[..., None], 3, -1)
            pg.sheet(v, 21, 560, 1190, -2.5, amp=8, fibre=10, lift=18)
            return np.clip(pg.I, 0, 255).astype(np.uint8)
        q = np.dstack(self._grab(lambda pg: pg.sheet(A.newsprint(330, 1300, 95, 24, 3, tone=205, ink=110), 25, 540, 1900, -1.5, amp=10, shadow=0), H, W))[1500:]
        return load("hook", fn).astype(np.float32) / 255, Cut(q[..., :3], q[..., 3], (0, 0), soft=14, levels=1)

    def hook(self, b):
        g, strip = self.hook_ground()
        I = g.copy()
        i = int(b)                                      # a new pose on every beat
        d = P.t_of(b) - P.t_of(i)
        hit = math.exp(-max(0, d) / .10) if b > 30.5 else 0.0
        self.big("queen").lay(I, 590, 1640, 1 + .012 * hit, 1.5 + .9 * rnd(i, 1), .55, unit=1.3)
        self.big("rook").lay(I, 110, 1800, 1, -5 + .8 * rnd(i, 2), .4, unit=1.3)
        self.big("knight").lay(I, 895, 1800, 1, 5 + .8 * rnd(i, 3), .4, unit=1.3)
        strip.lay(I, 0, 1500, 1, 0, .3)
        ok, sc, r, lift = slap(b, 34)                   # he hops when he is named
        h = lift if ok else 0.0
        self.big("pawn").lay(I, 520, 1760 - 60 * h, 1 + .022 * hit + .06 * h, -2 + 1.1 * rnd(i, 4), .45 + .5 * h, unit=1.3)
        if b >= 31:
            for st in self.hook_ring:
                st.draw(I, (b - 31) / 1.6, lambda x, y: (x, y), 1.0)
        self.words(I, b)
        return I

    def crown(self, b):
        i = int(b)
        g = load("black", black_page).astype(np.float32)
        if self.__dict__.get("_ck") != i:               # the rays turn from beat to beat
            M = cv2.getRotationMatrix2D((540, 1160), 6.9 * (i % 2) + 2 * rnd(i, 1), 1.10)
            self._ck, self._cg = i, cv2.warpAffine(g, M, (W, H), borderMode=cv2.BORDER_REFLECT).astype(np.float32) / 255
        I = self._cg.copy()
        ok, sc, r, lift = slap(b, 96.45)
        d = P.t_of(b) - P.t_of(i)
        s = (sc if ok else 1.34) * (1 + .020 * math.exp(-d / .10)) * (1 + .010 * (b - 96))
        self.big("crown").lay(I, 548, 1770, s, 1.6 * rnd(i, 5) + r * .6, .55 + .4 * lift, unit=1.6)
        self.words(I, b)
        return I

    # ---- pages that rip ---------------------------------------------------------------------------------------------------------------
    @lru_cache(4)
    def halves(self, which):
        img = dict(hook=lambda: self.hook(37.98), open=lambda: self.scene(96.02), shut=lambda: self.scene(102.4, False))[which]()
        return S.rip(np.clip(img, 0, 1) * 255, *dict(hook=(700, 380), open=(640, 590), shut=(640, 590))[which], dict(hook=61, open=67, shut=67)[which])

    def torn(self, I, which, v, stay=0.0):
        """the two halves, v = 0 together, 1 apart; stay = px of each that remain in the picture"""
        l, r = self.halves(which)
        d = (W * .62 - stay + 80)
        l.lay(I, -d * v, H / 2 + 30 * v, 1 + .02 * v, -7.0 * v, .2 + .5 * v)
        r.lay(I, W + d * v, H / 2 - 30 * v, 1 + .02 * v, 7.0 * v, .2 + .5 * v)

    # ---- one frame --------------------------------------------------------------------------------------------------------------------
    def frame(self, i):
        b = P.b_of((i + .5) / P.FPS)
        ex = 1.0
        if b < P.RIP1:
            I = self.hook(b)
        elif b < P.RIP1 + 1.5:
            I = self.scene(b)
            v = pose(b, P.RIP1, 1.5)
            if v < 1:
                self.torn(I, "hook", 1.5 * v ** 1.3)
        elif P.RIP2 + .30 <= b < P.SHUT + .9:
            I = self.crown(b)
            if b < P.SHUT:
                self.torn(I, "open", (1 - (1 - pose(b, P.RIP2 + .30, 1.4)) ** 2.4) * (1 + .012 * (b - 96)), stay=165)
            else:
                self.torn(I, "shut", 1 - pose(b, P.SHUT, .9) ** 1.5, stay=165)
        else:
            I = self.scene(b)
            if b >= P.CLOSE:                            # the first page is put back on top
                v = pose(b, P.CLOSE, .42)
                pg = self.last()
                pg.lay(I, W / 2 + 60 * (1 - v), H / 2 + H * 1.02 * (1 - v) ** 1.6, 1 + .03 * (1 - v), 5 * (1 - v), .8 * (1 - v))
        for b0, a, l in ((96, .04, .25), (108, .04, .3)):
            if b0 <= b < b0 + 3:
                ex *= 1 + a * math.exp(-(b - b0) / l)
        r = np.random.default_rng(i // 2)
        S.finish(I.astype(np.float32), self.vig, self.gr, int(r.integers(0, 700)), int(r.integers(0, 700)), ex, self.out)
        return self.out

    @lru_cache(1)
    def last(self):
        return Cut(np.clip(self.hook(30.05), 0, 1) * 255, np.ones((H, W), np.float32), soft=16, levels=1)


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
    ap.add_argument("--workers", type=int, default=2)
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
            c = [cv2.resize(m, (432, 768), interpolation=cv2.INTER_AREA) for m in ims]
            while len(c) % 6:
                c.append(np.zeros_like(c[0]))
            cv2.imwrite(str(P.BUILD / f"stills/{a.name}.jpg"), np.vstack([np.hstack(c[k:k + 6]) for k in range(0, len(c), 6)])[..., ::-1], [1, 90])
        return
    scale = .5 if a.draft else 1
    dst = P.BUILD / (a.dst or ("draft_v.mp4" if a.draft else "film.mp4"))
    r0, r1 = (int(x) for x in a.range.split(",")) if a.range else (0, P.NF)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{int(W * scale)}x{int(H * scale)}", "-r", "30", "-i", "-",
                           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast" if a.draft else "slow", "-crf", "23" if a.draft else "18",
                           "-maxrate", "15M", "-bufsize", "30M", "-x264-params", "keyint=150", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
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
