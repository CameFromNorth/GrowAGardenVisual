"""The picture of the film: turns any timeline.json into frames.

render.py [--timeline FILE] [--draft] [--range t0,t1] [--workers N] [--dst FILE] [--audio FILE|none]
render.py --stills t1,t2,.. [--name still]            single pictures as PNG
--vertical: 1080 x 1920, the layout of vertical.py (timelines made by shorts.py)
"""
import argparse
import math
import multiprocessing as mp
import subprocess
import sys
import time
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board as BD                                      # noqa: E402
import draw as DR                                       # noqa: E402
import film as FM                                       # noqa: E402
import layout as L                                      # noqa: E402
import shots as S                                       # noqa: E402
import tl as TL                                         # noqa: E402
from board import clamp, ease, in3, io, out3, out5      # noqa: E402
from draw import _bil, BLACK_INK, H, K, RED_INK, W, aff, ink, jit, load, sprite, text, width  # noqa: E402

PAPER, GREY_ON_DARK, GREY_ON_LIGHT = (.93, .93), (.36, .36), (.20, .20)
RED_LIGHT = (.74, .020)                                 # red type on black
PW, PH = int(L.PW * K), int(L.PH * K)                   # size of the 3D pictures
MARK_TIME = 1.5                                         # seconds "move 17" stays
NAME = "CamefromXegave"


def inkof(c, dark):
    """k: the words, r: the accent, g: small print"""
    return (RED_LIGHT if dark else RED_INK) if c == "r" else (GREY_ON_DARK if dark else GREY_ON_LIGHT) if c == "g" else PAPER if dark else BLACK_INK


# ---- the big line: words broken into rows, every row as large as the column allows -----------------------------------------------------------
@lru_cache(None)
def step(word, size):
    """from the start of a word to the start of the next one"""
    return width(word + " ", size) + .015 * size


@lru_cache(None)
def wide(row, size=100):
    w = row.split()
    return sum(step(q, size) for q in w[:-1]) + width(w[-1], size)


@lru_cache(None)
def poster(line, accent, box, cap=230, low=64, centre=.5):
    """[(word, x, baseline, size, colour)] inside box = (left, top, right, bottom)"""
    w = line.split()
    bw, bh = box[2] - box[0], box[3] - box[1]
    best = None
    same = 1 < len(w) <= 5 and len(set(w)) == 1 and not L.VERTICAL          # "check. check. check.": one under the other
    for n in [len(w) - 1] if same else range(min(len(w), 5)):
        for cut in combinations(range(1, len(w)), n):
            rows = [" ".join(w[a:b]) for a, b in zip((0, *cut), (*cut, len(w)))]
            size = [min(cap, bw / wide(r) * 100) for r in rows]
            m = min(size)
            size = [min(s, (1.75 if len(set(w)) > 2 else 1.0) * m) for s in size]     # one voice, not five
            high = sum(.80 * s for s in size) + .10 * size[-1]
            if high > bh:
                size = [s * bh / high for s in size]
                high = bh
            worst = min(size)
            small = sum(r.split()[-1] in ("a", "the", "of", "and", "to", "in", "his", "no", "by", "at", "was") for r in rows[:-1])
            q = worst ** 1.1 * (sum(s * wide(r) / 100 for s, r in zip(size, rows)) / n_(rows) / bw) ** .6 * .94 ** small * (.97 ** n)
            if L.VERTICAL and len(set(w)) > 1:           # narrow and tall: a sentence ends where the row ends
                q *= .70 ** sum(v[-1] in '.?!:' for r in rows for v in r.split()[:-1])
            if best is None or q > best[0]:
                best = (q, rows, size, high)
    _, rows, size, high = best
    y = box[1] + (bh - high) * centre
    out = []
    for r, s in zip(rows, size):
        s = int(s)
        y += .80 * s
        x = box[0] - .045 * s                           # large letters have air on their left: line them up by eye
        for word in r.split():
            key = TL.words(word)
            red = bool(key) and all(k in accent for k in key)
            out.append((word, x, y - .04 * s, s, "r" if red else "k"))
            x += step(word, s)
    return tuple(out)


def n_(rows):
    return len(rows)


# ---- kernels --------------------------------------------------------------------------------------------------------------------------
@jit
def _zoomblur(S_, D, cx, cy, s0, s1, tx, ty, n):
    """average of n enlarged copies, scales s0..s1 about (cx, cy); the centre is moved to (cx + tx, cy + ty)"""
    h, w = D.shape
    for y in range(h):
        for x in range(w):
            a = 0.0
            for k in range(n):
                s = s0 + (s1 - s0) * ((k + .5 + .95 * (((x * 7 + y * 13 + (x >> 3) * 3 + (y >> 2) * 5) % 16) / 16.0 - .47)) / n)
                i, j = int((x - cx - tx) / s + cx), int((y - cy - ty) / s + cy)
                i, j = min(w - 1, max(0, i)), min(h - 1, max(0, j))
                a += S_[j, i]
            D[y, x] = a / n


@jit
def _planeblur(S_, D, M, left):
    """average of the picture seen from several camera positions; M[k] maps an output pixel to the picture"""
    h, w = D.shape
    n = M.shape[0]
    for y in range(h):
        for x in range(left, w):
            a, c = 0.0, 0
            for k in range((x * 3 + y * 5 + (x >> 2) + (y >> 1)) % 6, n, 6):
                m = M[k]
                X, Y = x + .5, y + .5
                a += _bil(S_, min(w - 1.0, max(0.0, m[0, 0] * X + m[0, 1] * Y + m[0, 2] - .5)), min(h - 1.0, max(0.0, m[1, 0] * X + m[1, 1] * Y + m[1, 2] - .5)))
                c += 1
            D[y, x] = a / c


@jit
def _join(R, G, WR, WG, edge, soft, shade):
    """the wall with the words stands in front of the board, left of `edge`, and throws a shadow on it"""
    h, w = R.shape
    for y in range(h):
        for x in range(w):
            d = x + .5 - edge
            if d <= -.5:
                R[y, x], G[y, x] = WR[y, x], WG[y, x]
            elif d < 90 * soft and shade > 0:
                k = min(1.0, d + .5)
                s = 1 - shade * .55 * math.exp(-(max(0.0, d) / (26.0 * soft)) ** 1.2)
                R[y, x] = R[y, x] * s * k + WR[y, x] * (1 - k)
                G[y, x] = G[y, x] * s * k + WG[y, x] * (1 - k)


@jit
def _light(R, G, g, k0, a, b):
    """wandering daylight g: lights what is there; b: what it adds on a black wall"""
    h, w = R.shape
    for y in range(h):
        for x in range(w):
            v = k0 + a * g[y, x]
            R[y, x] = R[y, x] * v + b * g[y, x]
            G[y, x] = G[y, x] * v + b * g[y, x]


@jit
def _spot(R, G, cx, cy, r, e):
    h, w = R.shape
    for y in range(h):
        for x in range(w):
            d = math.sqrt((x - cx) ** 2 + (y - cy) ** 2) / r
            m = .055 + 1.02 / (1 + math.exp(min(40.0, (d - 1.0) / .10))) + .05 * math.exp(-(d / 2.4) ** 2)
            m = 1 + (m - 1) * e
            R[y, x] *= m
            G[y, x] *= m


class Show:
    def __init__(self, path):
        self.tl = TL.Timeline(path)
        self.b, self.f = BD.Board(), FM.Film(self.tl.nf)
        self.R, self.G, self.X, self.Y, self.U, self.V = (np.zeros((H, W), np.float32) for _ in range(6))
        self.marks = [r.t0 for r in self.tl.runs]
        self.plates = {}
        self.giants = {id(r): self._cast(r) for r in self.tl.runs if r.kind == "board"}
        self.cut = {}
        for q in {(k, c, r.dark) for r in self.tl.runs if r.kind == "board" for k, c, *_ in self.giants[id(r)]} | {(k, "black", True) for k in self.STARS}:
            self.cutout(*q)
        self.flow = {}

    # ---- one large piece where no words stand ----------------------------------------------------------------------------------------------
    STARS = ("king", "knight", "queen")

    @staticmethod
    def _cast(run):
        """who stands beside the board while there are no words: the piece the moment belongs to"""
        out = []
        for b in run.beats:
            if b.get("line") or b["t1"] - b["t0"] < 1.4:
                continue
            m = [m for m in run.moves if b["t0"] <= m["t"] < b["t1"]]
            his = [q for q in m if (q["piece"].islower()) == run.flip and q["piece"] not in "pP"]
            p = next((q["piece"] for q in m if q["emph"] in TL.HARD), his[-1]["piece"] if his else "k" if run.flip else "K")
            q = [DR.KIND[p.lower()], "white" if p.isupper() else "black", b["t0"], b["t1"]]
            if out and out[-1][:2] == q[:2] and out[-1][3] == q[2]:
                out[-1][3] = q[3]
            else:
                out.append(q)
        return out

    def cutout(self, kind, colour, dark):
        if (kind, colour, dark) not in self.cut:
            sys.path.insert(0, str(L.ROOT / "edits"))
            from photo_set import cutout
            im, m = cutout(kind, colour, yaw=20 if kind != "king" else 0, pitch=3, lens=120, light="rim" if dark and colour == "black" else "studio", size=1100, aspect=.86 if kind in ("pawn", "knight") else .8, meta=True)
            a = im[..., 3].astype(np.float32) / 255
            l = (np.linspace(0, 1, 256) ** 2.2).astype(np.float32)[im[..., 0]] * (1.0 if colour == "white" else 1.25)
            s = m["top"][1]
            self.cut[kind, colour, dark] = (np.ascontiguousarray(l * a), np.ascontiguousarray(a), m["base"][0], m["base"][1], m["base"][1] - s, cv2.GaussianBlur(a, (0, 0), 24))
        return self.cut[kind, colour, dark]

    def giant(self, R, G, kind, colour, t, t0, t1, x, y, size, dark, alpha=1.0):
        """slides in like a line of words; size = height in px"""
        if DR.LOG is not None:
            return
        P_, A, fx, fy, h, soft = self.cutout(kind, colour, dark)
        size *= dict(pawn=.80, rook=.86, knight=.94, bishop=.95).get(kind, 1.0) * (1 + .010 * (t - t0))
        u, v = clamp((t - t0) / .55), clamp((t - t1 + .24) / .24)
        x += -1000 * (1 - out5(u)) - 1100 * v ** 3 + 3 * (t - t0)
        s = K * size / h
        rot = .010 * math.sin((t - t0) * .8)
        if not dark:
            ink(R, G, soft, aff(s, s, K * (x + 34), K * (y + 14), rot, ox=fx, oy=fy), .34 * alpha, .05, .05, H, 0)
        sprite(R, G, P_, A, aff(s, s, K * x, K * y, rot, ox=fx, oy=fy), alpha, 1.0, H)

    # ---- the board -----------------------------------------------------------------------------------------------------------
    CX, CY = (L.EDGE + L.W0) / 2, L.H0 / 2              # the middle of the window; at rest the middle of the board stands a little right of it
    BXM, BYM = L.BX + 4 * L.SQ, L.BY + 4 * L.SQ

    def cam(self, run, t):
        """(camera, left edge of the window)"""
        z, x, y, kick, jx, jy = 1.0, self.BXM, self.BYM, 0.0, 0.0, 0.0
        dx, dy = 0.0, 0.0
        for i, m in enumerate(run.moves):               # every landing gives the camera a small push and moves the frame on
            d = t - m["t"]
            if -.03 < d < .8:
                kind = "key" if m["emph"] in TL.HARD else "check" if m["emph"] == "check" or m["check"] else "take" if m["cap"] is not None else "move"
                on = clamp((d + .03) / .03) if d < 0 else 1.0
                k = dict(move=.010, take=.020, check=.030, key=.055)[kind] * on * math.exp(-max(0, d) / .13)
                z += k
                fx, fy = BD.sq_xy(m["b"], run.flip)
                x += (fx - self.BXM) * k * 1.4
                y += (fy - self.BYM) * k * 1.4
                q = dict(move=3., take=6., check=10., key=17.)[kind] * on * math.exp(-max(0, d) / .085)
                jx, jy = jx + .5 * q * math.sin(d * 71 + i), jy + q * math.cos(d * 58)
                kick += (-1) ** i * dict(move=.0015, take=.004, check=.008, key=.012)[kind] * on * math.exp(-max(0, d) / .15)
            u = (d + .10) / .34
            if u > 0:
                n, p = self.place(i), self.place(i - 1) if i else (0, 0, 0, 0)
                e = ease(min(1.0, u))
                dx, dy, z, kick = dx + (n[0] - p[0]) * e, dy + (n[1] - p[1]) * e, z + (n[2] - p[2]) * e, kick + (n[3] - p[3]) * e
        z *= 1.0 + .010 * math.sin(2 * math.pi * t / 11)
        rot = .0028 * math.sin(2 * math.pi * t / 15) + kick
        c = BD.Cam(x, y, z, rot, self.BXM + 5 * math.sin(2 * math.pi * t / 13) + jx + dx, self.BYM + 4 * math.sin(2 * math.pi * t / 9 + 1) + jy + dy)
        for j, ev in enumerate(run.ev):
            if ev[0] <= t < ev[3]:
                return self.event(run, j, t, c, L.EDGE)
        c.lx = self.BXM
        return c, L.EDGE

    def event(self, run, j, t, base, edge):
        """the camera of event j at time t: on its way from the whole board (or from the event before) to its frame, there, or on its way back"""
        t0, t1, t2, t3, cx, cy, z1, kind, full, chained = run.ev[j]
        c = base
        if t < t1:
            u = (t - t0) / max(.01, t1 - t0)
            e = u ** 2.7 if kind == "hit" else ease(u)
            if chained:
                c, edge = self.event(run, j - 1, run.ev[j - 1][3] - 1e-4, base, edge)
                e = ease(u) if kind != "hit" else io(u, 2.4)
        elif t < t2:
            e = 1 + (.05 * math.exp(-(t - t1) / .09) * math.sin((t - t1) * 26) if kind == "hit" and not chained else 0)
        else:
            e = 1 - ease(clamp((t - t2) / max(.01, t3 - t2)))
        z1 *= 1 + (.018 if kind == "hit" else .010) * max(0.0, t - t1)              # never still
        wx = L.W0 / 2 if full else self.CX
        X, Y = L.BX + cx * L.SQ, L.BY + cy * L.SQ
        # zoom goes evenly, the centre goes with it
        z0 = c.z / K
        zz = z0 * (z1 / z0) ** e
        k = (1 / zz - 1 / z0) / (1 / z1 - 1 / z0) if abs(z1 / z0 - 1) > .02 else e
        ax, ay = [v / K for v in c.pt(X, Y)]
        f = zz / z0 * (1 - k)
        rot = base.rot + (.012 if j % 2 else -.012) * (1 if kind == "hit" else .5)
        g = BD.Cam(X, Y, zz, c.rot + (rot - c.rot) * e, wx + (ax - wx) * f, self.CY + (ay - self.CY) * f)
        g.lx = (np.linalg.inv(g.mat()) @ [K * wx, K * self.CY, 1])[0]
        return g, edge + ((0.0 if full else L.EDGE) - edge) * ease(clamp(e * 1.15))

    @staticmethod
    def place(i):
        """where the frame rests after move i: x, y, zoom, tilt"""
        return 5 * math.sin(i * 2.4), 5 * math.cos(i * 1.7), .004 * (1 + math.sin(i * 3.1)), (.0045 if i % 2 else -.0045) * (.6 + .4 * abs(math.sin(i * 2.4)))

    def within(self, run, t):
        return min(run.t1 - 1e-4, max(run.t0, t))

    def board(self, run, t):
        self.b.use(run)
        R, G, dark = self.R, self.G, run.dark
        cam, edge = self.cam(run, t)
        self.b.back(self.U, self.V, dark, 6 * math.sin(t * .4))
        self.column(self.U, self.V, run, t)
        if edge > 4:
            R[:], G[:] = self.U, self.V
        M = None
        db = .30 / L.FPS                                # shutter
        if any(e[0] - .1 < t < min(e[3], 1e8) + .1 and not e[1] + .3 < t < e[2] - .1 for e in run.ev) or any(-.1 < t - m["t"] < .3 for m in run.moves):
            ends = [self.cam(run, self.within(run, t + q))[0].mat() for q in (-db, db)]
            v = max(np.abs((ends[1] - ends[0]) @ [x, y, 1])[:2].max() for x, y in ((L.BX, L.BY), (L.BX + 968, L.BY), (L.BX, L.BY + 968), (L.BX + 968, L.BY + 968)))
            if v > 2.5:                                 # draw the widest view of the shutter time and mix all its positions
                cs = [self.cam(run, self.within(run, t - db + 2 * db * (k + .5) / 48))[0] for k in range(48)]
                wide = min(cs, key=lambda q: q.z)
                M = np.array([wide.mat() @ np.linalg.inv(q.mat()) for q in cs])
                keep, cam = cam, wide
        self.b.draw(R, G, t, cam, dark=dark, ghost=run.not_played)
        if M is not None:
            q = max(0, int(K * edge) - 2)               # the wall in front needs none of it
            _planeblur(G, self.Y, M, q)
            _planeblur(R, self.X, M, q)
            R[:, q:], G[:, q:] = self.X[:, q:], self.Y[:, q:]
            cam = keep
        left = cam.pt(L.BX, L.BY + 484)[0] / K - BD.RIM
        cut = clamp((edge - left + 24) / 60)            # the wall in front counts only when the board comes behind it
        if cut > 0 or M is not None:
            _join(R, G, self.U, self.V, K * edge, K, cut * clamp(edge / 300))
        self.daylight(R, G, run, t)
        # mate: the light goes out over everything but the two of them
        for m in run.moves:
            if m["mate"] and t > m["t"] + .25:
                p = [BD.sq_xy(m[q], run.flip) for q in ("b", "king")]
                c = cam.pt((p[0][0] + p[1][0]) / 2, (p[0][1] + p[1][1]) / 2 - .33 * L.SQ)
                r = (math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]) / 2 + 1.0 * L.SQ) * cam.z
                keep_ = self.X
                keep_[:], self.Y[:] = R, G
                _spot(R, G, *c, r, .80 * ease(clamp((t - m["t"] - .25) / .5)))
                n = int(K * edge)                       # the words stay lit
                R[:, :n], G[:, :n] = keep_[:, :n], self.Y[:, :n]
        if run.not_played:
            self.tag(R, G, t, run)

    @lru_cache(None)
    def _window(self):
        """daylight through a window: soft slanted panes, at a quarter of the size of the world"""
        n = 1100
        a = np.zeros((n, n), np.float32)
        for i in range(2):
            for j in range(3):
                x, y = 250 + i * 330, 60 + j * 330
                cv2.fillPoly(a, [np.int32([(x + 150, y), (x + 440, y), (x + 290, y + 290), (x, y + 290)])], 1.0)
        return cv2.GaussianBlur(a, (0, 0), 17)

    def daylight(self, R, G, run, t, strong=1.0):
        """the light of a window wanders over wall and board, dust floats in it far out of focus"""
        w, h = W // 4, H // 4
        u = t - run.t0 + 7 * (self.tl.runs.index(run) % 5)
        C = np.diag([K / 4, K / 4, 1.0]) @ np.array([[1.9, 0, -900 + 34 * u % 2600], [0, 1.9, -720 + 9 * u % 500], [0, 0, 1.0]])
        g = cv2.warpAffine(self._window(), C[:2].astype(np.float32), (w, h), borderValue=0)
        g = np.maximum(g, cv2.warpAffine(self._window(), (C @ [[1, 0, 860], [0, 1, 40], [0, 0, 1]])[:2].astype(np.float32), (w, h), borderValue=0))
        d = np.zeros_like(g)
        for k in range(18):
            r = (2.0 + 3.0 * ((k * .618) % 1)) * K
            x = (k * 137.5 * K + (9 + 7 * math.sin(k)) * 2.2 * K * t + 16 * math.sin(t + k)) % (w + 40) - 20
            y = (k * 211.3 * K - (7 + 5 * math.cos(k * 1.3)) * 2.2 * K * t + 12 * math.cos(t * .9 + k * 2)) % (h + 40) - 20
            cv2.circle(d, (int(x * 16), int(y * 16)), int(r * 16), 1.0, -1, cv2.LINE_AA, 4)
        g = cv2.resize(g + cv2.GaussianBlur(d, (0, 0), 2.2 * K) * .20, (W, H), interpolation=cv2.INTER_LINEAR)
        _light(R, G, g, .85 if not run.dark else .86, (.24 if run.dark else .32) * strong, .016 * strong if run.dark else 0.0)

    # ---- the column beside the board --------------------------------------------------------------------------------------------------------
    BOX = (L.COL[0], 205, L.COL[1], 815)

    def words(self, R, G, spans, t, box, dark, cap=230, creep=2.5, centre=.5, **kw):
        for line, accent, t0, t1, grow in spans:
            if not t0 <= t < t1:
                continue
            q = poster(line, accent, box, cap, centre=centre)
            rows = sorted({p[2] for p in q})
            for j, (word, x, y, size, c) in enumerate(q):
                n = rows.index(y)
                z = 1.0
                if grow:                                # only the newest word is red
                    if t < grow[j]:
                        continue
                    if any(grow[j] < k <= t for k in grow):
                        c = "k"
                    if grow[j] > t0:
                        z, n = 1 + .24 * math.exp(-(t - grow[j]) / .05), -9
                if t <= t0 + .07 * n:
                    continue
                u, v = 1.0 if n < 0 else clamp((t - t0 - .07 * n) / .42), clamp((t - t1 + .20 + .03 * (len(rows) - 1 - max(0, n))) / .20)
                if v >= 1:
                    continue
                off = lambda u, v: -1000 * (1 - out5(u)) - 1050 * v ** 3
                dx = off(u, v) + creep * 5 * (1 - math.exp(-(t - t0) / 5))
                vx = (off(clamp(u + .04), clamp(v + .08)) - off(clamp(u - .04), clamp(v - .08))) * .42 if 0 < u < 1 or 0 < v < 1 else 0.0
                text(R, G, word, x + dx - width(word, size) * (z - 1) / 2, y + size * .3 * (z - 1), size, inkof(c, dark), vx=vx, zoom=z, over=dark or c == "r", **kw)

    def column(self, R, G, run, t):
        dark, x = run.dark, L.COL[0]
        u = out3((t - run.t0) / .4) if run.into != "dive" else 1.0
        lab = next((b["board"].get("label") for b in reversed(run.beats) if b["t0"] <= t and b["board"].get("label")), None) or run.beats[0]["board"].get("label") or ""
        who, _, where = lab.partition(", ")
        who = who.replace(" - ", " \u2013 ")
        if lab:
            s = min(52, 700 / max(1, width(who, 100, 700, -.03)) * 100)
            text(R, G, who, x, 104, s, inkof("k", dark), u, wght=700, track=-.03, over=dark)
            text(R, G, where, x, 150, 36, inkof("g", dark), u, wght=520, track=-.015, over=dark)
        self.words(R, G, run.spans, t, (x, 300, L.COL[1], 815) if run.not_played else self.BOX, dark)
        for kind, c, t0, t1 in self.giants.get(id(run), ()):
            if t0 <= t < t1:
                self.giant(R, G, kind, c, t, t0, t1, 445, 778, 590, dark)
        # the move on the board
        k = [m for m in run.moves if m["t"] - .05 <= t]
        a = t - run.t0
        stay = min([MARK_TIME] + [max(.9, m["t"] - run.t0) for m in run.moves[:1]])       # until the first move lands
        gone = clamp((a - stay) / .15) if run.jump else 1.0
        if run.jump and gone < 1:
            s = 118
            n = (run.first + 2) // 2
            dx = -900 * (1 - out5(a / .35))
            vx = 0.0 if a > .3 else 900 * (1 - clamp(a / .35)) ** 4 * 5 / .35 / L.FPS
            text(R, G, "move", x + dx, 926, s, inkof("k", dark), 1 - gone, vx=vx, over=dark)
            w = width("move ", s)
            text(R, G, str(n), x + dx + w, 926, s, inkof("r", dark), 1 - gone, vx=vx, over=True)
        elif k or run.prev_san:
            m = k[-1] if k else dict(t=run.t0 - 9, ply=run.first, emph="none", mate=False, san=run.prev_san)
            d = t - m["t"]
            num, s = TL.number(m["ply"]), 92
            e = 1 + .16 * math.exp(-max(0, d) / .06) * (d > -.05)
            text(R, G, num, x, 926, s, inkof("g", dark), gone, wght=560, track=-.035, over=dark)
            hard = m["emph"] in TL.HARD or m["mate"]
            text(R, G, m["san"], x + width(num, s, 560, -.035) + 12, 926, s * 1.0, inkof("r" if hard else "k", dark), gone, wght=800, track=-.035, zoom=e, over=dark or hard)
        self.progress(R, G, t, dark, run)

    def progress(self, R, G, t, dark, run):
        """one thin stroke per chapter; the part we have seen is red"""
        ch, x0, x1, y = self.tl.chapters, L.COL[0], L.COL[1] - 6, 1010
        if not ch or DR.LOG is not None and False:
            return
        cur = next((c for c in ch if c["t0"] <= t < c["t1"]), None)
        if cur and cur.get("title"):
            text(R, G, cur["title"].lower(), x0, y - 20, 34, inkof("g", dark), 1.0, wght=600, track=-.015, over=dark)
        if DR.LOG is not None:
            return
        gap, T0, T1 = 10.0, ch[0]["t0"], ch[-1]["t1"]
        k = (x1 - x0 - gap * (len(ch) - 1)) / (T1 - T0)
        x = x0
        for c in ch:
            w = (c["t1"] - c["t0"]) * k
            self.bar(R, G, x, x + w, y, 7, GREY_ON_DARK if dark else (.42, .42), .55)
            f = clamp((t - c["t0"]) / (c["t1"] - c["t0"]))
            if f > 0:
                self.bar(R, G, x, x + w * f, y, 7, inkof("r", dark), 1.0)
            x += w + gap

    @staticmethod
    def bar(R, G, x0, x1, y, h, col, a):
        """a flat bar with soft ends"""
        i0, i1, j0, j1 = int(K * x0), int(math.ceil(K * x1)), int(round(K * y)), int(round(K * (y + h)))
        X = np.arange(i0, i1, dtype=np.float32)
        m = (np.clip(K * x1 - X, 0, 1) * np.clip(X + 1 - K * x0, 0, 1) * a)[None]
        for P, c in ((R, col[0]), (G, col[1])):
            P[j0:j1, i0:i1] += m * (c - P[j0:j1, i0:i1])

    def tag(self, R, G, t, run):
        """the label on everything that did not happen: a red band across the corner of the board"""
        a = out3((t - run.t0) / .3)
        s, size = "not played", 58
        w = width(s, size, 760, -.03) + 56
        x, y = L.COL[0], 196
        if DR.LOG is None:
            self.bar(R, G, x, x + w * a, y, 78, RED_LIGHT, 1.0)
        text(R, G, s, x + 28, y + 57, size, (.95, .95), clamp((t - run.t0 - .12) / .15), wght=760, track=-.03, over=True)

    # ---- pictures ----------------------------------------------------------------------------------------------------------------
    def plate(self, name, u):
        """light and matte of a 3D picture at u = 0..1; between two rendered pictures both are moved along the optical flow and mixed"""
        i = u * (S.NFR - 1)
        q = S.keys()
        a, b = max(v for v in q if v <= i + 1e-6), min(v for v in q if v >= i - 1e-6)

        def get(v):
            if (name, v) not in self.plates:
                d = L.BUILD / "plates" / name
                l, m = load(d / f"{v:05d}.png"), cv2.imread(str(d / f"{v:05d}_m.png"), -1).astype(np.float32) / 255
                if l.shape != (PH, PW):
                    l, m = (cv2.resize(p, (PW, PH), interpolation=cv2.INTER_AREA if l.shape[0] > PH else cv2.INTER_CUBIC) for p in (l, m))
                while len(self.plates) > 5:
                    self.plates.pop(next(iter(self.plates)))
                self.plates[name, v] = l, m
            return self.plates[name, v]
        if a == b:
            return get(a)
        (la, ma), (lb, mb) = get(a), get(b)
        if self.flow.get("key") != (name, a, b):
            g = [np.round(255 * np.sqrt(np.clip(cv2.resize(p, (960, 540), interpolation=cv2.INTER_AREA), 0, 1))).astype(np.uint8) for p in (la, lb)]
            f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g[0], g[1], None)
            self.flow = dict(key=(name, a, b), f=2 * K * cv2.resize(cv2.GaussianBlur(f, (0, 0), 1.5), (PW, PH), interpolation=cv2.INTER_LINEAR))
        f, s = self.flow["f"], (i - a) / (b - a)
        y, x = self.__dict__.setdefault("_grid", np.mgrid[:PH, :PW].astype(np.float32))
        w = lambda P, c: cv2.remap(P, x - c * f[..., 0], y - c * f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mix = lambda p, q: w(p, s) * (1 - s) + w(q, s - 1) * s
        return mix(la, lb), mix(ma, mb)

    @staticmethod
    def u_of(run, t):
        """place on the camera path: slow and even; every second visit goes the other way"""
        D = max(L.SHOT, run.t1 - run.t0 + .1)
        u = (t - run.t0) / D
        return 1 - u if run.turn % 2 else u

    @staticmethod
    def closer(run):
        D = run.t1 - run.t0
        return run.t0 + .52 * D if D > 4.2 else None

    def shot(self, run, t):
        sh, u = S.SHOTS[run.shot], self.u_of(run, t)
        c = sh.cam(u)
        occ, M = None, None
        if DR.LOG is None:
            l, m = self.plate(run.shot, u)
            cut = self.closer(run)
            if cut and t >= cut:                        # a long picture is cut once, to a closer look; the words stay
                z = 1.16 + .006 * (t - cut)
                A = np.float32([[z, 0, K * 1120 * (1 - z)], [0, z, K * 600 * (1 - z)]])
                l, m = (cv2.warpAffine(p, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for p in (l, m))
            self.R[:], self.G[:] = l, l
            occ = np.ascontiguousarray(m, dtype=np.float32)
        if sh.wall is not None:                         # the words are painted on the back wall: px of the picture in the middle of the path -> px now
            c0 = sh.cam(.5)
            M = S.plane(c, sh.wall) @ np.linalg.inv(S.plane(c0, sh.wall))
        cr = 3.0 if sh.wall is not None else -2.5
        self.words(self.R, self.G, run.spans, t, sh.box, sh.dark, cap=250, creep=cr, occ=occ, M=M)

    def card(self, run, t):
        """white type on black"""
        R, G = self.R, self.G
        last = run.end
        if DR.LOG is None:
            BD._wall(R, G, self.b.wall, BD.Cam(960 + 8 * math.sin(t * .4), 540).inv(), .017)
        a, d = t - run.t0, run.t1 - run.t0
        z = 1.0 + .020 * a / max(1, d) * min(d, 4.5) / 4 + .05 * math.exp(-a / .07)
        on = lambda x, y: (960 + (x - 960) * z, 540 + (y - 540) * z)
        c = next((b.get("card") for b in run.beats if b["t0"] <= t < b["t1"]), None) or {}
        x0, x1 = L.MX + 24, L.W0 - L.MX - 64
        put = lambda q: [text(R, G, w, *on(x, y), s, inkof(k, True), zoom=z, over=True) for w, x, y, s, k in q]
        accent = tuple(w for b in run.beats for q in b.get("accent") or [] for w in TL.words(q))
        if last:                                        # the last words of the film and the name, nothing else
            line = c.get("title") or (run.spans[-1][0] if run.spans else None)
            if run.spans:
                line = run.spans[-1][0]
            put(poster(line or "", accent, (x0, 190, x1, 760), 250) if line else ())
            e = ease(clamp((a - min(.9, d * .3)) / .7))
            text(R, G, NAME, *on(x0, 930), 62, PAPER, e, wght=640, track=-.03, zoom=z, over=True)
        elif c.get("title"):
            has = bool(run.spans)
            kick = c.get("kicker")
            title = c["title"].replace(" - ", " \u2013 ")
            q = poster(title, accent, (x0, 300 if kick else 180, x1, 700 if has else 850), 480 if not any(ch.isalpha() for ch in title) else 400, centre=.42)
            free = max(x + width(w, s) for w, x, y, s, _ in q)
            if free < 1240:                             # room for somebody to stand there in the dark
                star = self.STARS[self.tl.runs.index(run) % 3]
                self.giant(R, G, star, "black", t + 9, run.t0, run.t1 + 99, 1500 - 27, 985, 860, True, clamp(a / .3))
            put(q)
            if kick:
                top = min(y - .78 * s for _, _, y, s, _ in q)
                if DR.LOG is None:
                    bx, by = on(x0, top - 62)
                    self.bar(R, G, bx, bx + 74 * out3(a / .35), by - 17, 9, RED_LIGHT, 1.0)
                text(R, G, kick, *on(x0 + 100, top - 44), 54, (.62, .62), clamp(a / .2), wght=640, track=-.012, zoom=z, over=True)
            for line, ac, t0, t1, _ in run.spans:
                if t0 <= t < t1:
                    put(poster(line, ac, (x0, 740, x1, 960), 120))
        else:
            for line, ac, t0, t1, _ in run.spans:
                if t0 <= t < t1:
                    put(poster(line, ac, (x0, 160, x1, 900), 290))
        if DR.LOG is None:
            self.daylight(R, G, run, t, 1.15)

    black = card

    # ---- one frame ---------------------------------------------------------------------------------------------------------------
    def into(self, run, t):
        """the dark place on the picture a dive goes into, px"""
        if run.kind == "shot":
            x, y = S.SHOTS[run.shot].into(S.SHOTS[run.shot].cam(self.u_of(run, t)))
            cut = self.closer(run)
            if cut and t >= cut:
                z = 1.16 + .006 * (t - cut)
                x, y = 1120 + (x - 1120) * z, 600 + (y - 600) * z
            return K * x, K * y
        self.b.use(run)
        pos, _, _ = self.b.state(t)
        done = [m for m in run.moves if m["t"] <= t]
        at = self.tl.cell(run, done[-1]["b"] if done else (run.moves[0]["a"] if run.moves else 28))
        far = lambda s: math.hypot(self.tl.cell(run, s)[0] - at[0], self.tl.cell(run, s)[1] - at[1])
        s = min((s for s, p in pos.items() if p in "kqrbn"), key=lambda s: far(s) - .8 * (pos[s] in "kq"))
        x, y = BD.sq_xy(s, run.flip)
        return self.cam(run, t)[0].pt(x, y - .30 * L.SQ)

    def frame(self, i):
        t = min((i + .5) / L.FPS, self.tl.duration - 1e-4)
        run = self.tl.run_at(t)
        getattr(self, run.kind)(run, t)
        pl, ex, slip = [self.R, self.G], 1.13, 0.0
        for cut, before, after, sign in ((run.t1, self.tl.dive(run), 0, -1), (run.t0, 0, self.tl.rise(run), 1)):
            if not (before and cut - before <= t < cut or after and cut <= t < cut + after):
                continue

            def sc(q):
                return math.exp(2.4 * clamp((q - cut + before) / before) ** 2.6) if sign < 0 else math.exp(2.4 * (1 - clamp((q - cut) / after)) ** 3.4)
            db = .5 / L.FPS
            s0, s1 = sc(max(t - db / 2, cut) if sign > 0 else t - db / 2), sc(min(t + db / 2, cut) if sign < 0 else t + db / 2)
            s = sc(t)
            e = clamp(math.log(s) / 2.4)
            if s > 1.004:
                cx, cy = self.into(run, t)
                n = int(min(34, max(6, abs(s1 - s0) / s * 80)))
                pull = ease(e)
                for k, D in ((0, self.X), (1, self.Y)):
                    _zoomblur(pl[k], D, cx, cy, s0, s1, (W / 2 - cx) * pull, (H / 2 - cy) * pull, n)
                pl = [self.X, self.Y]
            ex *= 1 - .97 * clamp((e - .50) / .42) ** 1.5
        a = t - run.t0
        if run.kind == "shot" and self.closer(run) and 0 <= t - self.closer(run) < 1:
            slip = 12 * math.exp(-(t - self.closer(run)) / .08) * math.cos((t - self.closer(run)) * 32)
        if run.into == "cut" and a < 1.2:               # a cut lets the picture jump in its gate and flash once
            slip = 20 * math.exp(-a / .08) * math.cos(a * 32)
            ex *= 1 + .28 * math.exp(-a / .07)
        for m in run.moves if run.kind == "board" else ():
            d = t - m["t"]
            if 0 <= d < 1.5 and m["emph"] in TL.HARD:
                ex *= 1 + dict(key=.16, sac=.22, mate=.34)[m["emph"]] * math.exp(-d / .14)
                slip += dict(key=7, sac=10, mate=16)[m["emph"]] * math.exp(-d / .09) * math.cos(d * 36)
        if i < 3:                                       # the very first frames come up out of a flash, not out of black
            ex *= 1 + .3 * (3 - i) / 3
        return self.f.develop(pl[0], pl[1], pl[1], i, ex=ex, slip=slip, amp=1.7, dirt=True)


# ---- command line -----------------------------------------------------------------------------------------------------------------------------
_s = None


def _init(path):
    global _s
    cv2.setNumThreads(1)
    if L.VERTICAL:
        from vertical import Show as Tall
        _s = Tall(path)
    else:
        _s = Show(path)


def _one(i):
    return _s.frame(i).tobytes()


def find():
    p = L.BUILD / "timeline.json"
    return p if p.exists() else Path(__file__).resolve().parent / "timeline.mock.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeline")
    ap.add_argument("--stills")
    ap.add_argument("--name", default="still")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--vertical", action="store_true")  # read in layout.py
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--range")
    ap.add_argument("--audio")
    ap.add_argument("--dst")
    a = ap.parse_args()
    path = Path(a.timeline) if a.timeline else find()
    (L.BUILD / "stills").mkdir(parents=True, exist_ok=True)
    if a.stills:
        _init(path)
        for q in a.stills.split(","):
            i = max(0, min(_s.tl.nf - 1, int(float(q) * L.FPS)))
            t = time.time()
            f = L.BUILD / "stills" / f"{a.name}_{float(q):07.2f}.png"
            cv2.imwrite(str(f), _s.frame(i)[..., ::-1])
            print(f, "%.2f s" % (time.time() - t), flush=True)
        return
    line = TL.Timeline(path)
    t0, t1 = (float(x) for x in a.range.split(",")) if a.range else (0.0, line.duration)
    r0, r1 = max(0, round(t0 * L.FPS)), min(line.nf, round(t1 * L.FPS))
    dst = Path(a.dst) if a.dst else L.BUILD / ("draft.mp4" if a.draft else "film.mp4")
    dst.parent.mkdir(parents=True, exist_ok=True)
    snd = None if a.audio == "none" else Path(a.audio) if a.audio else L.ROOT / line.mix if line.mix and (L.ROOT / line.mix).exists() else None
    au = ["-ss", f"{r0 / L.FPS:.4f}", "-t", f"{(r1 - r0) / L.FPS:.4f}", "-i", str(snd)] if snd else []
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(L.FPS), "-i", "-", *au,
                           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast" if a.draft else "faster",
                           "-crf", "24" if a.draft else "20", "-maxrate", "10M" if L.VERTICAL else "12M", "-bufsize", "20M" if L.VERTICAL else "24M", "-x264-params", "keyint=60", "-colorspace", "bt709", "-color_primaries", "bt709",
                           "-color_trc", "bt709", *(["-c:a", "aac", "-b:a", "256k", "-ar", "48000"] if snd else []), "-movflags", "+faststart", str(dst) + ".part.mp4"], stdin=subprocess.PIPE)
    print(path, "| frames", r0, "to", r1, "| sound:", snd or "none", flush=True)
    t = time.time()
    with mp.Pool(a.workers, _init, (path,)) as pool:
        for n, q in enumerate(pool.imap(_one, range(r0, r1), chunksize=10)):
            ff.stdin.write(q)
            if n % 150 == 149:
                print(r0 + n + 1, "/", r1, f"{(n + 1) / (time.time() - t):.2f} fps", flush=True)
    ff.stdin.close()
    assert ff.wait() == 0
    Path(str(dst) + ".part.mp4").replace(dst)
    print("done", dst, f"{time.time() - t:.0f} s, {(r1 - r0) / (time.time() - t):.2f} fps")


if __name__ == "__main__":
    main()
