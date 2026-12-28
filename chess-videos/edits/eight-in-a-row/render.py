"""The film.   render.py --beats 88.6,101,..   |  --draft [--range f0,f1]  |  (full)   [--workers N]"""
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
import board as BD                                      # noqa: E402
import film as FM                                       # noqa: E402
import plan as P                                        # noqa: E402
import shots as S                                       # noqa: E402
from board import SQ, Cam, clamp, ease, io, mid, out3, sq_xy  # noqa: E402
from draw import _bil, _box, BLUE_INK, DARK_INK, H, KIND, W, WHITE_INK, aff, beam, ink, jit, load, shine, spot, text, veil, width  # noqa: E402

OUT = P.BUILD
pulse = lambda b, b0, d: math.exp(-(b - b0) / d) if b >= b0 else 0.0


@jit
def sprite3(L, E, PL, PE, A, M, k):
    """a grey and blue picture with alpha"""
    x0, x1, y0, y1 = _box(A.shape[0], A.shape[1], M, L.shape[0], L.shape[1])
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    ia, ib, ic, id_ = M[1, 1] / det, -M[0, 1] / det, -M[1, 0] / det, M[0, 0] / det
    for y in range(y0, y1):
        for x in range(x0, x1):
            dx, dy = x + .5 - M[0, 2], y + .5 - M[1, 2]
            sx, sy = ia * dx + ib * dy - .5, ic * dx + id_ * dy - .5
            a = _bil(A, sx, sy) * k
            if a > .002:
                L[y, x] = L[y, x] * (1 - a) + _bil(PL, sx, sy) * k
                E[y, x] = E[y, x] * (1 - a) + _bil(PE, sx, sy) * k


@jit
def ring(E, cx, cy, r, wd, k):
    for y in range(max(0, int(cy - r - 9)), min(E.shape[0], int(cy + r + 10))):
        for x in range(max(0, int(cx - r - 9)), min(E.shape[1], int(cx + r + 10))):
            d = abs(math.hypot(x + .5 - cx, y + .5 - cy) - r)
            if d < 9:
                E[y, x] += k * (min(1.0, max(0.0, wd - d + .5)) + .25 * math.exp(-(d / 5) ** 2))


# ---- camera: (beat, z, screen anchor) -------------------------------------------------------------------------------------------------------------
def right(z, top=480.0):
    """the right edge of the board stays in the picture, the head of a king on the eighth rank at height top"""
    return 1080 + 12 / z - 540 / z, 465 + (960 - top) / z, z


def at(s, z, sx=540.0, sy=1000.0):
    """square s stands at (sx, sy) on the screen"""
    x, y = mid(s)
    return x - (sx - 540) / z, y - (sy - 960) / z, z


WIDE = (540.0, 945.0, 1.0)
CAMS = [  # beat, (x, y, z), way of getting there: s smooth, h a landing
    (95.0, WIDE, "s"), (97.7, WIDE, "s"), (98.3, at("h1", 1.62, 850, 1390), "s"), (99.6, at("h1", 1.70, 850, 1380), "s"), (100.5, WIDE, "s"), (102.35, WIDE, "s"),
    (103.0, at("f1", 1.62, 620, 1370), "h"), (104.6, at("e1", 1.50, 560, 1370), "s"), (105.5, WIDE, "s"), (107.3, WIDE, "s"), (108.0, at("e3", 1.45, 560, 1210), "h"),
    (109.0, at("g3", 1.36, 720, 1330), "h"), (110.4, at("g3", 1.30, 740, 1340), "s"), (111.4, WIDE, "s"), (112.0, right(1.34, 520), "h"), (113.4, right(1.28, 520), "s"), (114.0, WIDE, "h"),
    (117.2, WIDE, "s"), (118.0, right(1.62), "h"), (122.0, right(1.60), "s"), (125.6, right(1.52), "s"), (126.0, right(1.46), "s"), (128.4, right(1.40), "s"), (129.0, right(1.28), "s"),
    (130.4, right(1.26), "s"), (131.0, right(1.14), "s"), (132.4, right(1.13), "s"), (133.0, right(1.04), "s"), (134.4, right(1.03), "s"), (135.0, WIDE, "s"), (137.4, WIDE, "s"),
    (138.0, right(1.86, 500), "h"), (141.0, right(1.94, 500), "s"), (143.95, right(2.04, 500), "s"), (147.9, right(1.45, 500), "s"), (148.0, right(1.45, 500), "s"), (151.55, WIDE, "s")]
HITS = [(103, .5), (104, .4), (108, .6), (109, .9), (112, .9), (114, .7), (118, 1.0), (122, .8), (126, .8), (129, .6), (131, .6), (133, .6), (135, .7), (138, 1.5), (148, 2.2)]


def camera(b):
    k = max(0, sum(c[0] <= b for c in CAMS) - 1)
    if k >= len(CAMS) - 1:
        x, y, z = CAMS[-1][1]
    else:
        (b0, p, _), (b1, q, how) = CAMS[k], CAMS[k + 1]
        if how == "h":                                  # leaves late, arrives with the move
            b0 = max(b0, b1 - .62)
        u = clamp((b - b0) / (b1 - b0))
        e = u ** 2.4 / (u ** 2.4 + (1 - u) ** 1.5 + 1e-9) if how == "h" else ease(u)
        z = math.exp(math.log(p[2]) + (math.log(q[2]) - math.log(p[2])) * e)
        f = (1 / z - 1 / p[2]) / (1 / q[2] - 1 / p[2]) if abs(q[2] - p[2]) > 1e-3 else e
        x, y = p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f
    rot = 0.0
    for h, g in HITS:
        if 0 <= b - h < 1.2:
            d = (b - h) * P.T
            z *= 1 + .030 * g * math.exp(-d / .09)
            y += 9 * g * math.exp(-d / .07) * math.cos(d * 60) / z
            rot += .0045 * g * math.exp(-d / .10) * math.sin(d * 48 + h)
    if b < 95:                                          # the board falls away from us and lands
        u = clamp((b - P.FALL) / .42)
        z *= 1 + 1.5 * (1 - u ** 2.2)
        rot += -.16 * (1 - u ** 2)
        d = (b - P.FALL - .42) * P.T
        if d > 0:
            z *= 1 - .022 * math.exp(-d / .08) * math.cos(d * 42)
    if b > 151.45:                                      # into the rook
        x1, y1 = sq_xy("h8")
        u = clamp((b - 151.45) / .55) ** 2.2
        z2 = z * (1 + 7 * u)
        f = (1 / z2 - 1 / z) / (1 / (8 * z) - 1 / z)
        x, y, z = x + (x1 - 10 - x) * f, y + (y1 - 95 - y) * f, z2
    return Cam(x, y, z, rot)


class Show:
    def __init__(self):
        self.bd = BD.Board()
        self.m = self.bd.moves
        self.tags, self.beaten = P.tags(self.m), P.beaten(self.m)
        self.film = FM.Film()
        self.plates = {}
        self.guns = {}

    # ---- photographs --------------------------------------------------------------------------------------------------------------------------------
    @lru_cache(6)
    def raw(self, shot, i):
        d = OUT / "plates" / shot
        if not (d / f"{i:05d}.png").exists():
            d = OUT / "test" / shot
            i = min((int(f.stem) for f in d.glob("?????.png")), key=lambda q: abs(q - i))
        up = lambda a: a if a.shape == (H, W) else cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC)
        return [up(np.clip(load(d / f"{i:05d}{t}.png"), 0, 4)).astype(np.float32) for t in ("", "e")] + [up(cv2.imread(str(d / f"{i:05d}_m.png"), -1).astype(np.float32) / 255)]

    @lru_cache(4)
    def flow(self, shot, a, b):
        g = lambda i: cv2.resize((np.sqrt(np.clip(self.raw(shot, i)[0], 0, 1)) * 255).astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        up = lambda v: cv2.resize(v, (W, H), interpolation=cv2.INTER_LINEAR) * 2
        return up(f.calc(g(a), g(b), None)), up(f.calc(g(b), g(a), None))

    def photo(self, shot, i):
        """frame i of a photograph; frames between two rendered ones move along the optical flow"""
        sh = getattr(S, shot)
        ks = S.keys(sh)
        i = min(max(i, ks[0]), ks[-1])
        a, b = max(k for k in ks if k <= i), min(k for k in ks if k >= i)
        if a == b or not (OUT / "plates" / shot / f"{b:05d}.png").exists():
            return [q.copy() for q in self.raw(shot, a)]
        u = (i - a) / (b - a)
        fa, fb = self.flow(shot, a, b)
        yy, xx = np.mgrid[:H, :W].astype(np.float32)
        w = lambda q, f, k: cv2.remap(q, xx - f[..., 0] * k, yy - f[..., 1] * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return [(1 - u) * w(p, fa, u) + u * w(q, fb, 1 - u) for p, q in zip(self.raw(shot, a), self.raw(shot, b))]

    def scene(self, shot, i, b, L, E):
        l, e, m = self.photo(shot, i)
        sh = getattr(S, shot)
        L[:], E[:] = l * (1.0 if shot != "End" else .92), np.minimum(e, 2.0) * .85
        # the pool of blue on the floor, and the contour of the rook
        x, y, u = S.project(sh.cam(i), (*sh.HERO, 0))
        x1, y1, _ = S.project(sh.cam(i), (sh.HERO[0], sh.HERO[1] + .9, 0))
        ry = max(6.0, abs(y - y1))
        yy, xx = np.mgrid[:H, :W].astype(np.float32)
        lvl = 1 + .10 * math.sin(b * 2 * math.pi / 2)
        E += .34 * lvl * np.exp(-((xx - x) / (1.0 * u)) ** 2 - ((yy - y) / ry) ** 2) * (1 - m) * np.clip(.35 + 2.2 * L, 0, 1)
        o = (m < .5).astype(np.uint8)
        d, q = cv2.distanceTransform(o, cv2.DIST_L2, 5), cv2.distanceTransform(1 - o, cv2.DIST_L2, 5)
        s = max(.5, u / 480)
        E += lvl * (1 - m) * (1.15 * np.clip(3.4 * s + .5 - np.abs(d - 3.0 * s), 0, 1) + .50 * np.exp(-(d / (13 * s)) ** 1.2) + .18 * np.exp(-(d / (46 * s)) ** 1.4)) * (d > 0)
        E += .55 * m * np.exp(-(q / (7 * s)) ** 1.3)

    # ---- things on the board -----------------------------------------------------------------------------------------------------------------------------
    def gun(self, n):
        if n not in self.guns:
            a = cv2.imread(str(P.CLIPS / f"gun{n[0]}/{n[1]:02d}.png"), -1).astype(np.float32) / 255
            bl, gr, r, al = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
            e = np.clip((bl - r) / .878, 0, 1)
            g = np.clip((r - .122 * e) / np.maximum(1 - .122 * e, .1), 0, 1)
            e = e ** (1 / .72)
            self.guns[n] = tuple(np.ascontiguousarray(v, dtype=np.float32) for v in (g ** 2.2 * .95 * al, e * al, al))
        return self.guns[n]

    def put_gun(self, L, E, cam, which, tail, muzzle, stage, k):
        """tail and muzzle: world places"""
        PL, PE, A = self.gun((which, int(min(12, max(0, stage)))))
        a, b = ((440, 1120), (440, 120)) if which == 1 else ((186, 914), (894, 206))
        p, q = cam.pt(*tail), cam.pt(*muzzle)
        u, v = complex(b[0] - a[0], b[1] - a[1]), complex(q[0] - p[0], q[1] - p[1])
        r = v / u
        M = np.array([[r.real, -r.imag, p[0] - r.real * a[0] + r.imag * a[1]], [r.imag, r.real, p[1] - r.imag * a[0] - r.real * a[1]]])
        sprite3(L, E, PL, PE, A, M, k)

    def guns_now(self, L, E, cam, b, t):
        """gun one beside the rook, gun two behind the bishop; in the windmill the one that gives check lights up for a moment"""
        def one(s, k, stage=12, n=2.7, side=-.60):
            x, y = mid(s)
            self.put_gun(L, E, cam, 1, (x + side * SQ, y + .55 * SQ), (x + side * SQ, y + (.55 - n) * SQ), stage, k)

        def two(k, stage=12, n=2.75):
            x, y = mid("f6")
            d = .30 * SQ
            self.put_gun(L, E, cam, 2, (x - d - n * .7071 * SQ, y + d + n * .7071 * SQ), (x - d, y + d), stage, k)
            x, y = sq_xy("f6")                          # the bishop stands in front of it
            q = BD.PX * cam.z
            self.bd.pc.light(E, "bishop", *cam.pt(x, y), q)
            self.bd.pc.draw(L, E, "w", "bishop", *cam.pt(x, y), q, 1.0, cam.rot, .055 * (x - cam.x) / 540 * min(1.3, cam.z), .95)
            self.bd.pc.light(E, "bishop", *cam.pt(x, y), q, inner=True)
        g1, g2 = P.GUNS
        if g1 <= b < 111.7:
            one("g3", .95 * (1 - clamp((b - 111.2) / .4)), (b - g1) * P.T * 30 / 2)
        if g2 <= b < 114.0:
            two(.95 * (1 - clamp((b - 113.5) / .4)), (b - g2) * P.T * 30 / 2)
        if 118 <= b < 138:                              # rook checks, bishop checks
            i = sum(x <= t + 1e-6 for x in self.bd.t) - 1
            m = self.m[i]
            if m["checkers"] and i % 2 == 0:
                k = .80 * math.exp(-max(0.0, (b - m["beat"]) - .12) / (.30 if b < 128 else .14))
                if k > .04:
                    if m["checkers"] == ["f6"]:
                        two(k)
                    else:
                        one("g7", k, side=-.02) if False else self.put_gun(L, E, cam, 1, (mid("g4")[0], mid("g4")[1] + .3 * SQ), (mid("g7")[0], mid("g7")[1] + .62 * SQ), 12, k)
        if 138 <= b < 144:
            a = clamp((b - 138.0) / .25) * (1 if b >= 141 else .55 + .45 * pulse(b, 138, .5))
            lock = out3((b - 141) / .35) * .16 * SQ if b >= 141 else 0
            x, y = mid("h7")
            self.put_gun(L, E, cam, 1, (x - .64 * SQ, y + 2.62 * SQ - lock), (x - .64 * SQ, y - .02 * SQ - lock), 12, (.62 if b >= 141 else .85) * a)
            two((.62 if b >= 141 else .85) * a)
            if b >= 141:                                # both sights close on the king
                u = out3((b - 141) / .5)
                x, y = sq_xy(self.m[60]["king"] if b < 143.4 else "g8")
                x, y = cam.pt(x, y - .52 * BD.PX)
                r = (1.7 - .95 * u) * SQ * cam.z * (1 + .02 * math.sin(b * 9))
                ring(E, x, y, r, 4.0, 1.5 * u)
                for k in range(4):
                    c, s = math.cos(k * math.pi / 2 + .6 * (1 - u)), math.sin(k * math.pi / 2 + .6 * (1 - u))
                    beam(E, x + c * r * .80, y + s * r * .80, x + c * r * 1.22, y + s * r * 1.22, 3.0, 7, 1.2 * u, .3 * u)

    def under(self, b, t):
        """lines on the squares, under the pieces"""
        bd, f = self.bd, []
        i = sum(x <= t + 1e-6 for x in bd.t) - 1
        m = self.m[i] if i >= 0 else None
        if m and i >= 34 and i % 2 == 0 and m["checkers"]:
            n = (self.m[i + 1]["beat"] - m["beat"]) if i < 62 else 9
            d = (b - m["beat"]) * P.T
            hold = 1 - .45 * clamp((d - .10) / .25)
            king = m["king"]
            g = clamp(d / .07 + .25)
            for c in m["checkers"]:
                f.append(lambda L, E, cam, c=c: bd.ray(E, cam, c, king, g, 1.25 * hold, kg=.55))
            if i == 62:                                 # the bishop holds the rook
                f.append(lambda L, E, cam: bd.ray(E, cam, "f6", "h8", clamp((b - 148.25) / .22), 1.1, kg=.5))
                f.append(lambda L, E, cam: [bd.cross(E, cam, s, 1.35, clamp((b - 148.55 - .28 * j) / .16)) for j, s in enumerate(("f7", "g7", "h7")) if b > 148.55 + .28 * j])
        elif m and i >= 35 and i % 2 == 1:              # the line of the check stays for a moment while the king runs
            pass
        if 114.1 <= b < 118:                            # black's own mate: a cold white line
            g, k = clamp((b - 114.15) / .45), 1 - clamp((b - 117.55) / .35)
            for s in ("b2", "b7"):
                f.append(lambda L, E, cam, s=s: (bd.ray(L, cam, s, "g2", g, .85 * k, core=.024, glow=.09, kg=.30)))
            f.append(lambda L, E, cam: bd.cross(L, cam, "g2", .9 * k, clamp((b - 114.7) / .3), .38, .035))
        if 140.95 <= b < 144:
            def lit(L, E, cam):
                x, y = cam.pt(*mid("h8" if b < 143.2 else "g8"))
                y0 = int(cam.pt(0, P.BY)[1])            # light falls on the board, not on the night above it
                spot(L[max(0, y0):], x, y - 18 * cam.z - max(0, y0), 1.05 * SQ * cam.z, 1.3 * clamp((b - 140.95) / .1))
            f.append(lit)
        if P.TAG0 <= b < P.NO + .25:                    # one of the twelve, shown once: the rook could go back to g3
            k = clamp((b - P.TAG0) / .25) * (1 - clamp((b - P.NO) / .2))
            g = clamp((b - P.TAG0) / .5)
            f.append(lambda L, E, cam: (bd.ray(E, cam, "g7", "g3", g, .55 * k, core=.016, glow=.07), bd.ray(E, cam, "f6", "h8", clamp((b - P.TAG0 - .45) / .25), 1.2 * k)))
        return f

    def over(self, b, t):
        f = []
        if P.TAG0 <= b < P.NO + .25:
            k = clamp((b - P.TAG0 - .3) / .25) * (1 - clamp((b - P.NO) / .2))
            f.append(lambda L, E, cam: self.bd.ghost(L, E, cam, "rook", "g3", k))
        f.append(lambda L, E, cam: self.guns_now(L, E, cam, b, t))
        return f

    def tone(self, b):
        """the seventh rank, empty at the end"""
        def f(tone, blue):
            if b >= 148:
                k = clamp((b - 149.5) / .4) * (1 - clamp((b - 151.2) / .3))
                for x in range(8):
                    q = k * clamp((b - 149.5 - .06 * x) / .2)
                    tone[1, x] *= 1 + .45 * q
                    blue[1, x] += .10 * q
        return [f]

    def drop(self, b):
        """start position: the men come down rank by rank, the hero last"""
        def f(s, p):
            r, c = chess.square_rank(s), chess.square_file(s)
            b0 = 94.62 + .05 * min(r, 7 - r) * 2 + .035 * (c if r > 3 else 7 - c)
            if s == chess.H1:
                b0 = 95.22
            u = (b - b0) / .30
            return (0.0, 1.0) if u >= 1 else (1.6 * (1 - max(0, u) ** 2), clamp(u * 3)) if u > 0 else (0.0, 0.0)
        return f if b < 95.7 else None

    def board(self, b, L, E):
        t = P.t_of(b)
        cam = camera(b)
        hx, hy, _ = self.bd.hero_at(t)
        near = clamp((cam.z - 1) / .6)
        kx, ky = sq_xy("g8")
        w = .35 * clamp((b - 117) / 2)
        sp = (hx + (kx - hx) * w, hy - 60 + (ky - hy) * w, SQ * (3.9 - .6 * near), .58, 1.06)
        if b < 95.6:
            sp = (*sp[:3], .58 * clamp((b - 94) / .3), .58 + .48 * clamp((b - 95.2) / .3))
        if b >= 148:
            sp = (*sp[:2], SQ * 5, .52, 1.10)
        look = dict(under=self.under(b, t), over=self.over(b, t), tone=self.tone(b), drop=self.drop(b), hero=(1 + .7 * pulse(b, 95.5, .5)) if b >= 95.4 else .8, bishop=1 + 1.2 * pulse(b, 112, .4), amt=clamp((b - P.FALL) / .12))
        self.bd.draw(L, E, t, cam, sp, look)
        return cam

    # ---- on the picture --------------------------------------------------------------------------------------------------------------------------------------------
    def eight(self, b, L, E):
        """the men of the seventh rank, small; who is beaten falls over and stays down"""
        k0 = 1 - clamp((b - 140.75) / .25) + clamp((b - 148) / .1) if b < 151.4 else 1 - clamp((b - 151.4) / .2)
        if b < P.ROW_IN or k0 <= 0:
            return
        px, foot = 122.0, 316.0
        beam(L, 60 + 6, foot + 5, 1020 - 6, foot + 5, 1.0, 3.0, .16 * k0, .02 * k0)
        kinds = ("pawn", "bishop", "pawn", "pawn", "knight", "pawn", "pawn", "pawn")
        for n, (s, kd) in enumerate(zip(P.MEN, kinds)):
            u = clamp((b - P.ROW_IN - .05 * n) / .22)
            if u <= 0:
                continue
            x, y = 60 + 120 * (n + .5), foot - 70 * (1 - u) ** 2
            v = (b - self.beaten[s]) * P.T / .30
            rot = 0.0
            if v > 0:
                q = min(1.0, v) ** 2
                rot = 1.50 * q - (.16 * math.sin(math.pi * clamp((v - 1) / .55)) if v > 1 else 0)
                spot(E, x, y - 45, 62, .75 * math.exp(-max(0, v * .30) / .16))
            g = 1.15 - .62 * clamp(v - .5) if v > 0 else 1.15
            self.bd.pc.draw(L, E, "b", kd, x - 46 * ease(clamp(v)), y, px, k0 * u, rot, 0.0, g, pivot=(.27, 0.0))

    def tag(self, b, L, E, cam):
        """'mate in one' at the king, twelve times, struck through by the move he plays instead"""
        if not 118 < b < 140.9:
            return
        for n, (i, b0, b1) in enumerate(self.tags):
            gone = .5 if n == 0 else .34 if b < 128 else .20
            if not b0 <= b < b1 + gone:
                continue
            x, y = sq_xy(self.m[i]["b"])
            sx, sy = cam.pt(x, y - 1.10 * BD.PX)
            size = 90 if cam.z > 1.3 else 82
            w = width("mate in one", size)
            x0 = min(1020 - w, max(60, sx - w / 2))
            a = clamp((b - b0) * P.T / .05 + .3) * (1 - clamp((b - b1 - gone * .55) / (gone * .45)))
            yb = min(sy - 4, 478)
            text(L, E, "mate in one", x0, yb, size, WHITE_INK, a, zoom=1 + .22 * math.exp(-(b - b0) * P.T / .04))
            q = clamp((b - b1) * P.T / .07)
            if q > 0:
                beam(E, x0 - 14, yb - size * .20, x0 - 14 + (w + 28) * q, yb - size * (.20 + .14 * q), 6.5, 13, 1.35 * a, .5 * a)
        k = 1 - clamp((b - 140.6) / .25)
        done = [b1 for _, _, b1 in self.tags if b >= b1]
        for n, b1 in enumerate(done):                   # the tally, in fives
            g, j = n // 5, n % 5
            x = 316 + g * 104 + (j if j < 4 else -1) * 19
            q = clamp((b - b1) * P.T / .06)
            c = 1.1 + .8 * pulse(b, b1, .3)
            if j < 4:
                beam(E, x + 5, 420, x + 5 - 7 * q, 420 + 42 * q, 3.0, 6, c * k, .30 * k)
            else:
                beam(E, x - 4 + 10, 456, x + 6 + 84 * q, 456 - 30 * q, 3.0, 6, c * k, .30 * k)

    def notation(self, b, L, E):
        i = sum(m["beat"] <= b + .09 for m in self.m) - 1
        if i < 0 or b >= 151.4 or P.VOLLEY[0] <= b < P.VOLLEY[1] or 141 <= b < 143.4:
            return
        m = self.m[i]
        s = f"{i // 2 + 1}{'.' if i % 2 == 0 else '...'} {m['san']}"
        text(L, E, s, 60, 462, 54, (.50 + .35 * pulse(b, m["beat"], .25), 0.0), 1.0)

    def words(self, b, L, E):
        for b0, b1, lines, where in P.WORDS:
            if not b0 <= b < b1:
                continue
            t0, t1 = (b - b0) * P.T, (b1 - b) * P.T
            sizes = [s for _, _, s in lines]
            if where == "low":
                veil(L, E, 1090, 1480, .80 * clamp(t0 / .1) * clamp(t1 / .12))
                last = 1476
            elif where == "top":
                veil(L, E, 640, 330, .86 * clamp(t0 / .1) * clamp(t1 / .12))
                last = 392
            else:
                last = 1226 if where == "mid" else None
            ys, y = [], (last if last else 0)
            if last:
                for s in reversed(sizes):
                    ys.insert(0, y)
                    y -= s * .86
                if len(lines) == 1 and where == "top":
                    ys = [372]
            else:
                y = 190 + sizes[0] * .72
                for j, s in enumerate(sizes):
                    if j:
                        y += s * .92
                    ys.append(y)
            for j, ((s, blue, size), y) in enumerate(zip(lines, ys)):
                dly = 0 if j == 0 else P.T * (.5 if b1 - b0 > 2 else .2)
                if t0 < dly:
                    continue
                u = (t0 - dly) / .20
                x, vx = 58.0, 0.0
                if u < 1:                               # comes in along the slant of the letters
                    side = -1 if j % 2 == 0 else 1
                    x += side * 420 * (1 - out3(u))
                    vx = side * 420 * 3 * (1 - clamp(u)) ** 2 / .20 / 30
                a = clamp((t0 - dly) / .07 + .2) * clamp(t1 / .10)
                size = min(size, size * 962 / width(s, size))
                for r, k in ((16, .55), (5, .8)):       # ground of the letters
                    text(L, E, s, x + 3, y + r * .5, size, DARK_INK, a * k * (.5 if where == "photo" else .8), vx=vx, zoom=1.0)
                if blue:
                    text(L, E, s, x, y, size, BLUE_INK, a, vx=vx)
                else:
                    text(L, E, s, x, y, size, WHITE_INK, a, vx=vx)
        if 153.6 <= b < 160.9:
            text(L, E, P.CREDIT, 62, 640, 46, (.62, 0.0), clamp((b - 153.6) / .4) * clamp((160.9 - b) / .2))

    # ---- drawn inserts, over the finished picture ----------------------------------------------------------------------------------------------------------------------
    @lru_cache(None)
    def film_of(self, name):
        """all pictures of a clip (mp4); strips keep only their band"""
        f = P.CLIPS / f"{name}.mp4"
        if not f.exists():
            return None
        v, out = cv2.VideoCapture(str(f)), []
        while True:
            ok, a = v.read()
            if not ok:
                return out
            out.append((a if name == "volley" else a[760:1160])[..., ::-1].copy())

    def clip(self, name, n):
        """picture n of a clip, or None while it does not exist"""
        c = self.film_of(name)
        return c[min(max(n + P.CLIP0.get(name, 0), 0), len(c) - 1)] if c else None

    def strips(self, i, b, out):
        for name, b0, b1, yc, h in P.STRIPS:
            f0, f1 = round(P.f_of(b0)), round(P.f_of(b1))
            if not f0 <= i < f1:
                continue
            u = min(1.0, (i - f0 + 1) / 3, (f1 - i) / 3)
            c = self.clip(name, i - f0)
            if c is None:
                c = np.full((400, W, 3), 92, np.uint8)
            c = cv2.resize(c, (W, round(W * c.shape[0] / c.shape[1])))
            c = c[(c.shape[0] - h) // 2:(c.shape[0] - h) // 2 + h] if c.shape[0] > h else c
            h = c.shape[0]
            sl, y0 = 44, yc - h // 2                    # slanted: the right end is higher
            wd = u * u * (3 - 2 * u)
            left = i - f0 < (f1 - f0) / 2
            xa, xb = (0, W * wd) if left else (W * (1 - wd), W)
            q = np.array([[xa, y0 + sl * (1 - xa / W)], [xb, y0 + sl * (1 - xb / W)], [xb, y0 + h - sl * xb / W], [xa, y0 + h - sl * xa / W]])
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.round(q * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            m = m[y0:y0 + h, :, None].astype(np.float32) / 255
            out[y0:y0 + h] = (out[y0:y0 + h] * (1 - m) + c * m + .5).astype(np.uint8)
            for a, z in ((q[0], q[1]), (q[3], q[2])):
                cv2.line(out, tuple(np.round(a * 16).astype(int)), tuple(np.round(z * 16).astype(int)), (238, 243, 255), 4, cv2.LINE_AA, 4)

    # ---- one picture ---------------------------------------------------------------------------------------------------------------------------------------------------------
    def frame(self, i):
        b = P.b_of(i / P.FPS + 1e-6)
        L, E = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        ex, hard = 1.0, 0.0
        if P.VOLLEY[0] <= b < P.VOLLEY[1]:
            c = self.clip("volley", i - math.ceil(P.f_of(P.VOLLEY[0]) - 1e-6))
            return np.ascontiguousarray(cv2.resize(c, (W, H)) if c is not None else np.full((H, W, 3), 92, np.uint8))
        if b < P.FALL or b >= P.END[0]:
            shot = "Hook" if b < P.HOOK[1] else "Row" if b < P.FALL else "End"
            self.scene(shot, i, b, L, E)
            if shot == "End":
                ex = 1 + 1.6 * pulse(b, 152, .10)
                k = clamp((b - 160.3) / .6)
                L *= 1 - k
                E *= 1 - .9 * k
            ex *= clamp((P.FALL - b) / .10) if b < P.FALL else 1
            self.words(b, L, E)
            return self.film.develop(L, E, i, ex, hard=0.0).copy()
        # the board: several moments a frame when the camera is fast
        half = .5 / P.FPS / P.T * .55
        c0, c1 = camera(b - half), camera(b + half)
        far = max(math.hypot(*(np.subtract(c0.pt(x, y), c1.pt(x, y)))) for x, y in ((c0.x - 400 / c0.z, c0.y - 700 / c0.z), (c0.x + 400 / c0.z, c0.y + 700 / c0.z)))
        n = int(min(26 if b > 151.4 or b < 94.6 else 9, max(1, far / 7)))
        if n == 1:
            cam = self.board(b, L, E)
        else:
            A, B = np.zeros_like(L), np.zeros_like(E)
            for j in range(n):
                cam = self.board(b + half * (2 * j / (n - 1) - 1), A, B)
                L += A / n
                E += B / n
            cam = camera(b)
        if P.STOP[0] <= b < P.VOLLEY[0]:
            hard = clamp((b - 141) / .06)
        if b >= 151.45:
            ex = 1 + 1.2 * clamp((b - 151.7) / .3)
        for h, g in ((118, .25), (138, .45), (148, .8)):
            ex *= 1 + g * pulse(b, h, .07)
        self.eight(b, L, E)
        self.notation(b, L, E)
        self.tag(b, L, E, cam)
        self.words(b, L, E)
        out = self.film.develop(L, E, i, ex, hard=hard).copy()
        if hard > 0:                                    # everything but the king steps back into the dark
            x, y = cam.pt(*sq_xy("h8" if b < 143.2 else "g8"))
            yy, xx = np.mgrid[:H, :W].astype(np.float32)
            k = .40 + .60 * np.exp(-((xx - x) ** 2 + (yy - y + 90) ** 2) / 430.0 ** 2)
            k = 1 - hard * (1 - np.maximum(k, np.clip((455 - yy) / 40, 0, 1)))
            out = (out * k[..., None] + .5).astype(np.uint8)
        self.strips(i, b, out)
        return out


_s = None


def _init():
    global _s
    cv2.setNumThreads(1)
    _s = Show()


def _one(a):
    i, scale = a
    f = _s.frame(i)
    return (f if scale == 1 else cv2.resize(f, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beats")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--range")
    ap.add_argument("--dst")
    a = ap.parse_args()
    (OUT / "stills").mkdir(parents=True, exist_ok=True)
    if a.beats:
        _init()
        for q in a.beats.split(","):
            t = time.time()
            f = OUT / "stills" / f"{float(q):07.2f}.png"
            cv2.imwrite(str(f), _s.frame(min(P.NF - 1, int(P.f_of(float(q)))))[..., ::-1])
            print(f, "%.2f s" % (time.time() - t), flush=True)
        return
    scale = .5 if a.draft else 1
    r0, r1 = (int(x) for x in a.range.split(",")) if a.range else (0, P.NF)
    dst = OUT / (a.dst or ("draft_v.mp4" if a.draft else "full_v.mp4"))
    w, h = int(W * scale), int(H * scale)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                           "-c:v", "libx264", "-preset", "veryfast" if a.draft else "medium", "-crf", "23" if a.draft else "18", "-maxrate", "16M", "-bufsize", "48M", "-x264-params", "keyint=60:scenecut=0",
                           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
    t = time.time()
    with mp.Pool(a.workers, _init) as pool:
        for n, q in enumerate(pool.imap(_one, [(i, scale) for i in range(r0, r1)], chunksize=6)):
            ff.stdin.write(q)
            if n % 100 == 99:
                print(r0 + n + 1, "/", r1, f"{(n + 1) / (time.time() - t):.1f} fps", flush=True)
    ff.stdin.close()
    assert ff.wait() == 0
    print("done", dst, f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
