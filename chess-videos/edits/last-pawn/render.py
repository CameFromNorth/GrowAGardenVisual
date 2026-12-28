"""The edit: light, camera, pictures, words.   render.py --beats -6.2,27.3,..   |  --draft  |  (full)   [--workers N] [--range f0,f1]"""
import argparse
import math
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import chess
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import film as FM                                       # noqa: E402
import fire as FR                                       # noqa: E402
import letters as L                                     # noqa: E402
import pics as PI                                       # noqa: E402
import plan as P                                        # noqa: E402
import shots as S                                       # noqa: E402
import table as TB                                      # noqa: E402
from table import SQ, Cam, clamp, ease, in3, io, out3, out5      # noqa: E402

W, H, T, OUT = P.W, P.H, P.T, P.BUILD
SHUT = .55 / P.FPS / T                                  # open shutter, in beats


def sq(n, dx=0.0, dy=0.0):
    """centre of a square, world px"""
    s = chess.parse_square(n)
    return P.BX + (7 - chess.square_file(s) + .5 + dx) * SQ, P.BY + (chess.square_rank(s) + .5 + dy) * SQ


# ---- the camera at rest: (beat, focus x, y, zoom, where the focus is on screen) ---------------------------------------------------------
REST = [(-9, 540, 1100, 1.0, 1100), (40.4, 540, 1100, 1.0, 1100), (41.9, 512, 1125, 1.09, 1135), (43.9, 506, 1130, 1.12, 1138), (45.3, 540, 1100, 1.0, 1100), (59.1, 540, 1100, 1.0, 1100), (63.2, 706, 948, 1.36, 1010), (81.7, 706, 948, 1.36, 1010), (83.55, 462, 800, 1.30, 1010), (86.5, 470, 800, 1.36, 1010), (99, 470, 800, 1.36, 1010)]        # at the end: his king and our pawn
# ---- events: start, leave, back, [(beat of arrival, square, dx, dy, zoom, tilt), ..], how: slow | glide | hit --------------------------
EVENTS = [
    (2.9, 4.55, 6.0, [(4.0, "d5", 0, -.2, 2.05, .018)], "glide"),                                            # his first step
    (9.1, 10.2, 11.5, [(10.0, "c3", 0, .4, 1.50, -.020)], "hit"),                                            # 5...Bb4
    (14.9, 19.3, 20.5, [(16.0, "c5", -.5, -.2, 2.35, .014), (18.0, "e5", .45, -.2, 2.05, -.022)], "glide"),   # his brother; the first death
    (21.2, 22.3, 23.5, [(22.0, "e3", 0, -.3, 1.45, .020)], "hit"),                                           # 11...Re4+
    (25.2, 28.4, 29.9, [(26.0, "e5", .3, -.2, 1.45, -.016), (27.0, "e5", .3, -.2, 1.78, .020), (28.0, "e5", .3, -.2, 2.15, -.026)], "hit"),
    (31.1, 32.45, 33.7, [(32.0, "e5", .3, -.85, 1.33, .020)], "hit"),                                          # the rook steps back
    (34.2, 40.12, 41.0, [(35.0, "e5", .5, -.1, 1.14, -.012), (37.0, "f6", .4, -.4, 1.42, .014), (38.0, "f6", .4, -.4, 1.66, -.018), (39.0, "f6", .4, -.4, 1.92, .022), (40.0, "f6", .4, -.4, 2.20, -.028)], "hit"),
    (43.9, 45.40, 46.8, [(45.0, "g6", .6, -.1, 1.62, .016)], "glide"),                                       # the queen comes for the king
    (48.3, 53.5, 54.9, [(49.0, "e4", .5, .35, 1.02, .020), (50.0, "e4", .5, .42, 1.04, -.024), (51.0, "e4", .45, .35, 1.06, .024), (52.0, "e4", .55, .42, 1.075, -.026), (53.0, "e4", .45, .35, 1.09, .026)], "hit"),   # stays wide: queens and bishops fall on the wall
    (55.1, 56.55, 57.9, [(56.0, "c4", 0, -.2, 2.10, -.020)], "glide"),                                       # he takes, too
    (63.45, 64.45, 65.5, [(64.0, "b2", -.75, .35, 1.80, -.034)], "hit"),                                     # 31...Rxb2: the blow
]
# ---- dives through a flame: (beat of the cut, beats before, beats after, zoom of the board, zoom of the picture) ------------------------
Z = 8.0
DIVES = [(0.0, .95, 1.15), (66.0, .62, .55), (68.5, .42, .62), (71.0, .62, .55), (73.5, .42, .62), (78.0, .62, .55), (80.5, .42, .62), (87.0, .50, .95)]
# ---- words: (first beat, last beat, [(text, baseline, size)]).  "he" is the pawn, "they" are the other flames ---------------------------
WORDS = [
    (P.B0 - 3, -.50, [("three flames", 300, 160), ("went out", 458, 160)]),
    (-3.85, -.50, [("so this one", 632, 160), ("could burn.", 790, 160)]),
    (.42, 4.35, [("in the beginning", 325, 124), ("there were 32.", 480, 148)]),
    (17.95, 21.6, [("one by one", 384, 100), ("they went out.", 484, 100)]),
    (40.85, 44.5, [("he stood still", 288, 140), ("for 26 moves.", 430, 132)]),
    (55.95, 59.1, [("then he moved.", 425, 118)]),
    (65.85, 68.85, [("first", 330, 176), ("the rook.", 510, 190)]),
    (70.85, 73.85, [("then", 330, 176), ("the bishop.", 510, 176)]),
    (77.85, 80.85, [("then", 330, 176), ("his brother.", 510, 164)]),
    (80.90, 83.62, [("but their light", 382, 100), ("went with him.", 480, 100)], .11),
    (83.65, 87.20, [("white", 330, 180), ("resigned.", 510, 176)], .10),
    (87.20, 89.98, [("one step", 310, 184), ("from the crown.", 478, 132)], .11),
    (90.0, 94.9, [("90 years later", 300, 136), ("he still burns.", 450, 144)]),
]
MARK = {61: (.80, -1.10), 63: (.97, .02), 65: (.95, -.12), 67: (-.88, -.25), 69: (.92, -.25)}       # where the marks burn, seen from the piece
COUNT = [(4.7, 40.7), (44.7, 65.6), (68.9, 70.6), (73.9, 77.6), (80.9, 83.5)]       # when the counter burns


def step(ls, whole=.20):
    """delay from letter to letter: the words are alight after a fifth of a second, or sooner"""
    return min(.011, whole / sum(len(s) for s, _, _ in ls))


class Show:
    def __init__(self, plates=None, most=40):
        self.most = most
        self.tb, self.pc, self.fm = TB.Table(), PI.Pics(Path(plates) if plates else None), FM.Film()
        self.D = np.zeros((H, W, 3), np.float32)
        self.A = np.zeros((H, W, 3), np.float32)

    # ---- which world ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def pic(b):
        for k, (a, c) in P.PICS.items():
            if a <= b < c or (k == "Hook" and b < c) or (k == "End" and b >= a):
                return k
        return None

    # ---- camera on the board ----------------------------------------------------------------------------------------------------------
    @staticmethod
    def rest(b):
        for p, q in zip(REST, REST[1:]):
            if p[0] <= b < q[0]:
                e = ease((b - p[0]) / (q[0] - p[0]))
                return [p[k] + (q[k] - p[k]) * e if k != 3 else p[3] * (q[3] / p[3]) ** e for k in range(1, 5)]
        return list(REST[-1][1:])

    @staticmethod
    def place(i):
        """every landing moves the frame a little, to a new place"""
        return 25 * math.sin(i * 2.4), 15 * math.cos(i * 1.7), .018 * (1 + math.sin(i * 3.1)), (.0125 if i % 2 else -.0125) * (.6 + .4 * abs(math.sin(i * 2.4)))

    @staticmethod
    def toward(c, tx, ty, tz, ty0, e):
        """from camera c to a target; zooms so that the target glides straight to its place"""
        x, y, z, py = c
        r = tz / z
        s = e if abs(r - 1) < 1e-3 else (1 - r ** -e) / (1 - 1 / r)
        return [x + (tx - x) * s, y + (ty - y) * s, z * r ** e, py + (ty0 - py) * e]

    def cam(self, b, focus=None):
        t = P.t_of(b)
        c = self.rest(b)
        rot, sx, sy = .0045 * math.sin(2 * math.pi * b / 23.0), 5 * math.sin(2 * math.pi * b / 17.0), 0.0
        z = 1.0
        for i, m in enumerate(self.tb.moves):
            d = t - self.tb.t[i]
            if -.05 < d < .8:                           # every landing gives the camera a push
                a = .075 if i == 61 else .032 if i in P.GREAT else .040 if 48 <= i <= 52 else .024 if m["cap"] is not None else .010
                k = a * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .13))
                z += k
                if m["cap"] is not None:
                    rot += (-1) ** i * k * .45
                    sy += 260 * k * math.exp(-max(0, d) / .05) * math.sin(max(0, d) * 62)
            if 0 <= i < 61:
                u = (t - self.tb.t[i] + .10) / .36
                if u > 0:
                    n, q = self.place(i), self.place(i - 1) if i else (0, 0, 0, 0)
                    e = ease(min(1.0, u))
                    sx, sy, z, rot = sx + (n[0] - q[0]) * e, sy + (n[1] - q[1]) * e, z + (n[2] - q[2]) * e, rot + (n[3] - q[3]) * e
        d = t - P.t_of(P.RESIGN)                        # the king hits the board
        if -.05 < d < .8:
            k = .034 * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .14))
            z, rot, sy = z + k, rot - k * .45, sy + 300 * k * math.exp(-max(0, d) / .05) * math.sin(max(0, d) * 62)
        q = 1 - ease(clamp((b - 57.0) / 4.0))
        if b > 57:
            n = self.place(60)
            k = 1 - q
            sx, sy, z, rot = sx - n[0] * k, sy - n[1] * k, z - n[2] * k, rot - n[3] * k
        for b0, b2, b3, keys, how in EVENTS:
            if b0 <= b < b3:
                e = 0.0
                cur = c
                prev = b0
                rr = 0.0
                for j, (bk, s, dx, dy, zz, tilt) in enumerate(keys):
                    if b < prev:
                        break
                    st = prev if j == 0 else max(prev, bk - .62)
                    u = clamp((b - st) / (bk - st))
                    e = (u ** 2.6 if how == "hit" else io(u, 2.5)) if u < 1 else 1 + (.05 * math.exp(-(b - bk) / .20) * math.sin((b - bk) * 11) if how == "hit" else 0)
                    x, y = sq(s, dx, dy)
                    cur = self.toward(cur, x, y, zz, 1075, e)
                    rr += (tilt - rr) * min(1.0, e)
                    prev = bk
                if b >= b2:
                    f = io((b - b2) / (b3 - b2), 2.4)
                    cur = self.toward(cur, c[0], c[1], c[2], c[3], f)
                    rr *= 1 - f
                c, rot = cur, rot + rr
        # dives
        for cut, bf, af in DIVES:
            if cut - bf <= b < cut + af:
                e = clamp((b - cut + bf) / bf) ** 2.6 if b < cut else (1 - clamp((b - cut) / af)) ** 2.8
                fx, fy = focus(b) if focus else (540, 1000)
                c = self.toward(c, fx, fy, Z, 930, e)
                rot *= 1 - e
                sx, sy = sx * (1 - e), sy * (1 - e)
        return Cam(c[0], c[1], c[2] * z, rot, 540 + sx, c[3] + sy)

    def flame_of(self, b):
        """world place of the flame the camera falls into or comes out of"""
        t = P.t_of(b)
        ps = self.tb.scene(t)
        if 65 < b < 66 or 70 < b < 71 or 77 < b < 78:
            n = {65: "b2", 70: "b6", 77: "c4"}[int(b)]
            x, y = TB.sq_xy(chess.parse_square(n))
            top = self.tb.pc.top[{65: "rook", 70: "bishop", 77: "pawn"}[int(b)]]
        else:
            h = next(q for q in ps if q["id"] == self.tb.hero)
            x, y, top = h["x"], h["y"] - h["z"] * SQ, self.tb.pc.top["pawn"]
        return x, y - (top * .9613 + .30) * TB.PX

    # ---- light on the board --------------------------------------------------------------------------------------------------------------
    def dark(self, t):
        """how far the board has sunk into the dark: 0 with 32 alive, 1 with 12"""
        x = 0.0
        for td, *_ in self.tb.deaths:
            x += ease(clamp((t - td) / .5))
        return x / 20

    @staticmethod
    def wind(b):
        def f(x):
            lean = low = 0.0
            for b0, d in P.PHRASES:
                u = b - b0 - (.45 * (x / 1080 if d > 0 else 1 - x / 1080)) + .12
                if 0 < u < 3:
                    e = min(1.0, u / .16) * math.exp(-u / .55)
                    lean += d * e * (.95 + .25 * math.sin(u * 13))
                    low += e * .85
            u = b - 64.0 - abs(x - 833) / 2600.0        # the blow on b2 pushes all flames away
            if 0 < u < 3:
                e = min(1.0, u / .10) * math.exp(-u / .50)
                lean += (1 if x > 833 else -1) * e * 1.05
                low += e * .5
            return lean, min(1.0, low)
        return f

    def table(self, D, b):
        t = P.t_of(b)
        k = self.dark(t)
        cam = self.cam(b, self.flame_of)
        amb = .235 * (1 - k) ** 1.1 + .060
        beat = 1 + .20 * math.exp(-(b % 1.0) / .34)
        power = beat * (1 + .10 * k)
        lit = None
        if b < 2:                                       # all flames catch fire on the first drum, from the pawn outwards
            hx, hy = TB.sq_xy(chess.D7)

            def lit(i, x, y):
                u = (t - P.t_of(0) - math.hypot(x - hx, y - hy) / 5200.0) / .10
                return 1.0 if i == self.tb.hero else clamp(u) * (1 + .9 * math.exp(-max(0, u - 1) / 2.2) if u > 1 else 1)
            amb *= ease(clamp((b + .02) / .8))
        others = 1 - .62 * ease(clamp((b - 40.7) / .9)) * (1 - ease(clamp((b - 44.0) / 1.0)))                   # "he stood still": the others step back
        hero = 1.8 + .95 * sum(b >= q for q in P.GIFT) + (.7 + 1.1 * math.exp(-(b % 1.0) / .30)) * (1 - others)       # and his flame beats like a heart
        if 40.7 < b < 45.0:
            amb *= 1 - .45 * (1 - others)
        if 61 < b < 64:                                 # the breath before the sacrifice, then for a moment nearly night
            amb *= (1 - .25 * ease(clamp((b - 61.3) / 1.6))) * (1 - .86 * ease(clamp((b - 63.38) / .40)))
            power *= 1 - .84 * ease(clamp((b - 63.38) / .40))
        elif 64 <= b < 66:
            power *= 1 + 1.1 * math.exp(-(b - 64) * T / .20)
            amb *= 1 + 1.3 * math.exp(-(b - 64) * T / .16)
        sw = [((b - q) / n, k_, xa, xb) for q, n, k_, xa, xb in P.SWEEPS if 0 < b - q < n]
        ps = self.tb.draw(D, t, cam, amb=amb, power=power, wind=self.wind(b), lit=lit, resign=max(0.0, b - P.RESIGN + .85),
                          flare=1.0, hero=hero, fire=P.FIRE[sum(b >= q for q in P.GIFT)], others=others, sweeps=sw)
        if 0 <= b - 64 < 1.8:                           # sparks fly off the rook
            x, y = cam.pt(*sq("b2", 0, .1))
            FR.embers(D, x, y, t - P.t_of(64) + .02, 26, 9, 190 * cam.z, 300 * cam.z, 2.0 * math.exp(-(t - P.t_of(64)) / .32), .9)
        # smoke of the dead
        M = None
        for td, p, s, i in self.tb.deaths:
            u = t - td
            if 0 <= u < 1.5:
                M = np.zeros((H // 2, W // 2), np.float32) if M is None else M
                x, y = TB.sq_xy(s)
                x, y = cam.pt(x, y - (self.tb.pc.top[TB.KIND[p.lower()]] + .05) * TB.PX)
                FR.smoke(M, x / 2, y / 2, u, 1.5, SQ * cam.z * 1.0, 100 + i, .05, 2)
        if M is not None:
            self.pc.fog(D, M, .85 - .35 * k, 1.5)
        if b > P.RESIGN:                                # the white king's flame: a long thread of smoke
            q = next(r for r in ps if r["p"] == "K")
            u = (b - P.RESIGN) * T
            M = np.zeros((H // 2, W // 2), np.float32)
            FR.smoke(M, q["wick"][0] / 2, q["wick"][1] / 2, u, 2.4, SQ * cam.z * 1.75, 77, .06, 3)
            self.pc.fog(D, M, 2.0 * clamp(u / .08), 1.8)
            FR.embers(D, q["wick"][0], q["wick"][1], u, 14, 12, 60 * cam.z, 120 * cam.z, 1.6 * math.exp(-u / .28), .8)
        for i, s in P.GREAT.items():                    # the great moves: marks of fire
            u = t - self.tb.t[i]
            if -.02 < u < 1.05:
                m = self.tb.moves[i]
                x, y = TB.sq_xy(m["b"])
                x, y = cam.pt(x + MARK[i][0] * SQ, y + MARK[i][1] * SQ)
                p = clamp((u + .02) / .07) * (1 - ease(clamp((u - .66) / .36)))
                L.burning(D, s, x, y, 200 if i == 61 else 150, t, p, zoom=cam.z ** .8 * (1 + .35 * math.exp(-max(0, u) / .06)))

    def exposure(self, b):
        t = P.t_of(b)
        x = 1.45
        for td, *_ in self.tb.deaths:                   # each death: a short dip of light
            u = t - td
            if 0 <= u < .8 and self.pic(b) is None:
                x *= 1 - .42 * clamp(u / .04) * math.exp(-u / .17)
        if 64 <= b < 66:
            x *= 1 + .60 * math.exp(-(b - 64) * T / .09)
        if P.RESIGN <= b < P.RESIGN + 2:
            u = (b - P.RESIGN) * T
            x *= 1 - .42 * clamp(u / .04) * math.exp(-u / .20)
        for cut, bf, af in DIVES:
            d = b - cut
            if -.25 < d < .30:
                x *= 1 + .45 * (1 - abs(d) / (.25 if d < 0 else .30))
        return x

    # ---- pictures ------------------------------------------------------------------------------------------------------------------------
    def view(self, b, k):
        """zoom of a picture and what it is about: dives in and out"""
        a, c = P.PICS[k]
        sh = S.SHOTS["Solo" if k in ("Hook", "End") else k]
        hx, hy = S.project(sh.CAM, sh.HEAD)[:2]
        z, x, y, px, py = 1.0, 540.0, 960.0, 540.0, 960.0
        if k == "Hook":                                 # slow push towards the flame
            z = 1.0 + .09 * (b - P.B0) / (0 - P.B0)
            x, y, px, py = hx, hy - 110, hx, hy - 110
        elif k == "End":
            z = 1.0 + .06 * (1 - ease(clamp((b - 86.0) / (c - 86.0))))
            x, y, px, py = hx, hy - 110, hx, hy - 110
        else:
            z = 1.0 + .05 * (b - a) / (c - a)
            t = P.t_of(b) - P.t_of(a) - T               # the floor shakes
            if t > 0:
                py += 17 * math.exp(-t / .09) * math.sin(t * 60)
                px += 6 * math.exp(-t / .10) * math.sin(t * 47 + 1)
        e, tx, ty = 0.0, hx, hy - 120
        for cut, bf, af in DIVES:
            if abs(cut - a) < .01 and b - cut < af and k != "Hook":
                e = (1 - clamp((b - cut) / af)) ** 2.6
                if k != "End":
                    q = S.project(sh.CAM, sh.wick(P.t_of(b) - P.t_of(a)))
                    tx, ty = q[0], q[1] - 110
            if abs(cut - c) < .01 and b > cut - bf:
                e = clamp((b - cut + bf) / bf) ** 2.6
        if e > 0:
            q = 2.6 if k != "Hook" else 3.4
            r = z * q ** e
            s = (1 - q ** -e) / (1 - 1 / q)
            fx, fy = x + (960 * 0 + tx - x) * s, y + (ty - y) * s
            return r, fx, fy, px + (540 - px) * s, py + (930 - py) * s
        return z, x, y, px, py

    def picture(self, D, b, k):
        t = P.t_of(b)
        v = self.view(b, k)
        if k == "Hook":
            u = ease(clamp((b + 3.95) / .7))            # it burns up with the second line
            three, out = [], []
            for q in P.LAST:                            # they flicker once more and go out
                d = (b - q) * T
                three.append(1.0 if d < -.16 else 1.0 + .45 * math.sin((d + .16) / .10 * math.pi) if d < -.06 else max(0.0, 1 - (d + .06) / .06))
                out.append(d)
            self.pc.solo(D, t, v, f=.80 + .55 * u + .9 * u * math.exp(-max(0, b + 3.5) / .5), smoke=.5 * ease(clamp((b + 3.6) / 1.5)), size=.94 + .16 * u + .10 * u * math.exp(-max(0, b + 3.5) / .5),
                         three=three, out=out, rim=.32 + .06 * sum(three))
        elif k == "End":
            c0, c1, c2, c3 = P.CROWN
            e = ease(clamp((b - c0) / (c1 - c0))) * (1 - ease(clamp((b - c2) / (c3 - c2))))
            q = ease(clamp((b - c2) / (c3 - c2)))       # back to the small flame of the first picture
            three = [out3((b - x) / .22) for x in P.BACK]
            self.pc.solo(D, t, v, f=1.62 * (1 - q) + .80 * q, crown=e, smoke=1 - ease(clamp((b - 94.4) / .9)), size=P.FIRE[3] * (1 - q) + .94 * q,
                         shadow=.78 * ease(clamp((b - 87.35) / .9)) * (1 - ease(clamp((b - 89.0) / 1.6))), three=three, give=clamp((b - 94.55) / 1.2) if b < P.BACK[2] else 0.0, rim=.32 + .06 * sum(three))
        else:
            self.pc.death(D, k, t - P.t_of(P.PICS[k][0]), v, n={"Rook": 0, "Bishop": 1, "Brother": 2}[k])

    # ---- one instant, one frame ------------------------------------------------------------------------------------------------------------
    def draw(self, D, b):
        k = self.pic(b)
        D[:] = 0
        if k:
            self.picture(D, b, k)
        else:
            self.table(D, b)

    def blur(self, b):
        """how far things travel while the shutter is open, px"""
        k = self.pic(b)
        a, c = b - SHUT / 2, b + SHUT / 2
        if k:
            if self.pic(a) != k or self.pic(c) != k:
                a, c = b, b
            p, q = self.view(a, k), self.view(c, k)
            f = lambda v, x, y: ((x - v[1]) * v[0] + v[3], (y - v[2]) * v[0] + v[4])
            d = max(math.dist(f(p, x, y), f(q, x, y)) for x, y in ((200, 700), (880, 700), (540, 1500)))
            return d + (12 if k not in ("Hook", "End") and b - P.PICS[k][0] < 1.1 else 0)
        if self.pic(a) or self.pic(c):
            return 0
        p, q = self.cam(a, self.flame_of), self.cam(c, self.flame_of)
        d = max(math.dist(p.pt(x, y), q.pt(x, y)) for x, y in ((p.x - 480 / p.z, p.y - 480 / p.z), (p.x + 480 / p.z, p.y - 480 / p.z), (p.x, p.y + 520 / p.z)))
        return d + self.tb.speed(P.t_of(b)) * p.z * SHUT * T

    def type(self, D, b):
        t = P.t_of(b)
        for b0, b1, ls, *fast in WORDS:
            if b0 - .1 < b < b1 + 1.2:
                n, st = 0, step(ls, *fast)
                for s, y, size in ls:
                    L.text(D, s, 540, y, size, t, on=P.t_of(b0) + n * st if b0 > P.B0 else -9, off=P.t_of(b1) - .30, step=st, lum=1.12, top=.72)
                    n += len(s)
        for a, c in COUNT:
            if a <= b < c + .5:
                n = self.tb.alive(t)
                td = max([q[0] for q in self.tb.deaths if q[0] <= t], default=-9)
                on = max(td, P.t_of(a))
                w = L.width("32", 168)
                k = 1 + .16 * math.exp(-(t - on) / .07)
                g = 1.12 - .30 * self.dark(t)
                L.text(D, str(n), 540 - 148, 272, 168, t, on=on, off=P.t_of(c) - .1, step=0.0, zoom=k, lum=g, top=.72)
                L.text(D, "flames", 540 - 148 + w / 2 + 26, 272, 96, t, on=P.t_of(a), off=P.t_of(c) - .1, anchor="l", lum=g * .92, top=.72)
        if b > 90.5:
            for s, y, size in (("ortueta - sanz, madrid 1933", 536, 42), ("CamefromXegave", 594, 42)):
                L.text(D, s, 540, y, size, t, on=P.t_of(90.9), off=P.t_of(94.9) - .3, wght=600, lum=.62, top=.9, step=.006)

    def frame(self, i):
        b = P.b_of((i + .5) / P.FPS)                    # the middle of the frame: a landing is at most half a frame off the beat
        n = int(min(self.most, max(1, math.ceil(self.blur(b) / 5.2))))
        r = np.random.default_rng(i).uniform(-.5, .5) if n > 1 else 0.0
        k = self.pic(b)
        if n == 1:
            self.draw(self.D, b)
            D = self.D
        else:
            D = self.A
            D[:] = 0
            m = 0
            for j in range(n):
                q = b + SHUT * ((j + .5 + r * .8) / n - .5)
                if self.pic(q) == k:
                    self.draw(self.D, q)
                    D += self.D
                    m += 1
            D /= m
        if k is None:                                   # close to the pieces, the dark closes in behind the words
            z = self.cam(b, self.flame_of).z
            for cut, bf, af in DIVES:
                if cut - bf < b < cut + af:
                    z = 1.0
            s = .93 * ease(clamp((z - 1.16) / .34)) * (1 if b < 57 or b > 84 else 0)
            if s > .01:
                y = np.clip((np.arange(H) - 330) / 330.0, 0, 1).astype(np.float32)
                D *= (1 - s * (1 - y * y * (3 - 2 * y)))[:, None, None]
        self.type(D, b)
        return self.fm.develop(D, i, ex=self.exposure(b))


_s = None


def _init(kw):
    global _s
    cv2.setNumThreads(1)
    _s = Show(**kw)


def _one(a):
    i, scale = a
    im = _s.frame(i)
    if scale != 1:
        im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return im.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beats")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--range")
    ap.add_argument("--plates")
    ap.add_argument("--name", default="s")
    ap.add_argument("--dst")
    ap.add_argument("--most", type=int, default=40, help="instants averaged in one frame at most")
    a = ap.parse_args()
    (OUT / "stills").mkdir(parents=True, exist_ok=True)
    kw = dict(plates=a.plates, most=a.most)
    if a.beats:
        _init(kw)
        for j, q in enumerate(a.beats.split(",")):
            i = max(0, min(P.NF - 1, int(P.f_of(float(q)))))
            t = time.time()
            f = OUT / "stills" / f"{a.name}{j:02d}_{float(q):07.2f}.png"
            cv2.imwrite(str(f), _s.frame(i)[..., ::-1])
            print(f, "%.2f s" % (time.time() - t), flush=True)
        return
    scale = .5 if a.draft else 1
    dst = OUT / (a.dst or ("draft_v.mp4" if a.draft else "full_v.mp4"))
    r0, r1 = (int(x) for x in a.range.split(",")) if a.range else (0, P.NF)
    w, h = int(W * scale), int(H * scale)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", "-",
                           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast" if a.draft else "medium",
                           "-crf", "24" if a.draft else "19", "-maxrate", "14M", "-bufsize", "42M", "-x264-params", "keyint=150:scenecut=0:aq-mode=3:aq-strength=0.9",
                           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
    t = time.time()
    with mp.Pool(a.workers, _init, (kw,)) as pool:
        for n, q in enumerate(pool.imap(_one, [(i, scale) for i in range(r0, r1)], chunksize=6)):
            ff.stdin.write(q)
            if n % 60 == 59:
                print(r0 + n + 1, "/", r1, f"{(n + 1) / (time.time() - t):.1f} fps", flush=True)
    ff.stdin.close()
    assert ff.wait() == 0
    print("done", dst, f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
