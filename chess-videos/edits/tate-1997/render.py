"""The edit: scenes, type, camera, lamp.   render.py --beats 2,18.5,..   |  --draft  |  (full)   [--range f0,f1] [--alt = other opening] [--plates low]"""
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
from board import clamp, ease, io, out5                 # noqa: E402
from draw import _bil, H, W, jit, load, text, width     # noqa: E402

OUT = P.BUILD
PAPER, RED, DIM = (.86, .86), (.80, .016), (.34, .34)
sq = lambda s: chess.parse_square(s)
# ---- type above the board: (first beat, last beat, [(words, x, baseline, size, ink, side it comes from)]) ----------------------------------------
CAPS = [
    (8.5, 15.0, [("1997.", 58, 268, 160, PAPER, 1), ("move 17", 604, 268, 112, (.55, .55), 1), ("a grandmaster", 58, 412, 144, PAPER, -1), ("sat down.", 58, 560, 156, PAPER, 1)]),
    (17.6, 24.6, [("he gave away", 58, 366, 164, PAPER, -1), ("a knight.", 58, 540, 200, PAPER, 1)]),
    (33.2, 38.6, [("then", 58, 366, 200, PAPER, 1), ("the other.", 58, 540, 200, PAPER, -1)]),
    (46.6, 54.8, [("now the king", 58, 330, 160, PAPER, 1), ("stood in", 58, 440, 130, PAPER, -1), ("the open.", 58, 560, 150, PAPER, 1)]),
    (61.2, 67.6, [("then he took", 58, 366, 168, PAPER, 1), ("the queen.", 58, 540, 200, PAPER, -1)]),
    (82.3, 95.3, [("if black", 58, 286, 158, PAPER, -1), ("plays on:", 58, 430, 158, PAPER, 1), ("not played", 58, 560, 108, RED, -1)]),
]
MATE, NOT = ("mate.", 50, 520, 350), "not played"
# ---- camera on the board: (start, arrival, leave, back, [(beat, square or (file, rank row), zoom)], tilt, a hit stops dead / a glide eases in) ----------
EVENTS = [
    (14.05, 15.0, 16.35, 17.7, [(15.05, (3.5, 4.6), 1.95), (15.98, (5.5, 3.6), 1.75)], -.020, "glide"),       # the knight on d4 jumps to f5
    (25.0, 26.0, 26.4, 27.6, [(25.0, (6.3, 2.6), 1.42)], .016, "glide"),                                      # 22.Qh5
    (31.2, 32.0, 32.3, 33.3, [(31.2, (5.3, 2.4), 1.95)], -.030, "hit"),                                       # 24.f6
    (38.0, 39.0, 39.4, 40.6, [(38.0, (5.9, 1.9), 1.55)], .018, "glide"),                                      # 26.Bb2+
    (44.2, 45.0, 45.3, 46.6, [(44.2, (5.8, 1.6), 1.95)], -.030, "hit"),                                       # 28.gxf7+
    (55.0, 56.0, 56.6, 58.0, [(55.0, (4.6, 1.9), 1.55)], -.016, "glide"),                                     # 31.Re8
    (59.2, 60.0, 60.3, 61.4, [(59.2, (3.6, 1.5), 1.95)], .030, "hit"),                                        # 32.Rxd8
    (71.0, 72.2, 76.0, 77.0, [(72.0, (4.6, 2.6), 1.30), (74.0, (6.2, 2.0), 1.75)], -.018, "glide"),            # 36.Qg5
    (91.2, 92.0, 92.5, 93.5, [(91.2, (6.3, 1.5), 1.95)], .030, "hit"),                                        # 38.Qg8+
    (95.2, 96.0, 101, 102, [(95.2, (5.6, 1.88), 1.36)], -.022, "hit"),                                      # mate
]
# ---- the lamp comes down and leaves only one spot lit: (start, tight, last tight beat, wide again, [(beat, square)], radius in squares) -----------------
FOCUS = [
    (14.7, 15.3, 15.93, 16.0, [(15.0, "d4"), (15.98, "f5")], 2.3),
    (31.1, 31.7, 31.93, 32.0, [(31.1, "f5"), (31.95, "f6")], 1.75),
    (91.0, 91.6, 91.93, 92.0, [(91.1, "g4"), (91.95, "g8")], 1.75),
    (96.2, 97.8, 101, 102, [(96.0, "g7")], 4.2),
]
DIVES = [(P.C1, .60, .9), (P.C2, .45, .40), (P.C3, .50, .65), (P.C4, .50, .55), (P.C5, .50, .55)]          # (beat of the cut, beats before, beats after)
FLASH = [(16, .75, .55), (32, .50, .45), (60, .40, .40), (76, .45, .35), (92, .45, .40), (96, .60, .50)]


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
                a += S_[min(h - 1, max(0, j)), min(w - 1, max(0, i))]
            D[y, x] = a / n


@jit
def _planeblur(S_, D, M):
    """average of the picture seen from several camera positions; every pixel takes each fourth position, neighbours take others"""
    h, w = D.shape
    n = M.shape[0]
    for y in range(h):
        for x in range(w):
            a, c = 0.0, 0
            for k in range((x * 3 + y * 5 + (x >> 2) + (y >> 1)) % 4, n, 4):
                m = M[k]
                X, Y = x + .5, y + .5
                a += _bil(S_, min(w - 1.0, max(0.0, m[0, 0] * X + m[0, 1] * Y + m[0, 2] - .5)), min(h - 1.0, max(0.0, m[1, 0] * X + m[1, 1] * Y + m[1, 2] - .5)))
                c += 1
            D[y, x] = a / c


class Show:
    def __init__(self, plates="plates", alt=False):
        self.b, self.f = BD.Board(), FM.Film()
        self.R, self.G, self.X, self.Y = (np.zeros((H, W), np.float32) for _ in range(4))
        self.f.scr = []                                 # no scratches: a line through a word looks like a fault
        self.plates, self.alt = plates, alt
        self.c, self.have, self.fl = {}, {}, {}

    # ---- rendered pictures ---------------------------------------------------------------------------------------------------
    def _load(self, shot, i, tag):
        if (shot, i, tag) not in self.c:
            l = load(OUT / self.plates / shot / f"{i:05d}{tag}.png")
            if l.shape[0] != H:
                l = cv2.resize(l, (W, H), interpolation=cv2.INTER_CUBIC)
            while len(self.c) > 5:
                self.c.pop(next(iter(self.c)))
            self.c[shot, i, tag] = l
        return self.c[shot, i, tag]

    def plate(self, shot, i, tag=""):
        """picture at frame i; between two rendered pictures both are moved along the optical flow and mixed"""
        if (shot, tag) not in self.have:
            self.have[shot, tag] = sorted(int(x.name[:5]) for x in (OUT / self.plates / shot).glob(f"?????{tag}.png"))
        q = self.have[shot, tag]
        a, b = max([v for v in q if v <= i], default=q[0]), min([v for v in q if v >= i], default=q[-1])
        if a == b or b - a > 8:
            return self._load(shot, a if i - a <= b - i else b, tag)
        la, lb = self._load(shot, a, tag), self._load(shot, b, tag)
        if self.fl.get(tag, (0,))[0] != (shot, a, b):
            g = [np.round(255 * np.sqrt(np.clip(cv2.resize(v, (W // 2, H // 2), interpolation=cv2.INTER_AREA), 0, 1))).astype(np.uint8) for v in (la, lb)]
            f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g[0], g[1], None)
            self.fl[tag] = ((shot, a, b), 2 * cv2.resize(cv2.GaussianBlur(f, (0, 0), 1.5), (W, H), interpolation=cv2.INTER_LINEAR))
        f, t = self.fl[tag][1], (i - a) / (b - a)
        y, x = self.__dict__.setdefault("_grid", np.mgrid[:H, :W].astype(np.float32))
        w = lambda q_, s: cv2.remap(q_, x - s * f[..., 0], y - s * f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return w(la, t) * (1 - t) + w(lb, t - 1) * t

    def haze(self, l, cam, piv, L, a, b, k=.050, half=30):
        """the air under the lamp: a soft cone of light, dust in it, and the glare of the bulb"""
        s, c = math.sin(a), math.cos(a)
        m = np.array([piv[0] + L * s, piv[1], piv[2] - L * c])
        q = 4
        n = np.zeros((H // q, W // q), np.float32)
        far = 7.5
        pts = []
        for da, r0 in ((-half, -.55), (half, .55)):
            d = math.radians(da) + a
            p0 = m + np.array([r0 * c, 0, r0 * s])
            pts.append((S.project(cam, p0), S.project(cam, p0 + far * np.array([math.sin(d), 0, -math.cos(d)]))))
        poly = np.int32([[v[0] / q * 16, v[1] / q * 16] for v in (pts[0][0], pts[1][0], pts[1][1], pts[0][1])])
        cv2.fillPoly(n, [poly], 1.0, cv2.LINE_AA, 4)
        mx, my = S.project(cam, m)
        yy, xx = np.mgrid[:H // q, :W // q].astype(np.float32) * q
        ppu = abs(S.project(cam, m + [1, 0, 0])[0] - mx)
        d = np.hypot(xx - mx, yy - my + .5 * ppu) / ppu
        n = cv2.GaussianBlur(n, (0, 0), 7) * k * 2.2 / (1 + (d / 1.6) ** 1.7)
        for j in range(26):                             # dust
            r = 1.0 + 1.7 * ((j * .618) % 1)
            x = (j * 137.5 + (5 + 4 * math.sin(j)) * b + 9 * math.sin(b * .5 + j)) % (W // q)
            y = (j * 97.3 - (4 + 3 * math.cos(j * 1.3)) * b + 7 * math.cos(b * .43 + j * 2)) % (H // q)
            u = n[int(y) % n.shape[0], int(x) % n.shape[1]]
            cv2.circle(n, (int(x * 16), int(y * 16)), int(r * 16), float(u * 2.1 + .002), -1, cv2.LINE_AA, 4)
        n = cv2.GaussianBlur(n, (0, 0), .9)
        n += .55 * np.exp(-(d / .30) ** 2) + .035 * np.exp(-(d / 1.3))
        return l + cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC)

    # ---- type --------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def slide(b, b0, b1, side, far=1250.0, creep=5.0, come=1.0):
        """x offset of a line of type and its speed in px per frame: thrown in, creeping, thrown out"""
        mid = (b0 + b1) / 2
        creep = min(creep, 22 / (b1 - b0))              # lines from two sides stay in one column

        def x(q):
            u, v = (q - b0) / come, (q - (b1 - .8)) / .8
            return side * (far * (1 - out5(u)) - creep * (q - mid) - (far * 1.05 * clamp(v) ** 3 if v > 0 else 0))
        return x(b), (x(b + .06) - x(b - .06)) / .12 / P.T / P.FPS

    def words(self, R, G, parts, x, y, size, b=0.0, b0=-9.0, **kw):
        """one line in several inks, struck on beat b0"""
        k = 1 + .10 * math.exp(-max(0, b - b0) / .16)
        for s, col in parts:
            text(R, G, s, x, y + 30 * (k - 1), size, col, zoom=k, over=True, **kw)
            x += width(s, size) * k - .058 * size * k + (.02 * size if s.endswith(" ") else 0)

    def back(self, b):
        def f(R, G, cam):
            for b0, b1, lines in CAPS:
                if b0 <= b < b1:
                    for s, x, y, size, col, side in lines:
                        dx, vx = self.slide(b, b0, b1, side)
                        text(R, G, s, *cam.pt(x + dx, y), size, col, zoom=cam.z, rot=cam.rot, vx=vx, over=True)
        return f

    # ---- the board ---------------------------------------------------------------------------------------------------------------
    CX, CY = P.BX + 4 * P.SQ, P.BY + 4 * P.SQ

    def base(self, b):
        t = P.t_of(b)
        z, x, y, dy = 1.0, 0.0, 0.0, 0.0
        rot = .0045 * math.sin(2 * math.pi * b / 23.0)
        for i, m in enumerate(self.b.moves):
            d = t - self.b.t[i]
            if -.05 < d < .8:                           # every landing gives the camera a small push
                a = {P.KEY: .085, P.SECOND: .06, 63: .055, 75: .06, P.MATE: .07}.get(m["ply"], .032 if m["check"] or m["cap"] is not None else .015)
                k = a * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .13))
                z += k
                fx, fy = BD.sq_xy(m["b"])
                x += (fx - self.CX) * k * 1.4
                y += (fy - self.CY) * k * 1.4
                rot += (-1) ** i * .009 * k / .03 * (.5 if a > .05 else 1)
            u = (d + .10) / .30
            if u > 0:                                   # and moves the frame on, quickly, to a new place
                n, m_ = self.place(i), self.place(i - 1) if i else (0, 0, 0, 0)
                e = ease(min(1.0, u))
                x, dy, z, rot = x + (n[0] - m_[0]) * e, dy + (n[1] - m_[1]) * e, z + (n[2] - m_[2]) * e, rot + (n[3] - m_[3]) * e
        return BD.Cam(self.CX + x, self.CY + y, z * .985, rot, 540, self.CY + dy)

    @staticmethod
    def place(i):
        a, c = math.sin(i * 2.4), math.cos(i * 1.7)
        return 5 * a, 7 * c, .004 * (1 + math.sin(i * 3.1)), (.0075 if i % 2 else -.0075) * (.6 + .4 * abs(a))

    def cam(self, b):
        c = self.base(b)
        for b0, b1, b2, b3, keys, tilt, kind in EVENTS:
            if b0 <= b < b3:
                if b < b1:
                    u = (b - b0) / (b1 - b0)
                    e = u ** 2.7 if kind == "hit" else io(u, 2.3)
                elif b < b2:
                    e = 1 + (.07 * math.exp(-(b - b1) / .20) * math.sin((b - b1) * 11) if kind == "hit" else 0)
                else:
                    e = 1 - io((b - b2) / (b3 - b2), 2.5)
                k0, q, z1 = keys[0]
                if len(keys) > 1:                       # the event itself travels
                    k1, q2, z2 = keys[1]
                    w = ease(clamp((b - k0) / (k1 - k0)))
                    q, z1 = (q[0] + (q2[0] - q[0]) * w, q[1] + (q2[1] - q[1]) * w), z1 * (z2 / z1) ** w
                z1 *= 1 + .022 * max(0.0, b - b1)       # never still
                fx, fy = BD.X0 + q[0] * BD.SQ, BD.Y0 + q[1] * BD.SQ
                p0 = c.pt(fx, fy)
                g = BD.Cam(fx, fy, c.z * (z1 / c.z) ** e, c.rot + tilt * e, p0[0] + (540 - p0[0]) * e, p0[1] + (980 - p0[1]) * e)
                g.lx = (np.linalg.inv(g.mat()) @ [534, g.py, 1])[0]
                return g
        return c

    def lamp(self, b):
        """it hangs over the board and swings in eight beats; it leans to the last move, and once both knights are gone to the black king"""
        t = P.t_of(b)
        x, y = self.CX + 150 * math.sin(2 * math.pi * b / 8), self.CY - 40 + 55 * math.sin(2 * math.pi * b / 8 + 1.1)
        px, py, w = 0.0, 0.0, 0.0
        for i, m in enumerate(self.b.moves):
            u = ease(clamp((t - self.b.t[i] + .25) / .45))
            if u > 0:
                fx, fy = BD.sq_xy(m["b"])
                if 48 <= m["ply"]:
                    kx, ky = BD.sq_xy(next(s for s, p in m["after"].items() if p == "k"))
                    fx, fy = .35 * fx + .65 * kx, .35 * fy + .65 * ky
                px, py, w = px + (fx - px) * u, py + (fy - py) * u, 1.0
        k = .26 if b < 34 else .34
        if w:
            x, y = x + (px - self.CX) * k, y + (py - self.CY) * k
        r, g, amb = 6.6, 1.38, .26
        for b0, b1, b2, b3, path, rad in FOCUS:
            if b0 <= b < b3:
                e = ease((b - b0) / (b1 - b0)) if b < b1 else 1.0 if b < b2 else 1 - (b - b2) / (b3 - b2)
                e = clamp(e)
                (k0, s0), (k1, s1) = path[0], path[-1]
                u = io((b - k0) / (k1 - k0), 2.3) if k1 > k0 else 0
                (xa, ya), (xb, yb) = BD.sq_xy(sq(s0)), BD.sq_xy(sq(s1))
                tx, ty = xa + (xb - xa) * u, ya + (yb - ya) * u - 34
                x, y, r, g, amb = x + (tx - x) * e, y + (ty - y) * e, r + (rad - r) * e, g + (1.0 - g) * e, amb + (.15 - amb) * e
        return BD.Lamp(x, y, r, g, amb)

    def board(self, b):
        cam, M = self.cam(b), None
        db = .32 / P.FPS / P.T                          # half the shutter
        lo, hi = (P.C1, P.C2) if b < P.C2 else (P.C3, P.C4)
        at = lambda q: self.cam(max(lo, min(hi - 1e-3, q)))
        A = [at(b + q).mat() for q in (-db, db)]
        v = max(np.abs((A[1] - A[0]) @ [x, y, 1])[:2].max() for x, y in ((40, 600), (1016, 600), (40, 1590), (1016, 1590), (cam.x, cam.y)))
        if v > 2.5:                                     # draw the widest view of the shutter time and mix all its positions
            cs = [at(b - db + 2 * db * (k + .5) / 64) for k in range(64)]
            cam = min(cs, key=lambda q: q.z)
            M = np.array([cam.mat() @ np.linalg.inv(q.mat()) for q in cs])
        R, G = self.R, self.G
        L = self.lamp(b)
        self.b.draw(R, G, P.t_of(b), cam, L, self.back(b))
        if b >= P.MATE_B:
            s, x, y, size = MATE
            k = 1 + .16 * math.exp(-(b - P.MATE_B) / .20)
            text(R, G, s, x - 4 * (b - 100), y + 60 * (k - 1), size, RED, zoom=k, over=True)
            text(R, G, NOT, 58, 214, 108, PAPER, over=True)
        if M is not None:
            _planeblur(G, self.Y, M)
            _planeblur(R, self.X, M)
            R[:], G[:] = self.X, self.Y
        d = np.zeros((H // 4, W // 4), np.float32)     # dust in the light, far out of focus
        cx, cy = self.cam(b).pt(L.x, L.y)
        for k in range(22):
            r = 1.2 + 2.6 * ((k * .618) % 1)
            x = (k * 137.5 + (9 + 7 * math.sin(k)) * b + 16 * math.sin(b * .5 + k)) % (W // 4 + 40) - 20
            y = (k * 211.3 - (7 + 5 * math.cos(k * 1.3)) * b + 12 * math.cos(b * .43 + k * 2)) % (H // 4 + 40) - 20
            a = math.exp(-(math.hypot(x * 4 - cx, y * 4 - cy) / (L.r * 78)) ** 2)
            cv2.circle(d, (int(x * 16), int(y * 16)), int(r * 16), a, -1, cv2.LINE_AA, 4)
        d = cv2.resize(cv2.GaussianBlur(d, (0, 0), 1.6), (W, H), interpolation=cv2.INTER_LINEAR) * .040
        R += d
        G += d

    # ---- pictures ------------------------------------------------------------------------------------------------------------------
    def put(self, l):
        self.R[:], self.G[:] = l, l

    def hook(self, i, b):
        if self.alt:
            return self.hook_b(i, b)
        H_ = S.Hook
        l = self.haze(1.75 * self.plate("Hook", i), H_.cam(i), H_.PIV, H_.L, H_.lamp(i), b)
        a = clamp((b - 3.95) / .12) * (1 + .5 * math.exp(-max(0, b - 4) / .4))
        if a > 0:
            l = l + a * 1.6 * self.plate("Hook", i, "_k")
        self.put(l)
        R, G = self.R, self.G
        x = 60 - 3 * b
        if b < 4:
            self.words(R, G, [("he was never", PAPER)], x, 420, 158)
            self.words(R, G, [("a grandmaster.", PAPER)], x, 570, 142)
        else:
            self.words(R, G, [("they ", PAPER), ("feared", RED)], x, 420, 170, b, 4)
            self.words(R, G, [("him anyway.", PAPER)], x, 580, 166, b, 4)

    def hook_b(self, i, b):
        self.put(self.plate("HookB", i))
        R, G = self.R, self.G
        x = 60 - 3 * b
        if b < 4:
            for s, y, size in (("why was", 400, 190),):
                self.words(R, G, [(s, PAPER)], x, y, size)
            self.words(R, G, [("he so ", PAPER)], x, 570, 190)
            self.words(R, G, [("feared?", RED)], x, 750, 210)
        else:
            self.words(R, G, [("he was never", PAPER)], x, 420, 158, b, 4)
            self.words(R, G, [("a grandmaster.", PAPER)], x, 570, 142, b, 4)

    def fall(self, i, b):
        F = S.Fall
        self.put(self.haze(self.plate("Fall", i), F.cam(i), F.PIV, F.L, F.lamp(i), b))
        if b >= P.CRASH - .02:
            x = 60 - 3 * (b - 76)
            self.words(self.R, self.G, [("the grandmaster", PAPER)], x, 430, 126, b, 76)
            self.words(self.R, self.G, [("resigned.", PAPER)], x, 630, 220, b, 76)

    def mate(self, i, b):
        M = S.Mate
        self.put(self.haze(self.plate("Mate", i), M.cam(i), M.PIV, M.L, M.lamp(i), b, k=.035))
        s, x, y, size = MATE
        text(self.R, self.G, s, x - 4 * (b - 100), y, size, RED, over=True)
        text(self.R, self.G, NOT, 58, 214, 108, PAPER, over=True)

    def end(self, i, b):
        E = S.End
        self.put(self.haze(self.plate("End", i), E.cam(i), E.PIV, E.L, E.lamp(i), b))
        x = 60 - 3 * (b - 112)
        self.words(self.R, self.G, [("they call it", PAPER)], x, 380, 170)
        self.words(self.R, self.G, [("his immortal", PAPER)], x, 540, 166)
        self.words(self.R, self.G, [("game.", PAPER)], x, 700, 166)
        for s, y in (("CamefromXegave", 812),):
            text(self.R, self.G, s, 66, y, 44, (.50, .50), wght=640, track=-.02, over=True)

    # ---- one frame ---------------------------------------------------------------------------------------------------------------------
    def picture(self, i, b):
        (self.hook(i, b) if b < P.C1 else self.board(b) if b < P.C2 else self.fall(i, b) if b < P.C3 else self.board(b) if b < P.C4 else self.mate(i, b) if b < P.C5 else self.end(i, b))
        return [self.R, self.G, self.G]

    def target(self, b, i):
        """screen point the dive around beat b goes into / comes out of"""
        cut = min((d[0] for d in DIVES), key=lambda q: abs(q - b))
        before = b < cut
        if cut == P.C1:
            if before:
                return S.project(S.HookB.cam(i), (-.95, .4, 1.2)) if self.alt else S.project(S.Hook.cam(i), (-.1, 0, 1.9))
            return self.at("g8" if self.alt else "d4", b)
        if cut == P.C2:
            return self.at("h8", b) if before else S.project(S.Fall.cam(i), (0, 0, 1.2))
        if cut == P.C3:
            return S.project(S.Fall.cam(i), (0, 0, .6)) if before else self.at("h8", b)
        if cut == P.C4:
            return self.at("g8", b) if before else S.project(S.Mate.cam(i), (2.5, 3.5, 1.1))
        return S.project(S.Mate.cam(i), (3.5, 3.5, 1.3)) if before else S.project(S.End.cam(i), (-.1, 0, 1.9))

    def at(self, s, b):
        x, y = BD.sq_xy(sq(s))
        return self.cam(b).pt(x, y - .30 * BD.SQ)

    def frame(self, i):
        b = P.b_of((i + .5) / P.FPS)                    # the middle of the frame: a landing is at most half a frame off the beat
        pl = self.picture(i, b)
        ex = 1.0
        for cut, before, after in DIVES:
            if cut - before <= b < cut + after:
                sc = lambda q: math.exp(2.4 * clamp((q - cut + before) / before) ** 2.6) if q < cut else math.exp(2.4 * (1 - clamp((q - cut) / after)) ** 3.4)
                db = .55 / P.FPS / P.T
                s0, s1 = sc(b - db / 2 if (b < cut) == (b - db / 2 < cut) else b), sc(b + db / 2 if (b < cut) == (b + db / 2 < cut) else b)
                s = sc(b)
                e = clamp(math.log(s) / 2.4)
                if s > 1.004:
                    cx, cy = self.target(b, i)
                    n = int(min(34, max(6, abs(s1 - s0) / s * 80)))
                    tx, ty = (540 - cx) * ease(e), (960 - cy) * ease(e)
                    out = []
                    for q in pl[:2]:
                        D = np.empty((H, W), np.float32)
                        _zoomblur(q, D, cx, cy, s0, s1, tx, ty, n)
                        out.append(D)
                    pl = [*out, out[1]]
                ex *= 1 - .96 * clamp((e - .50) / .42) ** 1.5
        ex *= self.light(b)
        slip = sum(a * math.exp(-(b - q) / .14) * math.cos((b - q) * 30) for q, a in ((16, 44), (32, 30), (76, 40), (92, 26), (96, 44)) if 0 <= b - q < 1.5)
        dark = max([1.0 if f[1] <= b < f[2] else 0 for f in FOCUS[:3]] + [0])
        return self.f.develop(pl[0], pl[1], pl[2], i, ex=ex, slip=slip, amp=2.0, vig=.10, dirt=not dark)

    def light(self, b):
        """exposure: a pulse on every second beat, flashes on the big moments, the lamp flickers once when it is hit"""
        base = (1.12 if P.C1 <= b < P.C2 or P.C3 <= b < P.C4 else 1.40) * (1 + .05 * math.exp(-(b % 2) / .5))
        for q, a, l in FLASH:
            if 0 <= b - q < 3:
                base *= 1 + a * math.exp(-(b - q) / l)
        if 76.35 < b < 76.75:
            base *= .55 if int(b * 9) % 2 else .9
        return base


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
    ap.add_argument("--plates", default="plates")
    ap.add_argument("--name", default="s")
    ap.add_argument("--dst")
    ap.add_argument("--alt", action="store_true")
    a = ap.parse_args()
    kw = dict(plates=a.plates, alt=a.alt)
    if a.beats:
        _init(kw)
        for j, q in enumerate(a.beats.split(",")):
            i = max(0, min(P.NF - 1, int(P.f_of(float(q)))))
            t = time.time()
            f = OUT / "stills" / f"{a.name}{j:02d}_{float(q):07.2f}.png"
            cv2.imwrite(str(f), _s.frame(i)[..., ::-1])
            print(f.name, "%.2f s" % (time.time() - t), flush=True)
        return
    scale = .5 if a.draft else 1
    dst = OUT / (a.dst or ("draft_v.mp4" if a.draft else "full_v.mp4"))
    r0, r1 = (int(x) for x in a.range.split(",")) if a.range else (0, P.NF)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{int(W * scale)}x{int(H * scale)}", "-r", "30", "-i", "-",
                           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-threads", "1", "-preset", "veryfast" if a.draft else "medium",
                           "-crf", "24" if a.draft else "20", "-maxrate", "14M", "-bufsize", "42M", "-x264-params", "keyint=150:scenecut=0", "-colorspace", "bt709", "-color_primaries", "bt709",
                           "-color_trc", "bt709", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
    t = time.time()
    with mp.Pool(a.workers, _init, (kw,)) as pool:
        for n, q in enumerate(pool.imap(_one, [(i, scale) for i in range(r0, r1)], chunksize=6)):
            ff.stdin.write(q)
            if n % 60 == 59:
                print(r0 + n + 1, "/", r1, f"{(n + 1) / (time.time() - t):.2f} fps", flush=True)
    ff.stdin.close()
    assert ff.wait() == 0
    print("done", dst, f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
