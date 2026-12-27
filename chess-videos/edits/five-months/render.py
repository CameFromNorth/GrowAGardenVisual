"""The edit: scenes, type, dives.   render.py --beats 88,100.6,..   |  --draft  |  (full)   [--workers N] [--range f0,f1]"""
import argparse
import math
import multiprocessing as mp
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board as BD                                      # noqa: E402
import chalk                                            # noqa: E402
import film as FM                                       # noqa: E402
import plan as P                                        # noqa: E402
import shots as S                                       # noqa: E402
from board import clamp, ease, in3, io, out3, out5      # noqa: E402
from draw import _bil, BLACK_INK, H, KIND, RED_INK, W, aff, ink, jit, load, on_plane, sprite, text, text_on, width  # noqa: E402

OUT = P.BUILD
CHALK = (.66, .66)
DARK = dict(white=.085, grey=.022, wall=.026, note=(660, 150))           # the board on the blackboard



def fit(s, w, **k):
    """type size at which the words are w px wide"""
    return int(w / width(s, 200, **k) * 200)


def cap(b0, b1, *lines, come=1.0):
    """lines: (words, x, baseline, width in px[, ink])"""
    return b0, b1, [(q[0], q[1], q[2], fit(q[0], q[3]), q[4] if len(q) > 4 else BLACK_INK, (-1) ** n) for n, q in enumerate(lines)], come


# ---- type behind the board: first beat, last beat, lines ----------------------------------------------------------------------------------
CAPS = [                                                # x 100, at most 850 px: the 60 px margin holds while the camera moves
    cap(7.0, 17.35, ("a new match.", 100, 318, 780), ("the last game.", 100, 536, 850)),              # stands there when the dive comes out
    cap(17.0, 21.35, ("white had", 100, 318, 760), ("to win.", 100, 536, 640), come=.8),
    cap(23.3, 27.9, ("he gave", 100, 318, 600), ("a pawn.", 100, 536, 600), come=.8),                 # 28.Bxb6
    cap(28.2, 33.0, ("a rook came", 100, 318, 850), ("for his king.", 100, 536, 850), come=.8),       # 30.Rg4, 31.Rh4
    cap(34.3, 38.9, ("he gave", 100, 318, 560), ("one more.", 100, 536, 600), come=.8),               # 32.fxg5
    cap(44.2, 48.75, ("white went", 100, 318, 840), ("for the pawns.", 100, 536, 850), come=.8),      # 36.Rxd6, 37.Qxa6
    cap(48.45, 53.2, ("he took", 100, 318, 700), ("a knight.", 100, 536, 760), come=.8),              # 37...Rxb3
    cap(55.4, 59.95, ("one pawn move", 100, 318, 850), ("lost the game.", 100, 536, 850), come=.8),   # 40.e5
    cap(59.75, 66.5, ("he gave check", 100, 318, 850), ("after check.", 100, 536, 800), come=.8),       # 40...Qa7+ 41...Bxg2+ 42...Nd4+
]
# giants behind the board: (kind, rises from beat, sinks back from beat, x, px per unit): the pawns he gives away
GIANTS = [("pawn", 23.2, 26.6, 868, 400), ("pawn", 34.2, 37.6, 868, 400)]

# ---- camera events on the board: they arrive with a landing, hold, and pull back; the piece's old and its new square are both in the picture ----
# (start, arrival, leave, back, [(beat, (file, rank) from Black's left, zoom)], tilt, a hit stops dead / hit top: only the board moves)
EVENTS = [
    (23.4, 24.0, 24.4, 25.5, [(23.4, (4.75, 3.0), 1.27)], .0, "hit top"),                  # 28.Bxb6 (e3-b6)
    (40.2, 41.0, 41.5, 42.8, [(40.2, (5.9, 2.6), 1.80)], -.030, "hit"),                    # 34...Nxc2 (b4-c2)
    (48.4, 49.0, 49.4, 50.5, [(48.4, (4.9, 3.0), 1.36)], .0, "hit top"),                   # 37...Rxb3 (b7-b3)
    (55.4, 56.0, 57.2, 58.5, [(55.4, (3.5, 3.0), 1.45)], .0, "hit top"),                   # 40.e5 (e4-e5)
]
# ---- type on the walls of the pictures: (first beat, last beat, beat of rest, [(words, x, baseline, width in px, ink)]) ---------------------------
WALL_RED = (1.0, .02)                                   # printed on a grey wall
HOOK = [(-9, 4.6, 2.0, [("they played", 72, 236, 930, BLACK_INK), ("for", 76, 500, 300, BLACK_INK), ("five", 426, 500, 440, WALL_RED), ("months.", 72, 756, 880, WALL_RED)]),
        (4.0, 99, 6.5, [("then the match", 72, 420, 930, BLACK_INK), ("was stopped.", 72, 640, 930, BLACK_INK)])]
TAG = ("karpov – kasparov, moscow 1984 – 85", 70, 1668, 720)
SCORE = [(-9, 99, 11, [("kasparov was 21", 70, 380, 930, BLACK_INK), ("and behind, 3 – 5.", 70, 590, 930, BLACK_INK)])]
ASIDE = [(-9, 99, 67.5, [("a knight", 70, 300, 740, BLACK_INK), ("stepped aside.", 70, 500, 920, BLACK_INK)])]
RESIGN = [(78.55, 99, 80.5, [("white", 70, 330, 700, BLACK_INK), ("resigned.", 70, 580, 920, BLACK_INK)])]
LAST = [("he was 22", 84, 380, 860, False), ("and world champion.", 84, 580, 880, False), ("CamefromXegave", 84, 1748, -40, True), ("karpov – kasparov, moscow 1985", 84, 1798, -34, True)]
MID = (P.CS, P.CF)
DARK_TEXT, DARK_OUT, MATE_IN = (("if the king", 100, 340, 600, 1), ("hides on g1:", 100, 536, 850, -1)), 74.35, 73.95

# ---- dives: the camera falls into a black piece and comes out of it in the next picture ------------------------------------------------
# (beat of the cut, beats before, beats after)
DIVES = [(P.CH, .5, .8), (P.CS, .5, .8), (P.CF, .72, .8), (P.C1, .5, .8), (P.CR, .5, .8), (P.C2, .5, .8), (P.C3, .5, 1.0)]


def dive(b):
    """scale of the picture at beat b"""
    for cut, before, after in DIVES:
        if cut - before <= b < cut:
            return math.exp(2.55 * clamp((b - cut + before) / before) ** 2.6)
        if cut <= b < cut + after:
            return math.exp(2.55 * (1 - (b - cut) / after) ** 3.4)
    return 1.0


def clock(b):
    """beat of the film -> moment of the 3D picture that is on (in the picture's own beats)"""
    if b < P.CH:
        return b * 7 / P.CH
    if P.CF <= b < P.C1:
        return 65 + (b - 65) * .52
    if P.CR <= b < P.C2:
        return b - 10 if b < 79.6 else 69.6 + (b - 79.6) * .66
    return b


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
def _planeblur(S_, D, M):
    """average of the picture seen from several camera positions; M[k] maps an output pixel to the picture (homographies).
    Every pixel takes each fourth position, neighbours take others: smooth streaks without steps"""
    h, w = D.shape
    n = M.shape[0]
    for y in range(h):
        for x in range(w):
            a, c = 0.0, 0
            for k in range((x * 3 + y * 5 + (x >> 2) + (y >> 1)) % 4, n, 4):
                m = M[k]
                X, Y = x + .5, y + .5
                q = m[2, 0] * X + m[2, 1] * Y + m[2, 2]
                a += _bil(S_, min(w - 1.0, max(0.0, (m[0, 0] * X + m[0, 1] * Y + m[0, 2]) / q - .5)), min(h - 1.0, max(0.0, (m[1, 0] * X + m[1, 1] * Y + m[1, 2]) / q - .5)))
                c += 1
            D[y, x] = a / c


def giant(kind):
    sys.path.insert(0, str(P.ROOT / "edits"))
    from photo_set import cutout
    return cutout(kind, "black", yaw=0, pitch=3, lens=120, light="studio", size=1100, aspect=.86 if kind == "pawn" else .8, meta=True)


class Show:
    def __init__(self, plates="plates"):
        self.b, self.f = BD.Board(), FM.Film()
        self.R, self.G, self.X, self.Y = (np.zeros((H, W), np.float32) for _ in range(4))
        self.none = np.zeros((H, W), np.float32)
        self.plates = plates
        self.g = {}
        for k in ("pawn", "knight", "bishop"):
            im, m = giant(k)
            a = im[..., 3].astype(np.float32) / 255
            l = np.interp(im[..., 0], np.linspace(0, 255, 256), (np.linspace(0, 1, 256) ** 2.2)).astype(np.float32)
            self.g[k] = (np.ascontiguousarray(l * a), np.ascontiguousarray(a), m["base"][0], m["base"][1], m["unit"])

    # ---- helpers ----------------------------------------------------------------------------------------------------------
    def _load(self, shot, i, tag):
        """one rendered picture: light and matte"""
        c = self.__dict__.setdefault("_cache", {})
        if (shot, i, tag) not in c:
            d = OUT / self.plates / shot
            l = load(d / f"{i:05d}{tag}.png")
            m = d / f"{i:05d}_m.png"
            m = cv2.imread(str(m), -1).astype(np.float32) / 255 if m.exists() and not tag else None
            if l.shape[0] != H:
                l = cv2.resize(l, (W, H), interpolation=cv2.INTER_CUBIC)
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR) if m is not None else None
            while len(c) > 5:
                c.pop(next(iter(c)))
            c[shot, i, tag] = l, m
        return c[shot, i, tag]

    def plate(self, shot, i, tag=""):
        """picture at frame i; between two rendered pictures both are moved along the optical flow and mixed"""
        if shot not in self.__dict__.setdefault("_have", {}):
            self._have[shot] = sorted(int(x.name[:5]) for x in (OUT / self.plates / shot).glob("?????.png"))
        q = self._have[shot]
        a, b = max([v for v in q if v <= i], default=q[0]), min([v for v in q if v >= i], default=q[-1])
        if a == b or b - a > 8 or (shot == "Fall" and b - a == 1 and a > 1055):     # every frame of the falling king is a real one
            return *self._load(shot, a if i - a <= b - i else b, tag), i
        (la, ma), (lb, mb) = self._load(shot, a, tag), self._load(shot, b, tag)
        k = self.__dict__.setdefault("_flow", {})
        if k.get("key") != (shot, a, b):
            g = [np.round(255 * np.sqrt(np.clip(cv2.resize(self._load(shot, v, "")[0], (W // 2, H // 2), interpolation=cv2.INTER_AREA), 0, 1))).astype(np.uint8) for v in (a, b)]
            f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g[0], g[1], None)
            k.update(key=(shot, a, b), f=2 * cv2.resize(cv2.GaussianBlur(f, (0, 0), 1.5), (W, H), interpolation=cv2.INTER_LINEAR))
        f, t = k["f"], (i - a) / (b - a)
        y, x = self.__dict__.setdefault("_grid", np.mgrid[:H, :W].astype(np.float32))
        w = lambda P_, s: cv2.remap(P_, x - s * f[..., 0], y - s * f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mix = lambda p, q: w(p, t) * (1 - t) + w(q, t - 1) * t
        return mix(la, lb), mix(ma, mb) if ma is not None else None, i

    @staticmethod
    def slide(b, b0, b1, side, far=1250.0, creep=4.0, mid=None, come=1.0):
        """x offset of a line of type and its speed in px per frame: thrown in, creeping, thrown out"""
        mid = (b0 + b1) / 2 if mid is None else mid

        def x(q):
            u, v = (q - b0) / come, (q - (b1 - .65)) / .65
            return side * (far * (1 - out5(u)) - creep * (q - mid) - (far * 1.05 * clamp(v) ** 3 if v > 0 else 0))
        return x(b), (x(b + .06) - x(b - .06)) / .12 / P.T / P.FPS

    # ---- the board -----------------------------------------------------------------------------------------------------------
    def base(self, b):
        t = P.t_of(b)
        z, x, y, kick = 1.0, 0.0, 0.0, 0.0
        for i, m in enumerate(self.b.moves):            # every landing gives the camera a small push
            d = t - self.b.t[i]
            if -.05 < d < .8:
                a = .018 if m["cap"] is not None else .007
                a = max(a, .014) if i >= 24 else a      # from 36...Rb7 on it hits harder
                a = {26: .040, 31: .070, 34: .034, P.NK: .055}.get(i, a)
                k = a * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .13))
                z += k
                fx, fy = BD.sq_xy(m["b"])
                x += (fx - 540) * k * 1.6
                y += (fy - BD.Y0 - 488) * k * 1.6
                if i >= 26:                             # and tilts it, left and right in turn
                    kick += (-1) ** i * .0125 * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .15))
        if b < P.C1 - .01:
            seg = [(12, 28, 1.0, 1.03), (28, 44, 1.0, 1.03), (44, 66, 1.0, 1.03)]
            for q0, q1, z0, z1 in seg:                 # slow push-ins
                if q0 <= b < q1:
                    z *= z0 + (z1 - z0) * (b - q0) / (q1 - q0)
        else:
            z *= 1.0 + .035 * (b - P.C1) / (P.CR - P.C1)
        rot = .0055 * math.sin(2 * math.pi * b / 17.0) + kick
        x += 7 * math.sin(2 * math.pi * b / 13.0)
        dy = 0.0
        if MID[0] <= b < MID[1]:                        # every landing also moves the frame on, quickly, to a new place
            for i, t0 in enumerate(self.b.t[:P.NK]):
                u = (t - t0 + .10) / .30
                if u > 0:
                    w = 1.0 if i >= 24 else .6
                    n, m = self.place(i), self.place(i - 1) if i else (0, 0, 0, 0)
                    e = ease(min(1.0, u)) * w
                    x += (n[0] - m[0]) * e
                    dy += (n[1] - m[1]) * e
                    z += (n[2] - m[2]) * e
                    rot += (n[3] - m[3]) * e
            k = 1 - ease(clamp((b - 63.2) / .6))       # quiet again for the queen's move
            f = ease(clamp((b - 13.2) / 1.2))
            x, dy, z, rot = x * (k * f + (1 - k * f) * .4), dy * k * f, 1 + (z - 1) * (.35 + .65 * f), rot * f
        # the board's centre stays put: zoom about it
        return BD.Cam(528 + x, BD.Y0 + 488 + y, z, rot, 534, BD.Y0 + 488 + dy)

    @staticmethod
    def place(i):
        """where the frame rests after ply i: x, y, zoom, tilt"""
        a, c = math.sin(i * 2.4), math.cos(i * 1.7)
        return 17 * a, 9 * c, .012 * (1 + math.sin(i * 3.1)), (.0115 if i % 2 else -.0115) * (.6 + .4 * abs(a))

    def cam(self, b):
        """the base camera, or on its way to and from an event"""
        c = self.base(b)
        for b0, b1, b2, b3, keys, tilt, kind in EVENTS:
            if b0 <= b < b3:
                if b < b1:
                    u = (b - b0) / (b1 - b0)
                    e = u ** 2.7 if kind[:3] == "hit" else u * u * (3 - 2 * u) * .5 + u * .5 if kind == "slow" else io(u, 2.7)
                elif b < b2:
                    e = 1 + (.07 * math.exp(-(b - b1) / .20) * math.sin((b - b1) * 11) if kind[:3] == "hit" else 0)
                else:
                    e = 1 - io((b - b2) / (b3 - b2), 2.5)
                (k0, sq, z1) = keys[0]
                if len(keys) > 1:                       # the event itself travels
                    k1, s2, z2 = keys[1]
                    w = ease(clamp((b - k0) / (k1 - k0)))
                    sq, z1 = (sq[0] + (s2[0] - sq[0]) * w, sq[1] + (s2[1] - sq[1]) * w), z1 * (z2 / z1) ** w
                z1 *= 1 + .030 * max(0.0, b - b1)       # never still
                fx, fy = BD.X0 + sq[0] * BD.SQ, BD.Y0 + sq[1] * BD.SQ
                p0 = c.pt(fx, fy)
                z = c.z * (z1 / c.z) ** e
                y1 = c.pt(fx, BD.Y0)[1] + (fy - BD.Y0) * z if kind == "hit top" else p0[1] + (930 - p0[1]) * e
                g = BD.Cam(fx, fy, z, c.rot + tilt * e, p0[0] + (540 - p0[0]) * e, y1)
                g.lx = (np.linalg.inv(g.mat()) @ [534, g.py, 1])[0]
                return g
        return c

    @staticmethod
    def on_top(b):
        """the wall and its words do not follow the jolts of the board, except in the events that leave them (no words are up then)"""
        return P.CS <= b < P.CF and not any(e[0] <= b < e[3] and e[6] != "hit top" for e in EVENTS)

    def calm(self, b):
        """the camera of the wall: only a slow push-in and a slow drift"""
        return BD.Cam(528 + 4 * math.sin(2 * math.pi * b / 13.0), BD.Y0 + 488, 1 + .0006 * (b - P.CS), 0.0, 534, BD.Y0 + 488)

    def back(self, b):
        def f(R, G, cam):
            if self.on_top(b):
                cam = self.calm(b)
            for b0, b1, lines, come in CAPS:
                if b0 <= b < b1:
                    for s, x, y, size, col, side in lines:
                        dx, vx = self.slide(b, b0, b1, side, come=come)
                        text(R, G, s, *cam.pt(x + dx, y), size, col, zoom=cam.z, rot=cam.rot, vx=vx)
            for kind, b0, b1, x, size in GIANTS:
                if b0 <= b < b1 + 1.9:
                    P_, A, fx, fy, U = self.g[kind]
                    up = out3((b - b0) / 1.05)
                    up *= 1 - in3((b - b1) / .8)        # and it sinks back behind the board, clear of the words
                    rot = 0.0
                    s = size / U * cam.z
                    sx, sy = cam.pt(x + 9 * math.sin(b * .8), 1190 - 520 * up)
                    ink(R, G, self._soft(kind), aff(s, s, sx + 30, sy + 12, rot, ox=fx, oy=fy), .30, .05, .05, H, 0)
                    sprite(R, G, P_, A, aff(s, s, sx, sy, rot, ox=fx, oy=fy), 1.0, 1.05, H)
        return f

    @lru_cache(None)
    def _soft(self, kind):
        return cv2.GaussianBlur(self.g[kind][1], (0, 0), 22)

    @lru_cache(None)
    def _window(self):
        """daylight through a window: soft slanted panes, at a quarter of the size"""
        n = 1100
        a = np.zeros((n, n), np.float32)
        for i in range(2):
            for j in range(3):
                x, y = 250 + i * 330, 60 + j * 330
                cv2.fillPoly(a, [np.int32([(x + 150, y), (x + 440, y), (x + 290, y + 290), (x, y + 290)])], 1.0)
        return cv2.GaussianBlur(a, (0, 0), 17)

    def board(self, b):
        cam, M = self.cam(b), None
        if MID[0] <= b < MID[1]:
            db = .32 / P.FPS / P.T                      # half the shutter
            ends = [self.cam(max(MID[0], min(MID[1] - 1e-3, b + q))) for q in (-db, db)]
            A = [q.mat() for q in ends]
            v = max(np.abs((A[1] - A[0]) @ [x, y, 1])[:2].max() for x, y in ((40, 600), (1016, 600), (40, 1590), (1016, 1590), (cam.x, cam.y)))
            if v > 2.5:                                 # draw the widest view of the shutter time and mix all its positions
                cs = [self.cam(max(MID[0], min(MID[1] - 1e-3, b - db + 2 * db * (k + .5) / 64))) for k in range(64)]
                cam = min(cs, key=lambda q: q.z)
                M = np.array([cam.mat() @ np.linalg.inv(q.mat()) for q in cs])
        R, G = self.R, self.G
        self.b.draw(R, G, P.t_of(b), cam, self.back(b))
        if M is not None:
            _planeblur(G, self.Y, M)
            if self.on_top(b):                          # the wall and its words stand still
                k = np.clip((np.arange(H, dtype=np.float32)[:, None] - 545) / 45, 0, 1)
                self.Y *= k
                self.Y += G * (1 - k)
            if b < P.KEY:
                self.X[:] = self.Y
            else:
                _planeblur(R, self.X, M)
                if self.on_top(b):
                    self.X *= k
                    self.X += R * (1 - k)
            R[:], G[:] = self.X, self.Y
        # the light of the window wanders over wall and board
        if MID[0] <= b < MID[1]:
            C = np.diag([.25, .25, 1.0]) @ self.cam(b).mat() @ np.array([[2.48, 0, -1500 + 44 * (b - 12)], [0, 2.48, -640 + 16 * (b - 12)], [0, 0, 1.0]])
            w = cv2.warpAffine(self._window(), C[:2].astype(np.float32), (W // 4, H // 4), borderValue=0)
            w = np.maximum(w, cv2.warpAffine(self._window(), (C @ [[1, 0, 860], [0, 1, 40], [0, 0, 1]])[:2].astype(np.float32), (W // 4, H // 4), borderValue=0))
            d = np.zeros_like(w)
            for k in range(16):                         # dust in the light, far out of focus
                r = 2.0 + 3.0 * ((k * .618) % 1)
                x = (k * 137.5 + (9 + 7 * math.sin(k)) * b + 16 * math.sin(b * .5 + k)) % (W // 4 + 40) - 20
                y = (k * 211.3 - (7 + 5 * math.cos(k * 1.3)) * b + 12 * math.cos(b * .43 + k * 2)) % (H // 4 + 40) - 20
                cv2.circle(d, (int(x * 16), int(y * 16)), int(r * 16), 1.0, -1, cv2.LINE_AA, 4)
            g = cv2.resize(w * .23 + cv2.GaussianBlur(d, (0, 0), 2.2) * .055, (W, H), interpolation=cv2.INTER_LINEAR) + .885
        else:
            g = 1.0
        self.R *= g
        self.G *= g

    # ---- if the king hides: the same board on the blackboard ---------------------------------------------------------------------------
    def dark(self, b):
        R, G = self.R, self.G
        cam = self.cam(b)

        def back(R, G, cam):
            if b < DARK_OUT:
                for t, x, y, w, side in DARK_TEXT:
                    a, vx = self.slide(b, 40, DARK_OUT, side, mid=72.3)
                    text(R, G, t, *cam.pt(x + a, y), fit(t, w), CHALK, zoom=cam.z, rot=cam.rot, vx=vx, over=True)
            if b >= MATE_IN:
                a, vx = self.slide(b, MATE_IN, 199, 1, mid=76.0, come=.7)
                text(R, G, "mate.", *cam.pt(100 + a, 536), fit("mate.", 850), (.74, .020), zoom=cam.z, rot=cam.rot, vx=vx, over=True)
        self.b.ghost(R, G, b, cam, back, DARK)

    # ---- pictures ----------------------------------------------------------------------------------------------------------------
    def spot(self, c, x, y, z=0.0):
        """screen point -> point on the plane y = z seen by camera c, and px per unit there"""
        h = np.linalg.inv(S.plane(c, z))
        p = h @ [x, y, 1]
        q = h @ [x + 100, y, 1]
        return p[0] / p[2], p[1] / p[2], 100 / (q[0] / q[2] - p[0] / p[2])

    def wall_type(self, c, ref, plane, m, b, blocks):
        """blocks as in HOOK, in screen px of the camera ref, painted on the wall"""
        w = S.plane(c, plane)
        for b0, b1, mid, lines in blocks:
            rows = sorted({q[2] for q in lines})
            for s, x, y, wd, col in lines:
                if b0 <= b < b1:
                    size = fit(s, wd)
                    X, Z, k = self.spot(ref, x, y, plane)
                    a, vx = self.slide(b, b0, b1, (-1) ** rows.index(y), mid=mid, creep=3.0, come=.8 if b0 != 78.55 else .6)
                    text_on(self.R, self.G, s, w, X + a / k, Z, size / k, m, col, vx=vx / k)

    def shade(self, m, y0, k):
        """the wall gets darker towards the floor, so that the white pieces stand out"""
        y = np.arange(H, dtype=np.float32)[:, None]
        g = 1 - k * ease(np.clip((y - y0) / 620, 0, 1))
        self.R *= g + (1 - g) * m
        self.G[:] = self.R

    def hook(self, i, b):
        l, m, i = self.plate("Hook", P.f_of(clock(b)))
        self.R[:], self.G[:] = l, l
        self.shade(m, 520, .34)
        self.wall_type(S.Hook.cam(i), S.Hook.cam(i), S.Hook.WALL, m, b, HOOK)
        a = ease(clamp((b - .9) / .7))
        if a > 0:
            text(self.R, self.G, TAG[0], TAG[1], TAG[2], fit(TAG[0], TAG[3], track=-.03), (.42, .42), alpha=a, track=-.03, over=True)

    def _score(self):
        """the score as pieces: the cut-outs of edits/photo_set on a dark floor in front of our grey wall; light and matte"""
        sys.path.insert(0, str(P.ROOT / "edits"))
        from photo_set import cutout
        y, x = np.mgrid[:H, :W].astype(np.float32)
        l = .60 - .05 * (x / W - .3) ** 2 - .36 * ease(np.clip((y - 560) / 480, 0, 1))
        fy = 1452.0
        floor = .050 + .055 * np.clip((y - fy) / 468, 0, 1)
        k = np.clip(y - fy, 0, 1)
        l = l * (1 - k) + floor * k
        g, m = l.copy(), np.zeros((H, W), np.float32)
        put = []
        for col, kx, xs in (("white", 300, (124, 306, 488, 212, 398)), ("black", 812, (716, 908, 812))):
            put.append((col, "king", kx, 1500, 330))
            n = len(xs) - (2 if col == "white" else 1)
            put += [(col, "pawn", q, 1556 if j < n else 1640, 300 if j < n else 325) for j, q in enumerate(xs)]
        for col, kind, px, py, size in sorted(put, key=lambda q: q[3]):
            im, me = cutout(kind, col, yaw=0, pitch=3, lens=120, light="studio", size=1100, aspect=.86 if kind == "pawn" else .8, meta=True)
            a = np.ascontiguousarray(im[..., 3].astype(np.float32) / 255)
            v = (im[..., 0].astype(np.float32) / 255) ** 2.2 * (1.35 if col == "white" else 1.1)
            v = np.ascontiguousarray(v * a)
            s, (ox, oy) = size / me["unit"], me["base"]
            flip = aff(s, -s * .8, px, py + 10, ox=ox, oy=oy)
            sh = cv2.GaussianBlur(np.exp(-(((x - px - 14) / (size * .50)) ** 2 + ((y - py + 8) / (size * .13)) ** 2) ** 2).astype(np.float32), (0, 0), 9)
            l *= 1 - .75 * sh
            q = np.zeros((H, W), np.float32)            # its reflection in the floor
            sprite(q, q.copy(), v, a, flip, 1.0, 1.0, H)
            l += cv2.GaussianBlur(q, (0, 0), 7) * .13 * np.clip(1 - (y - py) / (size * 1.3), 0, 1) * (y > py - 14)
            sprite(l, g, v, a, aff(s, s, px, py, ox=ox, oy=oy), 1.0, 1.0, H)
            sprite(m, g, a, a, aff(s, s, px, py, ox=ox, oy=oy), 1.0, 1.0, H)
        return l, np.clip(m, 0, 1)

    def score(self, i, b):
        """one still, moved in the plane"""
        if not hasattr(self, "_sc"):
            self._sc = self._score()
        l, m = self._sc
        self.R[:], self.G[:] = l, l
        for b0, b1, mid, lines in SCORE:
            for s, x, y, wd, col in lines:
                text(self.R, self.G, s, x, y, fit(s, wd), col)
        u = (b - P.CH) / (P.CS - P.CH)
        z = 1.0 + .022 * u
        M = np.float32([[z, 0, 540 * (1 - z)], [0, z, 1250 * (1 - z)]])
        self.R[:] = cv2.warpAffine(self.R, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
        self.G[:] = self.R
        self.score_m = M

    def fall(self, i, b):
        l, m, i = self.plate("Fall", P.f_of(clock(b)))
        self.R[:], self.G[:] = l, l
        self.shade(m, 440, .52)
        c = S.Fall.cam(i)
        self.wall_type(c, c, S.Fall.WALL, m, b, ASIDE if b < P.C1 else RESIGN)   # the words stay in the frame while the camera moves

    def last(self, i, b):
        l, m, i = self.plate("Last", i)
        s, _, _ = self.plate("Last", i, "s")
        c = S.Last.cam(i)
        q = b - P.C2
        w = S.plane(c, S.Last.WALL)
        T = np.ones((H, W), np.float32)
        U = np.ones((H, W), np.float32)
        for t, x, y, wd, thin in LAST:
            X, Z, k = self.spot(c, x, y, S.Last.WALL)
            kw = dict(wght=640, track=-.03) if thin else {}
            text_on(T, U, t, w, X, Z, (fit(t, wd) if wd > 0 else -wd) / k, m, (.05, .05), alpha=.92 if thin else 1, **kw)
        warm = ease(clamp((q - .1) / 1.5)) * (1 - ease(clamp((b - P.C3 + .5) / .5)))         # the only colour in the film comes up slowly
        k0, s0 = np.array([.98, .98, .98]), np.array([.86, .86, .86])
        k1, s1 = np.array([1.38, .80, .37]), np.array([.80, .74, .80])
        a, d = k0 + (k1 - k0) * warm, s0 + (s1 - s0) * warm
        sun = .05 + .95 * ease(clamp((q - .0) / 1.2))   # the evening sun comes through the window
        sky = 1.45 - .50 * ease(clamp((q - .0) / 1.2))
        pl = [(l * a[j] * 1.32 * sun + s * d[j] * sky) * T for j in range(3)]
        return pl

    # ---- one frame ---------------------------------------------------------------------------------------------------------------
    def picture(self, i, b):
        """linear planes of the scene that is on at beat b"""
        if b < P.CH:
            self.hook(i, b)
        elif b < P.CS:
            self.score(i, b)
        elif b < P.CF:
            self.board(b)
        elif b < P.C1:
            self.fall(i, b)
        elif b < P.CR:
            self.dark(b)
        elif b < P.C2:
            self.fall(i, b)
        elif b < P.C3:
            return self.last(i, b)
        else:
            self.hook(0, P.b_of(.5 / P.FPS))
        return [self.R, self.G, self.G]

    def target(self, b):
        """screen point the dive around beat b goes into / comes out of: his king, only 42...Nd4+ goes through the knight"""
        import chess
        cut = min((d[0] for d in DIVES), key=lambda q: abs(q - b))
        before = b < cut
        f = lambda sh, p, q=b: S.project(sh.cam(P.f_of(clock(q))), p)
        hook = lambda q: f(S.Hook, (.62, 0, .95), q)
        if cut == P.CS and before or cut == P.CH and not before:
            return tuple(self.score_m @ [812, 1230, 1])
        if cut == P.CH:
            return hook(b)
        if cut == P.CS:
            return self.at(chess.G8, b)
        if cut == P.CF:
            return self.at(chess.D4, b) if before else f(S.Fall, (*S.Fall.knight(clock(b)), .75))
        if cut == P.C1:
            return f(S.Fall, (*S.Fall.BK, 1.0)) if before else self.at(chess.H8, b)
        if cut == P.CR:
            return self.at(chess.H8, b) if before else f(S.Fall, (*S.Fall.BK, 1.0))
        if cut == P.C2:
            return f(S.Fall, (*S.Fall.BK, 1.2)) if before else f(S.Last, (-.42, .05, .95))
        return f(S.Last, (-.42, .05, .95)) if before else hook(0)

    def at(self, sq, b):
        x, y = BD.sq_xy(sq)
        return self.cam(b).pt(x, y - .30 * BD.SQ)

    def frame(self, i):
        b = P.b_of((i + .5) / P.FPS)                    # the middle of the frame: a landing is at most half a frame off the beat
        pl = self.picture(i, b)
        ex = 1.0
        # dive
        for cut, before, after in DIVES:
            if cut - before <= b < cut + after:
                def sc(q):
                    if q < cut:
                        return math.exp(2.55 * clamp((q - cut + before) / before) ** 2.6)
                    return math.exp(2.55 * (1 - clamp((q - cut) / after)) ** 3.4)
                db = .55 / P.FPS / P.T
                s0, s1 = sc(b - db / 2 if b >= cut or b - db / 2 < cut else b), sc(b + db / 2 if (b < cut) == (b + db / 2 < cut) else b)
                cx, cy = self.target(b)
                s = sc(b)
                e = clamp(math.log(s) / 2.55)
                if s > 1.004:
                    n = int(min(34, max(6, abs(s1 - s0) / s * 80)))
                    pull = ease(e)
                    tx, ty = (540 - cx) * pull, (960 - cy) * pull
                    out = []
                    for k, q in enumerate(pl):
                        if k == 2 and q is pl[1]:
                            out.append(out[1])
                            continue
                        D = np.empty((H, W), np.float32)
                        _zoomblur(q, D, cx, cy, s0, s1, tx, ty, n)
                        out.append(D)
                    pl = out
                ex *= 1 - .96 * clamp((e - .50) / .42) ** 1.5
        ex *= self.light(b)
        slip = sum(a * math.exp(-(b - q) / .16) for q, a in ((P.MISTAKE, 46), (P.KEY, 34)) if 0 <= b - q < 2)       # the film jumps in the gate
        im = self.f.develop(pl[0], pl[1], pl[2], i, ex=ex, slip=slip)
        return im

    def light(self, b):
        """exposure: base of the scene, pulse on the snare (odd beats), flashes on the big moments"""
        base = 1.12 if b < P.CS or b >= P.C3 else 1.03 if b < P.CF else 1.16 if b < P.C1 or P.CR <= b < P.C2 else 1.0
        d = (b - 1) % 2
        k = .06 if b < P.CS else .09 if 48 <= b < P.CF else .055 if b < P.CF else .04
        base *= 1 + k * math.exp(-d / .32) if b < P.C2 else 1
        for q, a, l in ((4, .15, .25), (49, .16, .3), (P.MISTAKE, .34, .35), (P.KEY, .26, .30), (P.GHOST[3], .5, .3)):
            if 0 <= b - q < 3:
                base *= 1 + a * math.exp(-(b - q) / l)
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
    a = ap.parse_args()
    (OUT / "stills").mkdir(parents=True, exist_ok=True)
    kw = dict(plates=a.plates)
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
                           "-crf", "24" if a.draft else "19", "-maxrate", "9500k", "-bufsize", "14M", "-x264-params", "keyint=150:scenecut=0", "-colorspace", "bt709", "-color_primaries", "bt709",
                           "-color_trc", "bt709", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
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
