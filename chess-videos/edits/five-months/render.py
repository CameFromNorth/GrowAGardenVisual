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
DARK = dict(white=.085, grey=.022, wall=.026, note=(628, 176))           # the board on the blackboard



def fit(s, w, **k):
    """type size at which the words are w px wide"""
    return int(w / width(s, 200, **k) * 200)


def cap(b0, b1, *lines, come=1.0):
    """lines: (words, x, baseline, width in px[, ink])"""
    return b0, b1, [(q[0], q[1], q[2], fit(q[0], q[3]), q[4] if len(q) > 4 else BLACK_INK, (-1) ** n) for n, q in enumerate(lines)], come


# ---- type behind the board: first beat, last beat, lines ----------------------------------------------------------------------------------
CAPS = [
    cap(12.05, 15.05, ("a new match.", 42, 288, 880), ("the last game.", 42, 478, 940), ("moscow, november 1985", 46, 572, 640), come=.8),
    cap(14.80, 18.00, ("white had", 42, 338, 860), ("to win.", 42, 586, 800), come=.8),
    cap(18.05, 22.75, ("nine moves later,", 42, 340, 950), ("he hit back.", 42, 570, 930)),
    cap(24.15, 29.15, ("he gave", 42, 340, 690), ("a pawn.", 42, 586, 690)),
    cap(29.35, 34.85, ("a rook came", 42, 346, 920), ("for his king.", 42, 578, 940)),
    cap(35.05, 39.15, ("then he gave", 42, 336, 700), ("one more.", 42, 582, 700)),
    cap(39.25, 42.85, ("a knight for", 42, 350, 690), ("a bishop.", 42, 586, 690)),
    cap(46.15, 50.15, ("white took", 42, 340, 900), ("two more pawns.", 42, 572, 960)),
    cap(50.10, 54.45, ("he took", 42, 330, 760), ("a knight.", 42, 580, 800)),
    cap(56.05, 60.25, ("one pawn move", 42, 344, 950), ("too many.", 42, 586, 880)),
    cap(60.25, 65.10, ("a bishop for", 42, 350, 690), ("a bishop.", 42, 586, 690)),
]
# giants behind the board: (kind, rises from beat, tips on beat, x, px per unit): what he gives away
GIANTS = [("pawn", 24.2, 25.4, 890, 440), ("pawn", 35.2, 36.4, 890, 440), ("knight", 39.4, 41.1, 890, 370), ("bishop", 60.6, 63.1, 900, 330)]

# ---- camera events on the board: they arrive with a landing, hold, and pull back to the whole board -------------------------------------
# (start, arrival, leave, back, [(beat, (file, rank) from Black's left, zoom)], tilt, a hit stops dead / hit top: only the board moves)
EVENTS = [
    (22.2, 23.0, 23.35, 24.6, [(22.2, (1.5, 2.45), 2.05)], .026, "hit"),                   # 27.Rg3
    (42.2, 43.0, 43.5, 44.9, [(42.2, (5.5, 1.55), 2.25)], -.034, "hit"),                   # 34...Nxc2
    (50.4, 51.0, 51.3, 52.4, [(50.4, (5.6, 2.45), 1.46)], .0, "hit top"),                  # 37...Rxb3
    (56.4, 57.0, 57.3, 58.4, [(56.4, (3.5, 3.0), 1.36)], .0, "hit top"),                   # 40.e5
    (60.45, 61.0, 61.25, 62.3, [(60.45, (2.0, 1.5), 1.44)], .0, "hit top"),                # 41...Bxg2+
]
# ---- type on the walls of the pictures: (first beat, last beat, [(words, x, baseline, width in px or -size, ink, beats later)]) -------------------
WALL_RED = (1.0, .02)                                   # printed on a grey wall
HOOK = [(-9, 3.55, [("they played", 48, 222, 950, BLACK_INK, 0), ("for", 52, 484, 330, BLACK_INK, 0), ("five", 425, 484, 480, WALL_RED, 0), ("months.", 48, 736, 910, WALL_RED, 0)]),
        (3.0, 99, [("then the", 48, 268, 830, BLACK_INK, 0), ("match was", 48, 490, 940, BLACK_INK, 0), ("stopped.", 48, 734, 920, BLACK_INK, .1)])]
TAG = ("karpov – kasparov, moscow 1984 – 85", 64, 1668, 720)
SCORE = [(6.9, 99, [("kasparov was 21", 48, 330, 980, BLACK_INK, 0), ("and behind.", 48, 556, 960, BLACK_INK, .4), ("three wins to five.", 54, 690, 740, BLACK_INK, 2.0)])]
FALL = [(64.9, 68.85, [("a knight", 48, 330, 900, BLACK_INK, 0), ("stepped aside.", 48, 556, 980, BLACK_INK, .15)]),
        (68.6, 99, [("white", 60, 340, 760, BLACK_INK, 0), ("resigned.", 60, 590, 950, BLACK_INK, .15)])]
# words, x, baseline, width or -size, beats after the cut, thin
LAST = [("this time there was a winner.", 84, 216, 760, .55, False), ("he was 22,", 80, 422, 860, 1.3, False), ("the youngest", 80, 580, 860, 2.2, False),
        ("champion until then.", 80, 716, 900, 3.0, False), ("CamefromXegave", 84, 1748, -40, 3.6, True), ("karpov – kasparov, moscow 1985", 84, 1798, -34, 3.6, True)]
MID = (P.CS, P.CF)

# ---- dives: the camera falls into a black piece and comes out of it in the next picture ------------------------------------------------
# (beat of the cut, beats before, beats after)
DIVES = [(P.CH, .75, .95), (P.CS, .70, .90), (P.CF, .72, 1.0), (P.C1, .70, .95), (P.C2, .65, 1.05), (P.C3, .85, 1.0)]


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
        if a == b or b - a > 8:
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
    def slide(b, b0, b1, side, far=1250.0, creep=11.0, mid=None, come=1.0):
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
                a = max(a, .014) if i >= 26 else a      # from 36...Rb7 on it hits harder
                a = {28: .045, 33: .034, 36: .034, P.NK: .075}.get(i, a)
                k = a * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .13))
                z += k
                fx, fy = BD.sq_xy(m["b"])
                x += (fx - 540) * k * 1.6
                y += (fy - BD.Y0 - 488) * k * 1.6
                if i >= 28:                             # and tilts it, left and right in turn
                    kick += (-1) ** i * .0125 * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .15))
        if b < P.C1 - .01:
            seg = [(11, 18, 1.0, 1.04), (18, 35, 1.0, 1.04), (35, 50, 1.0, 1.04), (50, 66, 1.0, 1.04)]
            for q0, q1, z0, z1 in seg:
                if q0 <= b < q1:
                    z *= z0 + (z1 - z0) * (b - q0) / (q1 - q0)
        else:
            z *= 1.02 + .06 * (b - P.C1) / (P.C2 - P.C1)
        rot = .0055 * math.sin(2 * math.pi * b / 17.0) + kick
        x += 7 * math.sin(2 * math.pi * b / 13.0)
        dy = 0.0
        if MID[0] <= b < MID[1]:                        # every landing also moves the frame on, quickly, to a new place
            for i, t0 in enumerate(self.b.t[:P.NK]):
                u = (t - t0 + .10) / .30
                if u > 0:
                    w = 1.0 if i >= 26 else .6
                    n, m = self.place(i), self.place(i - 1) if i else (0, 0, 0, 0)
                    e = ease(min(1.0, u)) * w
                    x += (n[0] - m[0]) * e
                    dy += (n[1] - m[1]) * e
                    z += (n[2] - m[2]) * e
                    rot += (n[3] - m[3]) * e
            k = 1 - ease(clamp((b - 63.2) / .6))       # quiet again for the queen's move
            f = ease(clamp((b - 12.2) / 1.2))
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
        """an event is on in which only the board moves, not the wall behind it"""
        return any(e[0] <= b < e[3] and e[6] == "hit top" for e in EVENTS)

    def back(self, b):
        def f(R, G, cam):
            if self.on_top(b):
                cam = self.base(b)
            for b0, b1, lines, come in CAPS:
                if b0 <= b < b1:
                    for s, x, y, size, col, side in lines:
                        dx, vx = self.slide(b, b0, b1, side, come=come)
                        text(R, G, s, *cam.pt(x + dx, y), size, col, zoom=cam.z, rot=cam.rot, vx=vx)
            for kind, b0, b1, x, size in GIANTS:
                if b0 <= b < b1 + 1.9:
                    P_, A, fx, fy, U = self.g[kind]
                    up = out3((b - b0) / 1.05)
                    v = max(0.0, (b - b1) / 1.0)
                    rot = -1.62 * min(1, v) ** 2.2                                   # falls over the word, then sinks behind the board
                    s = size / U * cam.z
                    sx, sy = cam.pt(x + 9 * math.sin(b * .8), 1190 - 520 * up + 260 * max(0, v - .55) ** 1.6)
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
            if b < P.GHOST[3] + .5:
                for t, x, y, w, side in (("if the king", 42, 386, 590, 1), ("hides on g1:", 42, 578, 900, -1)):
                    a, vx = self.slide(b, P.C1 + .1, P.GHOST[3] + .5, side)
                    text(R, G, t, *cam.pt(x + a, y), fit(t, w), CHALK, zoom=cam.z, rot=cam.rot, vx=vx, over=True)
            if b >= P.GHOST[3] - .35:
                a, vx = self.slide(b, P.GHOST[3] - .35, 199, 1, mid=P.GHOST[3] + 1.2, come=.8)
                text(R, G, "mate.", *cam.pt(36 + a, 586), 372, (.74, .020), zoom=cam.z, rot=cam.rot, vx=vx, over=True)
        self.b.ghost(R, G, b, cam, back, DARK)

    # ---- pictures ----------------------------------------------------------------------------------------------------------------
    def spot(self, c, x, y, z=0.0):
        """screen point -> point on the plane y = z seen by camera c, and px per unit there"""
        h = np.linalg.inv(S.plane(c, z))
        p = h @ [x, y, 1]
        q = h @ [x + 100, y, 1]
        return p[0] / p[2], p[1] / p[2], 100 / (q[0] / q[2] - p[0] / p[2])

    def wall_type(self, c, ref, plane, m, b, blocks):
        """blocks: (first beat, last beat, [(words, x, baseline, width or -size, ink, delay)]) in screen px of the camera ref, painted on the wall"""
        w = S.plane(c, plane)
        for b0, b1, lines in blocks:
            rows = sorted({q[2] for q in lines})
            for s, x, y, wd, col, late in lines:
                if b0 + late <= b < b1:
                    size = fit(s, wd) if wd > 0 else -wd
                    X, Z, k = self.spot(ref, x, y, plane)
                    a, vx = self.slide(b, b0 + late, b1, (-1) ** rows.index(y), mid=2.0 if b0 < 0 else b0 + 2.6, creep=7.0)
                    text_on(self.R, self.G, s, w, X + a / k, Z, size / k, m, col, vx=vx / k)

    def shade(self, m, y0, k):
        """the wall gets darker towards the floor, so that the white pieces stand out"""
        y = np.arange(H, dtype=np.float32)[:, None]
        g = 1 - k * ease(np.clip((y - y0) / 620, 0, 1))
        self.R *= g + (1 - g) * m
        self.G[:] = self.R

    def hook(self, i, b):
        l, m, i = self.plate("Hook", i)
        self.R[:], self.G[:] = l, l
        self.shade(m, 520, .34)
        self.wall_type(S.Hook.cam(i), S.Hook.cam(20), S.Hook.WALL, m, b, HOOK)
        a = ease(clamp((b - .9) / .7))
        if a > 0:
            text(self.R, self.G, TAG[0], TAG[1], TAG[2], fit(TAG[0], TAG[3], track=-.03), (.42, .42), alpha=a, track=-.03, over=True)

    def score(self, i, b):
        """one still, moved in the plane"""
        l, m, _ = self.plate("Score", 0)
        self.R[:], self.G[:] = l, l
        self.shade(m, 480, .42)
        c = S.Score.cam(0)
        self.wall_type(c, c, S.Score.WALL, m, b, SCORE)
        u = (b - P.CH) / (P.CS - P.CH)
        z = 1.012 + .055 * u
        M = np.float32([[z, 0, 330 * (1 - z) + 6], [0, z, 1250 * (1 - z)]])
        self.R[:] = cv2.warpAffine(self.R, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
        self.G[:] = cv2.warpAffine(self.G, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
        self.score_m = M

    def fall(self, i, b):
        l, m, i = self.plate("Fall", i)
        self.R[:], self.G[:] = l, l
        self.shade(m, 440, .52)
        c = S.Fall.cam(i)
        self.wall_type(c, c, S.Fall.WALL, m, b, FALL)   # the words stay in the frame while the camera moves

    def last(self, i, b):
        l, m, i = self.plate("Last", i)
        s, _, _ = self.plate("Last", i, "s")
        c = S.Last.cam(i)
        q = b - P.C2
        w = S.plane(c, S.Last.WALL)
        T = np.ones((H, W), np.float32)
        U = np.ones((H, W), np.float32)
        r0 = S.Last.cam(int(P.f_of(P.C2 + 4.5)))
        for t, x, y, wd, b0, thin in LAST:
            a = clamp((q - b0) / 1.0)
            if a > 0:
                X, Z, k = self.spot(r0, x, y, S.Last.WALL)
                kw = dict(wght=640, track=-.03) if thin else {}
                text_on(T, U, t, w, X + .05 * (1 - out3(a)), Z, (fit(t, wd) if wd > 0 else -wd) / k, m, (.05, .05), alpha=ease(a) * (.92 if thin else 1), **kw)
        warm = ease(clamp((q - .4) / 2.8)) * (1 - ease(clamp((b - P.C3 + .7) / .7)))         # the only colour in the film comes up slowly
        k0, s0 = np.array([.98, .98, .98]), np.array([.86, .86, .86])
        k1, s1 = np.array([1.38, .80, .37]), np.array([.80, .74, .80])
        a, d = k0 + (k1 - k0) * warm, s0 + (s1 - s0) * warm
        sun = .05 + .95 * ease(clamp((q - .2) / 1.9))   # the evening sun comes through the window
        sky = 1.45 - .50 * ease(clamp((q - .2) / 1.9))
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
        elif b < P.C2:
            self.dark(b)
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
        f = lambda sh, p, q=b: S.project(sh.cam(P.f_of(q)), p)
        hook = lambda q: f(S.Hook, (.62, 0, .95), q)
        if cut == P.CS and before or cut == P.CH and not before:
            x, y = S.project(S.Score.cam(0), (S.Score.KX, .55, 1.35))
            return tuple(self.score_m @ [x, y, 1])
        if cut == P.CH:
            return hook(b)
        if cut == P.CS:
            return self.at(chess.G8, b)
        if cut == P.CF:
            return self.at(chess.D4, b) if before else f(S.Fall, (*S.Fall.knight(b), .75))
        if cut == P.C1:
            return f(S.Fall, (*S.Fall.BK, 1.0)) if before else self.at(chess.H8, b)
        if cut == P.C2:
            return self.at(chess.H8, b) if before else f(S.Last, (-.42, .05, .95))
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
        neg = self.negative(b)
        slip = sum(a * math.exp(-(b - q) / .16) for q, a in ((P.CUT, 60), (51, 34), (P.KEY, 34)) if 0 <= b - q < 2)       # the film jumps in the gate
        im = self.f.develop(pl[0], pl[1], pl[2], i, ex=ex, slip=slip)
        if neg:
            im = 255 - im
        return im

    def light(self, b):
        """exposure: base of the scene, pulse on the snare (odd beats), flashes on the big moments"""
        base = 1.12 if b < P.CS or b >= P.C3 else 1.06 if b < P.CF else 1.20 if b < P.C1 else 1.0
        d = (b - 1) % 2
        k = .06 if b < P.CS else .11 if 47 <= b < P.CF else .055 if b < P.CF else .04
        base *= 1 + k * math.exp(-d / .32) if b < P.C2 else 1
        for q, a, l in ((3, .22, .25), (P.CUT, .8, .27), (51, .45, .32), (P.KEY, .85, .30), (P.GHOST[3], .5, .3)):
            if 0 <= b - q < 3:
                base *= 1 + a * math.exp(-(b - q) / l)
        return base

    @staticmethod
    def negative(b):
        return P.CUT <= b < P.CUT + .27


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
                           "-crf", "24" if a.draft else "20", "-maxrate", "9600k", "-bufsize", "19M", "-x264-params", "keyint=150:scenecut=0", "-colorspace", "bt709", "-color_primaries", "bt709",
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
