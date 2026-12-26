"""The edit: scenes, type, dives.   render.py --beats 363,375.6,..   |  --draft  |  (full)   [--workers N] [--range f0,f1]"""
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
import film as FM                                       # noqa: E402
import plan as P                                        # noqa: E402
import shots as S                                       # noqa: E402
from board import clamp, ease, in3, io, out3, out5      # noqa: E402
from draw import _bil, BLACK_INK, H, KIND, RED_INK, W, aff, ink, jit, load, on_plane, sprite, text, text_on, width  # noqa: E402

OUT = P.BUILD
CHALK = (.66, .66)
DARK = dict(white=.085, grey=.022, wall=.026, note=(676, 150))           # the board on the blackboard

# ---- type behind the board: (first beat, last beat, [(words, x, baseline, size, ink, side it comes from)], beats to slide in, stays put) ----
CAPS = [
    (369.9, 374.6, [("varna, 1962.", 42, 356, 172, BLACK_INK, 1), ("he was 25.", 42, 586, 212, BLACK_INK, -1)], 1.25, False),
    (374.5, 383.2, [("he gave away", 42, 344, 160, BLACK_INK, 1), ("a pawn.", 42, 586, 248, BLACK_INK, -1)], 1.25, False),
    (390.0, 397.4, [("he did not", 42, 356, 206, BLACK_INK, 1), ("play safer.", 42, 586, 206, BLACK_INK, -1)], 1.25, False),
    (401.9, 407.9, [("black attacked", 42, 366, 152, BLACK_INK, 1), ("his queen.", 42, 586, 184, BLACK_INK, -1)], 1.1, False),
    (407.95, 412.05, [("his queen", 42, 340, 218, RED_INK, 1), ("for a knight.", 42, 586, 178, BLACK_INK, -1)], .9, False),
    (412.0, 416.5, [("he offered", 42, 352, 208, BLACK_INK, 1), ("a bishop.", 42, 586, 230, BLACK_INK, -1)], 1.0, False),
    (427.95, 433.0, [("the black queen", 42, 366, 143, BLACK_INK, 1), ("for a bishop.", 42, 586, 172, BLACK_INK, -1)], .9, False),
    (433.4, 439.6, [("he kept", 42, 340, 232, BLACK_INK, 1), ("offering.", 42, 586, 246, BLACK_INK, -1)], 1.25, False),
    (440.9, 445.9, [("a knight", 42, 346, 230, BLACK_INK, 1), ("for a bishop.", 42, 586, 172, BLACK_INK, -1)], 1.1, False),
    (445.95, 452.0, [("23 moves later,", 42, 190, 116, BLACK_INK, 1)], .7, False),
    (447.95, 452.0, [("black", 42, 390, 236, BLACK_INK, 1), ("resigned.", 42, 586, 224, BLACK_INK, -1)], .8, False),
    (451.9, 456.4, [("a correct one,", 42, 346, 158, BLACK_INK, 1), ("and his.", 42, 586, 262, RED_INK, -1)], 1.0, False),
]
# giants behind the board: (colour, kind, rises from beat, tips on beat, x, px per unit)
GIANTS = [("white", "queen", 399.4, 402.0, 850, 288), ("black", "queen", 425.0, 428.0, 850, 288)]

# ---- camera events on the board: they arrive with a landing, hold, and pull back to the whole board -------------------------------------
# (start, arrival, leave, back, [(beat, square or (file, rank) from the left and from the top, zoom)], tilt, a hit stops dead / a glide eases in)
EVENTS = [
    (377.2, 378.0, 378.4, 379.5, [(377.2, (4.5, 3.5), 1.75)], .022, "hit"),                 # 14...Qxe5
    (397.1, 398.0, 398.6, 399.8, [(397.1, (3.6, 4.0), 1.70)], -.018, "glide"),              # 17.Nc4 at her side
    (405.35, 406.0, 406.35, 407.4, [(405.35, (4.4, 3.0), 2.05)], -.036, "hit"),               # 19.exf6: she stays where she is
    (431.35, 432.0, 432.4, 433.5, [(431.35, (3.6, 1.8), 2.20)], -.034, "hit"),              # 23.Nd6+
    (439.4, 440.0, 440.3, 441.2, [(439.4, (5.6, 5.0), 1.60)], .020, "glide"),               # 25.g3
]
MID = (390.95, 455.4)                                   # the middle of the game: busier camera, more light

# ---- dives: the camera falls into a black piece and comes out of it in the next picture ------------------------------------------------
# (beat of the cut, beats before, beats after)
DIVES = [(P.C0, 1.05, 1.15), (P.C1, .85, 1.15), (P.C2, .85, 1.10), (P.C3, .75, 1.10), (P.C4, .75, 1.10), (P.C5, .95, 1.45), (P.C6, 1.0, 1.1)]
BRIGHT = (P.C1, P.C2)                                   # these two go through the white king: the film burns out instead of going dark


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


def giant(kind, colour):
    sys.path.insert(0, str(P.ROOT / "edits"))
    import photo_set
    photo_set.CACHE = P.BUILD / "cache"                 # our own cache folder
    return photo_set.cutout(kind, colour, yaw=0, pitch=3, lens=120, light="studio", size=1100, aspect=.86 if kind == "pawn" else .8, meta=True)


class Show:
    def __init__(self, plates="plates"):
        self.b, self.f = BD.Board(), FM.Film()
        self.R, self.G, self.X, self.Y = (np.zeros((H, W), np.float32) for _ in range(4))
        self.none = np.zeros((H, W), np.float32)
        self.plates = plates
        self.g = {}
        for k in {(g[1], g[0]) for g in GIANTS}:
            im, m = giant(*k)
            a = im[..., 3].astype(np.float32) / 255
            l = np.interp(im[..., 0], np.linspace(0, 255, 256), (np.linspace(0, 1, 256) ** 2.2)).astype(np.float32)
            if k[1] == "white":                         # firm modelling, so that it stands out from the wall
                e = cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5)
                l = l * .95 * (1 - .55 * np.exp(-(e / 9.0) ** 1.3))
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
    def slide(b, b0, b1, side, far=1250.0, creep=11.0, mid=None, come=1.25):
        """x offset of a line of type and its speed in px per frame: thrown in, creeping, thrown out"""
        mid = (b0 + b1) / 2 if mid is None else mid

        def x(q):
            u, v = (q - b0) / come, (q - (b1 - .85)) / .85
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
                a = max(a, .013) if i >= P.IX["exf6"] else a
                a = {P.IX["exf6"]: .050, P.IX["gone"]: .075, P.IX["bf5"]: .034, P.IX["back"]: .070, P.IX["nd6"]: .034, P.IX["bxa6"]: .040, P.IX["end"]: .055}.get(i, a)
                k = a * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .13))
                z += k
                fx, fy = BD.sq_xy(m["b"])
                x += (fx - 540) * k * 1.6
                y += (fy - BD.Y0 - 488) * k * 1.6
                if i >= P.IX['exf6']:                             # and tilts it, left and right in turn
                    kick += (-1) ** i * .0125 * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .15))
        dark = P.C3 <= b < P.C4
        for q0, q1, z0, z1 in ((P.C0, P.C1, 1.0, 1.04), (P.C2, 404, 1.0, 1.04), (404, P.C3, 1.0, 1.04), (P.C3, P.C4, 1.01, 1.06), (P.C4, 436, 1.0, 1.04), (436, 446, 1.0, 1.035), (446, P.C5 + 1, 1.0, 1.045)):
            if q0 <= b < q1:
                z *= z0 + (z1 - z0) * (b - q0) / (q1 - q0)
        rot = .0055 * math.sin(2 * math.pi * (b - 370) / 23.0) + kick
        x += 7 * math.sin(2 * math.pi * (b - 370) / 17.0)
        dy = 0.0
        if MID[0] <= b < MID[1] and not dark:           # every landing also moves the frame on, quickly, to a new place
            for i, t0 in enumerate(self.b.t[5:27], 5):
                u = (t - t0 + .10) / .30
                if u > 0:
                    w = 1.0 if i >= P.IX['exf6'] else .55
                    n, m = self.place(i), self.place(i - 1) if i > 5 else (0, 0, 0, 0)
                    e = ease(min(1.0, u)) * w
                    x += (n[0] - m[0]) * e
                    dy += (n[1] - m[1]) * e
                    z += (n[2] - m[2]) * e
                    rot += (n[3] - m[3]) * e
            k = 1 - ease(clamp((b - 445.9) / .8))       # quiet again for the end
            f = ease(clamp((b - 391.3) / 1.5))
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
            for b0, b1, lines, come, _ in CAPS:
                if b0 <= b < b1:
                    for s, x, y, size, col, side in lines:
                        dx, vx = self.slide(b, b0, b1, side, come=come)
                        text(R, G, s, *cam.pt(x + dx, y), size, col, zoom=cam.z, rot=cam.rot, vx=vx)
            for colour, kind, b0, b1, x, size in GIANTS:
                if b0 <= b < b1 + 1.9:
                    P_, A, fx, fy, U = self.g[kind, colour]
                    up = out3((b - b0) / 1.4)
                    v = max(0.0, (b - b1) / 1.3)
                    if colour == "white" and kind == "queen":                  # she is not taken yet: she only sinks back
                        up, v = up * (1 - in3(v / .8)), 0.0
                    rot = -1.62 * min(1, v) ** 2.2                                   # falls over the word, then sinks behind the board
                    s = size / U * cam.z
                    sx, sy = cam.pt(x + 9 * math.sin(b * .8), 1190 - 520 * up + 260 * max(0, v - .55) ** 1.6)
                    ink(R, G, self._soft((kind, colour)), aff(s, s, sx + 30, sy + 12, rot, ox=fx, oy=fy), .30, .05, .05, H, 0)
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
            if not P.TAKEN - .3 <= b < P.TAKEN + 5 and not 450.5 < b:
                self.X[:] = self.Y
            else:
                _planeblur(R, self.X, M)
            R[:], G[:] = self.X, self.Y
        # the light of the window wanders over wall and board
        u = b - 370
        if MID[0] <= b < MID[1]:
            C = np.diag([.25, .25, 1.0]) @ self.cam(b).mat() @ np.array([[2.48, 0, -1500 + 34 * (b - 391)], [0, 2.48, -640 + 12 * (b - 391)], [0, 0, 1.0]])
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
            M = np.float32([[.62, 0, -230 + 2.1 * u], [0, .62, -120 + 1.0 * u]])
            w = cv2.warpAffine(self._window(), M, (W // 4, H // 4), borderValue=0)
            g = cv2.resize(w, (W, H), interpolation=cv2.INTER_LINEAR) * .15 + .925
        self.R *= g
        self.G *= g

    # ---- if black takes the bishop: the same board on the blackboard ---------------------------------------------------------------------------
    def dark(self, b):
        R, G = self.R, self.G
        cam = self.cam(b)

        def back(R, G, cam):
            if b < P.GHOST[1] + .7:
                for t, x, y, size, side in (("if black", 42, 366, 196, 1), ("takes it:", 42, 586, 226, -1)):
                    a, vx = self.slide(b, P.C3 + .1, P.GHOST[1] + .7, side, come=1.0)
                    text(R, G, t, *cam.pt(x + a, y), size, CHALK, zoom=cam.z, rot=cam.rot, vx=vx, over=True)
            if b >= P.GHOST[1]:
                a, vx = self.slide(b, P.GHOST[1], 499, 1, mid=P.GHOST[1] + 2.0, come=.9)
                text(R, G, "fork.", *cam.pt(36 + a, 586), 420, (.74, .020), zoom=cam.z, rot=cam.rot, vx=vx, over=True)
        self.b.ghost(R, G, b, cam, back, DARK)

    # ---- pictures ----------------------------------------------------------------------------------------------------------------
    def spot(self, c, x, y, z=0.0):
        """screen point -> point on the plane y = z seen by camera c, and px per unit there"""
        h = np.linalg.inv(S.plane(c, z))
        p = h @ [x, y, 1]
        q = h @ [x + 100, y, 1]
        return p[0] / p[2], p[1] / p[2], 100 / (q[0] / q[2] - p[0] / p[2])

    def lay(self, c0, plane, items):
        """type given in screen px of the reference camera c0 -> items on the plane"""
        out = []
        for s, x, y, size, col in items:
            X, Z, k = self.spot(c0, x, y, plane)
            out.append((s, X, Z, size / k, col, k))
        return out

    def dim(self, m, q, y0, d0, k=.5):
        """a darker lower half behind the pieces, so that the white ones stand out"""
        y = np.arange(H, dtype=np.float32)[:, None]
        g = 1 - q * k * ease(np.clip((y - y0) / d0, 0, 1))
        self.R *= g + (1 - g) * m
        self.G[:] = self.R

    def hook(self, i, b):
        l, m, i = self.plate("Hook", i)
        R, G = self.R, self.G
        R[:], G[:] = l, l
        self.dim(m, 1.0, 960, 480, .66)
        c = S.Hook.cam(i)
        w = S.plane(c, 0.0)
        u = b - P.B0
        ln = [("“", "there are two kinds of", "", 101, 262, BLACK_INK), ("", "sacrifices:", "", 226, 470, BLACK_INK), ("", "correct ones,", "", 178, 676, BLACK_INK)]
        items = [(a + t, 52 - width(a, z), y, z, col) for a, t, _, z, y, col in ln]
        z = 216
        items += [("and", 44, 910, z, BLACK_INK), ("mine.”", 44 + width("and mine.”", z) - width("mine.”", z), 910, z, RED_INK)]
        for n, (s, x, z, size, col, k) in enumerate(self.lay(S.Hook.cam(34), 0.0, items)):
            text_on(R, G, s, w, x + (1 if n % 2 else -1) * (0 < n < 3) * .010 * (u - 3.5), z, size, m, col)
        a = out5((b - 365.2) / 1.4)
        if a > 0:
            for s, x, z, size, col, k in self.lay(S.Hook.cam(60), 0.0, [(t, 1000 - width(t, 58, track=-.045), y, 58, BLACK_INK) for t, y in (("mikhail tal,", 1030), ("as reported", 1090))]):
                text_on(R, G, s, w, x + (1 - a) * 1.4 - .013 * (u - 5), z, size, m, col, vx=(1 - a) ** 1.2 * .10, track=-.045)

    def throne(self, i, b):
        l, m, i = self.plate("Throne", i)
        R, G = self.R, self.G
        c = S.Throne.cam(i)
        R[:], G[:] = l, l
        self.dim(m, 1.0, 520, 420, .52)
        w = S.plane(c, S.Throne.WALL)
        r0, r1 = S.Throne.cam(int(P.f_of(385.0))), S.Throne.cam(int(P.f_of(388.8)))
        A = [("two years earlier,", 50, 208, 124, BLACK_INK), ("he was world", 50, 382, 166, BLACK_INK), ("champion.", 50, 582, 218, BLACK_INK)]
        B = [("it lasted", 60, 366, 236, BLACK_INK), ("one year.", 60, 600, 230, BLACK_INK)]
        for ref, items, starts, b1 in ((r0, A, (382.5, 382.9, 383.3), 387.6), (r1, B, (387.0, 387.2), 499)):
            for n, ((s, x, z, size, col, k), b0) in enumerate(zip(self.lay(ref, S.Throne.WALL, items), starts)):
                if b0 <= b < b1:
                    a, vx = self.slide(b, b0, b1, (-1) ** (n + (items is B)), mid=385.2 if items is A else 388.8, come=1.0)
                    text_on(R, G, s, w, x + a / k, z, size, m, col, vx=vx / k)

    def last(self, i, b):
        l, m, i = self.plate("Last", i)
        s, _, _ = self.plate("Last", i, "s")
        c = S.Last.cam(i)
        w = S.plane(c, 1.05)
        T = np.ones((H, W), np.float32)
        U = np.ones((H, W), np.float32)
        x0, out = 70, 461.2
        q = [("30 years later,", x0, 236, 112, 456.0, out, .058), ("he beat", x0, 430, 216, 456.5, out, .058), ("kasparov.", x0, 650, 216, 457.2, out, .058), ("moscow blitz, may 1992", x0 + 6, 738, 60, 458.3, out, .035),
             ("a month later", x0, 330, 158, 461.5, 499, .058), ("he was gone.", x0, 520, 174, 462.3, 499, .058), ("he never stopped playing.", x0 + 4, 654, 84, 464.0, 499, .058),
             ("CamefromXegave", 62, 1790, 36, 462.8, 499, .03), ("tal – hecht, 1962", 62, 1838, 36, 462.8, 499, .03)]
        r0, r1 = S.Last.cam(int(P.f_of(458.8))), S.Last.cam(int(P.f_of(465.0)))
        for t, x, y, size, b0, b1, tr in q:
            a = clamp((b - b0) / 1.1) * (1 - clamp((b - b1) / .55))
            if a > 0:
                X, Z, k = self.spot(r0 if b1 == out else r1, x, y, 1.05)
                small = size < 70
                text_on(T, U, t, w, X + .05 * (1 - out3(a)), Z, size / k, m, (.10, .10) if small else (.05, .05), alpha=ease(a) * (.92 if small else 1), wght=640 if small else 800, track=-tr)
        warm = ease(clamp((b - 455.8) / 3.2))           # the only colour in the film comes up slowly
        k0, s0 = np.array([.98, .98, .98]), np.array([.86, .86, .86])
        k1, s1 = np.array([1.38, .80, .37]), np.array([.80, .74, .80])
        a, d = k0 + (k1 - k0) * warm, s0 + (s1 - s0) * warm
        up = ease(clamp((b - 455.7) / 2.0))             # the evening sun comes through the window
        sun, sky = .05 + .95 * up, 1.45 - .50 * up
        y = np.arange(H, dtype=np.float32)[:, None]     # the wall behind the white king a little darker
        g = 1 - .30 * ease(np.clip((y - 740) / 300, 0, 1)) * (1 - .6 * ease(np.clip((y - 1350) / 200, 0, 1))) * (1 - m)
        return [(l * a[j] * 1.32 * sun + s * d[j] * sky) * T * g for j in range(3)]

    # ---- one frame ---------------------------------------------------------------------------------------------------------------
    def picture(self, i, b):
        """linear planes of the scene that is on at beat b"""
        if b < P.C0:
            self.hook(i, b)
        elif b < P.C1:
            self.board(b)
        elif b < P.C2:
            self.throne(i, b)
        elif b < P.C3:
            self.board(b)
        elif b < P.C4:
            self.dark(b)
        elif b < P.C5:
            self.board(b)
        elif b < P.C6:
            return self.last(i, b)
        else:
            self.hook(0, P.B0)
        return [self.R, self.G, self.G]

    def target(self, b):
        """screen point the dive around beat b goes into / comes out of"""
        cut = min((d[0] for d in DIVES), key=lambda q: abs(q - b))
        before = b < cut
        import chess
        knight = lambda j: S.project(S.Hook.cam(j), (*S.Hook.KN, .80))
        lying = lambda: S.project(S.Last.cam(int(P.f_of(b))), (.45, -2.15, .42))
        k = int(P.f_of(b))
        return {P.C0: lambda: knight(k) if before else self.at(chess.F8, b),
                P.C1: lambda: self.at(chess.E1, b) if before else S.project(S.Throne.cam(k), (S.Throne.X, 0, 2.9)),
                P.C2: lambda: S.project(S.Throne.cam(k), (-.15, -1.6, .42)) if before else self.at(chess.E1, b),
                P.C3: lambda: self.at(chess.E6, b),
                P.C4: lambda: self.at(chess.F5 if before else chess.E6, b),
                P.C5: lambda: self.at(chess.C2, b) if before else lying(),
                P.C6: lambda: lying() if before else knight(0)}[cut]()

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
                v = clamp((e - .50) / .42) ** 1.5
                ex *= 1 + 5.0 * v if cut in BRIGHT else 1 - .96 * v
        ex *= self.light(b)
        neg = self.negative(b)
        slip = sum(a * math.exp(-(b - q) / .16) for q, a in ((P.KEY, 26), (P.TAKEN, 44), (P.BACK, 34), (P.JUMP, 40), (448, 24)) if 0 <= b - q < 2)       # the film jumps in the gate
        im = self.f.develop(pl[0], pl[1], pl[2], i, ex=ex, slip=slip)
        if neg:
            im = 255 - im
        return im

    def light(self, b):
        """exposure: base of the scene, pulse on the snare (odd beats), flashes on the big moments"""
        base = 1.12 if b < P.C0 or b >= P.C6 else 1.06 if b < P.C1 else 1.18 if b < P.C2 else 1.06 if b < P.C3 else 1.0 if b < P.C4 else 1.06 if b < P.C5 else .98
        k = .06 if b < P.C0 else .10 if P.KEY <= b < P.C3 or P.BACK <= b < P.C5 else .05
        base *= 1 + k * math.exp(-(b % 2) / .42) if b < P.C5 else 1                     # on the kick, with the pieces
        for q, a, l in ((P.KEY, .45, .40), (P.TAKEN, .70, .45), (P.BACK, .60, .40), (P.JUMP, 1.1, .30), (448, .40, .35)):
            if 0 <= b - q < 3:
                base *= 1 + a * math.exp(-(b - q) / l)
        return base

    @staticmethod
    def negative(b):
        return P.JUMP - .30 <= b < P.JUMP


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
                           "-crf", "24" if a.draft else "20", "-maxrate", "14M", "-bufsize", "42M", "-x264-params", "keyint=150:scenecut=0", "-colorspace", "bt709", "-color_primaries", "bt709",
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
