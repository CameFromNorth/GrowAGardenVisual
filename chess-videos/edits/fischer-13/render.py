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
import film as FM                                       # noqa: E402
import plan as P                                        # noqa: E402
import shots as S                                       # noqa: E402
from board import clamp, ease, in3, io, out3, out5      # noqa: E402
from draw import _bil, BLACK_INK, H, KIND, RED_INK, W, aff, ink, jit, load, on_plane, sprite, text, text_on, width  # noqa: E402

OUT = P.BUILD
PAPER = (.93, .93)
RED_LIGHT = (.74, .020)                                 # red type on black
MID = (P.C1, P.C2)                                      # the game: busy camera, wandering light
CUTS = P.cuts()


def inkof(c, dark):
    """(ink, covers) of a story line in a white or a black room"""
    return (RED_LIGHT if dark else RED_INK) if c == "r" else PAPER if dark else BLACK_INK, dark


def within(b, q):
    """q, but not beyond the cuts on both sides of b"""
    for c in CUTS:
        if b < c <= q:
            return c - 1e-4
        if q < c <= b:
            return c
    return q


# ---- dives: the camera falls into a black piece and comes out of it in the next picture ------------------------------------------------
# (step of the cut, steps before, steps after)
DIVES = [(P.C1, .55, .55), (P.C2, .75, .55), (P.C3, .55, .45), (P.C4, .32, .65)]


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
    from photo_set import cutout
    return cutout(kind, colour, yaw=0, pitch=3, lens=120, light="studio", size=1100, aspect=.86 if kind == "pawn" else .8, meta=True)


class Show:
    def __init__(self, plates="plates", alt=False):
        self.b, self.f = BD.Board(), FM.Film()
        self.R, self.G, self.X, self.Y = (np.zeros((H, W), np.float32) for _ in range(4))
        self.none = np.zeros((H, W), np.float32)
        self.plates = plates
        self.g = {}
        for k in sorted({q[:2] for q in P.GIANTS}):
            im, m = giant(*k)
            a = im[..., 3].astype(np.float32) / 255
            l = np.interp(im[..., 0], np.linspace(0, 255, 256), (np.linspace(0, 1, 256) ** 2.2)).astype(np.float32)
            self.g[k] = (np.ascontiguousarray(l * a), np.ascontiguousarray(a), m["base"][0], m["base"][1], m["unit"])
        self.alt = alt                                  # the other opening

    @staticmethod
    def ref(shot, i):
        """film frame -> frame of the picture's own clock"""
        f = lambda b: int(P.f_of(b) + .5)
        o = {"Hook": int(S.CRASH) - f(P.CRASH), "HookB": 0, "Mate": round(S.HIT - P.f_of(127)), "End": S.LAST - P.NF}[shot]
        sh = S.SHOTS[shot]
        return min(max(i + o, sh.F0), sh.F1 - 1)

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
    def base(self, b, blow=1.0):
        """the camera on the whole board; blow = how much of the landings it feels"""
        t = P.t_of(b)
        z, x, y, kick, jx, jy = 1.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for i, m in enumerate(self.b.moves):            # every landing gives the camera a small push
            d = t - self.b.t[i]
            if -.03 < d < .8:
                kind = "key" if i == P.TAKEN else "check" if m["check"] and i > P.TAKEN else "take" if m["cap"] is not None else "move"
                on = blow * (clamp((d + .03) / .03) if d < 0 else 1.0)
                k = P.PUNCH[kind] * on * math.exp(-max(0, d) / .13)
                z += k
                fx, fy = BD.sq_xy(m["b"])
                x += (fx - 540) * k * 1.6
                y += (fy - BD.Y0 - 488) * k * 1.6
                q = P.SHAKE[kind] * on * math.exp(-max(0, d) / .085)
                jx, jy = jx + .5 * q * math.sin(d * 71 + i), jy + q * math.cos(d * 58)
                kick += (-1) ** i * {"move": .0035, "take": .007, "check": .016, "key": .02}[kind] * on * math.exp(-max(0, d) / .15)
        for q0, q1, z0, z1 in [(66, 88, .985, 1.02), (88, 101, .985, 1.02), (101, 103, 1.0, 1.04), (103, 115, .985, 1.015), (115, 126.5, .985, 1.02), (129, 132.5, .985, 1.02)]:
            if q0 <= b < q1:
                z *= z0 + (z1 - z0) * (b - q0) / (q1 - q0)
        rot = .0055 * math.sin(2 * math.pi * (b - 96) / 23.0) + kick
        x += 3 * math.sin(2 * math.pi * (b - 96) / 17.0)
        dy = 0.0
        if MID[0] <= b < MID[1]:                        # every landing also moves the frame on, quickly, to a new place
            for i, t0 in enumerate(self.b.t[:P.MATE]):
                u = (t - t0 + .10) / .30
                if u > 0:
                    w = 1.0 if i >= P.TAKEN else .5
                    n, m = self.place(i), self.place(i - 1) if i else (0, 0, 0, 0)
                    e = ease(min(1.0, u)) * w
                    x += (n[0] - m[0]) * e
                    dy += (n[1] - m[1]) * e
                    z += (n[2] - m[2]) * e
                    rot += (n[3] - m[3]) * e
        # the board's centre stays put: zoom about it
        return BD.Cam(528 + x, BD.Y0 + 488 + y, z, rot, 540 + jx, BD.Y0 + 488 + dy + jy)

    @staticmethod
    def place(i):
        """where the frame rests after ply i: x, y, zoom, tilt"""
        a, c = math.sin(i * 2.4), math.cos(i * 1.7)
        return 6 * a, 9 * c, .005 * (1 + math.sin(i * 3.1)), (.0095 if i % 2 else -.0095) * (.6 + .4 * abs(a))

    def cam(self, b):
        """the base camera, or on its way to and from an event"""
        c = self.base(b)
        for b0, b1, b2, b3, keys, tilt, kind in P.EVENTS:
            if b0 <= b < b3:
                if kind[:3] == "cut":
                    e = 1.0
                elif b < b1:
                    u = (b - b0) / (b1 - b0)
                    e = u ** 2.7 if kind == "hit" else u * u * (3 - 2 * u) * .5 + u * .5 if kind[:4] == "slow" else io(u, 2.3)
                elif b < b2:
                    e = 1 + (.07 * math.exp(-(b - b1) / .20) * math.sin((b - b1) * 11) if kind[:3] == "hit" else 0)
                else:
                    e = 1 - io((b - b2) / (b3 - b2), 2.5)
                (k0, sq, z1) = keys[0]
                if len(keys) > 1:                       # the event itself travels
                    k1, s2, z2 = keys[1]
                    w = ease(clamp((b - k0) / (k1 - k0)))
                    sq, z1 = (sq[0] + (s2[0] - sq[0]) * w, sq[1] + (s2[1] - sq[1]) * w), z1 * (z2 / z1) ** w
                z1 *= 1 + .022 * max(0.0, b - b1)       # never still
                fx, fy = BD.X0 + sq[0] * BD.SQ, BD.Y0 + sq[1] * BD.SQ
                p0 = c.pt(fx, fy)
                z = c.z * (z1 / c.z) ** e
                y1 = c.pt(fx, BD.Y0)[1] + (fy - BD.Y0) * z if kind[-3:] == "top" else p0[1] + (930 - p0[1]) * e
                g = BD.Cam(fx, fy, z, c.rot + tilt * e, p0[0] + (540 - p0[0]) * e, y1)
                g.lx = (np.linalg.inv(g.mat()) @ [534, g.py, 1])[0]
                return g
        return c

    @staticmethod
    def on_top(b):
        """an event is on in which only the board moves, not the wall behind it"""
        return any(e[0] <= b < e[3] and e[6][-3:] == "top" for e in P.EVENTS)

    def back(self, b):
        def f(R, G, cam):
            if self.on_top(b) or not any(e[0] <= b < e[3] for e in P.EVENTS):
                cam = self.base(b, .3)                  # the words feel less of the blows than the board
            dark = P.room(b) == "k"
            for b0, b1, lines, come in P.CAPS:
                if b0 <= b < b1:
                    for n, (s, x, y, size, c) in enumerate(lines):
                        dx, vx = self.slide(b, b0, b1, (-1) ** n, come=come, creep=5.0)
                        col, over = inkof(c, dark)
                        text(R, G, s, *cam.pt(x + dx, y), size, col, zoom=cam.z, rot=cam.rot, vx=vx, over=over)
            for n, (b0, x, y) in enumerate(P.STRUCK):   # each word is struck on the landing; the last one is red
                if b0 <= b < P.STRUCK_END:
                    t = P.t_of(b) - P.t_of(b0)
                    k = 1 + .32 * math.exp(-t / .045)
                    size = P.STRUCK_SIZE
                    dx, vx = self.slide(b, b0 - 9, P.STRUCK_END, (-1) ** n, come=1.0, creep=0)
                    new = n == len(P.STRUCK) - 1 or b < P.STRUCK[n + 1][0]
                    col, over = inkof("r" if new else "k", dark)
                    w = width(P.STRUCK_WORD, size)
                    text(R, G, P.STRUCK_WORD, *cam.pt(x + dx - w * (k - 1) / 2, y + size * .35 * (k - 1)), size, col, zoom=cam.z * k, rot=cam.rot, vx=vx, over=over)
            if P.CARD[1] <= b < P.CAPS[1][0] + .15:
                self.later(R, G, b, cam, dark)
            if P.C3 - .1 <= b < P.C4 + .1:
                s, x, y, size = P.MATE_WORD
                col, over = inkof("r", dark)
                text(R, G, s, *cam.pt(x - 5 * (b - 130.4), y), size, col, zoom=cam.z, rot=cam.rot, over=over)
            for kind, colour, b0, b1, x, size in P.GIANTS:
                if b0 <= b < b1 + 1.9:
                    P_, A, fx, fy, U = self.g[kind, colour]
                    up = out5((b - b0) / .9)
                    v = max(0.0, (b - b1) / .8)
                    up, v = up * (1 - in3(v)), 0.0
                    rot = -1.62 * min(1, v) ** 2.2                                   # falls over the word, then sinks behind the board
                    s = size / U * cam.z
                    sx, sy = cam.pt(x + 9 * math.sin(b * .8), 1190 - 520 * up + 260 * max(0, v - .55) ** 1.6)
                    if not dark:
                        ink(R, G, self._soft((kind, colour)), aff(s, s, sx + 30, sy + 12, rot, ox=fx, oy=fy), .30, .05, .05, H, 0)
                    sprite(R, G, P_, A, aff(s, s, sx, sy, rot, ox=fx, oy=fy), 1.0, 1.05 if colour == "black" else 1.0, H)
        return f

    def later(self, R, G, b, cam, dark):
        for n, (s, x, y, size, c) in enumerate(P.LATER):
            dx, vx = self.slide(b, P.CARD[0] - 1.0, P.CAPS[1][0] + .15, (-1) ** n, come=1.0, creep=6.0, mid=116.3)
            col, over = inkof(c, dark)
            text(R, G, s, *cam.pt(x + dx, y), size, col, zoom=cam.z, rot=cam.rot, vx=vx, over=over)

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
            ends = [self.cam(within(b, b + q)) for q in (-db, db)]
            A = [q.mat() for q in ends]
            v = max(np.abs((A[1] - A[0]) @ [x, y, 1])[:2].max() for x, y in ((40, 600), (1016, 600), (40, 1590), (1016, 1590), (cam.x, cam.y)))
            if v > 2.5:                                 # draw the widest view of the shutter time and mix all its positions
                cs = [self.cam(within(b, b - db + 2 * db * (k + .5) / 64)) for k in range(64)]
                cam = min(cs, key=lambda q: q.z)
                M = np.array([cam.mat() @ np.linalg.inv(q.mat()) for q in cs])
        R, G = self.R, self.G
        self.b.draw(R, G, P.t_of(b), cam, self.back(b), dark=P.room(b) == "k")
        if M is not None:
            _planeblur(G, self.Y, M)
            _planeblur(R, self.X, M)
            if self.on_top(b):                          # the wall and its words stand still
                k = np.clip((np.arange(H, dtype=np.float32)[:, None] - 545) / 45, 0, 1)
                for q, o in ((self.X, R), (self.Y, G)):
                    q *= k
                    q += o * (1 - k)
            R[:], G[:] = self.X, self.Y
        # the light of the window wanders over wall and board
        C = np.diag([.25, .25, 1.0]) @ self.cam(b).mat() @ np.array([[2.48, 0, -1500 + 27 * (b - 70)], [0, 2.48, -640 + 9 * (b - 70)], [0, 0, 1.0]])
        w = cv2.warpAffine(self._window(), C[:2].astype(np.float32), (W // 4, H // 4), borderValue=0)
        w = np.maximum(w, cv2.warpAffine(self._window(), (C @ [[1, 0, 860], [0, 1, 40], [0, 0, 1]])[:2].astype(np.float32), (W // 4, H // 4), borderValue=0))
        d = np.zeros_like(w)
        for k in range(16):                         # dust in the light, far out of focus
            r = 2.0 + 3.0 * ((k * .618) % 1)
            x = (k * 137.5 + (9 + 7 * math.sin(k)) * b + 16 * math.sin(b * .5 + k)) % (W // 4 + 40) - 20
            y = (k * 211.3 - (7 + 5 * math.cos(k * 1.3)) * b + 12 * math.cos(b * .43 + k * 2)) % (H // 4 + 40) - 20
            cv2.circle(d, (int(x * 16), int(y * 16)), int(r * 16), 1.0, -1, cv2.LINE_AA, 4)
        g = cv2.resize(w * .23 + cv2.GaussianBlur(d, (0, 0), 2.2) * .055, (W, H), interpolation=cv2.INTER_LINEAR) + .885
        self.R *= g
        self.G *= g

        if b >= P.C3 - .1:                              # nowhere to go
            for n, q in enumerate(P.CROSSES):
                a = clamp((b - 129.42 - .08 * n) / .10)
                if a > 0:
                    self.b.cross(self.R, self.G, q, a, self.cam(b))
        self.dark(b)

    def dark(self, b):
        """the light goes out: over everything but her, in the hush; and once more for the jump of 13 moves"""
        R, G = self.R, self.G
        if P.OUT <= b < P.ON:
            e = ease(clamp((b - P.OUT) / .14))
            c = self.cam(b)
            x, y = BD.sq_xy(P.QUEEN_SQ)
            cx, cy = c.pt(x, y - .36 * BD.SQ)
            yy, xx = self.__dict__.setdefault("_grid", np.mgrid[:H, :W].astype(np.float32))
            d = np.hypot(xx - cx, (yy - cy) * .94) / (BD.SQ * c.z)
            m = .028 + 1.10 / (1 + np.exp(np.minimum(40, (d - 1.02) / .10))) + .05 * np.exp(-(d / 2.6) ** 2)
            m = 1 + (m - 1) * e
            R *= m
            G *= m
            for n, (s, X, Y, size, c) in enumerate(P.LEFT):
                a = ease(clamp((b - 101.14 - .06 * n) / .10))
                if a > 0:
                    text(R, G, s, X + 6 * (102.2 - b), Y, size, inkof(c, True)[0], a, over=True)
        elif P.CARD[0] <= b < P.CARD[1]:
            R[:], G[:] = .004, .004
            self.later(R, G, b, BD.Cam(), True)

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

    def hook(self, i, b):
        if self.alt:
            return self.hook_b(i, b)
        l, m, i = self.plate("Hook", self.ref("Hook", i))
        R, G = self.R, self.G
        R[:], G[:] = l, l
        w = S.plane(S.Hook.cam(i), S.Room.WALL)
        r = S.Hook.cam(28)
        n = int(b >= P.SAY)
        t = P.t_of(b) - n * P.t_of(P.SAY)
        for s, x, z, size, c, k in self.lay(r, S.Room.WALL, P.HOOK[n]):
            q = 1 - .10 * math.exp(-t / .05) * n        # the second line lands with the beat
            text_on(R, G, s, w, x - .026 * (t - .5), z, size * q, m, inkof(c, False)[0])

    def hook_b(self, i, b):
        l, m, i = self.plate("HookB", self.ref("HookB", i))
        R, G = self.R, self.G
        R[:], G[:] = l, l
        for s, x, y, size, c in P.HOOK_B:
            text(R, G, s, x - 5 * (P.t_of(b) - 1.3), y, size, inkof(c, True)[0], over=True)

    def mate(self, i, b):
        l, m, i = self.plate("Mate", self.ref("Mate", i))
        R, G = self.R, self.G
        R[:], G[:] = l, l
        c = S.Mate.cam(i)
        a = float(b >= 126.985)
        if a > 0:                                       # the word is struck with the rook, the king's square turns red
            x, y = S.xy(P.KING_SQ)
            n = 64
            on_plane(R, G, np.ones((n, n), np.float32), S.floor_plane(c), n, x - .5, y + .5, m, 0, 0, .94 * a, RED_INK, 1)
            k = 1 + .07 * math.exp(-max(0, b - 127) / .12)
            s, X, Y, size = P.MATE_WORD
            Rx, Gx = self.X, self.Y
            Rx[:], Gx[:] = R, G
            text(Rx, Gx, s, X - width(s, size) * (k - 1) / 2 - 5 * (b - 130.4), Y + 40 * (k - 1), size, RED_INK, a, zoom=k)
            R += (Rx - R) * (1 - m)
            G += (Gx - G) * (1 - m)

    def end(self, i, b):
        l, m, i = self.plate("End", self.ref("End", i))
        R, G = self.R, self.G
        R[:], G[:] = l, l
        w = S.plane(S.End.cam(i), S.Room.WALL)
        r = S.End.cam(S.LAST - 30)
        for s, x, z, size, c, k in self.lay(r, S.Room.WALL, P.END):
            text_on(R, G, s, w, x - .016 * (b - 133.4), z, size, m, inkof(c, False)[0])
        for s, x, z, size, c, k in self.lay(r, S.Room.WALL, P.SIGN):
            text_on(R, G, s, w, x, z, size, m, inkof(c, False)[0], wght=640, track=-.03)

    # ---- one frame ---------------------------------------------------------------------------------------------------------------
    def picture(self, i, b):
        """linear planes of the scene that is on at beat b"""
        if b < P.C1:
            self.hook(i, b)
        elif b < P.C2:
            self.board(b)
        elif b < P.C3:
            self.mate(i, b)
        elif b < P.C4:
            self.board(b)
        else:
            self.end(i, b)
        return [self.R, self.G, self.G]

    def target(self, b):
        """screen point the dive around beat b goes into / comes out of"""
        cut = min((d[0] for d in DIVES), key=lambda q: abs(q - b))
        before = b < cut
        import chess
        i = int(P.f_of(b))
        if cut == P.C1:
            if before:
                return (540, 1000) if self.alt else S.project(S.Hook.cam(self.ref("Hook", i)), (*S.Room.BOY, .55))
            return self.at(chess.D8, b)
        if cut == P.C2:
            return self.at(chess.A2, b) if before else S.project(S.Mate.cam(self.ref("Mate", i)), (-3.5, -2.5, .6))
        if cut == P.C3:
            return S.project(S.Mate.cam(self.ref("Mate", i)), (-1.5, -2.5, .6)) if before else self.at(chess.C2, b)
        return self.at(chess.C3, b) if before else S.project(S.End.cam(self.ref("End", i)), (*S.Room.BOY, .55))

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
        slip = sum(a * math.exp(-(b - q) / .14) * math.cos((b - q) * 30) for q, a in ((P.CRASH, 26), (89, 22), (103, 44), (114, 24), (127, 48)) if 0 <= b - q < 1.5)       # the picture jumps with the blow
        im = self.f.develop(pl[0], pl[1], pl[2], i, ex=ex, slip=slip, amp=1.8, dirt=not (P.OUT < b < P.ON or P.CARD[0] <= b < P.CARD[1]))
        return im

    def light(self, b):
        """exposure: a pulse once the band plays, flashes on the big moments"""
        if self.alt and b < P.C1:
            return 1.25
        base = 1.12
        if P.OUT <= b < P.ON or P.CARD[0] <= b < P.CARD[1]:
            return base
        if P.C1 <= b < P.C4:                            # a push of light on every beat, more on the second
            d = (P.t_of(b) + P.SONG_IN - P.HIT) / P.BEAT
            base *= 1 + .045 * math.exp(-(d % 1) / .25) + .045 * math.exp(-((d - 1) % 2) / .3)
        for q, a, l in ((103, .70, .40), (127, .55, .35), (P.CARD[1], .35, .25), (89, .30, .30)):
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
    ap.add_argument("--alt", action="store_true")
    a = ap.parse_args()
    (OUT / "stills").mkdir(parents=True, exist_ok=True)
    kw = dict(plates=a.plates, alt=a.alt)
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
