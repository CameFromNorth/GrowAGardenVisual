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
DIVES = P.DIVES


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
    def __init__(self, plates="plates"):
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
                kind = P.STRONG.get(m["ply"]) or ("take" if m["cap"] is not None or m["check"] else "move")
                on = blow * (clamp((d + .03) / .03) if d < 0 else 1.0)
                k = P.PUNCH[kind] * on * math.exp(-max(0, d) / .13)
                z += k
                fx, fy = BD.sq_xy(m["b"])
                x += (fx - 540) * k * 1.6
                y += (fy - BD.Y0 - 488) * k * 1.6
                q = P.SHAKE[kind] * on * math.exp(-max(0, d) / .085)
                jx, jy = jx + .5 * q * math.sin(d * 71 + i), jy + q * math.cos(d * 58)
                kick += (-1) ** i * {"move": .0035, "take": .007, "check": .016, "key": .02}[kind] * on * math.exp(-max(0, d) / .15)
        z *= .999 + .015 * math.sin(2 * math.pi * b / 27)
        rot = .0055 * math.sin(2 * math.pi * b / 37) + kick
        x += 3 * math.sin(2 * math.pi * b / 29)
        dy = 0.0
        if b < P.LAND[50] - 1:                          # every landing also moves the frame on, quickly, to a new place
            for i, t0 in enumerate(self.b.t[:P.MATE]):
                u = (t - t0 + .10) / .30
                if u > 0:
                    w = .8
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
            for n, (s, b0, x, y, size) in enumerate(P.STRUCK):                                 # each word is struck on the landing; the last one is red
                if b0 <= b < P.STRUCK_END:
                    t = P.t_of(b) - P.t_of(b0)
                    k = 1 + .22 * math.exp(-t / .045)
                    dx, vx = self.slide(b, b0 - 9, P.STRUCK_END, (-1) ** n, come=1.0, creep=0)
                    new = n == len(P.STRUCK) - 1 or b < P.STRUCK[n + 1][1]
                    col, over = inkof("r" if new else "k", dark)
                    text(R, G, s, *cam.pt(x + dx - width(s, size) * (k - 1) / 2, y + size * .35 * (k - 1)), size, col, zoom=cam.z * k, rot=cam.rot, vx=vx, over=over)
            if b >= P.SCENES[5][0] - .1:
                s, x, y, size = P.MATE_WORD
                col, over = inkof("r", dark)
                text(R, G, s, *cam.pt(x - 2 * (b - 48), y), size, col, zoom=cam.z, rot=cam.rot, over=over)
                s, x, y, size = P.SIGN
                text(R, G, s, *cam.pt(x, y), size, inkof("k", dark)[0], zoom=cam.z, rot=cam.rot, wght=640, track=-.03, over=over)
            self.tag(R, G, b, dark)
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

    def tag(self, R, G, b, dark):
        """the label on everything that did not happen"""
        s, b0, b1, x, y, size = P.TAG
        if b0 <= b < b1:
            col, over = inkof("k", dark)
            text(R, G, s, x, y, size, col, clamp((b - b0) / .5), wght=640, track=-.03, over=over)

    def _figure(self, kind):
        """silhouette of a standing piece: mask, foot x, foot y, px per unit, at a quarter of the size"""
        A, fx, fy, U = self.b.pc.s["r", kind][2][1:]
        return A, fx, fy, U

    def glow(self, b):
        """light of the door ajar on the black wall, and the shadows of the two who look on"""
        w, h = W // 4, H // 4
        k = 1 + .03 * math.sin(b * .21)
        a = np.zeros((h, w), np.float32)
        x = 4 * math.sin(b * .13)
        cv2.fillPoly(a, [np.int32(np.array([(118 * k + x, -10), (262 + x, -10), (236 + x, h + 10), (20 * k + x, h + 10)]) * 16)], 1.0, cv2.LINE_AA, 4)
        a = cv2.GaussianBlur(a, (0, 0), 5.0)
        e = ease(clamp((b - P.LOOKERS) / 1.6))
        if e > 0:
            sh = np.zeros((h, w), np.float32)
            for kind, X, U, n in (("king", 142, 74, 0), ("bishop", 214, 80, 2)):
                A, fx, fy, u = self._figure(kind)
                M = aff(U / u, U / u, X + x + 70 * (1 - e) * (1 if n else -1) + 1.6 * math.sin(b * .37 + n), 176, .02 * math.sin(b * .29 + n), ox=fx, oy=fy)
                sh = np.maximum(sh, cv2.warpAffine(A, M.astype(np.float32), (w, h), flags=cv2.INTER_AREA))
            a = a * (1 - .93 * e * cv2.GaussianBlur(sh, (0, 0), 1.7))
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        return cv2.resize(a * (.135 - .075 * y), (W, H), interpolation=cv2.INTER_LINEAR)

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
        if b < P.SCENES[4][0]:
            db = .32 / P.FPS / P.T                      # half the shutter
            ends = [self.cam(within(b, b + q)) for q in (-db, db)]
            A = [q.mat() for q in ends]
            v = max(np.abs((A[1] - A[0]) @ [x, y, 1])[:2].max() for x, y in ((40, 600), (1016, 600), (40, 1590), (1016, 1590), (cam.x, cam.y)))
            if v > 2.5:                                 # draw the widest view of the shutter time and mix all its positions
                cs = [self.cam(within(b, b - db + 2 * db * (k + .5) / 64)) for k in range(64)]
                cam = min(cs, key=lambda q: q.z)
                M = np.array([cam.mat() @ np.linalg.inv(q.mat()) for q in cs])
        R, G = self.R, self.G
        dark = P.room(b) == "k"
        self.b.draw(R, G, P.t_of(b), cam, self.back(b), dark=dark, glow=self.glow(b) if dark else None)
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
        C = np.diag([.25, .25, 1.0]) @ self.cam(b).mat() @ np.array([[2.48, 0, -1500 + 11 * b], [0, 2.48, -640 + 5 * b], [0, 0, 1.0]])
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

        if b >= P.MARKS:                                # nowhere to go
            for n, q in enumerate(P.CROSSES):
                a = clamp((b - P.MARKS - P.STEP * n) / .15)
                if a > 0:
                    self.b.cross(self.R, self.G, q, a, self.cam(b))
        self.dark(b)

    def dark(self, b):
        """the light goes out over everything but her, in the hush"""
        R, G = self.R, self.G
        if P.OUT <= b < P.ON:
            e = ease(clamp((b - P.OUT) / .3))
            c = self.cam(b)
            x, y = BD.sq_xy(P.SPOT_SQ)
            cx, cy = c.pt(x, y - .36 * BD.SQ)
            yy, xx = self.__dict__.setdefault("_grid", np.mgrid[:H, :W].astype(np.float32))
            d = np.hypot(xx - cx, (yy - cy) * .94) / (BD.SQ * c.z)
            m = .028 + 1.10 / (1 + np.exp(np.minimum(40, (d - 1.02) / .10))) + .05 * np.exp(-(d / 2.6) ** 2)
            m = 1 + (m - 1) * e
            R *= m
            G *= m
            for n, (s, X, Y, size, c) in enumerate(P.SPOT):
                a = ease(clamp((b - P.OUT - .1 - .15 * n) / .25))
                if a > 0:
                    text(R, G, s, X - 4 * (b + 2), Y, size, inkof(c, True)[0], a, over=True)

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

    def wall(self, shot, i, plane, lines, t, ref):
        """a 3D picture with its words on the wall behind the pieces"""
        l, m, i = self.plate(shot, i)
        R, G = self.R, self.G
        R[:], G[:] = l, l
        c = getattr(S, shot)
        for s, x, z, size, col, k in self.lay(c.cam(ref), plane, lines):
            w = S.plane(c.cam(i), plane)
            if hasattr(c, "DOOR") and col == "k":       # white on the wall, black where the line crosses the open door
                (x0, x1, h), v = c.DOOR, S.plane(c.cam(i), S.Dark.WALL)
                p = [v @ [X, Z, 1] for X, Z in ((x0, 0), (x0, h), (x1, h), (x1, 0))]
                door = np.zeros((H, W), np.uint8)
                cv2.fillPoly(door, [np.int32([[q[0] / q[2] * 16, q[1] / q[2] * 16] for q in p])], 255, cv2.LINE_AA, 4)
                door = door.astype(np.float32) / 255
                text_on(R, G, s, w, x - .026 * (t - 1), z, size, np.maximum(m, 1 - door), BLACK_INK, over=1)
                text_on(R, G, s, w, x - .026 * (t - 1), z, size, np.maximum(m, door), PAPER, over=1)
            else:
                text_on(R, G, s, w, x - .026 * (t - 1), z, size, m, inkof(col, True)[0], over=1)

    def hook(self, i, b):
        n = int(b >= P.SAY)
        self.wall("Hook", i, S.Dark.WALL - .02, P.HOOK[n], P.t_of(b) - n * P.t_of(P.SAY), int(P.f_of(P.SAY)))

    def next(self, i, b):
        self.wall("Next", i, S.Next.WALL - .02, P.NEXT, P.t_of(b) - P.t_of(8), int(P.f_of(11)))

    def mate(self, i, b):
        l, m, i = self.plate("Mate", i)
        R, G = self.R, self.G
        R[:], G[:] = l, l
        c = S.Mate.cam(i)
        t = b - P.LAND[50]
        if t >= -.02:                                   # the word is struck with the queen, the king's square turns red
            x, y = S.xy(P.KING_SQ)
            n = 64
            on_plane(R, G, np.ones((n, n), np.float32), S.floor_plane(c), n, x - .5, y + .5, m, 0, 0, .94, RED_INK, 1)
            k = 1 + .07 * math.exp(-max(0, t) / .20)
            s, X, Y, size = P.MATE_WORD
            Rx, Gx = self.X, self.Y
            Rx[:], Gx[:] = R, G
            text(Rx, Gx, s, X - width(s, size) * (k - 1) / 2 - 2 * (b - 48), Y + 40 * (k - 1), size, RED_LIGHT, 1.0, zoom=k, over=True)
            R += (Rx - R) * (1 - m)
            G += (Gx - G) * (1 - m)
        self.tag(R, G, b, True)

    # ---- one frame ---------------------------------------------------------------------------------------------------------------
    def picture(self, i, b):
        """linear planes of the scene that is on at beat b"""
        getattr(self, P.scene(b))(i, b) if P.scene(b) != "board" else self.board(b)
        return [self.R, self.G, self.G]

    def target(self, b):
        """screen point the dive around beat b goes into / comes out of"""
        cut = min((d[0] for d in DIVES), key=lambda q: abs(q - b))
        before = b < cut
        import chess
        i = int(P.f_of(b))
        k = [d[0] for d in DIVES].index(cut)
        if k == 0:
            return S.project(S.Hook.cam(i), (S.Dark.DOOR[0] - .5, S.Dark.WALL, 1.2)) if before else self.at(chess.D8, b)
        if k == 1:
            return self.at(chess.H3, b) if before else S.project(S.Mate.cam(i), (*S.xy(S.FROM), .8))
        if k == 2:
            return S.project(S.Mate.cam(i), (*S.xy(S.TO), .8)) if before else self.at(chess.G2, b)
        return self.at(chess.G1, b)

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
        slip = sum(a * math.exp(-(b - q) / .22) * math.cos((b - q) * 19) for q, a in P.SLIP if 0 <= b - q < 2.5)       # the picture jumps with the blow
        im = self.f.develop(pl[0], pl[1], pl[2], i, ex=ex, slip=slip, amp=1.8, dirt=not P.OUT < b < P.ON)
        return im

    def light(self, b):
        """exposure: a pulse once the band plays, flashes on the big moments"""
        base = 1.30 if P.scene(b) == "hook" else 1.15
        if P.OUT <= b < P.ON:
            return base
        base *= 1 + .045 * math.exp(-(b % 1) / .6) + .045 * math.exp(-((b - 1) % 2) / .75)                          # with the drums
        for q, a, l in P.FLASH:
            if 0 <= b - q < 5:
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
                           "-crf", "24" if a.draft else "21", "-maxrate", "11M", "-bufsize", "22M", "-x264-params", "keyint=150:scenecut=0", "-colorspace", "bt709", "-color_primaries", "bt709",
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
