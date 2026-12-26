"""The edit: scenes, type, dives.   render.py --beats 0,12.6,..   |  --draft  |  (full)   [--workers N] [--range f0,f1]"""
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

# ---- type behind the board: (first step, last step, [(words, x, baseline, size, ink, side it comes from)], steps to slide in, stays put) ----
K = BLACK_INK
CAPS = [
    (9.0, 15.4, [("two years", 42, 300, 232, K, 1), ("earlier,", 44, 480, 216, K, -1), ("new york, 1857", 46, 572, 80, K, 1)], 1.25, False),
    (22.9, 28.7, [("too young.", 42, 356, 212, K, 1), ("so he played.", 42, 586, 178, K, -1)], 1.25, False),
    (28.6, 33.4, [("it was", 42, 350, 270, K, 1), ("the final.", 42, 586, 262, K, -1)], 1.25, False),
    (35.2, 41.3, [("in walked", 42, 372, 186, K, 1), ("his queen.", 42, 586, 178, K, -1)], 1.1, False),
    (41.2, 48.7, [("white looked", 42, 372, 180, K, 1), ("the other way.", 42, 586, 162, K, -1)], 1.25, False),
    (48.6, 55.35, [("white wanted", 42, 382, 168, K, 1), ("to trade queens.", 42, 586, 143, K, -1)], 1.1, False),
    (64.9, 71.3, [("the white king", 42, 380, 164, K, 1), ("lost his wall.", 42, 586, 192, K, -1)], 1.1, False),
    (73.4, 79.3, [("the door", 42, 356, 268, K, 1), ("was open.", 42, 586, 220, K, -1)], 1.1, False),
    (81.5, 87.3, [("the king ran", 42, 366, 164, K, 1), ("in circles.", 42, 586, 196, K, -1)], 1.1, False),
    (89.5, 95.35, [("mate", 54, 350, 330, RED_INK, 1), ("was next.", 42, 586, 236, K, -1)], .9, False),
    (97.3, 102.2, [("white’s queen", 42, 380, 160, K, 1), ("for a bishop.", 42, 586, 188, K, -1)], .9, False),
]
# giants behind the board: (kind, colour, rises from step, sinks from step, x, px per unit)
GIANTS = [("queen", "b", 34.9, 39.9, 872, 288), ("king", "w", 80.6, 85.9, 926, 296)]

# ---- camera events on the board: they arrive with a landing, hold, and pull back to the whole board -------------------------------------
# (start, arrival, leave, back, [(step, (file, rank) from Black's left, zoom)], tilt, a hit stops dead / a glide eases in)
EVENTS = [
    (33.1, 34.0, 34.5, 35.5, [(33.1, (4.5, 2.6), 2.15)], .022, "glide"),                      # 12...Qd3
    (55.1, 56.0, 58.0, 59.0, [(55.1, (2.9, 2.45), 2.15)], -.034, "hit"),                      # 17...Qxf3: the chorus
    (71.2, 72.0, 72.4, 73.6, [(71.2, (1.4, 2.4), 2.05)], .026, "glide"),                      # 19...Bh3
    (79.2, 80.0, 80.4, 81.6, [(79.2, (2.0, 1.9), 2.10)], -.030, "hit"),                       # 21...Bxf3+
    (87.2, 88.0, 88.4, 89.6, [(87.2, (1.0, 1.9), 2.05)], .030, "hit"),                        # 23...Bh3+
    (95.2, 96.0, 96.4, 97.5, [(95.2, (1.9, 1.3), 2.30)], -.034, "hit"),                       # 25...Bxf1
]

# ---- dives: the camera falls into a black piece and comes out of it in the next picture ------------------------------------------------
# (step of the cut, steps before, steps after)
DIVES = [(P.C1, .95, .95), (P.C2, .85, 1.15), (P.C3, .85, .95), (P.C4, .80, 1.35), (P.C5, .85, .95), (P.C6, .85, 1.1), (P.C7, .85, 1.6), (P.C8, .95, .9)]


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


class Show:
    def __init__(self, plates="plates"):
        self.b, self.f = BD.Board(), FM.Film()
        self.R, self.G, self.X, self.Y = (np.zeros((H, W), np.float32) for _ in range(4))
        self.plates = plates
        self.g = {k: self.b.pc.s[k[1], k[0]][0] for k in (("queen", "b"), ("king", "w"))}      # the board sprites at full size

    # ---- helpers ----------------------------------------------------------------------------------------------------------
    def _load(self, shot, i, tag):
        """one rendered picture: light and matte"""
        c = self.__dict__.setdefault("_cache", {})
        if (shot, i, tag) not in c:
            d = (P.QFK / "plates" if shot == "Queen" else OUT / self.plates) / shot
            l = load(d / f"{i:05d}{tag}.png")
            m = d / f"{i:05d}_m.png"
            m = cv2.imread(str(m), -1).astype(np.float32) / 255 if m.exists() and not tag else None
            if l.shape[0] != H:
                l = cv2.resize(l, (W, H), interpolation=cv2.INTER_CUBIC)
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR) if m is not None else None
            if shot == "Queen":                         # that picture is used mirrored
                l, m = np.ascontiguousarray(l[:, ::-1]), np.ascontiguousarray(m[:, ::-1])
            while len(c) > 5:
                c.pop(next(iter(c)))
            c[shot, i, tag] = l, m
        return c[shot, i, tag]

    def plate(self, shot, i, tag=""):
        """picture at frame i; between two rendered pictures both are moved along the optical flow and mixed"""
        if shot not in self.__dict__.setdefault("_have", {}):
            self._have[shot] = sorted(int(x.name[:5]) for x in ((P.QFK / "plates" if shot == "Queen" else OUT / self.plates) / shot).glob("?????.png"))
        q = self._have[shot]
        a, b = max([v for v in q if v <= i], default=q[0]), min([v for v in q if v >= i], default=q[-1])
        if a == b or b - a > 8:
            return *self._load(shot, a if i - a <= b - i else b, tag), i
        (la, ma), (lb, mb) = self._load(shot, a, tag), self._load(shot, b, tag)
        if shot == "Office":                            # flat wall, flat floor and one upright piece: moved exactly, plane by plane
            return self._planes(((la, ma, a), (lb, mb, b)), i)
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

    def _planes(self, src, i):
        """the lawyer's door at frame i from the rendered frames before and after it"""
        y, x = self.__dict__.setdefault("_grid", np.mgrid[:H, :W].astype(np.float32))
        X = np.stack([x + .5, y + .5, np.ones_like(x)], -1)
        c1 = S.Office.cam(i)

        def floor(c):                                   # homography: (x, y) on z = 0 -> screen px
            o, r, u, f, k = S.frame(c)
            v = [(e @ r * k + e @ f * W / 2, -(e @ u) * k + e @ f * H / 2, e @ f) for e in (np.array([1., 0, 0]), np.array([0, 1., 0]), -o)]
            return np.array(v).T

        def go(P1, P0):
            q = X @ (P0 @ np.linalg.inv(P1)).T.astype(np.float32)
            return q[..., 0] / q[..., 2] - .5, q[..., 1] / q[..., 2] - .5
        h = X @ np.linalg.inv(S.plane(c1, -.08))[1:].T.astype(np.float32)
        low = h[..., 0] / h[..., 1] < 0                 # below the foot of the wall
        look = lambda P_, q: cv2.remap(P_, q[0], q[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        bg, wt, fg, al = (np.zeros((H, W), np.float32) for _ in range(4))
        for (l, m, j), w in zip(src, (1 - (i - src[0][2]) / (src[1][2] - src[0][2]), (i - src[0][2]) / (src[1][2] - src[0][2]))):
            c0 = S.Office.cam(j)
            q, p = go(S.plane(c1, -.08), S.plane(c0, -.08)), go(floor(c1), floor(c0))
            q = [np.where(low, v, u) for u, v in zip(q, p)]
            fat = cv2.dilate(m, np.ones((5, 5), np.uint8))
            k = w * np.clip(1 - look(fat, q), 1e-4, 1)
            bg += k * look(l, q)
            wt += k
            q = go(S.plane(c1, S.Office.KY), S.plane(c0, S.Office.KY))
            fg += w * look(l * m, q)
            al += w * look(m, q)
        return bg / wt * (1 - al) + fg, al, i

    @staticmethod
    def slide(b, b0, b1, side, far=1250.0, creep=11.0, mid=None, come=1.25):
        """x offset of a line of type and its speed in px per frame: thrown in, creeping, thrown out"""
        mid = (b0 + b1) / 2 if mid is None else mid

        def x(q):
            u, v = (q - b0) / come, (q - (b1 - .85)) / .85
            return side * (far * (1 - out5(u)) - creep * (q - mid) - (far * 1.05 * clamp(v) ** 3 if v > 0 else 0))
        return x(b), (x(b + .06) - x(b - .06)) / .12 / P.T / P.FPS

    # ---- the board -----------------------------------------------------------------------------------------------------------
    HARD = {P.KEYI: .075, P.ply(36): .028, P.ply(42): .045, P.ply(46): .040, P.ply(48): .030, P.ply(50): .060}

    def base(self, b):
        t = P.t_of(b)
        z, x, y, kick = 1.0, 0.0, 0.0, 0.0
        q0, q1 = next((q for q in P.BOARDS if q[0] - .5 <= b < q[1] + .5), (b, b + 1))
        dy, rot, f = 0.0, 0.0, ease(clamp((b - q0) / 1.5))
        k_ = 1 - ease(clamp((b - 53.4) / 1.4)) if b < P.C4 else 1.0         # quiet before the queen's move
        for i, (m, t0) in enumerate(zip(self.b.moves, self.b.t)):           # every landing gives the camera a small push
            if not q0 <= m["land"] <= q1:
                continue
            d = t - t0
            if -.05 < d < .9:
                a = self.HARD.get(i, max(.018 if m["cap"] is not None else .008, .015 if i > P.KEYI else 0))
                k = a * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .13))
                z += k
                fx, fy = BD.sq_xy(m["b"])
                x += (fx - 540) * k * 1.6
                y += (fy - BD.Y0 - 488) * k * 1.6
                if m["check"]:                          # a check also tilts it, left and right in turn
                    kick += (1 if i % 4 < 2 else -1) * .0135 * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .15))
            u = (d + .10) / .30                         # and moves the frame on, quickly, to a new place
            if u > 0 and i != P.KEYI:
                first = i == 0 or self.b.moves[i - 1]["land"] < q0
                n, m0 = self.place(i), (0, 0, 0, 0) if first else self.place(i - 1)
                e = ease(min(1.0, u)) * (1.0 if i > P.KEYI else .6) * f * k_
                x += (n[0] - m0[0]) * e
                dy += (n[1] - m0[1]) * e
                z += (n[2] - m0[2]) * e
                rot += (n[3] - m0[3]) * e
        z *= 1 + .042 * (b - q0) / (q1 - q0)
        rot += .0055 * math.sin(2 * math.pi * b / 23.0) + kick
        x += 7 * math.sin(2 * math.pi * b / 17.0)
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
                y1 = p0[1] + (930 - p0[1]) * e
                g = BD.Cam(fx, fy, z, c.rot + tilt * e, p0[0] + (540 - p0[0]) * e, y1)
                g.lx = (np.linalg.inv(g.mat()) @ [534, g.py, 1])[0]
                return g
        return c

    def back(self, b):
        def f(R, G, cam):
            for b0, b1, lines, come, _ in CAPS:
                if b0 <= b < b1:
                    for s, x, y, size, col, side in lines:
                        dx, vx = self.slide(b, b0, b1, side, come=come)
                        text(R, G, s, *cam.pt(x + dx, y), size, col, zoom=cam.z, rot=cam.rot, vx=vx)
            for kind, colour, b0, b1, x, size in GIANTS:
                if b0 <= b < b1 + 1.1:
                    P_, A, fx, fy, U = self.g[kind, colour]
                    up = out3((b - b0) / 1.4) * (1 - in3((b - b1) / 1.0))
                    s = size / U * cam.z
                    sx, sy = cam.pt(x + 9 * math.sin(b * .8), 1210 - 560 * up)
                    ink(R, G, self._soft(kind, colour), aff(s, s, sx + 30, sy + 12, cam.rot, ox=fx, oy=fy), .30, .05, .05, H, 0)
                    sprite(R, G, P_, A, aff(s, s, sx, sy, cam.rot, ox=fx, oy=fy), 1.0, 1.05, H)
        return f

    @lru_cache(None)
    def _soft(self, kind, colour):
        return cv2.GaussianBlur(self.g[kind, colour][1], (0, 0), 22)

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
        q0, q1 = next(q for q in P.BOARDS if q[0] <= b < q[1])
        db = .32 / P.FPS / P.T                          # half the shutter
        lim = lambda q: max(q0, min(q1 - 1e-3, q))
        A = [self.cam(lim(b + q)).mat() for q in (-db, db)]
        v = max(np.abs((A[1] - A[0]) @ [x, y, 1])[:2].max() for x, y in ((40, 600), (1016, 600), (40, 1590), (1016, 1590), (cam.x, cam.y)))
        if v > 2.5:                                     # draw the widest view of the shutter time and mix all its positions
            cs = [self.cam(lim(b - db + 2 * db * (k + .5) / 64)) for k in range(64)]
            cam = min(cs, key=lambda q: q.z)
            M = np.array([cam.mat() @ np.linalg.inv(q.mat()) for q in cs])
        R, G = self.R, self.G
        self.b.draw(R, G, P.t_of(b), cam, self.back(b))
        if M is not None:
            _planeblur(G, self.Y, M)
            _planeblur(R, self.X, M)
            R[:], G[:] = self.X, self.Y
        # the light of the window wanders over wall and board
        C = np.diag([.25, .25, 1.0]) @ self.cam(b).mat() @ np.array([[2.48, 0, -1500 + 34 * (b % 60)], [0, 2.48, -640 + 12 * (b % 60)], [0, 0, 1.0]])
        w = cv2.warpAffine(self._window(), C[:2].astype(np.float32), (W // 4, H // 4), borderValue=0)
        w = np.maximum(w, cv2.warpAffine(self._window(), (C @ [[1, 0, 860], [0, 1, 40], [0, 0, 1]])[:2].astype(np.float32), (W // 4, H // 4), borderValue=0))
        d = np.zeros_like(w)
        for k in range(16):                             # dust in the light, far out of focus
            r = 2.0 + 3.0 * ((k * .618) % 1)
            x = (k * 137.5 + (9 + 7 * math.sin(k)) * b + 16 * math.sin(b * .5 + k)) % (W // 4 + 40) - 20
            y = (k * 211.3 - (7 + 5 * math.cos(k * 1.3)) * b + 12 * math.cos(b * .43 + k * 2)) % (H // 4 + 40) - 20
            cv2.circle(d, (int(x * 16), int(y * 16)), int(r * 16), 1.0, -1, cv2.LINE_AA, 4)
        g = cv2.resize(w * .23 + cv2.GaussianBlur(d, (0, 0), 2.2) * .055, (W, H), interpolation=cv2.INTER_LINEAR) + .885
        self.R *= g
        self.G *= g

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
        l, m, i = self.plate("Hook", i)
        R, G = self.R, self.G
        R[:], G[:] = l, l
        W0, ref = S.plane(S.Hook.cam(i), 0.0), S.Hook.cam(30)
        for n, (s, x, z, size, col, k) in enumerate(self.lay(ref, 0.0, [("the best", 40, 414, 286, BLACK_INK), ("in the world", 42, 692, 202, BLACK_INK), ("quit", 42, 988, 240, RED_INK),
                                                                       ("at 22.", 42 + width("quit at 22.", 240) - width("at 22.", 240), 988, 240, BLACK_INK)])):
            text_on(R, G, s, W0, x + (.012, -.012, .012, .012)[n] * (b - 3.5), z, size, m, col)
        a = out5((b - 3.0) / 1.4)
        if a > 0:
            for s, x, z, size, col, k in self.lay(ref, 0.0, [("paul morphy, 1859", 1000 - width("paul morphy, 1859", 62, track=-.045), 1104, 62, BLACK_INK)]):
                text_on(R, G, s, W0, x + (1 - a) * 1.4 - .013 * (b - 6), z, size, m, col, vx=(1 - a) ** 1.2 * .10, track=-.045)

    def office(self, i, b):
        l, m, i = self.plate("Office", i)
        R, G = self.R, self.G
        R[:], G[:] = l, l
        on_plane(R, G, np.ones((20, 198), np.float32), S.plane(S.Office.cam(i), -.055), 100, -.985, .305, m, 0, 0, 1.0, (.16, .16), 1)      # kick plate of the door
        W0 = S.plane(S.Office.cam(i), 0.0)
        for (s, x, z, size, col, k), b0, side in zip(self.lay(S.Office.cam(P.f_of(19.4) + .6 * (i - P.f_of(19.4))), 0.0, [("he was 20.", 56, 206, 190, BLACK_INK), ("he wanted to be", 56, 350, 144, BLACK_INK), ("a lawyer.", 56, 504, 190, BLACK_INK)]),
                                                     (15.0, 16.9, 17.7), (1, -1, 1)):
            if b >= b0:
                a, vx = self.slide(b, b0, 199, side, mid=19.4)
                text_on(R, G, s, W0, x + a / k, z, size, m, col, vx=vx / k)

    def queen(self, b):
        """her portrait, and later the fall of the white king: the pictures of edits/queen-for-king, mirrored"""
        fall = b > 90
        l, m, i = self.plate("Queen", S.Queen.index(b))
        R, G = self.R, self.G
        R[:], G[:] = l, l
        w = S.plane(S.Queen.cam(i), S.Queen.WALL)
        if fall:                                        # a darker lower half, so that the white king stands out
            y = np.arange(H, dtype=np.float32)[:, None]
            g = 1 - (.46 * ease(np.clip((y - 560) / 620, 0, 1)) - .10 * ease(np.clip((y - 1350) / 500, 0, 1)))
            R *= g + (1 - g) * m
            G[:] = R
            ref, items = S.Queen.index(105.2), [("two moves later,", 100, 226, 92, BLACK_INK), ("white", 96, 452, 262, BLACK_INK), ("resigned.", 100, 674, 214, BLACK_INK)]
            starts, b0_, b1 = (101.9, 102.1, 102.4), 102, 199
        else:
            ref, items = S.Queen.index(61) + .7 * (i - S.Queen.index(61)), [("his queen", 54, 470, 216, RED_INK), ("for a bishop.", 44, 690, 180, BLACK_INK)]
            starts, b0_, b1 = (57.3, 58.0), 57.3, 199
        for n, ((s, x, z, size, col, k), b0) in enumerate(zip(self.lay(S.Queen.cam(ref), S.Queen.WALL, items), starts)):
            if b >= b0:
                a, vx = self.slide(b, b0, b1, (-1) ** n, mid=105.2 if fall else 61, come=1.1)
                text_on(R, G, s, w, x + a / k, z, size, m, col, vx=vx / k)

    def last(self, i, b):
        l, m, i = self.plate("Last", i)
        s, _, _ = self.plate("Last", i, "s")
        c = S.Last.cam(i)
        w = S.plane(c, S.Last.WALL)
        T, U = np.ones((H, W), np.float32), np.ones((H, W), np.float32)
        r0 = S.Last.cam(int(P.f_of(115)))
        q = [("he opened", 70, 262, 190, 107.1, 111.3), ("a law office.", 70, 448, 184, 107.5, 111.3),
             ("they only saw", 70, 236, 160, 111.5, 999), ("the chess player.", 70, 390, 132, 112.0, 999), ("“the pride and sorrow of chess”", 74, 486, 62, 113.2, 999)]
        for n, (t, x, z, size, col, k) in enumerate(self.lay(r0, S.Last.WALL, [(*v[:4], (.05, .05)) for v in q])):
            a = clamp((b - q[n][4]) / 1.0)
            o = 1 - ease(clamp((b - q[n][5]) / .7))
            if a > 0 and o > 0:
                text_on(T, U, t, w, x + .05 * (1 - out3(a)), z, size, m, col, alpha=ease(a) * o, track=-.045 if q[n][3] < 100 else -.058)
        for t, x, y, size, b0 in (("CamefromXegave", 62, 1800, 34, 112.0), ("paulsen – morphy, 1857", 62, 1846, 34, 112.0)):
            a = clamp((b - b0) / 1.6)
            if a > 0:
                text(T, U, t, x, y, size, (.10, .10), alpha=ease(a) * .92, wght=640, track=-.03)
        warm = ease(clamp((b - 107.2) / 3.4))           # the only colour in the film comes up slowly
        warm *= 1 - ease(clamp((b - 117.9) / 1.0))
        k0, s0 = np.array([.98, .98, .98]), np.array([.86, .86, .86])
        k1, s1 = np.array([1.38, .80, .37]), np.array([.80, .74, .80])
        a, d = k0 + (k1 - k0) * warm, s0 + (s1 - s0) * warm
        sun = .05 + .95 * ease(clamp((b - 107.0) / 2.2))                             # the evening sun comes through the window
        sky = 1.45 - .50 * ease(clamp((b - 107.0) / 2.2))
        pl = [(l * a[j] * 1.32 * sun + s * d[j] * sky) * T for j in range(3)]
        soft = 6.0 * (1 - ease(clamp((b - 107.0) / 1.4)))                                  # the lens finds its focus
        return [cv2.GaussianBlur(q, (0, 0), soft) for q in pl] if soft > .4 else pl

    # ---- one frame ---------------------------------------------------------------------------------------------------------------
    def picture(self, i, b):
        """linear planes of the scene that is on at beat b"""
        if b < P.C1:
            self.hook(i, b)
        elif b < P.C2 or P.C3 <= b < P.C4 or P.C5 <= b < P.C6:
            self.board(b)
        elif b < P.C3:
            self.office(i, b)
        elif b < P.C7:
            self.queen(b)
        elif b < P.C8:
            return self.last(i, b)
        else:
            self.hook(0, 0.0)
        return [self.R, self.G, self.G]

    def target(self, b):
        """screen point the dive around step b goes into / comes out of: always a black piece"""
        import chess
        cut = min((d[0] for d in DIVES), key=lambda q: abs(q - b))
        i = int(P.f_of(b))
        hook = lambda j: S.project(S.Hook.cam(j), (S.Hook.AT[0] - .55, S.Hook.AT[1] - .15, .42))
        queen = lambda z: S.project(S.Queen.cam(S.Queen.index(b)), (0, 0, z))
        office = lambda: S.project(S.Office.cam(i), (S.Office.KX, S.Office.KY, .62))
        last = lambda: S.project(S.Last.cam(i), (.02, 0, S.Last.TOP + .55))
        a, z = {P.C1: (lambda: hook(i), lambda: self.at(chess.G8, b)), P.C2: (lambda: self.at(chess.G8, b), office), P.C3: (office, lambda: self.at(chess.G8, b)),
                P.C4: (lambda: self.at(chess.F3, b), lambda: queen(1.25)), P.C5: (lambda: queen(1.0), lambda: self.at(chess.G8, b)),
                P.C6: (lambda: self.at(chess.E2, b), lambda: queen(.8)), P.C7: (lambda: queen(.7), last), P.C8: (last, lambda: hook(0))}[cut]
        return (a if b < cut else z)()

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
        slip = sum(a * math.exp(-(b - q) / .16) for q, a in ((P.C1, 34), (P.KEY, 46), (80, 22), (96, 30)) if 0 <= b - q < 2)       # the film jumps in the gate
        im = self.f.develop(pl[0], pl[1], pl[2], i, ex=ex, slip=slip)
        return im

    def light(self, b):
        """exposure: base of the scene, pulse on the beat, flashes on the big moments"""
        base = 1.30 if b < P.C1 or b >= P.C8 else 1.16 if P.C2 <= b < P.C3 else 1.30 if P.C4 <= b < P.C5 or P.C6 <= b < P.C7 else 1.0 if b >= P.C7 else 1.06
        k = .07 if b < P.C1 else .10 if P.KEY <= b < P.C7 else .045
        base *= 1 + k * math.exp(-(b % 2) / .42) if b < P.C7 else 1
        for q, a, l in ((P.C1, .8, .35), (P.KEY, .85, .45), (80, .35, .35), (88, .25, .35), (96, .55, .40), (P.CRASH, .25, .35)):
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
                           "-crf", "24" if a.draft else "20", "-maxrate", "9900k", "-bufsize", "20M", "-x264-params", "keyint=150:scenecut=0", "-colorspace", "bt709", "-color_primaries", "bt709",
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
