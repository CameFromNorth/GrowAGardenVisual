"""The film: board scenes, type, two 3D inserts, dives, light.   render.py --beats -24,-14,..  |  --draft  |  (full)   [--workers N] [--range f0,f1]"""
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
from board import clamp, ease, io, out3, out5           # noqa: E402
from draw import _bil, H, W, jit, load, text, width     # noqa: E402

OUT = P.BUILD
INK = dict(k=(.90, .90), r=(.78, .020))                 # white type, one red
CUTS = P.cuts()


def within(b, q):
    """q, but not beyond the cuts on both sides of b"""
    for c in CUTS:
        if b < c <= q:
            return c - 1e-4
        if q < c <= b:
            return c
    return q


# dives: the camera falls into a piece and comes out of one in the next picture: (beat of the cut, beats before, beats after)
DIVES = [(P.C1, .60, .70), (P.C2, .45, .70), (P.C3, .55, .70), (P.B1, .85, 0)]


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
    def __init__(self):
        self.b, self.f = BD.Board(), FM.Film()
        self.R, self.G, self.X, self.Y = (np.zeros((H, W), np.float32) for _ in range(4))
        self.yy, self.xx = np.mgrid[:H, :W].astype(np.float32)

    def _load(self, shot, i, tag):
        """one rendered picture: light and matte"""
        c = self.__dict__.setdefault("_cache", {})
        if (shot, i, tag) not in c:
            d = OUT / "plates" / shot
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
            self._have[shot] = sorted(int(x.name[:5]) for x in (OUT / "plates" / shot).glob("?????.png"))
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
        y, x = self.yy, self.xx
        w = lambda P_, s: cv2.remap(P_, x - s * f[..., 0], y - s * f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mix = lambda p, q: w(p, t) * (1 - t) + w(q, t - 1) * t
        return mix(la, lb), mix(ma, mb) if ma is not None else None, i

    @staticmethod
    def slide(b, b0, b1, side, far=1250.0, creep=5.0, come=.85, go=.55, hold=False):
        """x offset of a line of type and its speed in px per frame: thrown in, creeping, thrown out"""
        def x(q):
            u, v = (q - b0) / come, (q - (b1 - go)) / go
            return side * (far * (1 - out5(u)) - creep * (q - (b0 + b1) / 2) - (far * 1.05 * clamp(v) ** 3 if v > 0 and not hold else 0))
        return x(b), (x(b + .06) - x(b - .06)) / .12 / P.T / P.FPS

    # ---- camera ---------------------------------------------------------------------------------------------------------------
    def base(self, b, blow=1.0):
        """the camera on the whole board; blow = how much of the landings it feels"""
        t = P.t_of(b)
        z, x, y, kick, jx, jy = 1.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for i, m in enumerate(self.b.moves):            # every landing gives the camera a small push
            d = t - self.b.t[i]
            if -.03 < d < .8:
                kind = "key" if i in (P.KEY, P.KEY2) else "take" if m["cap"] is not None else "move"
                on = blow * (clamp((d + .03) / .03) if d < 0 else 1.0)
                k = P.PUNCH[kind] * on * math.exp(-max(0, d) / .13)
                z += k
                fx, fy = BD.sq_xy(m["b"])
                x += (fx - 540) * k * 1.6
                y += (fy - BD.Y0 - 488) * k * 1.6
                q = P.SHAKE[kind] * on * math.exp(-max(0, d) / .085)
                jx, jy = jx + .5 * q * math.sin(d * 71 + i), jy + q * math.cos(d * 58)
                kick += (-1) ** i * dict(move=.0035, take=.008, key=.02)[kind] * on * math.exp(-max(0, d) / .15)
        d = t - P.t_of(P.RESIGN)                        # the king hits the board
        if 0 <= d < .8:
            z, jy = z + .05 * blow * math.exp(-d / .14), jy + 20 * blow * math.exp(-d / .09) * math.cos(d * 58)
        for q0, q1, z0, z1 in P.PUSH:
            if q0 <= b < q1:
                z *= z0 + (z1 - z0) * (b - q0) / (q1 - q0)
        rot = .005 * math.sin(2 * math.pi * b / 23.0) + kick
        x += 3 * math.sin(2 * math.pi * b / 17.0)
        dy = 0.0
        for i, t0 in enumerate(self.b.t):               # every landing also moves the frame on, quickly, to a new place
            u = (t - t0 + .10) / .30
            if u > 0:
                n, m = self.place(i), self.place(i - 1) if i else (0, 0, 0, 0)
                e = ease(min(1.0, u)) * .7
                x, dy, z, rot = x + (n[0] - m[0]) * e, dy + (n[1] - m[1]) * e, z + (n[2] - m[2]) * e, rot + (n[3] - m[3]) * e
        q = BD.Cam(540 + x, BD.Y0 + 488 + y, z, rot, 540 + jx, BD.Y0 + 488 + dy + jy)
        k = 1 + .45 * (1 - out3((b - P.B0) / 1.3))      # first frames: the camera still comes out of the black king; the upper edge of the board stays put
        if k > 1.001:
            px, py = q.pt(540, BD.Y0)
            q = BD.Cam(540, BD.Y0, z * k, rot, px, py)
        return q

    @staticmethod
    def place(i):
        """where the frame rests after ply i: x, y, zoom, tilt"""
        a, c = math.sin(i * 2.4), math.cos(i * 1.7)
        return 6 * a, 9 * c, .005 * (1 + math.sin(i * 3.1)), (.0095 if i % 2 else -.0095) * (.6 + .4 * abs(a))

    def cam(self, b):
        """the base camera, or on its way to and from an event"""
        c = self.base(b)
        for b0, b1, b2, b3, sq, z1, tilt, kind in P.EVENTS:
            if b0 <= b < b3:
                if kind[:3] == "cut":
                    e = 1.0
                elif b < b1:
                    e = ((b - b0) / (b1 - b0)) ** 2.7
                elif b < b2:
                    e = 1 + .07 * math.exp(-(b - b1) / .20) * math.sin((b - b1) * 11)
                else:
                    e = 1 - io((b - b2) / (b3 - b2), 2.5)
                z1 *= 1 + .014 * max(0.0, b - b1)       # never still
                fx, fy = BD.X0 + sq[0] * BD.SQ, BD.Y0 + sq[1] * BD.SQ
                p0 = c.pt(fx, fy)
                z = c.z * (z1 / c.z) ** e
                y1 = c.pt(fx, BD.Y0)[1] + (fy - BD.Y0) * z if kind[-3:] == "top" else p0[1] + (1060 - p0[1]) * e
                g = BD.Cam(fx, fy, z, c.rot + tilt * e, p0[0] + (540 - p0[0]) * e, y1)
                g.lx = (np.linalg.inv(g.mat()) @ [534, g.py, 1])[0]
                return g
        return c

    @staticmethod
    def on_top(b):
        return any(e[0] <= b < e[3] and e[7][-3:] == "top" for e in P.EVENTS)

    # ---- type -----------------------------------------------------------------------------------------------------------------
    def say(self, b, cam, items, slam=None, alpha=1.0, drift=4.0):
        """lines on the wall; slam = beat on which they are struck"""
        k = 1 + .30 * math.exp(-(b - slam) * P.T / .045) if slam is not None else 1.0
        for s, x, y, size, c in items:
            w = width(s, size)
            x = x - w * (k - 1) / 2 - drift * (b - (slam or 0)) * .5 * (slam is not None)
            text(self.R, self.G, s, *cam.pt(x, y + size * .35 * (k - 1)), size, INK[c], alpha, zoom=cam.z * k, rot=cam.rot, over=True)

    def words(self, b):
        """everything that is written over the board"""
        cam = self.base(b, .3)
        if b < P.C1:
            cam = BD.Cam()                              # the hook is still and sharp from the first frame
            self.say(b, cam, P.HOOK)
        elif P.HUSH[0] <= b < P.KB:
            for n, q in enumerate(P.LEFT):
                self.say(b, BD.Cam(W / 2 + 6 * (b - 20)), [q], alpha=ease(clamp((b - P.HUSH[0] - .02 - .88 * n) / .18)))
        elif P.RESIGN <= b:
            self.say(b, cam, [P.RESIGNED[0]], slam=P.RESIGN)
            if b >= P.RESIGN + 1:
                self.say(b, cam, [P.RESIGNED[1]], slam=P.RESIGN + 1)
        for q in P.BLOW:
            if q[0] <= b < q[0] + P.BLOW_OUT:
                v = clamp((b - q[0] - P.BLOW_OUT + .55) / .55) ** 3
                self.say(b, BD.Cam(W / 2 + 1250 * v), [q[1:]], slam=q[0])
        for b0, b1, lines in P.CAPS:
            if b0 <= b < b1:
                for n, (s, x, y, size, c) in enumerate(lines):
                    dx, vx = self.slide(b, b0, b1, (-1) ** n, hold=b1 in P.HELD)
                    text(self.R, self.G, s, *cam.pt(x + dx, y), size, INK[c], zoom=cam.z, rot=cam.rot, vx=vx, over=True)

    # ---- the board -----------------------------------------------------------------------------------------------------------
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

    def pool(self, b):
        """(screen point, radius in squares, darkness outside) of the lamp over the board: it follows the last move"""
        t = P.t_of(b)
        x, y = 540.0, BD.Y0 + 470.0
        for i, m in enumerate(self.b.moves):
            u = ease(clamp((t - self.b.t[i] + .25) / .45))
            q = BD.sq_xy(m["b"])
            x, y = x + (q[0] - x) * u * .62, y + (q[1] - y) * u * .62
        return x, y

    def board(self, b):
        cam, M = self.cam(b), None
        db = .32 / P.FPS / P.T                          # half the shutter
        A = [self.cam(within(b, max(P.B0, b + q))).mat() for q in (-db, db)]
        v = max(np.abs((A[1] - A[0]) @ [x, y, 1])[:2].max() for x, y in ((40, 600), (1016, 600), (40, 1590), (1016, 1590), (cam.x, cam.y)))
        if v > 2.5:                                     # draw the widest view of the shutter time and mix all its positions
            cs = [self.cam(within(b, max(P.B0, b - db + 2 * db * (k + .5) / 64))) for k in range(64)]
            cam = min(cs, key=lambda q: q.z)
            M = np.array([cam.mat() @ np.linalg.inv(q.mat()) for q in cs])
        R, G = self.R, self.G
        self.b.draw(R, G, P.t_of(b), cam, None, dark=True)
        if M is not None:
            _planeblur(G, self.Y, M)
            _planeblur(R, self.X, M)
            R[:], G[:] = self.X, self.Y
        c = self.cam(b)
        # the light of the window wanders over wall and board
        C = np.diag([.25, .25, 1.0]) @ c.mat() @ np.array([[2.48, 0, -1300 + 20 * b], [0, 2.48, -500 + 8 * b], [0, 0, 1.0]])
        w = cv2.warpAffine(self._window(), C[:2].astype(np.float32), (W // 4, H // 4), borderValue=0)
        g = cv2.resize(w * .20, (W, H), interpolation=cv2.INTER_LINEAR) + .86
        # the lamp over the board
        px, py = c.pt(*self.pool(b))
        d = np.hypot(self.xx - px, (self.yy - py) * .92) / (BD.SQ * c.z)
        g *= .40 + .80 * np.exp(-(d / 3.9) ** 2)
        R *= g
        G *= g
        if P.HUSH[0] <= b < P.KB:                       # the light goes out: over everything but the knight that will be moved
            e = ease(clamp((b - P.HUSH[0]) / .14))
            pos, k, u = self.b.state(P.t_of(b))
            x, y = BD.sq_xy(chess.G5)
            if k == P.KEY:
                x, y, _ = self.b.where(self.b.moves[k], u)
            cx, cy = c.pt(x, y - .36 * BD.SQ)
            d = np.hypot(self.xx - cx, (self.yy - cy) * .94) / (BD.SQ * c.z)
            m = .050 + 1.35 / (1 + np.exp(np.minimum(40, (d - 1.02) / .10))) + .16 * np.exp(-(d / 2.6) ** 2)
            m = 1 + (m - 1) * e
            R *= m
            G *= m
            y = np.clip((self.yy - 470) / 160, 0, 1)
            R *= y
            G *= y
        elif any(q[0] <= b < q[0] + P.BLOW_OUT + .4 for q in P.BLOW):       # dark behind the big words
            e = 1 - ease(clamp((b - max(q[0] for q in P.BLOW if q[0] <= b) - P.BLOW_OUT + .4) / .8))
            m = 1 - e * .93 * (1 - np.clip((self.yy - 470) / 220, 0, 1))
            R *= m
            G *= m
        self.scan(b, c)
        self.words(b)

    def scan(self, b, c):
        """the machine's signature: a thin cold line of light runs up the board and stops on the square its move lands on"""
        t, a, y = P.t_of(b), 0.0, 0.0
        y0 = BD.Y0 + 8 * BD.SQ
        for i, m in enumerate(self.b.moves):
            if m["ply"] % 2 == 0:
                continue
            d, y1 = t - self.b.t[i], BD.Y0 + (BD.cell(m["b"])[1] + .5) * BD.SQ
            if i == P.KEY and P.HUSH[0] < b < P.KB:     # the light is out: it searches the board, twice, then finds the square
                u = (b - P.HUSH[0]) / (P.KB - P.HUSH[0])
                y, a = y1 + (y0 - y1) * abs(math.cos(1.5 * math.pi * ease(u))), .9
            elif -.50 < d < .22:
                y, a = y0 + (y1 - y0) * ease(clamp((d + .50) / .50)), .62 * clamp((d + .50) / .08) * (1 - clamp(d / .22)) ** 1.5
        if a <= 0:
            return
        inv = c.inv()
        dx, dy = self.xx + .5 - inv[6], self.yy + .5 - inv[7]
        wx, wy = inv[0] * dx + inv[1] * dy + inv[2] - BD.X0, inv[3] * dx + inv[4] * dy + inv[5]
        s = 8 * BD.SQ
        q = np.clip((wx + 6) / 12, 0, 1) * np.clip((s + 6 - wx) / 12, 0, 1)
        v = wy - y
        q = q * a * (np.exp(-(v / 2.2) ** 2) * 1.5 + np.exp(-np.abs(v) / 11) * .30 + np.where(v > 0, np.exp(-np.abs(v) / 75) * .15, 0))
        self.R += q
        self.G += q

    # ---- pictures ----------------------------------------------------------------------------------------------------------------
    def insert(self, shot, i, b, b0):
        sh = S.SHOTS[shot]
        l, m, _ = self.plate(shot, min(sh.F1 - 1, max(0, i - int(P.f_of(b0)))))
        self.R[:], self.G[:] = l * 1.05, l * 1.05
        cam = BD.Cam()
        if shot == "Kings":
            for q in (self.R, self.G):                  # the mirror of the floor fades under the names
                q *= 1 - .72 * np.clip((self.yy - 1500) / 90, 0, 1)
            self.say(b, cam, P.KINGS + [P.WHERE])
            if b >= P.SC:
                self.say(b, cam, [P.SCORE], slam=P.SC)
            c = S.Kings.cam(i - int(P.f_of(b0)))
            for lines, kx in zip(P.NAMES, (-.84, .84)):
                x, y = S.project(c, (kx, -.6, 0))
                for n, (s, size) in enumerate(zip(lines, (66, 46))):
                    text(self.R, self.G, s, x - width(s, size) / 2, y + 100 + 58 * n, size, INK["k"], over=True)
        else:
            self.say(b, cam, P.END1)
            if b >= P.E2:
                self.say(b, cam, P.END2, slam=P.E2)
                s, x, y, size, c = P.SMALL
                text(self.R, self.G, s, x, y, size, INK[c], ease(clamp((b - P.E2) / .4)), over=True, wght=640, track=-.03)
                s, x, y, size, c = P.SIGN
                text(self.R, self.G, s, x, y, size, INK[c], ease(clamp((b - P.E2) / .5)) * .9, over=True, wght=640, track=-.03)

    def picture(self, i, b):
        if P.C1 <= b < P.C2:
            self.insert("Kings", i, b, P.C1)
        elif b >= P.C3:
            self.insert("End", i, b, P.C3)
        else:
            self.board(b)
        return [self.R, self.G, self.G]

    def target(self, b):
        """screen point the dive around beat b goes into / comes out of"""
        cut = min((d[0] for d in DIVES), key=lambda q: abs(q - b))
        i = int(P.f_of(b))
        kings = lambda x: S.project(S.Kings.cam(i - int(P.f_of(P.C1))), (x, -.2, 1.0))
        end = lambda: S.project(S.End.cam(i - int(P.f_of(P.C3))), (-.62, .2, 1.45))
        if cut == P.C1:
            return self.at(chess.F6, b) if b < cut else kings(.84)
        if cut == P.C2:
            return kings(-.84) if b < cut else self.at(chess.F1, b)
        if cut == P.C3:
            return self.at(chess.C8, b) if b < cut else end()
        return end()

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
        slip = sum(a * math.exp(-(b - q) / .14) * math.cos((b - q) * 30) for q, a in ((P.SC, 26), (P.KB, 46), (P.BF, 34), (P.RESIGN, 26), (P.E2, 20)) if 0 <= b - q < 1.5)       # the picture jumps with the blow
        return self.f.develop(pl[0], pl[1], pl[2], i, ex=ex, slip=slip, amp=1.8, dirt=not P.HUSH[0] < b < P.KB)

    def light(self, b):
        """exposure: a push on every beat, more on the second; flashes on the big moments"""
        if P.HUSH[0] <= b < P.KB:
            return 1.25
        base = 1.25 * (1 + .05 * math.exp(-(b % 1) / .25) + .05 * math.exp(-((b - 1) % 2) / .3))
        for q, a, l in ((P.SC, .30, .30), (P.KB, .95, .45), (P.BF, .55, .40), (P.LAND[35], .40, .30), (P.RESIGN, .45, .30), (P.E2, .30, .30)):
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
    ap.add_argument("--name", default="s")
    ap.add_argument("--dst")
    a = ap.parse_args()
    (OUT / "stills").mkdir(parents=True, exist_ok=True)
    kw = {}
    if a.beats:
        _init(kw)
        for j, q in enumerate(a.beats.split(",")):
            i = max(0, min(P.NV - 1, int(P.f_of(float(q)))))
            t = time.time()
            f = OUT / "stills" / f"{a.name}{j:02d}_{float(q):+07.2f}.png"
            cv2.imwrite(str(f), _s.frame(i)[..., ::-1])
            print(f, "%.2f s" % (time.time() - t), flush=True)
        return
    scale = .5 if a.draft else 1
    dst = OUT / (a.dst or ("draft_v.mp4" if a.draft else "full_v.mp4"))
    r0, r1 = (int(x) for x in a.range.split(",")) if a.range else (0, P.NV)
    w, h = int(W * scale), int(H * scale)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", "-",
                           "-vf", ("" if a.range else f"tpad=stop_mode=clone:stop={P.TAIL},") + "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast" if a.draft else "medium",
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
