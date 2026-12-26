"""The film: the board, type, the walk, the strands, light.   render.py --beats=-24,-14,..  |  --draft  |  (full)   [--workers N] [--range f0,f1]"""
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
import strands as ST                                    # noqa: E402
from board import clamp, ease, io, out3, out5           # noqa: E402
from draw import _bil, H, W, jit, load, text, width     # noqa: E402

OUT = P.BUILD
INK = dict(k=(.90, .90), r=(.78, .020))                 # white type, one green (the red plane alone; frame() turns its excess into green)
CUTS = P.cuts()


def within(b, q):
    """q, but not beyond the cuts on both sides of b"""
    for c in CUTS:
        if b < c <= q:
            return c - 1e-4
        if q < c <= b:
            return c
    return q


DIVES = []                                              # the film ends calmly on the last note of the song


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
        self.warm = np.zeros((H, W), np.float32)
        self.curtain, self.hang, self.st = self._curtain(), 1.0, ST.Strands()

    def _curtain(self):
        """a hint of a theatre curtain: soft folds of light at both edges and along the top, gone in the middle"""
        x, y = self.xx, self.yy
        s = np.minimum(x, W - x)
        fold = .5 + .5 * np.sin(s / 15.5 + .9 * np.sin(s / 41.0) + .10 * np.sin(y / 210.0) * s / 40)
        side = np.exp(-(s / (150 + 46 * np.cos(y / H * 2.6))) ** 2)
        drop = 74 + 40 * np.abs(np.sin(np.pi * x / W * 3)) ** .8                      # the pelmet hangs in three bows
        top = 1 / (1 + np.exp(np.clip((y - drop) / 9, -40, 40))) * (.35 + .65 * (.5 + .5 * np.sin(x / 13.0 + .7 * np.sin(x / 57.0))))
        return (np.maximum(side * (.10 + .90 * fold ** 1.6) * (1 - .45 * y / H), top) * .15).astype(np.float32)

    def back(self, R, G, cam):
        R += self.curtain * self.hang * .62
        G += self.curtain * self.hang * .62

    @staticmethod
    def slide(b, b0, b1, side, far=1250.0, creep=5.0, come=.36, go=.34, hold=False):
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
                kind = "key" if i == P.KEY else "mate" if m["ply"] == 33 else "sac" if m["ply"] in P.SACS else "take" if m["cap"] is not None else "move"
                on = blow * (clamp((d + .03) / .03) if d < 0 else 1.0)
                k = P.PUNCH[kind] * on * math.exp(-max(0, d) / .13)
                z += k
                fx, fy = BD.sq_xy(m["b"])
                x += (fx - 540) * k * 1.6
                y += (fy - BD.Y0 - 488) * k * 1.6
                q = P.SHAKE[kind] * on * math.exp(-max(0, d) / .085)
                jx, jy = jx + .5 * q * math.sin(d * 71 + i), jy + q * math.cos(d * 58)
                kick += (-1) ** i * dict(move=.0035, take=.008, sac=.013, key=.004, mate=.02)[kind] * on * math.exp(-max(0, d) / .15)
        for q0, q1, z0, z1 in [(-25, -22, .985, 1.015), (-22, -20, .985, 1.02), (-20, -17, .99, 1.02), (-17, -14, .985, 1.02), (-14, -11, .99, 1.02), (-11, -7.5, .985, 1.03), (-7.5, 0, 1.03, 1.03), (P.BACK, 23.8, 1.0, 1.045)]:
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
        if P.WALK[0] <= b < P.WALK[1]:
            return self.beside_her(b, c)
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
    def beside_her(b, c):
        """the camera of the walk: it comes down to her in the dark, goes up the file with her and slowly closer"""
        e, w = ease(clamp((b - P.WALK[0]) / 1.2)), b - P.W0
        r = 3 + P.STEPS * (lambda v: .8 * v + .2 * ease(v))(clamp(w / P.STEPS))
        on = ease(clamp((w - 5.0) / 1.6))               # she has arrived: the eye moves over to the king
        fx, fy = BD.X0 + (1.5 + .75 * on) * BD.SQ, BD.Y0 + (8 - r + .45) * BD.SQ
        z = c.z * (1 + ((1.24 + .24 * ease(clamp(w / P.STEPS)) + .012 * max(0, w)) - 1) * e)
        p = c.pt(fx, fy)
        g = BD.Cam(fx, fy, z, c.rot * (1 - .7 * e), p[0] + (400 + 40 * on - p[0]) * e, p[1] + (1225 - 200 * ease(clamp(w / P.STEPS)) - p[1]) * e)
        g.lx = (np.linalg.inv(g.mat()) @ [534, g.py, 1])[0]
        return g

    # ---- type -----------------------------------------------------------------------------------------------------------------
    def say(self, b, cam, items, slam=None, alpha=1.0, drift=4.0):
        """lines on the wall; slam = beat on which they are struck"""
        k = 1 + .17 * math.exp(-(b - slam) * P.T / .045) if slam is not None else 1.0
        for s, x, y, size, c in items:
            w = width(s, size)
            x = x - w * (k - 1) / 2 - drift * (b - (slam or 0)) * .5 * (slam is not None)
            text(self.R, self.G, s, *cam.pt(x, y + size * .35 * (k - 1)), size, INK[c], alpha, zoom=cam.z * k, rot=cam.rot, over=True, track=-.03 if size < 60 else -.058)

    def words(self, b):
        """everything that is written over the board"""
        cam, still = self.base(b, .3), BD.Cam()
        if b < P.CAPS[0][0]:
            self.say(b, still, P.HOOK)                  # the hook is still and sharp from the first frame
        elif P.HUSH[0] <= b < -2:
            a = 1 - ease(clamp((b + 2.3) / .28))
            for n, q in enumerate(P.LEFT):
                self.say(b, still, [q], alpha=a * ease(clamp((b - P.HUSH[0] - .95 * n) / .12)))
        elif -2 <= b < 0:
            for n, q in enumerate(P.AWAY):
                self.say(b, still, [q], alpha=ease(clamp((b + 2 - n) / .12)))
        elif 0 <= b < P.SIT:
            a = 1 - ease(clamp((b - P.SIT + .4) / .36))
            for n, q in enumerate(P.ROAD):
                if b >= n:
                    self.say(b, still, [q], slam=n, alpha=a, drift=0)
        elif P.SIT <= b < P.TREE[0]:
            self.say(b, still, P.MATED, slam=P.SIT, drift=0)
            if b >= P.BACK:
                self.say(b, still, P.MATED2, slam=P.BACK)
        elif P.TREE[0] <= b < P.LAST:
            for q, b0 in zip(P.GIFTS, P.TREE):
                if b >= b0:
                    self.say(b, still, [q], slam=b0)
        elif P.LAST <= b:
            self.say(b, still, P.END, slam=P.LAST, drift=1.5)
            w, x, y, size, c = P.SIGN
            text(self.R, self.G, w, x, y, size, INK[c], ease(clamp((b - P.NAME_AT) / .4)) * .9, over=True, wght=640, track=-.03)
        for b0, b1, lines in P.CAPS:
            if b0 <= b < b1 and lines[0][4] == "r":     # a sacrifice: the words are struck on the beats
                for n, q in enumerate(lines):
                    if b >= b0 + n:
                        self.say(b, still, [q], slam=b0 + n, alpha=1 - ease(clamp((b - b1 + .22) / .18)))
            elif b0 <= b < b1:
                for n, (s, x, y, size, c) in enumerate(lines):
                    dx, vx = self.slide(b, b0, b1, (-1) ** n, hold=b1 == P.HUSH[0])
                    text(self.R, self.G, s, *cam.pt(x + dx, y), size, INK[c], zoom=cam.z, rot=cam.rot, vx=vx, over=True)

    # ---- the board -----------------------------------------------------------------------------------------------------------
    def pool(self, b):
        """(screen point, radius in squares, darkness outside) of the lamp over the board: it follows the last move"""
        t = P.t_of(b)
        if P.W0 <= b < 0:                               # beside her
            return BD.sq_xy(chess.B3)[0] + 1.0 * BD.SQ, BD.Y0 + (5.4 - 4.6 * ST.walk((b - P.W0) / P.STEPS)) * BD.SQ
        if 0 <= b < P.BACK:                             # beside the rook
            return BD.sq_xy(chess.D1)[0], BD.Y0 + (7.4 - 6.8 * ST.walk((b - P.STEP1 + 1) / P.STEPS_R, P.STEPS_R)) * BD.SQ
        x, y = 540.0, BD.Y0 + 470.0
        for i, m in enumerate(self.b.moves):
            u = ease(clamp((t - self.b.t[i] + .25) / .45))
            q = BD.sq_xy(m["b"])
            x, y = x + (q[0] - x) * u * .62, y + (q[1] - y) * u * .62
        return x, y

    def under(self, R, G, cam, b):
        """the strands, and the glow of the queen on the squares"""
        if b < P.W0:
            return
        self.st.draw(R, G, b, cam.mat())
        if b < 0:
            a = ease(clamp((b - P.W0) / .4)) * (1 - ease(clamp((b - P.GONE[0]) / .5)))
            p, q, u = chess.B3, chess.B8, ST.walk((b - P.W0) / P.STEPS)
        elif b < P.BACK + 2:
            a = ease(clamp(b / .4)) * (1 - ease(clamp((b - P.BACK) / 2)))
            p, q, u = chess.D1, chess.D8, ST.walk((b - P.STEP1 + 1) / P.STEPS_R, P.STEPS_R)
        else:
            return
        y0, y1 = BD.sq_xy(p)[1], BD.sq_xy(q)[1]
        x, y = cam.pt(BD.sq_xy(p)[0], y0 + (y1 - y0) * u - .05 * BD.SQ)
        d = np.hypot(self.xx - x, (self.yy - y) * 1.25) / (BD.SQ * cam.z)
        R += a * .85 * np.exp(-(d / .50) ** 2)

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
        self.hang = np.float32(b < P.W0)                   # no curtain behind the big words of the end
        dim = 1.0 if b < P.W0 else .30                     # the squares go dark so that the strands can glow
        self.b.draw(R, G, P.t_of(b), cam, self.back, white=BD.WHITE_SQ * dim, grey=BD.GREY_SQ * dim ** .7, dark=True, under=lambda R_, G_, c_: self.under(R_, G_, c_, b))
        if M is not None:
            _planeblur(G, self.Y, M)
            _planeblur(R, self.X, M)
            R[:], G[:] = self.X, self.Y
        c = self.cam(b)
        # the warm spotlight over the board
        px, py = c.pt(*self.pool(b))
        d = np.hypot(self.xx - px, (self.yy - py) * .92) / (BD.SQ * c.z)
        self.warm[:] = np.exp(-(d / (3.7 if b < P.BACK else 5.4)) ** 2)
        g = .32 + .82 * self.warm
        R *= g
        G *= g
        if P.HUSH[0] <= b < P.W0:                       # the light goes out: over everything but the queen that will be moved
            e = ease(clamp((b - P.HUSH[0]) / .14))
            pos, k, u = self.b.state(P.t_of(b))
            x, y = BD.sq_xy(chess.B3)
            if k == P.KEY:
                x, y, _ = self.b.where(self.b.moves[k], u)
            cx, cy = c.pt(x, y - .36 * BD.SQ)
            d = np.hypot(self.xx - cx, (self.yy - cy) * .94) / (BD.SQ * c.z)
            m = .050 + 1.35 / (1 + np.exp(np.minimum(40, (d - 1.02) / .10))) + .10 * np.exp(-(d / 2.6) ** 2)
            m = (1 + (m - 1) * e) * (1 - e * .95 * (1 - np.clip((self.yy - 540) / 170, 0, 1)))
            R *= m
            G *= m
        elif P.W0 <= b:                                 # dark behind the big words
            m = 1 - .93 * (1 - np.clip((self.yy - (505 if b < 0 else 520)) / (170 if b < 0 else 80), 0, 1))
            if P.DARK < b < 0:                          # the dark before the drop
                m = m * (1 - .97 * ease(clamp((b - P.DARK) / .5)))
            R *= m
            G *= m
        self.words(b)

    def picture(self, i, b):
        self.board(b)
        return [self.R, self.G, self.G]

    def target(self, b):
        return self.at(chess.E8, b)

    def at(self, sq, b):
        x, y = BD.sq_xy(sq)
        return self.cam(b).pt(x, y - .30 * BD.SQ)

    def clip(self, i):
        """a frame of the finished 3D insert, sRGB; the last one is held if the file is short"""
        k = i - P.INSERT_FRAMES[0]
        if self.__dict__.get("_cap") is None:
            self._cap, self._at, self._im = cv2.VideoCapture(str(P.INSERT_CLIP)), -1, None
            assert self._cap.isOpened(), P.INSERT_CLIP
        if k < self._at:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._at = -1
        while self._at < k:
            ok, im = self._cap.read()
            self._at += 1
            if ok:
                self._im = im[..., ::-1]
        im = self._im
        return im if im.shape[:2] == (H, W) else cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)

    def frame(self, i):
        if P.INSERT_CLIP and P.INSERT_FRAMES[0] <= i < P.INSERT_FRAMES[1]:      # the 3D picture as it is, our type over its dark upper part
            b = P.b_of((i + .5) / P.FPS)
            self.R[:], self.G[:], self.warm[:] = 0, 0, 0
            self.words(b)
            e = np.maximum(self.R - self.G, 0)
            t = [self.G + .15 * e, self.G + .70 * e, self.G + .27 * e]
            return np.maximum(self.clip(i), self.f.develop(*t, i, ex=1.25, amp=0, dirt=False, weave=0))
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
        # green: the excess of the red plane becomes green, its hottest part gold; everything else stays black and white
        r, g = pl[0], pl[1]
        e = np.maximum(r - g, 0)
        hot = np.minimum(np.maximum(e - .80, 0), 1.2)
        pl = [g * (1 + .02 * self.warm) + .15 * e + 1.10 * hot, g + .70 * np.minimum(e, 1.0) + .42 * hot, g * (1 - .07 * self.warm) + .27 * e]
        slip = sum(a * math.exp(-(b - q) / .14) * math.cos((b - q) * 30) for q, a in ((-20, 22), (-14, 24), (0, 26), (P.SIT, 34), (P.BACK, 26), (P.LAST, 20)) if 0 <= b - q < 1.5)       # the picture jumps with the blow
        return self.f.develop(pl[0], pl[1], pl[2], i, ex=ex, slip=slip, amp=1.8, dirt=not P.HUSH[0] < b < P.W0)

    def light(self, b):
        """exposure: a push on every beat, more on the second; flashes on the big moments"""
        if P.HUSH[0] <= b < P.W0:
            return 1.25
        base = 1.25 * (1 + .05 * math.exp(-(b % 1) / .2) + .04 * math.exp(-(b % 2) / .25))
        for q, a, l in ((-20, .30, .25), (-14, .30, .25), (P.W0, .35, .3), (0, .60, .35), (P.SIT, .45, .30), (P.BACK, .45, .30), (P.LAST, .30, .30)):
            if 0 <= b - q < 3:
                base *= 1 + a * math.exp(-(b - q) / l)
        if b > P.NOTE:                                  # the last note rings out, the light goes with it
            base *= 1 - .55 * ease((b - P.NOTE - .3) / (P.B1 - P.NOTE - .3))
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
    ap.add_argument("--part", choices=["a", "b", "c", "join", "all"])
    ap.add_argument("--name", default="s")
    ap.add_argument("--dst")
    a = ap.parse_args()
    (OUT / "stills").mkdir(parents=True, exist_ok=True)
    kw = {}
    if a.beats:
        _init(kw)
        for j, q in enumerate(a.beats.split(",")):
            i = max(0, min(P.NF - 1, int(P.f_of(float(q)))))
            t = time.time()
            f = OUT / "stills" / f"{a.name}{j:02d}_{float(q):+07.2f}.png"
            cv2.imwrite(str(f), _s.frame(i)[..., ::-1])
            print(f, "%.2f s" % (time.time() - t), flush=True)
        return
    scale = .5 if a.draft else 1
    dst = OUT / (a.dst or ("draft_v.mp4" if a.draft else "full_v.mp4"))
    F0, F1 = P.INSERT_FRAMES
    if a.part == "all":                                 # three files with the same encoder settings, joined without a new encoding: a new insert needs only part b
        for q in "abc":
            subprocess.run([sys.executable, __file__, "--part", q, "--workers", str(a.workers)], check=True)
    if a.part in ("all", "join"):
        (OUT / "parts.txt").write_text("".join(f"file part_{q}.mp4\n" for q in "abc"))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-i", str(OUT / "parts.txt"), "-c", "copy", "-movflags", "+faststart", str(OUT / "full_v.mp4")], check=True)
        return
    r0, r1 = dict(a=(0, F0), b=(F0, F1), c=(F1, P.NF)).get(a.part) or ((int(x) for x in a.range.split(",")) if a.range else (0, P.NF))
    if a.part:
        dst = OUT / f"part_{a.part}.mp4"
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
