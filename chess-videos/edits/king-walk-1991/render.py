"""The film: one flat board, type, light.   render.py --beats -24,-14,..  |  --draft  |  (full)   [--workers N] [--range f0,f1]"""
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
from board import clamp, ease, io, out3, out5           # noqa: E402
from draw import _bil, H, W, jit, load, text, width     # noqa: E402

OUT = P.BUILD
INK = dict(k=(.90, .90), r=(.78, .020))                 # white type, one red
CUTS = P.cuts()
U = .4917 / P.T                                         # a beat of king-hunt-2007-b, whose timing this film keeps, in beats of this song


def within(b, q):
    """q, but not beyond the cuts on both sides of b"""
    for c in CUTS:
        if b < c <= q:
            return c - 1e-4
        if q < c <= b:
            return c
    return q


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

    @staticmethod
    def slide(b, b0, b1, side, far=1250.0, creep=5.0 / U, come=.85 * U, go=.55 * U, hold=False):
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
                kind = "key" if i in P.KEYS else "take" if m["cap"] is not None else "move"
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
        rot = .005 * math.sin(2 * math.pi * b / (23.0 * U)) + kick
        x += 3 * math.sin(2 * math.pi * b / (17.0 * U))
        dy = 0.0
        for i, t0 in enumerate(self.b.t):               # every landing also moves the frame on, quickly, to a new place
            u = (t - t0 + .10) / .30
            if u > 0:
                n, m = self.place(i), self.place(i - 1) if i else (0, 0, 0, 0)
                e = ease(min(1.0, u)) * .7
                x, dy, z, rot = x + (n[0] - m[0]) * e, dy + (n[1] - m[1]) * e, z + (n[2] - m[2]) * e, rot + (n[3] - m[3]) * e
        q = BD.Cam(540 + x, BD.Y0 + 488 + y, z, rot, 540 + jx, BD.Y0 + 488 + dy + jy)
        k = 1 + .45 * (1 - out3((b - P.B0) / (1.3 * U)))      # first frames: the camera comes out of the board; the upper edge of the board stays put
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
                    e = 1 + .07 * math.exp(-(b - b1) / (.20 * U)) * math.sin((b - b1) * 11 / U)
                else:
                    e = 1 - io((b - b2) / (b3 - b2), 2.5)
                z1 *= 1 + (.014 if b1 != P.LINES[1][0] else .006) / U * max(0.0, b - b1)       # never still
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
    def say(self, b, cam, items, slam=None, alpha=1.0, drift=4.0 / U):
        """lines on the wall; slam = beat on which they are struck"""
        k = 1 + .30 * math.exp(-(b - slam) * P.T / .045) if slam is not None else 1.0
        for s, x, y, size, c in items:
            w = width(s, size)
            x = x - w * (k - 1) / 2 - drift * (b - (slam or 0)) * .5 * (slam is not None)
            text(self.R, self.G, s, *cam.pt(x, y + size * .35 * (k - 1)), size, INK[c], alpha, zoom=cam.z * k, rot=cam.rot, over=True)

    def words(self, b):
        """everything that is written over the board"""
        # the close-up of the first and the last frames reaches behind the words: dark up there
        e = max(1 - ease(clamp((b - P.EVENTS[0][2]) / (1.3 * U))), ease(clamp((b - P.EVENTS[-1][0]) / (P.B1 - P.EVENTS[-1][0]))))
        if e > 0:
            m = 1 - e * .99 * (1 - np.clip((self.yy - 575) / 130, 0, 1))
            self.R *= m
            self.G *= m
        if b < P.HOOK_OUT:
            self.say(b, BD.Cam(), P.HOOK)               # still and sharp from the first frame
            if b >= P.SC:
                self.say(b, BD.Cam(), P.WHY, slam=P.SC)
        if P.END <= b:
            self.say(b, BD.Cam(), P.RESIGNED, slam=P.END)
        if b < P.TAG_OUT:
            self.small(P.NAME_TAG, 1 - clamp((b - P.TAG_OUT + .4) / .4))
        if b >= P.SIGN_IN:
            self.small(P.SIGN, ease(clamp((b - P.SIGN_IN) / .6)))
        if b >= P.END:
            return
        cam = self.base(b, .3)
        if P.hush(b):
            h = P.hush(b)
            for n, q in enumerate(h[6]):
                self.say(b, BD.Cam(W / 2 + 3 * (b - h[2])), [q], alpha=ease(clamp((b - (h[2] if n else h[0])) / .26)))
        for q in P.BLOW:
            if q[0] <= b < q[0] + P.BLOW_OUT:
                v = clamp((b - q[0] - P.BLOW_OUT + .8) / .8) ** 3
                self.say(b, BD.Cam(W / 2 + 1250 * v), [q[1:]], slam=q[0])
        for b0, b1, _, tag in P.LINES:
            if b0 <= b < b1:
                self.say(b, BD.Cam(), tag)
        for b0, b1, lines in P.CAPS:
            if b0 <= b < b1:
                for n, (s, x, y, size, c) in enumerate(lines):
                    dx, vx = self.slide(b, b0, b1, (-1) ** n, hold=b1 in P.HELD)
                    text(self.R, self.G, s, *cam.pt(x + dx, y), size, INK[c], zoom=cam.z, rot=cam.rot, vx=vx, over=True)

    def small(self, q, a):
        s, x, y, size, c = q
        text(self.R, self.G, s, x, y, size, INK[c], a * .92, over=True, wght=640, track=-.03)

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
        h = P.hush(b)
        if h:                                           # the light goes out: over everything but the piece that will be moved and the king
            e = ease(clamp((b - h[0]) / .2))
            pos, k, u = self.b.state(P.t_of(b))
            x, y = BD.sq_xy(chess.parse_square(h[3]))
            if k == h[4]:
                x, y, _ = self.b.where(self.b.moves[k], u)
            m = .050
            for (x, y), on in (((x, y), 1.35), (BD.sq_xy(chess.parse_square(h[5])), 1.25)):
                cx, cy = c.pt(x, y - .36 * BD.SQ)
                d = np.hypot(self.xx - cx, (self.yy - cy) * .94) / (BD.SQ * c.z)
                m = m + on / (1 + np.exp(np.minimum(40, (d - 1.02) / .10))) + .10 * np.exp(-(d / 2.6) ** 2)
            m = 1 + (m - 1) * e
            R *= m
            G *= m
            y = np.clip((self.yy - 470) / 160, 0, 1)
            R *= y
            G *= y
        elif any(q[0] <= b < q[0] + P.BLOW_OUT + .6 for q in P.BLOW):       # dark behind the big words
            e = 1 - ease(clamp((b - max(q[0] for q in P.BLOW if q[0] <= b) - P.BLOW_OUT + .6) / 1.2))
            m = 1 - e * .99 * (1 - np.clip((self.yy - 470) / 220, 0, 1))
            R *= m
            G *= m
        self.words(b)

    def frame(self, i):
        b = P.b_of((i + .5) / P.FPS)                    # the middle of the frame: a landing is at most half a frame off the beat
        self.board(b)
        ex = 1.0
        ex *= self.light(b)
        slip = sum(a * math.exp(-(b - q) / (.14 * U)) * math.cos((b - q) * 30 / U) for q, a in ((P.SC, 26), (P.KB, 46), (P.BF, 40), (P.MATE, 36), (P.MATE1, 30), (P.RESIGN, 26), (P.END, 20)) if 0 <= b - q < 2.2)       # the picture jumps with the blow
        return self.f.develop(self.R, self.G, self.G, i, ex=ex, slip=slip, amp=1.8, dirt=not P.hush(b))

    def light(self, b):
        """exposure: a push on every main beat (the odd ones), a smaller one between; flashes on the big moments"""
        if P.hush(b):
            return 1.25
        base = 1.25 * (1 + .03 * math.exp(-(b % 1) / .35) + .07 * math.exp(-((b - 1) % 2) / .42))
        for q, a, l in ((P.SC, .30, .30), (P.KB, .95, .45), (P.BF, .75, .45), (P.MATE, .60, .40), (P.MATE1, .45, .40), (P.RESIGN, .45, .30), (P.END, .30, .30)):
            if 0 <= b - q < 4.5:
                base *= 1 + a * math.exp(-(b - q) / (l * U))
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
            i = max(0, min(P.NF - 1, int(P.f_of(float(q)))))
            t = time.time()
            f = OUT / "stills" / f"{a.name}{j:02d}_{float(q):+07.2f}.png"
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
