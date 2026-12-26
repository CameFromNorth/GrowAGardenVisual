"""The edit: scenes, type, camera.   render.py --beats 2,18.5,..   |  --draft  |  (full)   [--range f0,f1] [--plates half]"""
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
from draw import _bil, H, W, jit, load, on_plane, text, width     # noqa: E402

OUT = P.BUILD
sq = lambda s: chess.parse_square(s)
PAPER, INK, RED = (.92, .92), (.022, .022), (.60, .010)
# ---- type above the board: (first beat, last beat, [(words, x, baseline, size, ink, side it comes from)]) ----------------------------------------
CAPS = [
    (8.6, 13.9, [("topalov", 58, 350, 200, INK, 1), ("took the first.", 58, 530, 146, INK, -1), ("move 24", 712, 350, 80, (.20, .20), 1)]),
    (14.3, 23.2, [("now his king", 58, 366, 164, PAPER, -1), ("had to run.", 58, 540, 180, PAPER, 1)]),
    (33.6, 42.2, [("it ran across", 58, 366, 158, PAPER, 1), ("the whole board.", 58, 520, 122, PAPER, -1)]),
    (49.3, 56.0, [("then one", 58, 366, 190, PAPER, -1), ("quiet move.", 58, 540, 176, PAPER, 1)]),
    (58.5, 63.7, [("the queen fell,", 58, 366, 142, PAPER, 1), ("then the rook.", 58, 526, 148, PAPER, -1)]),
]
# ---- camera on the board: (start, arrival, leave, back, [(beat, (file, rank row), zoom)], tilt, a hit stops dead / a glide eases in) --------------------
EVENTS = [
    (16.2, 17.0, 17.4, 18.6, [(16.2, (1.9, 3.3), 1.75)], -.022, "hit"),            # 26...Kxa5: he takes the knight
    (23.6, 24.5, 24.9, 26.0, [(23.6, (2.3, 2.6), 1.50)], .016, "glide"),           # 29.Ra7
    (28.2, 29.0, 29.3, 30.4, [(28.2, (3.0, 3.4), 1.40)], -.014, "glide"),          # 30...Qc4
    (31.2, 32.0, 32.4, 33.5, [(31.2, (1.9, 4.9), 1.80)], .026, "hit"),             # 31...Kxa3, the bass is back
    (44.8, 46.0, 49.0, 50.4, [(46.2, (3.7, 6.3), 1.55), (47.9, (5.3, 6.3), 1.80)], -.020, "glide"),      # 36.Bf1
    (56.2, 57.0, 57.3, 58.4, [(56.2, (5.9, 1.9), 1.70)], .024, "hit"),             # 39.Qxh8
    (63.6, 64.5, 64.9, 66.2, [(63.6, (4.2, 6.1), 1.65)], -.020, "glide"),          # 41...Ke1
]
FOCUS = []
DIVES = [(P.C1, .55, .9), (P.C2, .45, .40)]              # (beat of the cut, beats before, beats after)
FLASH = [(9.5, .25, .35), (17, .35, .40), (32, .40, .45), (48, .50, .55), (74, .35, .35)]
KICK = {47: .06, 52: .06, 62: .06, 71: .085, 75: .06, 77: .05, 82: .05}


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
    def __init__(self, plates="plates"):
        self.b, self.f = BD.Board(), FM.Film()
        self.R, self.G, self.X, self.Y = (np.zeros((H, W), np.float32) for _ in range(4))
        self.f.scr = []                                 # no scratches: a line through a word looks like a fault
        self.plates = plates
        self.c, self.have, self.fl = {}, {}, {}

    # ---- rendered pictures ---------------------------------------------------------------------------------------------------
    def _load(self, shot, i, tag):
        if (shot, i, tag) not in self.c:
            f = OUT / self.plates / shot / f"{i:05d}{tag}.png"
            if tag == "_w":                             # the king's way on the board, where no piece stands in front of it
                p, l, one, G = self._load(shot, i, "_p"), np.zeros((H, W), np.float32), np.ones((64, 64), np.float32), np.zeros((H, W), np.float32)
                for _, s in self.b.way:
                    x, y = S.xy(s)
                    on_plane(l, G, one, S.floor_plane(S.End.cam(i)), 64, x - .504, y + .504, p, 0, 0, 1.0, (1.0, 1.0), 1)
            else:
                l = cv2.imread(str(f), -1).astype(np.float32) / 255 if tag else load(f)
            if l.shape[0] != H:
                l = cv2.resize(l, (W, H), interpolation=cv2.INTER_LINEAR if tag else cv2.INTER_CUBIC)
            while len(self.c) > 11:
                self.c.pop(next(iter(self.c)))
            self.c[shot, i, tag] = l
        return self.c[shot, i, tag]

    def plate(self, shot, i, tags=("", "_m")):
        """picture and mattes at frame i; between two rendered pictures both are moved along the optical flow and mixed"""
        if shot not in self.have:
            self.have[shot] = sorted(int(x.name[:5]) for x in (OUT / self.plates / shot).glob("?????.png"))
        q = self.have[shot]
        a, b = max([v for v in q if v <= i], default=q[0]), min([v for v in q if v >= i], default=q[-1])
        if a == b or b - a > 8:
            return [self._load(shot, a if i - a <= b - i else b, t) for t in tags]
        if self.fl.get("k") != (shot, a, b):
            g = [np.round(255 * np.sqrt(np.clip(cv2.resize(self._load(shot, v, ""), (W // 2, H // 2), interpolation=cv2.INTER_AREA), 0, 1))).astype(np.uint8) for v in (a, b)]
            f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g[0], g[1], None)
            self.fl = dict(k=(shot, a, b), f=2 * cv2.resize(cv2.GaussianBlur(f, (0, 0), 1.5), (W, H), interpolation=cv2.INTER_LINEAR))
        f, t = self.fl["f"], (i - a) / (b - a)
        y, x = self.__dict__.setdefault("_grid", np.mgrid[:H, :W].astype(np.float32))
        w = lambda q_, s: cv2.remap(q_, x - s * f[..., 0], y - s * f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return [w(self._load(shot, a, k), t) * (1 - t) + w(self._load(shot, b, k), t - 1) * t for k in tags]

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
                a = KICK.get(m["ply"], .032 if m["check"] or m["cap"] is not None else .015)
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

    def board(self, b):
        cam, M = self.cam(b), None
        db = .32 / P.FPS / P.T                          # half the shutter
        at = lambda q: self.cam(max(P.C1, min(P.C2 - 1e-3, q)))
        A = [at(b + q).mat() for q in (-db, db)]
        v = max(np.abs((A[1] - A[0]) @ [x, y, 1])[:2].max() for x, y in ((40, 600), (1016, 600), (40, 1590), (1016, 1590), (cam.x, cam.y)))
        if v > 2.5:                                     # draw the widest view of the shutter time and mix all its positions
            cs = [at(b - db + 2 * db * (k + .5) / 64) for k in range(64)]
            cam = min(cs, key=lambda q: q.z)
            M = np.array([cam.mat() @ np.linalg.inv(q.mat()) for q in cs])
        R, G = self.R, self.G
        self.b.draw(R, G, P.t_of(b), cam, self.back(b))
        if M is not None:
            _planeblur(G, self.Y, M)
            _planeblur(R, self.X, M)
            R[:], G[:] = self.X, self.Y

    # ---- pictures ------------------------------------------------------------------------------------------------------------------
    def behind(self, m, f):
        """type on the wall: what stands in front covers it"""
        R, G, X, Y = self.R, self.G, self.X, self.Y
        X[:], Y[:] = R, G
        f(X, Y)
        R += (X - R) * (1 - m)
        G += (Y - G) * (1 - m)

    def hook(self, i, b):
        l, m = self.plate("Hook", i)
        self.R[:], self.G[:] = l, l
        x = 60 - 3 * b

        def f(R, G):
            if b < S.Hook.HIT:
                self.words(R, G, [("kasparov", INK)], x, 380, 214)
                self.words(R, G, [("gave away", INK)], x, 570, 190)
                self.words(R, G, [("a rook.", RED)], x, 780, 236)
            else:
                self.words(R, G, [("then offered", INK)], x, 460, 160, b, S.Hook.HIT)
                self.words(R, G, [("another.", RED)], x, 660, 220, b, S.Hook.HIT)
        self.behind(m, f)

    def end(self, i, b):
        """the room is red now; so are the squares he has touched"""
        l, m, w = self.plate("End", i, ("", "_m", "_w"))
        R, G = self.R, self.G
        k = 1 - m
        R[:], G[:] = l * (1 - k) + k * l * .80, l * (1 - k) + k * l * .0125
        R *= 1 + .02 * w
        G *= 1 - .983 * w
        x = 60 - 3 * (b - 80)
        if b >= P.CRASH - .02 and b < P.WAY:
            self.words(R, G, [("topalov", PAPER)], x, 420, 236, b, 74)
            self.words(R, G, [("resigned.", PAPER)], x, 630, 220, b, 74)
        elif b >= P.WAY:
            self.words(R, G, [("the king never", PAPER)], x, 330, 142, b, P.WAY)
            self.words(R, G, [("came home.", PAPER)], x, 490, 172, b, P.WAY)
            text(R, G, "CamefromXegave", 66, 562, 44, (.80, .62), wght=640, track=-.02, over=True)

    # ---- one frame ---------------------------------------------------------------------------------------------------------------------
    def picture(self, i, b):
        self.hook(i, b) if b < P.C1 else self.board(b) if b < P.C2 else self.end(i, b)
        return [self.R, self.G, self.G]

    def target(self, b, i):
        """screen point the dive around beat b goes into / comes out of"""
        cut = min((d[0] for d in DIVES), key=lambda q: abs(q - b))
        before = b < cut
        if cut == P.C1:
            return S.project(S.Hook.cam(i), (.02, -2.0, .6)) if before else self.at("a7", b)
        return self.at("e1", b) if before else S.project(S.End.cam(i), (.6, -3.4, .8))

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
        slip = sum(a * math.exp(-(b - q) / .14) * math.cos((b - q) * 30) for q, a in ((4, 40), (17, 24), (32, 30), (48, 40), (74, 40)) if 0 <= b - q < 1.5)
        return self.f.develop(pl[0], pl[1], pl[2], i, ex=ex, slip=slip, amp=1.8, vig=.13, dirt=True)

    def light(self, b):
        """exposure: a pulse on every second beat, flashes on the big moments, the lamp flickers once when it is hit"""
        base = (1.06 if b < P.C2 else 1.12) * (1 + .045 * math.exp(-(b % 2) / .5))
        for q, a, l in FLASH:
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
    kw = dict(plates=a.plates)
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
