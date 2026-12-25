"""The film.   render.py --at 0.5,4.0,..  (seconds)   |  --draft  |  (full)   [--workers N] [--range f0,f1] [--dst name]"""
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
import tent as TN                                       # noqa: E402
from board import clamp, ease, io, out3, out5, sq_xy    # noqa: E402
from draw import _bil, BONE, H, RED, W, jit, load, text, width  # noqa: E402

BY, SQ = P.BY, P.SQ
# ---- camera: (beat, column at the middle of the screen, zoom, screen y of the board's upper edge, how it gets there) ----------------
FULL = (4.0, 1.0, BY)
KEYS = [(0, *FULL, "io"), (17.55, *FULL, "io"), (19.0, 2.8, 1.92, -330, "fall"), (19.35, 2.8, 1.95, -346, "io"), (20.9, *FULL, "io"),        # 7...Qxf6
        (28.0, *FULL, "io"), (29.0, 4.35, 1.15, BY, "io"), (30.4, 4.35, 1.17, BY, "io"), (31.8, *FULL, "io"),                                # 12...Bf5
        (33.0, *FULL, "io"), (35.15, 3.85, 1.05, BY, "io"), (36.0, 5.15, 1.88, BY + 14, "fall"), (36.95, 5.15, 1.93, BY + 16, "io"),         # 14...Qxc3+
        (38.6, *FULL, "io")]
HITS = {36: (.030, .024), 42: (.020, -.014)}            # zoom and tilt of a real hit
LIGHTS_OUT = P.DARK[0]


@jit
def _planeblur(S_, D, M):
    """average of the picture seen from several camera positions (homographies output -> picture); neighbours take other positions"""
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


@jit
def _strip(D, A, B, gap, o0, o1, n, dim):
    """whip: picture A above, B `gap` px lower, seen at the offsets o0..o1; A passes behind the words in the dark (dim)"""
    h, w = D.shape
    for y in range(h):
        q = 1 - dim * min(1.0, max(0.0, (720 - y) / 130.0))
        for x in range(w):
            a = 0.0
            for k in range(n):
                v = y + o0 + (o1 - o0) * (k + ((x * 7 + y * 3) % 8) / 8.0) / n
                j = int(v)
                if 0 <= j < h:
                    a += A[j, x] * q
                elif 0 <= j - gap < h:
                    a += B[j - gap, x]
                else:
                    a += .5 * (A[h - 1, x] * q if j < gap else B[0, x]) if j > 0 else A[0, x] * q
            D[y, x] = a / n


class Show:
    GAP = 2000

    def __init__(self, duo="duo"):
        self.b, self.f, self.t = BD.Board(), FM.Film(), TN.Tent()
        self.R, self.G, self.X, self.Y, self.U, self.V = (np.zeros((H, W), np.float32) for _ in range(6))
        self.duo_dir = P.BUILD / duo

    # ---- camera ---------------------------------------------------------------------------------------------------------------
    def cam(self, b):
        i = max(0, max(j for j, k in enumerate(KEYS) if k[0] <= max(b, 0)))
        a = KEYS[i]
        c, z, yt = a[1:4]
        if i + 1 < len(KEYS):
            n = KEYS[i + 1]
            u = clamp((b - a[0]) / (n[0] - a[0]))
            e = (.12 * u + .88 * u ** 3.2) if n[4] == "fall" else io(u, 2.3)
            c, z, yt = c + (n[1] - c) * e, z * (n[2] / z) ** e, yt + (n[3] - yt) * e
        still = ease(clamp((b - 32.6) / .5)) * (1 - ease(clamp((b - 36.5) / 2)))              # no waltz in the dark
        w = clamp((b - 6) / 3) * (1 - still) * (1 - ease(clamp((b - 41.5) / .5)))
        body = ease(clamp((b - 20.4) / 1.6))            # after the first dive the waltz gets more body, up to the darkness
        rot = (.0060 + .0052 * body) * math.sin(2 * math.pi * b / 6) * w
        x = (5.0 + 5.0 * body) * math.sin(2 * math.pi * b / 6 + .6) * w
        k, zk = 0.0, 0.0
        for q in range(6, 33):                          # a small push on every landing, more on the first beat of a bar
            d = (b - q) * P.T
            if -.04 < d < .7:
                a = (.0125 + .0125 * body if q % 3 == 0 else .0045)
                a += .006 if self.b.moves[q - 6]["cap"] is not None else 0
                zk += a * (clamp((d + .04) / .04) if d < 0 else math.exp(-d / (.12 + (.05 * body if q % 3 == 0 else 0))))
        for q, (a, r) in HITS.items():
            d = (b - q) * P.T
            if 0 <= d < .9:
                zk += a * math.exp(-d / .11)
                rot += r * math.exp(-d / .12) * math.cos(d * 42)
                x += 9 * math.exp(-d / .10) * math.sin(d * 55)
                k += 13 * math.exp(-d / .10) * math.cos(d * 47)
        d = (b - 39) * P.T
        zk += .012 * math.exp(-d / .12) if 0 <= d < .9 else 0
        z1 = z * (1 + zk)
        mid = BY + 4 * SQ                               # small pushes go to the middle of the board, dives keep to their own frame
        y1 = yt + (mid - BY) * z - (mid - BY) * z1 * 1.0
        y1 = yt if z > 1.3 else yt + (y1 - yt) * .35
        return BD.Cam(P.BX + c * SQ, BY, z1, rot, 540 + x, y1 + k)

    # ---- light ----------------------------------------------------------------------------------------------------------------
    def lamp(self, b):
        """(whole board lit 0..1, ambient, centre, radius, soft)"""
        t = P.t_of(b)
        qx, qy = self.b.queen_at(t)
        if b < LIGHTS_OUT:
            return 1.0, .05, qx, qy - 40, 120., 46.
        if b < 36:
            u = clamp((b - LIGHTS_OUT) / .28)
            return (1 - u) ** 1.6, .035, qx, qy - 42, 118., 40.
        if b < 41.6:
            return 1.0, .05, qx, qy, 120., 46.
        u = ease(clamp((b - 41.6) / .4)) * (1 - ease(clamp((b - 43.6) / 1.0)))
        x, y = BD.X0 + 5.6 * SQ, BD.Y0 + 1.9 * SQ
        return 1 - .60 * u, .52, x, y, 470., 200.

    @staticmethod
    def expo(b):
        e = 1.0
        if 6 <= b < 33:                                 # the lamp breathes with the waltz
            e += (.055 if int(b) % 3 == 0 else .015) * math.exp(-(b % 1) / .35)
        for q, a, l in ((36, 1.0, .28), (42, .60, .28), (39, .12, .3)):
            if 0 <= b - q < 3:
                e += a * math.exp(-(b - q) / l)
        return e

    # ---- pictures ---------------------------------------------------------------------------------------------------------------
    def look(self, b):
        lines, over, cr, red, fall = [], [], [], {}, 0.0
        if 28.9 <= b < 32:                              # 12...Bf5: his line to b1
            lines.append((chess.F5, chess.B1, 0, (b - 29) / .55, .85 * clamp((b - 29) / .2) * (1 - ease(clamp((b - 30.2) / 1.2))), .15))
        if b >= 39:                                     # b2 is empty: the way from a3 to the king is open
            m = clamp((b - 41.98) / .05)
            off = 1 - ease(clamp((b - 44.4) / .8))
            k = clamp((b - 39) / .25) * (.60 + .12 * math.exp(-((b - 39) % 1) / .4)) * (1 - m) + m
            hot = m * (.30 + 1.0 * math.exp(-max(0, b - 42) / .75))
            u = 1 - (b - 39) / .6                       # it opens from the king; at the mate it lies there whole
            lines.append((chess.A3, chess.C1, u, 1, k * off, hot))
            if m > 0:                                   # it ends in the king, not under him
                over.append((chess.A3, chess.C1, .74, 1, off, hot))
                lines.append((chess.F5, chess.B1, 0, (b - 41.9) / .3, off, hot))
                red = {chess.C1: .95 * m}
                for n, s in enumerate((chess.B1, chess.C2, chess.B2)):
                    a = clamp((b - 42.45 - .22 * n) / .14) * (1 - ease(clamp((b - 43.9) / .45)))
                    if a > 0:
                        cr.append((s, a))
        if b >= P.FALL[0]:
            fall = max(1e-3, (b - P.FALL[0]) / (P.FALL[1] - P.FALL[0]))
            over = []
        return dict(lines=lines, over=over, red=red, crosses=cr, fall=fall)

    def board(self, b, R, G):
        db = .30 / P.FPS / P.T                          # half the shutter
        cam, M = self.cam(b), None
        edges = [q for q in HITS if b - db < q <= b + db]
        lo, hi = (edges[0], b + db) if edges else (b - db, b + db)
        A = [self.cam(q).mat() for q in (lo, hi)]
        v = max(np.abs((A[1] - A[0]) @ [x, y, 1])[:2].max() for x, y in ((P.BX, BY), (1044, BY), (P.BX, 1650), (1044, 1650)))
        if v > 2.5:
            cs = [self.cam(lo + (hi - lo) * (k + .5) / 48) for k in range(48)]
            cam = min(cs, key=lambda q: q.z)
            M = np.array([(cam.mat() @ np.linalg.inv(q.mat())) for q in cs])
        z = 1 + .10 * (cam.z - 1)
        self.t.canvas(R, G, b, z, lo=.15, glow=.95)
        self.b.draw(R, G, P.t_of(b), cam, self.look(b))
        full, amb, x, y, rad, soft = self.lamp(b)
        BD.lightmap(R, G, cam.inv(), x, y, rad, soft, amb, full, BD.X0, BD.Y0, 8 * SQ)
        if M is not None:
            _planeblur(R, self.X, M)
            _planeblur(G, self.Y, M)
            R[:], G[:] = self.X, self.Y
        px, py = cam.pt(x, y)
        cones = [(540, BY + 330, 640, .050 * full * (1 if b < 41.6 else 1.0))]
        if full < .98 and b < 36:
            cones.append((px, py, 128 * cam.z, .115 * (1 - full)))
        self.t.air(R, G, P.t_of(b), cones)

    def duo(self, i, b, R, G):
        """the two bishops; i = frame counted from the loop point"""
        f = self.duo_dir / f"{i + 100:04d}.png"
        if not f.exists():                              # drafts: the nearest picture there is
            f = min(self.duo_dir.glob("*.png"), key=lambda q: abs(int(q.stem) - 100 - i))
        m, r, g = self._plate(str(f))
        self.t.canvas(R, G, b if i >= 0 else b - 48, 1.0, lo=.13, glow=.95)
        y = np.arange(H, dtype=np.float32)[:, None]
        k = 1 - .93 * ease(np.clip((y - 760) / 520, 0, 1))
        for D, p in ((R, r), (G, g)):
            D *= k * (1 - m)
            D += p * 1.0
        c = 1.0
        if i < 0:                                       # the lamp closes on them
            u = clamp((i + 13) / 13)
            yy, xx = self.__dict__.setdefault("_g", np.mgrid[:H, :W].astype(np.float32))
            d = np.hypot((xx - 540) / 1.0, (yy - 1180) / 1.45)
            s = 1500 + (470 - 1500) * ease(u) ** .8
            q = np.clip((s + 130 - d) / 260, 0, 1)
            q = (q * q * (3 - 2 * q)) * (1 - .30 * u) + .04
            R *= q
            G *= q
            c = 1 - .55 * u
        self.t.air(R, G, i / P.FPS, [(540, 1440, 560, .060 * c)], 1.0, m)

    @lru_cache(4)
    def _plate(self, f):
        q = load(f)
        return [cv2.resize(v, (W, H), interpolation=cv2.INTER_CUBIC) for v in q] if q[0].shape[0] != H else list(q)

    @staticmethod
    def whip(b):
        """how far the camera has gone from the bishops (0) down to the board (1)"""
        if b < 20:
            u = (b - P.DOWN[0]) / (P.DOWN[1] - P.DOWN[0])
            return io(u, 2.5) + (.012 * math.exp(-(u - 1) * 5) * math.sin((u - 1) * 9) if u > 1 else 0)
        return 1 - io((b - P.UP[0]) / (P.UP[1] - P.UP[0]), 2.5)

    def words(self, R, G, b, i):
        for b0, b1, lines in P.WORDS:
            if not b0 <= b < b1 + .6:
                continue
            for n, (y, tall, parts) in enumerate(lines):
                t0 = b0 + (.55 * n if b0 > 40 or b0 == 33.15 else .25 * n if b0 > 0 else 0)
                u = clamp((b - t0) * P.T / .11)
                a = u * (1 - ease(clamp((b - b1) / .45)))
                if a <= 0:
                    continue
                glow = 1 + .9 * math.exp(-max(0, (b - t0) * P.T) / .09) if u > 0 else 1   # a lamp that is switched on
                zoom = 1 + .05 * (1 - out3((b - t0) * P.T / .20))
                if "mate." in parts[0][0]:
                    zoom = 1 + .22 * (1 - out5((b - t0) * P.T / .22))
                w = sum(width(s, tall) for s, _ in parts)
                x = 540 - w / 2
                for s, red in parts:
                    text(R, G, s, x, y, tall, RED if red else BONE, a, glow, zoom, 540, y - tall / 2)
                    x += width(s, tall)
        b0, b1, y, tall, s = P.SMALL
        a = ease(clamp((b - b0) / .5))
        if a > 0:
            text(R, G, s, 540 - width(s, tall) / 2, y, tall, (.52, .52), a)

    def frame(self, i):
        t = (i + .5) / P.FPS
        b = P.b_of(t)
        R, G = self.R, self.G
        ex = self.expo(b)
        if P.DOWN[1] + .9 <= b < P.UP[0]:
            self.board(b, R, G)
        elif b < P.DOWN[0]:
            self.duo(i, b, R, G)
        elif b >= P.UP[1]:
            self.duo(i - P.NF, b, R, G)
        else:
            j = i if b < 20 else i - P.NF
            db = .32 / P.FPS / P.T
            o0, o1 = (self.whip(b + s * db) * self.GAP for s in (-1, 1))
            self.duo(j, b, R, G)
            A = R.copy(), G.copy()
            self.board(max(b, 0), R, G)
            n = int(min(40, max(3, abs(o1 - o0) / 9)))
            for D, p, q in ((self.U, A[0], R), (self.V, A[1], G)):
                _strip(D, p, q, self.GAP, o0, o1, n, ease(clamp((abs(o0) - 4) / 110)))
            R, G = self.U, self.V
        self.words(R, G, b, i)
        if i < 4:                                       # the lamp snaps on
            ex *= (.62, .95, 1.30, 1.12)[i]
        if i >= P.NF - 9:
            ex *= 1 - .38 * ease((i - P.NF + 9.5) / 9)
        return self.f.develop(R, G, i, ex=ex)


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
    ap.add_argument("--at")
    ap.add_argument("--name", default="s")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--range")
    ap.add_argument("--duo", default="duo")
    ap.add_argument("--dst")
    a = ap.parse_args()
    kw = dict(duo=a.duo)
    if a.at:
        (P.BUILD / "stills").mkdir(parents=True, exist_ok=True)
        _init(kw)
        for q in a.at.split(","):
            t = time.time()
            i = min(P.NF - 1, int(float(q) * P.FPS))
            f = P.BUILD / "stills" / f"{a.name}_{float(q):05.2f}.png"
            cv2.imwrite(str(f), _s.frame(i)[..., ::-1])
            print(f, "%.2f s" % (time.time() - t), flush=True)
        return
    scale = .5 if a.draft else 1
    dst = P.BUILD / (a.dst or ("draft_v.mp4" if a.draft else "full_v.mp4"))
    r0, r1 = (int(x) for x in a.range.split(",")) if a.range else (0, P.NF)
    w, h = int(W * scale), int(H * scale)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", "-",
                           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-threads", "1", "-preset", "veryfast" if a.draft else "medium",
                           "-crf", "24" if a.draft else "19", "-maxrate", "16M", "-bufsize", "48M", "-x264-params", "keyint=150:scenecut=0", "-colorspace", "bt709", "-color_primaries", "bt709",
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
