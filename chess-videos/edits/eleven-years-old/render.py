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
from draw import _bil, fit, BLACK_INK, H, KIND, RED_INK, W, aff, ink, jit, load, on_plane, sprite, text, text_on, width  # noqa: E402

OUT = P.BUILD
CHALK = (.66, .66)
RED_D = (.74, .020)                                     # red on the dark pictures
DARK = dict(white=.085, grey=.022, wall=.026, note=(664, 128))           # the board on the blackboard

# ---- type: every line stands still on the screen, 60 px from its edges, and no two letters touch (check.py) ----------------------------
K = BLACK_INK
X0, WIDE = 60, 950


def block(lines, bottom=572, wide=WIDE, most=(190, 230)):
    """two lines as large as they fit, their last baseline at bottom -> [(words, x, baseline, size, ink)]"""
    (a, ca), (b, cb) = lines
    sb = fit(b, wide, most[1])
    sa = fit(a, wide, most[0])
    return [(a, X0, bottom - round(.76 * sb + .24 * sa * any(c in a for c in "gjpqy,") + 16), sa, ca), (b, X0, bottom, sb, cb)]


# (first beat, last beat, lines); a line slides in within .7 of a beat and stands
CAPS = [
    (30.7, 38.5, block((("children say", K), ("things like that.", K)))),
    (38.5, 46.4, block((("he", K), ("meant it.", K)))),
    (61.3, 69.0, block((("at 18 he faced", K), ("the champion.", K)))),
    (69.0, 76.7, block((("seven draws", K), ("in a row.", K)))),
    (76.7, 84.3, block((("in game eleven", K), ("he pushed a pawn.", K)))),                    # 17.b6 on 77
    (98.7, 106.7, block((("then he", K), ("gave it away.", K)), wide=760)),                  # 22...Qxb6 on 99
    (106.7, 114.7, block((("it opened a road", K), ("for his rooks.", K)))),
    (114.7, 122.6, block((("two rooks,", K), ("one road.", K)), wide=720)),                  # 28.Rdb1 on 121
    (122.6, 128.6, block((("one wrong", K), ("move.", K)))),                                  # 28...Qc8 on 123
    (128.6, 999, block((("his queen", RED_INK), ("took a knight.", K)), wide=720)),         # 29.Qxc6 on 125; ends with the cut
]
RESIGNED = block((("black", K), ("resigned.", K)), most=(230, 220))
DARK1 = block((("if black", CHALK), ("takes her:", CHALK)))
DARK2 = block((("black’s queen", CHALK), ("falls.", RED_D)), most=(150, 250))
DARK_AT = 140.6
CLOSE = [("at 18 he did.", X0, 962, 104, K)]             # with the credit all that is new in the last picture
CREDIT = [("CamefromXegave", X0, 1780, 36, (3.2, 3.2)), ("undisputed title, december 2024", X0, 1830, 36, (3.2, 3.2))]
# giants behind the board: (kind, rises from beat, sinks from beat, x, px per unit)
GIANTS = [("pawn", 98.6, 105.2, 936, 370), ("rook", 114.9, 121.7, 920, 350), ("queen", 128.7, 999, 914, 250)]

# ---- camera events on the board: they arrive with a landing, hold, and pull back to the whole board -------------------------------------
# (start, arrival, leave, back, [(beat, (file, rank) from the left and top edge in squares, zoom)], tilt, a hit stops dead / a glide eases in)
# both squares of the move stay in the picture; "top": the board grows from its top edge and the words stay where they are
EVENTS = [
    (84.3, 85.0, 85.6, 87.0, [(84.3, (1.9, 4.35), 1.85)], -.020, "hit"),               # 19.Bxc5 from a3
    (94.1, 95.0, 95.1, 95.95, [(94.2, (3.4, 1.7), 1.75)], -.016, "glide"),              # 21...Rd7 from d8
    (98.2, 99.0, 99.1, 99.95, [(98.4, (1.9, 2.45), 1.30)], .0, "hit top"),            # 22...Qxb6 from c5
    (103.9, 105.0, 105.15, 106.0, [(104.4, (1.5, 3.5), 1.20)], .0, "hit top"),         # 24.Rb5 from b1
    (124.4, 125.0, 126.6, 128.4, [(124.4, (3.2, 2.45), 1.22)], .0, "hit top"),        # 29.Qxc6 from e4
]
TALLY_AT = [48.4 + 8.6 * k / 16 for k in range(17)]     # the last of the seventeen strokes on the beat where the drums come back
MID = (P.TALLY[1], P.C1)                          # the middle of the game: busier camera, more light
FIRST2 = 6                                              # first landing after the second picture
HARD = P.LAND.index(101)                                # from here on the drums hit harder

# ---- dives: the camera falls into a white piece and comes out of it in the next picture; the light is stopped down on the way ---------
# (beat of the cut, beats before, beats after)
DIVES = [(P.HOOK[1], .92, 1.25), (P.TALLY[0], .75, 1.1), (P.TALLY[1], .85, 1.25), (P.C3, .60, 1.2)]


FLAT = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, 1]])          # the screen as a plane


@lru_cache(None)
def silhouette(kind, ppu=360, soft=.030):
    """the outline of a piece seen from the front, softened: its shadow on the wall -> (mask, x of the axis, y of the foot, px per unit)"""
    f = open(P.MODEL / f"mesh/{kind}.ply", "rb")
    n = 0
    while True:
        s = f.readline().decode().strip()
        if s.startswith("element vertex"):
            n = int(s.split()[-1])
        if s == "end_header":
            break
    v = np.frombuffer(f.read(n * 24), "<f4").reshape(n, 6)[:, :3]
    m = 60
    h, w = int(v[:, 2].max() * ppu) + 2 * m, int(1.0 * ppu) + 2 * m
    a = np.zeros((h, w), np.float32)
    lo, hi = np.full(h, 1e9), np.full(h, -1e9)
    y = np.clip((h - m - v[:, 2] * ppu).astype(int), 0, h - 1)
    np.minimum.at(lo, y, v[:, 0])
    np.maximum.at(hi, y, v[:, 0])
    ok = np.flatnonzero(hi > lo)
    lo, hi = np.interp(np.arange(h), ok, lo[ok]), np.interp(np.arange(h), ok, hi[ok])
    for q in range(ok[0], h):
        a[q, int(w / 2 + lo[q] * ppu):int(w / 2 + hi[q] * ppu) + 1] = 1
    return np.ascontiguousarray(cv2.GaussianBlur(a, (0, 0), soft * ppu)), w / 2, h - m, ppu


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
    return cutout(kind, "white", yaw=0, pitch=3, lens=120, light="studio", size=1100, aspect=.86 if kind == "pawn" else .8, meta=True)


class Show:
    def __init__(self, plates="plates"):
        self.b, self.f = BD.Board(), FM.Film()
        self.R, self.G, self.X, self.Y = (np.zeros((H, W), np.float32) for _ in range(4))
        self.none = np.zeros((H, W), np.float32)
        self.plates = plates
        self.g = {}
        for k in ("pawn", "rook", "queen"):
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
        """picture at frame i; between two rendered pictures both are moved and mixed"""
        if shot not in self.__dict__.setdefault("_have", {}):
            self._have[shot] = sorted(int(x.name[:5]) for x in (OUT / self.plates / shot).glob("?????.png"))
        q = self._have[shot]
        a, b = max([v for v in q if v <= i], default=q[0]), min([v for v in q if v >= i], default=q[-1])
        if a == b or b - a > 9:
            return *self._load(shot, a if i - a <= b - i else b, tag), i
        if shot != "Queen":
            return *self.between(getattr(S, shot), i, a, b, tag), i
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

    def between(self, sh, i, a, b, tag):
        """frame i from the rendered frames a and b: wall, floor and piece are moved as three planes with the known cameras, then mixed"""
        name, c = sh.__name__, sh.cam(i)
        u = (i - a) / (b - a)
        (xa, ya), (xb, yb) = S.project(c, (-3, 0, 0)), S.project(c, (3, 0, 0))
        line = ya + (np.arange(W, dtype=np.float32) + .5 - xa) * (yb - ya) / (xb - xa)
        up = np.clip(line[None] - np.arange(H, dtype=np.float32)[:, None], 0, 1)
        C = np.array([[1, 0, .5], [0, 1, .5], [0, 0, 1.0]])                                 # pixel centres
        to = lambda P1, P0: np.linalg.inv(C) @ P1 @ np.linalg.inv(P0) @ C                      # from the picture seen by P0 to the one seen by P1
        warp = lambda im, M: cv2.warpPerspective(im, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        bg, wt, fg, al = 0, 1e-6, 0, 0
        for f, w in ((a, 1 - u), (b, u)):
            l, _ = self._load(name, f, tag)
            m = self._load(name, f, "")[1]
            q = sh.cam(f)
            free = np.ones_like(l) if tag == "e" else 1 - np.clip(cv2.dilate(m, np.ones((7, 7), np.uint8)) * 1.02, 0, 1)
            for P1, P0, k in ((S.plane(c, 0.0), S.plane(q, 0.0), up), (self.ground(c), self.ground(q), 1 - up)):
                M = to(P1, P0)
                v = warp(free, M) * k * w
                bg = bg + warp(l, M) * v
                wt = wt + v
            if tag != "e":
                M = to(S.plane(c, sh.PY), S.plane(q, sh.PY))
                fg = fg + warp(l * m, M) * w
                al = al + warp(m, M) * w
        bg = bg / wt
        if tag == "e":
            return bg.astype(np.float32), None
        hole = wt < .02                                 # hidden in both: right behind the edge of the piece
        if hole.any():
            soft = cv2.GaussianBlur(np.where(hole, 0, bg).astype(np.float32), (0, 0), 6) / np.maximum(cv2.GaussianBlur((~hole).astype(np.float32), (0, 0), 6), 1e-3)
            bg = np.where(hole, soft, bg)
        return (bg * (1 - al) + fg).astype(np.float32), (al.astype(np.float32) if not tag else None)

    @staticmethod
    def ground(c):
        """homography: (x, y) on the floor -> screen px"""
        o, r, u, f, k = S.frame(c)
        cols = [[e @ r * k + e @ f * W / 2, -(e @ u) * k + e @ f * H / 2, e @ f] for e in (np.array([1., 0, 0]), np.array([0, 1., 0]), -o)]
        return np.array(cols).T

    @staticmethod
    def slide(b, b0, b1, side, come=.70, go=.45):
        """x offset of a line and its speed in px per frame: thrown in, stands still, thrown out"""
        def x(q):
            u, v = (q - b0) / come, (q - (b1 - go)) / go
            return side * (1150 * (1 - out5(u)) * (u < 1) - (1150 * clamp(v) ** 3 if v > 0 else 0))
        return x(b), (x(b + .05) - x(b - .05)) / .10 / P.T / P.FPS

    def words(self, R, G, items, occ=None, dx=(0, 0), vx=(0, 0), over=0, alpha=1.0, **kw):
        """lines (words, x, baseline, size, ink) flat on the screen"""
        for n, (s, x, y, size, col) in enumerate(items):
            i = n % len(dx)
            text_on(R, G, s, FLAT, x + dx[i], -y, size, self.none if occ is None else occ, col, alpha=alpha, vx=vx[i], px=int(size), over=over, **kw)

    # ---- the board -----------------------------------------------------------------------------------------------------------
    def base(self, b):
        t = P.t_of(b)
        z, x, y, kick = 1.0, 0.0, 0.0, 0.0
        for i, m in enumerate(self.b.moves):            # every landing gives the camera a small push
            d = t - self.b.t[i]
            if -.05 < d < .8:
                a = .018 if m["cap"] is not None else .007
                a = max(a, .015) if i >= HARD else a    # the drums hit harder
                a = {HARD - 1: .020, HARD: .034, HARD + 2: .026, P.LASTPLY - 2: .022, P.LASTPLY - 1: .026, P.LASTPLY: .050}.get(i, a)
                k = a * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .13))
                z += k
                fx, fy = BD.sq_xy(m["b"])
                x += (fx - 540) * k * 1.6
                y += (fy - BD.Y0 - 488) * k * 1.6
                if i >= HARD:                             # and tilts it, left and right in turn
                    kick += (-1) ** i * .0125 * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .15))
        if b < P.C1:
            seg = [(30, 47, 1.0, 1.02), (61, 135, 1.0, 1.02)]
            for q0, q1, z0, z1 in seg:
                if q0 <= b < q1:
                    z *= z0 + (z1 - z0) * (b - q0) / (q1 - q0)
        else:
            z *= 1.02
        rot = .0055 * math.sin(2 * math.pi * (b - 38) / 23.0) + kick
        x += 7 * math.sin(2 * math.pi * (b - 38) / 17.0)
        dy = 0.0
        if MID[0] <= b < MID[1]:                        # every landing also moves the frame on, quickly, to a new place
            for i, t0 in enumerate(self.b.t[FIRST2:P.LASTPLY], FIRST2):
                u = (t - t0 + .10) / .30
                if u > 0:
                    w = 1.0 if i >= HARD else .55
                    n, m = self.place(i), self.place(i - 1) if i > FIRST2 else (0, 0, 0, 0)
                    e = ease(min(1.0, u)) * w
                    x += (n[0] - m[0]) * e
                    dy += (n[1] - m[1]) * e
                    z += (n[2] - m[2]) * e
                    rot += (n[3] - m[3]) * e
            k = 1 - ease(clamp((b - 126.0) / 1.5))       # quiet again for the queen's move
            f = ease(clamp((b - MID[0] - .4) / 1.5))
            x, dy, z, rot = x * (k * f + (1 - k * f) * .4), dy * k * f, 1 + (z - 1) * (.35 + .65 * f), rot * f
        # the board's centre stays put: zoom about it
        x, dy = .55 * x, .40 * dy                       # the words stand still, so the board must not swing much under them
        return BD.Cam(540 + x, BD.Y0 + 488 + y, z, rot, 540, BD.Y0 + 488 + dy)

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
                g.lx = (np.linalg.inv(g.mat()) @ [540, g.py, 1])[0]
                return g
        return c

    @staticmethod
    def on_top(b):
        """an event is on in which only the board moves, not the wall behind it"""
        return any(e[0] <= b < e[3] and e[6] == "hit top" for e in EVENTS)

    def back(self, b):
        def f(R, G, cam):
            still = BD.Cam()
            for b0, b1, items in CAPS:
                if b0 <= b < b1 and b < P.C1:
                    q = [self.slide(b, b0, b1, sd) for sd in (1, -1)]
                    self.words(R, G, items, dx=[v[0] for v in q], vx=[v[1] for v in q])
            if b >= P.C2:
                self.words(R, G, RESIGNED)
            for kind, b0, b1, x, size in GIANTS:
                if b0 <= b < b1 + 1.4 and b < P.C1:
                    P_, A, fx, fy, U = self.g[kind]
                    up = out3((b - b0) / 1.3) * (1 - in3((b - b1) / 1.3))
                    s = size / U
                    sx, sy = still.pt(x, 1216 - 520 * up)
                    ink(R, G, self._soft(kind), aff(s, s, sx + 30, sy + 12, 0, ox=fx, oy=fy), .30, .05, .05, H, 0)
                    sprite(R, G, P_, A, aff(s, s, sx, sy, 0, ox=fx, oy=fy), 1.0, .86, H)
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
            if self.on_top(b) or any(c[0] - .1 <= b < c[1] for c in CAPS):                          # the wall and its words stand still
                k = np.clip((np.arange(H, dtype=np.float32)[:, None] - 575) / 40, 0, 1)
                self.Y *= k
                self.Y += G * (1 - k)
            if b < P.KEY:
                self.X[:] = self.Y
            else:
                _planeblur(R, self.X, M)
            R[:], G[:] = self.X, self.Y
        # the light of the window wanders over wall and board
        u = b - 38
        if MID[0] <= b < MID[1]:
            C = np.diag([.25, .25, 1.0]) @ self.cam(b).mat() @ np.array([[2.48, 0, -1500 + 30 * (b - 62)], [0, 2.48, -640 + 10 * (b - 62)], [0, 0, 1.0]])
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

    # ---- if black takes her: the same board with the light out ---------------------------------------------------------------------------
    def dark(self, b):
        R, G = self.R, self.G
        cam = self.cam(b)

        def back(R, G, cam):
            if b < DARK_AT:
                self.words(R, G, DARK1, over=1)
            else:
                q = [self.slide(b, DARK_AT, 999, sd, come=.6) for sd in (-1, 1)]
                self.words(R, G, DARK2, over=1, dx=[v[0] for v in q], vx=[v[1] for v in q])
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

    def shadowed(self, c, l, m, E, sh, grow, depth):
        """the wall of a picture without the piece's own shadow, and on it the shadow of another piece"""
        kind, size = sh.SHADOW
        A, ax, foot, ppu = silhouette(kind)
        T, U = np.ones((H, W), np.float32), np.ones((H, W), np.float32)
        x = S.shadow_foot(sh.KEY, sh.PX, sh.PY)
        on_plane(T, U, A, S.plane(c, 0.0), ppu / (size * grow), x, 0.0, self.none, ax, foot, 1.0, (1 - depth, 1 - depth))
        (xa, ya), (xb, yb) = S.project(c, (-3, 0, 0)), S.project(c, (3, 0, 0))          # the line where wall and floor meet
        y = ya + (np.arange(W, dtype=np.float32) + .5 - xa) * (yb - ya) / (xb - xa)
        k = np.clip(y[None] - np.arange(H, dtype=np.float32)[:, None], 0, 1)
        return l * (1 - k) + k * (l * m + E * T * (1 - m)), k

    @staticmethod
    @lru_cache(None)
    def quote():
        """his sentence, the same in the first and in the last picture"""
        a, b, c, d = fit("“i want to become", WIDE, 200), fit("the youngest", WIDE, 200), fit("world chess", WIDE, 176), fit("champion.”", WIDE, 180)
        y1 = 208
        y2 = y1 + round(.76 * b + 20)
        y3 = y2 + round(.23 * b + .76 * c + 10)
        y4 = y3 + round(.76 * d + 20)
        return [("“i want to become", X0, y1, a, K), ("the ", X0, y2, b, K), ("youngest", X0 + width("the youngest", b) - width("youngest", b), y2, b, RED_INK), ("world chess", X0, y3, c, K),
                ("champion.”", X0, y4, d, K), ("gukesh, age 11, as reported", X0 + 4, y4 + round(.23 * d + 62), 56, K)]

    def hook(self, i, b):
        l, m, i = self.plate("Hook", i)
        E, _, _ = self.plate("Hook", i, "e")
        l, _ = self.shadowed(S.Hook.cam(i), l, m, E, S.Hook, 1 + .008 * (b - P.HOOK[0]), .88)
        self.R[:], self.G[:] = l, l
        self.words(self.R, self.G, self.quote(), m)

    @lru_cache(None)
    def strokes(self):
        """seventeen chalk strokes, one mask each, on one piece of the blackboard; (px per unit, x of the left edge, z of the upper edge)"""
        import skia
        ppu, w, h = 420, 3.3, 1.5
        g = chalk.grain((int(h * ppu), int(w * ppu)), 9, .42, 1.0)
        r = np.random.default_rng(3)
        out = []
        for k in range(17):
            q, n = divmod(k, 5)
            x0 = .20 + q * .740
            p = [(x0 + n * .150 + r.normal(0, .010), .22 + r.normal(0, .015)), (x0 + n * .150 + r.normal(0, .012), 1.00 + r.normal(0, .02))] if n < 4 else [(x0 - .10, .86), (x0 + .56, .34)]
            p = np.array(p) * ppu
            p = p[0] + (p[1] - p[0]) * np.linspace(0, 1, 14)[:, None]
            sf = skia.Surface.MakeRasterN32Premul(int(w * ppu), int(h * ppu))
            sf.getCanvas().drawPath(chalk.hand.path_of(chalk.hand.wobble(p, 2.6, 40 + k, 40)), skia.Paint(AntiAlias=True, Color=skia.ColorWHITE, StrokeWidth=.040 * ppu, Style=skia.Paint.kStroke_Style, StrokeCap=skia.Paint.kRound_Cap))
            a = cv2.GaussianBlur(sf.makeImageSnapshot().toarray()[..., 3].astype(np.float32) / 255, (0, 0), .9)
            out.append(np.clip(a * g * 1.25, 0, 1).astype(np.float32))
        return out, ppu

    def tally(self, i, b):
        l, m, i = self.plate("Tally", i)
        R, G = self.R, self.G
        R[:], G[:] = l, l
        c = S.Tally.cam(i)
        F = S.plane(c, S.Tally.BY)
        ms, ppu = self.strokes()
        done = np.zeros_like(ms[0])
        for k, a in enumerate(ms):
            u = clamp((b - TALLY_AT[k] + .22) / .22)
            if u >= 1:
                np.maximum(done, a, out=done)
            elif u > 0:                                 # the stroke on its way down
                y = np.arange(a.shape[0], dtype=np.float32)[:, None] / ppu
                np.maximum(done, a * np.clip((.20 + .84 * u - y) / .03, 0, 1), out=done)
        on_plane(R, G, np.ascontiguousarray(done), F, ppu, -1.37, 2.28, m, 0, 0, 1.0, (.62, .62), 1)
        for n, (item, b0) in enumerate(zip(self.missed(), (46.75, 47.4, 48.05, 52.6))):
            if b >= b0:
                dx, vx = self.slide(b, b0, 999, (1, -1)[n % 2])
                self.words(R, G, [item], m, dx=(dx,), vx=(vx,))

    @staticmethod
    @lru_cache(None)
    def missed():
        a, b, c, d = "at 12 he missed", "the record for", "youngest grandmaster", "by 17 days."
        s = [fit(a, WIDE, 200), fit(b, WIDE, 150), fit(c, WIDE, 200), fit(d, WIDE, 184)]
        y = [196]
        for k in (1, 2, 3):
            y.append(y[-1] + round(.76 * s[k] + 16 + (.23 * s[2] if k == 3 else 0)))
        return [(t, X0, v, z, K) for t, v, z in zip((a, b, c, d), y, s)]

    def last(self, i, b):
        l, m, i = self.plate("Last", i)
        E, _, _ = self.plate("Last", i, "e")
        s, _, _ = self.plate("Last", i, "s")
        c = S.Last.cam(i)
        l, _ = self.shadowed(c, l, m, E, S.Last, 1.0, .93)
        T, U = np.ones((H, W), np.float32), np.ones((H, W), np.float32)
        self.words(T, U, self.quote(), m)
        a = ease(clamp((b - P.C3 - .9) / .6))
        self.words(T, U, CLOSE, m, alpha=a)
        V = np.ones((H, W), np.float32)
        self.words(V, V.copy(), CREDIT, over=1, alpha=ease(clamp((b - P.C3 - 1.2) / .8)), wght=640, track=-.02)
        T *= V
        U *= V
        warm = ease(clamp((b - P.C3 - .3) / 2.4))           # the only colour in the film
        warm *= 1 - ease(clamp((b - P.B1 + 1.9) / 1.7))     # gone again when the first picture follows
        k0, s0 = np.array([.98, .98, .98]), np.array([.86, .86, .86])
        k1, s1 = np.array([1.38, .80, .37]), np.array([.80, .74, .80])
        a, d = k0 + (k1 - k0) * warm, s0 + (s1 - s0) * warm
        sun = .05 + .95 * ease(clamp((b - P.C3 + .6) / 1.8))                             # the evening sun comes through the window
        sky = 1.45 - .50 * ease(clamp((b - P.C3 + .6) / 1.8))
        pl = [(l * a[j] * 1.32 * sun + s * d[j] * sky * .75) * (T if j == 0 else U) for j in range(3)]
        return pl

    # ---- one frame ---------------------------------------------------------------------------------------------------------------
    def picture(self, i, b):
        """linear planes of the scene that is on at beat b"""
        if b < P.HOOK[1]:
            self.hook(i, b)
        elif b < P.TALLY[0]:
            self.board(b)
        elif b < P.TALLY[1]:
            self.tally(i, b)
        elif P.C1 <= b < P.C2:
            self.dark(b)
        elif b < P.C3:
            self.board(b)
        else:
            return self.last(i, b)
        return [self.R, self.G, self.G]

    def target(self, b):
        """screen point the dive around beat b goes into / comes out of"""
        cut = min((d[0] for d in DIVES), key=lambda q: abs(q - b))
        import chess
        pic = lambda sh, z: S.project(sh.cam(int(P.f_of(b))), (sh.PX, sh.PY, z))
        if (cut in (P.HOOK[1], P.TALLY[1])) == (b < cut):
            return pic(S.Hook if cut == P.HOOK[1] else S.Tally if cut != P.C3 else S.Last, .62)
        if cut == P.C3:
            return self.at(chess.G1, b) if b < cut else pic(S.Last, 1.0)
        return self.at(chess.B5, b)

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
                ex *= 1 - .66 * clamp((e - .30) / .55)       # stopped down: the white of the piece stays grey
        ex *= self.light(b)
        slip = sum(a * math.exp(-(b - q) / .16) for q, a in ((57, 30), (101, 46), (125, 30)) if 0 <= b - q < 2)       # the film jumps in the gate
        im = self.f.develop(pl[0], pl[1], pl[2], i, ex=ex, slip=slip)
        return im

    def light(self, b):
        """exposure: base of the scene, pulse on the snare (odd beats), flashes on the big moments"""
        base = 1.16 if b < P.HOOK[1] else 1.06 if b < P.TALLY[0] else 1.16 if b < P.TALLY[1] else 1.0 if P.C1 <= b < P.C2 else 1.06 if b < P.C3 else 1.0
        d = (b - 1) % 2
        k = .05 if b < P.TALLY[1] else .08 if 101 <= b < P.C1 else .04
        base *= 1 + k * math.exp(-d / .42) if b < P.C3 else 1
        for q, a, l in ((57, .15, .45), (101, .22, .45), (125, .30, .40)):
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
                           *(["-crf", "24"] if a.draft else ["-b:v", "9500k"]), "-threads", "2", "-maxrate", "12M", "-bufsize", "18M", "-x264-params", "keyint=150:scenecut=0", "-colorspace", "bt709", "-color_primaries", "bt709",
                           "-color_trc", "bt709", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
    t = time.time()
    jobs = [(i, scale) for i in range(r0, r1)]
    pool = mp.Pool(a.workers, _init, (kw,)) if a.workers > 1 else None         # one worker: no pool, so that a killed process ends with an error instead of waiting for ever
    if pool is None:
        _init(kw)
    for n, q in enumerate(pool.imap(_one, jobs, chunksize=6) if pool else map(_one, jobs)):
        ff.stdin.write(q)
        if n % 60 == 59:
            print(r0 + n + 1, "/", r1, f"{(n + 1) / (time.time() - t):.1f} fps", flush=True)
    if pool:
        pool.terminate()
    ff.stdin.close()
    assert ff.wait() == 0
    print("done", dst, f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
