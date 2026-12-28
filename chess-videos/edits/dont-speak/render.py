"""The edit: scenes, type, dives.   render.py --beats 0,7.6,..   |  --draft  |  (full)   [--workers N] [--range f0,f1]"""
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
FLAT = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]])       # plane (x, z) = screen (x, -y)
CHALK = (.66, .66)
DARK = dict(white=.085, grey=.022, wall=.026, note=(560, 118))           # the board on the blackboard

# ---- the words: every line slides in fast and then stands perfectly still (no camera touches it) until it is thrown out or the picture is cut
# (scene, first beat, last beat, thrown out at the end?, [(words, x, baseline, largest size, ink, side it comes from, beats after the first one)])
LEFT, WIDE = 64, 940                                    # left edge of the type and its largest width: 60 px of margin and more
SCRIPT = [
    ("hook", -9, 4, False, [("rubinstein gave", LEFT, 248, 226, BLACK_INK, 0, 0), ("his queen.", LEFT, 480, 240, RED_INK, 0, 0), ("then a rook.", LEFT, 700, 226, BLACK_INK, 0, 0)]),
    ("hook", -9, 4, False, [("akiba rubinstein, 1907", LEFT + 6, 784, 44, BLACK_INK, 0, 0)]),
    ("shy", 4.1, 8, False, [("he was a shy man.", LEFT, 236, 226, BLACK_INK, 1, 0), ("he let the pieces talk.", LEFT, 400, 226, BLACK_INK, -1, .3)]),
    ("board", 8.06, 11.8, True, [("he learned chess late,", LEFT, 342, 200, BLACK_INK, 1, 0), ("as a teenager.", LEFT, 520, 200, BLACK_INK, -1, .3)]),
    ("board", 11.95, 14.85, True, [("he gave up", LEFT, 324, 200, BLACK_INK, 1, 0), ("his studies to play.", LEFT, 516, 200, BLACK_INK, -1, .3)]),
    ("board", 14.95, 17.85, True, [("lodz, 1907.", LEFT, 324, 200, BLACK_INK, 1, 0), ("he played black.", LEFT, 516, 200, BLACK_INK, -1, .2)]),
    ("board", 17.95, 21.1, True, [("his bishops aimed", LEFT, 342, 200, BLACK_INK, 1, 0), ("at the white king.", LEFT, 520, 200, BLACK_INK, -1, .2)]),
    ("board", 21.2, 23.92, True, [("his queen", LEFT, 324, 200, BLACK_INK, 1, 0), ("came closer.", LEFT, 516, 200, BLACK_INK, -1, 0)]),
    ("board", 23.95, 27.7, True, [("he gave", LEFT, 340, 150, BLACK_INK, 1, 0), ("his queen.", LEFT, 524, 150, RED_INK, -1, 0)]),
    ("board", 27.95, 31.7, True, [("then", LEFT, 340, 200, BLACK_INK, 1, 0), ("a rook.", LEFT, 524, 180, RED_INK, -1, 0)]),
    ("board", P.KEY - .05, P.C1, False, [("white", LEFT, 236, 226, BLACK_INK, 1, 0), ("resigned.", LEFT, 422, 220, BLACK_INK, -1, 0), ("mate was coming.", LEFT + 4, 560, 84, BLACK_INK, 1, .2)]),
    ("dark", P.C1 + .10, P.C2, False, [("if the queen takes:", LEFT, 300, 150, CHALK, 1, 0)]),
    ("dark", P.GHOST[1], P.C2, False, [("mate.", LEFT, 530, 280, (.74, .020), 1, 0)]),
    ("last", P.C2, P.C3, False, [("he was quiet.", LEFT + 6, 330, 200, BLACK_INK, 0, 0), ("the board was not.", LEFT + 6, 520, 200, BLACK_INK, 0, .1)]),
    ("last", P.C2 + .1, P.C3, False, [("CamefromXegave", LEFT + 8, 1764, 36, (.10, .10), 0, 0)]),
]
COME, GO = .28, .28                                     # beats: about .22 s


@lru_cache(None)
def fit(s, size):
    """the size at which the line is at most WIDE"""
    return int(min(size, size * WIDE / width(s, size)))


def words(scene, b):
    """lines on screen at beat b: (words, x, baseline, size, ink, px per frame, opacity)"""
    out = []
    for sc, b0, b1, thrown, lines in SCRIPT:
        if sc != scene:
            continue
        for s, x, y, size, col, side, late in lines:
            def at(q):
                far = 1250.0 * (1 - out5((q - b0 - late) / COME)) if side else 0.0
                v = (q - (b1 - GO)) / GO
                return (side or 1) * (far - (1300.0 * clamp(v) ** 3 if thrown else 0.0))
            if b0 + late <= b < b1:
                e = 1.0 if side or b0 < 0 else ease(clamp((b - b0 - late) / .25))
                out.append((s, x + at(b), y, fit(s, size), col, (at(b + .04) - at(b - .04)) / .08 / P.T / P.FPS, e))
    return out


# giants behind the board: the piece that is given: (kind, rises from beat, tips on beat, x, px per unit)
GIANTS = [("queen", 23.6, 27.3, 890, 262), ("rook", 27.8, 31.3, 890, 312)]

# ---- camera events on the board: they arrive with a landing, hold, and pull back to the whole board -------------------------------------
# (start, arrival, leave, back, [(beat, (file, rank) from Black's left and from the top, zoom)], tilt, a hit stops dead; "top": the wall and its words stand still)
EVENTS = [
    (10.59, 11.00, 11.16, 11.60, [(10.59, (2.75, 3.5), 1.50)], .0, "hit top"),                # 16.Nxe5
    (17.59, 18.00, 18.18, 18.65, [(17.59, (3.9, 3.5), 1.17)], .0, "hit top"),                 # 19...Bb6+: the bishop and the king it checks
    (19.59, 20.00, 20.18, 20.62, [(19.59, (2.85, 3.5), 1.52)], .0, "hit top"),                # 20...Ng4
    (21.59, 22.00, 22.18, 22.62, [(21.59, (2.75, 3.5), 1.30)], .0, "hit top"),                # 21...Qh4
    (23.59, 24.00, 24.16, 24.55, [(23.59, (3.55, 3.5), 1.20)], .0, "hit top"),                # 22...Rxc3, the queen stays where she is
    (25.59, 26.00, 26.35, 26.90, [(25.59, (2.52, 2.45), 1.62)], .0, "hit top"),               # 23.gxh4
    (27.59, 28.00, 28.14, 28.52, [(27.59, (3.55, 3.5), 1.20)], .0, "hit top"),                # 23...Rd2
    (28.59, 29.00, 29.30, 29.85, [(28.59, (3.1, 2.45), 1.55)], .0, "hit top"),                # 24.Qxd2
]

MID = (P.SHY[1], P.C1)                                  # the game: busier camera, more light

# ---- dives: the camera falls into a black piece and comes out of it in the next picture ------------------------------------------------
# (beat of the cut, beats before, beats after)
DIVES = [(P.HOOK[1], .40, .42), (P.SHY[1], .36, .42), (P.C1, .32, .44), (P.C2, .22, .40), (P.C3, .36, .25)]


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
    return cutout(kind, "black", yaw=0, pitch=3, lens=120, light="studio", size=1100, aspect=.8, meta=True)


class Show:
    def __init__(self, plates="plates"):
        self.b, self.f = BD.Board(), FM.Film()
        self.R, self.G, self.X, self.Y = (np.zeros((H, W), np.float32) for _ in range(4))
        self.none = np.zeros((H, W), np.float32)
        self.plates = plates
        self.g = {}
        for k in ("queen", "rook"):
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

    def put(self, scene, b, occ=None, over=False):
        """the words of a scene, straight on the screen; occ = matte of what stands in front of them"""
        for s, x, y, size, col, vx, e in words(scene, b):
            if occ is None:
                text(self.R, self.G, s, x, y, size, col, alpha=e, vx=vx, over=over)
            else:
                text_on(self.R, self.G, s, FLAT, x, -y, size, occ, col, alpha=e, vx=vx)

    # ---- the board -----------------------------------------------------------------------------------------------------------
    def base(self, b):
        t = P.t_of(b)
        z, x, y, kick = 1.0, 0.0, 0.0, 0.0
        for i, m in enumerate(self.b.moves):            # every landing gives the camera a small push
            d = t - self.b.t[i]
            if -.05 < d < .8:
                a = .018 if m["cap"] is not None else .007
                a = max(a, .011) if i > 7 else a
                a = {P.RC3: .035, P.GXH: .055, P.RD2: .035, P.QXD: .070, P.BXE: .040, P.KEY: .055}.get(m["land"], a)
                k = a * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .13))
                z += k
                fx, fy = BD.sq_xy(m["b"])
                x += (fx - 540) * k * 1.6
                y += (fy - BD.Y0 - 488) * k * 1.6
                if m["land"] >= P.RC3:                             # and tilts it, left and right in turn
                    kick += (-1) ** i * .0125 * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .15))
        q = min(b, P.KEY)                               # the camera does not drift any more once the last move is on the board
        if b < P.DARK[0]:
            seg = [(8, 12, 1.0, 1.035), (12, 15, 1.0, 1.03), (15, 18, 1.0, 1.03), (18, 24, 1.0, 1.04), (24, 34, 1.0, 1.035)]
            for q0, q1, z0, z1 in seg:
                if q0 <= b < q1:
                    z *= z0 + (z1 - z0) * (b - q0) / (q1 - q0)
        else:
            z = 1.0 + .03 * ease(clamp((b - P.DARK[0]) / (P.GHOST[1] - P.DARK[0])))
            kick = x = y = 0.0
        still = 1 - ease(clamp((b - P.KEY) / .40)) if b < P.DARK[0] else 0.0
        if P.KEY < b < P.DARK[0]:                       # the blow of the last move dies out within .9 beats
            x, y, kick, z = x * still, y * still, kick * still, 1 + (z - 1) * still
        rot = .0055 * math.sin(2 * math.pi * (q - 5) / 9) * still + kick
        x += 7 * math.sin(2 * math.pi * (q - 5) / 6.6) * still
        dy = 0.0
        if MID[0] <= b < MID[1]:                        # every landing also moves the frame on, quickly, to a new place
            for i, t0 in enumerate(self.b.t[P.FREE:P.KEYI], P.FREE):
                u = (t - t0 + .10) / .30
                if u > 0:
                    w = 1.0 if i >= 9 else .7
                    n, m = self.place(i), self.place(i - 1) if i > P.FREE else (0, 0, 0, 0)
                    e = ease(min(1.0, u)) * w
                    x += (n[0] - m[0]) * e
                    dy += (n[1] - m[1]) * e
                    z += (n[2] - m[2]) * e
                    rot += (n[3] - m[3]) * e
            k = 1 - ease(clamp((b - P.KEY + .98) / .32))       # quiet again for the queen's move
            f = ease(clamp((b - MID[0] - .3) / .6))
            x, dy, z, rot = x * k * f, dy * k * f, 1 + (z - 1) * (.35 + .65 * f), ((rot - kick) * k + kick) * f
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
                    e = 1 + (.07 * math.exp(-(b - b1) / .078) * math.sin((b - b1) * 28.2) if kind[:3] == "hit" else 0)
                else:
                    e = 1 - io((b - b2) / (b3 - b2), 2.5)
                (k0, sq, z1) = keys[0]
                if len(keys) > 1:                       # the event itself travels
                    k1, s2, z2 = keys[1]
                    w = ease(clamp((b - k0) / (k1 - k0)))
                    sq, z1 = (sq[0] + (s2[0] - sq[0]) * w, sq[1] + (s2[1] - sq[1]) * w), z1 * (z2 / z1) ** w
                z1 *= 1 + .07 * max(0.0, b - b1)       # never still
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
            self.put("board", b)
            cam = BD.Cam()                              # what stands on the wall does not move with the board
            for kind, b0, b1, x, size in GIANTS:
                if b0 <= b < b1 + .75:
                    P_, A, fx, fy, U = self.g[kind]
                    up = out3((b - b0) / .56)
                    v = max(0.0, (b - b1) / .5)
                    rot = -1.62 * min(1, v) ** 2.2                                   # falls over the word, then sinks behind the board
                    s = size / U * cam.z
                    sx, sy = cam.pt(x, 1190 - 520 * up + 260 * max(0, v - .55) ** 1.6)
                    ink(R, G, self._soft(kind), aff(s, s, sx + 30, sy + 12, rot, ox=fx, oy=fy), .30, .05, .05, H, 0)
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
            if v > 2.5 and any(e[0] <= b < e[3] for e in EVENTS):                                 # draw the widest view of the shutter time and mix all its positions
                cs = [self.cam(max(MID[0], min(MID[1] - 1e-3, b - db + 2 * db * (k + .5) / 64))) for k in range(64)]
                cam = min(cs, key=lambda q: q.z)
                M = np.array([cam.mat() @ np.linalg.inv(q.mat()) for q in cs])
        R, G = self.R, self.G
        self.b.draw(R, G, P.t_of(b), cam, self.back(b))
        if M is not None:
            _planeblur(G, self.Y, M)
            if self.on_top(b):                          # the wall and its words stand still
                k = np.clip((np.arange(H, dtype=np.float32)[:, None] - 566) / 40, 0, 1)
                self.Y *= k
                self.Y += G * (1 - k)
            if b < 18:                                  # nothing red yet
                self.X[:] = self.Y
            else:
                _planeblur(R, self.X, M)
                if self.on_top(b):                      # the red words as well
                    self.X *= k
                    self.X += R * (1 - k)
            R[:], G[:] = self.X, self.Y
        # the light of the window wanders over wall and board
        u = (b - 5) * 1.6
        if MID[0] <= b < MID[1]:
            C = np.diag([.25, .25, 1.0]) @ self.cam(b).mat() @ np.array([[2.48, 0, -1500 + 86 * (b - 8)], [0, 2.48, -640 + 30 * (b - 8)], [0, 0, 1.0]])
            w = cv2.warpAffine(self._window(), C[:2].astype(np.float32), (W // 4, H // 4), borderValue=0)
            w = np.maximum(w, cv2.warpAffine(self._window(), (C @ [[1, 0, 860], [0, 1, 40], [0, 0, 1]])[:2].astype(np.float32), (W // 4, H // 4), borderValue=0))
            d = np.zeros_like(w)
            for k in range(16):                         # dust in the light, far out of focus
                r = 2.0 + 3.0 * ((k * .618) % 1)
                x = (k * 137.5 + (14 + 11 * math.sin(k)) * b + 16 * math.sin(b * .8 + k)) % (W // 4 + 40) - 20
                y = (k * 211.3 - (11 + 8 * math.cos(k * 1.3)) * b + 12 * math.cos(b * .7 + k * 2)) % (H // 4 + 40) - 20
                cv2.circle(d, (int(x * 16), int(y * 16)), int(r * 16), 1.0, -1, cv2.LINE_AA, 4)
            g = cv2.resize(w * .23 + cv2.GaussianBlur(d, (0, 0), 2.2) * .055, (W, H), interpolation=cv2.INTER_LINEAR) + .885
        else:
            M = np.float32([[.62, 0, -230 + 2.1 * u], [0, .62, -120 + 1.0 * u]])
            w = cv2.warpAffine(self._window(), M, (W // 4, H // 4), borderValue=0)
            g = cv2.resize(w, (W, H), interpolation=cv2.INTER_LINEAR) * .15 + .925
        self.R *= g
        self.G *= g

    # ---- if white touches her: the same board on the blackboard ---------------------------------------------------------------------------
    def dark(self, b):
        R, G = self.R, self.G
        cam = self.cam(b)

        def back(R, G, cam):
            self.put("dark", b, over=True)
        self.b.ghost(R, G, b, cam, back, DARK)

    # ---- pictures ----------------------------------------------------------------------------------------------------------------
    def hook(self, i, b):
        l, m, i = self.plate("Hook", i)
        self.R[:], self.G[:] = l, l
        self.put("hook", b, m)

    def shy(self, i, b):
        l, _, _ = self.plate("Shy", self.own(i, S.Shy))
        self.R[:] = l * .92
        self.G[:] = self.R
        self.put("shy", b)

    @staticmethod
    def own(i, shot):
        """frame of the film -> frame of the picture's own clock"""
        i0 = P.f_of((P.SHY if shot is S.Shy else P.LAST)[0])
        return int(max(shot.F0, min(shot.F1 - 1, round(i - i0))))

    def last(self, i, b):
        n = self.own(i, S.Last)
        l, m, _ = self.plate("Last", n)
        s, _, _ = self.plate("Last", n, "s")
        u = b - P.C2
        warm = ease(clamp((u - .1) / .9)) * (1 - ease(clamp((b - P.C3 + .36) / .32)))              # the only colour in the film comes up slowly
        k0, s0 = np.array([.98, .98, .98]), np.array([.86, .86, .86])
        k1, s1 = np.array([1.38, .80, .37]), np.array([.80, .74, .80])
        a, d = k0 + (k1 - k0) * warm, s0 + (s1 - s0) * warm
        e = ease(clamp(u / .7))                        # the evening sun comes through the window
        pl = [l * a[j] * 1.32 * (.05 + .95 * e) + s * d[j] * (1.45 - .50 * e) for j in range(3)]
        T, U = np.ones((H, W), np.float32), np.ones((H, W), np.float32)
        for t, x, y, size, col, _, al in words("last", b):
            small = size < 60
            text_on(T, U, t, FLAT, x, -y, size, m, (col[0], col[0]), alpha=al, wght=700 if small else 800, track=-.03 if small else -.058)
        return [q * T for q in pl]

    # ---- one frame ---------------------------------------------------------------------------------------------------------------
    def picture(self, i, b):
        """linear planes of the scene that is on at beat b"""
        if b < P.HOOK[1]:
            self.hook(i, b)
        elif b < P.SHY[1]:
            self.shy(i, b)
        elif b < P.DARK[0]:
            self.board(b)
        elif b < P.C2:
            self.dark(b)
        elif b < P.C3:
            return self.last(i, b)
        else:
            self.hook(0, 0.0)
        return [self.R, self.G, self.G]

    def target(self, b):
        """screen point the dive around beat b goes into / comes out of"""
        cut = min((d[0] for d in DIVES), key=lambda q: abs(q - b))
        before = b < cut
        import chess
        f = P.f_of(b)
        shot = lambda sh, q: S.project(sh.cam(f if sh is S.Hook else self.own(f, sh)), q)
        rook = (*S.Last.ROOK, .75)
        if cut == P.HOOK[1]:
            return shot(S.Hook, (S.Hook.ROOK[0], S.Hook.ROOK[1] - .5, .85)) if before else shot(S.Shy, (S.Shy.KING[0] - .22, S.Shy.KING[1] - .4, 1.0))
        if cut == P.SHY[1]:
            return shot(S.Shy, (S.Shy.KING[0] - .22, S.Shy.KING[1] - .4, 1.0)) if before else self.at(chess.G8, b)
        if cut == P.C1:
            return self.at(chess.H3, b)
        if cut == P.C2:
            return self.at(chess.H2, b) if before else shot(S.Last, rook)
        return shot(S.Last, rook) if before else S.project(S.Hook.cam(0), (S.Hook.ROOK[0], S.Hook.ROOK[1] - .5, .85))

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
        slip = sum(a * math.exp(-(b - q) / .062) for q, a in ((P.GXH, 34), (P.QXD, 46)) if 0 <= b - q < 1.3)       # the film jumps in the gate
        calm = clamp((b - P.KEY) / .40) if b < P.C2 else 0.0      # final position and mate: the film does not weave, nothing moves
        im = self.f.develop(pl[0], pl[1], pl[2], i, ex=ex, slip=slip, weave=1 - calm, dirt=calm < .5)
        return im

    def light(self, b):
        """exposure: base of the scene, pulse on the snare (odd beats), flashes on the big moments"""
        base = 1.18 if b < P.HOOK[1] or b >= P.C3 else 1.13 if b < P.SHY[1] else 1.06 if b < P.DARK[0] else 1.0
        d = (b - 1) % 2
        k = .08 if b < P.RC3 else .10 if b < P.KEY else 0
        base *= 1 + k * math.exp(-d / .20) if b < P.C1 else 1
        for q, a, l in ((P.GXH, .18, .20), (P.QXD, .22, .20), (P.KEY, .16, .18)):     # capped: the squares never burn out
            if 0 <= b - q < 2:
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
                           "-crf", "24" if a.draft else "20", "-maxrate", "8600k", "-bufsize", "17200k", "-x264-params", "keyint=150:scenecut=0", "-colorspace", "bt709", "-color_primaries", "bt709",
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
