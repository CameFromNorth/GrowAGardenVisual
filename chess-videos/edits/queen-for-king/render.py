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
from draw import _bil, BLACK_INK, H, KIND, RED_INK, W, aff, ink, jit, load, on_plane, sprite, text, text_on, width  # noqa: E402

OUT = P.BUILD
CHALK = (.66, .66)
DARK = dict(white=.085, grey=.022, wall=.026, note=(628, 176))           # the board on the blackboard

# ---- type behind the board: (first beat, last beat, [(words, x, baseline, size, ink, side it comes from)], beats to slide in, stays put) ----
CAPS = [
    (96.25, 100.65, [("45 years", 42, 300, 218, BLACK_INK, 1), ("earlier,", 158, 482, 218, BLACK_INK, -1), ("leipzig, 1960", 160, 572, 80, BLACK_INK, 1)], 1.25, False),
    (100.55, 105.2, [("he was 17", 42, 352, 228, BLACK_INK, 1), ("and loved it.", 42, 586, 184, BLACK_INK, -1)], 1.25, False),
    (111.4, 116.4, [("so he", 42, 354, 256, BLACK_INK, 1), ("could play.", 42, 586, 208, BLACK_INK, -1)], 1.25, False),
    (121.2, 126.8, [("he gave away", 42, 344, 160, BLACK_INK, 1), ("a pawn.", 42, 586, 248, BLACK_INK, -1)], 1.25, False),
    (135.55, 139.35, [("his queen", 42, 400, 176, BLACK_INK, 1), ("said nothing.", 42, 586, 132, BLACK_INK, -1)], 1.1, False),
    (139.3, 143.9, [("white came", 42, 356, 190, BLACK_INK, 1), ("like a storm.", 42, 586, 186, BLACK_INK, -1)], 1.25, False),
    (144.55, 150.0, [("he walked", 40, 334, 216, BLACK_INK, 1), ("into it.", 40, 588, 300, BLACK_INK, -1)], 1.25, False),
    (156.0, 160.9, [("the white king", 42, 384, 160, BLACK_INK, 1), ("had no home.", 42, 586, 164, BLACK_INK, -1)], 1.25, False),
    (161.98, 165.4, [("a rook for", 42, 376, 150, BLACK_INK, 1), ("a bishop.", 42, 586, 170, BLACK_INK, -1)], .75, True),
    (165.4, 169.15, [("a rook for", 58, 366, 150, BLACK_INK, -1), ("a rook.", 58, 586, 218, BLACK_INK, 1)], 1.0, False),
]
# giants behind the board: (kind, rises from beat, tips on beat, x, px per unit); the queen is not taken, she only sinks back
GIANTS = [("pawn", 119.2, 121.5, 872, 470), ("queen", 134.7, 138.5, 872, 288), ("rook", 161.9, 163.5, 866, 410),
          ("rook", 165.0, 166.5, 866, 410)]

# ---- camera events on the board: they arrive with a landing, hold, and pull back to the whole board -------------------------------------
# (start, arrival, leave, back, [(beat, square or (file, rank) from Black's left, zoom)], tilt, a hit stops dead / a glide eases in)
EVENTS = [
    (126.8, 132.35, 132.4, 133.75, [(126.8, (3.1, 3.9), 1.44)], -.012, "slow"),              # with the knights and bishops
    (134.2, 135.0, 135.55, 136.55, [(134.2, (5.5, 6.45), 2.15)], .020, "glide"),             # 12...Qc7: the queen
    (143.2, 144.0, 144.5, 145.65, [(143.2, (2.5, 2.45), 2.45)], -.034, "hit"),               # 15...exf3: the chorus
    (153.7, 154.5, 156.2, 157.35, [(154.6, (2.5, 1.45), 2.20), (155.9, (3.0, 3.5), 1.60)], .026, "glide"),   # 19.Kf2 Rxe6: with the king
    (161.45, 162.0, 162.2, 163.1, [(161.4, (3.5, 2.45), 1.46)], .0, "hit top"),            # 21...Rxe3: grows from the board's top edge, the words stay put
    (164.55, 165.0, 165.2, 166.05, [(164.4, (3.5, 2.45), 2.30)], -.042, "hit"),              # 22...Rxe3
]
MID = (111.55, 169.4)                                   # the middle of the game: busier camera, more light

# ---- dives: the camera falls into a black piece and comes out of it in the next picture ------------------------------------------------
# (beat of the cut, beats before, beats after)
DIVES = [(105.1, .92, 1.15), (111.55, .85, 1.15), (169.4, .95, 1.35), (P.C1, .85, 1.15), (P.C2, .85, 1.6), (P.C3, 1.0, 1.0)]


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
    return cutout(kind, "black", yaw=0, pitch=3, lens=120, light="studio", size=1100, aspect=.86 if kind == "pawn" else .8, meta=True)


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
        self.chalk = self._chalk()

    # ---- helpers ----------------------------------------------------------------------------------------------------------
    def _chalk(self):
        f = OUT / "chalk.npy"
        if not f.exists():
            x0, y0, n, m = int(BD.X0), int(BD.Y0), int(8 * BD.SQ), int(.4 * BD.SQ)
            a, b, g = np.zeros((H, W), np.float32), np.ones((H, W), np.float32), np.zeros((H, W), np.float32)
            for s, p in sorted(self.b.moves[0]["before"].items(), key=lambda q: BD.sq_xy(q[0])[1]):
                x, y = BD.sq_xy(s)
                for t in (a, b):
                    self.b.pc.draw(t, g, "w" if p.isupper() else "b", KIND[p.lower()], x, y, BD.PX, shear=.085 * (x - W / 2) / 540)
            A = 1 - (b - a)
            L = np.where(A > .01, a / np.maximum(A, .01), 0)
            L = np.interp(np.sqrt(np.clip(L, 0, 2) / 2), np.linspace(0, 1, FM.N), FM.LUT / 255.).astype(np.float32)
            u, v = np.zeros((H, W), np.float32), np.ones((H, W), np.float32)
            for s, p in self.b.moves[0]["before"].items():
                if p.islower():
                    x, y = BD.sq_xy(s)
                    for t in (u, v):
                        self.b.pc.draw(t, g, "b", KIND[p.lower()], x, y, BD.PX, shear=.085 * (x - W / 2) / 540)
            B = 1 - (v - u)                             # alpha of the black pieces
            c = chalk.blackboard(*(q[y0 - m:y0 + n, x0:x0 + n] for q in (L, A, B)), S.Hook.DIA, S.Hook.LEFT, S.Hook.TRAY)
            t = OUT / f"chalk_{time.time_ns()}.npy"
            np.save(t, c.astype(np.float16))
            t.replace(f)
        return np.load(f).astype(np.float32)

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
    def base(self, b):
        t = P.t_of(b)
        z, x, y, kick = 1.0, 0.0, 0.0, 0.0
        for i, m in enumerate(self.b.moves):            # every landing gives the camera a small push
            d = t - self.b.t[i]
            if -.05 < d < .8:
                a = .018 if m["cap"] is not None else .007
                a = max(a, .014) if i > 29 else a       # the chorus hits harder
                a = {29: .045, 41: .028, 42: .028, 43: .028, 44: .028, 45: .075}.get(i, a)
                k = a * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .13))
                z += k
                fx, fy = BD.sq_xy(m["b"])
                x += (fx - 540) * k * 1.6
                y += (fy - BD.Y0 - 488) * k * 1.6
                if i >= 37:                             # and tilts it, left and right in turn
                    kick += (-1) ** i * .0125 * (clamp((d + .05) / .05) if d < 0 else math.exp(-d / .15))
        if b < 176:
            seg = [(96, 105.3, 1.0, 1.03), (111, 126.8, 1.0, 1.045), (126.8, 143.9, 1.0, 1.04), (143.9, 157, 1.0, 1.04), (157, 169.5, 1.0, 1.04)]
            for q0, q1, z0, z1 in seg:
                if q0 <= b < q1:
                    z *= z0 + (z1 - z0) * (b - q0) / (q1 - q0)
        else:
            z *= 1.02 + .06 * (b - P.C1) / (P.C2 - P.C1)
        rot = .0055 * math.sin(2 * math.pi * (b - 96) / 23.0) + kick
        x += 7 * math.sin(2 * math.pi * (b - 96) / 17.0)
        dy = 0.0
        if MID[0] <= b < MID[1]:                        # every landing also moves the frame on, quickly, to a new place
            for i, t0 in enumerate(self.b.t[8:45], 8):
                u = (t - t0 + .10) / .30
                if u > 0:
                    w = 1.0 if i >= 29 else .55
                    n, m = self.place(i), self.place(i - 1) if i > 8 else (0, 0, 0, 0)
                    e = ease(min(1.0, u)) * w
                    x += (n[0] - m[0]) * e
                    dy += (n[1] - m[1]) * e
                    z += (n[2] - m[2]) * e
                    rot += (n[3] - m[3]) * e
            k = 1 - ease(clamp((b - 167.2) / .8))       # quiet again for the queen's move
            f = ease(clamp((b - 111.9) / 1.5))
            x, dy, z, rot = x * (k * f + (1 - k * f) * .4), dy * k * f, 1 + (z - 1) * (.35 + .65 * f), rot * f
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
            for b0, b1, lines, come, _ in CAPS:
                if b0 <= b < b1:
                    for s, x, y, size, col, side in lines:
                        dx, vx = self.slide(b, b0, b1, side, come=come)
                        text(R, G, s, *cam.pt(x + dx, y), size, col, zoom=cam.z, rot=cam.rot, vx=vx)
            for kind, b0, b1, x, size in GIANTS:
                if b0 <= b < b1 + 1.9:
                    P_, A, fx, fy, U = self.g[kind]
                    up = out3((b - b0) / 1.4)
                    v = max(0.0, (b - b1) / 1.3)
                    if kind == "queen":
                        up, v = up * (1 - in3(v / .8)), 0.0
                    rot = -1.62 * min(1, v) ** 2.2                                   # falls over the word, then sinks behind the board
                    s = size / U * cam.z
                    sx, sy = cam.pt(x + 9 * math.sin(b * .8), 1190 - 520 * up + 260 * max(0, v - .55) ** 1.6)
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
            if v > 2.5:                                 # draw the widest view of the shutter time and mix all its positions
                cs = [self.cam(max(MID[0], min(MID[1] - 1e-3, b - db + 2 * db * (k + .5) / 64))) for k in range(64)]
                cam = min(cs, key=lambda q: q.z)
                M = np.array([cam.mat() @ np.linalg.inv(q.mat()) for q in cs])
        R, G = self.R, self.G
        self.b.draw(R, G, P.t_of(b), cam, self.back(b))
        if M is not None:
            _planeblur(G, self.Y, M)
            if self.on_top(b):                          # the wall and its words stand still
                k = np.clip((np.arange(H, dtype=np.float32)[:, None] - 545) / 45, 0, 1)
                self.Y *= k
                self.Y += G * (1 - k)
            if b < P.KEY:
                self.X[:] = self.Y
            else:
                _planeblur(R, self.X, M)
            R[:], G[:] = self.X, self.Y
        # the light of the window wanders over wall and board
        u = b - 96
        if MID[0] <= b < MID[1]:
            C = np.diag([.25, .25, 1.0]) @ self.cam(b).mat() @ np.array([[2.48, 0, -1500 + 34 * (b - 111)], [0, 2.48, -640 + 12 * (b - 111)], [0, 0, 1.0]])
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

    # ---- if white touches her: the same board on the blackboard ---------------------------------------------------------------------------
    def dark(self, b):
        R, G = self.R, self.G
        cam = self.cam(b)

        def back(R, G, cam):
            if b < P.GHOST[1] + .7:
                for t, x, y, size, side in (("if white", 42, 392, 196, 1), ("touches her:", 42, 586, 174, -1)):
                    a, vx = self.slide(b, P.C1 + .2, P.GHOST[1] + .7, side, come=1.1)
                    text(R, G, t, *cam.pt(x + a, y), size, CHALK, zoom=cam.z, rot=cam.rot, vx=vx, over=True)
            if b >= P.GHOST[1]:
                a, vx = self.slide(b, P.GHOST[1], 199, 1, mid=P.GHOST[1] + 2.5, come=1.0)
                text(R, G, "mate.", *cam.pt(36 + a, 586), 372, (.74, .020), zoom=cam.z, rot=cam.rot, vx=vx, over=True)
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

    def hook(self, i, b):
        l, m, i = self.plate("Hook", i)
        R, G = self.R, self.G
        R[:], G[:] = l, l
        c = S.Hook.cam(i)
        on_plane(R, G, self.chalk, S.plane(c, S.Hook.BY), chalk.PPU, S.Hook.LEFT, S.Hook.TRAY, m, 0, self.chalk.shape[0], 1.0, (.60, .60), 1)
        W0 = S.plane(c, 0.0)
        u = b - 88
        s1, s2 = 344, 314
        xh, xq = 40 + width("“i hate", s1) - width("hate", s1), 42 + width("chess.”", s2) - width("”", s2) - .18 * s2
        for s, x, z, size, col, k in self.lay(S.Hook.cam(45), 0.0, [("“i", 40, 876, s1, BLACK_INK), ("hate", xh, 876, s1, RED_INK), ("chess.", 42, 1154, s2, BLACK_INK), ("”", xq, 1154, s2, BLACK_INK)]):
            d = (1 if size > 340 / k else -1) * .013 * (u - 3.5)
            text_on(R, G, s, W0, x + d, z, size, m, col)
        a = out5((b - 90.6) / 1.4)
        if a > 0:
            for s, x, z, size, col, k in self.lay(S.Hook.cam(80), 0.0, [("bobby fischer,", 966 - width("bobby fischer,", 58, track=-.045), 1258, 58, BLACK_INK), ("2005", 966 - width("2005", 58, track=-.045), 1318, 58, BLACK_INK)]):
                text_on(R, G, s, W0, x + (1 - a) * 1.4 - .013 * (u - 6), z, size, m, col, vx=(1 - a) ** 1.2 * .10, track=-.045)

    def mother(self, i, b):
        l, m, i = self.plate("Mother", i)
        R, G = self.R, self.G
        c = S.Mother.cam(i)
        R[:], G[:] = l, l
        occ = np.maximum(m, self.house(i, l))
        back = S.plane(c, 3.0)
        for s, x, z, size, col, k, b0, side in [(*q, b0, sd) for q, b0, sd in zip(self.lay(S.Mother.cam(int(P.f_of(108.6))), 3.0, [
                ("his mother", 44, 290, 204, BLACK_INK), ("stood for hours", 44, 446, 140, BLACK_INK), ("at the white house", 44, 588, 121, BLACK_INK)]), (105.2, 106.1, 107.0), (1, -1, 1))]:
            if b >= b0:
                a, vx = self.slide(b, b0, 199, side, mid=108.6)
                text_on(R, G, s, back, x + a / k, z, size, occ, col, vx=vx / k)

    def house(self, i, l):
        """what stands in front of the sky: everything below the roof line (the sky is one flat tone)"""
        if i not in self.__dict__.setdefault("_house", {}):
            sky = np.median(l[40:200])
            q = (np.abs(cv2.GaussianBlur(l, (0, 0), 1.2) - sky) > .022).astype(np.uint8)
            q[:300] = 0
            q = cv2.morphologyEx(q, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
            lab = cv2.connectedComponents(1 - q)[1]
            self._house = {i: cv2.GaussianBlur((lab != lab[100, 540]).astype(np.float32), (0, 0), .9)}
        return self._house[i]

    def queen(self, i, b):
        l, m, i = self.plate("Queen", i)
        R, G = self.R, self.G
        c = S.Queen.cam(i)
        R[:], G[:] = l, l
        w = S.plane(c, S.Queen.WALL)
        r0 = S.Queen.cam(int(P.f_of(171.0)))
        r1 = S.Queen.cam(int(P.f_of(176.6)))
        q = ease(clamp((b - 171.9) / 1.6))              # the picture gets a darker lower half, so that the white king stands out
        if q > 0:
            y = np.arange(H, dtype=np.float32)[:, None]
            g = 1 - q * (.46 * ease(np.clip((y - 560) / 620, 0, 1)) - .10 * ease(np.clip((y - 1350) / 500, 0, 1)))
            R *= g + (1 - g) * m
            G[:] = R
        B = [("his queen", 60, 520, 226, RED_INK), ("for a pawn.", 60, 758, 198, BLACK_INK)]
        C = [("white", 96, 388, 262, BLACK_INK), ("resigned.", 100, 610, 206, BLACK_INK), ("the storm was over.", 106, 730, 90, BLACK_INK)]
        for ref, items, starts, b1 in ((r0, B, (169.4, 169.65), 173.4), (r1, C, (173.05, 173.15, 175.4), 199)):
            for n, ((s, x, z, size, col, k), b0) in enumerate(zip(self.lay(ref, S.Queen.WALL, items), starts)):
                if b0 <= b < b1:
                    a, vx = self.slide(b, b0, b1, (-1) ** (n + (items is B)), mid=min(176.6, (b0 + b1) / 2))
                    text_on(R, G, s, w, x + a / k, z, size, m, col, vx=vx / k)

    def last(self, i, b):
        l, m, i = self.plate("Last", i)
        s, _, _ = self.plate("Last", i, "s")
        c = S.Last.cam(i)
        b -= P.C2 - 183.95                              # the times below are counted from the cut at 183.95
        w = S.plane(c, 1.05)
        T = np.ones((H, W), np.float32)
        U = np.ones((H, W), np.float32)
        r0 = S.Last.cam(int(P.f_of(P.C2 + 10.55)))
        z0, x0 = 137, 120                               # the opening quotation mark hangs in the margin
        xq, xe = x0 + width("nothing is as", z0) - width("“nothing is as", z0), x0 + width("human touch.”", z0) - width("”", z0) - .14 * z0
        q = [("his last words:", x0, 240, 62, 185.4), ("“", xq, 372, z0, 186.6), ("nothing is as", x0, 372, z0, 186.6), ("healing as the", x0, 500, z0, 187.4), ("human touch.", x0, 628, z0, 188.2), ("”", xe, 628, z0, 188.2)]
        for n, (t, x, z, size, col, k) in enumerate(self.lay(r0, 1.05, [(v[0], v[1], v[2], v[3], (.05, .05)) for v in q])):
            a = clamp((b - q[n][4]) / 1.6)
            if a > 0:
                text_on(T, U, t, w, x + .05 * (1 - out3(a)), z, size, m, col, alpha=ease(a))
        for t, x, y, size, b0 in (("as reported, 2008", x0, 702, 44, 190.4), ("CamefromXegave", 62, 1536, 34, 192.0), ("letelier – fischer, 1960", 62, 1582, 34, 192.0)):
            a = clamp((b - b0) / 1.6)
            if a > 0:
                X, Z, k = self.spot(r0, x, y, 1.05)
                text_on(T, U, t, w, X, Z, size / k, m, (.10, .10), alpha=ease(a) * .92, wght=640, track=-.03)
        warm = ease(clamp((b - 184.6) / 4.2))           # the only colour in the film comes up slowly
        warm *= 1 - ease(clamp((b - 197.6) / 1.2))
        k0, s0 = np.array([.98, .98, .98]), np.array([.86, .86, .86])
        k1, s1 = np.array([1.38, .80, .37]), np.array([.80, .74, .80])
        a, d = k0 + (k1 - k0) * warm, s0 + (s1 - s0) * warm
        sun = .05 + .95 * ease(clamp((b - 184.3) / 2.6))                             # the evening sun comes through the window
        sky = 1.45 - .50 * ease(clamp((b - 184.3) / 2.6))
        pl = [(l * a[j] * 1.32 * sun + s * d[j] * sky) * T for j in range(3)]
        soft = 7.0 * (1 - ease(clamp((b - 184.2) / 2.2)))                                  # the lens finds its focus
        return [cv2.GaussianBlur(q, (0, 0), soft) for q in pl] if soft > .4 else pl

    # ---- one frame ---------------------------------------------------------------------------------------------------------------
    def picture(self, i, b):
        """linear planes of the scene that is on at beat b"""
        if b < P.HOOK[1]:
            self.hook(i, b)
            if b > 94.95:                               # the dive to the blackboard: blur of a half-open shutter
                P0 = S.plane(S.Hook.cam(i), S.Hook.BY)
                M = np.array([P0 @ np.linalg.inv(S.plane(S.Hook.cam(i + (k + .5) / 64 * .6 - .3), S.Hook.BY)) for k in range(64)])
                _planeblur(self.R, self.X, M)
                _planeblur(self.G, self.Y, M)
                return [self.X, self.Y, self.Y]
        elif b < 105.1:
            self.board(b)
        elif b < 111.55:
            self.mother(i, b)
        elif b < 169.4:
            self.board(b)
        elif b < P.C1:
            self.queen(i, b)
        elif b < P.C2:
            self.dark(b)
        elif b < P.C3:
            return self.last(i, b)
        else:
            self.hook(0, 88.0)
        return [self.R, self.G, self.G]

    def target(self, b):
        """screen point the dive around beat b goes into / comes out of"""
        cut = min((d[0] for d in DIVES), key=lambda q: abs(q - b))
        before = b < cut
        import chess
        if cut == 105.1:
            return self.at(chess.D8, b) if before else S.project(S.Mother.cam(int(P.f_of(b))), (S.Mother.QX, S.Mother.QY, .62))
        if cut == 111.55:
            return S.project(S.Mother.cam(int(P.f_of(b))), (S.Mother.QX, S.Mother.QY, .62)) if before else self.at(chess.D8, b)
        if cut == 169.4:
            return self.at(chess.F4, b) if before else S.project(S.Queen.cam(int(P.f_of(b))), (0, 0, 1.25))
        if cut == P.C1:
            return S.project(S.Queen.cam(int(P.f_of(b))), (0, 0, .7)) if before else self.at(chess.F4, b)
        if cut == P.C2:
            return self.at(chess.H7, b) if before else S.project(S.Last.cam(int(P.f_of(b))), (.55, -.1, .38))
        return S.project(S.Last.cam(int(P.f_of(b))), (.55, -.1, .38)) if before else (610, 1330)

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
        neg = self.negative(b)
        slip = sum(a * math.exp(-(b - q) / .16) for q, a in ((96.95, 34), (144, 46), (168, 30)) if 0 <= b - q < 2)       # the film jumps in the gate
        im = self.f.develop(pl[0], pl[1], pl[2], i, ex=ex, slip=slip)
        if neg:
            im = 255 - im
        return im

    def light(self, b):
        """exposure: base of the scene, pulse on the snare (odd beats), flashes on the big moments"""
        base = 1.30 if b < P.HOOK[1] or b >= P.C3 else 1.06 if b < 105.1 else 1.22 if b < 111.55 else 1.06 if b < 169.4 else 1.30 if b < P.C1 else 1.0
        d = (b - 1) % 2
        k = .10 if b < P.HOOK[1] else .12 if 144 <= b < 169.4 else .050 if b < 169.4 else .04
        base *= 1 + k * math.exp(-d / .42) if b < P.C2 else 1
        for q, a, l in ((144, .55, .45), (168, .85, .40), (96.95, .9, .35)):
            if 0 <= b - q < 3:
                base *= 1 + a * math.exp(-(b - q) / l)
        return base

    @staticmethod
    def negative(b):
        return 96.4 <= b < 96.95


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
