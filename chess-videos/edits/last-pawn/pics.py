"""The big pictures: rendered light passes put together again, with living flames, smoke, sparks and the crown of fire.

view = (zoom, x, y, px, py): the plate's point (x, y) is shown at (px, py), enlarged; flames are drawn at the size they have on screen.
"""
import math

import cv2
import numpy as np

import fire as FR
import plan as P
import shots as S
from fire import jit
from table import COOL, WARM, H, W, clamp, ease, in3, load, out3

DIR = P.BUILD / "plates"
UNIT = 417.0                                            # px per unit at the pawn, zoom 1


@jit
def _mix(D, A, B, C, V, M, wall):
    """D = warm light of three passes + cool light of the edge pass, enlarged by the matrix M (screen -> plate)"""
    H_, W_ = D.shape[0], D.shape[1]
    h, w = A.shape
    for y in range(H_):
        v = M[1, 1] * (y + .5) + M[1, 2] - .5
        v = 0.0 if v < 0 else h - 1.001 if v > h - 1.001 else v
        j = int(v)
        g = v - j
        for x in range(W_):
            u = M[0, 0] * (x + .5) + M[0, 2] - .5
            u = 0.0 if u < 0 else w - 1.001 if u > w - 1.001 else u
            i = int(u)
            f = u - i
            k0, k1, k2, k3 = (1 - f) * (1 - g), f * (1 - g), (1 - f) * g, f * g
            a = A[j, i] * k0 + A[j, i + 1] * k1 + A[j + 1, i] * k2 + A[j + 1, i + 1] * k3
            b = B[j, i] * k0 + B[j, i + 1] * k1 + B[j + 1, i] * k2 + B[j + 1, i + 1] * k3
            c = C[j, i] * k0 + C[j, i + 1] * k1 + C[j + 1, i] * k2 + C[j + 1, i + 1] * k3
            l, m = V[0] * a + V[1] * b, V[2] * c
            D[y, x, 0] = l * WARM[0] + m * COOL[0]
            D[y, x, 1] = l * WARM[1] + m * COOL[1]
            D[y, x, 2] = l * WARM[2] + m * COOL[2]


def heal(l, spots):
    """take the glowing balls out of a plate: they are only light; the flame is drawn there"""
    h, w = l.shape
    m = np.zeros((h, w), np.float32)
    for x, y, r in spots:
        cv2.circle(m, (int(x * 16), int(y * 16)), int(r * 16), 1.0, -1, cv2.LINE_AA, 4)
    if not spots:
        return l
    x0, y0 = int(max(0, min(q[0] for q in spots) - 90)), int(max(0, min(q[1] for q in spots) - 90))
    x1, y1 = int(min(w, max(q[0] for q in spots) + 90)), int(min(h, max(q[1] for q in spots) + 90))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return l
    a, k = l[y0:y1, x0:x1], (m[y0:y1, x0:x1] < .01).astype(np.float32)
    f, n = np.zeros_like(a), np.zeros_like(a)
    for s in (30, 14, 6, 3):                            # coarse to fine
        b, c = cv2.GaussianBlur(a * k, (0, 0), s), cv2.GaussianBlur(k, (0, 0), s)
        q = np.clip(c * 1.6, 0, 1)
        f = f * (1 - q) + b / np.maximum(c, 1e-4) * q
    o = l.copy()
    o[y0:y1, x0:x1] = a * k + f * (1 - k)
    return o


class Pics:
    def __init__(self, plates=None):
        self.dir = plates or DIR
        self.c = {}

    def balls(self, cam, p, power=1.0):
        out = []
        for h, r in ((.045, .052), (.13, .066), (.225, .042)):
            x, y, k = S.project(cam, (p[0], p[1], p[2] + h))
            out.append((x, y, (r + .014) * k + 2))
        return out

    def plate(self, shot, i, pas):
        key = shot, i, pas
        if key not in self.c:
            sh = S.SHOTS[shot]
            f = self.dir / shot / f"{i:03d}_{pas}.png"
            if not f.exists() and not (pas == "v" and i >= sh.OUT):                       # previews only; check.py wants the full set
                have = [int(q.name[:3]) for q in (self.dir / shot).glob(f"*_{pas}.png")]
                f = self.dir / shot / f"{min(have, key=lambda q: abs(q - i)):03d}_{pas}.png"
            if pas == "v" and i >= sh.OUT:
                l = np.zeros((H, W), np.float32)
            else:
                l = load(f)
                if l.shape[0] != H:
                    l = cv2.resize(l, (W, H), interpolation=cv2.INTER_CUBIC)
            spots = []
            if pas == "f":
                spots = self.balls(sh.CAM, (0, 0, sh.HEAD[2] + .05))
            elif pas == "c":
                for k in range(7):
                    a = (k - 3) / 3
                    spots += self.balls(sh.CAM, (.50 * a, -.10 * (1 - a * a), sh.HEAD[2] + .12 + .05 * (1 - abs(a))))
            elif pas in "123":
                q = sh.ember(int(pas) - 1)
                spots = self.balls(sh.CAM, (q[0], q[1], max(.10, q[2] + .04)))
            elif pas == "v":
                n = S.sub(i, sh.N)
                for s in range(n):
                    p = sh.wick((i + (s + .5) / n * .55) / P.FPS)
                    spots += self.balls(sh.CAM, (p[0], p[1], max(.10, p[2] + .05)))
            while len(self.c) > 14:
                self.c.pop(next(iter(self.c)))
            self.c[key] = heal(np.maximum(l, 0), spots)
        return self.c[key]

    @staticmethod
    def flick(t, seed=0.0, a=.10):
        return 1 + a * (.6 * FR._n1(t * 3.3, seed + .5) + .4 * FR._n1(t * 9.1, seed + 4.5))

    def solo(self, D, t, view, f=1.0, crown=0.0, rim=.32, size=1.0, smoke=0.0, shadow=0.0, three=(0, 0, 0), out=(9, 9, 9), give=0.0):
        """the pawn between the three; f = power of his flame, crown = 0..1, three = how strongly each of theirs burns,
        out = seconds since each went out, give = 0..1: fire flies from the crown back to them"""
        z, x, y, px, py = view
        k = self.flick(t, 0.0, .13)
        e = ease(clamp(crown))
        A = self.plate("Solo", 0, "f"), self.plate("Solo", 0, "c"), self.plate("Solo", 0, "r")
        B, vb = A[1], .46 * e * k
        if max(three) > .005:
            B = B * vb
            vb = 1.0
            for n in range(3):
                if three[n] > .005:
                    B = B + self.plate("Solo", 0, str(n + 1)) * np.float32(1.25 * three[n] * self.flick(t, 20.0 + n, .16))
        M = np.array([[1 / z, 0, x - px / z], [0, 1 / z, y - py / z]])
        _mix(D, A[0], B, A[2], np.array([f * k * 2.1 * (1 - .45 * e), vb, rim]), M, 0)
        if shadow > .01:
            self.crown_shadow(D, t, view, shadow)
        w = lambda q: ((q[0] - x) * z + px, (q[1] - y) * z + py)
        q = [S.project(S.Solo.CAM, S.Solo.ember(n)) for n in range(3)]
        order = (1, 0, 2)                               # the bishop lies behind the pawn, the other two in front
        hx, hy = w(S.project(S.Solo.CAM, S.Solo.HEAD))
        if smoke > 0:
            self.wicks(D, t, view, smoke)
        for n in order:
            if n == 0:
                self.hero(D, hx, hy, z, t, f, e, size)
            sx, sy = w(q[n])
            u = q[n][2] / UNIT * z
            if three[n] > .02:
                h = 128 * u * (.35 + .65 * min(1.0, three[n]))
                FR.flame(D, sx, sy + h * .08, h, h * .155, .06 * math.sin(t * 2.7 + n * 2), t + 3.7 * n, 14.0 + n, .95 * min(1.0, three[n] + .2), .6)
                FR.glow(D, sx, sy - h * .4, 190 * u, .15 * three[n], .058 * three[n], .012 * three[n])
            if 0 <= out[n] < 1.7:                       # it has just gone out
                m = np.zeros((H // 2, W // 2), np.float32)
                FR.smoke(m, sx / 2, (sy - 6) / 2, out[n], 1.7, 215 * u, 60 + n, .05, 3)
                self.fog(D, m, 1.5 * clamp(out[n] / .07))
                FR.embers(D, sx, sy - 10, out[n], 8, 31 + n, 40 * u, 110 * u, 1.3 * math.exp(-out[n] / .22), .7)
        if give > 0:                                    # the way back
            for n in range(3):
                v1 = clamp((give - .10 * n) / .80)
                if 0 < v1 < 1:
                    a0 = (-.75, -.35, .75)[n]
                    ax, ay = hx + a0 * 205 * z, hy - 175 * z
                    sx, sy = w(q[n])
                    sy -= 40 * z

                    def at(v):
                        c = ease(v)
                        return ax + (sx - ax) * c - (70 if a0 < 0 else -70) * z * math.sin(math.pi * c), ay + (sy - ay) * c - 95 * z * math.sin(math.pi * c)
                    pts = np.array([at(max(0.0, c)) for c in np.linspace(v1, max(0.0, v1 - .30), 40)])
                    FR.comet(D, pts[:, 0].copy(), pts[:, 1].copy(), 25 * z, t + n, min(1.0, v1 * 6) * min(1.0, (1 - v1) * 9))

    def hero(self, D, x, y, z, t, f, e=0.0, size=1.0, lean=0.0):
        """his flame, wick at (x, y); e: from a candle to a crown"""
        h = 250 * z * size
        if e <= .001:
            FR.flame(D, x, y + h * .085, h, h * .150, lean + .035 * math.sin(t * 2.3), t, 3.0, .95, .8)
            FR.glow(D, x, y - h * .42, 320 * z * size, .19 * f, .076 * f, .017 * f)
            return
        FR.crown(D, x, y + h * .085, e, 205 * z, 322 * z, t, .95, h)
        FR.glow(D, x, y - 150 * z, (330 * size * (1 - e) + 690 * e) * z, .20 + .20 * e, .080 + .076 * e, .018 + .014 * e)

    def wicks(self, D, t, view, p):
        """last threads of smoke over the dead"""
        z, x, y, px, py = view
        M = np.zeros((H // 2, W // 2), np.float32)
        for j in range(3):
            sx, sy, _ = S.project(S.Solo.CAM, S.Solo.ember(j))
            for c in range(2):
                FR.smoke(M, ((sx - x) * z + px) / 2, ((sy - y) * z + py) / 2, (t + 1.37 * j + 1.55 * c) % 3.1, 3.1, 235 * z, 40 + 7 * j + c, .04, 1)
        self.fog(D, M, p)

    @staticmethod
    def crown_shadow(D, t, view, k):
        """the shadow of a crown on the wall, round his flame: it waits for him; k = how dark"""
        z, x, y, px, py = view
        w, h = 262.0, 385.0
        up = [(-1.42, -1.00), (-.80, -.44), (-.74, -1.10), (-.26, -.50), (0.0, -1.17), (.26, -.50), (.74, -1.10), (.80, -.44), (1.42, -1.00)]
        a = np.linspace(0, math.pi, 25)
        low = [(math.cos(v), .02 + .115 * math.sin(v)) for v in a]                         # the rim, seen a little from above
        m = np.zeros((H // 4, W // 4), np.uint8)
        x0, y0 = 540 + 3 * FR._n1(t * 1.7, 6.0), 1062 + 2 * FR._n1(t * 2.3, 9.0)
        f = lambda p: (((x0 + p[0] * w - x) * z + px) / 4 * 16, ((y0 + p[1] * h - y) * z + py) / 4 * 16)
        cv2.fillPoly(m, [np.round(np.array([f(p) for p in up + low])).astype(np.int32)], 255, cv2.LINE_AA, 4)
        for p in up[::2]:                               # a pearl on every point
            c = f((p[0], p[1] - .03))
            cv2.circle(m, (int(c[0]), int(c[1])), int(21 * z / 4 * 16), 255, -1, cv2.LINE_AA, 4)
        q = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 2.6 + .5 * FR._n1(t * 1.3, 2.0))
        q = cv2.resize(q, (W, H), interpolation=cv2.INTER_LINEAR)
        hy = (S.project(S.Solo.CAM, (0, 0, .97))[1] - y) * z + py                           # never on the pawn himself
        q *= np.clip((hy + 6 - np.arange(H)) / 12, 0, 1)[:, None].astype(np.float32)
        D *= (1 - k * q)[..., None]

    @staticmethod
    def fog(D, M, p, sig=2.4):
        M = cv2.GaussianBlur(M, (0, 0), sig)
        M = cv2.resize(M, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        D += M * np.array([.30, .235, .175], np.float32) * p

    def death(self, D, shot, t, view, n=0, rim=.32):
        """t = seconds after the blow.  The piece meets the floor after one beat.  Its flame does not go out: it lets go of the wick,
        flies over to the pawn and arrives one beat later; his fire grows.  n = how many have given him theirs before"""
        sh = S.SHOTS[shot]
        z, x, y, px, py = view
        i = int(np.clip(round(t * P.FPS - .3), 0, sh.N - 1))
        hit = P.T
        s0, s1 = P.FIRE[n], P.FIRE[n + 1]
        fly = clamp((t - hit) / P.T)                    # their flame on its way
        up = clamp((t - 2 * hit) / .12)                 # it arrives
        pop = up * math.exp(-max(0.0, t - 2 * hit - .05) / .13)
        size = s0 + (s1 - s0) * ease(up) + .42 * pop
        k = self.flick(t, 2.0)
        on = 1.0 if t < hit - .02 else 0.0
        A = self.plate(shot, i, "f"), self.plate(shot, i, "v"), self.plate(shot, i, "r")
        M = np.array([[1 / z, 0, x - px / z], [0, 1 / z, y - py / z]])
        near = ease(fly) if t > hit else 0.0            # while it flies, its light comes along
        _mix(D, A[0], A[1], A[2], np.array([(1.75 * size ** 1.1 + 1.3 * near * (1 - up) + .9 * pop) * k, 2.1 * on * self.flick(t, 9.0), rim]), M, 0)
        w = lambda q: ((q[0] - x) * z + px, (q[1] - y) * z + py)
        hx, hy = w(S.project(sh.CAM, sh.HEAD))
        a, b = S.project(sh.CAM, sh.wick(max(0, t - .02))), S.project(sh.CAM, sh.wick(t + .02))
        vx = (b[0] - a[0]) / .04
        q = S.project(sh.CAM, sh.wick(t))
        wx, wy = w(q)
        zz = q[2] / UNIT * z
        if sh.Y > 0 and on:
            self.victim(D, wx, wy, zz, t, vx)
        self.hero(D, hx, hy, z, t, size, size=size)
        if sh.Y <= 0 and on:
            self.victim(D, wx, wy, zz, t, vx)
        if not on:
            s = t - hit + .02
            M = np.zeros((H // 2, W // 2), np.float32)
            FR.smoke(M, wx / 2, wy / 2, s, 1.5, 230 * z, 11, .06, 2)
            self.fog(D, M, 1.1 * clamp(s / .12))
            FR.embers(D, wx, wy, s, 14, 5, 90 * z, 200 * z, 1.5 * math.exp(-s / .25), .8)
        if up > 0:                                      # he flares up
            u = t - 2 * hit
            FR.embers(D, hx, hy - 110 * z * size, u, 18, 6, 130 * z, 330 * z, 1.7 * math.exp(-u / .28), .8)
            FR.glow(D, hx, hy - 110 * z * size, 560 * z, .30 * pop, .125 * pop, .030 * pop)
        if not on and up < 1:                           # the flame in the air, head first, its tail behind it
            wx, wy = w(S.project(sh.CAM, sh.wick(hit)))
            def at(v):
                e = v * v * (3 - 2 * v) * .75 + v * .25
                return wx + (hx - wx) * e, wy + (hy - 70 * z - wy) * e - 330 * z * math.sin(math.pi * min(1.0, e)) * .72
            v = np.linspace(fly, max(0.0, fly - .10 - .34 * math.sin(math.pi * fly)), 46)
            q = np.array([at(max(0.0, c)) for c in v])
            FR.comet(D, q[:, 0].copy(), q[:, 1].copy(), 40 * z * (.75 + .25 * math.sin(math.pi * fly)), t, 1 - up)
            FR.glow(D, q[0, 0], q[0, 1], 270 * z, .26 * (1 - up), .10 * (1 - up), .020 * (1 - up))

    @staticmethod
    def victim(D, x, y, z, t, vx):
        h = 245 * z
        ln = float(np.clip(-vx / 1500.0, -.95, .95))
        FR.flame(D, x, y + h * .085, h * (1 - .18 * abs(ln)), h * .150, ln, t + 5.0, 8.0, .95, .8)
        FR.glow(D, x, y - h * .40, 300 * z, .17, .066, .015)
