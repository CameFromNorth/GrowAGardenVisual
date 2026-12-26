"""The board film and the finish: baked layers in linear light -> camera -> city, haze, tone -> rain, petals, words.

film.py still 13,66,117 [plate]      film.py preview | final [from to]        both resumable (one jpg/png per frame), then: film.py encode preview|final"""
import math
import subprocess
import sys
import time

import chess
import cv2
import numba as nb
import numpy as np
import skia

import cam as K
import plan as P
from plan import BEAT, FPS, H, NF, W, b_of, t_of

cv2.setNumThreads(1)
B, T = P.BUILD / "bake", P.BUILD / "tex"
clamp = lambda u: min(1.0, max(0.0, u))
smooth = lambda u: clamp(u) ** 2 * (3 - 2 * clamp(u))
io = lambda u, p=2.2: clamp(u) ** p / (clamp(u) ** p + (1 - clamp(u)) ** p + 1e-12)
v3 = lambda *a: np.array(a, np.float32)
PINK, VIOL, RED, SILV = v3(1, .085, .30), v3(.36, .13, 1), v3(1, .020, .030), v3(.62, .80, 1.15)
sq = chess.parse_square
cen = lambda s: (chess.square_file(s) + .5, chess.square_rank(s) + .5)
STEP = 53
CUT3D = ((P.CUT_A, P.CUT_B, "A"), (P.CUT_C, P.CUT_D, "B"), (P.CUT_E, P.END + 1, "C"))


# ================================================================================================================ inner loops
@nb.njit(cache=True, fastmath=True)
def floor_mix(out, k, r, wk, wr, L):
    h, w = out.shape[:2]
    for y in range(h):
        for x in range(w):
            l = L[y, x]
            for c in range(3):
                out[y, x, c] = max(0.0, l * (wk[c] * k[y, x, c] + wr[c] * r[y, x, c]))


@nb.njit(cache=True, fastmath=True)
def add(out, a, w, x0, y0):
    H_, W_ = out.shape[:2]
    for y in range(max(0, -y0), min(a.shape[0], H_ - y0)):
        for x in range(max(0, -x0), min(a.shape[1], W_ - x0)):
            for c in range(3):
                out[y + y0, x + x0, c] = max(0.0, out[y + y0, x + x0, c] + w[c] * a[y, x, c])


@nb.njit(cache=True, fastmath=True)
def muladd(out, m, a, x0, y0):
    """the shadow of a moving piece darkens whatever stone is under it, its mirror image is added"""
    H_, W_ = out.shape[:2]
    for y in range(max(0, -y0), min(a.shape[0], H_ - y0)):
        for x in range(max(0, -x0), min(a.shape[1], W_ - x0)):
            for c in range(3):
                out[y + y0, x + x0, c] = max(0.0, out[y + y0, x + x0, c] * m[y, x] + a[y, x, c])


@nb.njit(cache=True, fastmath=True)
def shine(out, alb, X, Y, cx, cy, col, x0, y0, x1, y1):
    """a square with light in the stone: strongest in the middle, its marble shows, a little spills over the edge"""
    for y in range(y0, y1):
        for x in range(x0, x1):
            e = max(abs(X[y, x] - cx), abs(Y[y, x] - cy))
            if e > .85:
                continue
            d = math.hypot(X[y, x] - cx, Y[y, x] - cy)
            v = min(1.0, max(0.0, (.492 - e) / .06))
            v = v * v * (3 - 2 * v) * (.34 + .66 * math.exp(-(d / .40) ** 2))
            if e > .43:
                v += .10 * math.exp(-(e - .43) / .13) * min(1.0, (e - .43) / .06)
            for c in range(3):
                out[y, x, c] += v * col[c] * (.050 + 3.2 * alb[y, x, c] + 1.3 * alb[y, x, 0])


@nb.njit(cache=True, fastmath=True)
def over(out, A, k, r, wk, wr, al, x0, y0):
    H_, W_ = out.shape[:2]
    for y in range(max(0, -y0), min(A.shape[0], H_ - y0)):
        for x in range(max(0, -x0), min(A.shape[1], W_ - x0)):
            a = A[y, x] * al
            if a <= .002:
                continue
            o = out[y + y0, x + x0]
            for c in range(3):
                o[c] = o[c] * (1 - a) + a * (wk[c] * k[y, x, c] + wr[c] * r[y, x, c])
            o[3] = o[3] * (1 - a) + a


@nb.njit(cache=True, fastmath=True)
def over_pm(out, s, x0, y0):
    H_, W_ = out.shape[:2]
    for y in range(max(0, -y0), min(s.shape[0], H_ - y0)):
        for x in range(max(0, -x0), min(s.shape[1], W_ - x0)):
            a = s[y, x, 3]
            if a <= .002:
                continue
            o = out[y + y0, x + x0]
            for c in range(4):
                o[c] = o[c] * (1 - a) + s[y, x, c]


@nb.njit(cache=True, fastmath=True)
def rings(dst, src, disp, box, col1, col2, X, Y):
    """bend the picture of the stone where rain rings run over it, and let their slopes catch the light"""
    x0, y0, x1, y1 = box
    H_, W_ = src.shape[:2]
    for y in range(y0, y1):
        for x in range(x0, x1):
            u, v = disp[y, x, 0], disp[y, x, 1]
            if abs(u) + abs(v) < .02:
                continue
            fx, fy = min(max(x + u, 0.0), W_ - 1.01), min(max(y + v, 0.0), H_ - 1.01)
            i, j = int(fx), int(fy)
            a, b = fx - i, fy - j
            for c in range(3):
                q = (src[j, i, c] * (1 - a) + src[j, i + 1, c] * a) * (1 - b) + (src[j + 1, i, c] * (1 - a) + src[j + 1, i + 1, c] * a) * b
                dst[y, x, c] = q + max(0.0, -v) * col1[c] + max(0.0, u) * col2[c]


@nb.njit(cache=True, fastmath=True)
def ring(disp, X, Y, cx, cy, R, w, amp, x0, y0, x1, y1):
    for y in range(y0, y1):
        for x in range(x0, x1):
            dx, dy = X[y, x] - cx, Y[y, x] - cy
            d = math.sqrt(dx * dx + dy * dy) + 1e-6
            e = (d - R) / w
            if abs(e) > 5:
                continue
            g = amp * math.exp(-e * e / 5) * math.sin(e * 2.1)
            disp[y, x, 0] += g * dx / d
            disp[y, x, 1] -= g * dy / d * .85


@nb.njit(cache=True, fastmath=True)
def tone(x, out, e, vig):
    """soft shoulder that keeps the colour of bright light, a gentle S curve, 8 bit float"""
    H_, W_ = x.shape[:2]
    for i in range(H_):
        for j in range(W_):
            l = 0.0
            for c in range(3):
                l = max(l, x[i, j, c])
            l *= e * vig[i, j]
            k = e * vig[i, j]
            if l > .6:
                k *= (.6 + .4 * (1 - math.exp(-(l - .6) / .55))) / l
            d = min(.75, max(0.0, (l - 1.2) / 6))
            m = l * k / e / vig[i, j]
            for c in range(3):
                y = max(0.0, x[i, j, c]) * k
                y = y * (1 - d) + d * m
                y = y * 12.92 if y <= .0031308 else 1.055 * y ** (1 / 2.4) - .055
                y = y + .16 * (y - .42) * y * (1 - y) * 2
                out[i, j, c] = min(1.0, max(0.0, y)) * 255


# ================================================================================================================ moods
def kick(b):
    """decay after every beat; the bass is silent before 32 and in the breaks"""
    if b < 31 or 61 <= b < 62 or 93 <= b < 95 or 109 <= b < 111:
        return 0.0
    return math.exp(-(b % 1) * 3.0)


def ghost(b):
    """1 while the line that was not played is shown"""
    return smooth((b - (P.CUT_B - .05)) / .1) * (1 - smooth((b - P.CUT_E) / .05))


def mood(b):
    d = smooth((b - 30.95) / 1.05)                       # the city lights up on the bass
    fl = math.exp(-(b - 32) * .9) if b >= 32 else 0
    o = smooth((b - 62.6) / 1.4) * (1 - smooth((b - 88) / .1))
    g = ghost(b)
    k = v3(1, .97, .97) * (1.36 + .06 * d)
    r = v3(1, 1, 1) * (.17 + (.42 + .06 * kick(b) + .75 * fl) * d)
    c = v3(1, 1, 1) * (.13 + (.74 + .10 * kick(b) + .8 * fl) * d)
    k, r, c = k * (1 - .60 * o), r * (1 - .62 * o), c * (1 - .50 * o)
    if g:
        k, r = k * (1 - g) + g * SILV * 1.45, r * (1 - g) + g * v3(.09, .16, .20) * 1.0
        c = c * (1 - g) + g * v3(.24, .29, .46)
    return dict(k=k, r=r, c=c, offer=o, ghost=g, d=d)


# ================================================================================================================ camera
def pmat(X, Y, s, sx, sy, roll=0.0, tx=0.0, ty=0.0, f=2600.0):
    """baked px -> screen px; (X, Y) on the board comes to (sx, sy); s = size; tx, ty tilt a little"""
    cx, cy = K.px(X, Y)
    A = np.array([[s, 0, -s * cx], [0, s, -s * cy], [0, 0, 1.0]])
    c, q = math.cos(roll), math.sin(roll)
    R = np.array([[c, -q, 0], [q, c, 0], [0, 0, 1.0]])
    p = np.array([[1, 0, 0], [0, 1, 0], [tx / f, ty / f, 1.0]])
    return np.array([[1, 0, sx], [0, 1, sy], [0, 0, 1.0]]) @ p @ R @ A


CAM = [  # beat, X, Y, size, screen x, screen y, way
    (11, 4.0, 4.00, 0.703, 540, 1055, "io"),            # a very slow push in through the opening ...
    (18.2, 4.0, 4.02, 0.711, 540, 1053, "io"),
    (21.5, 3.86, 3.86, 0.748, 540, 1048, "io"),         # ... a dip towards d4: 4.Qxd4
    (25.5, 4.0, 4.05, 0.717, 540, 1053, "io"),
    (30.5, 4.0, 4.07, 0.717, 540, 1053, "io"),
    (32, 4.0, 4.05, 0.742, 540, 1050, "in"),
    (34, 4.0, 4.10, 0.722, 540, 1052, "out"),
    (36.3, 4.0, 4.10, 0.724, 540, 1052, "io"),
    (39.5, 3.86, 4.26, 0.762, 540, 1042, "io"),         # and one towards d5: 9...Bxd5 10.exd5
    (44, 4.0, 4.14, 0.731, 540, 1050, "io"),
    (61.5, 4.0, 4.22, 0.746, 540, 1048, "io"),
    (64, 4.0, 4.70, 0.752, 540, 1040, "io"),
    (75, 4.0, 4.90, 0.758, 540, 1035, "io"),
    (88, 4.0, 5.00, 0.766, 540, 1035, "io"),
    (100.9, 4.0, 4.60, 0.761, 540, 1050, "io"),
    (102, 4.0, 4.60, 0.751, 540, 1050, "io"),
    (108, 4.0, 4.90, 0.752, 540, 1040, "io"),
    (115.9, 4.0, 4.90, 0.766, 540, 1040, "io"),
    (120, 4.0, 4.70, 0.748, 540, 1045, "io"),
]


def camera(t):
    b = b_of(t)
    q = CAM[0][1:6] if b <= CAM[0][0] else CAM[-1][1:6]
    for a, z in zip(CAM, CAM[1:]):
        if a[0] <= b < z[0]:
            u = (b - a[0]) / (z[0] - a[0])
            e = dict(io=smooth(u), out=1 - (1 - u) ** 3, **{"in": u ** 2.4})[z[6]]
            q = [m + (n - m) * e for m, n in zip(a[1:6], z[1:6])]
            break
    sh = 0.0
    for l, a in ((32, 7), (112, 9)):
        d = t - t_of(l)
        if 0 <= d < .6:
            sh += a * math.exp(-d * 9) * math.sin(d * 50)
    w = 2 * math.pi * t / 9.0
    return pmat(q[0], q[1], q[2], q[3] + 5 * math.sin(w), q[4] + 4 * math.sin(w * 1.3 + 1) + sh, .0030 * math.sin(w * .8 + .5), .045 * math.sin(w * .9), .040 * math.sin(w * 1.1 + 2))


def at(M, x, y, z=0.0):
    u, v = K.px(x, y, z)
    q = M @ (float(u), float(v), 1.0)
    return q[0] / q[2], q[1] / q[2]


# ================================================================================================================ rain clock
def _speed(b):
    return 1 - .90 * smooth((b - 92.6) / .8) * (1 - smooth((b - 95.8) / .3)) - .975 * smooth((b - 100.9) / .35) * (1 - smooth((b - 119.8) / .3))


_tt = np.arange(-200, NF * 4 + 400) / (FPS * 4)
_vv = np.array([_speed(b_of(v)) for v in _tt])
_cc = np.cumsum(_vv) / (FPS * 4)
rain_speed = lambda t: float(np.interp(t, _tt, _vv))
rain_clock = lambda t: float(np.interp(t, _tt, _cc))


# ================================================================================================================ the board
class Board:
    def __init__(s, plate=False):
        s.g, _ = P.game()
        s.t = [m["t"] for m in s.g]
        s.plate = plate
        y, x = np.mgrid[:K.CH, :K.CW].astype(np.float64)
        a = np.array([K.px(*p) for p in ((0, 0), (8, 0), (8, 8), (0, 8))], np.float32)
        M = cv2.getPerspectiveTransform(a, np.float32([(0, 0), (8, 0), (8, 8), (0, 8)])).astype(np.float64)
        q = M[2, 0] * x + M[2, 1] * y + M[2, 2]
        s.X, s.Y = ((M[0, 0] * x + M[0, 1] * y + M[0, 2]) / q).astype(np.float32), ((M[1, 0] * x + M[1, 1] * y + M[1, 2]) / q).astype(np.float32)
        al = np.load(T / "albedo.npy").astype(np.float32)
        s.alb = cv2.remap(cv2.GaussianBlur(al, (0, 0), 1.0), (s.X + .5) / 9 * al.shape[1], (8.5 - s.Y) / 9 * al.shape[0], cv2.INTER_LINEAR)
        s.S = np.clip(np.load(B / "slab.npy").astype(np.float32), 0, 1) if (B / "slab.npy").exists() else ((np.maximum(np.abs(s.X - 4), np.abs(s.Y - 4)) < 4.53) * 1.0).astype(np.float32)
        s.floor, s.src = np.zeros((K.CH, K.CW, 3), np.float32), None
        s.disp = np.zeros((K.CH, K.CW, 2), np.float32)
        r = np.random.default_rng(21)
        n = 1500
        s.drops = np.c_[np.sort(r.uniform(-2, 48, n)), r.uniform(-.4, 8.4, n), r.uniform(-.4, 8.4, n), r.uniform(.5, 1.2, n)]
        if plate:
            return
        E = {g: np.load(B / f"empty_{g}.npy").astype(np.float32) for g in ("key", "rim")}
        s.Sk, s.Sr, s.on = E["key"].copy(), E["rim"].copy(), {}
        s.E = E
        s.sp = {}
        for p, q in K.poses():
            x0, y0, x1, y1 = K.crop(p, q)
            R = {g: np.load(B / f"{g}_{ord(p)}_{q}.npy").astype(np.float32) for g in (("key", "rim", "own") if p in "Qq" else ("key", "rim"))}
            A = np.clip(np.load(B / f"mat_{ord(p)}_{q}.npy").astype(np.float32), 0, 1)
            h, w = A.shape
            x1, y1 = x0 + w, y0 + h                     # Blender rounds a crop up by a pixel now and then
            e = np.minimum(np.minimum(np.arange(w), np.arange(w)[::-1])[None], np.minimum(np.arange(h), np.arange(h)[::-1])[:, None])
            fade = np.clip(e / 26.0, 0, 1)
            fade = (fade * fade * (3 - 2 * fade)).astype(np.float32)[..., None]
            inner, outer = A > .97, cv2.dilate((A > .01).astype(np.uint8), np.ones((5, 5))) == 0
            _, li = cv2.distanceTransformWithLabels((~inner).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            _, lo = cv2.distanceTransformWithLabels((~outer).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            yy, xx = np.nonzero(A > .002)
            a0, a1, b0, b1 = max(0, xx.min() - 1), xx.max() + 2, max(0, yy.min() - 1), yy.max() + 2
            o = dict(A=A[b0:b1, a0:a1].copy(), x0=x0, y0=y0, ax=int(x0 + a0), ay=int(y0 + b0), foot=K.px(*cen(q)), k=K.depth_scale(*cen(q)))
            for g, v in R.items():
                lut = np.zeros((li.max() + 1, 3), np.float32)
                lut[li[inner]] = v[inner]
                o["c" + g] = np.where(inner[..., None], v, lut[li])[b0:b1, a0:a1].copy()
                d = v - (E[g][y0:y1, x0:x1] if g in E else 0)
                lut = np.zeros((lo.max() + 1, 3), np.float32)
                lut[lo[outer]] = d[outer]
                o["d" + g] = np.where(outer[..., None], d, cv2.GaussianBlur(lut[lo], (0, 0), 3)) * fade
            s.sp[p, q] = o

    # -------------------------------------------------------------------------------------------- the game
    def state(s, t):
        k = sum(1 for v in s.t if v <= t + 1e-6)
        m = s.g[k] if k < len(s.g) else None
        pos = s.g[k - 1]["after"] if k else s.g[0]["before"]
        u = None
        if m:
            d = s.glide(k)
            if t > m["t"] - d:
                u = (t - (m["t"] - d)) / d
        return pos, k, m, u

    @staticmethod
    def glide(k):
        """seconds; the queens' offers take their time"""
        return {34: .62, 36: .46, 38: .46, 44: .5, 46: .42, 47: .36, 48: .30}.get(k, .34)

    def static(s, want):
        for key in [q for q in s.on if q not in want]:
            o = s.sp[key]
            add2(s.Sk, o["dkey"], -1, o["x0"], o["y0"])
            add2(s.Sr, o["drim"], -1, o["x0"], o["y0"])
            del s.on[key]
        for key in want:
            if key not in s.on:
                o = s.sp[key]
                add2(s.Sk, o["dkey"], 1, o["x0"], o["y0"])
                add2(s.Sr, o["drim"], 1, o["x0"], o["y0"])
                s.on[key] = 1

    def field(s, b, m, spots):
        """light on the stone: falls off to the sides; in the offers it gathers round the two queens"""
        q = 8
        X, Y = s.X[::q, ::q], s.Y[::q, ::q]
        L = 1 - .16 * np.clip((np.hypot((X - 4) / 5.6, (Y - 4.4) / 5.6) - .55) / .6, 0, 1)
        for x, y, r, g in spots:
            L = L + g * np.exp(-(((X - x) ** 2 + (Y - y) ** 2) / r ** 2) ** 1.3)
        return cv2.resize(L.astype(np.float32), (K.CW, K.CH), interpolation=cv2.INTER_LINEAR)

    def lit(s, b, k, u):
        """squares that shine: [(square, colour, strength)]"""
        out = []
        t = t_of(b)
        for j in (k - 1, k):
            if not 0 <= j < len(s.g):
                continue
            m = s.g[j]
            white = m["piece"].isupper()
            c = (PINK if white else VIOL) if m["played"] else (v3(.80, .92, 1.1) if white else v3(.40, .55, 1.0))
            if j == k - 1:
                nxt = s.g[k]["t"] - s.glide(k) if k < len(s.g) else 99
                a = 1 - smooth((t - nxt) / .22)
                out += [(m["a"], c, .30 * a), (m["b"], c, .62 * a)]
            else:
                a = smooth((u or 0) * 1.4)
                out += [(m["a"], c, .30 * a), (m["b"], c, .45 * a * a)]
        f = .74 + .26 * math.exp(-(b % 1) * 2.4)
        for on, off in ((64, 68.2), (70, 73.7), (75.5, 79.7), (89, 99)):      # why nobody may touch her
            a = smooth((b - on - .15) / .7) * (1 - smooth((b - off) / .5))
            if a > 0:
                out += [(sq("e8"), RED, 1.15 * a * f)] + [(sq(q), RED, w * a * f) for q, w in (("d8", .30), ("f8", .62), ("g8", .80), ("h8", .62))]
        if 11 < b < 30:                                 # the first words show who they mean
            a = smooth((b - 11.2) / .5) * (1 - smooth((b - 22) / 1.5))
            e = smooth((b - 14) / .5) * (1 - smooth((b - 22) / 1.5))
            pos = s.state(t)[0]
            for q, p in pos.items():
                if p == "Q":
                    out.append((q, PINK, .42 * a))
                if p == "q":
                    out.append((q, VIOL, .50 * a))
                if p == "k":
                    out.append((q, v3(1, .62, .40), .46 * e))
        if b >= 112:
            a = smooth((b - 112) / .3)
            out += [(sq("e8"), RED, .9 * a * f), (sq("f8"), RED, 1.7 * a * f), (sq("h8"), RED, 1.7 * a * f), (sq("g8"), RED, 1.9 * a * f)]
            out += [(sq(q), v3(.55, .74, 1.15), .95 * smooth((b - on) / .4)) for q, on in (("f7", 112.7), ("g7", 113.0), ("h7", 113.3))]
        return [q for q in out if q[2] > .01]

    def compose(s, t):
        """-> premultiplied linear RGBA in the baked picture"""
        b = b_of(t)
        md = mood(b)
        pos, k, m, u = s.state(t)
        kb = kick(b)
        own = {"Q": (.95 + .5 * kb) * (1 - .45 * md["ghost"]), "q": (.95 + .5 * kb) * (1 - .55 * md["ghost"])}
        mv, gone = [], None
        if u is not None:
            mv.append((m["piece"], m["a"], m["b"], u))
            if m["rook"]:
                mv.append(("R" if m["piece"] == "K" else "r", *m["rook"], u))
            if m["cap"]:
                gone = (m["before"][m["b"]], m["b"], clamp((.96 - u) / .34))
        still = {(p, q) for q, p in pos.items() if not any(q == a for _, a, _, _ in mv)}
        if gone:
            still.discard((gone[0], gone[1]))
        hero = []                                       # where the two queens are now
        for p, q in still:
            if p in "Qq":
                hero.append((p, *cen(q)))
        for p, a, z, v in mv:
            if p in "Qq":
                e = io(v)
                (x0, y0), (x1, y1) = cen(a), cen(z)
                hero.append((p, x0 + (x1 - x0) * e, y0 + (y1 - y0) * e))
        of = md["offer"]
        spots = [(x, y, 1.25, 2.4 * of) for _, x, y in hero] if of else []
        L = s.field(b, md, spots)
        if s.plate:
            n = s.plate if isinstance(s.plate, int) else k
            n = 0 if k == 0 else k
            R = [cv2.resize(np.load(B / f"plate{n}_{g}.npy").astype(np.float32), (K.CW, K.CH), interpolation=cv2.INTER_CUBIC) for g in ("key", "rim", "own")]
            A = np.clip(cv2.resize(np.load(B / f"plate{n}_mat.npy").astype(np.float32), (K.CW, K.CH), interpolation=cv2.INTER_LINEAR), 0, 1)
            out = np.zeros((K.CH, K.CW, 4), np.float32)
            fl = np.zeros((K.CH, K.CW, 3), np.float32)
            floor_mix(fl, R[0], R[1], md["k"], md["r"], L)
            pale(fl, md["ghost"])
            Q = np.clip(cv2.resize(np.load(B / f"plate{n}_matb.npy").astype(np.float32), (K.CW, K.CH), interpolation=cv2.INTER_LINEAR), 0, 1)[..., None]
            k2, r2 = black(md)
            fl = fl * (1 - Q) + Q * np.maximum(R[0] * k2 + R[1] * r2, 0)
            fl += np.maximum(R[2], 0) * own["Q"]
            pc = fl.copy()
            for q, c, a in s.lit(b, k, u):
                s.square(fl, q, c * a)
            fl = fl * (1 - A[..., None]) + pc * A[..., None]
            al = np.maximum(s.S, A)
            out[..., :3], out[..., 3] = fl * al[..., None], al
            return out, md, hero
        s.static(still)
        F = s.floor
        floor_mix(F, s.Sk, s.Sr, md["k"], md["r"], L)
        one = v3(1, 1, 1)
        lp = lambda p: 1 + (1.7 * of if p in "Qq" else 0)
        kb2, rb2 = black(md)
        if gone and gone[2] > 0:
            o = s.sp[gone[0], gone[1]]
            add(F, o["dkey"], md["k"] * gone[2], o["x0"], o["y0"])
            add(F, o["drim"], md["r"] * gone[2], o["x0"], o["y0"])
        for p, q in still:
            if p in "Qq":
                o = s.sp[p, q]
                add(F, o["down"], one * own[p], o["x0"], o["y0"])
        layers = []
        for p, a, z, v in mv:
            mul, fl, pm, (x0, y0), yy = s.moving(p, a, z, v, md, own.get(p, 0), lp(p), t)
            muladd(F, mul, fl, x0, y0)
            layers.append((yy, "m", pm, x0, y0))
        pale(F, md["ghost"])
        for q, c, a in s.lit(b, k, u):
            s.square(F, q, c * a)
        s.rain(F, t, md)
        out = np.empty((K.CH, K.CW, 4), np.float32)
        out[..., :3], out[..., 3] = F * s.S[..., None], s.S
        for p, q in still:
            layers.append((cen(q)[1], "s", p, q, 1.0))
        if gone and gone[2] > 0:
            layers.append((cen(gone[1])[1] + .01, "s", gone[0], gone[1], gone[2]))
        for l in sorted(layers, key=lambda v: -v[0]):
            if l[1] == "m":
                over_pm(out, *l[2:])
                continue
            p, q, al = l[2:]
            o = s.sp[p, q]
            w = lp(p)
            if p in "Qq":
                c = o["ckey"] * ((md["k"] if p == "Q" else kb2) * w) + o["crim"] * ((md["r"] if p == "Q" else rb2) * w) + o["cown"] * own[p]
                over_pm(out, np.dstack([c * o["A"][..., None] * al, o["A"] * al]).astype(np.float32), o["ax"], o["ay"])
            else:
                over(out, o["A"], o["ckey"], o["crim"], *((md["k"], md["r"]) if p.isupper() else (kb2, rb2)), al, o["ax"], o["ay"])
        return out, md, hero

    def square(s, F, q, c):
        x, y = cen(q)
        X, Y = K.px([x - .85, x + .85, x - .85, x + .85], [y - .85, y - .85, y + .85, y + .85])
        shine(F, s.alb, s.X, s.Y, x, y, c.astype(np.float32), max(0, int(X.min())), max(0, int(Y.min())), min(K.CW, int(X.max()) + 1), min(K.CH, int(Y.max()) + 1))

    def lift(s, p, a, z, v):
        if p in "nN" or (p in "rR" and abs(a - z) in (2, 3) and chess.square_rank(a) in (0, 7) and s._castle(a, z)):
            return .52 * math.sin(math.pi * io(v, 1.6))
        return .0

    def _castle(s, a, z):
        return (chess.square_name(a), chess.square_name(z)) in (("h1", "f1"), ("h8", "f8")) and any(m["rook"] == (a, z) for m in s.g)

    def moving(s, p, a, z, v, md, own, w, t):
        """the gliding piece between its two baked places, with a shutter of half a frame"""
        A, Z = s.sp[p, a], s.sp[p, z]
        (xa, ya), (xz, yz) = cen(a), cen(z)
        kk = next(i for i, m in enumerate(s.g) if m["t"] > t - 1e-6)
        dv = .5 / FPS / s.glide(kk)
        far = math.hypot(*(np.subtract(K.px(xa, ya), K.px(xz, yz))))
        n = int(np.clip(far * abs(io(v + dv / 2) - io(v - dv / 2)) / 3.5, 1, 14))
        st = []
        for j in range(n):
            q = v + dv * ((j + .5) / n - .5)
            e = io(q)
            x, y = xa + (xz - xa) * e, ya + (yz - ya) * e
            st.append((e, K.px(x, y), K.depth_scale(x, y), s.lift(p, a, z, q)))
        bx = []
        for o in (A, Z):
            h, wd = o["dkey"].shape[:2]
            for e, f, k, l in st:
                r = k / o["k"]
                bx.append((f[0] + (o["x0"] - o["foot"][0]) * r, f[1] + (o["y0"] - o["foot"][1]) * r - l * k, f[0] + (o["x0"] + wd - o["foot"][0]) * r, f[1] + (o["y0"] + h - o["foot"][1]) * r + l * k))
        bx = np.array(bx)
        x0, y0, x1, y1 = int(bx[:, 0].min()) - 2, int(bx[:, 1].min()) - 2, int(bx[:, 2].max()) + 3, int(bx[:, 3].max()) + 3
        fl, pm, mul = np.zeros((y1 - y0, x1 - x0, 3), np.float32), np.zeros((y1 - y0, x1 - x0, 4), np.float32), np.ones((y1 - y0, x1 - x0), np.float32)
        k2, r2 = (md["k"], md["r"]) if p.isupper() else black(md)
        for o, first in ((A, 1), (Z, 0)):
            c = o["ckey"] * (k2 * w) + o["crim"] * (r2 * w) + (o["cown"] * own if own else 0)
            src = np.dstack([c * o["A"][..., None], o["A"]]).astype(np.float32)
            h, wd = o["dkey"].shape[:2]
            here = np.s_[o["y0"]:o["y0"] + h, o["x0"]:o["x0"] + wd]
            d = (o["dkey"] * md["k"] + o["drim"] * md["r"]).astype(np.float32)
            em = (s.E["key"][here] * md["k"] + s.E["rim"][here] * md["r"]).sum(2) + 1e-4
            dark = cv2.GaussianBlur(np.clip(np.minimum(d.sum(2), 0) / em, -1, 0).astype(np.float32), (0, 0), 1.6)
            d = np.maximum(d, 0) * (d.sum(2, keepdims=True) > 0)
            if own:
                d = d + o["down"] * own
            d = d.astype(np.float32)
            for e, f, k, l in st:
                g = (1 - e) if first else e
                if g < .004:
                    continue
                r = k / o["k"]
                N = np.float32([[r, 0, f[0] + (o["x0"] - o["foot"][0]) * r - x0], [0, r, f[1] + (o["y0"] - o["foot"][1]) * r - y0]])
                M = np.float32([[r, 0, f[0] + (o["ax"] - o["foot"][0]) * r - x0], [0, r, f[1] + (o["ay"] - o["foot"][1]) * r - y0]])
                N[1, 2] += .55 * l * k                 # its mirror image sinks as it rises
                fl += cv2.warpAffine(d, N, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR) * (g / n * (1 - .55 * min(1, l * 1.6)))
                mul += cv2.warpAffine(dark, N, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR) * (g / n * (1 - .55 * min(1, l * 1.6)))
                M[1, 2] -= l * k * .53
                pm += cv2.warpAffine(src, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR) * (g / n)
        e = io(v)
        yy = ya + (yz - ya) * e - (.5 if s.lift(p, a, z, v) > .05 else 0)
        return mul, fl, pm, (x0, y0), yy

    def rain(s, F, t, md):
        q, sp = rain_clock(t), rain_speed(t)
        ev = [(q - a, x, y, g, .42) for a, x, y, g in s.drops[(s.drops[:, 0] > q - .85) & (s.drops[:, 0] < q)]]
        for i in range(max(0, len(s.g) - 60), len(s.g)):         # every landing sends a ring through the water
            d = t - s.t[i]
            if 0 < d < 1.1:
                z = 1.0 if s.g[i]["piece"] in "Qq" else .72
                ev += [(d, *cen(s.g[i]["b"]), 2.0, z)]
        if not ev:
            return
        s.disp[:] = 0
        lo = [K.CW, K.CH, 0, 0]
        for d, x, y, g, z in ev:
            T_ = .85 if z == .42 else 1.1
            R = (.05 + 1.5 * d ** .8) * z
            w = .034 * z + .030 * d
            m = R + 5 * w
            X, Y = K.px([x - m, x + m, x - m, x + m], [y - m, y - m, y + m, y + m])
            bx = max(0, int(X.min())), max(0, int(Y.min())), min(K.CW, int(X.max()) + 1), min(K.CH, int(Y.max()) + 1)
            if bx[2] <= bx[0] or bx[3] <= bx[1]:
                continue
            ring(s.disp, s.X, s.Y, x, y, R, w, 3.2 * g * (1 - d / T_) ** 1.5, *bx)
            lo = [min(lo[0], bx[0]), min(lo[1], bx[1]), max(lo[2], bx[2]), max(lo[3], bx[3])]
        src = F.copy()
        c1 = (md["r"] * v3(.075, .035, .085) + md["k"] * v3(.009, .009, .010)) * 1.0
        rings(F, src, s.disp, tuple(lo), c1.astype(np.float32), (c1 * .6).astype(np.float32), s.X, s.Y)


def black(md):
    """light on the black pieces: more than on the stone, and violet, so that they stand out on a phone"""
    g = md["ghost"]
    return (md["k"] * 1.25).astype(np.float32), ((md["r"] * 1.7 + .16) * (v3(1, 1, 1.22) * (1 - g) + g * v3(.9, 1.1, 1.5))).astype(np.float32)


def pale(F, g):
    """the line that was not played: the colour leaves the stone"""
    if g > .01:
        l = (F @ v3(.42, .42, .16))[..., None] * v3(.86, 1.0, 1.28) * 1.25
        F *= 1 - .62 * g
        F += l * .62 * g


def add2(S, d, sg, x0, y0):
    S[y0:y0 + d.shape[0], x0:x0 + d.shape[1]] += sg * d


# ================================================================================================================ rain, petals, words
def im(a):
    return skia.Image.fromarray(np.ascontiguousarray(a), colorType=skia.ColorType.kRGBA_8888_ColorType).makeRasterImage()


LIN = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)


class Air:
    def __init__(s):
        r = np.random.default_rng(3)
        s.rn = [np.c_[r.uniform(-100, 1240, n), r.uniform(0, 1, n), r.uniform(.8, 1.2, n), r.integers(0, 3, n)] for n in (120, 46, 9)]
        s.pt = {}
        for c in ("red", "pale", "dark"):
            for k in range(3):
                f = B / f"petal_{c}_{k}.npy"
                if not f.exists():
                    continue
                q = []
                for a in np.load(f).astype(np.float32):
                    al = np.clip(a[..., 3], 0, 1)
                    v = a[..., :3] / np.maximum(al, .02)[..., None] * dict(red=1.0, pale=.75, dark=2.2)[c]
                    o = np.empty_like(v)
                    tone(v, o, 1.0, np.ones(al.shape, np.float32))
                    q.append(np.dstack([o, al * 255]).astype(np.uint8))
                s.pt[c, k] = [im(x).withDefaultMipmaps() for x in q]
                s.pt[c, k, "far"] = [im(cv2.GaussianBlur(np.pad(x, ((30, 30), (30, 30), (0, 0)), mode="constant"), (0, 0), 9)).withDefaultMipmaps() for x in q[::2]]
        n = 16                                          # most of them fall at the sides, the large blurred ones only there
        side = r.random(n) < .5
        nr = np.arange(n) % 4 == 3
        x = np.where(nr, np.where(side, r.uniform(-70, 40, n), r.uniform(1040, 1150, n)), np.where(np.arange(n) % 3 == 0, r.uniform(250, 830, n), np.where(side, r.uniform(-20, 190, n), r.uniform(890, 1100, n))))
        s.fall = np.c_[x, r.uniform(0, 1, n), r.uniform(.6, 1.2, n), r.uniform(0, 6.28, n), r.integers(0, 3, n), r.uniform(.5, 1.6, n), nr]

    def rain(s, c, t, k=1.0):
        q, v = rain_clock(t), rain_speed(t)
        tint = ((.95, .72, .86), (.78, .74, 1.0), (.92, .90, 1.0))
        for l, (sp, wd, al) in zip(s.rn, ((1500, 1.3, .17), (2350, 2.0, .20), (3700, 5.0, .085))):
            for x, y0, f, h in l:
                y = (y0 * 2300 + q * sp * f) % 2300 - 190
                L = max(3.0, sp * f * v / 34)
                a = al * (.75 + .5 * (f - .8)) * k * (1 + 1.6 * (1 - v))
                dx = -.075 * L
                p = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=wd * (1 + .9 * (1 - v)), StrokeCap=skia.Paint.kRound_Cap, BlendMode=skia.BlendMode.kPlus, Color4f=skia.Color4f(*tint[int(h)], min(1, a)))
                if wd > 4:
                    p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.4))
                xx = x - .075 * y
                c.drawLine(xx, y, xx - dx, y - L, p)

    def petal(s, c, key, turn, x, y, size, rot, a):
        if key not in s.pt or a <= .01:
            return
        f = s.pt[key]
        i = f[int(turn * len(f)) % len(f)]
        z = size / 200
        c.save()
        c.translate(x, y)
        c.rotate(rot)
        c.scale(z, z)
        p = skia.Paint(AntiAlias=True)
        p.setAlphaf(clamp(a))
        c.drawImage(i, -i.width() / 2, -i.height() / 2, LIN, p)
        c.restore()

    def falling(s, c, t, near, k=1.0, calm=False):
        q = rain_clock(t)
        for x0, y0, f, ph, kd, w, nr in s.fall:
            if bool(nr) != near:
                continue
            sp = (150 if not nr else 300) * f
            y = (y0 * 2200 + q * sp) % 2200 - 140
            x = x0 + 46 * math.sin(ph + q * w * 1.3) + (24 if nr else 0) * math.sin(q * 2 + ph)
            z = (46 + 26 * f) if not nr else 190 + 90 * f
            if not nr and 200 < x < 880 and calm:       # in the 3D shots and where time stands still nothing hangs in front of the pieces
                continue
            if not nr and 150 < x < 930:                # never in front of the words
                k0 = clamp(abs(y - 300) / 40 - 4.6)
            else:
                k0 = 1.0
            s.petal(c, ("red", int(kd), "far") if nr else ("red", int(kd)), q * w * .42 + ph, x, y, z, math.degrees(.8 * math.sin(ph + q * w)), k * k0 * (.95 if not nr else .70))

    def burst(s, c, d, x, y, col, seed, z):
        """what is taken turns into petals"""
        if not 0 <= d < 1.5:
            return
        r = np.random.default_rng(seed)
        for i in range(11):
            a, v = r.uniform(-math.pi, 0), r.uniform(120, 460) * z
            vx, vy = math.cos(a) * v, math.sin(a) * v * .9 - 70 * z
            e = (1 - math.exp(-2.6 * d)) / 2.6
            px, py = x + vx * e + 14 * math.sin(d * 5 + i), y + vy * e + 210 * z * (d - e) * .9
            w = r.uniform(.7, 1.5)
            life = r.uniform(.8, 1.45)
            s.petal(c, (col, int(r.integers(3))), d * w + i * .13, px, py, r.uniform(30, 52) * z, r.uniform(0, 360) + 90 * d * w, clamp((life - d) * 3) * clamp(d * 14))


FONT = {k: None for k in ("Bold", "SemiBold", "BoldItalic")}


def face(k):
    if FONT[k] is None:
        FONT[k] = skia.Typeface.MakeFromFile(str(P.ROOT / f"edits/two-queens/fonts/Cormorant-{k}.ttf"))
    return FONT[k]


IV, PK, VI, SI = (.985, .945, .93), (1.0, .50, .66), (.72, .60, 1.0), (.84, .90, .98)
# in, out, first baseline, leading, size, lines: (word, beat, colour)
TEXT = [
    (11.0, 23.0, 262, 132, 150, [[("two", 11.0, IV), ("queens.", 11.0, IV)], [("one", 14.0, IV), ("king.", 14.5, IV)]]),
    (64.5, 74.6, 236, 118, 132, [[("she", 64.5, PK), ("followed", 65.5, IV), ("her", 66.5, VI)], [("everywhere.", 70, IV)]]),
    (75.5, 87.6, 236, 118, 132, [[("touch", 75.5, IV), ("her,", 76.5, PK)], [("and", 78, IV), ("you", 78.5, IV), ("lose.", 79, IV)]]),
    (97.0, 100.9, 300, 150, 176, [[("black", 97, IV)], [("resigned.", 98, IV)]]),
    (112.0, 119.7, 372, 0, 236, [[("mate.", 112, IV)]]),
]


def words(c, t):
    b = b_of(t)
    for b0, b1, y0, lead, size, lines in TEXT:
        if not b0 - .2 < b < b1:
            continue
        go = smooth((b1 - b) / .7)
        f = skia.Font(face("Bold"), size)
        f.setSubpixel(True)
        f.setEdging(skia.Font.Edging.kAntiAlias)
        sp = f.measureText(" ") * 1.05
        for i, ln in enumerate(lines):
            wd = [f.measureText(q[0]) for q in ln]
            x = 540 - (sum(wd) + sp * (len(ln) - 1)) / 2
            y = y0 + i * lead
            for (s, bw, col), q in zip(ln, wd):
                u = (t - t_of(bw) + (.03 if size > 200 else 0)) / (.13 if size > 200 else .42) if bw > 11.2 else 1.0
                if u > 0:
                    a = smooth(u) * go
                    bl = (1 - smooth(u)) * 9
                    yy = y + 16 * (1 - smooth(u))
                    c.drawString(s, x, yy + 5, f, skia.Paint(AntiAlias=True, Color4f=skia.Color4f(.02, 0, .03, .75 * a), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 15)))
                    if col in (PK, VI):                 # the word has the light of the queen it means
                        g = (1, .12, .36) if col is PK else (.42, .20, 1)
                        c.drawString(s, x, yy, f, skia.Paint(AntiAlias=True, BlendMode=skia.BlendMode.kPlus, Color4f=skia.Color4f(*g, .75 * a), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 17)))
                    p = skia.Paint(AntiAlias=True, Color4f=skia.Color4f(*col, a))
                    if bl > .6:
                        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, bl))
                    c.drawString(s, x, yy, f, p)
                x += q + sp
    a = smooth((b - 101) / .6) * smooth((P.CUT_E - b) / .3)
    if a > 0:                                           # said all the time while the line runs
        f = skia.Font(face("BoldItalic"), 62)
        f.setSubpixel(True)
        s = "not played"
        q = f.measureText(s)
        y = 196 if b < 111.9 else 196
        c.drawString(s, 540 - q / 2, y + 3, f, skia.Paint(AntiAlias=True, Color4f=skia.Color4f(0, 0, .03, .8 * a), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 9)))
        c.drawString(s, 540 - q / 2, y, f, skia.Paint(AntiAlias=True, Color4f=skia.Color4f(*SI, a)))
        for d in (-1, 1):
            c.drawLine(540 + d * (q / 2 + 26), y - 17, 540 + d * (q / 2 + 150), y - 17, skia.Paint(AntiAlias=True, StrokeWidth=2.2, Color4f=skia.Color4f(*SI, .7 * a)))
    a = smooth((b - 120.6) / .9)
    if a > 0:
        for s, y, size, k, col in (("CamefromXegave", 300, 84, "Bold", IV), ("adams - torre, 1920", 384, 69, "SemiBold", (.93, .84, .88))):
            f = skia.Font(face(k), size)
            f.setSubpixel(True)
            x = 540 - f.measureText(s) / 2
            c.drawString(s, x, y + 3, f, skia.Paint(AntiAlias=True, Color4f=skia.Color4f(.02, 0, .03, .75 * a), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 10)))
            c.drawString(s, x, y, f, skia.Paint(AntiAlias=True, Color4f=skia.Color4f(*col, a)))


# ================================================================================================================ one picture
class Film:
    def __init__(s, plate=False, scale=1.0, shots="film"):
        s.b = Board(plate)
        s.k, s.shots = scale, shots
        s.w, s.h = int(W * scale), int(H * scale)
        s.air = Air()
        s.back = np.load(T / "backdrop.npy").astype(np.float32)
        y, x = np.mgrid[:s.h, :s.w].astype(np.float32)
        d = np.hypot((x / s.w - .5) / .78, (y / s.h - .52) / .80)
        s.vig = (1 - .50 * np.clip(d - .40, 0, 1) ** 1.5).astype(np.float32)
        yy = y / s.h * H
        s.scrim = np.exp(-((yy - 300) / 230) ** 4).astype(np.float32)
        r = np.random.default_rng(9)
        g = r.normal(0, 1, (s.h + 64, s.w + 64)).astype(np.float32)
        s.grain = (g * .6 + cv2.GaussianBlur(g, (0, 0), .9) * 1.4) * 1.9
        s.buf = np.zeros((s.h, s.w, 4), np.uint8)
        s.sf = skia.Surface(s.buf)

    def which(s, b):
        return next((n for a, z, n in CUT3D if a <= b + 1e-6 < z), None)

    def board(s, t):
        """linear screen picture of the board film"""
        cv, md, _ = s.b.compose(t)
        Z = np.diag([s.k, s.k, 1.0])
        h = .5 / FPS
        M0, M1 = camera(t - h / 2), camera(t + h / 2)
        v = max(math.dist(at(M0, *p), at(M1, *p)) for p in ((0, 0), (8, 0), (0, 8), (8, 8)))
        n = int(np.clip(v * s.k / 2.5, 1, 6))
        acc = np.zeros((s.h, s.w, 4), np.float32)
        for j in range(n):
            M = Z @ camera(t + h * ((j + .5) / n - .5))
            acc += cv2.warpPerspective(cv, M, (s.w, s.h), flags=cv2.INTER_LINEAR) / n
        M = camera(t)
        cx, cy = at(M, 4, 4)
        z = 1 + (np.linalg.norm(M[:2, 0]) / .705 - 1) * .30
        bg = cv2.warpAffine(s.back, np.float32([[z * s.k, 0, (540 - 750 * z + (cx - 540) * .25) * s.k], [0, z * s.k, (430 - 700 * z + (cy - 1010) * .22) * s.k]]), (s.w, s.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        g = md["ghost"]
        bg = bg * md["c"] if not g else (bg * (1 - g) + g * (bg.mean(2, keepdims=True) * 1.5)) * md["c"]
        # the slab keeps the street behind it dark
        return acc[..., :3] + bg * (1 - acc[..., 3:]), md, M

    def frame(s, i):
        t = i / FPS
        b = b_of(t)
        w = s.which(b)
        if w:
            f = next(q for q in (P.BUILD / s.shots / w / f"{j:04d}.exr" for j in range(i, i - 8, -1)) if q.exists() or s.shots != "prev")
            x = exr(f)[..., :3]
            x = cv2.resize(x, (s.w, s.h), interpolation=cv2.INTER_CUBIC if x.shape[1] < s.w else cv2.INTER_AREA)
            x, md, M = np.maximum(x, 0), mood(b), None
        else:
            x, md, M = s.board(t)
        return s.finish(x, t, b, w, M, i)

    def finish(s, x, t, b, w, M, i):
        md, x = mood(b), np.ascontiguousarray(x.astype(np.float32))
        tx = max([smooth((b - a[0]) / 1.0) * smooth((a[1] - b) / .7) for a in TEXT] + [1.5 * smooth((b - 120.2) / .8)])
        x *= (1 - (.34 if not w else .22) * tx * s.scrim)[..., None]            # a calmer sky behind the words
        q = cv2.resize(x, (s.w // 4, s.h // 4), interpolation=cv2.INTER_AREA)
        l = q.max(2, keepdims=True)
        hot = q * np.clip((l - .55) / .9, 0, 1)
        g = cv2.GaussianBlur(hot, (0, 0), 5 * s.k) * .20 + cv2.GaussianBlur(hot, (0, 0), 17 * s.k) * .20 + cv2.GaussianBlur(q, (0, 0), 30 * s.k) * .055
        x = x * .965 + cv2.resize(g, (s.w, s.h), interpolation=cv2.INTER_LINEAR)
        o = np.empty_like(x)
        e = 1.12
        for c0 in (P.CUT_B, P.CUT_E):                   # the world changes in a flash of light
            if 0 <= b - c0 < 2:
                e *= 1 + 1.3 * math.exp(-(b - c0) * BEAT * 11)
        fade = smooth((b - (P.END - 1.0)) / .95)
        tone(x, o, e, s.vig * (1 - .999 * fade) + 1e-6)
        if not w:                                       # board film: middle tones up for a phone in daylight, blacks and glow stay
            v = o.max(2) / 255
            o *= (1 + .19 * np.exp(-((v - .34) / .24) ** 2))[..., None]
        s.buf[..., :3] = np.clip(o + .5, 0, 255).astype(np.uint8)
        s.buf[..., 3] = 255
        c = s.sf.getCanvas()
        c.save()
        c.scale(s.k, s.k)
        rk = (.42 + .58 * md["d"]) * (1 - fade)
        s.air.falling(c, t, False, (.0 if b < 31 else smooth((b - 31) / 1.5)) * (1 - fade), bool(w) or md["ghost"] > .5)
        if M is not None:
            for j, m in enumerate(s.b.g):
                if m["cap"] and 0 <= t - m["t"] < 1.5:
                    X, Y = cen(m["b"])
                    px, py = at(M, X, Y, .35)
                    s.air.burst(c, t - m["t"], px, py, "pale" if m["before"][m["b"]].isupper() else "dark", j, 1.0)
        s.air.rain(c, t, rk)
        s.air.falling(c, t, True, (.0 if b < 31 else smooth((b - 31) / 1.5)) * (1 - fade) * (1 if not (62 < b < 88) else .5) * (1 - .65 * md["ghost"]))
        words(c, t)
        c.restore()
        s.sf.flushAndSubmit()
        z = s.buf[..., :3].astype(np.float32)
        r = np.random.default_rng(i)
        a, d = r.integers(0, 64, 2)
        n = s.grain[a:a + s.h, d:d + s.w] * (1 if i % 2 else -1)
        z += n[..., None] * (1.05 - .5 * z[..., 1:2] / 255) * (1 - .7 * fade)
        return np.clip(z + .5, 0, 255).astype(np.uint8)


def exr(path):
    import OpenEXR
    c = OpenEXR.File(str(path)).channels()
    k = next((c[q] for q in ("RGBA", "RGB") if q in c), None)
    return np.asarray(k.pixels if k is not None else np.stack([c[q].pixels for q in "RGB"], -1), np.float32)


def main():
    w = sys.argv[1]
    if w == "still":
        F = Film(plate="plate" in sys.argv, shots="stills" if "stills" in sys.argv else "film")
        for q in sys.argv[2].split(","):
            t0 = time.time()
            i = int(round(t_of(float(q)) * FPS))
            cv2.imwrite(str(P.BUILD / f"still_{float(q):06.2f}.png"), F.frame(i)[..., ::-1])
            print(q, "%.1f s" % (time.time() - t0), flush=True)
    elif w in ("preview", "final"):
        # film.py final 1/3      this worker's share of the pieces of 53 frames; every piece is encoded at once, a finished one is kept
        d = P.BUILD / w
        d.mkdir(exist_ok=True)
        i0, n0 = (int(v) for v in sys.argv[2].split("/")) if len(sys.argv) > 2 else (1, 1)
        only = [int(v) for v in sys.argv[3].split("-")] if len(sys.argv) > 3 else (0, NF)
        todo = [a for k, a in enumerate(range(0, NF, STEP)) if k % n0 == i0 - 1 and a + STEP > only[0] and a < only[1] and not (d / f"{a:04d}.mkv").exists()]
        if not todo:
            return
        F, n, t0 = Film(scale=.5 if w == "preview" else 1.0, shots="prev" if w == "preview" else "film"), 0, time.time()
        for a in todo:
            tmp = d / f"{a:04d}.part.mkv"
            ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{F.w}x{F.h}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-threads", "1",
                                   "-crf", "15" if w == "final" else "20", "-preset", "medium", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", str(tmp)], stdin=subprocess.PIPE)
            for i in range(a, min(NF, a + STEP)):
                ff.stdin.write(F.frame(i).tobytes())
                n += 1
            ff.stdin.close()
            assert ff.wait() == 0
            tmp.rename(d / f"{a:04d}.mkv")
            print(time.strftime("%H:%M:%S"), a, "%.2f s a frame" % ((time.time() - t0) / n), flush=True)
    elif w == "encode":
        d = P.BUILD / sys.argv[2]
        (d / "list.txt").write_text("".join(f"file '{a:04d}.mkv'\n" for a in range(0, NF, STEP)))
        # one clean encode with exact time stamps: the pieces count in milliseconds
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-i", str(d / "list.txt"), "-vf", f"setpts=N/({FPS}*TB)", "-r", str(FPS), "-c:v", "libx264", "-threads", "3", "-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p",
                        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-video_track_timescale", "15360", "-movflags", "+faststart", str(P.BUILD / f"{sys.argv[2]}_v.mp4")], check=True)


if __name__ == "__main__":
    main()
