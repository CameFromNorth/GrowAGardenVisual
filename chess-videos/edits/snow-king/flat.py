"""The board of the film: flat, seen straight from above, photographed pieces on it (sprites of edits/queen-for-king). Winter light that turns to
firelight as the black king comes down. Everything in linear light, clock = seconds of the song."""
import math
from functools import lru_cache

import chess
import cv2
import numba as nb
import numpy as np

import plan as P
import state as S
from state import clamp, io, lerp, smooth

W, H = P.W, P.H
SQ, BX, BY = 125.0, 40.0, 598.0                         # size of a square, left and top edge of the board on screen
PX = SQ * 1.10                                          # px a unit of the pieces
FOOT = .845
SPR = P.ROOT / "build/edits/queen-for-king/sprites"
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
v3 = lambda *a: np.array(a, np.float32)
TS = 2                                                  # the board picture is kept at twice the size
sq_xy = lambda f, r: (BX + (f + .5) * SQ, BY + (7 - r + FOOT) * SQ)


# ================================================================================================================ things that are made once
def value(n, m, cell, seed):
    g = np.random.default_rng(seed).normal(0, 1, (n // cell + 3, m // cell + 3)).astype(np.float32)
    return cv2.resize(g, (g.shape[1] * cell, g.shape[0] * cell), interpolation=cv2.INTER_CUBIC)[:n, :m]


def fbm(n, m, cell, seed, o=5):
    return sum(value(n, m, max(2, cell >> k), seed + k) * .55 ** k for k in range(o))


@lru_cache(None)
def board():
    """squares of packed snow and night-blue ice, a rim, and how early the frost of the edge thaws at every point"""
    n = int(8 * SQ * TS)
    y, x = np.mgrid[:n, :n].astype(np.float32) / (SQ * TS)
    lt = ((x.astype(int) + y.astype(int)) % 2 == 0)[..., None]
    a, b, c = fbm(n, n, 128, 1), fbm(n, n, 24, 11, 4), np.random.default_rng(3).normal(0, 1, (n, n)).astype(np.float32)
    c = cv2.GaussianBlur(c, (0, 0), 1.1) * 3
    snow = v3(.545, .630, .740) * (1 + .050 * a + .030 * b + .030 * c)[..., None]
    veins = np.exp(-(np.abs(fbm(n, n, 200, 31) - .1) / .045) ** 2)
    ice = v3(.0150, .0270, .0600) * (1 + .20 * a + .10 * b + .05 * c)[..., None] + v3(.030, .050, .085) * (veins * .55)[..., None]
    e = np.minimum(np.minimum(x % 1, 1 - x % 1), np.minimum(y % 1, 1 - y % 1))
    t = np.where(lt, snow, ice) * (1 - .10 * np.exp(-(e / .035) ** 2))[..., None]
    d = np.minimum(np.minimum(x, 8 - x), np.minimum(y, 8 - y))
    f = .95 * np.exp(-d / .030) + (.55 * np.abs(fbm(n, n, 10, 61, 3)) + .25 * np.abs(fbm(n, n, 40, 51, 3))) * np.exp(-(d / .060) ** 1.3)       # a fine icy hem, never into a square
    return t.astype(np.float32), f.astype(np.float32), (.90 + .10 * np.clip(c * .5 + b * .4, -1, 1)).astype(np.float32)


def line(a, l, fx, fy, U, wd, tone, strong):
    m = int(.07 * U)
    a, l = (cv2.copyMakeBorder(v, m, m, m, m, cv2.BORDER_CONSTANT, value=0) for v in (a, l))
    d = cv2.distanceTransform((a < .5).astype(np.uint8), cv2.DIST_L2, 5)
    o = np.clip(wd * U - d + .5, 0, 1).astype(np.float32) * strong
    c = l[..., None] * a[..., None] + np.asarray(tone, np.float32) * (o * (1 - a))[..., None]
    return c.astype(np.float32), (a + o * (1 - a)).astype(np.float32), fx + m, fy + m


@lru_cache(None)
def sprites():
    """premultiplied colour, matte, foot, unit; and the soft shadow"""
    out = {}
    for c in "wb":
        for k, n in KIND.items():
            l = cv2.imread(str(SPR / f"{c}_{n}_c.png"), -1)
            l = (l if l.ndim == 2 else l[..., 0]).astype(np.float32) / 65535
            a = cv2.imread(str(SPR / f"{c}_{n}_c_m.png"), -1).astype(np.float32) / 255
            fx, fy, U = np.load(SPR / f"{c}_{n}_c.npy")
            if c == "w":
                l = l * 2.35
                l = np.where(l < .55, l * (.55 + .45 * l / .55), l)
                l = np.where(l > .80, .80 + (1 - np.exp(-(l - .80) / .50)) * .50, l)
                d = cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5)
                l = l * (1 - .50 * np.exp(-(d / (.016 * U)) ** 1.5))
                q, m, x, y = line(a, l.astype(np.float32), fx, fy, U, .020, (.012, .020, .045), .95)
            else:
                q, m, x, y = line(a, (1.05 * np.maximum(l - .012, 0) ** 1.18 + .004).astype(np.float32), fx, fy, U, .027, (.62, .80, 1.05), .95)
            s = cv2.copyMakeBorder(m, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=0)
            sh = cv2.GaussianBlur(cv2.resize(s, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), (0, 0), 9)
            out[k.upper() if c == "w" else k] = [(q, m, x, y, U), (cv2.resize(q, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), cv2.resize(m, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), x / 2, y / 2, U / 2), (sh, (x + 40) / 2, (y + 40) / 2, U / 2)]
    h = np.load(P.BUILD / "tex/hat.npy").astype(np.float32)
    h[..., :3] *= 1.15
    a = h[..., 3]
    d = cv2.distanceTransform((a < .5).astype(np.uint8), cv2.DIST_L2, 5)
    o = np.clip(9 - d, 0, 1) * .95                       # the same light line as round the black pieces
    c = h[..., :3] + v3(.62, .80, 1.05) * (o * (1 - a))[..., None]
    a = a + o * (1 - a)
    k = .5
    out["hat"] = (cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32), cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32), 160.0, 265.0, 320.0)
    return out


# ================================================================================================================ drawing
def aff(s, x, y, rot, ox, oy, sy=None):
    c, q = math.cos(rot), math.sin(rot)
    sy = s if sy is None else sy
    return np.float32([[s * c, -sy * q, x - s * c * ox + sy * q * oy], [s * q, sy * c, y - s * q * ox - sy * c * oy]])


@nb.njit(cache=True, fastmath=True)
def _over(out, c, a, x0, y0, al, g):
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            q = a[y, x] * al
            if q > .002:
                for k in range(3):
                    out[y + y0, x + x0, k] = out[y + y0, x + x0, k] * (1 - q) + c[y, x, k] * al * g[k]


@nb.njit(cache=True, fastmath=True)
def _dim(out, a, x0, y0, al):
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            q = 1 - a[y, x] * al
            if q < .998:
                for k in range(3):
                    out[y + y0, x + x0, k] *= q


def put(out, spr, x, y, s, rot=0.0, al=1.0, g=(1, 1, 1), sy=None):
    """sprite with its foot at (x, y); without colour it is a shadow"""
    c, a, fx, fy = spr if len(spr) == 4 else (None, *spr)
    h, w = a.shape
    M = aff(s, x, y, rot, fx, fy, sy)
    q = M @ np.array([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1.0]])
    x0, x1, y0, y1 = max(0, int(q[0].min()) - 1), min(W, int(q[0].max()) + 2), max(0, int(q[1].min()) - 1), min(H, int(q[1].max()) + 2)
    if x1 <= x0 or y1 <= y0 or al <= .003:
        return
    M[:, 2] -= (x0, y0)
    b = cv2.warpAffine(a, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    if c is None:
        _dim(out, b, x0, y0, float(al))
    else:
        _over(out, cv2.warpAffine(c, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR), b, x0, y0, float(al), np.asarray(g, np.float32))


# ================================================================================================================ camera, on the beat
G = S.G
EV = [  # begins, arrives, leaves, ends, (file, rank) from a1, zoom, tilt
    (6.40, 6.40, 6.55, 7.00, (4.0, 6.9), 2.10, .0),                                          # out of the 3D picture, close to the king
    (8.20, 8.55, 9.95, 10.35, (4.6, 3.4), 1.22, .010),                                       # Nf3 f5 Nc3 Nf6
    (11.05, 11.33, 13.38, 13.74, (4.9, 4.2), 1.34, -.012),                                   # the trades on f6 and e4
    (14.75, 15.04, 15.22, 15.60, (6.0, 6.7), 1.70, .014),                                    # he castles
    (18.02, 18.51, 19.25, 19.85, (6.4, 5.9), 1.85, -.020),                                   # she comes to h7
    (25.15, 25.57, 25.95, 26.50, (5.6, 4.3), 1.50, .014),                                    # Ng4+
    (28.68, 29.10, 29.50, 30.10, (5.6, 3.7), 1.55, -.016),                                   # h4+: the last cold goes
    (35.75, 36.17, 36.55, 37.10, (4.7, 2.0), 1.30, .010),                                    # Be2+
    (19.85, 20.28, 20.60, 21.00, (6.4, 6.0), 1.95, .022),                                    # he takes her
]

for _m in G[22:34]:                                     # every check: a short push towards him and back
    if _m["check"] is not None and not any(e[0] < _m["t"] < e[3] for e in EV):
        EV.append((_m["t"] - .30, _m["t"], _m["t"] + .20, _m["t"] + .80, (min(5.9, chess.square_file(_m["check"])), chess.square_rank(_m["check"]) - .3), 1.24, .010 * (-1) ** (_m["i"] // 2)))
END = (43.92, P.MELT3[0], (6.0, 0.0), 1.46)             # while "mate." stands: slowly into his corner


class Cam:
    def __init__(s, x, y, z, rot, px, py):
        s.x, s.y, s.z, s.rot, s.px, s.py = x, y, z, rot, px, py

    def pt(s, x, y):
        c, q = math.cos(s.rot) * s.z, math.sin(s.rot) * s.z
        return s.px + c * (x - s.x) - q * (y - s.y), s.py + q * (x - s.x) + c * (y - s.y)

    def mat(s):
        return aff(s.z, s.px, s.py, s.rot, s.x, s.y)


def camera(t):
    cx, cy = BX + 4 * SQ, BY + 4 * SQ
    x, y, z, rot = cx, cy, 1.0 + .012 * math.sin(t * .9), .0045 * math.sin(t * .53)
    px, py = 540.0, cy
    for i, m in enumerate(G):                           # every landing is felt, a check more than a move
        d = t - m["t"]
        if -.03 < d < .9:
            kind = "key" if i in (20, 34) else "check" if m["check"] is not None else "take" if m["cap"] else "move"
            on = clamp((d + .03) / .03) if d < 0 else 1.0
            k = dict(move=.014, take=.026, check=.045, key=.075)[kind] * on * math.exp(-max(0, d) / .14)
            z *= 1 + k
            q = dict(move=3., take=6., check=12., key=20.)[kind] * on * math.exp(-max(0, d) / .09)
            px, py = px + .5 * q * math.sin(d * 71 + i), py + q * math.cos(d * 58)
            rot += (-1) ** i * k * .22
    for b0, b1, b2, b3, sq, zz, tilt in EV:
        if b0 <= t < b3:
            e = (((t - b0) / (b1 - b0)) ** 2.7 if t < b1 else 1.0 + .06 * math.exp(-(t - b1) / .10) * math.sin((t - b1) * 24) if t < b2 else 1 - io((t - b2) / (b3 - b2), 2.4)) if b1 > b0 or t >= b1 else 1
            fx, fy = BX + (sq[0] + .5) * SQ, BY + (7.5 - sq[1]) * SQ
            zz *= 1 + .02 * max(0, t - b1)
            zn = z * (zz / z) ** e
            sx, sy = Cam(x, y, z, rot, px, py).pt(fx, fy)
            x, y, z, rot, px, py = fx, fy, zn, rot + tilt * e, sx + (540 - sx) * e, sy + (1000 - sy) * e
    if t > END[0]:
        e = smooth((t - END[0]) / (END[1] - END[0] + .25))
        fx, fy = BX + (END[2][0] + .5) * SQ, BY + (7.5 - END[2][1]) * SQ
        sx, sy = Cam(x, y, z, rot, px, py).pt(fx, fy)
        x, y, z, rot, px, py = fx, fy, z * (END[3] / z) ** e, rot, sx + (640 - sx) * e, sy + (965 - sy) * e
    # no emptiness beside the board when the picture is close
    c = Cam(x, y, z, rot, px, py)
    if z > 1.06:
        k = smooth((z - 1.06) / .12)
        l, r = c.pt(BX, y)[0], c.pt(BX + 8 * SQ, y)[0]
        c.px += k * (-(max(0, l - 26)) + max(0, W - 26 - r))
        b = c.pt(x, BY)[1]
        c.py += k * max(0, 478 - b) * (t < P.MATE + .5)                      # the words stay free
    return c


# ================================================================================================================ light and air
def warmth(t):
    """0 in the cold, 1 at the fire"""
    return float(np.interp(1 - S.slow_king(max(t, 7))[2] / (7 * S.R), (0, .14, .3, .6, .86, 1), (0, .04, .16, .52, .86, 1)))


yy, xx = np.mgrid[:H, :W].astype(np.float32)
_h = np.random.default_rng(8)
FL = np.c_[_h.uniform(0, 1, (230, 2)), _h.uniform(0, 1, 230) ** 2.2, _h.uniform(0, 6.28, 230)]


@nb.njit(cache=True, fastmath=True)
def specks(out, q):
    """x, y, radius, r, g, b, cover"""
    h, w = out.shape[:2]
    for k in range(q.shape[0]):
        r = q[k, 2]
        m = int(r * 2) + 2
        for y in range(max(0, int(q[k, 1]) - m), min(h, int(q[k, 1]) + m + 1)):
            for x in range(max(0, int(q[k, 0]) - m), min(w, int(q[k, 0]) + m + 1)):
                e = ((x - q[k, 0]) ** 2 + (y - q[k, 1]) ** 2) / (r * r)
                if e < 4:
                    v = math.exp(-1.4 * e) * q[k, 6]
                    for c in range(3):
                        out[y, x, c] = out[y, x, c] * (1 - v) + v * q[k, 3 + c]


def snowfall(t, w, near):
    z = FL[:, 2]
    s = (1.0 + 2.6 * z) if not near else (3.0 + 8 * z)
    v = 90 + 210 * z + 120 * near
    x = (FL[:, 0] * (W + 80) + 26 * np.sin(t * .9 + FL[:, 3]) + 18 * t * (1 + z)) % (W + 80) - 40
    y = (FL[:, 1] * (H + 80) + v * t) % (H + 80) - 40
    c = v3(.80, .90, 1.05) * (1 - w) + v3(1.0, .80, .58) * w
    al = (.75 if not near else .34) * (1 - .72 * w) * (.35 + .65 * (1 - z) if near else 1)
    q = np.c_[x, y, s, np.tile(c, (len(z), 1)), np.broadcast_to(al, len(z))]
    return q[: (230 if not near else 34)].astype(np.float32)


def embers(t, w):
    if w < .3:
        return np.zeros((0, 7), np.float32)
    n = int(70 * smooth((w - .3) / .6))
    p = FL[:n]
    life = 3.0 + 2.5 * p[:, 2]
    a = (t / life + p[:, 1]) % 1
    x = p[:, 0] * W + 50 * np.sin(a * 6 + p[:, 3])
    y = H + 30 - a * H * (.55 + .5 * p[:, 2])
    k = (1 - a) ** 1.1 * (.6 + .4 * np.sin(t * 13 + p[:, 3] * 9))
    return np.c_[x, y, 2.0 + 2.6 * p[:, 2], 2.6 + 0 * a, .85 + 0 * a, .16 + 0 * a, np.clip(k, 0, 1)].astype(np.float32)


_b = np.random.default_rng(21).uniform(0, 1, (400, 6))


def bursts(t, c, w):
    """snow thrown up where a piece lands or falls apart"""
    out = []
    for i, m in enumerate(G):
        big = m["check"] is not None or i == 20
        for t0, n, v, rr in ([(m["t"], 40 if big else 12, 330 if big else 170, .30)] + ([(m["t"] - .06, 90 if i in (20, 21) else 46, 430, .10)] if m["cap"] else [])):
            d = t - t0
            if 0 < d < .9:
                f, r = chess.square_file(m["b"]), chess.square_rank(m["b"])
                x0, y0 = sq_xy(f, r)
                for k in range(n):
                    q = _b[(k * 7 + i * 31) % 400]
                    a, s = q[0] * 6.283, v * (.25 + .75 * q[1])
                    g = (1 - math.exp(-4 * d)) / 4
                    x, y = c.pt(x0 + rr * SQ * math.cos(a) + s * g * math.cos(a), y0 - .25 * SQ * (rr < .2) + rr * SQ * .5 * math.sin(a) + s * g * math.sin(a) * .8 + 150 * d * d)
                    out.append((x, y, (1.6 + 4.2 * q[2] ** 2) * c.z, .85, .92, 1.0, .95 * max(0, 1 - d / (.4 + .5 * q[3]))))
    return np.array(out, np.float32).reshape(-1, 7)


# ================================================================================================================ the game on it
def glide(i):
    return .30 if i < 20 else .52 if G[i]["piece"] == "k" else .42


def pieces(t):
    """(symbol, x, y, lift, alpha, tilt, moving) from the back of the picture to the front"""
    k = sum(1 for m in G if t >= m["t"] - 1e-6)
    pos = G[k - 1]["after"] if k else G[0]["before"]
    out = []
    m = G[k] if k < len(G) else None
    u = (t - (m["t"] - glide(k))) / glide(k) if m else -1
    for q, p in pos.items():
        f, r = chess.square_file(q), chess.square_rank(q)
        x, y = sq_xy(f, r)
        li, al, ti, mv = 0.0, 1.0, 0.0, 0
        if u > 0:
            if q == m["a"] or (m["rook"] and q == m["rook"][0]):
                b = m["b"] if q == m["a"] else m["rook"][1]
                X, Y = sq_xy(chess.square_file(b), chess.square_rank(b))
                e = u ** 1.9 / (u ** 1.9 + (1 - u) ** 2.6)
                x, y, li, mv = x + (X - x) * e, y + (Y - y) * e, math.sin(math.pi * u) * (.50 if p in "nN" else .22), 1
                ti = .10 * math.sin(math.pi * u) * np.sign(X - x + 1e-9) * (abs(X - x) > 5)
            elif m["cap"] and q == m["b"]:
                al = 1 - smooth((u - .80) / .2)
        elif k and t - G[k - 1]["t"] < .22 and q == G[k - 1]["b"]:       # it settles
            d = t - G[k - 1]["t"]
            li = .035 * math.sin(math.pi * d / .22)
        out.append((p, x, y, li, al, ti, mv))
    return sorted(out, key=lambda v: (v[6], v[2]))


def squares(t):
    """light in the squares: cold for White's steps, orange under the hunted king"""
    k = sum(1 for m in G if t >= m["t"] - .04)
    out = []
    ice, fire = v3(.10, .42, .95), v3(1.25, .34, .035)
    if k:
        m = G[k - 1]
        d = t - m["t"] + .04
        o = 1 - smooth((t - P.MATE - .1) / .25)          # after the mate only the firelight
        out += [(m["a"], ice, .20 * o), (m["b"], ice, .34 * o * (1 + 1.1 * math.exp(-d * 7)))]
        if m["check"] is not None:
            last = k == len(G)
            out.append((m["check"], v3(1.9, .10, .008) if last else fire, (1.25 + .25 * math.sin(t * 7)) if last else .62 * (1 + 1.6 * math.exp(-d * 5))))
        elif k >= 22 and m["piece"] == "k":
            out[-1] = (m["b"], fire, .30)
    if t > P.MATE + .15:
        for i, q in enumerate(("a1", "b1", "c1", "d1", "e1", "f1")):
            out.append((chess.parse_square(q), fire, .62 * smooth((t - P.MATE - .15 - .07 * i) / .15)))
        for i, q in enumerate(("h1", "h2", "g2", "f2")):
            out.append((chess.parse_square(q), fire, .34 * smooth((t - P.MATE - .75 - .08 * i) / .15)))
    return out


@nb.njit(cache=True, fastmath=True)
def _board(out, T, F, D, M, ts, S_, cells, frost, tint, warm, fire, ex):
    """board picture through the camera: tint of the light, firelight from below, frost on the rim, light in squares"""
    h, w = out.shape[:2]
    n = T.shape[0]
    for y in range(h):
        for x in range(w):
            u, v = M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2]
            if u < 0 or v < 0 or u >= S_ * 8 or v >= S_ * 8:
                continue
            fx, fy = min(max(u * ts - .5, 0.0), n - 1.001), min(max(v * ts - .5, 0.0), n - 1.001)
            i, j = int(fx), int(fy)
            a, b = fx - i, fy - j
            w0, w1, w2, w3 = (1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b
            q = F[j, i] * w0 + F[j, i + 1] * w1 + F[j + 1, i] * w2 + F[j + 1, i + 1] * w3
            fr = min(1.0, max(0.0, (q - frost) * 1.6)) * .50
            X, Y = u / S_, v / S_
            f, r = int(X), int(Y)
            dx, dy = X - f - .5, Y - r - .5
            e = max(abs(dx), abs(dy))
            g = min(1.0, max(0.0, (.5 - e) / .035)) * (.52 + .60 * math.exp(-(dx * dx + dy * dy) / .13))
            down = warm * fire * math.exp(-(8 - Y) / 3.6)          # the fire lies under the last rank
            edge = min(1.0, min(min(u, 8 * S_ - u), min(v, 8 * S_ - v)) / 1.2)
            for c in range(3):
                p = T[j, i, c] * w0 + T[j, i + 1, c] * w1 + T[j + 1, i, c] * w2 + T[j + 1, i + 1, c] * w3
                p = p * (1 - fr) + fr * (.70 if c == 0 else .80 if c == 1 else .92) * D[j, i]
                p *= tint[c] * (1 + down * (1.30 if c == 0 else .34 if c == 1 else -.25))
                p += cells[r, f, c] * g * (.52 + .75 * min(1.0, p + .12))
                out[y, x, c] = out[y, x, c] * (1 - edge) + p * ex * edge


@nb.njit(cache=True, fastmath=True)
def _tone(x, vig, out, grain, e):
    h, w = x.shape[:2]
    for i in range(h):
        for j in range(w):
            k = e * vig[i, j]
            m = max(x[i, j, 0], x[i, j, 1], x[i, j, 2], 1e-6) * k
            t = m if m <= .62 else .62 + .38 * (1 - math.exp(-(m - .62) / .50))
            s = t / m * k
            for c in range(3):
                v = max(0.0, x[i, j, c] * s)
                v = v * 12.92 if v <= .0031308 else 1.055 * v ** (1 / 2.4) - .055
                v = v + .22 * v * (1 - v) * (v - .42)
                out[i, j, c] = min(255.0, max(0.0, (v + grain[i % 512, j % 512] * .011 * (1.2 - v)) * 255 + .5))


VIG = 1 - .26 * np.clip(np.hypot((xx - W / 2) / (W * .80), (yy - H * .55) / (H * .70)), 0, 1.3) ** 2.4
_bg = {}


def room(w, fl):
    """behind the board: a blurred winter night that turns into the glow of a fire"""
    if not _bg:
        a = cv2.resize(fbm(H // 8, W // 8, 40, 71), (W, H), interpolation=cv2.INTER_CUBIC)
        v = (yy / H)[..., None]
        _bg["cold"] = (v3(.012, .030, .085) * (1 - v) + v3(.040, .085, .185) * v) * (1 + .22 * a[..., None])
        d = np.hypot((xx - 540) / 900, (yy - 1960) / 1500)[..., None]
        _bg["warm"] = (v3(.030, .012, .016) + v3(.85, .21, .030) * np.exp(-(d / .62) ** 1.6)) * (1 + .20 * a[..., None])
    return _bg["cold"] * (1 - w) + _bg["warm"] * (w * fl)


def flash(im, t):
    """the cut into and out of a 3D picture is struck with light"""
    k = sum(a * math.exp(-(t - q) / .085) for q, a in ((P.HOOK3[1], .55), (P.FALL3[0], .35), (P.FALL3[1], .35), (P.MELT3[0], .5)) if 0 <= t - q < .5)
    return im if k < .01 else np.clip(im + (255 - im.astype(np.float32)) * k * .8, 0, 255).astype(np.uint8)


def frame(t, size=(W, H)):
    import comp as C
    w = warmth(t)
    fl = 1 + .07 * math.sin(t * 11.3) + .05 * math.sin(t * 17.9 + 1) + .05 * math.sin(t * 5.1)
    beat = (t - P.OPEN) / 1.7655 * 4
    pulse = .05 * math.exp(-(beat % 1) / .3) * (t > P.OPEN)
    opened = .84 + .16 * smooth((t - P.OPEN + .05) / .1) + .45 * math.exp(-(t - P.OPEN) / .35) * (t > P.OPEN)
    ex = opened * (1 + pulse + sum(a * math.exp(-(t - q) / .28) for q, a in ((P.SAC, .45), (P.FALL, .25), (P.MATE, .5)) if 0 <= t - q < 2)
               + sum((.30 if m["check"] is not None else .15) * math.exp(-(t - m["t"]) / .20) for m in G[22:34] if 0 <= t - m["t"] < 1.5)) * (1 - .10 * w)
    tint = lerp((.92, 1.0, 1.10), (1.02, .80, .62), w).astype(np.float32)
    c = camera(t)
    out = (room(w, fl) * (.9 + pulse)).astype(np.float32)
    specks(out, snowfall(t, w, False))
    # the board's shadow, then the board
    M = c.mat()
    a = cv2.warpAffine(np.ones((250, 250), np.float32), np.float32(M @ np.vstack([[SQ * 8 / 250, 0, BX + 8], [0, SQ * 8 / 250, BY + 20], [0, 0, 1]])), (W, H), flags=cv2.INTER_LINEAR)
    a = cv2.resize(cv2.GaussianBlur(cv2.resize(a, (W // 4, H // 4)), (0, 0), 8), (W, H))
    out *= (1 - .70 * a)[..., None]
    cells = np.zeros((8, 8, 3), np.float32)
    for q, col, k in squares(t):
        cells[7 - chess.square_rank(q), chess.square_file(q)] += col * k
    T, F, D = board()
    I = np.linalg.inv(np.vstack([M, [0, 0, 1]]))
    I = I - np.array([[0, 0, BX], [0, 0, BY], [0, 0, 0]])
    _board(out, T, F, D, I, float(TS), SQ, cells, .18 + 1.3 * w, tint, w, fl * .95, ex)
    spr = sprites()
    z = PX * c.z
    items = pieces(t)
    wl = lambda y: 1 + w * fl * .55 * math.exp(-max(0, (BY + 8 * SQ - y) / SQ) / 3.2)
    sx, sy = lerp((.10, .06), (.02, -.26), smooth(w * 1.3))        # shadows: from the moon, then from the fire below
    for p, x, y, li, al, ti, mv in items:
        X, Y = c.pt(x, y)
        s = spr[p][2]
        put(out, s[:3], X + (sx + li * .5) * z, Y + (sy + li * .5) * z, z / s[3], c.rot + ti, (.55 + .1 * w) * al)
    for p, x, y, li, al, ti, mv in items:
        n = 5 if mv else 1
        light = np.array(lerp((.97, 1.0, 1.05), (1.02, .86, .72), w)) * ex * (np.array((wl(y), 1 + (wl(y) - 1) * .35, 1.0)))
        if p.islower():
            light = light * lerp((1, 1, 1), (1.0, .72, .50), w)
        s = spr[p][0 if z > 190 else 1]
        zk = z * (.79 if p == "k" else 1.0)              # he and his hat together are as tall as a king
        ps = [(x, y, li)]
        if mv:                                          # motion blur: several moments of the shutter
            ps = []
            for k in range(n):
                q = [v for v in pieces(t + (k / (n - 1) - .5) * .016) if v[6] and v[0] == p]
                q = min(q, key=lambda v: abs(v[1] - x) + abs(v[2] - y)) if q else (p, x, y, li)
                ps.append(q[1:4])
        for k, (a_, b_, l_) in enumerate(ps):
            X, Y = c.pt(a_, b_)
            if p == "k":
                Y += .050 * z
            put(out, s[:4], X, Y - l_ * z, zk / s[4] * (1 + l_ * .16), c.rot + ti, al / (k + 1), light)
            if p == "k":                                # the hunted one: top hat with the golden cross, upright
                h = spr["hat"]
                tl = c.rot + ti
                hx, hy = X, Y - l_ * z - .745 * zk * (1 + l_ * .16)
                put(out, h[:4], hx, hy, z * .62 / h[4], tl, al / (k + 1), np.array((1.05, .98, .92)) * (.75 + .25 * ex) * 1.05)
    b = bursts(t, c, w)
    if len(b):
        specks(out, b)
    specks(out, embers(t, w))
    specks(out, snowfall(t, w, True))
    if t > P.MATE + .5:                                 # the light draws in on him
        e = smooth((t - P.MATE - .5) / .8)
        X, Y = c.pt(*sq_xy(6, 0))
        d = ((xx[::4, ::4] - X) ** 2 + (yy[::4, ::4] - Y + 60) ** 2) / (330 * c.z) ** 2
        out *= cv2.resize(1 - .62 * e * (1 - np.exp(-d ** 1.3)), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    # glow of what is bright
    s1 = cv2.resize(out, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
    out += .38 * cv2.resize(cv2.GaussianBlur(np.maximum(s1 - .75, 0), (0, 0), 5), (W, H), interpolation=cv2.INTER_LINEAR)
    v = C.veil(t)
    if t > 14:                                          # some calm behind the thermometer whenever the board runs under it
        v = max(v, .5 * smooth((c.z - 1.12) / .15))
    if v > 0:
        out *= 1 - v * VEIL
    im = np.zeros((H, W, 3), np.float32)
    n = int(t * P.FPS + .5)
    _tone(out, VIG, im, np.roll(C.GR[..., n % 4], (n * 97 % 512, n * 211 % 512), (0, 1)).copy(), 1.12)
    a = C.words(t, thermo(t))
    if a is not None:
        im = im * (1 - a[..., 3:]) + a[..., :3] * a[..., 3:] * 255
    if size != (W, H):
        im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
    return flash(np.clip(im, 0, 255).astype(np.uint8), t)


VEIL = np.clip((600 - yy) / 260, 0, 1)[..., None] ** 1.1


def thermo(t):
    """the small thermometer over the board: words, size, x, y, strength, colour"""
    k = S.king(t)[0][1] - .5
    d = int(round(float(np.interp(k, range(8), P.DEGREES))))
    u = clamp((d + 30) / 39)
    return ("\u2212" if d < 0 else "+" if d > 0 else "") + f"{abs(d)}\u00b0", u, smooth((t - 6.6) / .4) * smooth((44.35 - t) / .25)
