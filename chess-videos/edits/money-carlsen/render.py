"""The edit.   render.py --stills 0,60,.. out.jpg [--full] | --range a,b | (all)   [--half]"""
import argparse
import json
import math
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import plan as P                                        # noqa: E402
from draw import BLACK_INK, GREEN, H, KIND, LIME, W, WHITE_INK, Pieces, _bil, _box, aff, ink, jit, line, sprite, text, width  # noqa: E402
from film import Film                                   # noqa: E402

cv2.setNumThreads(1)
clamp = lambda u: min(1.0, max(0.0, u))
smooth = lambda u: clamp(u) ** 2 * (3 - 2 * clamp(u))
out3 = lambda u: 1 - (1 - clamp(u)) ** 3
lerp = lambda a, b, u: a + (b - a) * u


def io(u, p=2.6):
    u = clamp(u)
    return u ** p / (u ** p + (1 - u) ** p)


t_, b_ = P.t_of, P.b_of
F = lambda b: int(round(P.fr(b)))                       # frame of a hit
GAME = json.load(open(P.BUILD / "game.json"))
GAME = {(int(k) if k.isdigit() else k): dict(v, before={int(s): q for s, q in v["before"].items()}, after={int(s): q for s, q in v["after"].items()}) for k, v in GAME.items()}
sq = lambda n: ord(n[0]) - 97 + 8 * (int(n[1]) - 1)
uv = lambda s: (s % 8 + .5, 7 - s // 8 + .5)            # square -> board coordinates, a8 corner = (0, 0), White below
FOOT = .335                                             # a piece stands this far below the centre of its square
UNIT = 1.12                                             # size of the pieces in squares

# ---- the flat board ----------------------------------------------------------------------------------------------------------


@jit
def _plate(R, G, T, I, z, wall, light, dark, con, spot, green, burn, fire, ft, fy_, fx_, fire_wh):
    """wall, squares with paper texture and light, green squares, one burning square; I: screen -> board"""
    h, w = R.shape
    th, tw = T.shape
    e = .5 / z
    for y in range(h):
        for x in range(w):
            dx, dy = x + .5 - I[6], y + .5 - I[7]
            bx, by = I[0] * dx + I[1] * dy + I[2], I[3] * dx + I[4] * dy + I[5]
            tx, ty = int((bx + 40) * 110) % tw, int((by + 40) * 110) % th
            pap = T[ty, tx]
            d2 = ((bx - spot[0]) ** 2 + (by - spot[1]) ** 2) / (spot[2] * spot[2])
            L = spot[3] + (1 - spot[3]) * math.exp(-d2)
            ox, oy = max(-bx, bx - 8), max(-by, by - 8)
            d = max(ox, oy)
            wv = wall * L * pap * (1.04 - .05 * (y / h))
            if d > e + .035:
                qx, qy = max(0.0, max(-(bx - .06), bx - 8.06)), max(0.0, max(-(by - .11), by - 8.11))
                q = math.sqrt(qx * qx + qy * qy)
                wv *= 1 - .40 * math.exp(-(q / .16) ** 2) - .22 * math.exp(-(q / .05) ** 2)
                r, g = wv, wv
            else:
                fx, fy = min(max(bx, 0.0), 8 - 1e-6), min(max(by, 0.0), 8 - 1e-6)
                i, j = int(fx), int(fy)
                u, v = fx - i, fy - j
                sheen = math.exp(-((bx * .8 + by * .6 - 5.4) / 1.5) ** 2) * .030 + .010 * (1 - by / 8)
                a = light * L * pap if (i + j) % 2 == 0 else (dark + sheen * light * L) * (2 * pap - 1)
                b = light * L * pap if (i + j) % 2 else (dark + sheen * light * L) * (2 * pap - 1)
                m = min(min(u, 1 - u), min(v, 1 - v))
                if m < e:
                    a = a * (.5 + .5 * m / e) + b * (.5 - .5 * m / e)
                a = wv + (a - wv) * con
                r, g = a, a
                k = green[j, i]
                if k > 0:
                    f = 1.0 if m > .06 else .82
                    gg = (.30 + .10 * (1 - min(1.0, 2 * m))) * pap
                    r, g = r + k * f * (.016 - r), g + k * f * (gg - g)
                if d > 0:                               # black edge of the board
                    k = min(1.0, max(0.0, (.035 - d) / (2 * e) + .5))
                    r, g = wv + (.006 - wv) * k, wv + (.006 - wv) * k
            if burn > 0:                                # one square is a lamp: hard edge, halo, thin smoke in its light
                px, py = bx - fx_, by - fy_
                ax, ay = abs(px), abs(py)
                ed = max(ax, ay) - .5
                flick = .93 + .07 * math.sin(ft * 57) * math.sin(ft * 23)
                k = min(1.0, max(0.0, .5 - ed / (2 * e))) * burn
                q = max(0.0, ed)
                qq = math.hypot(max(0.0, ax - .5), max(0.0, ay - .5))
                gl = burn * flick * (.34 * math.exp(-qq / .16) + .13 * math.exp(-qq / .75))
                hgt = .4 - py
                if hgt > 0 and ax < 1.1:
                    n = fire[int((by * 120 + ft * 130)) % 1024, int((bx + 9 + .16 * math.sin(by * 2.4 + ft * 2.2)) * 260) % 1024]
                    n2 = fire[int((by * 60 + ft * 70) + 300) % 1024, int((bx + 9) * 140 + 200) % 1024]
                    sm = min(1.0, max(0.0, (n * n2 - .24) / .30))
                    gl += burn * .34 * sm * math.exp(-(px / (.42 + .16 * hgt)) ** 2) * math.exp(-hgt / .95) * min(1.0, hgt / .4)
                r += gl
                g += gl
                r += k * (fire_wh * flick - r)
                g += k * (fire_wh * flick - g)
            R[y, x], G[y, x] = r, g


def noise_tile(seed, n=1024, oct_=((.8, .4), (3, .3), (12, .5), (50, .9))):
    r = np.random.default_rng(seed)
    a = np.zeros((n, n), np.float32)
    for s, k in oct_:
        m = max(1, int(s // 4))
        q = np.tile(r.normal(0, 1, (n // m, n // m)).astype(np.float32), (3, 3))
        q = cv2.GaussianBlur(q, (0, 0), s / m)[n // m:2 * n // m + 1, n // m:2 * n // m + 1]
        q = cv2.resize(q[:n // m, :n // m], (n, n), interpolation=cv2.INTER_LINEAR)
        a += k * (q - q.mean()) / q.std()
    return a / a.std()


class Cam:
    """board point (x, y) at screen point (px, py); vw squares over the width"""
    def __init__(s, x, y, vw, rot=0.0, px=W / 2, py=H / 2):
        s.x, s.y, s.z, s.rot, s.px, s.py = x, y, W / vw, math.radians(rot), px, py

    def pt(s, x, y):
        c, n = math.cos(s.rot) * s.z, math.sin(s.rot) * s.z
        return s.px + c * (x - s.x) - n * (y - s.y), s.py + n * (x - s.x) + c * (y - s.y)

    def inv(s):
        c, n = math.cos(s.rot) / s.z, math.sin(s.rot) / s.z
        return np.array([c, n, s.x, -n, c, s.y, s.px, s.py])


class Flat:
    def __init__(s):
        s.pc = Pieces()
        s.paper = (1 + .016 * np.clip(noise_tile(4), -3, 3)).astype(np.float32)
        n = noise_tile(9, oct_=((7, .6), (18, 1.0), (44, .8)))
        s.fire = np.clip(.5 + .28 * n, 0, 1).astype(np.float32)

    def draw(s, t, cam, pos, move=None, u=0.0, wall=.86, light=.84, dark=.016, con=1.0, spot=(4., 4., 9., 1.), green=None, burn=0.0, under=None, fly=None, hop=None, hide=(), broken=False):
        """pos: square -> symbol; move (a, b, symbol), u: its progress; under(R, G): type between board and pieces"""
        R, G = np.empty((H, W), np.float32), np.empty((H, W), np.float32)
        gr = np.zeros((8, 8), np.float32) if green is None else green
        gx, gy = uv(sq("g2"))
        _plate(R, G, s.paper, cam.inv(), cam.z, wall, light, dark, con, np.array(spot, np.float64), gr, burn, s.fire, t, gy, gx, 1.5)
        if broken:
            crack(R, G, lambda v: np.stack(cam.pt(v[:, 0] + 4, 4 - v[:, 1]), -1))
        if under:
            under(R, G)
        px = cam.z * UNIT
        dim = lambda x, y: spot[3] + (1 - spot[3]) * math.exp(-((x - spot[0]) ** 2 + (y - spot[1]) ** 2) / spot[2] ** 2)
        it = []
        for q, c in pos.items():
            if q in hide or move and q == move[0]:
                continue
            x, y = uv(q)
            z = hop(q, x, y) if hop else 0.0
            it.append((y, x, y, z, c))
        if move:
            (xa, ya), (xb, yb) = uv(move[0]), uv(move[1])
            e = io(u, 2.2)
            z = 4 * e * (1 - e) * (.22 + .03 * math.hypot(xb - xa, yb - ya)) if 0 < u < 1 else 0.0
            it.append((lerp(ya, yb, e) + .01, lerp(xa, xb, e), lerp(ya, yb, e), z, move[2]))
        lum = max(.8, light / .84)
        for _, x, y, z, c in sorted(it):
            X, Y = cam.pt(x, y + FOOT)
            if con > .3 or True:
                s.pc.shadow(R, G, KIND[c.lower()], X, Y, px, .95 * (.35 + .65 * con), z)
        for _, x, y, z, c in sorted(it):
            X, Y = cam.pt(x, y + FOOT - z)
            if -px < X < W + px and -px < Y < H + 1.4 * px:
                k = dim(x, y)
                s.pc.draw(R, G, "w" if c.isupper() else "b", KIND[c.lower()], X, Y, px, rot=cam.rot, gain=max(.10, min(1.0, k * lum ** .5)) if c.isupper() else max(.35, min(1., k * lum ** .5)))
        if fly:
            c, x, y, rot, a = fly
            X, Y = cam.pt(x, y + FOOT)
            s.pc.draw(R, G, "w" if c.isupper() else "b", KIND[c.lower()], X, Y, px * a, rot=rot, pivot=(0, -.45))
        return R, G


# ---- 3D plates ------------------------------------------------------------------------------------------------------------------
OV = 1.12
CW, CH = int(round(W * OV)), int(round(H * OV))         # canvas of the plates
MX, MY = (CW - W) / 2, (CH - H) / 2


@lru_cache(3)
def plate(shot, f):
    p = P.BUILD / f"p3f/{shot}/{f:04d}"
    if not Path(str(p) + ".png").exists():
        p = P.BUILD / f"p3/{shot}/{f:04d}"
    while not Path(str(p) + ".png").exists() and "--stills" in sys.argv:       # stills: nearest picture that is there
        have = sorted(int(q.stem) for q in p.parent.glob("????.png"))
        p = p.parent / f"{min(have, key=lambda v: abs(v - f)):04d}"
    l = (cv2.imread(str(p) + ".png", -1).astype(np.float32) / 65535) ** 2 * 4
    m, q = (cv2.imread(f"{p}_{k}.png", 0).astype(np.float32) / 255 for k in "mp")
    up = lambda a: a if a.shape == (CH, CW) else cv2.resize(a, (CW, CH), interpolation=cv2.INTER_CUBIC)
    l = np.maximum(0, up(l))
    if l.shape != (CH, CW) or m.shape != (CH, CW):      # the plates of the moving shots are rendered at 70 %: bring back the bite
        l = np.maximum(0, l + .45 * (l - cv2.GaussianBlur(l, (0, 0), 1.6)))
    return l, np.clip(up(m), 0, 1), np.clip(up(q), 0, 1), json.load(open(f"{p}.json"))


def proj(c, p):
    """board point -> canvas pixel"""
    o, t, up = np.array(c["o"], float), np.array(c["t"], float), np.array(c.get("up", (0, 0, 1)), float)
    f = (t - o) / np.linalg.norm(t - o)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    k = H / 2 / math.tan(math.radians(c["fov"] / 2))
    v = np.asarray(p, float) - o
    d = v @ f
    return np.stack([CW / 2 + v @ r / d * k, CH / 2 - v @ u / d * k], -1)


@jit
def _over(R, G, l, m, gain):
    """plate over what is there; a long shoulder keeps the modelling in the porcelain"""
    for y in range(R.shape[0]):
        for x in range(R.shape[1]):
            a = m[y, x]
            v = l[y, x] * gain
            if v > .22:
                v = .22 + .72 * (1 - math.exp(-(v - .22) / .72))
            R[y, x] = R[y, x] * (1 - a) + v * min(1.0, a * 1.02)
            G[y, x] = G[y, x] * (1 - a) + v * min(1.0, a * 1.02)


def ground(R, G, m, k=.42):
    """the soft shadow of the board on a light floor"""
    a = cv2.resize(m, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
    a = cv2.warpAffine(a, np.float32([[1, 0, 0], [0, 1, 7]]), (W // 8, H // 8))
    a = cv2.GaussianBlur(a, (0, 0), 6) * k
    a = 1 - cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)
    R *= a
    G *= a


def falling(l, m, c, src, t):
    """closes the gaps between the time samples of a falling piece"""
    if not -.13 < t < .004:
        return l, m
    x0, y0 = proj(c, (src[0], src[1], 0))
    x1, _ = proj(c, (src[0], src[1] + .55, 0))
    x2, _ = proj(c, (src[0] + .55, src[1], 0))
    w = max(abs(x1 - x0), abs(x2 - x0)) * 1.15
    z = 4.2 * clamp(-(t + .010) / .115) ** 1.35          # as in scene3d.drop_z: only what is above her foot is smeared
    _, y0 = proj(c, (src[0], src[1], z))
    u = np.clip((w - np.abs(np.arange(CW) - x0)) / 24, 0, 1)[None] * np.clip((y0 - np.arange(CH)) / 60, 0, 1)[:, None]
    u = u.astype(np.float32)
    k = 65
    la, a = cv2.blur(l * m, (1, k)), cv2.blur(m, (1, k))
    M = m + u * (a - m)
    return (l * m + u * (la - l * m)) / np.maximum(M, 1e-3), M


def _crack():
    """cracks round the foot of the queen on h6, in board units (x, y, width)"""
    r, out = np.random.default_rng(23), []
    for k in range(9):
        a = 2 * math.pi * (k + r.uniform(-.28, .28)) / 9
        p, w, n, ln = np.array([3.5 + .30 * math.cos(a), 1.5 + .30 * math.sin(a)]), r.uniform(.026, .046), int(r.integers(5, 9)), r.uniform(.055, .115)
        pts = [(*p, w)]
        for i in range(n):
            a += r.normal(0, .36)
            p = p + ln * np.array([math.cos(a), math.sin(a)])
            pts.append((*p, w * (1 - (i + 1) / n)))
            if r.random() < .38 and i < n - 1:
                b, q, br = a + r.choice([-1, 1]) * r.uniform(.6, 1.1), p, [(*p, w * .5)]
                for j in range(3):
                    b += r.normal(0, .3)
                    q = q + .07 * np.array([math.cos(b), math.sin(b)])
                    br.append((*q, w * .5 * (1 - (j + 1) / 3)))
                out.append(br)
        out.append(pts)
    return out


CRACK = _crack()


def crack(R, G, to, m=None, grow=1.0):
    """black gaps with a lit edge; to: board (n, 2) -> pixels; m: what stands in front"""
    A, B = np.zeros(R.shape, np.uint8), np.zeros(R.shape, np.uint8)
    for c in CRACK:
        c = np.array(c)
        c[:, 0] = np.minimum(c[:, 0], 3.985)            # they end at the edge of the board
        c = c[:max(2, int(round(len(c) * grow)))]
        d = np.gradient(c[:, :2], axis=0)
        n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.hypot(*d.T), 1e-6)[:, None]
        for q, o, w in ((A, 0, 1.0), (B, -.55, .45)):
            p = np.vstack([c[:, :2] + n * c[:, 2:] * (.5 * w + o), (c[:, :2] + n * c[:, 2:] * (-.5 * w + o))[::-1]])
            cv2.fillPoly(q, [np.round(to(p) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    for q, v in ((A, .003), (B, .62)):
        k = q.astype(np.float32) / 255
        if m is not None:
            k *= 1 - m
        R += k * (v - R)
        G += k * (v - G)


PAPER = {}


def backdrop(col, seed=0):
    """a lit paper wall"""
    if seed not in PAPER:
        yy, xx = np.mgrid[:CH, :CW].astype(np.float32)
        n = np.tile(noise_tile(20 + seed), (3, 2))[:CH, :CW]
        PAPER[seed] = (1 + .022 * n) * (1.10 - .34 * ((xx / CW - .5) ** 2 * 2 + (yy / CH - .34) ** 2 * 1.3)), n
    a = PAPER[seed][0]
    return (a * col[0]).astype(np.float32), (a * col[1]).astype(np.float32)


def dust(R, G, c, src, t, seed, v=1.0, col=(1.0, 1.0), front=None):
    """what a hard landing throws up: chips and a low ring, in the space of the picture"""
    if not .030 <= t < .75:
        return
    r = np.random.default_rng(int(seed))
    n = 170
    a, sp, el = r.uniform(0, 6.283, n), r.gamma(3.0, 1.0, n) * 1.5, r.uniform(.15, 1.25, n)
    size = r.uniform(.6, 2.8, n) * r.choice([1, 1, 1, 2.0], n)
    A = np.zeros((CH, CW), np.uint8)
    o = np.array(src, float)
    dr = lambda q: (1 - math.exp(-3.4 * q)) / 3.4
    def at(q):
        d = dr(q)
        z = np.maximum(.01, sp * np.sin(el) * d * 1.5 - 5.5 * q * q)
        return proj(c, np.stack([o[0] + np.cos(a) * (.42 + sp * np.cos(el) * d), o[1] + np.sin(a) * (.42 + sp * np.cos(el) * d), z], -1))
    p0, p1 = at(max(.004, t - .008)), at(t + .004)
    fade = clamp((.75 - t) / .5)
    for i in range(n):
        if np.isfinite(p1[i]).all() and np.abs(p1[i]).max() < 6000:
            cv2.line(A, tuple(int(round(q * 8)) for q in p0[i]), tuple(int(round(q * 8)) for q in p1[i]), int(255 * fade), max(1, int(round(size[i]))), cv2.LINE_AA, 3)
    for i in range(34):                                 # splinters that turn in the air
        aa, s0, e0, z0 = r.uniform(0, 6.283), r.gamma(3.0, 1.0) * 1.5, r.uniform(.35, 1.3), r.uniform(.018, .060)
        tri, w0, w1, bl = r.normal(0, 1, (4, 3)) * z0, r.uniform(-16, 16), r.uniform(-16, 16), r.random() < .5
        d = dr(t)
        p = np.array([o[0] + math.cos(aa) * (.40 + s0 * math.cos(e0) * d), o[1] + math.sin(aa) * (.40 + s0 * math.cos(e0) * d), max(.03, s0 * math.sin(e0) * d * 1.6 - 5.5 * t * t)])
        c1, s1, c2, s2 = math.cos(w0 * t), math.sin(w0 * t), math.cos(w1 * t), math.sin(w1 * t)
        q = p + tri @ np.array([[c1, -s1, 0], [s1, c1, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c2, -s2], [0, s2, c2]])
        q = proj(c, q)
        if np.isfinite(q).all() and np.abs(q).max() < 5000:
            hull = cv2.convexHull(np.round(q * 16).astype(np.int32))
            tone = .010 if bl else .30 + .5 * abs(c1)
            qx, qy = q.mean(0)
            if bl and front is not None and 0 <= qx < CW and 0 <= qy < CH and front[int(qy), int(qx)] > .3:
                continue                                # a black chip on a white piece looks like a hole
            for P_ in (R, G):
                cv2.fillPoly(P_, [hull], float(tone), cv2.LINE_AA, 4)
    th = np.linspace(0, 2 * np.pi, 90)
    rr = .45 + 2.6 * dr(t) * 2.2
    q = proj(c, np.stack([o[0] + rr * np.cos(th), o[1] + rr * np.sin(th), 0 * th + .02], -1))
    B = np.zeros((CH // 4, CW // 4), np.uint8)
    cv2.polylines(B, [np.round(q / 4 * 8).astype(np.int32)], True, int(230 * clamp(1 - t / .38)), max(2, int(16 * (1 - t))), cv2.LINE_AA, 3)
    B = cv2.resize(cv2.GaussianBlur(B, (0, 0), 3 + 10 * t), (CW, CH))
    k = (np.maximum(A.astype(np.float32), B * .50) * (v / 255))
    R += k * (col[0] - R)
    G += k * (col[1] - G)


def dive(R, G, z=1.0, dx=0.0, dy=0.0, rot=0.0, cx=.5, cy=.45, path=None):
    """canvas -> picture: zoom round (cx, cy) of the picture; path: several (z, dx, dy, rot) averaged = motion blur"""
    A, B = 0, 0
    path = path or [(z, dx, dy, rot)]
    for z, dx, dy, rot in path:
        c, s = math.cos(math.radians(rot)) * z, math.sin(math.radians(rot)) * z
        X, Y = cx * W, cy * H
        M = np.float32([[c, -s, X + dx - c * (X + MX) + s * (Y + MY)], [s, c, Y + dy - s * (X + MX) - c * (Y + MY)]])
        A = A + cv2.warpAffine(R, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        B = B + cv2.warpAffine(G, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return A / len(path), B / len(path)


def scene(back, l, m, gain, path, cx, cy, extra=None, shadow=False, words=None, front=None):
    """wall + words (in the frame) and the plate (zoomed and shaken) over them; extra(R, G) draws on the plate, front(R, G, matte of the pieces) over all"""
    P0, P1 = np.zeros((CH, CW), np.float32), np.zeros((CH, CW), np.float32)
    _over(P0, P1, l, m, gain)
    a = np.clip(m * 1.02, 0, 1).astype(np.float32)
    if extra:
        A0, A1 = np.zeros_like(P0), np.ones_like(P0)     # what is drawn beside the plate (chips in the air) needs its own matte
        extra(P0, P1)
        extra(A0, A1)
        a = np.maximum(a, 1 - (A1 - A0))
    P0, P1 = dive(P0, P1, cx=cx, cy=cy, path=path)
    a, _ = dive(a, a, cx=cx, cy=cy, path=path)
    R, G = (np.ascontiguousarray(v[int(MY):int(MY) + H, int(MX):int(MX) + W]) for v in back)
    if shadow:
        ground(R, G, a)
    if words:
        words(R, G)
    return R * (1 - a) + P0, G * (1 - a) + P1


# ---- type ---------------------------------------------------------------------------------------------------------------------
def fit(s, w):
    return int(w / width(s, 200) * 200)


def word(R, G, s, x, y, size, col, t, on, off=1e9, ox=0.0, oy=0.0, kick=.34):
    """a word that hits on time: it comes from the lens, lands with a small overshoot, then creeps"""
    if not on - 1e-6 <= t < off:
        return
    q = t - on
    w = width(s, size)
    room = max(0.0, min(kick, 2 * min(x - 14, W - 14 - x - w) / w))       # from the lens as far as the frame allows, else from behind
    z = 1 + room * math.exp(-q / .038) - (.30 if room < .12 else 0) * math.exp(-q / .030) + .040 * math.exp(-q / .10) * math.sin(q / .045) + .008 * min(q, 1.5)
    text(R, G, s, x + ox - (z - 1) * w / 2, y + oy + (z - 1) * size * .36, size, col, zoom=z, over=True)


LINES = {}                                              # (group, line): the words, size, baseline
for w_, _, ln_, gr_ in P.SUNG:
    LINES.setdefault((gr_, ln_), []).append(w_)
SIZE = {0: 150, 1: None, 2: 146}
BASE = {0: 264, 1: 478, 2: 636}


def sung(R, G, t, col, group, ox=0.0, oy=0.0):
    """the words of the voice: two frames on the way, on the onset fully there and largest, then they settle and stay"""
    f = t * P.FPS
    first_ = {g: min(P.wf(o) for _, o, _, gg in P.SUNG if gg == g) for g in (0, 1, 2)}
    end = {0: 1e9, 1: first_[2] - 2, 2: P.wf(P.SUNG_END)}[group]
    if f >= end - .3:
        return
    for (g, ln), ws in LINES.items():
        if g != group:
            continue
        full = " ".join(ws)
        z0 = 930 if ln == 1 else None
        size = fit(full, z0) if z0 else SIZE[ln]
        x = 64.0
        for w in ws:
            on = P.wf(next(o for a, o, l, gg in P.SUNG if (a, l, gg) == (w, ln, g)))
            q = f - on
            if q > -2.45:
                z = float(np.interp(q, [-2.4, -1, 0], [.93 if w == "yeah" else .62, .97 if w == "yeah" else .90, 1.075])) if q < 0 else 1 + .075 * math.exp(-q / 2.2)
                if w == "steady":
                    k = f - P.wf(P.STRESS)
                    z += .06 * (math.exp(-k / 2.5) if k >= 0 else max(0.0, 1 + k / 2))
                ww = width(w, size)
                X = min(max(x - (z - 1) * ww / 2, 24), W - 24 - ww * z)
                y = BASE[ln] if g else 490
                text(R, G, w, X + ox, y + oy + (z - 1) * size * .36, size, col, zoom=z, over=True)
            x += width(w + " " + "n", size) - width("n", size) + .07 * size


def small(R, G, s, x, y, size, col, alpha=1.0, wght=650, right=False, ox=0.0, oy=0.0):
    w = width(s, size, wght, -.03)
    text(R, G, s, x + ox - (w if right else 0), y + oy, size, col, alpha=alpha, wght=wght, track=-.03, over=True)


@lru_cache(None)
def mark(size):
    """our own "!!": two wedges with round dots, leaning"""
    n = size
    A = np.zeros((n, n), np.uint8)
    for k in (0, 1):
        x = n * (.30 + .30 * k)
        p = np.array([[x - n * .085, n * .10], [x + n * .125, n * .10], [x + n * .045, n * .62], [x - n * .045, n * .62]])
        p[:, 0] += (n * .5 - p[:, 1]) * .16
        cv2.fillPoly(A, [np.round(p * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        cv2.circle(A, (int((x - n * .045) * 16), int(n * .78 * 16)), int(n * .078 * 16), 255, -1, cv2.LINE_AA, 4)
    return A.astype(np.float32) / 255


def exclaim(R, G, x, y, size, col, t, on, edge=None, rot=0.0):
    if t < on:
        return
    q = t - on
    z = 1 + .9 * math.exp(-q / .040) - .10 * math.exp(-q / .10) * math.sin(q / .04) + .03 * min(q, 3)
    m = mark(512)
    s = size * z / 512
    if edge:
        k = np.ones((3, 3), np.uint8)
        e = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
        ink(R, G, e, aff(s, s, x, y, rot - .3 * math.exp(-q / .06), ox=256, oy=256), 1.0, edge[0], edge[1], R.shape[0], 1)
    ink(R, G, m, aff(s, s, x, y, rot - .3 * math.exp(-q / .06), ox=256, oy=256), 1.0, col[0], col[1], R.shape[0], 1)


# ---- hits ---------------------------------------------------------------------------------------------------------------------
HITS = {1: .55, 3: .35, 4.5: .35, 6: .45, 7.5: .75, 9: .45, 11: 1.0, 12.5: .5, 14: .7, 15.5: .45, 17: .4, 19: 1.5, 20.5: 1.2, 22: 1.2, 23.5: .8, 25: .6, 27: .6, 28.5: 1.3, 30: .55, 31.5: .25, 33: .3,
        35: .4, 36.5: .55, 38: 1.3, 39.5: .55, 41: .3, 43: .4, 44.5: 1.1, 46: .35, 47.5: .2, 51: 1.0, 52.5: .25, 54: .5, 55.5: .25}


def shake(t):
    """punch and shake of all hits so far: zoom, dx, dy, degrees"""
    z, dx, dy, ro = 0.0, 0.0, 0.0, 0.0
    for b, a in HITS.items():
        q = t - F(b) / P.FPS
        if 0 <= q < 1.2:
            r = np.random.default_rng(int(b * 10))
            p1, p2, p3 = r.uniform(0, 6.28, 3)
            e = math.exp(-q / .105)
            z += a * (.085 * math.exp(-q / .13) - .018 * math.exp(-q / .2) * math.sin(q / .06))
            dx += a * 26 * e * math.sin(q * 71 + p1)
            dy += a * 34 * e * math.cos(q * 83 + p2 * .3)
            ro += a * 1.0 * e * math.sin(q * 62 + p3)
    return 1 + z, dx, dy, ro


def shake_path(t, base=lambda q: (1.0, 0.0, 0.0, 0.0), n=6, sh=.5):
    out = []
    for i in range(n):
        q = t + ((i + .5) / n - .5) * sh / P.FPS
        z, x, y, r = shake(max(q, math.floor(t * P.FPS + .5) / P.FPS - .5 / P.FPS))
        a, b, c, d = base(q)
        out.append((z * a, x + b, y + c, r + d))
    return out


# ---- act one: the flat board, he looks lost -------------------------------------------------------------------------------------
# beat of the landing, camera that waits there: x, y, squares over the width, degrees, screen y of (x, y)
CAMS = [(1, 4.0, 4.0, 8.95, 0, 1166), (3, 4.0, 4.0, 8.85, -1.2, 1170), (4.5, 4.0, 4.0, 8.85, 1.2, 1170), (6, 4.0, 4.0, 8.8, -1.0, 1172), (7.5, 4.0, 4.0, 8.9, .8, 1168), (9, 4.0, 4.0, 8.75, -.8, 1174),
        (11, 6.30, 5.75, 4.3, -2.0, 960), (14, 4.0, 4.0, 8.75, 1.0, 960), (15.5, 4.03, 4.0, 8.5, -1.0, 960), (17, 6.40, 5.95, 3.6, 2.0, 960)]
PLY = {90: 1, 91: 3, 92: 4.5, 93: 6, 94: 7.5, 95: 9, 96: 11, 97: 14, 98: 15.5}
MOVE = .33                                              # seconds a piece is in the air
FULL = (4.0, 4.0, 8.75, 0, 1100)                      # camera of the second half: the whole board


def act1_cam(t):
    k = 0
    arr = [t_(b) - (.18 if b == 14 else .27) for b, *_ in CAMS]
    trn = [.0, .30, .22, .22, .22, .22, .30, .30, .22, .27]
    c = np.array(CAMS[0][1:], float)
    e = out3((t - .53) / .26)                            # from the queen in the air to the whole board
    if e < 1:
        c = lerp(np.array((6.3, 3.3, 3.3, -5.0, 900)), c, e)
    for a, d, q in zip(arr, trn, CAMS):
        if d == 0:
            continue
        e = io((t - (a - d)) / d, 2.8)
        if e > 0:
            c = lerp(c, np.array(q[1:], float), e)
    for b, a in ((1, .015), (3, .02), (4.5, .02), (6, .025), (7.5, .02), (9, .03), (11, .10), (12.5, .10), (14, .012), (15.5, .012), (17, .10)):       # hard zoom on the landing, given back with the next camera move
        n = next((q for q, (B, *_) in zip(range(99), CAMS) if B > b), None)
        q = t - t_(b) + .010
        if q > 0:
            back = io((t - (arr[n] - trn[n])) / trn[n], 2.8) if n is not None else 0.0      # (12.5 is a second zoom inside the picture of 11)
            c[2] *= 1 - (a * (1 - math.exp(-q / .030)) + .02 * min(q, 1.2)) * (1 - back)
    return c


def flat_state(t):
    """position, move in the air, progress"""
    pos, mv, u, last = GAME[90]["before"], None, 0.0, None
    for k, b in PLY.items():
        g = GAME[k]
        q = t - (t_(b) - MOVE)
        if q >= MOVE - .004:
            pos, last = g["after"], (k, t - t_(b))
        elif q > 0:
            mv, u, pos = (g["a"], g["b"], g["piece"]), q / MOVE, g["before"]
            break
        else:
            break
    return pos, mv, u, last


def ghost(kind, col, light="rim"):
    from photo_set import cutout
    im = cutout(kind, col, yaw=20, pitch=0, lens=50, light="studio" if col == "white" else light, size=1500, aspect=.62)
    a = im[..., 3].astype(np.float32) / 255
    l = (im[..., 1].astype(np.float32) / 255) ** 2.2 * a
    return cv2.GaussianBlur(l, (0, 0), 11), cv2.GaussianBlur(a, (0, 0), 11)


GH = {}


def lens(R, G, kind, col, x, y, scale, rot=0.0):
    """a giant piece right in front of the lens, out of focus"""
    if (kind, col) not in GH:
        GH[kind, col] = ghost(kind, col)
    l, a = GH[kind, col]
    sprite(R, G, l, a, aff(scale, scale, x, y, rot, ox=a.shape[1] / 2, oy=a.shape[0] / 2), 1.0, 1.0, H)


VARIANT = sys.argv[sys.argv.index("--variant") + 1] if "--variant" in sys.argv else "a"
B_END = 186                                             # version b: opens on frame P.B0 with the board after 48...Qf2; from here on it is version a


def act1(FL, t):
    b = b_(t)
    open_b = VARIANT == "b" and t * P.FPS < B_END
    c = act1_cam(t)
    z, dx, dy, ro = shake(t)
    pos, mv, u, last = flat_state(t)
    if open_b:                                          # his corner in the upper half, the sentence below it
        c = np.array((6.30, 6.2, 4.65 * (1 - .035 * (t - 4.8)), -2.0, 590))
        pos, mv, u, last = GAME[96]["after"], None, 0.0, None
    cam = Cam(c[0], c[1], c[2] / z, c[3] + ro, W / 2 + dx, c[4] + dy)
    night = open_b or b >= P.b_of(F(11) / P.FPS - .001)
    # the light goes: the lamp closes in on his corner
    k = clamp((b - 4) / 6.5)
    if not night:
        look = dict(wall=.88, light=.86, dark=.014, spot=(5.2, 5.6, lerp(12, 5.2, k), lerp(1.0, .38, k)))
    else:
        up = io((b - 12.4) / 1.0) * (1 - io((b - 15.9) / .9))
        look = dict(wall=.026, light=.84, dark=.006, spot=(lerp(6.4, 5.6, up), lerp(6.4, 1.4, up), 3.6 if up < .5 else 5.4, .10 if up < .5 else .34))

    def under(R, G):
        if open_b:
            for k, w in enumerate(("magnus was", "one move", "from getting", "mated.")):
                text(R, G, w, 62 + dx * .3, 1128 + 128 * k + dy * .3, 158, WHITE_INK, track=-.042, over=True)
        elif b < 11:
            for g in (1, 2):
                sung(R, G, t, BLACK_INK, g, dx * .25, dy * .25)
    burn = clamp((t - 5.18) / .10) * (1 if b < 13 else 0) + clamp((t - 7.18) / .12) * (1.1 if b > 16 else 0)
    if open_b:
        burn = 1.0
    burn *= .86 + .22 * sum(math.exp(-(t - t_(h)) / .16) for h in (12.5, 17) if t >= t_(h))          # it flares up on the beat
    fly = None
    if last and GAME[last[0]]["cap"] and last[1] < .5:
        q, g = last[1], GAME[last[0]]
        x, y = uv(g["b"])
        fly = (g["cap"], x + 7.5 * q, y - 5.5 * q + 9 * q * q, 9 * q, 1 + .9 * q)
    hop = None
    if last and last[1] < .2:
        x0, y0 = uv(GAME[last[0]]["b"])
        a = HITS.get(PLY[last[0]], .4) * .16
        hop = lambda s, x, y: 0.0 if s == GAME[last[0]]["b"] else a * math.exp(-math.hypot(x - x0, y - y0) / 2.6) * max(0.0, math.sin(math.pi * clamp((last[1] - .012 * math.hypot(x - x0, y - y0)) / .16)))
    if night:
        look["light"] *= 1 - .52 * min(1, burn)
    R, G = FL.draw(t, cam, pos, mv, u, burn=burn, under=under, fly=fly, hop=hop, **look)
    # his rook crosses the lens on its way up to the eighth rank
    q = (t - (t_(14) - .43)) / .22
    if 0 < q < 1:
        lens(R, G, "rook", "white", lerp(420, 380, q), lerp(3500, -1500, q), 1.55, -.06)
    return R, G


# ---- the lines that were not played, and the board after the drop -----------------------------------------------------------------
def covered(key):
    """free squares next to the mated king (all covered) + his own square"""
    import chess
    pos = GAME[key]["after"]
    k = next(s for s, c in pos.items() if c == "k")
    return k, [s for s in chess.SquareSet(chess.BB_KING_ATTACKS[k]) if pos.get(s, "P").isupper()]


def act3(FL, t):
    b = b_(t)
    z, dx, dy, ro = shake(t)
    pos, mv, u, fly, green, hop = GAME[99]["after"], None, 0.0, None, np.zeros((8, 8), np.float32), None
    cap = []

    def play(key, land):
        nonlocal pos, mv, u, fly
        g, q = GAME[key], t - (t_(land) - .40)
        if q >= .396:
            pos = g["after"]
            if g["cap"] and q - .40 < .5:
                w = q - .40
                x, y = uv(g["b"])
                fly = (g["cap"], x - 6.5 * w, y - 6.0 * w + 9 * w * w, -8 * w, 1 + .9 * w)
        elif q > 0:
            mv, u, pos = (g["a"], g["b"], g["piece"]), q / .40, g["before"]

    c = np.array(FULL, float)
    if b >= 46:                                         # the last position of the game, his king lies down; at the end the camera dives into the queen
        look, fg = dict(wall=.88, light=.86, dark=.014), BLACK_INK
        pos = {q: x for q, x in pos.items() if x != "k"}
        x, y = uv(sq("h7"))
        fly = ("k", x + .02, y + .10, 1.42, 1.0)
        c[2] *= 1.02 - .02 * (t - t_(47.5))
        e = clamp((t - (t_(51) - .44)) / .44) ** 2.2
        v = c[2] ** (1 - e) * .30 ** e
        k = ((v - .30) / (c[2] - .30)) ** .9             # she stays where she is on the screen, then slides to the middle
        c = np.array((lerp(7.5, c[0], k), lerp(2.12, c[1], k), v, 9 * e, lerp(960, c[4], k)))
    elif b < 25:                                        # white studio, the real game
        look, fg = dict(wall=.88, light=.86, dark=.014), BLACK_INK
        e = out3((t - t_(23.5) + .12) / .30)
        c[2] = lerp(3.4, FULL[2], e)
        c[0], c[1] = lerp(6.0, FULL[0], e), lerp(2.6, FULL[1], e)
    else:                                               # black room: not played
        look, fg = dict(wall=.010, light=.84, dark=.006, spot=(6.4, 2.2, 4.6, .34)), WHITE_INK
        c[2] *= 1 - .008 * (t - t_(25)) if b < 35 else 1 - .008 * (t - t_(35))
    for b0, to in ((31.5, (4.06, 4.0, 8.42, 0, 1108)), (33, (4.06, 4.0, 8.32, 0, 1112)), (41, (4.06, 4.0, 8.42, 0, 1108))):        # hard zoom on the mated king
        if b0 <= b < b0 + 2.4 and not (b0 == 31.5 and b >= 33):
            k = (1 - math.exp(-(t - t_(b0) + .012) / .034)) * (1 - io((b - 33.55) / .45) if b < 35 else 1)
            c = lerp(c, np.array(to), k)
            c[2] *= 1 - .008 * (t - t_(b0))
    if 25 <= b < 35:
        play("Kxh6", P.KXH6)
        if b >= P.RH8:
            pos, mv, fly = GAME["Rh8"]["after"], None, None
        if b > 34.0:                                    # back: the two moves run in reverse
            q = (b - 34.0) / .5
            if q < 1:
                g = GAME["Rh8"]
                mv, u, pos = (g["a"], g["b"], g["piece"]), 1 - q, g["before"]
            else:
                g = GAME["Kxh6"]
                mv, u, pos = (g["a"], g["b"], g["piece"]), 2 - q, g["before"]
    elif 35 <= b < 46:
        play("gxh6", P.GXH6)
        if b >= P.RXF7:
            pos, mv, fly = GAME["Rxf7"]["after"], None, None
    key, t1 = ("Rh8", t_(30)) if 30 <= b < 34.0 else ("Rxf7", t_(39.5)) if 39.5 <= b < 46 else (None, 0)
    if key:
        k, fr_ = covered(key)
        for n, s in enumerate([k] + sorted(fr_, key=lambda s: -s)):
            on = t1 + .02 + .11 * n
            x, y = uv(s)
            if t > on:
                green[int(y), int(x)] = (1.0 if n else 1.25) * (1 - .25 * math.exp(-(t - on) / .10) * math.cos((t - on) * 40)) * (.88 + .20 * max(math.exp(-max(0, t - t_(h)) / .12) * (t >= t_(h)) for h in (31.5, 33, 41)))

    def under(R, G):
        o = dict(ox=dx * .5, oy=dy * .5)
        if b >= 46:
            k = FULL[2] / c[2]                          # the words are fixed to the wall: they fly past in the dive
            if k < 3:
                for w, y0, q in (("karjakin", 330, 0), ("resigned.", 536, 0)):
                    X, Y = cam.pt(FULL[0] + (62 - 540) / (W / FULL[2]), FULL[1] + (y0 - FULL[4]) / (W / FULL[2]))
                    text(R, G, w, X, Y, fit(w, 930), fg, zoom=k, over=True)
        elif b < 25:
            word(R, G, "two ways", 62, 344, fit("two ways", 925), fg, t, t_(23.5) - .04, **o)
            word(R, G, "to take her.", 64, 540, fit("to take her.", 925), fg, t, t_(23.5) + .10, **o)
        elif key:
            word(R, G, "mate.", 60, 540, fit("mate.", 945), LIME, t, t1, **o)
        elif b < 28.5 or 35 <= b < 39.5:
            t0 = t_(25) if b < 30 else t_(35)
            word(R, G, "with", 58, 336, 214, fg, t, F(25 if b < 30 else 35) / P.FPS - .001, **o)
            w = "the king?" if b < 30 else "the pawn?"
            word(R, G, w, 58, 540, fit("the pawn?", 930), fg, t, t0 + .14, **o)
        if 25 <= b < 46:
            small(R, G, "not played", 1006, 196, 46, (.80, .80), right=True, ox=dx * .5, oy=dy * .5)
    cam = Cam(c[0], c[1], c[2] / z, c[3] + ro, W / 2 + dx, c[4] + dy)
    if b >= 46:                                         # shadow of the king that lies there
        _u = under

        def under(R, G):
            _u(R, G)
            X, Y = cam.pt(7.52, 1.5 + FOOT - .02)
            FL.pc.shadow(R, G, "pawn", X, Y, cam.z * 1.5, .8)
    R, G = FL.draw(t, cam, pos, mv, u, under=under, green=green, fly=fly, broken=True, **look)
    if b < 25 or b >= 46 and c[2] > 3:
        X, Y = cam.pt(*uv(P_H6))
        exclaim(R, G, X - 1.0 * cam.z, Y - .02 * cam.z, 1.05 * cam.z, GREEN, t, t_(23.5) + .02, edge=(.95, .95), rot=.04)
    return R, G


P_H6 = 47


# ---- 3D pictures ------------------------------------------------------------------------------------------------------------------
def first(t):
    """the black queen, enormous, and whom it is about; the camera falls towards her and finds her on the board"""
    l, m, _, _ = plate("Q0", 0)

    def words(R, G):
        sung(R, G, t, BLACK_INK, 0)
    e = lambda q: clamp((q - .40) / .16) ** 2.2
    base = lambda q: (1.0 + .06 * q + 1.5 * e(q), 0, 0, -5 * e(q))
    return scene(backdrop((.90, .90), 1), l, m, .95, shake_path(t, base, 12, .6), .64, .42, shadow=True, words=words)


def lone(t):
    """his king, one beat of silence"""
    R, G = backdrop((.004, .004), 2)
    l, m, _, _ = plate("L", 0)
    _over(R, G, l, m, 1.0)
    return dive(R, G, z=1.42 + .05 * (t - t_(18)), cx=.5, cy=.50)


on3 = lambda c: (lambda v: proj(c, np.hstack([v, np.zeros((len(v), 1))])))


def drop(name, f, t, ask=None):
    """the same landing from three sides"""
    l, m, p, c = plate(name, f)
    b0 = dict(A=19, B=20.5, C=22)[name]
    q = t - t_(b0)
    if name != "C":
        l, m = falling(l, m, c, (3.5, 1.5), q)
    k = 1 + .55 * math.exp(-max(0, q) / .05) * (q > -.005)
    back, gain = dict(A=((.010 * k, .20 * k), .95), B=((.008, .008), .84), C=((.90, .90), .92))[name]

    def words(R, G):
        z = fit("queen h6.", 930)
        if ask:
            text(R, G, ask, 62, 408, 380, WHITE_INK, over=True)
        if name == "B":
            word(R, G, "queen", 62, 390, z, WHITE_INK, t, F(20.5) / 30)
            word(R, G, "h6.", 1000 - int(width("h6.", z)), 390, z, LIME, t, F(21) / 30)

    def extra(R, G):
        if name == "C" and q > 0:
            exclaim(R, G, MX + 545, MY + 1390, 480, LIME, t, F(22) / 30 + .03, edge=(.95, .95), rot=-.08)
            _over(R, G, l, p, gain)                      # the pieces stand in front of it
        if q > .012:
            crack(R, G, on3(c), p, clamp((q + .03) / .10))
        dust(R, G, c, (3.5, 1.5, 0), q, 5 + ord(name), front=p)
    push = lambda s: (1.0 + .05 * max(0, s - t_(b0)), 0, 0, dict(A=-2.5, B=2.0, C=0)[name] * math.exp(-max(0, s - t_(b0)) / .10))
    R, G = scene(backdrop(back, dict(A=3, B=2, C=1)[name]), l, m, gain, shake_path(t, push, 8, .7), .5, .55, extra=extra, shadow=name == "A", words=words)
    if 0 <= q < .30:                                    # echo of the impact: the picture runs ahead of itself
        k = .42 * math.exp(-q / .085)
        for z in (1.10, 1.22):
            M = np.float32([[z, 0, W * .5 * (1 - z)], [0, z, H * .55 * (1 - z)]])
            R = R + k * .5 * (cv2.warpAffine(R, M, (W, H)) - R)
            G = G + k * .5 * (cv2.warpAffine(G, M, (W, H)) - G)
    return R, G


def slam(name, f, t):
    """a rook gives mate in a line that was not played"""
    l, m, p, c = plate(name, f)
    b0 = dict(M1=28.5, M2=38)[name]
    q = t - t_(b0)
    at = (3.5, 3.5) if name == "M1" else (1.5, 2.5)
    l, m = falling(l, m, c, at, q)

    def words(R, G):
        z, w = fit("rook", 510), "h8." if name == "M1" else "f7."
        word(R, G, "rook", 486, 430, z, WHITE_INK, t, F(b0) / 30)
        word(R, G, w, 1000 - int(width(w, z)), 430 + int(.80 * z), z, LIME, t, F(b0) / 30 + .10)
        small(R, G, "not played", 1006, 196, 46, (.80, .80), right=True)
    push = lambda s: (1.0 + .05 * max(0, s - t_(b0)), 0, 0, (-2.2 if name == "M1" else 2.2) * math.exp(-max(0, s - t_(b0)) / .10))
    return scene(backdrop((.007, .007), 2), l, m, .84, shake_path(t, push, 8, .7), .5, .6, extra=lambda R, G: dust(R, G, c, (*at, 0), q, 31 + b0, front=p), words=words)


K1 = F(45.1)


def resign(f, t):
    """he tips his king"""
    l, m, p, c = plate("K", min(f, K1))

    def words(R, G):
        word(R, G, "karjakin", 62, 330, fit("karjakin", 930), BLACK_INK, t, F(44.5) / 30)
        word(R, G, "resigned.", 62, 536, fit("resigned.", 930), BLACK_INK, t, F(46) / 30)

    def extra(R, G):
        crack(R, G, on3(c), p)
        if t > t_(44.5):
            dust(R, G, c, (4.2, 4.0, 0), t - t_(44.5), 77, .55, (.25, .25))
    base = lambda s: (1.0 + .03 * (s - t_(43)), 0, 0, 0)
    return scene(backdrop((.90, .90), 1), l, m, .92, shake_path(t, base, 6, .6), .55, .62, extra=extra, shadow=True, words=words)


def last(t):
    """the white queen alone: the first frame of the film in negative"""
    l, m, p, c = plate("Z", 0)

    def words(R, G):
        if t < F(54) / 30 - .001:
            word(R, G, "world", 62, 400, fit("world", 930), WHITE_INK, t, F(51) / 30)
            word(R, G, "champion.", 62, 600, fit("champion.", 930), LIME, t, F(52.5) / 30)
        else:
            word(R, G, "on his", 62, 400, fit("on his", 930), WHITE_INK, t, F(54) / 30)
            word(R, G, "birthday.", 62, 610, fit("birthday.", 930), LIME, t, F(54) / 30 + .20)
        if t > t_(55.5):
            a = clamp((t - t_(55.5)) / .2)
            for k, w in enumerate(("carlsen - karjakin", "new york 2016", "CamefromXegave")):
                small(R, G, w, 62, 1010 + 54 * k + 18 * (k == 2), 42, (.80, .80), a)
    base = lambda s: (1.0 + .45 * math.exp(-max(0, s - t_(51)) / .085) + .06 * (1 - clamp((s - t_(51)) / (P.DUR - t_(51)))), 0, 0, 0)       # out of the queen the camera dived into
    return scene(backdrop((.006, .006), 2), l, m, .88, shake_path(t, base, 9 if t < t_(52) else 5, .5), .62, .50, extra=lambda R, G: crack(R, G, on3(c), p), words=words)


# ---- the film -----------------------------------------------------------------------------------------------------------------------
NEG = {F(11), F(19) + 3, F(28.5), F(38), P.NF - 1}          # single negative frames
WHITE_FL = {F(20.5): .45, F(22): .45, F(51): .5, F(25): .0}
CUT = dict(first=17, lone=F(18), A=F(19) - 1, B=F(20.5) - 1, C=F(22) - 4, board=F(23.5) - 3, M1=F(28.5) - 4, b2=F(30), M2=F(38) - 4, b3=F(39.5), K=F(43), last=F(47.5), Z=F(51))


def speed(t):
    """how much the flat picture moves within this frame: number of samples for the motion blur"""
    if t < t_(18):
        a, b = act1_cam(t - .008), act1_cam(t + .008)
        v = np.hypot(*(a[:2] - b[:2])) * W / a[2] + abs(a[2] - b[2]) / a[2] * 700 + abs(a[4] - b[4])
        mv = flat_state(t)[1] is not None
    else:
        v = 60 if -.12 < t - t_(23.5) < .14 else 0
        bb = b_(t)
        mv = any(-.40 < t - t_(k) < 0 for k in (P.KXH6, P.GXH6)) or 34 < bb < 35
        v += 200 * (t > t_(51) - .40)
    s0, s1 = shake(t - .008), shake(t + .008)
    v += abs(s0[0] - s1[0]) * 700 + math.hypot(s0[1] - s1[1], s0[2] - s1[2])
    n = 1 if v < 1.5 else 3 if v < 6 else 5 if v < 25 else 8 if v < 80 else 12 if v < 190 else 20
    return max(n, 5 if mv else 1)


def why(i):
    """version c: the green impact looks ahead for half a second"""
    q = 262 + i * 14 / 16
    return drop("A", int(round(q)), q / P.FPS + 1e-4, ask="why?")


def picture(FL, i):
    t = i / P.FPS + 1e-4
    C = CUT
    if VARIANT == "c" and i < C["first"]:
        return why(i)
    if i < C["first"]:
        return first(t)
    if i < C["lone"]:
        fn = act1
    elif i < C["A"]:
        return lone(t)
    elif i < C["B"]:
        return drop("A", i, t)
    elif i < C["C"]:
        return drop("B", i, t)
    elif i < C["board"]:
        return drop("C", i, t)
    elif i < C["M1"] or C["b2"] <= i < C["M2"] or C["b3"] <= i < C["K"]:
        fn = act3
    elif i < C["b2"]:
        return slam("M1", i, t)
    elif i < C["b3"]:
        return slam("M2", i, t)
    elif i < C["last"]:
        return resign(i, t)
    elif i < C["Z"]:
        fn = act3
    else:
        return last(t)
    n = speed(t) if "--fast" not in sys.argv else 1
    R = G = 0
    for j in range(n):
        a, b = fn(FL, t + (((j + .5) / n - .5) * .55 / P.FPS if n > 1 else 0))
        R, G = R + a, G + b
    return R / n, G / n


def frame(FL, FM, i):
    R, G = picture(FL, i)
    R, G = np.ascontiguousarray(R, np.float32), np.ascontiguousarray(G, np.float32)
    k = WHITE_FL.get(i, 0)
    if k:
        R += k * (1.1 - R)
        G += k * (1.1 - G)
    b = b_(i / P.FPS + 1e-4)
    dark = 11 <= b < 19 or VARIANT == "b" and b < 11 or 20.3 < b < 21.8 or 25 <= b < 43 or b >= 51
    return FM.develop(R, G, i, neg=i in NEG or VARIANT == "c" and i == CUT["first"] - 1, dark=dark, vig=.20 if dark else .13)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills")
    ap.add_argument("--out", default=str(P.BUILD / "stills.jpg"))
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--w", type=int, default=320)
    ap.add_argument("--range")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--video")
    ap.add_argument("--variant", default="a")
    a = ap.parse_args()
    FL, FM = Flat(), Film()
    if a.stills:
        fs = [int(v) for v in a.stills.split(",")]
        ims = []
        for f in fs:
            im = frame(FL, FM, f)
            if a.w >= W:
                cv2.imwrite(a.out.replace(".jpg", f"_{f}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            ims.append(cv2.resize(im, (min(a.w, W), min(a.w, W) * 16 // 9), interpolation=cv2.INTER_AREA).copy())
        while len(ims) % a.cols:
            ims.append(ims[0] * 0)
        sheet = np.vstack([np.hstack(ims[i:i + a.cols]) for i in range(0, len(ims), a.cols)])
        cv2.imwrite(a.out, sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        return
    f0, f1 = (int(v) for v in a.range.split(",")) if a.range else (0, P.NF)
    out = a.video or str(P.BUILD / ("draft_v.mp4" if a.half else "full_v.mp4"))
    s = "540x960" if a.half else f"{W}x{H}"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", s, "-r", str(P.FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                          "-c:v", "libx264", "-threads", "1", "-preset", "veryfast" if a.half else "medium", "-crf", "21" if a.half else "17", "-maxrate", "26M", "-bufsize", "40M",
                          "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", out], stdin=subprocess.PIPE)
    import time
    t0 = time.time()
    for i in range(f0, f1):
        im = frame(FL, FM, i)
        if a.half:
            im = cv2.resize(im, (540, 960), interpolation=cv2.INTER_AREA)
        p.stdin.write(im.tobytes())
        if i % 40 == 0:
            print(i, "%.2f s a frame" % ((time.time() - t0) / (i - f0 + 1)), flush=True)
    p.stdin.close()
    assert p.wait() == 0


if __name__ == "__main__":
    main()
