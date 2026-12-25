"""Shrink chess, the picture: charred wood seen from straight above, photo pieces, a ring that cracks, glows and falls into the pit.

render.py --stills 329,352.5,..   (beats) -> build/.../stills       render.py --range f0,f1 --out part.mp4       render.py full [--workers 2]"""
import argparse
import math
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numba as nb
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fischer-13"))
sys.path.insert(0, str(HERE))
import plan as P                                        # noqa: E402
import draw as D                                        # noqa: E402  sprites with mip levels, from edits/fischer-13
from draw import _bil, aff                              # noqa: E402

cv2.setNumThreads(1)
W, H, FPS = P.W, P.H, P.FPS
jit = nb.njit(cache=True, fastmath=True, nogil=True)
EMBER, IVORY = np.array([1.0, .235, .030]), np.array([.93, .83, .66])
FONT = str(HERE / "fonts/LeagueGothic-Regular.ttf")
T = 256                                                 # texture px per square
clamp = lambda u: min(1.0, max(0.0, u))
smooth = lambda u: clamp(u) ** 2 * (3 - 2 * clamp(u))
out3 = lambda u: 1 - (1 - clamp(u)) ** 3
out5 = lambda u: 1 - (1 - clamp(u)) ** 5


def io(u, p=2.4):
    u = clamp(u)
    return u ** p / (u ** p + (1 - u) ** p)


# ---- textures ---------------------------------------------------------------------------------------------------------------------------
def noise(rng, n, sx, sy=None, oct=4):
    out = np.zeros((n, n), np.float32)
    for k in range(oct):
        a = rng.normal(0, 1, (n, n)).astype(np.float32)
        s = (sx / 2 ** k, (sy or sx) / 2 ** k)
        a = gaussian_filter(a, (max(.5, s[1]), max(.5, s[0])), mode="wrap")
        out += a / a.std() * .55 ** k
    return out / out.std()


SHARDS = 8


@lru_cache(None)
def textures():
    """the board as 8 x 8 burnt planks: colour (mips), crack distance, crack start, shard labels and centres"""
    f = P.BUILD / "tex.npz"
    if not f.exists():
        r = np.random.default_rng(4)
        S = 8 * T
        col = np.zeros((S, S, 3), np.float32)
        grain_v, grain_h = noise(r, S, 2.2, 90), noise(r, S, 90, 2.2)
        blotch, fine = noise(r, S, 60), noise(r, S, 1.6, oct=2)
        yy, xx = np.mgrid[:T, :T].astype(np.float32) + .5
        m = np.minimum(np.minimum(xx, T - xx), np.minimum(yy, T - yy))
        crack, start, lab = np.zeros((S, S), np.float32), np.zeros((S, S), np.float32), np.zeros((S, S), np.uint8)
        cen = np.zeros((8, 8, SHARDS, 2), np.float32)
        wob = [noise(r, T, 26, oct=4) * 9 for _ in range(2)]
        for j in range(8):
            for i in range(8):
                q = np.s_[j * T:(j + 1) * T, i * T:(i + 1) * T]
                light = (i + j) % 2 == 0                # a8 is light
                g = (grain_v if light else grain_h)[q]
                base = np.array([.56, .335, .175] if light else [.098, .050, .032], np.float32) * float(1 + .07 * r.normal())
                v = 1 + (.105 if light else .22) * g + .09 * blotch[q] + .03 * fine[q]
                edge = np.exp(-m / 5.0) * .55 + np.exp(-m / 26.0) * .20          # planks are charred at the rim
                c = base * np.clip(v, .3, 1.9)[..., None] * (1 - edge)[..., None]
                hi = np.clip(1 - np.abs(np.minimum(xx, yy) - 4.5) / 2.2, 0, 1) * (np.minimum(T - xx, T - yy) > 4)
                lo = np.clip(1 - np.abs(np.minimum(T - xx, T - yy) - 4.0) / 3.0, 0, 1)
                c = c * (1 + .75 * hi - .55 * lo)[..., None]
                c[m < 2.2] = (.004, .002, .0015)
                col[q] = c
                # cracks: borders between random cells, wobbled
                a = r.uniform(0, 2 * np.pi)
                pts = [(T / 2 + r.normal(0, 12), T / 2 + r.normal(0, 12))]
                for n in range(SHARDS - 1):
                    th = a + (n + r.uniform(-.28, .28)) * 2 * np.pi / (SHARDS - 1)
                    pts.append((T / 2 + math.cos(th) * T * r.uniform(.33, .50), T / 2 + math.sin(th) * T * r.uniform(.33, .50)))
                pts = np.array(pts, np.float32)
                wx, wy = xx + np.roll(wob[0], (j * 37, i * 53), (0, 1)), yy + np.roll(wob[1], (i * 41, j * 29), (0, 1))
                d = np.hypot(wx[..., None] - pts[:, 0], wy[..., None] - pts[:, 1])
                o = np.sort(d, -1)
                k = np.argmin(d, -1)
                crack[q] = np.minimum((o[..., 1] - o[..., 0]) * .5, 40)
                s0 = np.array([r.uniform(.15, .85) * T, r.uniform(.15, .85) * T])
                start[q] = np.hypot(xx - s0[0], yy - s0[1]) / T * .75 + .06 * wob[0] / 9
                lab[q] = k
                for n in range(SHARDS):
                    cen[j, i, n] = (xx[k == n].mean(), yy[k == n].mean())
        np.savez(f, col=col.astype(np.float16), crack=crack.astype(np.float16), start=start.astype(np.float16), lab=lab, cen=cen, heat=noise(r, S, 34, oct=5).astype(np.float16))
    z = np.load(f)
    col = z["col"].astype(np.float32)
    mips = [col, cv2.resize(col, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)]
    return mips, z["crack"].astype(np.float32), z["start"].astype(np.float32), z["heat"].astype(np.float32), z["lab"], z["cen"]


@lru_cache(None)
def pit():
    r = np.random.default_rng(9)
    a = noise(r, 512, 46, oct=5)
    b = noise(r, 512, 30, oct=5)
    return a, b


# ---- kernels ------------------------------------------------------------------------------------------------------------------------------
@jit
def _pit(R, a, b, t, glow, cx, cy, half):
    """what is under the board: black, with embers breathing far below"""
    h, w = R.shape[0], R.shape[1]
    for y in range(h):
        for x in range(w):
            u, v = x * .30, y * .30
            i, j = int(u + t * 5) % 512, int(v + t * 9) % 512
            k, l = int(u * 1.4 - t * 7) % 512, int(v * 1.4 + t * 4) % 512
            n = a[j, i] * .6 + b[l, k] * .6
            vein = math.exp(-abs(n) * 5.0)
            q = max(0.0, n * .5 + .15)
            dx, dy = (x - cx) / 620.0, (y - cy) / 800.0
            f = math.exp(-(dx * dx + dy * dy) * 1.1)
            up = (y / h) ** 2
            e = glow * f * (.35 * q * q + .55 * vein * vein * q + .05) + .030 * up * (.4 + q)
            R[y, x, 0] = .0075 + e
            R[y, x, 1] = .0050 + e * .20 + .25 * e * e
            R[y, x, 2] = .0048 + e * .022


@jit
def _board(R, E, C, mscale, crack, start, heat, solid, hot, cr, wash, red, px, bx, by, T_, shade):
    """squares that stand; hot = how much a square glows from its rim, cr = how far the cracks have run, wash = last move, red = check"""
    h, w = R.shape[0], R.shape[1]
    S = 8 * px
    x0, x1, y0, y1 = max(0, int(bx)), min(w, int(bx + S) + 1), max(0, int(by)), min(h, int(by + S) + 1)
    k = T_ / px
    n = C.shape[0]
    N = crack.shape[0]
    for y in range(y0, y1):
        gy = (y + .5 - by) * k
        if gy < 0 or gy >= N:
            continue
        j = int(gy / T_)
        for x in range(x0, x1):
            gx = (x + .5 - bx) * k
            if gx < 0 or gx >= N:
                continue
            i = int(gx / T_)
            if solid[j, i] == 0:
                continue
            u, v = gx * mscale - .5, gy * mscale - .5
            iu, iv = int(max(u, 0)), int(max(v, 0))
            iu1, iv1 = min(iu + 1, n - 1), min(iv + 1, n - 1)
            fu, fv = max(u - iu, 0), max(v - iv, 0)
            tx, ty = gx - i * T_, gy - j * T_
            m = min(min(tx, T_ - tx), min(ty, T_ - ty)) / T_
            g, c0 = hot[j, i], cr[j, i]
            wa, re = wash[j, i], red[j, i]
            char = 1 - .62 * g * (1 - .3 * m)
            X, Y = int(gx), int(gy)
            e = 0.0
            if g > .003:
                q = max(0.0, heat[Y, X] * .30 + .55 - m * 2.6 + (g - 1) * .55)
                e += g * g * q * q * 1.15 + g * .035
            if c0 > .003:
                a = (c0 - start[Y, X]) * 4
                a = 0.0 if a < 0 else 1.0 if a > 1 else a
                if a > 0:
                    d = crack[Y, X]
                    wd = 1.0 + 3.2 * a * c0
                    line = math.exp(-(d / wd) ** 2)
                    e += a * (line * 2.6 + math.exp(-d / (5 + 12 * c0)) * .55 * c0)
                    char *= 1 - .5 * a * math.exp(-d / 9.0)
            e += re * (.30 + .75 * math.exp(-m * 9)) * .8
            rim = wa * (.10 + .55 * math.exp(-(m - .035) ** 2 * 1400))
            sh = shade * (1.06 - .10 * (gx / N) - .12 * (gy / N))
            for c in range(3):
                p = (C[iv, iu, c] * (1 - fu) + C[iv, iu1, c] * fu) * (1 - fv) + (C[iv1, iu, c] * (1 - fu) + C[iv1, iu1, c] * fu) * fv
                p *= char * sh
                if c == 0:
                    ee = e + rim * .85
                elif c == 1:
                    ee = e * .165 + .10 * e * e / (1 + .55 * e) + rim * .50
                else:
                    ee = e * .010 + .022 * e * e / (1 + .55 * e) + rim * .13
                R[y, x, c] = p + ee
                E[y, x, c] += ee * .75


@jit
def _shard(R, E, C, crack, lab, n, X0, Y0, cx, cy, sx, sy, s, rot, dark, hot, T_):
    """one splinter of a plank: tile texture at (X0, Y0), centre (cx, cy) in the tile, at screen (sx, sy), s screen px per texture px"""
    h, w = R.shape[0], R.shape[1]
    r = T_ * .62 * s + 2
    ca, sa = math.cos(rot) / s, math.sin(rot) / s
    for y in range(max(0, int(sy - r)), min(h, int(sy + r) + 1)):
        for x in range(max(0, int(sx - r)), min(w, int(sx + r) + 1)):
            dx, dy = x + .5 - sx, y + .5 - sy
            u, v = cx + ca * dx + sa * dy, cy - sa * dx + ca * dy
            if u < 0 or v < 0 or u >= T_ or v >= T_:
                continue
            X, Y = X0 + int(u), Y0 + int(v)
            if lab[Y, X] != n:
                continue
            d = min(crack[Y, X], min(min(u, T_ - u), min(v, T_ - v)))
            e = hot * (math.exp(-d / 5.0) * 2.4 + .16 * math.exp(-d / 30.0))
            for c in range(3):
                ee = e if c == 0 else e * .165 + .10 * e * e / (1 + .55 * e) if c == 1 else e * .010 + .02 * e * e / (1 + .55 * e)
                R[y, x, c] = C[Y, X, c] * dark + ee
                E[y, x, c] = E[y, x, c] * .0 + ee * .8


@jit
def _sprite(R, E, Pm, A, M, alpha, tr, tg, tb, er, lo, hi):
    """grey sprite, tinted; er adds ember light where the piece is bright; the light of the ring comes from below (lo..hi = screen rows)"""
    h, w = A.shape
    x0, x1, y0, y1 = 1e9, -1e9, 1e9, -1e9
    for sx in (0.0, float(w)):
        for sy in (0.0, float(h)):
            x = M[0, 0] * sx + M[0, 1] * sy + M[0, 2]
            y = M[1, 0] * sx + M[1, 1] * sy + M[1, 2]
            x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    ia, ib, ic, id_ = M[1, 1] / det, -M[0, 1] / det, -M[1, 0] / det, M[0, 0] / det
    for y in range(max(0, int(y0) - 1), min(R.shape[0], int(y1) + 2)):
        for x in range(max(0, int(x0) - 1), min(R.shape[1], int(x1) + 2)):
            dx, dy = x + .5 - M[0, 2], y + .5 - M[1, 2]
            sx, sy = ia * dx + ib * dy - .5, ic * dx + id_ * dy - .5
            a = _bil(A, sx, sy) * alpha
            if a < .002:
                continue
            p = _bil(Pm, sx, sy) * alpha
            f = (y - lo) / max(1.0, hi - lo)
            g = er * max(0.0, f) ** 1.5 * (p * 1.6 + .05 * a)
            R[y, x, 0] = R[y, x, 0] * (1 - a) + p * tr + g
            R[y, x, 1] = R[y, x, 1] * (1 - a) + p * tg + g * .20
            R[y, x, 2] = R[y, x, 2] * (1 - a) + p * tb + g * .02
            for c in range(3):
                E[y, x, c] *= 1 - a
            E[y, x, 0] += g * .5
            E[y, x, 1] += g * .10


@jit
def _mask(R, E, A, M, alpha, r, g, b, mul, em):
    """a mask: mul = 1 darkens what is there (shadow), 0 covers with a colour"""
    h, w = A.shape
    x0, x1, y0, y1 = 1e9, -1e9, 1e9, -1e9
    for sx in (0.0, float(w)):
        for sy in (0.0, float(h)):
            x = M[0, 0] * sx + M[0, 1] * sy + M[0, 2]
            y = M[1, 0] * sx + M[1, 1] * sy + M[1, 2]
            x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    ia, ib, ic, id_ = M[1, 1] / det, -M[0, 1] / det, -M[1, 0] / det, M[0, 0] / det
    col = (r, g, b)
    for y in range(max(0, int(y0) - 1), min(R.shape[0], int(y1) + 2)):
        for x in range(max(0, int(x0) - 1), min(R.shape[1], int(x1) + 2)):
            dx, dy = x + .5 - M[0, 2], y + .5 - M[1, 2]
            a = _bil(A, ia * dx + ib * dy - .5, ic * dx + id_ * dy - .5) * alpha
            if a < .002:
                continue
            for c in range(3):
                if mul:
                    R[y, x, c] *= 1 - a
                else:
                    R[y, x, c] += a * (col[c] - R[y, x, c])
                E[y, x, c] = E[y, x, c] * (1 - a) + (0 if mul else a * col[c] * em)


@jit
def _spark(R, E, x, y, vx, vy, r, e):
    """a glowing splinter, drawn as a short streak"""
    n = max(1, min(14, int(math.hypot(vx, vy) / max(r, .5))))
    m = int(r * 3) + 1
    for k in range(n):
        u = k / n - .5
        X, Y = x + vx * u, y + vy * u
        for j in range(max(0, int(Y) - m), min(R.shape[0], int(Y) + m + 1)):
            for i in range(max(0, int(X) - m), min(R.shape[1], int(X) + m + 1)):
                q = math.exp(-((i + .5 - X) ** 2 + (j + .5 - Y) ** 2) / (r * r)) * e / n ** .6
                for c, z in ((0, q), (1, q * .30 + .10 * q * q), (2, q * .04 + .03 * q * q)):
                    R[j, i, c] += z
                    E[j, i, c] += z


@jit
def _finish(R, BL, gr, gx, gy, lut, ex, out):
    h, w = R.shape[0], R.shape[1]
    n = lut.shape[0] - 1
    gh, gw = gr.shape
    for y in range(h):
        cy = (y - h / 2) / (h / 2)
        yy, fy = y >> 2, (y & 3) * .25
        y2 = min(yy + 1, BL.shape[0] - 1)
        for x in range(w):
            cx = (x - w / 2) / (w / 2)
            v = ex * (1 - .13 * cx * cx - .16 * cy * cy * cy * cy)
            xx, fx = x >> 2, (x & 3) * .25
            x2 = min(xx + 1, BL.shape[1] - 1)
            g = gr[(y + gy) % gh, (x + gx) % gw] * 1.5
            for c in range(3):
                b = (BL[yy, xx, c] * (1 - fx) + BL[yy, x2, c] * fx) * (1 - fy) + (BL[y2, xx, c] * (1 - fx) + BL[y2, x2, c] * fx) * fy
                l = max(0.0, (R[y, x, c] + b) * v)
                l = l / (l + 1.0) * 2.0 if l > 1 else l       # hot light rolls off
                d = lut[min(n, int(math.sqrt(l * .5) * n))] + g
                out[y, x, c] = 0 if d < 0 else 255 if d > 255 else int(d + .5)


def _lut(n=4096):
    x = (np.arange(n) / (n - 1)) ** 2 * 2
    x = x * 1.28
    x = np.where(x < .55, x, .55 + (1 - np.exp(-(x - .55) / .45)) * .45)
    v = np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 1e-9, None) ** (1 / 2.4) - .055)
    v = v + .35 * (v - .42) * v * (1 - v) * 1.6
    return (np.clip(v / v[-1] * .99, 0, 1) * 255).astype(np.float32)


# ---- type ---------------------------------------------------------------------------------------------------------------------------------
@lru_cache(None)
def word(text, size, ss=2):
    f = ImageFont.truetype(FONT, size * ss)
    w = f.getlength(text)
    pad = int(.25 * size * ss)
    im = Image.new("L", (int(w) + 2 * pad, int(1.5 * size * ss)), 0)
    ImageDraw.Draw(im).text((pad, int(1.1 * size * ss)), text, font=f, fill=255, anchor="ls")
    a = np.asarray(im, np.float32) / 255
    s = cv2.GaussianBlur(a, (0, 0), .07 * size * ss)
    return a, np.clip(s * 1.5, 0, 1), pad, int(1.1 * size * ss), w / ss, ss


def say(R, E, text, x, y, size, col, alpha=1.0, zoom=1.0, em=.10, right=False):
    a, s, ox, oy, w, ss = word(text, size)
    if right:
        x -= w * zoom
    k = zoom / ss
    _mask(R, E, s, aff(k, k, x + 3, y + 7, ox=ox, oy=oy), .72 * alpha, 0, 0, 0, 1, 0)
    c = IVORY if col == "w" else EMBER * np.array([1.0, 1.05, 1.2])
    _mask(R, E, a, aff(k, k, x, y, ox=ox, oy=oy), alpha, c[0], c[1], c[2], 0, em if col == "w" else .42)
    return w * zoom


# ---- the state of the film at a beat --------------------------------------------------------------------------------------------------------
TR = 1.15                                               # beats a move needs
sx_ = lambda s: s[0]
sy_ = lambda s: 7 - s[1]
_r = np.random.default_rng(77)
DELAY = {(f, r): (_r.uniform(0, .42), _r.uniform(-1, 1), _r.uniform(.85, 1.2)) for f in range(8) for r in range(8)}
SH = _r.uniform(0, 1, (8, 8, SHARDS, 5)).astype(np.float32)
SPARKS = _r.uniform(0, 1, (3, 420, 8))
FLOAT = _r.uniform(0, 1, (90, 6))
JIT = _r.normal(0, 1, (P.NF + 40, 4))


def view(b):
    """square size, centre x, y"""
    V = np.array(P.VIEW)
    q = V[0].copy()
    for n, h in enumerate(P.BURN):
        u = io((b - h - .9) / 3.3, 2.2)
        q = np.exp(np.log(q) * (1 - u) + np.log(V[n + 1]) * u)
    u = io((b - P.REBUILD) / (P.B1 - 1.5 - P.REBUILD), 2.0)
    return np.exp(np.log(q) * (1 - u) + np.log(V[0]) * u)


def camera(b, f):
    px, cx, cy = view(b)
    ox, oy, z = 0.0, 0.0, 1.0
    for a, l, s, zoom, *_ in P.PUSH:
        up = out3((b - a + 1.2) / 1.2) if b < a else 1.0
        k = up * (1 - io((b - l) / 1.6, 2))
        if k <= 0:
            continue
        s = P.sim.sq(s)
        z *= zoom ** k
        ox -= (sx_(s) - 3.5) * px * k * (zoom - 1) * 1.0
        oy -= (sy_(s) - 3.5) * px * k * (zoom - 1) * 1.0
    oy = max(oy, (z - 1) * (4 - sum(h <= b for h in P.BURN)) * px)       # a push never lifts the back rank into the countdown
    # landings and rings
    sh = 0.0
    for m, l in zip(P.GAME, P.LAND):
        d = b - l
        if 0 <= d < 3:
            hard = .026 if m["cap"] else .020 if m["check"] else .008
            z *= 1 + hard * math.exp(-d * 2.4)
            sh += (9 if m["cap"] else 6 if m["check"] else 1.5) * math.exp(-d * 2.6)
    for h in P.BURN:
        d = b - h
        if 0 <= d < 8:
            z *= 1 + .050 * math.exp(-d * 1.1)
            sh += 30 * math.exp(-d * .85)
        elif -5 < d < 0:                                # the ground trembles before
            sh += 3.4 * smooth(1 + d / 5)
            z *= 1 + .035 * smooth(1 + d / 5)
    j = JIT[f]
    ox += sh * j[0] * .62
    oy += sh * j[1] * .62
    px *= z
    return px, cx + ox - 4 * px, cy + oy - 4 * px        # square size, left and top edge of the full 8 x 8 on screen


def situation(b):
    """level, pieces that stand (square -> letter), index of the last move that has landed"""
    n = sum(l <= b for l in P.LAND)
    lev = sum(h <= b for h in P.BURN)
    if n == 0:
        return lev, P.GAME[0]["before"], -1
    m = P.GAME[n - 1]
    st = dict(m["after"])
    st = {s: p for s, p in st.items() if P.sim.ring(s) >= lev}
    return lev, st, n - 1


class Painter:
    def __init__(self):
        self.pc = D.Pieces()
        self.R, self.E = np.zeros((H, W, 3), np.float32), np.zeros((H, W, 3), np.float32)
        r = np.random.default_rng(1)
        g = r.normal(0, 1, (700, 700)).astype(np.float32)
        self.gr = cv2.GaussianBlur(g, (0, 0), .7) / .4
        self.lut, self.out = _lut(), np.empty((H, W, 3), np.uint8)
        textures(), pit()

    def piece(self, p, x, y, px, alpha=1.0, rot=0.0, lift=0.0, shadow=1.0, glow=0.0, dim=1.0, scale=1.0, center=False):
        """foot at (x, y); px = size of a square"""
        c, k = ("w" if p.isupper() else "b"), D.KIND[p.lower()]
        U_ = px * 1.10 * scale
        if shadow > 0 and alpha > 0:
            m, fx, fy, U = self.pc.sh[k]
            s = U_ / U
            _mask(self.R, self.E, m, aff(s, s, x + lift * px * .5, y + lift * px * .16, ox=fx, oy=fy), alpha * shadow * .92 * (1 - .4 * min(1, lift * 1.6)), 0, 0, 0, 1, 0)
        lev, q = self.pc.s[c, k], 0
        while q < 3 and lev[q + 1][4] >= U_ * .95:
            q += 1
        Pm, A, fx, fy, U = lev[q]
        s = U_ / U
        t = (.70, .575, .425) if c == "w" else (1.0, .66, .42)
        py = (A.shape[0] * .55 - fy) if center else 0.0
        M = aff(s, s, x, y - lift * px * .42 + py * s, rot, ox=fx, oy=fy + py)
        _sprite(self.R, self.E, Pm, A, M, alpha, t[0] * dim, t[1] * dim, t[2] * dim, glow, y - U_ * .9, y + U_ * .1)

    def frame(self, f):
        R, E = self.R, self.E
        t = f / FPS
        b = P.b_of(t)
        lev, st, n = situation(b)
        px, bx, by = camera(b, f)
        mips, crack, start, heat, lab, cen = textures()
        E[:] = 0
        back = b >= P.REBUILD - .3                       # the board comes back
        # ---- the pit
        glow = .10
        for h in P.BURN:
            d = b - h
            glow += 1.5 * math.exp(-d * .55) if d >= 0 else .22 * smooth(1 + d / 6)
        glow += .5 * math.exp(-((b - 418.6) / 1.2) ** 2)
        _pit(R, *pit(), t, glow, W / 2, by + 4 * px, 4 * px)
        # ---- how hot the ring is
        solid, hot, cr, wash, red = (np.zeros((8, 8), np.float32) for _ in range(5))
        moved = [l for l in P.LAND if l <= b]
        done = len(moved)
        ringno = lev
        if lev < 3:
            k = done - 10 * lev                          # single moves played on this board
            last = moved[-1] if moved else b
            prog = clamp((k - (1 - out3((b - last) / 1.2)) if k > 0 else 0) / 10)
            to = clamp((b - (P.BURN[lev] - 5.2)) / 5.2)
            h_ = .10 + .52 * prog ** 1.4 + .40 * to ** 1.5
            if lev == 0:
                h_ += .42 * (1 - smooth((b - 330.5) / 3))  # first picture: the ring already glows
            pulse = math.exp(-((b - 1e-6) % 2) * 1.3)
            h_ *= .90 + .14 * pulse
            c_ = .16 * clamp((prog - .45) / .55) + 1.05 * to ** 1.25
            if lev == 0:
                c_ += .62 * (1 - smooth((b - 330) / 3))
        for i in range(8):
            for j in range(8):
                s = (i, 7 - j)
                g = P.sim.ring(s)
                if g >= lev:
                    solid[j, i] = 1
                    if lev < 3 and g == ringno:
                        q = DELAY[s]
                        hot[j, i] = min(1.0, h_ * (.92 + .16 * q[0]))
                        cr[j, i] = max(0.0, c_ * (.85 + .5 * q[0]))
        if n >= 0:
            m = P.GAME[n]
            if P.LAND[n] <= b < P.LAND[n] + 8:
                k = math.exp(-max(0, b - P.LAND[n] - 1.2) * .25)
                for s, a in ((m["a"], .55), (m["b"], 1.0)):
                    wash[7 - s[1], s[0]] = k * a * (P.sim.ring(s) >= lev)
                if m["check"] and P.sim.ring(m["king"]) >= lev:
                    red[7 - m["king"][1], m["king"][0]] = math.exp(-(b - P.LAND[n]) * .55)
        doom = clamp((b - 406) / 1.0) if 406 < b < 413 else 0
        if doom:
            red[2, 5] = max(red[2, 5], doom * (.45 + .55 * math.exp(-((b - 405) % 2) * 1.2)))
        # ---- what falls
        for lv, h in enumerate(P.BURN):
            d = (b - h) * P.BEAT
            if not 0 <= d < 1.9:
                continue
            burnt = {**P.GAME[10 * lv + 9]["burnt"]}
            vx, vy = W / 2, by + 4 * px
            jobs = []
            for i in range(8):
                for j in range(8):
                    s = (i, 7 - j)
                    if P.sim.ring(s) != lv:
                        continue
                    for q in range(SHARDS):
                        r = SH[j, i, q]
                        tt = d - DELAY[s][0] * .45 - .12 * r[0]
                        z = max(0, tt) ** 2 * (2.6 + 2.4 * r[1]) + max(0, tt) * .10
                        jobs.append((z, i, j, q, r, tt))
            for z, i, j, q, r, tt in sorted(jobs, key=lambda v: -v[0]):
                s_ = 1 / (1 + z)
                if s_ < .10:
                    continue
                c = cen[j, i, q]
                X, Y = bx + (i + c[0] / T) * px, by + (j + c[1] / T) * px
                X, Y = vx + (X - vx) * (s_ * .55 + .45) + (r[2] - .5) * px * .5 * max(0, tt), vy + (Y - vy) * (s_ * .55 + .45) + (r[3] - .5) * px * .5 * max(0, tt)
                fade = clamp(1.25 * s_) ** 1.6
                _shard(R, E, mips[0], crack, lab, q, i * T, j * T, c[0], c[1], X, Y, px / T * s_, (r[4] - .5) * 7 * max(0, tt), .5 * fade, 1.0 * fade * math.exp(-max(0, tt) * 1.2), T)
            for s, p in sorted(burnt.items(), key=lambda v: -v[0][1]):
                tt = d - DELAY[s][0] * .45 - .04
                z = max(0, tt) ** 2 * 3.0
                s_ = 1 / (1 + z)
                if s_ < .13:
                    continue
                X, Y = bx + (s[0] + .5) * px, by + (sy_(s) + .835) * px
                Yc = Y - .4 * px
                X, Yc = vx + (X - vx) * (s_ * .55 + .45), vy + (Yc - vy) * (s_ * .55 + .45)
                self.piece(p, X, Yc + .4 * px * s_, px, 1.0, DELAY[s][1] * 2.6 * max(0, tt) ** 1.3, shadow=0, glow=1.7 * math.exp(-max(0, tt)), dim=clamp(s_ * 1.2) ** 1.7, scale=s_, center=True)
        # ---- the board: a shadow of its rim into the pit is the pit's own darkness; then the planks
        lv = 1 if px < 150 else 0
        L = lev
        x0, y0, x1, y1 = bx + L * px, by + L * px, bx + (8 - L) * px, by + (8 - L) * px
        th = px * .10                                    # thickness of the board, seen because the light comes from above left
        cv2.rectangle(R, (int(x0 + 2), int(y0 + 4)), (int(x1 + th * .45), int(y1 + th)), (.016, .0075, .0045), -1)
        _board(R, E, mips[lv], 1 / 2 ** lv, crack, start, heat, solid, hot, cr, wash, red, px, bx, by, T, 1.0)
        # ---- rebuild: the lost squares and all pieces come back
        items = []
        if back:
            u0 = (b - P.REBUILD) / (P.B1 - .55 - P.REBUILD)
            tiles = np.zeros((8, 8), np.float32)
            for i in range(8):
                for j in range(8):
                    g = P.sim.ring((i, 7 - j))
                    if g == 3:
                        continue
                    k = clamp((u0 - (2 - g) * .22 - DELAY[i, 7 - j][0] * .25) / .36)
                    if k <= 0:
                        continue
                    if k >= 1:
                        tiles[j, i] = 1
                        continue
                    s_ = 1 / (1 + 3.5 * (1 - k) ** 2)
                    X, Y = bx + (i + .5) * px, by + (j + .5) * px
                    for q in range(SHARDS):
                        c, r = cen[j, i, q], SH[j, i, q]
                        ro = (r[4] - .5) * 4 * (1 - k) ** 1.5
                        xx, yy = bx + (i + c[0] / T) * px, by + (j + c[1] / T) * px
                        xx, yy = W / 2 + (xx - W / 2) * (s_ * .6 + .4), by + 4 * px + (yy - by - 4 * px) * (s_ * .6 + .4)
                        _shard(R, E, mips[0], crack, lab, q, i * T, j * T, c[0], c[1], xx, yy, px / T * s_, ro, k ** 1.5, (1 - k) * 1.0 + .1, T)
            z = np.zeros((8, 8), np.float32)
            ring0 = tiles * np.array([[P.sim.ring((i, j)) == 0 for i in range(8)] for j in range(8)], np.float32) * smooth(u0)
            _board(R, E, mips[lv], 1 / 2 ** lv, crack, start, heat, tiles, .54 * ring0, .60 * ring0 * np.array([[.85 + .5 * DELAY[i, 7 - j][0] for i in range(8)] for j in range(8)], np.float32), z, z, px, bx, by, T, 1.0)
            for s, p in P.GAME[0]["before"].items():
                k = clamp((u0 - .60 - .45 * DELAY[s][0]) / .20)
                if k > 0:
                    items.append((sy_(s), p, bx + (s[0] + .5) * px, by + (sy_(s) + .835) * px, dict(lift=.8 * (1 - out3(k)), alpha=out3(k * 1.4), glow=1 - k)))
            fade = 1 - smooth((u0 - .28) / .3)
            for s, p in st.items():
                items.append((sy_(s), p, bx + (s[0] + .5) * px, by + (sy_(s) + .835) * px, dict(alpha=fade)))
        else:
            mv = next((k for k, l in enumerate(P.LAND) if l - TR < b < l), None)
            for s, p in st.items():
                x, y = bx + (s[0] + .5) * px, by + (sy_(s) + .835) * px
                kw = dict(glow=1.5 * hot[7 - s[1], s[0]] ** 1.5 + .9 * red[7 - s[1], s[0]])
                if mv is not None and P.GAME[mv]["a"] == s:
                    m = P.GAME[mv]
                    u = io((b - P.LAND[mv] + TR) / TR, 2.7)
                    q = m["b"]
                    x2, y2 = bx + (q[0] + .5) * px, by + (sy_(q) + .835) * px
                    x, y = x + (x2 - x) * u, y + (y2 - y) * u
                    kw = dict(lift=.55 * math.sin(math.pi * u) ** .8 + (.35 * math.sin(math.pi * u) if p in "Nn" else 0), glow=0)
                    items.append((y / px - by / px + .3, p, x, y, kw))
                    continue
                if n >= 0 and P.GAME[n]["b"] == s:       # just landed
                    kw["scale"] = 1 + .05 * math.exp(-(b - P.LAND[n]) * 3.2)
                if lev < 3 and P.BURN[lev] - 3 < b < P.BURN[lev] and P.sim.ring(s) == lev:       # trembles on the hot ring
                    k = 1 - (P.BURN[lev] - b) / 3
                    x += k * 2.6 * math.sin(f * 2.4 + s[0] * 2.1 + s[1])
                    kw["rot"] = .035 * k * math.sin(f * 1.9 + s[0] + 3 * s[1])
                items.append((sy_(s) + .835, p, x, y, kw))
            if n >= 0 and P.GAME[n]["cap"]:              # the taken piece is knocked down into ash
                m, d = P.GAME[n], b - P.LAND[n]
                if d < 1.6 and P.sim.ring(m["cap"]) >= lev:
                    s, k = m["cap"], d / 1.6
                    w = -1 if m["a"][0] > s[0] else 1
                    x, y = bx + (s[0] + .5) * px, by + (sy_(s) + .835) * px
                    items.append((99, m["taken"], x + w * px * (.35 + 1.0 * out3(k)), y - px * (.15 + .35 * math.sin(math.pi * k)),
                                  dict(rot=w * 1.7 * out3(k), alpha=1 - smooth((k - .25) / .75), shadow=0, glow=1.5 * k, scale=1 - .35 * k, center=True)))
        for _, p, x, y, kw in sorted(items, key=lambda v: v[0]):
            self.piece(p, x, y, px, **kw)
        self.sparks(b, t, px, bx, by)
        self.words(b, lev, done)
        # ---- finish
        S = cv2.resize(E, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        BL = .26 * cv2.GaussianBlur(S, (0, 0), 4) + .30 * cv2.GaussianBlur(S, (0, 0), 16) + .22 * cv2.GaussianBlur(S, (0, 0), 44)
        ex = 1.0
        for h in P.BURN:
            if 0 <= b - h < 2:
                ex += .55 * math.exp(-(b - h) * 5)
        r = np.random.default_rng(f)
        _finish(R, BL.astype(np.float32), self.gr, int(r.integers(0, 700)), int(r.integers(0, 700)), self.lut, ex, self.out)
        return self.out

    def sparks(self, b, t, px, bx, by):
        R, E = self.R, self.E
        for q in FLOAT:                                  # always a few embers rising
            T_ = 3.5 + 3 * q[0]
            k = (t / T_ + q[1]) % 1
            x = q[2] * W + 40 * math.sin(6 * q[3] + t * (.8 + q[4])) * (.4 + k)
            y = H * 1.03 - k * H * 1.1
            _spark(R, E, x, y, 0, -3.0, 1.3 + 1.7 * q[5], (.35 + .8 * q[4]) * math.sin(math.pi * k) * (.7 + .3 * math.sin(t * 9 + 30 * q[3])))
        for lv, h in enumerate(P.BURN):
            d = (b - h) * P.BEAT
            if not 0 <= d < 2.2:
                continue
            v0 = P.VIEW[lv]
            half = (4 - lv) * v0[0]
            for q in SPARKS[lv]:
                life = .5 + 1.5 * q[0]
                if d > life:
                    continue
                side, u = int(q[1] * 4), q[2] * 2 - 1
                o = half - v0[0] * q[3]
                x, y = [(u * half, -o), (u * half, o), (-o, u * half), (o, u * half)][side]
                a = math.atan2(y, x) + (q[4] - .5) * 1.8
                sp = 260 + 1150 * q[5] ** 2
                dr = (1 - math.exp(-2.2 * d)) / 2.2
                X, Y = v0[1] + x + math.cos(a) * sp * dr, v0[2] + y + math.sin(a) * sp * dr - 60 * d + 130 * d * d * q[6]
                vv = sp * math.exp(-2.2 * d) / FPS
                _spark(R, E, X, Y, math.cos(a) * vv, math.sin(a) * vv, 1.2 + 2.6 * q[7] ** 2, 2.4 * (1 - d / life) ** 1.2)
        for n, (m, l) in enumerate(zip(P.GAME, P.LAND)):  # a few sparks at a capture
            d = (b - l) * P.BEAT
            if not m["cap"] or not 0 <= d < .6:
                continue
            X0, Y0 = bx + (m["b"][0] + .5) * px, by + (sy_(m["b"]) + .6) * px
            r = np.random.default_rng(n)
            for _ in range(46):
                a, sp, life = r.uniform(0, 6.28), r.uniform(150, 1000), r.uniform(.2, .6)
                rad = r.uniform(1.1, 2.6)
                if d < life:
                    dr = (1 - math.exp(-4 * d)) / 4
                    vv = sp * math.exp(-4 * d) / FPS
                    _spark(R, E, X0 + math.cos(a) * sp * dr, Y0 + math.sin(a) * sp * dr, math.cos(a) * vv, math.sin(a) * vv, rad, 1.9 * (1 - d / life))

    def words(self, b, lev, done):
        R, E = self.R, self.E
        for a, z, lines in P.WORDS:
            if not a - .01 <= b < z + .35:
                continue
            u = 1.0 if a < P.B0 else out5((b - a) / 1.0)
            o = 1 - smooth((b - z) / .35)
            for s, x, y, size, col in lines:
                say(R, E, s, x - 34 * (1 - u), y, size, col, u * o)
        a, z, s = P.SIGN
        if a <= b < z:
            say(R, E, s, W / 2 - word(s, 50)[4] / 2, 1770, 50, "w", .8 * smooth((b - a) / .8) * (1 - smooth((b - z + .6) / .6)), em=.03)
        # the countdown
        if lev < 3:
            left = 5 - (done - 10 * lev) // 2
            hit = P.BURN[lev - 1] + 3.0 if lev else 0
            chg = P.LAND[10 * lev + 2 * (5 - left) - 1] if left < 5 else -99
            al = smooth((b - hit) / .8) if lev else 1.0
            pop = math.exp(-max(0, b - chg) * 2.2) if left < 5 else 0
            y = 566
            if left > 0:
                w = say(R, E, "shrinks in", 56, y, 92, "w", al * .92)
                say(R, E, str(left), 56 + w + 22, y + 4 + 10 * pop, 124, "e", al, 1 + .45 * pop)
            else:
                k = .75 + .25 * math.exp(-((b - 1) % 2) * 1.5)
                say(R, E, "shrinks now", 56, y, 104, "e", al * k, 1 + .25 * pop)
        elif 414.4 <= b < 420.2:
            say(R, E, "white wins", 56, 566, 92, "w", smooth((b - 414.4) / .6) * (1 - smooth((b - 419.4) / .7)))


def encoder(path, crf=19):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                             "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-threads", "2", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?")
    ap.add_argument("--stills")
    ap.add_argument("--range")
    ap.add_argument("--out", default="part.mp4")
    a = ap.parse_args()
    if a.stills:
        p = Painter()
        (P.BUILD / "stills").mkdir(exist_ok=True)
        for b in a.stills.split(","):
            f = min(P.NF - 1, max(0, round(P.t_of(float(b)) * FPS)))
            Image.fromarray(p.frame(f)).save(P.BUILD / f"stills/{float(b):.1f}.jpg", quality=92)
            print(b, f, flush=True)
    elif a.range:
        f0, f1 = (int(v) for v in a.range.split(","))
        p, e = Painter(), encoder(P.BUILD / a.out)
        for f in range(f0, f1):
            e.stdin.write(p.frame(f).tobytes())
            if f % 50 == 0:
                print(f, flush=True)
        e.stdin.close()
        assert e.wait() == 0
    elif a.what == "full":
        textures()
        m = P.NF * 9 // 20
        js = [subprocess.Popen([sys.executable, __file__, "--range", r, "--out", o]) for r, o in ((f"0,{m}", "p0.mp4"), (f"{m},{P.NF}", "p1.mp4"))]
        assert all(j.wait() == 0 for j in js)
        (P.BUILD / "list.txt").write_text("file 'p0.mp4'\nfile 'p1.mp4'\n")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(P.BUILD / "list.txt"), "-c", "copy", "-movflags", "+faststart", str(P.BUILD / "film.mp4")], check=True)


if __name__ == "__main__":
    main()
