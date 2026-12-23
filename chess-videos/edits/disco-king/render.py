"""Disco King renderer: the board is the lit dance floor of a 1970s club, the white king is the dancer.

  render.py --frames 0,5.2,12.8        full-size stills into build/edits/disco-king/
  render.py --draft                    360x640 draft (1 worker) with the song into edits/out/disco-king_draft.mp4 (git-ignored)
  render.py                            full render: song version, _silent, _sfx
Everything on screen is drawn here or in pieces.py; the lettering is set in Shrikhand and Righteous (SIL OFL)."""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "build/edits/disco-king/numba"))
sys.path[:0] = [str(HERE), str(ROOT)]

import chess
import cv2
import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import timeline as TLN
from pieces import BASE, PPU, Set
from timeline import BEAT, DROP, FPS, KING, PLIES, b

W, H = 1080, 1920
BUILD = ROOT / "build/edits/disco-king"
FONT_D = str(HERE / "fonts/shrikhand-latin-400-normal.woff")
FONT_S = str(HERE / "fonts/righteous-latin-400-normal.woff")
F32 = np.float32


# ---------------------------------------------------------------- helpers
def clamp(x, a=0.0, c=1.0):
    return a if x < a else c if x > c else x


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ramp(t, a, c):
    return smooth((t - a) / (c - a))


def lerp(a, c, u):
    return a + (c - a) * u


def beat_pos(t):
    return (t - DROP) / BEAT


def kick(t, k=5.0):
    """1 on every beat, falling off; 0 before the drums"""
    n = beat_pos(t)
    return math.exp(-k * (n - math.floor(n))) if n >= -1e-6 else 0.0


def sq_xy(s):
    return chess.square_file(s) - 3.5, chess.square_rank(s) - 3.5


# ---------------------------------------------------------------- light programme
def house(t):
    """how far the club lights are up"""
    if t < DROP - .001:
        return 0.0
    v = 1.0
    for a, c in ((b(14.2), b(16)), (b(30.2), b(32))):       # breath before the two big moves
        if a <= t < c - .001:
            v = 1 - .52 * ramp(t, a, a + .35)
    v *= 1 - .50 * ramp(t, b(51.2), b(52.3))
    v *= 1 - ramp(t, b(57.6), b(60.2))
    return v


PAL = [  # light a, light b, dark a, dark b, beam colours
    ((1.0, .50, .08), (1.0, .70, .14), (.30, .02, .22), (.20, .02, .30)),
    ((1.0, .36, .62), (1.0, .52, .38), (.05, .05, .34), (.13, .03, .33)),
    ((.16, .80, .95), (.22, .90, .64), (.25, .02, .36), (.34, .02, .24)),
    ((1.0, .80, .16), (.66, .88, .24), (.02, .13, .25), (.03, .08, .31)),
    ((1.0, .82, .42), (1.0, .42, .30), (.36, .02, .10), (.24, .02, .24)),
    ((.20, .82, .95), (1.0, .40, .70), (.07, .04, .34), (.20, .02, .32)),
]


def hsv(h, s, v):
    h = (h % 1) * 6
    c = np.clip(np.array([abs(h - 3) - 1, 2 - abs(h - 2), 2 - abs(h - 4)]), 0, 1)
    return v * (1 - s + s * c)


def section(t):
    n = beat_pos(t)
    return -1 if n < -1e-6 else min(int((n + 1e-6) // 8), 7)


def rim_colours(t):
    s = section(t)
    if s < 0:
        return np.array([.30, .42, 1.0]), np.array([.55, .30, .95])
    if s >= 6:
        n = beat_pos(t)
        u = ramp(t, b(57.6), b(60.2))
        return lerp(hsv(n / 16, .75, 1), np.array([.30, .42, 1.0]), u), lerp(hsv(n / 16 + .45, .75, 1), np.array([.55, .30, .95]), u)
    return [(np.array([1., .15, .55]), np.array([.15, .75, 1.])), (np.array([.2, .7, 1.]), np.array([1., .55, .1])),
            (np.array([1., .2, .5]), np.array([1., .7, .15])), (np.array([1., .2, .55]), np.array([.2, .75, 1.])),
            (np.array([.2, .8, 1.]), np.array([1., .3, .7])), (np.array([1., .65, .15]), np.array([.3, .9, 1.]))][s]


def checked(t):
    """(time of the check, ply) while the white king stands in check, else None"""
    for i, p in enumerate(PLIES):
        if p.on_white and p.t <= t:
            end = PLIES[i + 1].t if i + 1 < len(PLIES) else b(49)
            if t < end:
                return p
    return None


def survived(t):
    n = 0
    for i, p in enumerate(PLIES):
        if p.on_white and (PLIES[i + 1].t if i + 1 < len(PLIES) else b(49)) <= t:
            n += 1
    return n


FF, RR = np.meshgrid(np.arange(8), np.arange(8))          # [rank, file]
LIGHT = (FF + RR) % 2 == 1


def tile_colours(t, kx, ky):
    s, n = section(t), beat_pos(t)
    out = np.zeros((8, 8, 3), F32)
    hs = house(t)
    if s < 6:
        a, c, d, e = [np.array(x, F32) for x in PAL[max(s, 0)]]
        k = int(math.floor(n + 1e-6)) if s >= 0 else 0
        pat = [((FF - RR) // 2 + k) % 2, (RR // 2 + k) % 2, ((FF + RR) // 2 + k) % 2, (np.maximum(abs(FF - 3.5), abs(RR - 3.5)).astype(int) + k) % 2,
               (FF // 2 + k) % 2, ((FF // 2 + RR // 2) + k) % 2][max(s, 0)][..., None]
        li, dk = np.where(pat, a, c), np.where(pat, d, e)
    else:
        h = FF * .055 + RR * .055 + n / 16
        li = np.stack([hsv(x, .62, 1) for x in h.ravel()]).reshape(8, 8, 3)
        dk = np.stack([np.array([.10, .03, .30]) * .8 + hsv(x, .8, .05) for x in h.ravel()]).reshape(8, 8, 3)
    pulse = .80 + .28 * kick(t, 3.2)
    lit = np.where(LIGHT[..., None], li * .74, dk * .78) * pulse
    night = np.where(LIGHT[..., None], np.array([.165, .185, .36]), np.array([.034, .036, .105]))
    if s < 0:
        out[:] = night
    else:
        out[:] = night * (1 - hs) + lit * hs
        fl = math.exp(-(t - DROP) * 5.5)
        out += np.where(LIGHT[..., None], .85, .25) * fl * np.array([1, .85, .6])     # the lights come on
    # a check: red wave running out from the king
    for p in PLIES:
        if p.on_white and 0 <= t - p.t < 1.0:
            u = t - p.t
            wx, wy = king_xy(p.t)
            dd = np.hypot(FF - 3.5 - wx, RR - 3.5 - wy)
            ring = np.exp(-((dd - u * 9.5) / .85) ** 2) * math.exp(-u * 3.6) * (.8 if s < 6 else .5)
            out[:] = out * (1 - .75 * ring[..., None]) + ring[..., None] * np.where(LIGHT[..., None], 1.0, .55) * np.array([1.0, .10, .10])
    return out.astype(F32)


# ---------------------------------------------------------------- camera
E0, D0, FOC = math.radians(65), 24.0, 2674.0
CE, SE = math.cos(E0), math.sin(E0)
CAM = [  # t, target x, target y, zoom, screen y of the target
    (0.0, .5, -3.30, 3.75, 1240), (1.25, .5, -3.30, 3.95, 1245), (2.05, 0, 0, .96, 985), (DROP - .12, 0, -.1, 1.0, 975),
    (DROP + .02, 0, 0, .93, 985), (b(2), 0, 0, .96, 985), (b(14), -.12, .1, .98, 982), (b(15.7), -.15, .1, 1.01, 982),
    (b(16.1), -.1, 0, .96, 985), (b(24), -.12, .1, .98, 982), (b(30), -.12, .2, .98, 980), (b(31.7), -.15, .3, 1.02, 975),
    (b(32.1), -.1, .1, .96, 985), (b(40), -.12, .2, .98, 978), (b(48), -.15, .3, .99, 972), (b(50.1), -.15, .3, 1.0, 972),
    (b(51.4), 0, 0, .84, 900), (b(58.4), 0, 0, .84, 900), (b(60.3), 0, 0, .88, 930), (b(63.0), .5, -3.30, 3.65, 1240), (b(64), .5, -3.30, 3.75, 1240)]


class Cam:
    def __init__(self, t):
        for i in range(len(CAM) - 1):
            if t < CAM[i + 1][0] or i == len(CAM) - 2:
                a, c = CAM[i], CAM[i + 1]
                u = smooth((t - a[0]) / (c[0] - a[0]))
                self.tx, self.ty = lerp(a[1], c[1], u), lerp(a[2], c[2], u)
                self.zoom = math.exp(lerp(math.log(a[3]), math.log(c[3]), u))
                self.cy = lerp(a[4], c[4], u)
                break
        g = ramp(t, DROP, DROP + .3) * (1 - ramp(t, b(57), b(59)))
        n = beat_pos(t)
        self.yaw = g * math.radians(2.0) * math.sin(n * math.pi / 8)
        self.zoom *= 1 + g * .008 * kick(t, 6)
        for q in (DROP, b(16), b(32)):
            if 0 <= t - q < .6:
                self.zoom *= 1 + .035 * math.exp(-(t - q) * 9) * math.cos((t - q) * 30)
        self.cw, self.sw = math.cos(self.yaw), math.sin(self.yaw)

    def pt(self, x, y, z=0.0):
        x, y = x * self.cw - y * self.sw, x * self.sw + y * self.cw
        x, y = x - self.tx, y - self.ty
        d = D0 + y * CE - z * SE
        s = FOC * self.zoom / d
        return W / 2 + x * s, self.cy - (y * SE + z * CE) * s, s


# ---------------------------------------------------------------- compiled kernels
@njit(cache=True)
def blit(dst, src, m00, m01, m02, m10, m11, m12, x0, x1, y0, y1, amb, c1, c2, c3, cs, op, fade_y, fade_k):
    """draw one relit piece. (m) maps screen to sprite; src = front rgb, rim L, rim R, floor, sparkle, alpha"""
    h, w = src.shape[:2]
    for y in range(max(0, y0), min(dst.shape[0], y1)):
        o = op
        if fade_k > 0:
            o = op * max(0.0, 1 - abs(y - fade_y) * fade_k)
            if o <= 0:
                continue
        for x in range(max(0, x0), min(dst.shape[1], x1)):
            u = m00 * x + m01 * y + m02
            v = m10 * x + m11 * y + m12
            if u < 0 or v < 0 or u >= w - 1.001 or v >= h - 1.001:
                continue
            i, j = int(u), int(v)
            fx, fy = u - i, v - j
            a, bb, c, d = (1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy
            p, q, r, s = src[j, i], src[j, i + 1], src[j + 1, i], src[j + 1, i + 1]
            al = (a * p[7] + bb * q[7] + c * r[7] + d * s[7]) * o
            if al < .002:
                continue
            e3 = (a * p[3] + bb * q[3] + c * r[3] + d * s[3]) * o
            e4 = (a * p[4] + bb * q[4] + c * r[4] + d * s[4]) * o
            e5 = (a * p[5] + bb * q[5] + c * r[5] + d * s[5]) * o
            e6 = (a * p[6] + bb * q[6] + c * r[6] + d * s[6]) * o
            for k in range(3):
                f = (a * p[k] + bb * q[k] + c * r[k] + d * s[k]) * o
                dst[y, x, k] = dst[y, x, k] * (1 - al) + f * amb[k] + e3 * c1[k] + e4 * c2[k] + e5 * c3[k] + e6 * cs[k]


@njit(cache=True)
def splat(m, x, y, rx, ry, amp, col, mode):
    """soft disc on a float map. mode 0 adds colour, 1 multiplies by (1 - amp * g), 2 adds a flat-topped disc"""
    h, w, c = m.shape
    kx = 2.6 if mode < 2 else 1.35
    for j in range(max(0, int(y - ry * kx)), min(h, int(y + ry * kx) + 2)):
        for i in range(max(0, int(x - rx * kx)), min(w, int(x + rx * kx) + 2)):
            q = ((i - x) / rx) ** 2 + ((j - y) / ry) ** 2
            if mode == 2:
                g = 1 / (1 + math.exp((q - 1) * 7))
            else:
                g = math.exp(-q)
            if mode == 1:
                for k in range(c):
                    m[j, i, k] *= 1 - amp * g
            else:
                for k in range(c):
                    m[j, i, k] += amp * g * col[k]


@njit(cache=True)
def tube(m, x0, y0, x1, y1, hw, col, op):
    """anti-aliased line with round ends, half width hw"""
    h, w = m.shape[:2]
    dx, dy = x1 - x0, y1 - y0
    L2 = dx * dx + dy * dy + 1e-9
    for j in range(max(0, int(min(y0, y1) - hw - 2)), min(h, int(max(y0, y1) + hw + 3))):
        for i in range(max(0, int(min(x0, x1) - hw - 2)), min(w, int(max(x0, x1) + hw + 3))):
            u = min(1.0, max(0.0, ((i - x0) * dx + (j - y0) * dy) / L2))
            d = math.sqrt((i - x0 - u * dx) ** 2 + (j - y0 - u * dy) ** 2)
            a = min(1.0, max(0.0, hw + .5 - d)) * op
            if a > 0:
                for k in range(3):
                    m[j, i, k] = m[j, i, k] * (1 - a) + col[k] * a


@njit(cache=True)
def chip(m, cx, cy, ax, ay, bx, by, col):
    """anti-aliased little mirror: parallelogram with half axes a and b"""
    h, w = m.shape[:2]
    det = ax * by - ay * bx
    if abs(det) < .35:
        return
    la, lb = math.sqrt(ax * ax + ay * ay), math.sqrt(bx * bx + by * by)
    ex, ey = abs(ax) + abs(bx) + 1, abs(ay) + abs(by) + 1
    for j in range(max(0, int(cy - ey)), min(h, int(cy + ey) + 2)):
        for i in range(max(0, int(cx - ex)), min(w, int(cx + ex) + 2)):
            u = ((i - cx) * by - (j - cy) * bx) / det
            v = ((j - cy) * ax - (i - cx) * ay) / det
            a = min(1.0, max(0.0, (1 - abs(u)) * la + .5)) * min(1.0, max(0.0, (1 - abs(v)) * lb + .5))
            if a > 0:
                for k in range(3):
                    m[j, i, k] = m[j, i, k] * (1 - a) + col[k] * a


@njit(cache=True)
def cones(out, ox, oy, tx, ty, w0, w1, amp, cols, haze, hx):
    """light beams on a small map: origin -> target, width grows from w0 to w1, haze drifts through them"""
    h, w = out.shape[:2]
    for n in range(len(ox)):
        dx, dy = tx[n] - ox[n], ty[n] - oy[n]
        L2 = dx * dx + dy * dy
        L = math.sqrt(L2)
        for j in range(h):
            for i in range(w):
                s = ((i - ox[n]) * dx + (j - oy[n]) * dy) / L2
                if s <= 0 or s > 1.06:
                    continue
                d = abs((i - ox[n]) * dy - (j - oy[n]) * dx) / L
                ww = w0[n] + (w1[n] - w0[n]) * s
                q = d / ww
                if q > 1.6:
                    continue
                g = math.exp(-q * q * q * q * 1.2) * (1 - .62 * s) * min(1.0, (1.06 - s) * 6)
                g *= amp[n] * (.62 + .75 * haze[(j) % haze.shape[0], (i + hx) % haze.shape[1]])
                for k in range(3):
                    out[j, i, k] += g * cols[n, k]


@njit(cache=True)
def floor_mix(dst, y0, L, D, T, gloss):
    """L light, D (gain, chrome, inside), T (footstep core, footstep glow)"""
    gold = (1.0, .78, .30)
    for y in range(L.shape[0]):
        for x in range(L.shape[1]):
            a = D[y, x, 2] / 255
            if a <= 0:
                continue
            g, c = D[y, x, 0] / 128, D[y, x, 1] / 255
            tc, tg = T[y, x, 0], T[y, x, 1]
            for k in range(3):
                l = L[y, x, k]
                v = l * g + c * (.10 + .55 * l)
                v = v * (1 - .55 * min(1.0, tg * 1.5))        # the floor darkens round a footstep, so it reads on every colour
                v = v * (1 - tc) + tc * (1.25, 1.12, .78)[k] + tg * gold[k] * .55
                dst[y0 + y, x, k] = dst[y0 + y, x, k] * (1 - a) + v * a


@njit(cache=True)
def ball_px(out, al, R, rot, lights, lcol, amb, seed):
    """mirror ball: every facet is a small flat mirror"""
    n = out.shape[0]
    c = n / 2
    rows = 17
    for j in range(n):
        for i in range(n):
            x, y = (i + .5 - c) / R, (c - j - .5) / R
            q = x * x + y * y
            if q >= 1.02:
                continue
            z = math.sqrt(max(0.0, 1 - q))
            la = math.asin(max(-1.0, min(1.0, y)))
            r = int((la / math.pi + .5) * rows)
            r = min(max(r, 0), rows - 1)
            lc = ((r + .5) / rows - .5) * math.pi
            m = max(4, int(rows * 2 * math.cos(lc)))
            lo = math.atan2(x, z) + rot
            f = lo / (2 * math.pi) * m
            k = math.floor(f)
            # facet seams
            ex = min(f - k, 1 - (f - k)) * (2 * math.pi / m) * math.cos(lc)
            ey = abs(la - lc)
            seam = min(ex, math.pi / rows / 2 - ey) * 12
            seam = max(.22, min(1.0, seam * 2.2))
            lo2 = (k + .5) / m * 2 * math.pi - rot
            hs = math.sin(r * 127.1 + (k % m) * 311.7 + seed) * 43758.5453
            hs = hs - math.floor(hs)
            jit = (hs - .5) * .16
            nx, ny, nz = math.cos(lc + jit) * math.sin(lo2 + jit), math.sin(lc + jit), math.cos(lc + jit) * math.cos(lo2 + jit)
            rx, ry, rz = 2 * nz * nx, 2 * nz * ny, 2 * nz * nz - 1
            v0 = v1 = v2 = 0.0
            for e in range(len(lights)):
                d = rx * lights[e, 0] + ry * lights[e, 1] + rz * lights[e, 2]
                if d > 0:
                    g = d ** 26 * 2.6 + d ** 4 * .22
                    v0 += g * lcol[e, 0]; v1 += g * lcol[e, 1]; v2 += g * lcol[e, 2]
            base = amb * (.10 + .30 * hs + .22 * max(0.0, ny))
            sh = .35 + .65 * z
            a = min(1.0, max(0.0, (1.0 - math.sqrt(q)) * R))
            al[j, i] = a
            out[j, i, 0] = (v0 + base) * seam * sh
            out[j, i, 1] = (v1 + base) * seam * sh
            out[j, i, 2] = (v2 + base * 1.15) * seam * sh


@njit(cache=True)
def finish(img, bloom, grain, vig, flash):
    h, w = img.shape[:2]
    out = np.empty((h, w, 3), np.uint8)
    gh, gw = grain.shape
    for y in range(h):
        for x in range(w):
            g = grain[y % gh, x % gw]
            v0 = vig[y, x]
            lum = 0.0
            for k in range(3):
                v = (img[y, x, k] + bloom[y, x, k] + flash) * v0
                v = v / (1 + max(0.0, v - .72) * .62) if v > .72 else v      # soft shoulder
                v = v + .012 * (1.3, .75, 1.35)[k]                            # lifted, warm blacks: 70s print
                v = v + g * (.016 + .016 * min(1.0, v))
                out[y, x, k] = 0 if v <= 0 else 255 if v >= 1 else int(v * 255 + .5)
    return out


# ---------------------------------------------------------------- static art
TPT, TX = 200, 5.2          # detail texture: pixels per tile, half size in tiles
LPT = 40                    # light map


def edge_noise(shape, sig, seed):
    n = np.random.default_rng(seed).standard_normal(shape).astype(F32)
    n = cv2.GaussianBlur(n, (0, 0), sig[0], sigmaY=sig[1], borderType=cv2.BORDER_REFLECT)
    return (n - n.min()) / (n.max() - n.min())


def make_detail():
    n = int(2 * TX * TPT)
    gain = np.zeros((n, n), F32); chrome = np.zeros((n, n), F32); ins = np.zeros((n, n), F32)
    o = int((TX - 4) * TPT)
    u = (np.arange(TPT) + .5) / TPT
    x, y = np.meshgrid(u, u)
    e = np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y))
    # rounded acrylic pane over a lamp: bright middle, bevel, dimples
    pane = np.clip((e - .028) / .012, 0, 1)
    dim = .5 + .5 * np.cos(x * 2 * math.pi * 11) * np.cos(y * 2 * math.pi * 11)
    r2 = ((x - .5) ** 2 + (y - .5) ** 2) * 4
    g = pane * (.80 + .30 * np.exp(-r2 * 1.5) + .07 * dim) + (1 - pane) * .10
    bev = np.exp(-((e - .052) / .010) ** 2)
    g += bev * np.where((x + y) < 1, .26, -.18)
    c = np.exp(-((e - .012) / .009) ** 2) * .32
    gain[o:o + 8 * TPT, o:o + 8 * TPT] = np.tile(g, (8, 8)); chrome[o:o + 8 * TPT, o:o + 8 * TPT] = np.tile(c, (8, 8))
    ins[o:o + 8 * TPT, o:o + 8 * TPT] = 1
    # frame of the stage: brushed metal with a rounded edge
    yy, xx = np.mgrid[0:n, 0:n].astype(F32)
    X, Y = (xx + .5) / TPT - TX, TX - (yy + .5) / TPT
    m = np.maximum(abs(X), abs(Y))
    fr = (m > 4) & (m < 4.46)
    prof = np.clip((m - 4) / .46, 0, 1)
    br = edge_noise((n, n), (18, .6), 3)
    chrome = np.where(fr, .22 + .26 * np.exp(-((prof - .16) / .07) ** 2) + .16 * np.exp(-((prof - .9) / .06) ** 2) + .08 * (br - .5), chrome)
    gain = np.where(fr, .10, gain)
    ins = np.where(fr, 1, ins)
    im = Image.fromarray((np.clip(chrome, 0, 1) * 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT_S, 58)
    for i in range(8):
        d.text(((TX - 3.5 + i) * TPT, (TX + 4.215) * TPT), "abcdefgh"[i], font=f, fill=235, anchor="mm")
        d.text(((TX - 4.215) * TPT, (TX + 3.5 - i) * TPT), str(i + 1), font=f, fill=235, anchor="mm")
    return np.dstack([np.clip(gain * 128, 0, 255), np.asarray(im, F32), ins * 255]).astype(np.uint8)


ARC_C, ARC_R = (540, 660), (352, 394, 436, 478, 520)
ARC_COL = [(1, .82, .20), (1, .48, .08), (1, .18, .34), (.86, .16, .82), (.30, .42, 1)]


def make_bg():
    """half-size layers of the club behind the floor: curtain, five neon arches, reflections of them in the club floor"""
    h, w = H // 2, W // 2
    yy, xx = np.mgrid[0:h, 0:w].astype(F32) * 2
    folds = .5 + .5 * np.sin(xx / 21 + 3 * edge_noise((h, w), (30, 200), 5))
    tins = edge_noise((h, w), (.7, 26), 7)
    cur = (.25 + .5 * folds) * (.35 + 1.5 * np.clip(tins - .42, 0, 1) * 2)
    cur *= np.clip((980 - yy) / 700, 0, 1) ** .8
    arcs = []
    for r in ARC_R:
        d = abs(np.hypot(xx - ARC_C[0], yy - ARC_C[1]) - r)
        d = np.where(yy > ARC_C[1], abs(abs(xx - ARC_C[0]) - r), d)
        a = 1.15 * np.exp(-(d / 7.0) ** 2) + .30 * np.exp(-(d / 26) ** 1.3)
        a = a * np.clip((1010 - yy) / 170, 0, 1)
        d2 = abs(abs(xx - ARC_C[0]) - r * (.98 + (yy - 1000) * .00022))
        rf = .62 * np.exp(-(d2 / 24) ** 2) * np.clip((yy - 1000) / 160, 0, 1) * np.exp(-np.clip(yy - 1420, 0, 999) / 240)
        arcs.append(a + rf * (.55 + .9 * edge_noise((h, w), (30, 1.6), 11)))
    return cur.astype(F32), np.stack(arcs, -1).astype(F32)


def text_sprite(lines, size, small=False):
    """fat 70s lettering: cream face, dark keyline, four stripes of colour stacked behind it"""
    f = ImageFont.truetype(FONT_D, size)
    st = max(3, size // 17)
    lh = int(size * 1.0)
    ws = [f.getlength(x) for x in lines]
    pw, ph = int(max(ws)) + size * 2, lh * len(lines) + size * 2
    im = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))

    def put(fill, dx, dy, sw, stroke):
        d = ImageDraw.Draw(im)
        for i, x in enumerate(lines):
            d.text((pw / 2 + dx, size + lh * (i + .5) + dy), x, font=f, fill=fill, anchor="mm", stroke_width=sw, stroke_fill=stroke)
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
    base = im
    im = sh
    put((8, 2, 16, 235), 0, st * 3, st * 2, (8, 2, 16, 235))
    sh = sh.filter(ImageFilter.GaussianBlur(size * .13))
    im = base
    im.alpha_composite(sh); im.alpha_composite(sh)
    dark = (26, 6, 34, 255)
    n = 4 * st + st
    for k in range(n, 0, -1):
        put(dark, 0, k, st + 2, dark)
    cols = [(126, 40, 190), (226, 38, 110), (244, 96, 30), (252, 176, 44)]
    for i, c in enumerate(cols):
        for k in range((4 - i) * st, (3 - i) * st, -1):
            put(c + (255,), 0, k, st - 1, c + (255,))
    put(dark, 0, 0, st, dark)
    put((255, 244, 214, 255), 0, 0, 0, None)
    a = np.asarray(im, F32) / 255
    bb = im.getbbox()
    a = a[bb[1]:bb[3], bb[0]:bb[2]].copy()
    a[..., :3] *= a[..., 3:4] * 1.28
    return a


def draw_sprite(img, a, cx, cy, sc, op, ang=0.0):
    if op <= 0:
        return
    h, w = a.shape[:2]
    c, s = math.cos(ang) * sc, math.sin(ang) * sc
    hw, hh = (abs(c) * w + abs(s) * h) / 2 + 2, (abs(s) * w + abs(c) * h) / 2 + 2
    x0, x1, y0, y1 = max(0, int(cx - hw)), min(W, int(cx + hw)), max(0, int(cy - hh)), min(H, int(cy + hh))
    if x1 <= x0 or y1 <= y0:
        return
    M = np.array([[c, -s, cx - x0 - (c * w - s * h) / 2], [s, c, cy - y0 - (s * w + c * h) / 2]])
    p = cv2.warpAffine(a, M, (x1 - x0, y1 - y0), flags=cv2.INTER_AREA if sc < .7 else cv2.INTER_LINEAR)
    d = img[y0:y1, x0:x1]
    d *= 1 - p[..., 3:4] * op
    d += p[..., :3] * op


DIG = ["01110 10001 10001 10001 10001 10001 01110", "00100 01100 00100 00100 00100 00100 01110", "01110 10001 00001 00110 01000 10000 11111",
       "01110 10001 00001 00110 00001 10001 01110", "00010 00110 01010 10010 11111 00010 00010", "11111 10000 11110 00001 00001 10001 01110",
       "00110 01000 10000 11110 10001 10001 01110", "11111 00001 00010 00100 01000 01000 01000", "01110 10001 10001 01110 10001 10001 01110",
       "01110 10001 10001 01111 00001 00010 01100"]
DIG = [np.array([[int(c) for c in r] for r in d.split()]) for d in DIG]


# ---------------------------------------------------------------- where everything stands
def king_state(t):
    """x, y, hop, sx, sy, tilt, yaw, glide"""
    x, y = sq_xy(chess.E1)
    hop = yaw = 0.0
    sx = sy = 1.0
    n = beat_pos(t)
    tilt = 0.0
    last = -9.0
    for (te, du, a, c, i) in KING + TLN.BACK:
        if t >= te:
            x, y = sq_xy(c)
            last = te
        elif t > te - du:
            u = (t - te + du) / du
            v = smooth(u) if i >= 0 else u
            xa, ya = sq_xy(a); xb, yb = sq_xy(c)
            x, y = lerp(xa, xb, v), lerp(ya, yb, v)
            if i >= 0:
                turns = TLN.SPIN.get(i, 0)
                hop = (.42 + .22 * abs(turns)) * 4 * u * (1 - u)
                yaw = turns * 2 * math.pi * smooth(u)
                tilt = (xb - xa) * .22 * math.sin(math.pi * u) or .12 * math.sin(math.pi * u)
                sy = 1 + .10 * math.sin(math.pi * u)
            else:
                tilt = -.13 * math.sin(math.pi * u)
            break
        else:
            break
    k = t - last
    if 0 <= k < .4 and last < b(50):           # landing
        q = math.exp(-k * 11) * math.cos(k * 26)
        sy *= 1 - .20 * q
    g = ramp(t, DROP, DROP + .2) * (1 - ramp(t, b(58), b(59)))
    if n >= 0 and hop == 0:
        ph = n % 1
        big = 1 + .9 * ramp(t, b(48.6), b(49.2)) * (1 - ramp(t, b(55), b(56)))
        tilt += g * big * .075 * math.sin(n * math.pi) * smooth(k / .5)
        sy *= 1 + g * big * .040 * math.cos(2 * math.pi * ph)
        if b(49) <= t < b(55):                 # he dances on the spot: a turn on every other beat
            m = (n - 49) % 2
            if m < 1:
                yaw += 2 * math.pi * smooth(m); hop += .22 * 4 * m * (1 - m)
    elif n < 0:                                 # slow sway with the voice
        tilt += .045 * math.sin(t * 2.6)
    sx = 1 / math.sqrt(sy)
    return x, y, hop, sx, sy, tilt, yaw


def king_xy(t):
    return king_state(t)[:2]


def crowd_slot(side, k):
    return (-4.05 + k * .95) * (1 if side == 0 else -1), 4.95


def build_actors():
    """each piece: name and its legs [(start, end, from, to, kind)] so that a frame can look every position up"""
    bd = chess.Board()
    act, at = [], {}
    for s, p in bd.piece_map().items():
        at[s] = dict(name=("w" if p.color else "b") + p.symbol().upper(), sq=s, legs=[], out=None)
        act.append(at[s])
    cnt = [0, 0]
    for p in PLIES:
        a = at.pop(p.move.from_square)
        if p.move.to_square in at:
            v = at.pop(p.move.to_square)
            side = 0 if v["name"][0] == "w" else 1
            v["out"] = (p.t, crowd_slot(side, cnt[side]), side); cnt[side] += 1
        a["legs"].append((p.t - p.dur, p.t, p.move.from_square, p.move.to_square, p))
        at[p.move.to_square] = a
    return act, at


ACT, AT_END = build_actors()

# footsteps: (time it lights up, x, y, angle, left/right)
STEPS = []
for (te, du, a, c, i) in KING[:-2]:
    (xa, ya), (xb, yb) = sq_xy(a), sq_xy(c)
    dx, dy = xb - xa, yb - ya
    L = math.hypot(dx, dy)
    ang = math.atan2(dy, dx)
    k = 3 if L > 1.2 else 2
    for j in range(k):
        u = (j + .5) / k if k == 3 else (.27, .73)[j]
        sd = 1 if (len(STEPS) % 2) else -1
        STEPS.append((te - du * (1 - u), xa + dx * u - math.sin(ang) * .125 * sd, ya + dy * u + math.cos(ang) * .125 * sd, ang, sd, len(STEPS)))


def step_off(j):
    """when the moonwalk back passes a footstep it goes out"""
    _, x, y, *_ = STEPS[j]
    best = (9, 0)
    for (te, du, a, c, i) in TLN.BACK:
        (xa, ya), (xb, yb) = sq_xy(a), sq_xy(c)
        for u in np.linspace(0, 1, 9):
            d = math.hypot(lerp(xa, xb, u) - x, lerp(ya, yb, u) - y)
            if d < best[0] - 1e-6:
                best = (d, te - du * (1 - u))
    return best[1]


STEP_OFF = [step_off(j) for j in range(len(STEPS))]
TRT = 80                     # trail map, pixels per tile


def make_sole():
    """one dance shoe seen from above, heel and sole, pointing right"""
    s = 4
    im = Image.new("L", (int(.62 * TRT * s), int(.34 * TRT * s)), 0)
    d = ImageDraw.Draw(im)
    w, h = im.size
    d.ellipse((w * .34, h * .20, w * .90, h * .82), fill=255)
    d.polygon([(w * .33, h * .34), (w * .55, h * .21), (w * .55, h * .82), (w * .33, h * .68)], fill=255)
    d.rounded_rectangle((w * .10, h * .30, w * .27, h * .72), radius=h * .16, fill=255)
    return np.asarray(im.resize((w // s, h // s), Image.LANCZOS), F32) / 255


# ---------------------------------------------------------------- the renderer
class Renderer:
    def __init__(self):
        self.set = Set()
        self.detail = make_detail()
        self.cur, self.arcs = make_bg()
        self.caps = [(a, c, s, text_sprite(l, z), l) for a, c, s, l, z in TLN.CAPS]
        self.card = [(text_sprite(("Draw  ½–½",), 112), 1400), (text_sprite(("Hamppe – Meitner",), 60), 1488)]
        self.card2 = self.label("VIENNA 1872  ·  THE IMMORTAL DRAW", 34, (255, 226, 160)), self.label("CamefromXegave", 34, (255, 255, 255))
        self.sole = make_sole()
        self.lab = self.label("CHECKS", 47, (255, 240, 205)), self.label("SURVIVED", 47, (255, 240, 205))
        r = np.random.default_rng(4)
        self.haze = (edge_noise((480, 512), (26, 14), 21) * .65 + edge_noise((480, 512), (8, 5), 22) * .35).astype(F32)
        g = r.standard_normal((6, 540, 512)).astype(F32)
        self.grain = np.stack([cv2.GaussianBlur(x, (0, 0), .75) * 1.7 for x in g])
        yy, xx = np.mgrid[0:H, 0:W].astype(F32)
        self.vig = (1 - .42 * np.clip(np.hypot((xx - 540) / 760, (yy - 980) / 1150) - .45, 0, 1) ** 1.6).astype(F32)
        # mirror ball: one light spot per facet row / column
        self.dirs = [(math.radians(la), 2 * math.pi * (k + .37 * (i % 3)) / m) for i, la in enumerate((-84, -74, -64, -54, -44, -34, -24, -14, -4))
                     for m in (max(5, int(26 * math.cos(math.radians(la)))),) for k in range(m)]
        self._trail_key = None
        n = int(2 * TX * LPT); o = int((TX - 4) * LPT)
        self.albedo = np.full((n, n), .25, F32)
        self.albedo[o:o + 8 * LPT, o:o + 8 * LPT] = cv2.resize(np.where(LIGHT, 1.0, .36).astype(F32)[::-1], (8 * LPT, 8 * LPT), interpolation=cv2.INTER_NEAREST)

    @staticmethod
    def label(text, size, col):
        f = ImageFont.truetype(FONT_S, size)
        w = int(f.getlength(text)) + 20
        im = Image.new("RGBA", (w, int(size * 1.5)), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((w / 2, size * .75), text, font=f, fill=col + (255,), anchor="mm")
        a = np.asarray(im, F32) / 255
        a = a.copy(); a[..., :3] *= a[..., 3:4]
        return a

    # -------------------------------------------------- floor
    def trail(self, t):
        al = tuple(round(min(ramp(t, s[0], s[0] + .10), 1 - ramp(t, STEP_OFF[j], STEP_OFF[j] + .25)) * 20) / 20 for j, s in enumerate(STEPS))
        if al != self._trail_key:
            n = int(2 * TX * TRT)
            core = np.zeros((n, n), F32)
            h, w = self.sole.shape
            for a, (_, x, y, ang, sd, _) in zip(al, STEPS):
                if a <= 0:
                    continue
                cx, cy = (x + TX) * TRT, (TX - y) * TRT
                R = 34
                x0, y0 = int(cx) - R, int(cy) - R
                M = cv2.getRotationMatrix2D((w / 2, h / 2), math.degrees(ang), 1.0)
                M[:, 2] += (cx - x0 - w / 2, cy - y0 - h / 2)
                src = self.sole if sd > 0 else self.sole[::-1]
                p = cv2.warpAffine(src.copy(), M, (2 * R, 2 * R)) * a
                q = core[y0:y0 + 2 * R, x0:x0 + 2 * R]
                np.maximum(q, p, out=q)
            glow = cv2.GaussianBlur(core, (0, 0), 7) * 1.1
            self._trail = np.dstack([core, glow])
            self._trail_key = al
        return self._trail

    def lightmap(self, t, king, stand):
        n = int(2 * TX * LPT)
        L = np.full((n, n, 3), .05, F32)
        tc = tile_colours(t, king[0], king[1])
        o = int((TX - 4) * LPT)
        L[o:o + 8 * LPT, o:o + 8 * LPT] = cv2.resize(tc[::-1], (8 * LPT, 8 * LPT), interpolation=cv2.INTER_NEAREST)
        hs = house(t)
        rc = rim_colours(t)
        fr = (.10 + .5 * hs) * (rc[0] * .25 + np.array([.75, .62, .52]))
        L[:o] = L[o + 8 * LPT:] = fr
        L[:, :o] = L[:, o + 8 * LPT:] = fr
        px = lambda x, y: ((x + TX) * LPT, (TX - y) * LPT)
        white = np.array([1.0, .95, .85], F32)
        # king's spotlight
        kx, ky = px(king[0], king[1])
        s = section(t)
        zoomed = 1 - ramp(t, 1.2, 2.0) + ramp(t, b(59), b(61))
        amp = lerp(lerp(.72, .50, clamp(zoomed)), .34, hs)
        S = np.zeros((n, n, 1), F32)
        one = np.ones(1, F32)
        splat(S, kx, ky, LPT * 1.05, LPT * 1.05, amp, one, 2)
        splat(S, kx, ky, LPT * 2.2, LPT * 2.2, amp * .22, one, 0)
        L += S * self.albedo[..., None] * white
        ch = checked(t)
        if ch is not None and t < b(49):
            u = t - ch.t
            f = .55 + .45 * math.cos(u * 2 * math.pi / BEAT * 2)
            splat(L, kx, ky, LPT * .62, LPT * .62, .85 * f, np.array([1.0, .05, .05], F32), 2)
        # loop of lamps between b5 and c6 once the game is over
        g = ramp(t, b(48.4), b(49)) * (1 - ramp(t, b(57), b(58.4)))
        if g > 0:
            nb = beat_pos(t)
            (xa, ya), (xb, yb) = sq_xy(chess.B5), sq_xy(chess.C6)
            mx, my, a = (xa + xb) / 2, (ya + yb) / 2, math.atan2(yb - ya, xb - xa)
            for k in range(22):
                q = 2 * math.pi * k / 22
                X, Y = 1.32 * math.cos(q), .62 * math.sin(q)
                x, y = px(mx + X * math.cos(a) - Y * math.sin(a), my + X * math.sin(a) + Y * math.cos(a))
                on = .35 + 1.25 * (((k / 22 * 2 - nb / 4) % 1) > .68)
                splat(L, x, y, 3.2, 3.2, g * on, np.array([1.0, .95, .70], F32), 2)
        # mirror ball spots
        sp = lerp(.10, .34, hs) * (1 - .6 * zoomed)
        rot = t * lerp(.16, .42, ramp(t, DROP - .1, DROP + .2))
        for q, (la, lo) in enumerate(self.dirs):
            z = math.sin(la)
            if z > -.30:
                continue
            c, lo2 = math.cos(la), lo + rot
            k = 6.2 / -z
            x, y = c * math.cos(lo2) * k * .62, 1.2 + c * math.sin(lo2) * k * .62
            if abs(x) < 5 and abs(y) < 5:
                X, Y = px(x, y)
                rr = LPT * .085 * (1 + .55 * (k / 6.2 - 1))
                splat(L, X, Y, rr, rr, sp * (.7 + .6 * math.sin(q * 2.4) ** 2) * (1.4 / (1 + .3 * k / 6.2)), white, 2)
        # contact shadows
        zero = np.zeros(3, F32)
        for (x, y, hop, op) in stand:
            X, Y = px(x, y)
            r = LPT * (.36 + .10 * hop)
            splat(L, X + 1.5, Y + 2, r, r * .92, .78 * op / (1 + 2.2 * hop), zero, 1)
        return L

    def warp(self, tex, ppt, cam, y0, y1, flags=cv2.INTER_LINEAR):
        src, dst = [], []
        for x, y in ((-4, -4), (4, -4), (4, 4), (-4, 4)):
            src.append(((x + TX) * ppt - .5, (TX - y) * ppt - .5))
            X, Y, _ = cam.pt(x, y)
            dst.append((X, Y - y0))
        M = cv2.getPerspectiveTransform(np.array(src, F32), np.array(dst, F32))
        return cv2.warpPerspective(tex, M, (W, y1 - y0), flags=flags)

    # -------------------------------------------------- pieces
    def piece(self, img, name, x, y, cam, hop=0.0, sx=1.0, sy=1.0, tilt=0.0, yaw=0.0, amb=None, rims=None, floor=None, spec=1.0, op=1.0, lift=0.0,
              reflect=False, size=1.0, halo=0.0):
        X, Y, s = cam.pt(x, y)
        s *= size
        Y -= (hop + lift) * .84 * s
        a, lv = self.set.get(name, yaw, s)
        k = PPU * lv / s                       # sprite pixels per screen pixel
        bx, by = BASE[0] * lv, BASE[1] * lv
        c, sn = math.cos(tilt), math.sin(tilt)
        if reflect:
            Y += 2 * (hop + lift) * .84 * s + .06 * s
            sy = -sy * .80
        # screen -> sprite: un-tilt, un-squash, about the foot
        m00, m01 = c / sx * k, sn / sx * k
        m10, m11 = -sn / sy * k, c / sy * k
        m02, m12 = bx - m00 * X - m01 * Y, by - m10 * X - m11 * Y
        rw, rh = .78 * s * max(sx, 1), 1.62 * s * max(abs(sy), 1)
        ex = abs(sn) * rh
        x0, x1 = int(X - rw - ex), int(X + rw + ex) + 1
        y0, y1 = (int(Y - rh), int(Y + .42 * s) + 1) if not reflect else (int(Y - .42 * s), int(Y + rh) + 1)
        blit(img, a, m00, m01, m02, m10, m11, m12, x0, x1, y0, y1, amb, rims[0], rims[1], floor, np.full(3, spec, F32), op,
             Y, (1 / (.95 * s)) if reflect else 0.0)

    # -------------------------------------------------- frame
    def scene(self, t):
        """all pieces of the frame: dict list sorted back to front, plus the shadow list"""
        hs, n = house(t), beat_pos(t)
        ks = king_state(t)
        zoomed_in = 1 - ramp(t, 1.0, 1.8)
        items, stand = [], []
        gone = ramp(t, b(51.6), b(53))
        dead = ramp(t, b(56.4), TLN.CLEAR + .5)
        for a in ACT:
            king = a["name"] == "wK"
            x, y = sq_xy(a["sq"])
            hop = tilt = yaw = lift = 0.0
            sx = sy = 1.0
            op = 1.0
            mov = 0.0
            crowd = False
            if king:
                x, y, hop, sx, sy, tilt, yaw = ks
            else:
                for (t0, t1, f, c, p) in a["legs"]:
                    if t >= t1:
                        x, y = sq_xy(c)
                        k = t - t1
                        if k < .4:
                            q = math.exp(-k * 12) * math.cos(k * 28)
                            sy *= 1 - .16 * q
                        mov = max(mov, math.exp(-k * 2.2))
                    elif t > t0:
                        u = (t - t0) / (t1 - t0)
                        (xa, ya), (xb, yb) = sq_xy(f), sq_xy(c)
                        v = smooth(u) * .5 + .5 * u * u * (3 - 2 * u)
                        x, y = lerp(xa, xb, v), lerp(ya, yb, v)
                        big = p.i in (5, 17, 26, 31, 33, 35)
                        hop = (.95 if a["name"][1] == "N" else .55 if big or p.capture else .28) * 4 * u * (1 - u)
                        tilt = clamp((xb - xa) * .10, -.35, .35) * math.sin(math.pi * u)
                        mov = 1.0
                        break
                    else:
                        break
                if a["out"] and t >= a["out"][0]:
                    te, (cx, cy), side = a["out"]
                    crowd = True
                    u = clamp((t - te) / .72)
                    v = 1 - (1 - u) ** 1.6
                    x, y = lerp(x, cx, v), lerp(y, cy, v)
                    hop = 1.25 * 4 * u * (1 - u) if u < 1 else .16 * abs(math.sin(math.pi * n)) * hs
                    tilt = (1 if side else -1) * 2 * math.pi * (1 - v) * (1 if u < 1 else 0)
                    sy, mov = 1.0, max(0.0, 1 - u)
                elif n >= 0 and hop == 0:
                    ph = n + (.5 if a["name"][0] == "b" else 0)
                    sy *= 1 + .022 * hs * math.cos(2 * math.pi * ph)
                sx = 1 / math.sqrt(sy)
                d = math.hypot(x - .5, y + 3.5)
                op = ramp(t, 1.25 + d * .055, 1.60 + d * .055)
                op *= (1 - dead)
                if not (a["name"] in ("bB",) and x < -2 and y > 1.5 and not crowd):
                    op *= 1 - .45 * gone
            if op <= .004:
                continue
            items.append(dict(name=a["name"], x=x, y=y, hop=hop, sx=sx, sy=sy, tilt=tilt, yaw=yaw, op=op, mov=mov, crowd=crowd, king=king))
            if not crowd or hop > .3:
                stand.append((x, y, hop, op))
        items.sort(key=lambda i: -i["y"] + (.01 if i["king"] else 0))
        return items, stand, ks

    def frame(self, t):
        cam = Cam(t)
        hs, n = house(t), beat_pos(t)
        items, stand, ks = self.scene(t)
        rc = [x.astype(F32) for x in rim_colours(t)]
        s = section(t)
        kk = kick(t, 4)
        # ---- club behind the floor (half size)
        bgc = np.array([.030, .022, .062], F32) + hs * (.05 + .035 * kk) * (rc[1] * .8 + np.array([.5, .08, .35])).astype(F32)
        bg = self.cur[..., None] * (bgc * 2.0) + np.array([.010, .006, .020], F32)
        w5 = np.zeros((5, 3), F32)
        for i in range(5):
            on = 0.05
            if s >= 0:
                on = .34 + .80 * math.exp(-3.0 * ((n - i * .125) % 1.0)) if s % 2 == 0 else .34 + .85 * (1 if int(n * 2) % 5 == i else 0) + .25 * kk
                on = lerp(.05, on, hs)
            c = np.array(ARC_COL[i]) if s < 6 else hsv(i * .13 - n / 8, .8, 1)
            w5[i] = c * on * .85
        bg += self.arcs @ w5
        # mirror ball spots wandering over the curtain and over the club floor in front of the stage
        q = t * .16 if t < DROP else DROP * .16 + (t - DROP) * .42
        cs = lerp(.05, .30, hs) * (.8 + .4 * kk)
        for i in range(84):
            lo = (i * 2.39996 + q * (1 if i % 2 else 1.0)) % (2 * math.pi)
            x = (lo / math.pi - .5) * 1.25 * W / 2            # half of them face the camera
            if not -20 < x < W / 2 + 20:
                continue
            y = 20 + (i * 53 % 470) if i % 3 else 735 + (i * 37 % 215)
            r = 4.5 + (i % 4)
            col = (np.array([1, .95, .85]) * .6 + rc[i % 2] * .4).astype(F32) * (cs if i % 3 else cs * .8)
            splat(bg, x, y, r * (1.0 if i % 3 else 2.4), r, 1.0, col, 2)
        z = 1.004 + max(0.0, cam.zoom - 1) * .42 if cam.zoom < 1.3 else 1.13 + (cam.zoom - 1.3) * .16
        M = np.array([[2 * z, 0, 540 * (1 - z) - cam.tx * 14 + (z - 1) * 1], [0, 2 * z, 200 * (1 - z)]])
        img = cv2.warpAffine(bg, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        bgxy = lambda x, y: (x * z + M[0, 2], y * z + M[1, 2])
        self.sign(img, t, bgxy, z, hs)
        # ---- lights
        beams = np.zeros((H // 4, W // 4, 3), F32)
        self.beams(beams, t, cam, ks, hs, rc)
        # ---- floor
        y0 = max(0, int(cam.pt(0, 4.5)[1]) - 30); y1 = min(H, int(cam.pt(0, -4.5)[1]) + 40)
        self.front_edge(img, cam, rc, hs, t)
        L = self.warp(self.lightmap(t, ks, stand), LPT, cam, y0, y1)
        D = self.warp(self.detail, TPT, cam, y0, y1, cv2.INTER_AREA if cam.zoom < 1.3 else cv2.INTER_LINEAR)
        T = self.warp(self.trail(t), TRT, cam, y0, y1)
        floor_mix(img, y0, L, D, T, 0.0)
        self.trim_bulbs(img, cam, t, hs)
        tc = tile_colours(t, ks[0], ks[1])
        # ---- pieces
        amb0 = lerp(.42, .92, hs)
        dark = np.array([.72, .80, 1.18], F32)
        for it in items:
            d = math.hypot(it["x"] - ks[0], it["y"] - ks[1])
            sp = 1.0 if it["king"] else math.exp(-(d / 1.25) ** 2) * .75
            a = max(amb0, sp, amb0 + .42 * it["mov"] * (1 - hs)) if not it["crowd"] else amb0 * .72
            amb = (np.ones(3, F32) * a * lerp(1, 1, hs) * (dark * (1 - hs) * (1 - sp) + 1 - (1 - hs) * (1 - sp))).astype(F32)
            wh = it["name"][0] == "w"
            r = (lerp(.75, 1.0, hs) + .25 * kk * hs) * (.85 if wh else 1.35)
            f, k = clamp(int(it["x"] + 4), 0, 7), clamp(int(it["y"] + 4), 0, 7)
            fl = tc[int(k), int(f)] * (.75 if wh else 1.1)
            kw = dict(hop=it["hop"], sx=it["sx"], sy=it["sy"], tilt=it["tilt"], yaw=it["yaw"], amb=amb, rims=(rc[0] * r, rc[1] * r), floor=fl, size=lerp(.87, 1.0, ramp(cam.zoom, 1.15, 3.2)) if it["king"] else .87)
            if not it["crowd"]:
                self.piece(img, it["name"], it["x"], it["y"], cam, **kw, spec=.2, op=.20 * it["op"], reflect=True)
            it["kw"] = kw
        up = cv2.resize(beams, (W, H), interpolation=cv2.INTER_LINEAR)
        img += up
        for it in items:
            self.piece(img, it["name"], it["x"], it["y"], cam, **it["kw"], spec=lerp(.55, 1.0, hs) * (1.25 if it["king"] else 1), op=it["op"])
        img += up * .16
        self.sparks(img, t, cam)
        self.ball(img, t, bgxy, z, hs, rc)
        # ---- glow, then lettering on top of it
        q = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        q = np.maximum(q - .62, 0)
        g1 = cv2.GaussianBlur(q, (0, 0), 3.2)
        g2 = cv2.GaussianBlur(cv2.resize(q, (W // 8, H // 8), interpolation=cv2.INTER_AREA), (0, 0), 9)
        bloom = cv2.resize(g1, (W, H), interpolation=cv2.INTER_LINEAR) * .55 + cv2.resize(g2, (W, H), interpolation=cv2.INTER_LINEAR) * .75
        self.text(img, bloom, t)
        fl = .13 * math.exp(-(t - DROP) * 14) if t >= DROP - .001 else 0.0
        f = int(round(t * FPS))
        gr = self.grain[f % 6]
        gr = np.roll(gr, (f * 97 % 540, f * 61 % 512), (0, 1))
        return finish(img, bloom, gr, self.vig, fl)

    # -------------------------------------------------- parts
    def beams(self, out, t, cam, ks, hs, rc):
        ox, oy, tx, ty, w0, w1, am, co = [], [], [], [], [], [], [], []
        n = beat_pos(t)
        s = section(t)
        if hs > .02 and s >= 0:
            for i, x in enumerate((60, 235, 390, 690, 845, 1020)):
                sw = math.sin(n * math.pi / 4 + i * 1.1) if (s % 2 == 0) else math.sin(n * math.pi / 2 + i * math.pi)
                X = 540 + (i - 2.5) * 150 + sw * 260
                ox.append(x / 4); oy.append(-10); tx.append(X / 4); ty.append((1330 + 60 * math.cos(n + i)) / 4)
                w0.append(3); w1.append(26)
                am.append(hs * (.16 + .16 * kick(t, 3)) * (1 if (int(n) + i) % 2 == 0 else .45)); co.append((rc[i % 2] if i % 3 else np.array([1, .7, .3])))
        X, Y, sc = cam.pt(ks[0], ks[1])
        ox.append((540 + (X - 540) * .25) / 4); oy.append(-60); tx.append(X / 4); ty.append((Y + .3 * sc) / 4)
        w0.append(7 * cam.zoom ** .5); w1.append(.98 * sc / 4); am.append(lerp(.42, .15, hs)); co.append(np.array([1.0, .93, .78]))
        cones(out, *[np.array(v, F32) for v in (ox, oy, tx, ty, w0, w1, am)], np.array(co, F32), self.haze, int(t * 14))

    def ball(self, img, t, bgxy, z, hs, rc):
        X, Y = bgxy(540, 158)
        R = 92 * z
        if Y + R < 0:
            return
        n = int(2 * R + 6)
        o, al = np.zeros((n, n, 3), F32), np.zeros((n, n), F32)
        q = t * .16 if t < DROP else DROP * .16 + (t - DROP) * .42
        li = np.array([(-.6, .5, .62), (.7, .35, .62), (.1, -.75, .65), (-.85, -.2, .5), (.35, .85, .4)])
        li /= np.linalg.norm(li, axis=1, keepdims=True)
        lc = np.array([rc[0], rc[1], (1, .8, .4), (1, .9, .8), (1, 1, 1)]) * lerp(.30, 1.0, hs)
        ball_px(o, al, R, q, li, lc, lerp(.35, 1.0, hs), 1.0)
        x0, y0 = int(X - n / 2), int(Y - n / 2)
        cv2.line(img, (int(X), 0), (int(X), max(0, int(Y - R))), (.10, .09, .12), 3, cv2.LINE_AA)
        a, c = max(0, y0), min(H, y0 + n)
        s = al[a - y0:c - y0, :, None]
        img[a:c, x0:x0 + n] = img[a:c, x0:x0 + n] * (1 - s) + o[a - y0:c - y0] * s
        # glints
        for k in range(5):
            ph = (t * 1.7 + k * .37) % 1
            seed = int(t * 1.7 + k * .37) * 7 + k
            an, rr = seed * 2.399, R * (.25 + .65 * ((seed * .618) % 1))
            amp = math.sin(math.pi * ph) ** 3 * lerp(.35, 1.0, hs)
            self.glint(img, X + rr * math.cos(an), Y + rr * math.sin(an), 60 * amp, amp)

    @staticmethod
    def glint(img, x, y, r, amp):
        if r < 3 or not (0 < x < W and 0 < y < H):
            return
        R = int(r) + 1
        x0, y0 = int(x) - R, int(y) - R
        xs, ys = np.arange(x0, x0 + 2 * R) - x, np.arange(y0, y0 + 2 * R) - y
        xa, ya = np.meshgrid(abs(xs), abs(ys))
        g = np.exp(-(xa / 1.8)) * np.clip(1 - ya / r, 0, 1) ** 2 + np.exp(-(ya / 1.8)) * np.clip(1 - xa / r, 0, 1) ** 2 + np.exp(-(xa ** 2 + ya ** 2) / (r * .13) ** 2)
        a, c, d, e = max(0, y0), min(H, y0 + 2 * R), max(0, x0), min(W, x0 + 2 * R)
        img[a:c, d:e] += (g[a - y0:c - y0, d - x0:e - x0, None] * amp * np.array([1.2, 1.1, .95])).astype(F32)

    def sign(self, img, t, bgxy, z, hs):
        """scoreboard: CHECKS SURVIVED and two digits of light bulbs"""
        on = ramp(t, DROP - .02, DROP + .12) if t >= DROP - .02 else 0.0
        on *= 1 - ramp(t, b(58), b(59.5))
        w, h, Q = 500, 156, 3                     # drawn three times as large, then reduced
        S = np.zeros((h * Q, w * Q, 4), F32)
        box = ((6 * Q, 6 * Q), ((w - 7) * Q, (h - 7) * Q))
        ch = checked(t)
        red = ch is not None and t < b(49)

        def dot(x, y, r, c):
            cv2.circle(S, (int(x * Q * 16), int(y * Q * 16)), int(r * Q * 16), (*map(float, c), 1), -1, cv2.LINE_8, 4)
        cv2.rectangle(S, *box, (.060, .022, .070, 1), -1)
        for c, wd in (((.36, .20, .08, 1), 10), ((.80, .52, .20, 1), 3)):
            cv2.rectangle(S, *box, tuple(x * lerp(.35, 1, on) if i < 3 else 1 for i, x in enumerate(c)), wd * Q)
        n = beat_pos(t)
        # chasing bulbs in the frame
        per = [(17 + (w - 34) * i / 22, 17) for i in range(22)] + [(w - 17, 17 + (h - 34) * i / 6) for i in range(6)] + \
              [(w - 17 - (w - 34) * i / 22, h - 17) for i in range(22)] + [(17, h - 17 - (h - 34) * i / 6) for i in range(6)]
        for i, (x, y) in enumerate(per):
            lit = (i + int(n * 2)) % 3 == 0
            c = np.array((1.25, .22, .14) if red else (1.35, 1.0, .50))
            if red:
                lit = int((t - ch.t) / BEAT * 4) % 2 == 0
            dot(x, y, 5.6, c * (on if lit else .22 * on) + .05)
        k = survived(t)
        since = 9.0
        for i, p in enumerate(PLIES):
            te = PLIES[i + 1].t if i + 1 < len(PLIES) else b(49)
            if p.on_white and te <= t:
                since = t - te
        pop = math.exp(-since * 5)
        for j, dg in enumerate((k // 10, k % 10)):
            show = not (j == 0 and k < 10)
            for r in range(7):
                for c in range(5):
                    lit = DIG[dg][r, c] and show
                    dot(334 + j * 66 + c * 11.6, 38 + r * 13.4, 5.0,
                        np.array((1.45, 1.02, .42)) * on * (1 + .5 * pop) if lit else np.array((.13, .07, .10)) * (.4 + .6 * on))
        S = cv2.resize(S, (w, h), interpolation=cv2.INTER_AREA)
        for i, l in enumerate(self.lab):
            lh, lw = l.shape[:2]
            yy, xx = 30 + i * 47 - 8, 30 + (268 - lw) // 2
            d = S[yy:yy + lh, xx:xx + lw, :3]
            c = np.array((1.0, .42, .34) if red else (1, 1, 1), F32) * lerp(.12, 1.0, on)
            S[yy:yy + lh, xx:xx + lw, :3] = d * (1 - l[..., 3:4]) + l[..., :3] * c
        X, Y = bgxy(540, 336)
        draw_sprite(img, S, X, Y, z * (1 + .05 * pop), 1.0)

    def front_edge(self, img, cam, rc, hs, t):
        """front of the stage: dark panel with a neon tube"""
        q = [cam.pt(-4.46, -4.46), cam.pt(4.46, -4.46), cam.pt(4.42, -4.46, -.52), cam.pt(-4.42, -4.46, -.52)]
        P = np.round(np.array([(x, y) for x, y, _ in q]) * 16).astype(np.int32)
        if q[0][1] > H + 40:
            return
        cv2.fillConvexPoly(img, P, (.035, .020, .055), cv2.LINE_AA, 4)
        a, c = cam.pt(-4.38, -4.46, -.27), cam.pt(4.38, -4.46, -.27)
        col = (rc[0] * (.12 + hs * (.65 + .5 * kick(t, 4)))).tolist()
        tube(img, a[0], a[1], c[0], c[1], 7.0, np.array([x * .35 for x in col], F32), 1.0)
        tube(img, a[0], a[1], c[0], c[1], 3.0, np.array([x * 1.2 + .12 * hs for x in col], F32), 1.0)

    def trim_bulbs(self, img, cam, t, hs):
        n = beat_pos(t)
        pts = []
        N = 14
        for i in range(N):
            u = -4.23 + 8.46 * i / N
            pts += [(u, 4.23), (4.23, -u)]
        for i, (x, y) in enumerate(pts):
            X, Y, s = cam.pt(x, y)
            if not (-9 < X < W + 9 and 0 < Y < H):
                continue
            lit = (i // 2 + int(n * 2)) % 3 == 0 if n >= 0 else False
            v = np.array([1.5, 1.12, .60], F32) * F32(hs * (1 if lit else .30) + .04)
            tube(img, X, Y, X + .01, Y, .050 * s, v, 1.0)

    def sparks(self, img, t, cam):
        """glitter where a piece is taken"""
        for p in PLIES:
            u = t - p.t
            if not p.capture or not 0 <= u < .8:
                continue
            x, y = sq_xy(p.move.to_square)
            big = p.i in (5, 17)
            X, Y, s = cam.pt(x, y)
            Y -= .35 * s
            r = np.random.default_rng(p.i)
            m = 64 if big else 30
            an, v = r.uniform(0, 2 * math.pi, m), r.uniform(.5, 1, m) * (4.2 if big else 2.8) * s
            pal = [(1.4, 1.1, .5), (1.4, .4, .7), (.5, 1.1, 1.4), (1.4, 1.3, 1.1)]
            for k in range(m):
                d = v[k] * (1 - math.exp(-3.2 * u)) / 3.2
                px, py = X + d * math.cos(an[k]), Y + d * math.sin(an[k]) * .8 + 330 * u * u * (s / 110)
                f = abs(math.sin(u * (9 + k % 7) + k)) * (1 - u / .8)
                w = (3.5 + 5 * r.random()) * s / 110
                a = k + u * 7
                w *= .72
                chip(img, px, py, math.cos(a) * w, math.sin(a) * w, -math.sin(a) * w * f, math.cos(a) * w * f, np.array(pal[k % 4], F32) * F32(.25 + f))

    def text(self, img, bloom, t):
        def pop(a, c, spr, y, tilt=0.0):
            if not a - .001 <= t < c:
                return
            u = t - a
            sc = 1.0 if u > .32 else (.55 + .45 * (1 - math.exp(-u * 16) * math.cos(u * 24)))
            op = clamp(u / .06 + .35) * clamp((c - t) / .12)
            sc *= 1 + .10 * (1 - clamp((c - t) / .12))
            wd = spr.shape[1]
            sc *= min(1.0, 940 / wd)
            h2, w2 = spr.shape[0] * sc / 2 + 30, wd * sc / 2 + 30
            bloom[max(0, int(y - h2)):int(y + h2), max(0, int(540 - w2)):int(540 + w2)] *= 1 - .6 * op
            draw_sprite(img, spr, 540, y, sc, op, tilt)
        for (a, c, slot, spr, lines) in self.caps:
            pop(a, c, spr, 440 if slot == "hook" else (1545 if len(lines) == 1 else 1528), -.03)
        a, c = TLN.CARD
        for i, (spr, y) in enumerate(self.card):
            pop(a + .12 * i, c, spr, y, -.035 if i == 0 else 0)
        al = ramp(t, a + .5, a + .8) * (1 - ramp(t, c - .12, c))
        if al > 0:
            draw_sprite(img, self.card2[0], 540, 1538, 1.0, al)
            draw_sprite(img, self.card2[1], 540, 1572, 1.0, al * .9)


# ---------------------------------------------------------------- output
def ff_args(path, w, h, crf=17, preset="medium"):
    return ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
            "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-x264-params", "keyint=30", "-threads", "1", str(path)]


def chunk(job):
    f0, f1, path, small = job
    cv2.setNumThreads(1)
    r = Renderer()
    w, h = (W, H) if not small else (360, 640)
    p = subprocess.Popen(ff_args(path, w, h, 17 if not small else 24, "medium" if not small else "veryfast"), stdin=subprocess.PIPE)
    for f in range(f0, f1):
        im = r.frame(f / FPS)
        if small:
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        p.stdin.write(im.tobytes())
        if (f - f0) % 60 == 0:
            print(f"{f0}: {f - f0}/{f1 - f0}", flush=True)
    p.stdin.close()
    assert p.wait() == 0
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames"); ap.add_argument("--draft", action="store_true"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--join", action="store_true", help="only join the parts again and add the sound")
    ap.add_argument("--redo", default="", help="with --join: start times (s, multiples of 2) of 2 s parts to draw again")
    ap.add_argument("--from", dest="f0", type=float, default=0); ap.add_argument("--to", dest="f1", type=float, default=1e9)
    a = ap.parse_args()
    BUILD.mkdir(parents=True, exist_ok=True)
    if a.frames:
        import time
        cv2.setNumThreads(1)
        r = Renderer()
        for x in a.frames.split(","):
            t0 = time.time()
            im = r.frame(round(float(x) * FPS) / FPS)
            cv2.imwrite(str(BUILD / f"still_{float(x):05.2f}.png"), im[..., ::-1])
            print(x, round(time.time() - t0, 3), "s", flush=True)
        return
    import audio
    f0, f1 = int(a.f0 * FPS), min(TLN.FRAMES, int(a.f1 * FPS))
    if a.draft:
        v = BUILD / "draft_v.mp4"
        chunk((f0, f1, v, True))
        rep = audio.build(BUILD)
        out = ROOT / "edits/private/disco-king_draft.mp4"
        audio.mux(v, BUILD / "mix.wav", out, start=f0 / FPS)
        print(rep, out)
        return
    from multiprocessing import get_context
    n = 60
    redo = [float(x) for x in a.redo.split(",") if x]
    jobs = [(f, min(f + n, f1), BUILD / f"part_{f:05d}.mp4", False) for f in range(f0, f1, n)]
    with get_context("spawn").Pool(a.workers) as pool:
        for q in pool.imap(chunk, [j for j in jobs if not a.join or j[0] / FPS in redo], 1):
            print("done", q.name, flush=True)
    lst = BUILD / "parts.txt"
    lst.write_text("".join(f"file '{j[2]}'\n" for j in jobs))
    v = BUILD / "video.mp4"
    # one pass over the joined parts: film grain is expensive, this keeps the file at a size that can be uploaded
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c:v", "libx264", "-preset", "slow", "-crf", "21",
                    "-maxrate", "15M", "-bufsize", "30M", "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                    "-x264-params", "keyint=60", str(v)], check=True)
    print(audio.build(BUILD))
    audio.finals(v, BUILD)


if __name__ == "__main__":
    main()
