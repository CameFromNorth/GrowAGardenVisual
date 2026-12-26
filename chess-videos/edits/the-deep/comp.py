"""The water: haze, sun shafts, caustics, the glow of the lamp, living light, snow, bubbles, words. Works on the pictures of render.py.

comp.py still 0.6,10 [sheet version]     from test pictures
comp.py preview|final a|b|short i/n     worker i of n, resumable; then comp.py encode a|b|short preview|final"""
import json
import math
import os
import subprocess
import sys
import time

import chess
import cv2
import numba as nb
import numpy as np
import skia

import plan as P
import state as S
from state import R, clamp, io, lerp, smooth

cv2.setNumThreads(1)
S.DRIFT = True
FAR = 60.0
EXR = P.BUILD / "exr"
W, H = P.W, P.H
v3 = lambda *a: np.array(a, np.float32)
ZT = 8 * R                                              # height of the landing


def exr(path):
    """rgb, distance, masks"""
    import OpenEXR
    c = {}
    for q in OpenEXR.File(str(path), separate_channels=True).parts:
        c.update({n.removeprefix("ViewLayer."): v.pixels for n, v in q.channels.items()})
    g = lambda a: np.stack([c[a + "." + q] for q in "RGB"], -1).astype(np.float32)
    return g("Combined"), c["Mist.Z"].astype(np.float32) * FAR, g("A")


# ================================================================================================================ textures
def caustic(n=512, frames=48):
    """light through waves, tileable in space and time: rays of a wavy surface gathered on the floor"""
    f = P.BUILD / "caustic.npy"
    if f.exists():
        return np.load(f)
    g = np.random.default_rng(4)
    k = [(a, b) for a in range(-5, 6) for b in range(-5, 6) if 1.5 < math.hypot(a, b) < 5.6]
    k = [k[i] for i in g.choice(len(k), 26, replace=False)]
    ph, am = g.uniform(0, 6.28, len(k)), np.array([1 / math.hypot(*q) ** 1.5 for q in k])
    m = [int(round(v)) or 1 for v in g.choice((-2, -1, 1, 2), len(k))]
    y, x = np.mgrid[:n * 2, :n * 2] / (n * 2) * 2 * np.pi
    out = []
    for i in range(frames):
        dx = dy = 0
        for (a, b), p, w, s in zip(k, ph, am, m):
            q = np.cos(a * x + b * y + p + s * 2 * np.pi * i / frames) * w
            dx, dy = dx + a * q, dy + b * q
        u, v = (x / 2 / np.pi * n + dx * 4.6) % n, (y / 2 / np.pi * n + dy * 4.6) % n
        h = np.zeros((n, n), np.float32)
        ui, vi = u.astype(int), v.astype(int)
        fu, fv = u - ui, v - vi
        for a, b, w in ((0, 0, (1 - fu) * (1 - fv)), (1, 0, fu * (1 - fv)), (0, 1, (1 - fu) * fv), (1, 1, fu * fv)):
            h += np.bincount((((vi + b) % n) * n + (ui + a) % n).ravel(), w.ravel(), n * n).reshape(n, n)
        h = cv2.GaussianBlur(np.pad(h / 4, 8, mode="wrap"), (0, 0), 1.0)[8:-8, 8:-8]
        out.append(np.minimum(h, 6))
    out = np.stack(out).astype(np.float16)
    np.save(f, out)
    return out


CA = CB = None


def textures():
    global CA, CB
    if CA is None:
        CA = caustic().astype(np.float32)
        CB = np.stack([cv2.resize(cv2.GaussianBlur(np.pad(q, 40, mode="wrap"), (0, 0), 9)[40:-40, 40:-40], (128, 128), interpolation=cv2.INTER_AREA) for q in CA])
        CB = np.clip((CB - .72) / .62, 0, 2.2)


# ================================================================================================================ light in water, per pixel
@nb.njit(cache=True, fastmath=True)
def tex(T, a, u, v):
    """tileable, linear in space and in time"""
    n, m = T.shape[1], T.shape[0]
    u, v = (u - math.floor(u)) * n, (v - math.floor(v)) * n
    i, j = int(u), int(v)
    fu, fv = u - i, v - j
    i, j = i % n, j % n
    i1, j1 = (i + 1) % n, (j + 1) % n
    a = (a - math.floor(a)) * m
    k = int(a) % m
    fa = a - int(a)
    k1 = (k + 1) % m
    p = (T[k, j, i] * (1 - fu) + T[k, j, i1] * fu) * (1 - fv) + (T[k, j1, i] * (1 - fu) + T[k, j1, i1] * fu) * fv
    q = (T[k1, j, i] * (1 - fu) + T[k1, j, i1] * fu) * (1 - fv) + (T[k1, j1, i] * (1 - fu) + T[k1, j1, i1] * fu) * fv
    return p * (1 - fa) + q * fa


@nb.njit(cache=True, fastmath=True)
def haze(out, D, eye, F, Rr, U, K, CB, t, d0, sig, asc, kap, wcol, floor_, zref, shaft, lamp, lcol, sdir, scol, steps, jit, rays, vx, vy):
    """what the water itself adds between the eye and the thing seen; at a quarter of the size. out: 3 colours + 3 transmissions"""
    h, w = D.shape
    for y in range(h):
        for x in range(w):
            sx, sy = (x + .5 - w / 2) / K, -(y + .5 - h / 2) / K
            dx, dy, dz = F[0] + Rr[0] * sx + U[0] * sy, F[1] + Rr[1] * sx + U[1] * sy, F[2] + Rr[2] * sx + U[2] * sy
            n = 1 / math.sqrt(dx * dx + dy * dy + dz * dz)
            dx, dy, dz = dx * n, dy * n, dz * n
            D_ = min(D[y, x], 46.0)
            far = max(0.0, D_ - d0)
            for c in range(3):
                out[y, x, c] = 0
            ds = far / steps
            for i in range(steps):
                s = (i + jit[y % 64, x % 64]) * ds
                px, py, pz = eye[0] + dx * (d0 + s), eye[1] + dy * (d0 + s), eye[2] + dz * (d0 + s)
                q = tex(CB, t / 9.0, (px + .22 * pz) / 11.0, (py * .8 + .42 * pz) / 11.0 + .3)
                b = 1 + shaft * (q - .62) * min(1.0, max(.12, .5 + .16 * (pz - zref + 3)))
                b = max(.15, b)
                for c in range(3):
                    a = max(wcol[c] * math.exp(-kap[c] * max(-1.5, zref - pz)), floor_[c])
                    out[y, x, c] += a * b * math.exp(-sig[c] * s) * ds * asc[c]
            for c in range(3):
                out[y, x, 3 + c] = math.exp(-sig[c] * far)
            # the far light of the surface, seen from below
            if scol[0] + scol[1] > 0 and D[y, x] > 45:
                q = dx * sdir[0] + dy * sdir[1] + dz * sdir[2]
                a = math.acos(min(1.0, max(-1.0, q)))
                rip = tex(CB, t / 7.0, a * 2.2 + dx * 1.7, dz * 6.0 - t * .02)
                g = 1.5 * math.exp(-(a / .036) ** 2) * (.6 + .6 * rip) + .20 * math.exp(-a / .07) * (.7 + .5 * rip) + .035 * math.exp(-a / .28)
                for c in range(3):
                    out[y, x, c] += scol[c] * g
            # sun shafts: a fan of light from a point above the picture
            if rays > .001:
                rx, ry = (x + .5) / w - vx, (y + .5) / h * 1.778 - vy
                th = math.atan2(rx, ry) * 1.35
                q = tex(CB, t / 11.0, th + t * .004, .21) * .65 + tex(CB, t / 8.0, th * 2.3 - t * .006, .63) * .45
                q = max(0.0, q - .42)
                a = rays * q * q * math.exp(-max(0.0, ry + vy) * 1.15) * (.13 + .87 * min(1.0, max(0.0, (D_ - d0 * 1.27) / 9)))
                out[y, x, 0] += a * .62
                out[y, x, 1] += a * 1.0
                out[y, x, 2] += a * .96
            # the lamp: light scattered on the way, closed form
            lx, ly, lz = lamp[0] - eye[0], lamp[1] - eye[1], lamp[2] - eye[2]
            b = lx * dx + ly * dy + lz * dz
            hh = math.sqrt(max(1e-6, lx * lx + ly * ly + lz * lz - b * b) + .035)
            I = (math.atan((D_ - b) / hh) + math.atan(b / hh)) / hh
            I2 = I * (math.exp(-hh * 1.25) + .10 * math.exp(-hh * .35))
            for c in range(3):
                out[y, x, c] += lcol[c] * I2


@nb.njit(cache=True, fastmath=True)
def solid(img, D, A, Hz, CA, eye, F, Rr, U, K, t, zref, kap2, caus, bio, biok, cells, lamp, warm, pit, edge, rimk, flash, fx_, fy_, fz_):
    """the rendered light on its way down and back: colour lost with depth, caustics, light in the stones and in the seams; then the haze over it"""
    h, w = D.shape
    hh, hw = Hz.shape[:2]
    for y in range(h):
        for x in range(w):
            fx, fy = min(max((x + .5) * hw / w - .5, 0.0), hw - 1.001), min(max((y + .5) * hh / h - .5, 0.0), hh - 1.001)
            i, j = int(fx), int(fy)
            a, b = fx - i, fy - j
            w0, w1, w2, w3 = (1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b
            d = D[y, x]
            if d < 45:
                sx, sy = (x + .5 - w / 2) / K, -(y + .5 - h / 2) / K
                dx, dy, dz = F[0] + Rr[0] * sx + U[0] * sy, F[1] + Rr[1] * sx + U[1] * sy, F[2] + Rr[2] * sx + U[2] * sy
                n = d / math.sqrt(dx * dx + dy * dy + dz * dz)
                px, py, pz = eye[0] + dx * n, eye[1] + dy * n, eye[2] + dz * n
                g, seam = A[y, x, 1], A[y, x, 0]
                if g < -.01:                             # marble: a darker edge where it is bright, so that it stands out from the stone
                    k = 1 - edge * min(1.0, -g * 1.25)
                    img[y, x, 0] *= k * k
                    img[y, x, 1] *= k
                    img[y, x, 2] *= k
                q = max(0.0, A[y, x, 2] - .012) ** .62 * rimk                    # bronze: a cold edge
                if q > .001:
                    img[y, x, 0] += q * .30
                    img[y, x, 1] += q * .82
                    img[y, x, 2] += q * .95
                if py < 0:
                    for c in range(3):
                        img[y, x, c] *= math.exp(pit * py)
                fl = flash * math.exp(-((px - fx_) ** 2 + (py - fy_) ** 2 + (pz - fz_) ** 2) / 1.1) if flash > .001 else 0.0
                if fl > .001:
                    for c in range(3):
                        img[y, x, c] *= 1 + fl * (.6 if c == 0 else 1.5)
                m = 1.0
                if caus > .01:
                    q = tex(CA, t / 6.5, (px + .29 * pz) / 5.2, (py + .51 * pz) / 5.2)
                    m = 1 + caus * min(1.0, max(.25, 1 + .22 * (pz - zref))) * (q - 1.0)
                ll = math.sqrt((px - lamp[0]) ** 2 + (py - lamp[1]) ** 2 + (pz - lamp[2]) ** 2)
                for c in range(3):
                    att = math.exp(-kap2[c] * max(0.0, zref - pz))
                    att = att + (1 - att) * min(1.0, warm / (1 + (ll / 1.5) ** 4))          # near the lamp nothing is lost
                    img[y, x, c] *= att * m
                if g > .2:
                    f_, r_ = px, py + (.10 if g < .8 else .02)
                    if 0 <= f_ < 8 and 0 <= r_ < 8:
                        fi, ri = int(f_), int(r_)
                        s = cells[ri, fi]
                        if s[0] + s[1] + s[2] > .001:
                            ex, ey = abs(f_ - fi - .5), abs(r_ - ri - .5)
                            if g < .8:
                                ey = .25 + .25 * min(1.0, max(0.0, (ri * .62 - pz) / .62))
                            e = max(ex, ey)
                            v = min(1.0, max(0.0, (.492 - e) / .05)) * (.42 + .58 * math.exp(-(ex * ex + ey * ey) / .10)) * (.62 if g < .8 else 1.0)
                            q = tex(CA, t / 8.0 + .37, px / 3.1, py / 3.1 + pz)
                            l = .30 * img[y, x, 0] + .5 * img[y, x, 1] + .2 * img[y, x, 2]
                            for c in range(3):
                                img[y, x, c] += v * s[c] * (.16 + 1.5 * min(l, .35) + .16 * q)
                if seam > .004:
                    seam *= 1 + 14 * fl
                    off = min(1.0, max(0.0, (abs(px - 4) - 4.35) * 4))
                    q = biok * (1 + .12 * max(0.0, zref - pz)) * (.75 + .25 * math.sin(t * 1.3 + px * 1.1 + py * 1.7)) * (1 - .45 * off)
                    for c in range(3):
                        o = bio[c] * (1 - off) + off * (.45 if c == 0 else .22 if c == 1 else 1.0)
                        img[y, x, c] += seam * q * o
            for c in range(3):
                T = Hz[j, i, 3 + c] * w0 + Hz[j, i + 1, 3 + c] * w1 + Hz[j + 1, i, 3 + c] * w2 + Hz[j + 1, i + 1, 3 + c] * w3
                L = Hz[j, i, c] * w0 + Hz[j, i + 1, c] * w1 + Hz[j + 1, i, c] * w2 + Hz[j + 1, i + 1, c] * w3
                img[y, x, c] = img[y, x, c] * T + L


# ================================================================================================================ snow and bubbles
@nb.njit(cache=True, fastmath=True)
def dots(img, D, q):
    """soft specks. q: x, y, radius, distance, r, g, b"""
    h, w = D.shape
    for k in range(q.shape[0]):
        cx, cy, r, d = q[k, 0], q[k, 1], q[k, 2], q[k, 3]
        m = int(r * 2.0) + 1
        for y in range(max(0, int(cy) - m), min(h, int(cy) + m + 2)):
            for x in range(max(0, int(cx) - m), min(w, int(cx) + m + 2)):
                if D[y, x] < d:
                    continue
                e = ((x - cx) ** 2 + (y - cy) ** 2) / (r * r)
                if e > 4:
                    continue
                v = math.exp(-e * 1.4) if r < 5 else 1 / (1 + math.exp((e - 1.1) * 5))
                for c in range(3):
                    img[y, x, c] += v * q[k, 4 + c]


@nb.njit(cache=True, fastmath=True)
def bubbles(img, D, q):
    """q: x, y, radius, distance, light, r, g, b. Thin bright rim, a window of light above, a small one below"""
    h, w = D.shape
    for k in range(q.shape[0]):
        cx, cy, r, d, l = q[k, 0], q[k, 1], q[k, 2], q[k, 3], q[k, 4]
        m = int(r) + 2
        for y in range(max(0, int(cy) - m), min(h, int(cy) + m + 2)):
            for x in range(max(0, int(cx) - m), min(w, int(cx) + m + 2)):
                if D[y, x] < d:
                    continue
                u, v = (x - cx) / r, (y - cy) / r
                e = math.sqrt(u * u + v * v)
                a = min(1.0, max(0.0, (1 - e) * r * .8 + .5))
                if a <= 0:
                    continue
                rim = math.exp(-((e - .90) / .11) ** 2) * (.55 - .45 * v)
                hi = math.exp(-((u + .32) ** 2 + (v + .42) ** 2) / .035) * 1.7 + .55 * math.exp(-((u - .30) ** 2 + (v - .48) ** 2) / .05)
                for c in range(3):
                    img[y, x, c] = img[y, x, c] * (1 - a * .10) + a * l * q[k, 5 + c] * (.05 + rim + hi)


SURF = tuple(S.Proj(P.LIFT).eye + 14 * (lambda p, x, y: p.f + p.r * (x - W / 2) / p.k - p.u * (y - H / 2) / p.k)(S.Proj(P.LIFT), 812, 560))      # the last light of the surface, seen from the bottom
SN = np.random.default_rng(77)
SNOW = np.c_[SN.uniform(0, 1, (5200, 3)), SN.uniform(.4, 1.0, 5200), SN.uniform(0, 6.28, 5200)]
BOX = v3(16, 15, 15)


def snow(t, pr, amb, lampp, lcol):
    c = pr.eye + pr.f * 9.0
    p = SNOW[:, :3] * BOX + np.c_[.25 * np.sin(t * .5 + SNOW[:, 4]), .2 * np.cos(t * .43 + SNOW[:, 4] * 2), -.16 * t * SNOW[:, 3]]
    p = c + (p - c + BOX / 2) % BOX - BOX / 2
    x, y, z = pr(p)
    d = np.linalg.norm(p - pr.eye, axis=1)
    ok = (z > .8) & (x > -40) & (x < W + 40) & (y > -40) & (y < H + 40)
    p, x, y, z, d, s = p[ok], x[ok], y[ok], z[ok], d[ok], SNOW[ok, 3]
    foc = np.linalg.norm(pr.target - pr.eye)
    r = np.maximum(.9, .010 * s * pr.k / z) + np.abs(1 / z - 1 / foc) * pr.k * .030      # out of focus when near
    r = np.minimum(r, 26)
    e = np.minimum(1, (1.5 / r) ** 1.5) * s
    l = np.linalg.norm(p - lampp, axis=1)
    warm = np.minimum(3.0, 1 / (.10 + l * l))
    col = amb[None] * e[:, None] + lcol[None] * (warm * e)[:, None]
    return np.c_[x, y, r, d, col].astype(np.float32)


def _bubble_events():
    """(start, place, number, spread, size)"""
    ev = [(P.LIFT - .05, None, 46, .30, .050)]          # they go up with the light
    for m in S.G:
        b, i = S.at(m["b"]), m["i"]
        if m["cap"]:
            ev.append((m["t"] - .25, b + (0, 0, .5), 26 if i != 20 else 60, .34, .040 if i != 20 else .060))
        elif i >= 20:
            ev.append((m["t"] - .05, b + (0, 0, .1), 7, .36, .034))
    ev.append((P.LAND[21] - .45, S.at(chess.H7) + (.2, -.2, .9), 60, .40, .055))
    ev += [(P.OPEN - .05 + k * .06, np.array((x, 9.4, ZT)), 16, .5, .055) for k, x in enumerate((1.4, 6.6, 3.6, -.2, 8.4))]
    return ev


def _bubble_list():
    g, out = np.random.default_rng(12), []
    for t0, p, n, sp, sz in _bubble_events():
        for _ in range(n):
            s = t0 + g.exponential(.16)
            q = S.lamp(P.LIFT + g.uniform(0, 1.5))[0] - (0, .1, .3) if p is None else p
            if p is None:
                s = P.LIFT + g.uniform(-.1, 1.7)
                q = S.lamp(s)[0] - (0, .1, .25)
            out.append((s, *(q + g.normal(0, sp * .5, 3)), sz * g.uniform(.35, 1.15), g.uniform(1.3, 2.3), g.uniform(0, 6.28), g.uniform(1.5, 3.6)))
    t = 19.9
    while t < 27:                                       # her trail
        q, _, _ = S.queen_falls(t)
        out.append((t, *(q + g.normal(0, .16, 3) + (0, 0, .5)), g.uniform(.012, .040), g.uniform(1.2, 2.0), g.uniform(0, 6.28), 3.0))
        t += .045
    for k in range(260):                                # a few thin strings of pearls beside the stairs
        x, y = ((-.8, 6.3), (8.85, 3.4), (-.75, 1.2), (8.9, 8.6))[k % 4]
        out.append((g.uniform(-4, P.DUR), x + g.normal(0, .06), y + g.normal(0, .06), max(0, math.floor(y)) * R + .3, g.uniform(.012, .030), g.uniform(1.2, 1.7), g.uniform(0, 6.28), 5.0))
    return np.array(out)


BUB = None


def bubble_rows(t, pr, amb, lampp, lcol):
    global BUB
    if BUB is None:
        BUB = _bubble_list()
    a = t - BUB[:, 0]
    q = BUB[(a > 0) & (a < BUB[:, 7])]
    if not len(q):
        return np.zeros((0, 8), np.float32)
    a = t - q[:, 0]
    r = q[:, 4]
    p = q[:, 1:4] + np.c_[(.10 * np.sin(a * 7 + q[:, 6])) * np.minimum(1, a * 2), .06 * np.cos(a * 6 + q[:, 6]) - .10 * a, q[:, 5] * (a - .18 * (1 - np.exp(-a / .18)))]
    x, y, z = pr(p)
    px = r * pr.k / z * np.minimum(1, a / .10)
    d = np.linalg.norm(p - pr.eye, axis=1)
    l = np.linalg.norm(p - lampp, axis=1)
    fade = np.minimum(1, (q[:, 7] - a) / .5)
    col = amb[None] * 1.0 + lcol[None] * np.minimum(2.2, 1 / (.15 + l * l))[:, None]
    ok = (z > .5) & (px > .7)
    return np.c_[x, y, px, d, fade, col][ok].astype(np.float32)


# ================================================================================================================ words
F_ = skia.Typeface.MakeFromFile(str(P.ROOT / "edits/the-deep/fonts/Marcellus-Regular.ttf"))


def words(t):
    """rgba float layer (premultiplied) or None"""
    items = []
    for a, b, ls in P.WORDS:
        if not a <= t < b:
            continue
        i = clamp((t - a) / .38) if a > 0 else 1.0
        o = clamp((b - t) / .30) if b < P.DUR else 1.0
        for k, l in enumerate(ls):
            q = clamp((t - a - .16 * k) / .42) if a > 0 else 1.0
            y = 288 + 108 * k if len(ls) > 1 else 330
            items.append((l, (112 if "safe" in ls[0] else 100) if len(ls) > 1 else (150 if l == "mate." else 116), y + 26 * (1 - smooth(q)) - 14 * (1 - o), smooth(q) * smooth(o), 1.5 + 0 * i))
    small = []
    if P.SAC + .9 < t < 46.3:
        z = S.king(t)[0][1] - .5
        m = float(np.interp(z, range(8), [math.log(v) for v in P.METRES]))
        m = math.exp(m)
        m = int(round(m) if m < 100 else round(m / 10) * 10 if m < 1000 else round(m / 5) * 5)
        small.append((("\u2212" + f"{m:,}".replace(",", " ") + " m"), 46, 540, 178, smooth((t - P.SAC - .9) / .5) * smooth((46.3 - t) / .4) * .92))
    c0 = 48.1 if P.WORDS[0][0] < 1 else 47.5
    if t > c0:
        a = smooth((t - c0) / .7)
        small += [("ed. lasker \u2013 thomas, london 1912", 46, 540, 494, a * .95), ("CamefromXegave", 54, 540, 562, a)]
    if not items and not small:
        return None
    top = 640
    s = skia.Surface(W * 2, top * 2)                     # twice the size: smoother letters
    c = s.getCanvas()
    c.clear(0)
    c.scale(2, 2)
    for l, z, y, al, st in items:
        put(c, l, z, 540, y, al, st)
    for l, z, x, y, al in small:
        put(c, l, z, x, y, al, .6, .04)
    a = cv2.resize(s.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType), (W, top), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    if top < H:
        a = np.concatenate([a, np.zeros((H - top, W, 4), np.float32)])
    return a


def put(c, l, z, x, y, al, stroke, track=.0):
    f = skia.Font(F_, z)
    f.setEdging(skia.Font.Edging.kAntiAlias)
    f.setSubpixel(True)
    g = f.textToGlyphs(l)
    w = np.array(f.getWidths(g)) + track * z
    x0 = x - (w.sum() - track * z) / 2
    p = [skia.Point(float(x0 + v), float(y)) for v in np.r_[0, np.cumsum(w)[:-1]]]
    b = skia.TextBlob.MakeFromPosText(l, p, f)
    sh = skia.Paint(AntiAlias=True, Color=skia.Color4f(0, .03, .06, .70 * al), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, z * .20))
    c.drawTextBlob(b, 0, 3, sh)
    c.drawTextBlob(b, 0, 3, sh)
    c.drawTextBlob(b, 0, 0, skia.Paint(AntiAlias=True, Color=skia.Color4f(.97, 1.0, .985, al), Style=skia.Paint.kStrokeAndFill_Style, StrokeWidth=stroke))


# ================================================================================================================ one frame
@nb.njit(cache=True, fastmath=True)
def tone(x, e, vig, out, grain, ga):
    h, w = x.shape[:2]
    for i in range(h):
        for j in range(w):
            k = e * vig[i, j]
            r, g, b = x[i, j, 0] * k, x[i, j, 1] * k, x[i, j, 2] * k
            m = max(r, g, b, 1e-6)
            t = m / (1 + m * .0)
            if m > .55:
                t = .55 + .45 * (1 - math.exp(-(m - .55) / .62))
            s = t / m
            d = min(.65, max(0.0, (m - 1.0) / 5))
            n = grain[i % 512, j % 512] * ga
            for c in range(3):
                v = (r if c == 0 else g if c == 1 else b) * s
                v = max(0.0, v * (1 - d) + d * t)
                v = v * 12.92 if v <= .0031308 else 1.055 * v ** (1 / 2.4) - .055
                v = v + .30 * v * (1 - v) * (v - .40)
                out[i, j, c] = min(255.0, max(0.0, (v + n * (1.2 - v)) * 255 + .5))


yy, xx = np.mgrid[:H, :W].astype(np.float32)
VIG = 1 - .30 * np.clip(np.hypot((xx - W / 2) / (W * .78), (yy - H * .52) / (H * .70)), 0, 1.3) ** 2.4
GR = cv2.GaussianBlur(np.random.default_rng(1).normal(0, 1, (4, 512, 512)).astype(np.float32).transpose(1, 2, 0), (0, 0), .6)
JIT = np.random.default_rng(2).uniform(0, 1, (64, 64)).astype(np.float32)


VEIL = np.clip((520 - yy) / 300, 0, 1)[..., None] ** 1.2


def veil(t):
    """the water above grows dark while a line stands there"""
    v = 0.0
    for a, b, ls in P.WORDS:
        if a > 5 and a - .35 <= t < b:
            v = smooth((t - a + .35) / .5) * (smooth((b - t) / .4) if b < P.DUR else 1) * (.62 if t < 23 else .80)
    return v


def flash(t):
    """light that goes out from the place of a blow: strength, x, y, z"""
    for a, q, k in ((P.SAC, chess.H7, 1.0), (P.MATE + .85, chess.G1, .35)):
        if a - .03 <= t < a + 2.2:
            return (k * smooth((t - a + .03) / .06) * math.exp(-(t - a) * 1.9), *(S.at(q) + (0, 0, .7)))
    return 0.0, 0.0, 0.0, 0.0


WAVES = ((P.OPEN, None, 10.0), (P.SAC, chess.H7, 13.0), (P.KICK(1), chess.H7, 6.0), (P.FALL, chess.H4, 9.0), (P.MATE + .1, chess.G1, 8.0))


@nb.njit(cache=True, fastmath=True)
def ripple(src, dst, cx, cy, r, w, a):
    """a pressure wave: the picture bends where it passes"""
    h, wd = src.shape[:2]
    for y in range(h):
        for x in range(wd):
            dx, dy = x - cx, y - cy
            d = math.sqrt(dx * dx + dy * dy) + 1e-3
            e = (d - r) / w
            if abs(e) > 3:
                for c in range(3):
                    dst[y, x, c] = src[y, x, c]
                continue
            g = math.exp(-e * e) * a
            sx, sy = min(max(x - dx / d * g * e * 1.6, 0.0), wd - 1.01), min(max(y - dy / d * g * e * 1.6, 0.0), h - 1.01)
            i, j = int(sx), int(sy)
            fx, fy = sx - i, sy - j
            l = 1 + .012 * g * (-e if e < 0 else -.3 * e)
            for c in range(3):
                dst[y, x, c] = l * ((src[j, i, c] * (1 - fx) + src[j, i + 1, c] * fx) * (1 - fy) + (src[j + 1, i, c] * (1 - fx) + src[j + 1, i + 1, c] * fx) * fy)


def cells(t):
    """squares from and to, then what holds him at the end"""
    c = np.zeros((8, 8, 3), np.float32)
    n = sum(1 for m in S.G if t >= m["t"] - S.glide(m) * .85)
    aqua, amber = v3(.10, .62, .70), v3(.95, .42, .10)
    for m, new in ((S.G[n - 1], 1), (S.G[n - 2], 0)) if n > 1 else ((S.G[0], 1),) if n else ():
        if t < S.SWAP:
            break
        u = smooth((t - m["t"] + S.glide(m) * .85) / .3) if new else 1 - smooth((t - S.G[n - 1]["t"] + S.glide(S.G[n - 1]) * .85) / .25)
        w = aqua if m["piece"].isupper() else amber
        for q, k in ((m["a"], .42), (m["b"], .80)):
            c[chess.square_rank(q), chess.square_file(q)] += w * u * k
    if t >= P.MATE - .25 or t < S.SWAP:
        c[:] = 0
        k = 1 - smooth((t - 46.0) / 1.2) * .65 if t > S.SWAP else .35 * (1 - smooth((t - P.LIFT) / .6))
        run = -5 if t < S.SWAP else P.MATE + .15          # her rook's light runs along the last step
        for i, q in enumerate(("a1", "b1", "c1", "d1", "e1", "f1", "g1")):
            v = chess.parse_square(q)
            u = smooth((t - run - .10 * i) / .22)
            c[chess.square_rank(v), chess.square_file(v)] = (v3(.12, .95, 1.10) if q != "g1" else v3(1.3, .50, .10)) * u * k
        for i, q in enumerate(("h1", "h2", "g2", "f2")):
            v = chess.parse_square(q)
            c[chess.square_rank(v), chess.square_file(v)] = v3(.10, .55, .95) * smooth((t - run - 1.15 - .16 * i) / .3) * k * .8
    return c


def look(t):
    """all that changes with depth"""
    s = S.light(t)["sink"]
    k = np.array((0, .14, .28, .43, .57, .71, .86, 1.0))
    f = lambda *v: float(np.interp(s, k, v))
    g = lambda *v: np.array([np.interp(s, k, [q[c] for q in v]) for c in range(3)], np.float32)
    o = dict(
        w=g((.016, .165, .235), (.013, .140, .225), (.008, .095, .200), (.004, .050, .150), (.005, .026, .100), (.006, .014, .060), (.002, .010, .034), (.0012, .0085, .024)),
        rays=f(.36, .34, .26, .15, .03, 0, 0, 0), shaft=f(.9, .9, .9, .8, .6, .4, .3, .2), caus=f(.95, .85, .60, .34, .12, 0, 0, 0), biok=f(.05, .25, .55, .95, 1.4, 1.7, 1.9, 2.0),
        lampg=f(.010, .018, .032, .052, .068, .070, .070, .070), e=f(1.70, 1.70, 1.70, 1.72, 1.80, 2.08, 2.42, 2.62), edge=f(.62, .60, .45, .25, .10, 0, 0, 0), rimk=f(.95, .92, .66, .44, .30, .22, .19, .18), pit=f(.60, .55, .50, .45, .36, .24, .15, .12), sink=s)
    if S.SWAP <= t < P.SAC:                             # light before the sound opens, and after
        u = smooth((t - P.TOPT + .75) / .9) * .78 + .22 * smooth((t - P.OPEN + .12) / .35)
        fl = math.exp(-(t - P.OPEN) * 1.7) * smooth((t - P.OPEN + .1) / .12) if t > P.OPEN - .1 else 0
        o["w"] = o["w"] * (.10 + .90 * u) * (1 + .55 * fl)
        o["shaft"] = o["shaft"] * (.55 + .45 * u) + .9 * fl
        o["caus"] *= .45 + .55 * u + .5 * fl
        o["rays"] = o["rays"] * (.75 * u ** 3 + .25 * smooth((t - P.OPEN + .1) / .4)) + .75 * fl
        o["gain"] = v3(1, 1, 1) * (.03 + .97 * u) * (1 + .22 * fl) * (v3(.50, .80, .92) * (1 - u) + u)
        o["biok"] = .05 + .8 * (1 - u)
        o["lampg"] = lerp(.055, o["lampg"], smooth((t - S.SWAP) / (P.TOPT - S.SWAP)))
    elif t < S.SWAP:
        u = 1 - smooth((t - P.LIFT - .05) / (S.SWAP - P.LIFT - .10))
        o["gain"] = v3(1, 1, 1) * (.02 + .98 * u)
        o["biok"] *= .1 + .9 * u
        o["w"] = o["w"] * (.4 + .6 * u)
    else:                                               # on the falling bass at 29.1 the last sunlight goes out
        k = 1 - .30 * smooth((t - P.FALL) / 1.5) * (1 - smooth((t - 36) / 5))
        o["gain"] = v3(k * .94, k * .97, k * 1.02) if t > P.FALL else v3(1, 1, 1)
        o["w"] = o["w"] * k
    return o


def frame(t, src, size=(W, H)):
    textures()
    rgb, D, A = src
    o = look(t)
    rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_CUBIC)
    np.maximum(rgb, 0, out=rgb)
    D = cv2.resize(D, (W, H), interpolation=cv2.INTER_LINEAR)
    A = cv2.resize(A, (W, H), interpolation=cv2.INTER_LINEAR)
    pr = S.Proj(t)
    lp, lf = S.lamp(t)
    deep = o["sink"]
    zref = lerp(ZT, S.slow_king(max(t, 3))[2] + 1.3, smooth(deep * 2.2)) if t >= S.SWAP else 1.9
    foc = np.linalg.norm(pr.target - pr.eye)
    d0 = foc * (.86 if foc > 9 else .62)
    sig = v3(.105, .060, .050) * (1 + .5 * deep)
    lcol = v3(1.0, .43, .12) * (o["lampg"] * lf * (1.0 if not P.LIFT < t < P.TOPT else 1.0 + .5 * math.sin(math.pi * (t - P.LIFT) / (P.TOPT - P.LIFT))))
    far = v3(.08, .50, .80) * .62 if foc < 9 else v3(0, 0, 0)
    far = far * (o["gain"][1] if t < S.SWAP else smooth((9 - foc) / 2.0))
    sd = np.array(SURF) - pr.eye
    sd /= np.linalg.norm(sd)
    q = 4
    Hz = np.zeros((H // q, W // q, 6), np.float32)
    f32 = lambda v: np.asarray(v, np.float32)
    haze(Hz, cv2.resize(D, (W // q, H // q), interpolation=cv2.INTER_NEAREST), f32(pr.eye), f32(pr.f), f32(pr.r), f32(pr.u), pr.k / q, CB, t, d0, sig, sig * 1.9, v3(.42, .20, .15), o["w"], o["w"] * .10 + v3(.001, .003, .008), zref, o["shaft"], f32(lp), lcol, f32(sd), far, 9, JIT, o["rays"], .62, -.55)
    Hz = cv2.GaussianBlur(Hz, (0, 0), 1.6)
    rgb *= o["gain"]
    solid(rgb, D, A, Hz, CA, f32(pr.eye), f32(pr.f), f32(pr.r), f32(pr.u), pr.k, t, zref, v3(.150, .072, .050) * (1 + .7 * deep), o["caus"], v3(.09, .74, 1.0), o["biok"], cells(t) * (.55 + .8 * smooth(deep * 2)), f32(lp), 1.0, o["pit"], o["edge"], o["rimk"], *flash(t))
    amb = o["w"] * 2.0 + v3(.004, .012, .02)
    dots(rgb, D, snow(t, pr, amb * .55, lp, lcol * 6))
    b = bubble_rows(t, pr, amb * 2.6 + v3(.02, .05, .06), lp, lcol * 14)
    if len(b):
        bubbles(rgb, D, b)
    # the flame itself while it is on its way, and its shine
    if P.LIFT < t < P.TOPT + .2:
        x, y, z = pr(lp)
        a = smooth((P.TOPT + .2 - t) / .3)
        dots(rgb, D * 0 + 99, np.array([[x, y, .060 * pr.k / z, 0, 2.6 * a, 1.35 * a, .42 * a]], np.float32))
    for a, q, k in WAVES:
        if a <= t < a + 1.15:
            u = t - a
            x, y = (540.0, -260.0) if q is None else pr(S.at(q) + (0, 0, .5))[:2]
            dst = np.empty_like(rgb)
            ripple(rgb, dst, float(x), float(y), 60 + 1750 * u ** .8, 70 + 120 * u, k * (1 - u / 1.15) ** 1.3 * min(1, u / .05))
            rgb = dst
    # glow
    s1 = cv2.resize(rgb, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    br = np.maximum(s1 - .62, 0) * .8 + .050 * s1
    g1, g2 = cv2.GaussianBlur(br, (0, 0), 3.0), cv2.GaussianBlur(cv2.resize(br, (W // 16, H // 16), interpolation=cv2.INTER_AREA), (0, 0), 4.0)
    rgb += .42 * cv2.resize(g1, (W, H), interpolation=cv2.INTER_LINEAR) + .55 * cv2.resize(g2, (W, H), interpolation=cv2.INTER_CUBIC)
    out = np.zeros((H, W, 3), np.float32)
    n = int(t * P.FPS + .5)
    tone(rgb, o["e"], VIG, out, np.roll(GR[..., n % 4], (n * 97 % 512, n * 211 % 512), (0, 1)).copy(), .010)
    w = words(t)
    v = veil(t)
    if v > 0:
        out *= 1 - v * VEIL
    if w is not None:
        out = out * (1 - w[..., 3:]) + w[..., :3] * w[..., 3:] * 255
    if size != (W, H):
        out = cv2.resize(out, size, interpolation=cv2.INTER_AREA)
    return np.clip(out, 0, 255).astype(np.uint8)


# ================================================================================================================ the film
class Material:
    """the rendered pictures of one version, a few kept in memory"""
    def __init__(s, hook):
        s.dirs, s.map, s.mem = [], {}, {}
        for n in ("a", "b") if hook == "b" else ("a",):
            d = P.BUILD / (os.environ.get("TD_SET", "exr") + "_" + n)
            s.map.update({int(k): d / f"{v:04d}.exr" for k, v in json.loads((d / "same.json").read_text()).items()})

    def __call__(s, i):
        p = s.map[i]
        if p not in s.mem:
            if len(s.mem) > 5:
                s.mem.pop(next(iter(s.mem)))
            a, d, m = exr(p)
            k = np.ones((3, 3), np.uint8)                # a pixel on an edge is half this, half that: it goes with what is in front
            lo, hi = cv2.erode(d, k), cv2.dilate(d, k)
            f = np.where(hi - lo > .22, lo, d)
            s.mem[p] = np.concatenate([a, f[..., None], m, cv2.medianBlur(d, 5)[..., None]], -1)      # median: no holes in the joints.astype(np.float32)
        return s.mem[p]

    def at(s, t):
        import warp
        n = warp.shutter(t)
        q = warp.between(s, t, .5 / P.FPS, n)
        return q[..., :3].copy(), q[..., 7].copy(), q[..., 4:7].copy()


STEP = 60


def pieces(name):
    a0, a1 = P.VERSIONS[name][:2]
    return [a0] * (a0 % STEP > 0) + list(range(math.ceil(a0 / STEP) * STEP, a1, STEP))


def shared(name, a):
    return name == "b" and a >= 120 or name == "short" and 660 <= a < 1380


def film(name, mode, part, only=None):
    """pieces of 60 frames, each encoded at once; a finished piece is kept"""
    a0, a1, P.WORDS, S.HOOK = P.VERSIONS[name]
    d = P.BUILD / (os.environ.get("TD_SET", "") + mode) / name
    d.mkdir(parents=True, exist_ok=True)
    i0, n0 = part
    small = mode == "preview"
    todo = [a for k, a in enumerate(pieces(name)) if k % n0 == i0 - 1 and not (d / f"{a:04d}.mkv").exists() and (only is None or only[0] <= a < only[1])]
    for a in [a for a in todo if shared(name, a)]:       # the same pictures as in the long film
        os.link(P.BUILD / (os.environ.get("TD_SET", "") + mode) / "a" / f"{a:04d}.mkv", d / f"{a:04d}.mkv")
        todo.remove(a)
    if not todo:
        return
    M, n, t0 = Material(S.HOOK), 0, time.time()
    w, h = (W // 2, H // 2) if small else (W, H)
    for a in todo:
        tmp = d / f"{a:04d}.part.mkv"
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(P.FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-threads", "1", "-crf", "20" if small else "14",
                               "-preset", "medium", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", str(tmp)], stdin=subprocess.PIPE)
        for i in range(a, min(a1, (a // STEP + 1) * STEP)):
            ff.stdin.write(frame(i / P.FPS, M.at(i / P.FPS), (w, h)).tobytes())
            n += 1
        ff.stdin.close()
        assert ff.wait() == 0
        tmp.rename(d / f"{a:04d}.mkv")
        print("COMP", time.strftime("%H:%M:%S"), name, a, "%.2f s a frame" % ((time.time() - t0) / n), flush=True)


def encode(name, mode):
    a0, a1 = P.VERSIONS[name][:2]
    d = P.BUILD / (os.environ.get("TD_SET", "") + mode) / name
    (d / "list.txt").write_text("".join(f"file '{a:04d}.mkv'\n" for a in pieces(name)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-i", str(d / "list.txt"), "-vf", f"setpts=N/({P.FPS}*TB)", "-r", str(P.FPS), "-c:v", "libx264", "-threads", "3", "-crf", "18" if mode == "final" else "21", "-preset", "slow", "-pix_fmt", "yuv420p",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-video_track_timescale", "15360", "-movflags", "+faststart", str(P.BUILD / (os.environ.get("TD_SET", "") + f"{mode}_{name}_v.mp4"))], check=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "still":                                  # still seconds [sheet] [version]
        P.WORDS, S.HOOK = P.VERSIONS[(sys.argv + ["a"] * 9)[4]][2:]
        ims = []
        for q in sys.argv[2].split(","):
            t0 = time.time()
            ims.append(frame(float(q), exr(EXR / f"test_{float(q):.2f}.exr")))
            print(q, "%.1f s" % (time.time() - t0), flush=True)
            cv2.imwrite(str(P.BUILD / f"still_{float(q):.2f}.png"), ims[-1][..., ::-1])
        cv2.imwrite(str(P.BUILD / ((sys.argv + ["stills"] * 3)[3] + ".jpg")), np.hstack([cv2.resize(i, (540, 960), interpolation=cv2.INTER_AREA) for i in ims])[..., ::-1], [1, 92])
    elif cmd == "encode":                               # encode a|b|short preview|final
        encode(sys.argv[2], sys.argv[3])
    else:                                               # preview|final a|b|short i/n [from-to]
        film(sys.argv[2], cmd, tuple(int(v) for v in sys.argv[3].split("/")), tuple(int(v) for v in sys.argv[4].split("-")) if len(sys.argv) > 4 else None)
