"""The winter air: mist, falling snow, the fire and its glow, sparks, breath, glitter, snow that is thrown up, words. Works on the pictures of render.py.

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
def haze(out, D, eye, F, Rr, U, K, CB, t, d0, sig, asc, kap, wcol, floor_, zref, shaft, lamp, lcol, fire, fcol, sdir, scol, steps, jit, rays, vx, vy):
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
            if D[y, x] > 45:                             # the night: darker upwards, the moon with its ring
                up = max(0.0, dz)
                for c in range(3):
                    out[y, x, c] = scol[c] * (.35 + 1.1 * math.exp(-up * 3.2))
                a = math.acos(min(1.0, max(-1.0, dx * sdir[0] + dy * sdir[1] + dz * sdir[2])))
                g = 1.5 / (1 + math.exp((a - .042) * 420)) * (.82 + .18 * tex(CB, .2, dx * 3, dz * 3)) + .16 * math.exp(-a / .05) + .05 * math.exp(-a / .22)
                out[y, x, 0] += g * .72
                out[y, x, 1] += g * .86
                out[y, x, 2] += g * 1.0
                for c in range(3):
                    out[y, x, 3 + c] = 0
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
            # fire and flame: light scattered on the way, closed form
            for k in range(2):
                q0, q1, q2 = (lamp[0], lamp[1], lamp[2]) if k == 0 else (fire[0], fire[1], fire[2])
                lx, ly, lz = q0 - eye[0], q1 - eye[1], q2 - eye[2]
                b = lx * dx + ly * dy + lz * dz
                hh = math.sqrt(max(1e-6, lx * lx + ly * ly + lz * lz - b * b) + (.035 if k == 0 else .30))
                I = (math.atan((D_ - b) / hh) + math.atan(b / hh)) / hh
                I *= (math.exp(-hh * 1.6) + .06 * math.exp(-hh * .35)) if k == 0 else (math.exp(-hh * .55) + .10 * math.exp(-hh * .13))
                for c in range(3):
                    out[y, x, c] += (lcol[c] if k == 0 else fcol[c]) * I


@nb.njit(cache=True, fastmath=True)
def solid(img, D, A, Hz, CA, eye, F, Rr, U, K, t, zref, kap2, caus, bio, biok, cells, lamp, warm, pit, edge, rimk, fire, flick, flash, fx_, fy_, fz_):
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
                    img[y, x, 0] += q * .34
                    img[y, x, 1] += q * .60
                    img[y, x, 2] += q * 1.0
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
                if seam > .25:                           # a crystal here and there throws the light back
                    e = max(.011, d / K * 1.25)
                    a_, b_, c_ = math.floor(px / e), math.floor(py / e), math.floor(pz / e)
                    q = math.sin(a_ * 12.9898 + b_ * 78.233 + c_ * 37.719) * 43758.5453
                    q -= math.floor(q)
                    if q > .9885:
                        q2 = math.sin(a_ * 39.3 + b_ * 11.1 + c_ * 83.7) * 9631.7
                        tw = max(0.0, math.sin((q2 - math.floor(q2)) * 6.283 + t * (1.1 + 1.6 * (q - .9885) / .0115) + (px + py) * 1.7)) ** 4
                        l = max(img[y, x, 0], img[y, x, 1], img[y, x, 2])
                        for c in range(3):
                            img[y, x, c] += seam * biok * tw * (img[y, x, c] * 2.2 + .22 * l + .012)
                q = flick * math.exp(-((px - fire[0]) ** 2 + (py - fire[1]) ** 2 + (pz - fire[2]) ** 2) / 55)
                img[y, x, 0] *= 1 + q
                img[y, x, 1] *= 1 + q * .8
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


MOON = tuple((lambda p, x, y: p.f + p.r * (x - W / 2) / p.k - p.u * (y - H / 2) / p.k)(S.Proj(P.DUR - .1), 250, 640))    # it stands over the stairs in the last picture
SN = np.random.default_rng(77)
SNOW = np.c_[SN.uniform(0, 1, (5200, 3)), SN.uniform(.4, 1.0, 5200), SN.uniform(0, 6.28, 5200)]
BOX = v3(16, 15, 13)


def snow(t, pr, amb, fcol):
    """falling snow, sharp in the plane of the board, soft before it; near the fire it glows and is gone"""
    c = pr.eye + pr.f * 9.0
    s, ph = SNOW[:, 3], SNOW[:, 4]
    p = SNOW[:, :3] * BOX + np.c_[.35 * np.sin(t * .8 + ph) + .22 * t, .3 * np.cos(t * .7 + ph * 2) - .10 * t, -(.75 + .65 * s) * t]
    p = c + (p - c + BOX / 2) % BOX - BOX / 2
    x, y, z = pr(p)
    d = np.linalg.norm(p - pr.eye, axis=1)
    l = np.linalg.norm(p - S.FIRE, axis=1)
    ok = (z > 1.0) & (x > -40) & (x < W + 40) & (y > -40) & (y < H + 40) & (l > 1.5)
    p, x, y, z, d, s, l = p[ok], x[ok], y[ok], z[ok], d[ok], s[ok], l[ok]
    foc = np.linalg.norm(pr.target - pr.eye)
    r = np.maximum(1.0, .0145 * s * pr.k / z) + np.abs(1 / z - 1 / foc) * pr.k * .028
    r = np.minimum(r, 24)
    e = np.minimum(1, (1.9 / r) ** 1.6) * s
    warm = 1 / (.4 + .16 * l * l)
    return np.c_[x, y, r, d, amb[None] * e[:, None] + fcol[None] * (warm * e)[:, None]].astype(np.float32)


def _events():
    """snow that is thrown up: (start, place, number, speed, size, ring)"""
    ev = []
    for m in S.G:
        b, i = S.at(m["b"]), m["i"]
        ev.append((m["t"] - .03, b + (0, 0, .03), 16 if i < 20 else 34, .55 if i < 20 else .8, .016, .30))
        if m["cap"]:
            ev.append((m["t"] - .26, b + (0, 0, .55), 60 if i < 20 else 130, .9, .026, .18))
    for m in S.G[20:]:                                  # at every check some snow slides off his hat
        if m["check"] is not None:
            ev.append((m["t"] + .02, S.at(m["check"]) + (0, -.05, 1.62), 46, .55, .024, .30))
    ev += [(P.SAC, S.at(chess.H7) + (0, 0, .1), 90, 1.7, .022, .35), (P.LAND[21] - .28, S.at(chess.H7) + (0, 0, .8), 150, 1.3, .034, .22)]
    ev += [(P.MATE, S.G1 + (0, 0, 1.75), 26, .4, .016, .25), (P.OPEN, np.array((4.0, 9.4, 8 * R + .4)), 260, 2.0, .030, 3.6)]
    return ev


def _thrown():
    g, out = np.random.default_rng(12), []
    for t0, p, n, v, sz, ring in _events():
        for _ in range(n):
            a, r = g.uniform(0, 6.283), ring * g.uniform(.6, 1.1)
            k = v * g.uniform(.25, 1.0)
            out.append((t0 + g.uniform(0, .05), p[0] + r * math.cos(a), p[1] + r * math.sin(a), p[2] + g.uniform(0, .35) * (ring < .25), k * math.cos(a), k * math.sin(a), k * g.uniform(.5, 1.6), sz * g.uniform(.4, 1.1), g.uniform(.5, 1.1)))
    return np.array(out)


THROWN = None


def thrown(t, pr, amb, fcol):
    global THROWN
    if THROWN is None:
        THROWN = _thrown()
    a = t - THROWN[:, 0]
    q = THROWN[(a > 0) & (a < THROWN[:, 8])]
    if not len(q):
        return np.zeros((0, 7), np.float32)
    a = (t - q[:, 0])[:, None]
    p = q[:, 1:4] + q[:, 4:7] * (1 - np.exp(-2.2 * a)) / 2.2 - np.c_[a * 0, a * 0, 1.5 * a * a]
    x, y, z = pr(p)
    r = np.maximum(.9, q[:, 7] * pr.k / z)
    d = np.linalg.norm(p - pr.eye, axis=1) - .1
    l = np.linalg.norm(p - S.FIRE, axis=1)
    f = np.minimum(1, (q[:, 8] - a[:, 0]) / .3)[:, None]
    ok = z > .5
    return np.c_[x, y, r, d, (amb[None] * .8 + fcol[None] / (.4 + .16 * l * l)[:, None]) * f][ok].astype(np.float32)


EM = np.random.default_rng(5).uniform(0, 1, (190, 8))


def sparks(t, pr, k, at=None):
    """glowing specks that rise from the fire and die"""
    life = 1.1 + 2.0 * EM[:, 0]
    a = (t / life + EM[:, 1]) % 1.0 * life
    n = np.floor(t / life + EM[:, 1])
    j = (np.sin(n * 12.9 + EM[:, 2] * 78.2) * 437.5) % 1.0
    ang, rr = 6.283 * EM[:, 3] + n, .30 * EM[:, 4]
    p = (S.FIRE if at is None else at) + np.c_[rr * np.cos(ang) + .25 * np.sin(a * 2.6 + 9 * j) * a, rr * np.sin(ang) * .8 + .20 * np.cos(a * 2.2 + 7 * j) * a + .12 * a, -.35 + (1.0 + 1.1 * EM[:, 5]) * a]
    x, y, z = pr(p)
    b = np.clip(1 - a / life, 0, 1) ** 1.2 * (.6 + .4 * np.sin(t * 17 + 40 * j)) * np.minimum(1, a / .12) * k
    r = np.clip((.007 + .008 * EM[:, 6]) * pr.k / z, .9, 9)
    ok = z > .5
    return np.c_[x, y, r, np.linalg.norm(p - pr.eye, axis=1), 3.0 * b, 1.05 * b, .20 * b][ok].astype(np.float32)


def breath(t, pr, amb):
    """he breathes: little clouds that drift off"""
    m, c, _ = S.melt(t)
    if c > .05:
        return np.zeros((0, 7), np.float32)
    out = []
    T = 2.65
    p0, _ = S.king(t) if t >= S.SWAP else (S.G1, 0)
    for n in range(int(t / T) - 1, int(t / T) + 1):
        a = t - n * T
        if 0 < a < 2.4:
            g = np.random.default_rng(n + 50)
            for _ in range(16):
                q = p0 + (0, -.42, 1.30) + np.array((g.normal(0, .05) + .10 * a, -.28 * (1 - math.exp(-a * 2)) + g.normal(0, .06) * (1 + a), .16 * a + g.normal(0, .05) * (1 + a)))
                x, y, z = pr(q)
                k = min(1, a / .25) * (1 - a / 2.4) ** 1.5 * (1 - .6 * m)
                out.append((x, y, (.05 + .13 * a) * pr.k / z, np.linalg.norm(q - pr.eye) - .3, *(amb * .085 * k)))
    return np.array(out, np.float32).reshape(-1, 7)


STARS = np.random.default_rng(9)
STARS = np.c_[STARS.uniform(-1.2, 1.2, 900), STARS.uniform(.10, 1.3, 900), STARS.uniform(.1, 1, 900) ** 3, STARS.uniform(0, 6.28, 900)]


def stars(t, pr):
    d = np.c_[np.sin(STARS[:, 0]) * np.cos(STARS[:, 1]), np.cos(STARS[:, 0]) * np.cos(STARS[:, 1]), np.sin(STARS[:, 1])]
    x, y, z = pr(pr.eye + d * 58)
    b = STARS[:, 2] * (.7 + .3 * np.sin(t * 2.3 + STARS[:, 3])) * .55
    ok = z > 1
    return np.c_[x, y, .8 + .7 * STARS[:, 2], x * 0 + 46, b * .85, b * .93, b][ok].astype(np.float32)


LAT = np.random.default_rng(31).uniform(0, 1, (32, 32, 32)).astype(np.float32)


@nb.njit(cache=True, fastmath=True)
def ns(L, x, y, z):
    s, a = 0.0, .5
    for o in range(4):
        i, j, k = math.floor(x), math.floor(y), math.floor(z)
        u, v, w = x - i, y - j, z - k
        u, v, w = u * u * (3 - 2 * u), v * v * (3 - 2 * v), w * w * (3 - 2 * w)
        q = 0.0
        for c in range(8):
            a0, a1, a2 = c & 1, (c >> 1) & 1, c >> 2
            q += L[(int(i) + a0) % 32, (int(j) + a1) % 32, (int(k) + a2) % 32] * (u if a0 else 1 - u) * (v if a1 else 1 - v) * (w if a2 else 1 - w)
        s += a * q
        a *= .5
        x, y, z = x * 2.03 + 5.1, y * 2.03 + 1.7, z * 2.03 + 3.3
    return s / .9375


@nb.njit(cache=True, fastmath=True)
def flames(img, D, eye, F, Rr, U, K, fire, t, L, k):
    """tongues of fire on three upright sheets through the logs"""
    h, w = D.shape
    fl = math.sqrt(F[0] * F[0] + F[1] * F[1])
    nx, ny = F[0] / fl, F[1] / fl
    lx, ly, lz = fire[0] - eye[0], fire[1] - eye[1], fire[2] - eye[2]
    z0 = lx * F[0] + ly * F[1] + lz * F[2]
    if z0 < .4:
        return
    cx, cy = w / 2 + (lx * Rr[0] + ly * Rr[1] + lz * Rr[2]) / z0 * K, h / 2 - (lx * U[0] + ly * U[1] + lz * U[2]) / z0 * K
    m = int(2.6 * K / z0)
    for y in range(max(0, int(cy) - m), min(h, int(cy) + m)):
        for x in range(max(0, int(cx) - m), min(w, int(cx) + m)):
            sx, sy = (x + .5 - w / 2) / K, -(y + .5 - h / 2) / K
            dx, dy, dz = F[0] + Rr[0] * sx + U[0] * sy, F[1] + Rr[1] * sx + U[1] * sy, F[2] + Rr[2] * sx + U[2] * sy
            ln = math.sqrt(dx * dx + dy * dy + dz * dz)
            q = dx * nx + dy * ny
            if q < .05:
                continue
            for s in range(3):
                o = (s - 1) * .20
                a = ((fire[0] + nx * o - eye[0]) * nx + (fire[1] + ny * o - eye[1]) * ny) / q
                if a <= 0 or a * ln > D[y, x] + .15:
                    continue
                px, py, pz = eye[0] + dx * a - fire[0], eye[1] + dy * a - fire[1], eye[2] + dz * a - fire[2]
                u, v = px * ny - py * nx + (.0 if s == 1 else .17 * (s - 1)), pz + .72
                if v < 0 or v > 2.3 or abs(u) > 1.0:
                    continue
                n = ns(L, u * 1.9 + s * 7, v * 1.15 - t * 1.75, t * .45 + s * 3)
                n2 = ns(L, (u + (n - .5) * .5) * 3.6 + s * 3, v * 1.9 - t * 3.1, t * .8 + s)
                top = (1.75, 2.15, 1.55)[s] * (.82 + .36 * ns(L, s * 9.1, t * 1.3, 2.2))
                uu = u + (n - .5) * .85 * v ** .8
                wd = .40 * (min(1.0, v / .22) ** .5) * max(0.0, 1 - v / top) ** .62 + .001
                e = 1 - (uu / wd) ** 2 - .30 * v + (n2 - .5) * (1.1 + 1.6 * v)
                if e <= 0:
                    continue
                e = min(1.0, e * 1.15)
                g = k * e ** 1.5
                img[y, x, 0] += g * 2.3
                img[y, x, 1] += g * (.34 + 1.05 * e * e)
                img[y, x, 2] += g * (.02 + .42 * e ** 5)


# ================================================================================================================ words
F_ = skia.Typeface.MakeFromFile(str(P.ROOT / "edits/snow-king/fonts/Caudex-Bold.ttf"))


def words(t, thermo=None):
    """rgba float layer (premultiplied) or None"""
    items = []
    for a, b, ls in P.WORDS:
        if not a <= t < b:
            continue
        i = clamp((t - a) / .38) if a > 5 and a != P.SHORT0 else 1.0
        o = clamp((b - t) / .25) if 6.5 < b < 49.5 and abs(b - 20.55) > .01 and abs(b - 44.96) > .01 else 1.0
        for k, l in enumerate(ls):
            q = clamp((t - a - .16 * k) / .42) if a > 5 and a != P.SHORT0 else 1.0
            y = (226 if a < 6 or a > 47 else 300) + 100 * k if len(ls) > 1 else 350
            items.append((l, (104 if "safe" in ls[0] else 96) if len(ls) > 1 else (150 if l == "mate." else 116), y + 26 * (1 - smooth(q)) - 14 * (1 - o), smooth(q) * smooth(o), 1.5 + 0 * i))
    small = []
    if thermo and thermo[2] > 0:
        small.append((thermo[0], 70, 540, 176, thermo[2], tuple(lerp((.72, .88, 1.0), (1.0, .56, .18), smooth(thermo[1])))))
    c0 = 48.25
    if t > c0:
        a = smooth((t - c0) / .7)
        small += [("ed. lasker \u2013 thomas, london 1912", 42, 540, 420, a * .95, INK), ("CamefromXegave", 50, 540, 484, a, INK)]
    if not items and not small:
        return None
    top = 640
    s = skia.Surface(W * 2, top * 2)                     # twice the size: smoother letters
    c = s.getCanvas()
    c.clear(0)
    c.scale(2, 2)
    for l, z, y, al, st in items:
        put(c, l, z, 540, y, al, st)
    for l, z, x, y, al, ink in small:
        put(c, l, z, x, y, al, .4, .02, ink)
    a = cv2.resize(s.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType), (W, top), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    if top < H:
        a = np.concatenate([a, np.zeros((H - top, W, 4), np.float32)])
    return a


INK = (1.0, .985, .95)


def put(c, l, z, x, y, al, stroke, track=.0, ink=(1.0, .985, .95)):
    f = skia.Font(F_, z)
    f.setEdging(skia.Font.Edging.kAntiAlias)
    f.setSubpixel(True)
    g = f.textToGlyphs(l)
    w = np.array(f.getWidths(g)) + track * z
    if w.sum() > 905:                                   # wide lines a little smaller: nothing outside x 85 ... 995
        return put(c, l, z * 900 / w.sum(), x, y, al, stroke, track, ink)
    x0 = x - (w.sum() - track * z) / 2
    p = [skia.Point(float(x0 + v), float(y)) for v in np.r_[0, np.cumsum(w)[:-1]]]
    b = skia.TextBlob.MakeFromPosText(l, p, f)
    sh = skia.Paint(AntiAlias=True, Color=skia.Color4f(.01, .015, .04, .75 * al), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, z * .20))
    c.drawTextBlob(b, 0, 3, sh)
    c.drawTextBlob(b, 0, 3, sh)
    c.drawTextBlob(b, 0, 0, skia.Paint(AntiAlias=True, Color=skia.Color4f(*(float(v) for v in ink), al), Style=skia.Paint.kStrokeAndFill_Style, StrokeWidth=stroke))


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


VEIL = np.clip((540 - yy) / 300, 0, 1)[..., None] ** 1.2


def veil(t):
    """the water above grows dark while a line stands there"""
    v = 0.0
    for a, b, ls in P.WORDS:
        if a < 6 and t < b:
            v = .55
        if a > 6 and a - .35 <= t < b:
            v = max(v, smooth((t - a + .35) / .5) * (smooth((b - t) / .4) if b < 49.5 else 1) * (.50 if t < 23 else .80))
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
    aqua, amber = v3(.36, .62, 1.05), v3(1.15, .44, .08)
    for m, new in ((S.G[n - 1], 1), (S.G[n - 2], 0)) if n > 1 else ((S.G[0], 1),) if n else ():
        if t < S.SWAP:
            break
        u = smooth((t - m["t"] + S.glide(m) * .85) / .3) if new else 1 - smooth((t - S.G[n - 1]["t"] + S.glide(S.G[n - 1]) * .85) / .25)
        w = aqua if m["piece"].isupper() else amber
        for q, k in ((m["a"], .42), (m["b"], .80)):
            c[chess.square_rank(q), chess.square_file(q)] += w * u * k
    if t >= P.MATE - .25 or t < S.SWAP:
        c[:] = 0
        k = 1 - smooth((t - 47.4) / 1.2) * .65 if t > S.SWAP else .35 * (1 - smooth((t - P.LIFT) / .6))
        run = -5 if t < S.SWAP else P.MATE + .15          # her rook's light runs along the last step
        for i, q in enumerate(("a1", "b1", "c1", "d1", "e1", "f1", "g1")):
            v = chess.parse_square(q)
            u = smooth((t - run - .10 * i) / .22)
            c[chess.square_rank(v), chess.square_file(v)] = (v3(3.0, 1.15, .20) if q != "g1" else v3(3.2, 1.02, .14)) * u * k
        for i, q in enumerate(("h1", "h2", "g2", "f2")):
            v = chess.parse_square(q)
            c[chess.square_rank(v), chess.square_file(v)] = v3(1.7, .75, .18) * smooth((t - run - 1.15 - .16 * i) / .3) * k * .8
    return c


def look(t):
    """all that changes with depth"""
    s = S.light(t)["sink"]
    k = np.array((0, .14, .28, .43, .57, .71, .86, 1.0))
    f = lambda *v: float(np.interp(s, k, v))
    g = lambda *v: np.array([np.interp(s, k, [q[c] for q in v]) for c in range(3)], np.float32)
    o = dict(
        w=g(*[(.019 + .006 * q, .034 - .008 * q, .080 - .042 * q) for q in k]), rays=0.0, shaft=0.0, caus=0.0, biok=1.0, lampg=.004, fireg=f(.030, .031, .033, .036, .040, .044, .048, .050),
        e=f(1.22, 1.22, 1.22, 1.20, 1.18, 1.16, 1.15, 1.15), edge=f(.42, .42, .40, .38, .36, .34, .32, .30), rimk=f(1.25, 1.2, .98, .72, .38, .36, .34, .34), pit=0.0, sink=s)
    o["fire"] = 1.0
    if S.SWAP <= t < P.SAC:                             # the night opens with the song
        u = smooth((t - S.SWAP) / (P.TOPT - S.SWAP))
        o["gain"] = v3(1, 1, 1) * (.04 + .96 * u) * (.90 + .10 * smooth((t - P.OPEN + .1) / .4))
        o["lampg"] = lerp(.05, o["lampg"], u)
        o["fire"] = .15 + .85 * u
    elif t < S.SWAP:
        u = 1.0
        o["gain"] = v3(1, 1, 1) * (.03 + .97 * u)
        o["lampg"] = .05 * (1 - u) + .002
        o["fire"] = .15 + .85 * u
        o["w"] = o["w"] * (.4 + .6 * u)
    else:
        o["gain"] = v3(1, 1, 1)
    return o


def frame(t, src, size=(W, H), song=None):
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
    zref = 0.0
    foc = np.linalg.norm(pr.target - pr.eye)
    d0 = foc * (.80 if foc > 9 else .6)
    sig = v3(.030, .026, .022)
    fl = .55 * math.sin(t * 11.3) + .30 * math.sin(t * 17.9 + 1) + .35 * math.sin(t * 5.1 + 2)           # it flickers
    lcol = v3(1.0, .43, .12) * o["lampg"] * lf
    fcol = v3(1.0, .37, .095) * o["fireg"] * o["fire"] * (1 + .10 * fl)
    near = smooth((6.5 - foc) / 2.0) * (t < S.SWAP or t > 44)                     # close by, its glow reaches into the picture
    fp = lerp(S.FIRE + (0, 0, .25), (4.45, -.75, .30), near)
    fcol = fcol * (1 + 1.1 * near)
    sd = np.array(MOON) / np.linalg.norm(MOON)
    q = 4
    Hz = np.zeros((H // q, W // q, 6), np.float32)
    f32 = lambda v: np.asarray(v, np.float32)
    haze(Hz, cv2.resize(D, (W // q, H // q), interpolation=cv2.INTER_NEAREST), f32(pr.eye), f32(pr.f), f32(pr.r), f32(pr.u), pr.k / q, CB, t, d0, sig, sig * 1.9, v3(0, 0, 0), o["w"], o["w"] * .1, zref, o["shaft"], f32(lp), lcol, f32(fp), fcol, f32(sd), v3(.010, .020, .052) * o["gain"], 9, JIT, o["rays"], .62, -.55)
    Hz = cv2.GaussianBlur(Hz, (0, 0), 1.6)
    rgb *= o["gain"]
    solid(rgb, D, A, Hz, CA, f32(pr.eye), f32(pr.f), f32(pr.r), f32(pr.u), pr.k, t, zref, v3(0, 0, 0), o["caus"], v3(0, 0, 0), o["biok"], cells(t) * o["gain"] * (.7 + .3 * smooth(deep * 2)), f32(lp), 0.0, o["pit"], o["edge"], o["rimk"] * float(o["gain"][1]), f32(S.FIRE), .15 * fl, *flash(t))
    if foc < 9 and (t < S.SWAP or t > 44):                                          # close by, what lies behind goes soft
        z = cv2.resize(D, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
        a = np.clip((z - foc - 1.3) / 5.0, 0, 1) * (1 - .55 * smooth((foc - 4.6) / 1.0))
        c = cv2.resize(rgb, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        b = cv2.GaussianBlur(c * a[..., None], (0, 0), 7) / np.maximum(cv2.GaussianBlur(a, (0, 0), 7), 1e-3)[..., None]
        a = cv2.resize(np.clip(cv2.GaussianBlur(a, (0, 0), 1.5) * 1.6, 0, 1), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        rgb = (rgb * (1 - a) + cv2.resize(b, (W, H), interpolation=cv2.INTER_LINEAR) * a).astype(np.float32)
    dots(rgb, D, stars(t, pr) * v3(1, 1, 1, 1, *o["gain"]))
    flames(rgb, D, f32(pr.eye), f32(pr.f), f32(pr.r), f32(pr.u), pr.k, f32(S.FIRE), t, LAT, .80 * o["fire"])
    g = float(o["gain"][1])
    amb, warm = v3(.16, .215, .33) * g, v3(1.0, .42, .12) * 1.3 * g
    dots(rgb, D, breath(t, pr, v3(.7, .85, 1.1) * g))
    dots(rgb, D, snow(t, pr, amb, warm))
    dots(rgb, D, thrown(t, pr, amb * 1.6, warm))
    dots(rgb, D, sparks(t, pr, o["fire"]))
    if near > .05:
        dots(rgb, D, sparks(t + 3.3, pr, o["fire"] * near, np.array((4.75, -.95, .1))))
    for a, q, k in WAVES:
        if a <= t < a + 1.15:
            u = t - a
            x, y = (540.0, -260.0) if q is None else pr(S.at(q) + (0, 0, .5))[:2]
            dst = np.empty_like(rgb)
            ripple(rgb, dst, float(x), float(y), 60 + 1750 * u ** .8, 70 + 120 * u, k * (1 - u / 1.15) ** 1.3 * min(1, u / .05))
            rgb = dst
    if P.LIFT < t < P.TOPT + .2:                        # a spark flies up the stairs, to the cross of the king
        x, y, z = pr(lp)
        a = smooth((P.TOPT + .2 - t) / .3)
        dots(rgb, D * 0 + 99, np.array([[x, y, .050 * pr.k / z, 0, 2.8 * a, 1.25 * a, .34 * a]], np.float32))
    # glow
    s1 = cv2.resize(rgb, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    br = np.maximum(s1 - .62, 0) * .8 + .050 * s1
    g1, g2 = cv2.GaussianBlur(br, (0, 0), 3.0), cv2.GaussianBlur(cv2.resize(br, (W // 16, H // 16), interpolation=cv2.INTER_AREA), (0, 0), 4.0)
    rgb += .42 * cv2.resize(g1, (W, H), interpolation=cv2.INTER_LINEAR) + .55 * cv2.resize(g2, (W, H), interpolation=cv2.INTER_CUBIC)
    out = np.zeros((H, W, 3), np.float32)
    n = int(t * P.FPS + .5)
    tone(rgb, o["e"], VIG, out, np.roll(GR[..., n % 4], (n * 97 % 512, n * 211 % 512), (0, 1)).copy(), .010)
    w = words(t if song is None else song)
    v = veil(t if song is None else song)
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
            s.map.update({int(k): d / f"{v:04d}.exr" for k, v in json.loads((d / "same.json").read_text()).items() if n == "b" or hook == "a" or int(k) > 60})

        s.have = sorted(i for i, p in s.map.items() if p.exists())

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


def whole(i, M, size):
    """one frame of the film: the flat board, or one of the three short 3D pictures"""
    import flat
    t = i / P.FPS
    if P.HOOK3[0] <= t < P.HOOK3[1]:
        c = t - P.HOOK3[0]
        im = frame(c, M.at(c), size, t)
    elif P.FALL3[0] <= t < P.FALL3[1] or t >= P.MELT3[0]:
        im = frame(t, M.at(t), size, t)
    else:
        return flat.frame(t, size)
    return flat.flash(im, t)


def pieces(name):
    a0, a1 = P.VERSIONS[name][:2]
    return [a0] * (a0 % STEP > 0) + list(range(math.ceil(a0 / STEP) * STEP, a1, STEP))


def shared(name, a):
    return name == "b" and a >= 240 or name == "short" and a >= 660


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
            ff.stdin.write(whole(i, M, (w, h)).tobytes())
            n += 1
        ff.stdin.close()
        assert ff.wait() == 0
        tmp.rename(d / f"{a:04d}.mkv")
        print("COMP", time.strftime("%H:%M:%S"), name, a, "%.2f s a frame" % ((time.time() - t0) / n), flush=True)


def encode(name, mode):
    a0, a1 = P.VERSIONS[name][:2]
    d = P.BUILD / (os.environ.get("TD_SET", "") + mode) / name
    (d / "list.txt").write_text("".join(f"file '{a:04d}.mkv'\n" for a in pieces(name)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-i", str(d / "list.txt"), "-vf", f"setpts=N/({P.FPS}*TB)", "-r", str(P.FPS), "-c:v", "libx264", "-threads", "3", "-crf", "19" if mode == "final" else "21", "-maxrate", "9.5M", "-bufsize", "19M", "-preset", "slow", "-pix_fmt", "yuv420p",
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
