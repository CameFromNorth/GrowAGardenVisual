"""Pictures between two rendered pictures. Every pixel knows how far away it is and the camera is a formula, so a picture for any moment is the two
neighbours moved to where their points belong at that moment; pieces on their way are moved with the piece. Several moments together give motion blur."""
import bisect
import math
import os

import numba as nb
import numpy as np

import plan as P
import state as S


STEP = int(os.environ.get("TD_STEP", "2"))


def rot(d):
    """turn of a piece as a matrix, as in render.py"""
    lx, ly = d["lean"]
    a = math.hypot(lx, ly)
    c, s = math.cos(d["spin"]), math.sin(d["spin"])
    Z = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    if a < 1e-6:
        return Z
    x, y = -ly / a, lx / a
    c, s = math.cos(a), math.sin(a)
    K = np.array([[0, 0, y], [0, 0, -x], [-y, x, 0.0]])
    return (np.eye(3) + s * K + (1 - c) * K @ K) @ Z


def view(t, w, h, true=True):
    p = S.Proj(t, w, h, true)
    return np.r_[p.eye, p.f, p.r, p.u, p.k, w / 2, h / 2].astype(np.float64)


def movers(t, ta):
    """pieces that are elsewhere at t than at ta: matrix from ta to t, axis at ta, box"""
    A, B = S.pieces(ta), S.pieces(t)
    out = []
    for n in A:
        if n not in B:
            continue
        a, b = A[n], B[n]
        if np.abs(a["loc"] - b["loc"]).max() + abs(a["lean"][0] - b["lean"][0]) + abs(a["lean"][1] - b["lean"][1]) + abs(a["spin"] - b["spin"]) < 1e-5:
            continue
        Ra, Rb = rot(a), rot(b)
        M = Rb @ Ra.T
        out.append(np.r_[M.ravel(), b["loc"] - M @ a["loc"], a["loc"], Ra[:, 2], S.TOP[a["sym"].lower()], b["loc"] + Rb[:, 2] * S.TOP[a["sym"].lower()] * .4])
    return np.array(out).reshape(-1, 22)


@nb.njit(cache=True, fastmath=True)
def smp(I, x, y, c):
    h, w = I.shape[:2]
    x, y = min(max(x, 0.0), w - 1.001), min(max(y, 0.0), h - 1.001)
    i, j = int(x), int(y)
    a, b = x - i, y - j
    return (I[j, i, c] * (1 - a) + I[j, i + 1, c] * a) * (1 - b) + (I[j + 1, i, c] * (1 - a) + I[j + 1, i + 1, c] * a) * b


@nb.njit(cache=True, fastmath=True)
def point(I, V, x, y):
    """what is seen at a pixel, in space"""
    h, w = I.shape[:2]
    i, j = int(min(max(x + .5, 0), w - 1)), int(min(max(y + .5, 0), h - 1))
    sx, sy = (x + .5 - V[13]) / V[12], -(y + .5 - V[14]) / V[12]
    dx, dy, dz = V[3] + V[6] * sx + V[9] * sy, V[4] + V[7] * sx + V[10] * sy, V[5] + V[8] * sx + V[11] * sy
    n = I[j, i, 3] / math.sqrt(dx * dx + dy * dy + dz * dz)
    return V[0] + dx * n, V[1] + dy * n, V[2] + dz * n


@nb.njit(cache=True, fastmath=True)
def seen(V, px, py, pz):
    dx, dy, dz = px - V[0], py - V[1], pz - V[2]
    z = max(.05, dx * V[3] + dy * V[4] + dz * V[5])
    return V[13] + (dx * V[6] + dy * V[7] + dz * V[8]) / z * V[12] - .5, V[14] - (dx * V[9] + dy * V[10] + dz * V[11]) / z * V[12] - .5


@nb.njit(cache=True, fastmath=True)
def inside(m, px, py, pz):
    """is this point part of the piece (as it stood in the source)?"""
    dx, dy, dz = px - m[12], py - m[13], pz - m[14]
    a = dx * m[15] + dy * m[16] + dz * m[17]
    r = dx * dx + dy * dy + dz * dz - a * a
    return .012 < a < m[18] + .06 and r < .205


@nb.njit(cache=True, fastmath=True)
def find(I, V, T, MV, k, x, y):
    """pixel of the source whose point lies under (x, y) at the wanted moment. k < 0: things that stand; else mover k. returns x, y, miss, distance"""
    if k < 0:
        u, v = x, y
    else:
        m = MV[k]
        cx, cy, cz = m[19], m[20], m[21]
        a, b = seen(T, cx, cy, cz)                       # its middle now and then: a first guess
        qx, qy, qz = cx - m[9], cy - m[10], cz - m[11]
        u, v = seen(V, m[0] * qx + m[3] * qy + m[6] * qz, m[1] * qx + m[4] * qy + m[7] * qz, m[2] * qx + m[5] * qy + m[8] * qz)
        u, v = u + x - a, v + y - b
    e, d = 99.0, 0.0
    bu, bv, be, bd = u, v, 99.0, 0.0
    for i in range(7):
        px, py, pz = point(I, V, u, v)
        if k >= 0:
            if not inside(MV[k], px, py, pz):
                break
            m = MV[k]
            px, py, pz = m[0] * px + m[1] * py + m[2] * pz + m[9], m[3] * px + m[4] * py + m[5] * pz + m[10], m[6] * px + m[7] * py + m[8] * pz + m[11]
        a, b = seen(T, px, py, pz)
        ex, ey = x - a, y - b
        e = abs(ex) + abs(ey)
        d = math.sqrt((px - T[0]) ** 2 + (py - T[1]) ** 2 + (pz - T[2]) ** 2)
        if e < be:
            bu, bv, be, bd = u, v, e, d
        if e < .05:
            break
        q = 1.0 if i < 3 else .6
        u, v = u + ex * q, v + ey * q
    u, v, e, d = bu, bv, be, bd
    if k < 0:
        px, py, pz = point(I, V, u, v)
        for j in range(MV.shape[0]):
            if inside(MV[j], px, py, pz):
                return u, v, 98.0, d
    h, w = I.shape[:2]
    if u < -1 or v < -1 or u > w or v > h:
        e += 8
    return u, v, e, d


@nb.njit(cache=True, fastmath=True)
def beside(I, x, y):
    h, w = I.shape[:2]
    i, j = min(w - 1, int(x + .5)), min(h - 1, int(y + .5))
    lo = hi = I[j, i, 3]
    m = max(12, w // 26)
    for s in range(-m, m + 1):
        k = i + s
        if 0 <= k < w:
            lo, hi = min(lo, I[j, k, 3]), max(hi, I[j, k, 3])
    if hi - lo < .3:
        return x, y
    for s in range(m + 1):
        for g in (-1, 1):
            k = i + g * s
            if 0 <= k < w and I[j, k, 3] > hi - .35 * (hi - lo):
                return float(k) + g * 1.0, y
    return x, y


@nb.njit(cache=True, fastmath=True)
def blend(out, A, Va, Ma, B, Vb, Mb, T, wa, weight):
    h, w, n = out.shape
    for y in range(h):
        for x in range(w):
            ba, bb = 50.0, 50.0                          # best of each source: nearest thing that fits
            au = av = bu = bv = 0.0
            ea = eb = 60.0
            for s in range(2):
                I, V, M = (A, Va, Ma) if s == 0 else (B, Vb, Mb)
                bd, be, u0, v0 = 1e9, 60.0, float(x), float(y)
                for k in range(-1, M.shape[0]):
                    if k >= 0:                           # only pixels near it
                        a, b = seen(T, M[k, 19], M[k, 20], M[k, 21])
                        z = (M[k, 19] - T[0]) * T[3] + (M[k, 20] - T[1]) * T[4] + (M[k, 21] - T[2]) * T[5]
                        q = T[12] / max(.3, z) * M[k, 18] * .85 + 4
                        if abs(x - a) > q or abs(y - b) > q:
                            continue
                    u, v, e, d = find(I, V, T, M, k, x, y)
                    if e < 1.6 and (d < bd - .02 or be > 1.6):
                        bd, be, u0, v0 = d, e, u, v
                    elif e < be and be > 1.6:
                        be, u0, v0, bd = e, u, v, 1e8
                if s == 0:
                    au, av, ea, ba = u0, v0, be, bd
                else:
                    bu, bv, eb, bb = u0, v0, be, bd
            if ea >= 1.6 and eb >= 1.6:                  # a place no picture shows: stretch what lies behind over it
                au, av = beside(A, float(x), float(y))
                bu, bv = beside(B, float(x), float(y))
            f = wa
            if ea < 1.6 and eb >= 1.6:
                f = 1.0
            elif eb < 1.6 and ea >= 1.6:
                f = 0.0
            elif ea < 1.6 and eb < 1.6 and abs(ba - bb) > .30:       # they disagree: what is in front wins
                f = 1.0 if ba < bb else 0.0
            for c in range(n):
                q = 0.0
                if f > 0:
                    q += f * smp(A, au, av, c)
                if f < 1:
                    q += (1 - f) * smp(B, bu, bv, c)
                out[y, x, c] += weight * q


def between(load, t, blur=0.0, n=1):
    """picture at second t from the pictures of the even frames; load(i) -> (h, w, 8): rgb, distance (edges go with what is in front), masks, distance as rendered. blur: seconds the shutter is open"""
    out = None
    for j in range(n):
        s = t + (((j + .5) / n - .5) * blur if n > 1 else 0)
        s = min(max(s, 0), (P.NF - 1) / P.FPS)
        hv = load.have                                   # the nearest rendered pictures on both sides
        e = bisect.bisect_right(hv, s * P.FPS + 1e-6)
        i, k = hv[max(0, e - 1)], hv[min(len(hv) - 1, e)]
        ta, tb = i / P.FPS, k / P.FPS
        if ta < S.SWAP <= tb:
            i = k = i if s < S.SWAP else k
            ta = tb = i / P.FPS
        A, B = load(i), load(k)
        h, w = A.shape[:2]
        if out is None:
            out = np.zeros_like(A)
        if abs(s - ta) < 1e-6 and not np.abs(S.drift(s)[0]).any():
            out += A / n
            continue
        blend(out, A, view(ta, w, h), movers(s, ta), B, view(tb, w, h), movers(s, tb), view(s, w, h, False), float(1 - (s - ta) / max(1e-9, tb - ta)) if k != i else 1.0, 1.0 / n)
    return out


def shutter(t, w=P.W):
    """how many moments a frame needs: by the fastest piece on the screen"""
    if t > S.SWAP and (S.DENSE[0] <= t * P.FPS + .01 <= S.DENSE[-1] or P.FALL3[0] <= t < P.FALL3[1]):
        return 1                                        # every frame is rendered there and shown as it is
    a, b = t - .25 / P.FPS, t + .25 / P.FPS
    if a < S.SWAP <= b:
        return 1
    A, B = S.pieces(a), S.pieces(b)
    pa, pb = S.Proj(a), S.Proj(b)
    v = 0
    for n in A:
        if n in B:
            z = np.array((0, 0, S.TOP[A[n]["sym"].lower()] * .5))
            q, r = pa(A[n]["loc"] + z), pb(B[n]["loc"] + z)
            if -300 < q[0] < P.W + 300 and -300 < q[1] < P.H + 300:
                v = max(v, math.hypot(q[0] - r[0], q[1] - r[1]))
    return int(np.clip(math.ceil(v / 7.0), 1, 7)) if v > 5 else 1
