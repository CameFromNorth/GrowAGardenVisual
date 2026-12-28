"""Skinning with dual quaternions, forward kinematics, finger poses."""
import math

import numba as nb
import numpy as np


def quat(M):
    """rotation matrix -> w x y z"""
    t = np.trace(M)
    if t > 0:
        s = math.sqrt(t + 1) * 2
        return np.array([s / 4, (M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s])
    i = int(np.argmax(np.diag(M)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(max(1e-12, 1 + M[i, i] - M[j, j] - M[k, k])) * 2
    q = np.zeros(4)
    q[0], q[1 + i], q[1 + j], q[1 + k] = (M[k, j] - M[j, k]) / s, s / 4, (M[j, i] + M[i, j]) / s, (M[k, i] + M[i, k]) / s
    return q


def duals(G, p, rest):
    """x' = G (x - rest) + p  ->  unit dual quaternions"""
    n = len(G)
    Q = np.empty((n, 8))
    for j in range(n):
        q = quat(G[j])
        q /= np.linalg.norm(q)
        t = p[j] - G[j] @ rest[j]
        w, x, y, z = q
        Q[j, :4] = q
        Q[j, 4:] = .5 * np.array([-t[0] * x - t[1] * y - t[2] * z, t[0] * w + t[1] * z - t[2] * y, -t[0] * z + t[1] * w + t[2] * x, t[0] * y - t[1] * x + t[2] * w])
    return Q


@nb.njit(cache=True, fastmath=True, parallel=True)
def dqs(V, i4, w4, Q):
    out = np.empty_like(V)
    for i in nb.prange(len(V)):
        a = np.zeros(8)
        k0 = i4[i, 0]
        for m in range(4):
            w = w4[i, m]
            if w <= 0:
                continue
            j = i4[i, m]
            s = Q[j, 0] * Q[k0, 0] + Q[j, 1] * Q[k0, 1] + Q[j, 2] * Q[k0, 2] + Q[j, 3] * Q[k0, 3]
            if s < 0:
                w = -w
            for c in range(8):
                a[c] += w * Q[j, c]
        n = 1 / math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2 + a[3] ** 2)
        w, x, y, z = a[0] * n, a[1] * n, a[2] * n, a[3] * n
        dw, dx, dy, dz = a[4] * n, a[5] * n, a[6] * n, a[7] * n
        vx, vy, vz = V[i, 0], V[i, 1], V[i, 2]
        tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
        rx, ry, rz = vx + w * tx + y * tz - z * ty, vy + w * ty + z * tx - x * tz, vz + w * tz + x * ty - y * tx
        out[i, 0] = rx + 2 * (w * dx - dw * x + y * dz - z * dy)
        out[i, 1] = ry + 2 * (w * dy - dw * y + z * dx - x * dz)
        out[i, 2] = rz + 2 * (w * dz - dw * z + x * dy - y * dx)
    return out


@nb.njit(cache=True, fastmath=True, parallel=True)
def rotate(N, i4, w4, Q, back=False):
    """turn directions with their points (back = from the pose to the rest pose)"""
    out = np.empty_like(N)
    for i in nb.prange(len(N)):
        a = np.zeros(4)
        k0 = i4[i, 0]
        for m in range(4):
            w = w4[i, m]
            if w <= 0:
                continue
            j = i4[i, m]
            s = Q[j, 0] * Q[k0, 0] + Q[j, 1] * Q[k0, 1] + Q[j, 2] * Q[k0, 2] + Q[j, 3] * Q[k0, 3]
            if s < 0:
                w = -w
            for c in range(4):
                a[c] += w * Q[j, c]
        n = 1 / math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2 + a[3] ** 2)
        w, x, y, z = a[0] * n, a[1] * n, a[2] * n, a[3] * n
        if back:
            x, y, z = -x, -y, -z
        vx, vy, vz = N[i, 0], N[i, 1], N[i, 2]
        tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
        out[i, 0], out[i, 1], out[i, 2] = vx + w * tx + y * tz - z * ty, vy + w * ty + z * tx - x * tz, vz + w * tz + x * ty - y * tx
    return out


def rot(axis, deg):
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) + 1e-12)
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


# bends of the three finger joints in degrees, spread, thumb (bend, bend, towards the palm)
HANDS = dict(
    relaxed=dict(bend=(14, 16, 10), spread=2, step=6, thumb=(4, 6, 6)),
    open=dict(bend=(0, -10, -8), spread=4, step=0, thumb=(-6, -4, 0)),
    blade=dict(bend=(6, -8, -6), spread=-6, step=2, thumb=(8, 6, 14)),
    fist=dict(bend=(74, 92, 62), spread=-5, step=3, thumb=(26, 40, 44)),
    run=dict(bend=(52, 66, 40), spread=-3, step=7, thumb=(16, 26, 30)),
    half=dict(bend=(40, 52, 34), spread=-2, step=6, thumb=(14, 22, 22)),
    spread=dict(bend=(-8, -8, -4), spread=15, step=0, thumb=(-14, -6, -12)),
    claw=dict(bend=(4, 38, 30), spread=11, step=2, thumb=(0, 18, -4)),
)


class Fingers:
    """turns of the 30 finger joints in the frames of the rest pose"""

    def __init__(self, JREST, TIPS, wrists):
        self.ax = {}
        for h in range(2):
            o = 31 + 15 * h
            P = [np.vstack([JREST[o + 3 * k:o + 3 * k + 3], TIPS[5 * h + k]]) for k in range(5)]
            W = JREST[wrists[h]]
            n = np.cross(P[1][0] - W, P[4][0] - W)
            n /= np.linalg.norm(n)
            f = P[2][1] - P[2][0]
            f /= np.linalg.norm(f)
            nat = sum(np.cross(P[k][1] - P[k][0], P[k][3] - P[k][2]) for k in range(1, 5))
            if np.dot(np.cross(n, f), nat) > 0:         # n points out of the palm, so that a positive turn about f x n closes the hand
                n = -n
            self.ax[h] = (P, n, W)

    def turns(self, pose):
        """pose = (left, right): name or dict -> 30 x 3 x 3"""
        out = np.repeat(np.eye(3)[None], 30, 0)
        for h in range(2):
            c = HANDS[pose[h]] if isinstance(pose[h], str) else pose[h]
            P, n, W = self.ax[h]
            for k in range(1, 5):
                d = P[k][1] - P[k][0]
                a = np.cross(d, n)
                fan = (2.5 - k) * c["spread"] / 1.5
                side = 1 if np.dot(np.cross(n, P[1][0] - P[4][0]), P[2][1] - P[2][0]) < 0 else -1
                e = c["step"] * (k - 1) / 3
                out[15 * h + 3 * k] = rot(n, side * fan) @ rot(a, c["bend"][0] + e)
                for m in (1, 2):
                    out[15 * h + 3 * k + m] = rot(a, c["bend"][m] + e * .6)
            d = P[0][2] - P[0][1]
            a = np.cross(P[0][1] - P[0][0], P[0][3] - P[0][2])
            a = a if np.linalg.norm(a) > 1e-6 else np.cross(d, n)
            tp = P[2][0] - W
            out[15 * h] = rot(np.cross(d, n), c["thumb"][2] * .6) @ rot(tp, (-1 if h == 0 else 1) * c["thumb"][2] * .8) @ rot(a, c["thumb"][0])
            out[15 * h + 1], out[15 * h + 2] = rot(a, c["thumb"][0]), rot(a, c["thumb"][1])
        return out
