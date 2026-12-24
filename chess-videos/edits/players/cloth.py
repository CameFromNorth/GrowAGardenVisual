"""Cloth: shirt and shorts fall on the moving body.  Position based dynamics with many small steps (XPBD), one thread, numba.

threads   edges keep their length, longer diagonals keep the cloth from folding like paper
body      every cloth point walks along with the nearest point of the body's surface and may not go below it
air       wind pushes on every triangle: gravity, speed and gusts make folds and flutter"""
import math

import numba as nb
import numpy as np


def topology(V, F):
    """edges, and for every inner edge the two points opposite to it"""
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    o = np.concatenate([F[:, 2], F[:, 0], F[:, 1]])
    k = np.lexsort((e[:, 1], e[:, 0]))
    e, o = e[k], o[k]
    same = (e[1:] == e[:-1]).all(1)
    i = np.where(same)[0]
    bend = np.stack([o[i], o[i + 1]], 1)
    u = e[np.concatenate([[True], ~same])]
    return u.astype(np.int32), bend.astype(np.int32)


def rings(V, F, n=None):
    """neighbours of every point, padded"""
    n = len(V) if n is None else n
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.unique(np.concatenate([e, e[:, ::-1]]), axis=0)
    c = np.bincount(e[:, 0], minlength=n)
    m = min(int(c.max()), 12)
    out = np.full((n, m), -1, np.int32)
    s = np.concatenate([[0], np.cumsum(c)])
    for i in range(n):
        q = e[s[i]:s[i + 1], 1][:m]
        out[i, :len(q)] = q
    return out


@nb.njit(cache=True, fastmath=True)
def step(X, U, near, A0, A1, BV0, BV1, BN0, BN1, BH0, BH1, ring, E, L, B, LB, K, LK, F, pin, gap, far, wind, gust, t0, dt, n, cb, ce, drag, fric, it, floor):
    """one film frame in n small steps.  A0, A1: where the pins want to be;  BV, BN: body points and normals at the start and the end of the frame"""
    N = len(X)
    P = np.empty_like(X)
    for s in range(n):
        k = (s + 1.0) / n
        tt = t0 + (s + 1) * dt
        # air and gravity
        for i in range(N):
            U[i, 2] -= 9.81 * dt
        for t in range(len(F)):
            a, b, c = F[t, 0], F[t, 1], F[t, 2]
            ux, uy, uz = X[b, 0] - X[a, 0], X[b, 1] - X[a, 1], X[b, 2] - X[a, 2]
            vx, vy, vz = X[c, 0] - X[a, 0], X[c, 1] - X[a, 1], X[c, 2] - X[a, 2]
            nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            q = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
            nx, ny, nz = nx / q, ny / q, nz / q
            cx, cy, cz = (X[a, 0] + X[b, 0] + X[c, 0]) / 3, (X[a, 1] + X[b, 1] + X[c, 1]) / 3, (X[a, 2] + X[b, 2] + X[c, 2]) / 3
            g = gust * (math.sin(9.1 * cx + 13.0 * tt + 5.3 * cz) + math.sin(-7.3 * cy + 17.0 * tt + 8.1 * cz + 1.7) + .7 * math.sin(21.0 * cz + 23.0 * tt + 11 * cx))
            wx, wy, wz = wind[0] * (1 + g) - (U[a, 0] + U[b, 0] + U[c, 0]) / 3, wind[1] * (1 + g) - (U[a, 1] + U[b, 1] + U[c, 1]) / 3, wind[2] + g - (U[a, 2] + U[b, 2] + U[c, 2]) / 3
            w = (wx * nx + wy * ny + wz * nz) * drag
            w = min(max(w, -60.0), 60.0)
            for i in (a, b, c):
                U[i, 0] += w * nx * dt
                U[i, 1] += w * ny * dt
                U[i, 2] += w * nz * dt
        for i in range(N):
            for c in range(3):
                U[i, c] *= 1 - .9 * dt
                P[i, c] = X[i, c]
                X[i, c] += U[i, c] * dt
        # the pins and the skin under the cloth
        for i in range(N):
            a = pin[i]
            if a > 0:
                for c in range(3):
                    X[i, c] += a * (A0[i, c] + k * (A1[i, c] - A0[i, c]) - X[i, c])
        for r in range(it):
            al = ce / (dt * dt)
            for e in range(len(E)):
                a, b = E[e, 0], E[e, 1]
                dx, dy, dz = X[a, 0] - X[b, 0], X[a, 1] - X[b, 1], X[a, 2] - X[b, 2]
                d = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
                wa, wb = 1 - pin[a], 1 - pin[b]
                q = wa + wb
                if q <= 0:
                    continue
                m = (d - L[e]) / (q + al) / d
                X[a, 0] -= wa * m * dx
                X[a, 1] -= wa * m * dy
                X[a, 2] -= wa * m * dz
                X[b, 0] += wb * m * dx
                X[b, 1] += wb * m * dy
                X[b, 2] += wb * m * dz
            al = cb / (dt * dt)
            for e in range(len(B)):
                a, b = B[e, 0], B[e, 1]
                dx, dy, dz = X[a, 0] - X[b, 0], X[a, 1] - X[b, 1], X[a, 2] - X[b, 2]
                d = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
                wa, wb = 1 - pin[a], 1 - pin[b]
                q = wa + wb
                if q <= 0:
                    continue
                m = (d - LB[e]) / (q + al) / d
                X[a, 0] -= wa * m * dx
                X[a, 1] -= wa * m * dy
                X[a, 2] -= wa * m * dz
                X[b, 0] += wb * m * dx
                X[b, 1] += wb * m * dy
                X[b, 2] += wb * m * dz
            # a hem folds, but it does not turn over: a point keeps away from the one a hand's breadth further up
            for e in range(len(K)):
                a, b = K[e, 0], K[e, 1]
                dx, dy, dz = X[a, 0] - X[b, 0], X[a, 1] - X[b, 1], X[a, 2] - X[b, 2]
                d = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
                if d < LK[e]:
                    wa, wb = 1 - pin[a], 1 - pin[b]
                    q = wa + wb
                    if q <= 0:
                        continue
                    m = .30 * (d - LK[e]) / q / d
                    X[a, 0] -= wa * m * dx
                    X[a, 1] -= wa * m * dy
                    X[a, 2] -= wa * m * dz
                    X[b, 0] += wb * m * dx
                    X[b, 1] += wb * m * dy
                    X[b, 2] += wb * m * dz
            # not into the body
            for i in range(N):
                j = near[i]
                for _ in range(3):
                    bx, by, bz = BV0[j, 0] + k * (BV1[j, 0] - BV0[j, 0]), BV0[j, 1] + k * (BV1[j, 1] - BV0[j, 1]), BV0[j, 2] + k * (BV1[j, 2] - BV0[j, 2])
                    best, d0 = j, (X[i, 0] - bx) ** 2 + (X[i, 1] - by) ** 2 + (X[i, 2] - bz) ** 2
                    for m in range(ring.shape[1]):
                        q = ring[j, m]
                        if q < 0:
                            break
                        qx, qy, qz = BV0[q, 0] + k * (BV1[q, 0] - BV0[q, 0]), BV0[q, 1] + k * (BV1[q, 1] - BV0[q, 1]), BV0[q, 2] + k * (BV1[q, 2] - BV0[q, 2])
                        d = (X[i, 0] - qx) ** 2 + (X[i, 1] - qy) ** 2 + (X[i, 2] - qz) ** 2
                        if d < d0:
                            best, d0 = q, d
                    if best == j:
                        break
                    j = best
                near[i] = j
                bx, by, bz = BV0[j, 0] + k * (BV1[j, 0] - BV0[j, 0]), BV0[j, 1] + k * (BV1[j, 1] - BV0[j, 1]), BV0[j, 2] + k * (BV1[j, 2] - BV0[j, 2])
                nx, ny, nz = BN0[j, 0] + k * (BN1[j, 0] - BN0[j, 0]), BN0[j, 1] + k * (BN1[j, 1] - BN0[j, 1]), BN0[j, 2] + k * (BN1[j, 2] - BN0[j, 2])
                h = (X[i, 0] - bx) * nx + (X[i, 1] - by) * ny + (X[i, 2] - bz) * nz
                under = BH0[j] + k * (BH1[j] - BH0[j])  # another garment lies in between
                g = max(gap[i], under + .0060) if under > 0 else gap[i]
                if h > max(far[i], g + .008):           # cloth under other cloth stays close to the body
                    m = .5 * (max(far[i], g + .008) - h)
                    X[i, 0] += m * nx
                    X[i, 1] += m * ny
                    X[i, 2] += m * nz
                if h < g:
                    m = g - h
                    X[i, 0] += m * nx
                    X[i, 1] += m * ny
                    X[i, 2] += m * nz
                    # friction: the cloth is taken along by the skin
                    vx, vy, vz = (BV1[j, 0] - BV0[j, 0]) / n, (BV1[j, 1] - BV0[j, 1]) / n, (BV1[j, 2] - BV0[j, 2]) / n
                    tx, ty, tz = X[i, 0] - P[i, 0] - vx, X[i, 1] - P[i, 1] - vy, X[i, 2] - P[i, 2] - vz
                    q = tx * nx + ty * ny + tz * nz
                    tx, ty, tz = tx - q * nx, ty - q * ny, tz - q * nz
                    d = math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-12
                    f = min(1.0, fric * m / d + .04)
                    X[i, 0] -= f * tx
                    X[i, 1] -= f * ty
                    X[i, 2] -= f * tz
        for i in range(N):                              # the ground: what lies on it stays where it is
            if X[i, 2] < floor:
                X[i, 2] += min(floor - X[i, 2], .003)
                X[i, 0] = P[i, 0] + .3 * (X[i, 0] - P[i, 0])
                X[i, 1] = P[i, 1] + .3 * (X[i, 1] - P[i, 1])
        q = 1 / dt
        for i in range(N):
            for c in range(3):
                U[i, c] = (X[i, c] - P[i, c]) * q
            v = math.sqrt(U[i, 0] ** 2 + U[i, 1] ** 2 + U[i, 2] ** 2)
            if v > 40:
                for c in range(3):
                    U[i, c] *= 40 / v


@nb.njit(cache=True, fastmath=True)
def height(X, near, BV, BN, ring, most):
    """how high this garment stands over every point of the body, 0 where there is none"""
    H = np.zeros(len(BV))
    for i in range(len(X)):
        j = near[i]
        h = (X[i, 0] - BV[j, 0]) * BN[j, 0] + (X[i, 1] - BV[j, 1]) * BN[j, 1] + (X[i, 2] - BV[j, 2]) * BN[j, 2]
        H[j] = max(H[j], min(h, most))
    for _ in range(4):                                  # close the holes between the points
        K = H.copy()
        for j in range(len(H)):
            if H[j] <= 0:
                a, n = 0.0, 0
                for m in range(ring.shape[1]):
                    q = ring[j, m]
                    if q < 0:
                        break
                    if H[q] > 0:
                        a += H[q]
                        n += 1
                if n > 1:
                    K[j] = a / n
        H = K
    for _ in range(2):
        K = H.copy()
        for j in range(len(H)):
            for m in range(ring.shape[1]):
                q = ring[j, m]
                if q < 0:
                    break
                K[j] = max(K[j], .9 * H[q])
        H = K
    return H


class Cloth:
    """one garment: where it starts, how long its threads are, where it is held"""

    def __init__(self, V, F, pin, gap, body_F, body_V, far=None, up=None, loose=1.0, cb=6e-7, ce=2e-9, drag=1.6):
        self.F, self.pin, self.gap = F.astype(np.int32), pin.astype(np.float64), gap.astype(np.float64)
        self.far = np.full(len(V), 9.0) if far is None else far.astype(np.float64)
        self.E, self.B = topology(V, F)
        V = V.astype(np.float64)
        self.L = np.linalg.norm(V[self.E[:, 0]] - V[self.E[:, 1]], axis=1) * loose
        self.LB = np.linalg.norm(V[self.B[:, 0]] - V[self.B[:, 1]], axis=1) * loose
        self.ring = rings(body_V, body_F)
        from scipy.spatial import cKDTree
        self.near0 = cKDTree(body_V).query(V)[1].astype(np.int32)
        self.cb, self.ce, self.drag = cb, ce, drag
        self.K, self.LK = np.zeros((0, 2), np.int32), np.zeros(0)
        if up is not None:                              # up: for every point the way back to the collar, the shoulder or the waistband
            t = cKDTree(V)
            K, LK = [], []
            for h, k in ((.045, .80), (.085, .78)):
                d, j = t.query(V + h * up)
                m = (d < .012) & (np.arange(len(V)) != j)
                K.append(np.stack([np.where(m)[0], j[m]], 1))
                LK.append(np.linalg.norm(V[K[-1][:, 0]] - V[K[-1][:, 1]], axis=1) * k)
            self.K, self.LK = np.concatenate(K).astype(np.int32), np.concatenate(LK)

    def run(self, frames, fps, wind, gust=.25, n=14, it=2, settle=0, heights=None, floor=None):
        """floor: function(frame) -> height of the ground
        frames: list or generator of (pinned places, body points, body normals); wind: function(frame) -> 3 or one vector -> positions per frame
        heights: an empty list gets the height of this garment over the body for every frame; a full one is the garment that lies below"""
        X = U = near = last = None
        out = []
        dt = 1 / fps / n
        W = wind if callable(wind) else (lambda i: np.asarray(wind, float))
        give = heights is not None and not heights
        none = np.zeros(len(self.ring))
        for i, fr in enumerate(frames):
            fr = tuple(np.ascontiguousarray(q, np.float64) for q in fr)
            if X is None:
                X, U, near, last = fr[0].copy(), np.zeros_like(fr[0]), self.near0.copy(), fr
            h0, h1 = (none, none) if give or heights is None else (heights[max(0, i - 1)], heights[i])
            step(X, U, near, last[0], fr[0], last[1], fr[1], last[2], fr[2], h0, h1, self.ring, self.E, self.L, self.B, self.LB, self.K, self.LK, self.F, self.pin, self.gap, self.far,
                 np.asarray(W(i), float), gust, i / fps, dt, n, self.cb, self.ce, self.drag, .55, it, -9.0 if floor is None else floor(i))
            last = fr
            if give:
                heights.append(height(X, near, fr[1], fr[2], self.ring, .055))
            if i >= settle:
                out.append(X.astype(np.float32))
        return out
