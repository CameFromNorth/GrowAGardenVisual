"""Triangles to pixels: a z-buffer in numba, split into bands that run on all threads."""
import math
import os

import numba as nb
import numpy as np

if "PLAYERS_THREADS" in os.environ:
    nb.set_num_threads(min(nb.config.NUMBA_NUM_THREADS, int(os.environ["PLAYERS_THREADS"])))

NEAR = .04


@nb.njit(cache=True, fastmath=True)
def project(V, P, sx, sy):
    """world points -> screen x, y (pixels) and distance along the view axis; P = K [R | t]"""
    S = np.empty((len(V), 3), np.float32)
    for i in range(len(V)):
        x, y, z = V[i, 0], V[i, 1], V[i, 2]
        w = P[2, 0] * x + P[2, 1] * y + P[2, 2] * z + P[2, 3]
        q = 1 / w if abs(w) > 1e-6 else 1e6
        S[i, 0] = (P[0, 0] * x + P[0, 1] * y + P[0, 2] * z + P[0, 3]) * q * sx
        S[i, 1] = (P[1, 0] * x + P[1, 1] * y + P[1, 2] * z + P[1, 3]) * q * sy
        S[i, 2] = w
    return S


@nb.njit(cache=True, fastmath=True, parallel=True)
def raster(S, F, Z, I, first=0, bands=24):
    """Z: 1 / distance (0 = nothing), I: triangle number + first"""
    H, W = Z.shape
    for b in nb.prange(bands):
        ya, yb = H * b // bands, H * (b + 1) // bands
        for t in range(len(F)):
            i0, i1, i2 = F[t, 0], F[t, 1], F[t, 2]
            y0, y1, y2 = S[i0, 1], S[i1, 1], S[i2, 1]
            lo, hi = min(y0, y1, y2), max(y0, y1, y2)
            if hi < ya or lo > yb:
                continue
            w0, w1, w2 = S[i0, 2], S[i1, 2], S[i2, 2]
            if w0 < NEAR or w1 < NEAR or w2 < NEAR:
                continue
            x0, x1, x2 = S[i0, 0], S[i1, 0], S[i2, 0]
            xl, xh = min(x0, x1, x2), max(x0, x1, x2)
            if xh < 0 or xl > W:
                continue
            ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if ar == 0:
                continue
            q = 1 / ar
            a0, a1, a2 = q / w0, q / w1, q / w2
            r0, r1 = max(ya, int(math.ceil(lo - .5))), min(yb - 1, int(math.floor(hi - .5)))
            c0, c1 = max(0, int(math.ceil(xl - .5))), min(W - 1, int(math.floor(xh - .5)))
            for y in range(r0, r1 + 1):
                py = y + .5
                for x in range(c0, c1 + 1):
                    px = x + .5
                    b0 = (x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)
                    b1 = (x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)
                    b2 = ar - b0 - b1
                    if ar > 0:
                        if b0 < 0 or b1 < 0 or b2 < 0:
                            continue
                    elif b0 > 0 or b1 > 0 or b2 > 0:
                        continue
                    z = b0 * a0 + b1 * a1 + b2 * a2
                    if z > Z[y, x]:
                        Z[y, x] = z
                        I[y, x] = t + first


@nb.njit(cache=True, fastmath=True)
def normals(V, F):
    """smooth vertex normals"""
    N = np.zeros_like(V)
    for t in range(len(F)):
        a, b, c = F[t, 0], F[t, 1], F[t, 2]
        ux, uy, uz = V[b, 0] - V[a, 0], V[b, 1] - V[a, 1], V[b, 2] - V[a, 2]
        vx, vy, vz = V[c, 0] - V[a, 0], V[c, 1] - V[a, 1], V[c, 2] - V[a, 2]
        x, y, z = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        for i in (a, b, c):
            N[i, 0] += x
            N[i, 1] += y
            N[i, 2] += z
    for i in range(len(N)):
        q = math.sqrt(N[i, 0] ** 2 + N[i, 1] ** 2 + N[i, 2] ** 2) + 1e-12
        N[i, 0] /= q
        N[i, 1] /= q
        N[i, 2] /= q
    return N


def tris(Q):
    return np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]).astype(np.int32)


def camera(eye, target, focal, size=(1080, 1920), up=(0, 0, 1), shift=(0, 0), roll=0.0):
    """P = K [R | t]: world metres -> pixels (x right, y down); focal in pixels"""
    o, t = np.asarray(eye, float), np.asarray(target, float)
    f = t - o
    f /= np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, float))
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    if roll:
        c, s = math.cos(roll), math.sin(roll)
        r, d = c * r + s * d, -s * r + c * d
    R = np.stack([r, d, f])
    K = np.array([[focal, 0, size[0] / 2 + shift[0]], [0, focal, size[1] / 2 + shift[1]], [0, 0, 1.0]])
    return K @ np.hstack([R, (-R @ o)[:, None]])


def clay(V, F, P, size=(1080, 1920), light=(-.5, .6, .8), N=None):
    """plain grey picture, for looking at shapes"""
    W, H = size
    S = project(V.astype(np.float32), P, 1.0, 1.0)
    Z, I = np.zeros((H, W), np.float32), np.full((H, W), -1, np.int32)
    raster(S, F, Z, I)
    N = normals(V.astype(np.float32), F) if N is None else N
    l = np.asarray(light, float)
    l = l / np.linalg.norm(l)
    im = np.full((H, W), 235, np.uint8)
    m = I >= 0
    n = N[F[I[m]]].mean(1)
    im[m] = np.clip(60 + 80 * (n @ l + 1), 0, 255)
    return im
