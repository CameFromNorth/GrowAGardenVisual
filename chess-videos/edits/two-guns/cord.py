"""The goal net of the 3D pictures: simulated cord (position based dynamics); the light goes into the top corner.
$V cord.py  ->  art3d/net3.npz"""
import math
from pathlib import Path

import numba as nb
import numpy as np

import act as A

OUT = Path(__file__).resolve().parent.parent.parent / "build/edits/stoppage-time/art3d"

CELL = .105
NT, NB = 9, 21                                          # rows on the roof and down the back
TOPD, BOTD = .95, 1.55
SUB, FPS2 = 10, 60                                      # the simulation has 60 pictures a second


@nb.njit(cache=True, fastmath=True)
def step(P, Q, inv, I, J, L, n, g, damp, ball, rb, stretch):
    N = P.shape[0]
    for k in range(N):
        if inv[k] > 0:
            for c in range(3):
                v = (P[k, c] - Q[k, c]) * damp
                Q[k, c] = P[k, c]
                P[k, c] += v
            P[k, 2] -= g
        else:
            Q[k] = P[k]
    for it in range(n):
        for e in range(len(I)):
            a, b = I[e], J[e]
            w = inv[a] + inv[b]
            if w == 0:
                continue
            d0, d1, d2 = P[b, 0] - P[a, 0], P[b, 1] - P[a, 1], P[b, 2] - P[a, 2]
            l = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2) + 1e-12
            if l <= L[e]:                               # cord does not push
                continue
            s = stretch * (l - L[e]) / l / w
            P[a, 0] += inv[a] * s * d0
            P[a, 1] += inv[a] * s * d1
            P[a, 2] += inv[a] * s * d2
            P[b, 0] -= inv[b] * s * d0
            P[b, 1] -= inv[b] * s * d1
            P[b, 2] -= inv[b] * s * d2
        for k in range(N):                              # the ball pushes the cord in front of it
            if inv[k] == 0:
                continue
            d0, d2 = P[k, 0] - ball[0], P[k, 2] - ball[2]
            r2 = d0 * d0 + d2 * d2
            if r2 < rb * rb and P[k, 1] > ball[1] - 3 * rb:       # pushed along the shot, so that it cannot slip through
                y = ball[1] + math.sqrt(rb * rb - r2)
                if P[k, 1] < y:
                    P[k, 1] = y
            if P[k, 2] < .004:
                P[k, 2] = .004


def rest():
    nc = int(round((A.GX1 - A.GX0) / CELL)) + 1
    x = np.linspace(A.GX0, A.GX1, nc)
    P = np.zeros((NT + NB, nc, 3))
    for i in range(NT + NB):
        if i <= NT:
            f = i / NT
            y, z = 8 + TOPD * f, A.GH - .04 * f
        else:
            f = (i - NT) / (NB - 1)
            y, z = 8 + TOPD + (BOTD - TOPD) * f, (A.GH - .04) * (1 - f)
        P[i] = np.stack([x, np.full(nc, y), np.full(nc, z)], 1)
    return P


def sim(nf=110):
    R = rest()
    na, nc = R.shape[:2]
    P = R.reshape(-1, 3).copy()
    n = np.arange(na * nc).reshape(na, nc)
    I = np.concatenate([n[:-1].ravel(), n[:, :-1].ravel()])
    J = np.concatenate([n[1:].ravel(), n[:, 1:].ravel()])
    L = np.linalg.norm(P[J] - P[I], axis=1) * 1.05
    q = np.random.default_rng(2).permutation(len(I))
    I, J, L = I[q], J[q], L[q]
    inv = np.ones(len(P))
    inv[n[0]] = inv[n[-1]] = 0
    inv[n[:, 0]] = inv[n[:, -1]] = 0
    Q = P.copy()
    far = np.array([0, -9., 0])
    for _ in range(600):
        step(P, Q, inv, I, J, L, 30, 1.2e-5, .97, far, .01, .5)
    out, balls = [], []
    at = lambda f: A.caught(A.NET + max(0, f - 10) / FPS2 / A.P.BEAT) + np.array([.35, -1.35, 0]) * min(0, (f - 10)) * -.22 * np.array([1, 1, 1])
    for f in range(nf):
        out.append(P.reshape(na, nc, 3).astype(np.float32).copy())
        balls.append(at(f))
        for k in range(SUB):
            step(P, Q, inv, I, J, L, 26, 2.2e-6, .990, at(f + (k + 1) / SUB), A.RB + .02, .55)
    out = np.stack(out)
    np.savez(OUT / "net3.npz", P=out, ball=np.array(balls))
    print("net", na, "x", nc, "deepest:", [round(float(v), 2) for v in out[:, :, :, 1].max((1, 2))[::10]])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sim()
