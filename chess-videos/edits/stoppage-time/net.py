"""The goal net: simulated cord (position based dynamics) and its photo-real picture (Mitsuba curves, thin lens).
build/edits/photo_set/venv/bin/python net.py sim | shot <frame> [scale] [spp]
World: x = files 0..8, y = ranks 0..8 (Black's goal line at y = 8), z up; 1 = one board square."""
import math
import sys

import numba as nb
import numpy as np

import shots3d as S3
from shots3d import ART, M, R, camera, cv2, mi, project, rect, shoot

GX0, GX1, GH = 2.25, 5.75, 1.30                         # posts and crossbar
CELL = .0875
NC = int(round((GX1 - GX0) / CELL)) + 1                 # columns
NT, NB = 9, 16                                          # rows on top (crossbar -> back edge) and down the back
TOPD, BOTD = .78, 1.12                                  # depth of the net at the top and at the ground
RBALL = .118
NAR = NT + NB


def rest():
    """the hanging net, row 0 = crossbar, last row = ground"""
    P = np.zeros((NAR, NC, 3))
    for j in range(NC):
        x = GX0 + j * CELL
        for i in range(NAR):
            if i <= NT:
                f = i / NT
                P[i, j] = (x, 8 + TOPD * f, GH - .03 * f)
            else:
                f = (i - NT) / (NB - 1)
                P[i, j] = (x, 8 + TOPD + (BOTD - TOPD) * f, (GH - .03) * (1 - f))
    return P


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


HIT = np.array([3.55, 8.95, .64])                       # where the light meets the net


def ball_at(f):
    """position over the slow-motion frames: in at full speed, caught, a little back, then down"""
    t = (f - 10) / 30
    y0 = HIT[1] - RBALL - .02
    if t < 0:
        return np.array([HIT[0] + .22 * t, y0 + 2.6 * t, HIT[2] + .22 * t])
    d = 1.20 * (1 - math.exp(-t / .22)) * (1 - .26 * max(0, t - .45) / 1.2)
    return np.array([HIT[0] + .10 * (1 - math.exp(-t / .5)), y0 + d, HIT[2] + .06 * (1 - math.exp(-t / .3)) - .10 * max(0, t - .75) ** 2])


def sim(nf=66):
    P = rest().reshape(-1, 3)
    n = np.arange(NAR * NC).reshape(NAR, NC)
    I = np.concatenate([n[:-1].ravel(), n[:, :-1].ravel()])
    J = np.concatenate([n[1:].ravel(), n[:, 1:].ravel()])
    L = np.linalg.norm(P[J] - P[I], axis=1) * 1.035     # it hangs a little loose
    q = np.random.default_rng(2).permutation(len(I))
    I, J, L = I[q], J[q], L[q]
    inv = np.ones(len(P))
    inv[n[0]] = 0
    inv[n[-1]] = 0
    inv[n[:, 0]] = inv[n[:, -1]] = 0
    Q = P.copy()
    far = np.array([0, -9., 0])
    for _ in range(500):
        step(P, Q, inv, I, J, L, 30, 1.2e-5, .97, far, .01, .5)
    out, balls = [], []
    sub = 10
    for f in range(nf):
        out.append(P.reshape(NAR, NC, 3).astype(np.float32).copy())
        balls.append(ball_at(f))
        for s in range(sub):
            step(P, Q, inv, I, J, L, 26, 2.2e-6, .990, ball_at(f + (s + 1) / sub), RBALL, .55)
    np.savez(ART / "net.npz", P=np.stack(out), ball=np.array(balls))
    d = np.stack(out)[:, :, :, 1].max((1, 2))
    print("net:", NAR, "x", NC, "deepest point over time:", [round(float(x), 2) for x in d[::6]])


CAM = dict(eye=(4.44, 11.80, .24), tgt=(3.56, 9.0, .70), fov=39)


def shot(f, q, spp):
    z = np.load(ART / "net.npz")
    P, b = z["P"][f].astype(float), z["ball"][f]
    w, h = int(1080 * q), int(1920 * q)
    lines = [P[i] for i in range(NAR)] + [P[:, j] for j in range(NC)]
    r0 = .0060
    r = np.random.default_rng(1)
    with open(ART / "net.txt", "w") as o:
        for k, l in enumerate(lines):
            t = np.linspace(0, len(l) - 1, (len(l) - 1) * 4 + 1)
            p = np.stack([np.interp(t, np.arange(len(l)), l[:, c]) for c in range(3)], 1)
            p[1:-1] += r.normal(0, .0011, (len(p) - 2, 3))
            p = np.vstack([p[0], p, p[-1]])
            o.write("\n".join(f"{a:.5f} {c:.5f} {d:.5f} {r0:.5f}" for a, c, d in p) + "\n\n")
        for i in range(0, NAR):                         # knots
            for j in range(0, NC):
                a = P[i, j]
                o.write("\n".join(f"{a[0] + k * .004:.5f} {a[1]:.5f} {a[2] + k * .004:.5f} {r0 * 1.75:.5f}" for k in (-1, -.3, .3, 1)) + "\n\n")
    cord = dict(type="principled", base_color=dict(type="rgb", value=.78), roughness=.55, specular=.35)
    parts = dict(net=dict(type="bsplinecurve", filename=str(ART / "net.txt"), bsdf=cord))
    bar = dict(type="principled", base_color=dict(type="rgb", value=.85), roughness=.25, specular=.5, clearcoat=.6, clearcoat_gloss=.9)
    for k, (a, c) in enumerate((((GX0, 8, 0), (GX0, 8, GH)), ((GX1, 8, 0), (GX1, 8, GH)), ((GX0 - .02, 8, GH), (GX1 + .02, 8, GH)))):
        parts[f"post{k}"] = dict(type="cylinder", p0=list(a), p1=list(c), radius=.032, bsdf=bar)
    e, t = np.array(CAM["eye"]), np.array(CAM["tgt"])
    cam = camera(e, t, CAM["fov"], w, h)
    cam.update(type="thinlens", aperture_radius=.012, focus_distance=float(np.linalg.norm(b + [0, RBALL, 0] - e)))
    L = dict(ball=[dict(type="sphere", center=b.tolist(), radius=RBALL * .72, emitter=dict(type="area", radiance=dict(type="rgb", value=16.0)))],
             flood=[rect((-1.5, 3.0, 5.5), (4, 8.6, .8), 1.4, .8, 15), rect((9.5, 3.5, 5.0), (4, 8.6, .8), 1.2, .8, 13)], back=[rect((4, 14.5, 4.5), (4, 9, .8), 1.5, .6, 3.0)])
    out = {}
    for k, l in L.items():
        v, al, n, _ = shoot(parts, cam, l, spp, depth=3)
        out[k] = v.astype(np.float16)
        out["a_" + k] = al.astype(np.float16)
    np.savez(ART / f"netshot_{f:03d}.npz", ball_px=project(e, t, CAM["fov"], w, h, b), **out)


if __name__ == "__main__":
    import time
    t0 = time.time()
    if sys.argv[1] == "sim":
        sim()
    else:
        shot(int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else .5, int(sys.argv[4]) if len(sys.argv) > 4 else 24)
    print(sys.argv[1], round(time.time() - t0, 1), "s")
