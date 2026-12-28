"""A gauze bandage as real cloth: a long strip wound three times around the knight's head, pulled tight, then let go.
Position based dynamics on the knight's distance field.   python cloth.py  -> build/edits/blindfold/cloth/*.npz (project .venv)

Knight units as in photo_set/solids.py: one board square = 1, he looks towards -x, y is up, z is his thickness."""
import math
import sys
from pathlib import Path

import numba as nb
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "build/edits/blindfold/cloth"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE.parent / "photo_set"))
VOX = 1 / 110
LO, HI = np.array([-.75, .10, -.55]), np.array([.85, 1.45, .55])


def head_sdf():
    """true distance to the knight (voxel grid), a little smoothed"""
    f = OUT / "head.npy"
    if f.exists():
        return np.load(f)
    import solids as S
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    p = S.profiles()[2]
    T = S._poly(np.vstack([p, p[::-1] * [-1, 1]]), np.arange(S.RW) / S.GR, np.arange(S.YH) / S.GR - S.Y0)
    K = S._poly(S.knight_outline(), np.arange(S.KNX) / S.KG + S.KX0, np.arange(S.KNY) / S.KG + S.KY0)
    G = S.knight_relief()
    ax = [np.arange(a, b, VOX) for a, b in zip(LO, HI)]
    g = S.volume(T, K, G, S.FE[0], 2, *ax)
    ins = g < 0
    d = (distance_transform_edt(~ins) - distance_transform_edt(ins)) * VOX
    d = gaussian_filter(d, .8).astype(np.float32)
    np.save(f, d)
    return d


@nb.njit(cache=True, fastmath=True, inline="always")
def samp(D, x, y, z):
    a, b, c = (x - LO[0]) / VOX, (y - LO[1]) / VOX, (z - LO[2]) / VOX
    nx, ny, nz = D.shape
    if a < 1 or b < 1 or c < 1 or a > nx - 3 or b > ny - 3 or c > nz - 3:
        return 1.0
    i, j, k = int(a), int(b), int(c)
    u, v, w = a - i, b - j, c - k
    r = 0.0
    for p in range(2):
        for q in range(2):
            for s in range(2):
                r += D[i + p, j + q, k + s] * (u if p else 1 - u) * (v if q else 1 - v) * (w if s else 1 - w)
    return r


@nb.njit(cache=True, fastmath=True)
def project(P, inv, I, J, rest, k):
    """distance constraints"""
    for n in range(len(I)):
        a, b = I[n], J[n]
        w = inv[a] + inv[b]
        if w == 0:
            continue
        dx, dy, dz = P[b, 0] - P[a, 0], P[b, 1] - P[a, 1], P[b, 2] - P[a, 2]
        L = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9
        s = k[n] * (L - rest[n]) / L / w
        P[a, 0] += inv[a] * s * dx
        P[a, 1] += inv[a] * s * dy
        P[a, 2] += inv[a] * s * dz
        P[b, 0] -= inv[b] * s * dx
        P[b, 1] -= inv[b] * s * dy
        P[b, 2] -= inv[b] * s * dz


@nb.njit(cache=True, fastmath=True)
def collide(P, Q, inv, D, thick, mu, pull=0.0):
    """keep the cloth outside the knight; friction against the last position Q"""
    e = .006
    for n in range(len(P)):
        if inv[n] == 0:
            continue
        d = samp(D, P[n, 0], P[n, 1], P[n, 2])
        t = thick[n]
        if pull > 0 and t < d < .25:                    # stretchy gauze: it wants to lie on the skin
            gx = samp(D, P[n, 0] + e, P[n, 1], P[n, 2]) - samp(D, P[n, 0] - e, P[n, 1], P[n, 2])
            gy = samp(D, P[n, 0], P[n, 1] + e, P[n, 2]) - samp(D, P[n, 0], P[n, 1] - e, P[n, 2])
            gz = samp(D, P[n, 0], P[n, 1], P[n, 2] + e) - samp(D, P[n, 0], P[n, 1], P[n, 2] - e)
            q = pull * min(1.0, (d - t) / .02) / (math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-9)
            P[n, 0] -= gx * q
            P[n, 1] -= gy * q
            P[n, 2] -= gz * q
        if d < t:
            gx = samp(D, P[n, 0] + e, P[n, 1], P[n, 2]) - samp(D, P[n, 0] - e, P[n, 1], P[n, 2])
            gy = samp(D, P[n, 0], P[n, 1] + e, P[n, 2]) - samp(D, P[n, 0], P[n, 1] - e, P[n, 2])
            gz = samp(D, P[n, 0], P[n, 1], P[n, 2] + e) - samp(D, P[n, 0], P[n, 1], P[n, 2] - e)
            q = math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-9
            gx, gy, gz = gx / q, gy / q, gz / q
            h = t - d
            P[n, 0] += gx * h
            P[n, 1] += gy * h
            P[n, 2] += gz * h
            vx, vy, vz = P[n, 0] - Q[n, 0], P[n, 1] - Q[n, 1], P[n, 2] - Q[n, 2]
            vn = vx * gx + vy * gy + vz * gz
            P[n, 0] -= mu * (vx - vn * gx)
            P[n, 1] -= mu * (vy - vn * gy)
            P[n, 2] -= mu * (vz - vn * gz)


@nb.njit(cache=True, fastmath=True)
def bend(P, inv, nu, nv, ku, kv):
    """pull every point towards the middle of its neighbours (stiffness against sharp creases)"""
    for i in range(nu):
        for j in range(nv):
            n = i * nv + j
            if inv[n] == 0:
                continue
            for c in range(3):
                s = 0.0
                if 0 < i < nu - 1:
                    s += ku * (.5 * (P[n - nv, c] + P[n + nv, c]) - P[n, c])
                if 0 < j < nv - 1:
                    s += kv * (.5 * (P[n - 1, c] + P[n + 1, c]) - P[n, c])
                P[n, c] += s


def hull_path(D, slope, y0, off):
    """the way a tight strip takes around the head at height y0 (+ slope * x): convex hull of the cross-section"""
    from scipy.spatial import ConvexHull
    xs = np.arange(-.5, .5, .006)
    zs = np.arange(-.3, .3, .006)
    pts = [(x, z) for x in xs for z in zs if samp(D, x, y0 + slope * (x + .17), z) < 0]
    h = np.array(pts)[ConvexHull(np.array(pts)).vertices]
    c = h.mean(0)
    h = np.vstack([h, h[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(h, axis=0).T))]
    t = np.linspace(0, s[-1], 400, endpoint=False)
    p = np.c_[np.interp(t, s, h[:, 0]), np.interp(t, s, h[:, 1])]
    k = 14                                              # round the corners a little
    p = sum(np.roll(p, i, 0) for i in range(-k, k + 1)) / (2 * k + 1)
    d = p - c
    n = np.c_[np.roll(p, -1, 0) - np.roll(p, 1, 0)]
    n = np.c_[n[:, 1], -n[:, 0]]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n *= np.sign((n * d).sum(1, keepdims=True))
    return p + n * off


def strip(D, turns=2.9, h=.0078, width=.150, slack=1.42, seed=3):
    """start position: the strip wound around the head.  Returns points (nu*nv, 3), grid size, uv (units), layer number"""
    r = np.random.default_rng(seed)
    slopes, ys = [.02, -.20, .17, -.05], [.862, .885, .862, .876]
    path, lay = [], []
    start = None
    for k in range(int(math.ceil(turns))):
        p = hull_path(D, slopes[k], ys[k], .012 + .008 * k)
        i0 = np.argmax(p[:, 0])                         # every turn begins at the back of the head
        p = np.roll(p, -i0, 0)
        if start is None:
            start = np.sign(p[10, 1])
        if np.sign(p[10, 1]) != start:
            p = np.roll(p[::-1], 1, 0)
        m = len(p) if k < turns - 1 else int(len(p) * (turns - k))
        for i in range(m):
            f = i / len(p)
            nxt = min(k + 1, 3)
            s_, y_ = slopes[k] * (1 - f) + slopes[nxt] * f, ys[k] * (1 - f) + ys[nxt] * f
            path.append((p[i, 0], y_ + s_ * (p[i, 0] + .17), p[i, 1]))
            lay.append(k + f)
    path, lay = np.array(path), np.array(lay)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    nu = int(s[-1] / h)
    t = np.linspace(0, s[-1], nu)
    c = np.c_[[np.interp(t, s, path[:, i]) for i in range(3)]].T
    L = np.interp(t, s, lay)
    nv = int(width * slack / h) + 1
    tan = np.gradient(c, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    up = np.array([0, 1., 0]) - tan * tan[:, 1:2]
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    out = np.cross(tan, up)
    out *= np.sign((out * (c - np.array([-.03, 0, 0]) * [1, 0, 1]) * [1, 0, 1]).sum(1, keepdims=True))
    v = np.linspace(-.5, .5, nv)
    # the strip is wider than the room it gets: it starts gathered into soft lengthwise pleats
    ph = r.uniform(0, 6.3, 3)
    P = np.zeros((nu, nv, 3))
    for j in range(nv):
        g = .0068 * (np.sin(v[j] * 2 * np.pi * 2.6 + ph[0] + 1.7 * np.sin(t * 2.9 + ph[1])) + .8 * np.sin(v[j] * 2 * np.pi * 4.3 + ph[2] + 1.2 * np.sin(t * 4.3)))
        wv = width * (1 + .10 * np.sin(t * 5.1 + 1) + .06 * np.sin(t * 11.3))
        P[:, j] = c + up * (v[j] * wv)[:, None] + out * (g + .006)[:, None]
    P += r.normal(0, .0006, P.shape)
    U = np.repeat((np.arange(nu) * h)[:, None], nv, 1)
    V = np.repeat((np.arange(nv) * h)[None], nu, 0)
    return P.reshape(-1, 3), nu, nv, np.c_[U.ravel(), V.ravel()], np.repeat(L, nv)


def constraints(nu, nv, h):
    I, J, R, K = [], [], [], []
    n = np.arange(nu * nv).reshape(nu, nv)
    for di, dj, k in ((1, 0, 1.0), (0, 1, .55), (1, 1, .18), (1, -1, .18), (2, 0, .25), (0, 2, .12)):
        a = n[max(0, 0):nu - di, max(0, -dj):nv - max(0, dj)]
        b = n[di:, max(0, dj):nv + min(0, dj)] if dj >= 0 else n[di:, 0:nv + dj]
        if dj < 0:
            a = n[0:nu - di, -dj:nv]
        I.append(a.ravel())
        J.append(b.ravel())
        R.append(np.full(a.size, h * math.hypot(di, dj)))
        K.append(np.full(a.size, k))
    I, J, R, K = (np.concatenate(x) for x in (I, J, R, K))
    q = np.random.default_rng(1).permutation(len(I))      # random order: no drift to one side
    return I[q].astype(np.int64), J[q].astype(np.int64), R[q], K[q]


def tails(D, at, n=2, h=.0078, seed=5):
    """two loose ends at the knot; returned as separate strips"""
    r = np.random.default_rng(seed)
    out = []
    for L, w, dz, ang in ((.66, .110, -.01, .80), (.44, .105, -.045, .28)):
        nu, nv = int(L / h), int(w / h)
        P = np.zeros((nu, nv, 3))
        for i in range(nu):
            s = i * h
            for j in range(nv):
                v = (j / (nv - 1) - .5) * w * min(1, .35 + s / .12)
                P[i, j] = at + np.array([s * math.sin(ang) + .010 * math.sin(9 * v / w + 3), -s * math.cos(ang) + v * .5, dz + v * .8 + .02 * math.sin(s * 9)])
        U = np.repeat((np.arange(nu) * h)[:, None], nv, 1)
        V = np.repeat((np.arange(nv) * h)[None], nu, 0)
        out.append((P.reshape(-1, 3), nu, nv, np.c_[U.ravel() + r.uniform(0, 1), V.ravel()]))
    return out


def tri(nu, nv, o=0):
    n = np.arange(nu * nv).reshape(nu, nv) + o
    a, b, c, d = n[:-1, :-1], n[1:, :-1], n[1:, 1:], n[:-1, 1:]
    return np.vstack([np.c_[a.ravel(), b.ravel(), c.ravel()], np.c_[a.ravel(), c.ravel(), d.ravel()]])


def wrap():
    """tighten the strip on the head -> rest state used for the first frame"""
    D = head_sdf()
    h = .0078
    P, nu, nv, uv, L = strip(D, h=h)
    I, J, R, K = constraints(nu, nv, h)
    along = np.abs(J - I) % nv == 0
    R = R * np.where(along, .968, 1.0)
    inv = np.ones(len(P))
    thick = .004 + .0050 * L
    Q = P.copy()
    # the ends are held at the knot
    e0, e1 = np.arange(0, nv), np.arange((nu - 1) * nv, nu * nv)
    inv[e0] = inv[e1] = 0
    for s in range(260):
        N = P + .90 * (P - Q) * .6
        N[:, 1] -= 1.2e-5
        N[inv == 0] = P[inv == 0]
        Q = P.copy()
        P = N
        for _ in range(14):
            project(P, inv, I, J, R, K * .9)
            bend(P, inv, nu, nv, .06, .03)
            collide(P, Q, inv, D, thick, .22, .00055)
    knot = P[e1].mean(0) + np.array([.012, 0, 0])
    T = []
    for p, a, b, u in tails(D, knot):
        i, j, r, k = constraints(a, b, h)
        w = np.ones(len(p))
        w[:b] = 0
        q = p.copy()
        for s in range(150):
            m = p + (p - q) * .96
            wind = np.array([2.0e-4 * (1 + .5 * math.sin(s * .09)), -1.35e-4, 4e-5 * math.sin(s * .13)])
            m += wind
            m[w == 0] = p[w == 0]
            q = p.copy()
            p = m
            for _ in range(10):
                project(p, w, i, j, r, k * .9)
                bend(p, w, a, b, .10, .05)
                collide(p, q, w, D, np.full(len(p), .012), .2)
        T.append((p, a, b, u))
    np.savez(OUT / "wrap.npz", P=P, nu=nu, nv=nv, uv=uv, L=L, knot=knot, **{f"t{k}_{n}": v for k, t in enumerate(T) for n, v in zip(("P", "nu", "nv", "uv"), t)})
    print("wrap:", nu, "x", nv, "points; knot at", knot.round(3), "; mean distance to the head", round(float(np.mean([samp(D, *p) for p in P[::37]])), 4))


def fall(sec=2.5, fps=30, sub=3):
    """the bandage comes loose, slips over the nose and falls"""
    D = head_sdf()
    z = np.load(OUT / "wrap.npz")
    P, nu, nv, L = z["P"].copy(), int(z["nu"]), int(z["nv"]), z["L"]
    h = .0078
    I, J, R, K = constraints(nu, nv, h)
    keep = np.floor(L[I]) == np.floor(L[J])             # the turns part at the back of the head
    I, J, R, K = I[keep], J[keep], R[keep], K[keep]
    inv = np.ones(len(P))
    parts = [(P, P.copy(), I, J, R, K, nu, nv, .004 + .0050 * L)]
    for k in range(2):
        p, a, b = z[f"t{k}_P"].copy(), int(z[f"t{k}_nu"]), int(z[f"t{k}_nv"])
        parts.append([p, p.copy(), *constraints(a, b, h), a, b, np.full(len(p), .012)])
    parts = [list(x) for x in parts]
    e1 = np.arange((nu - 1) * nv, nu * nv)
    off = [parts[k + 1][0][:parts[k + 1][7]] - parts[0][0][e1].mean(0) for k in range(2)]
    knot0 = z["knot"] - parts[0][0][e1].mean(0)
    n = int(sec * fps)
    dt = 1 / (fps * sub)
    frames = []
    for f in range(n):
        c = parts[0][0][e1].mean(0)
        frames.append([x[0].astype(np.float32).copy() for x in parts] + [(c + knot0).astype(np.float32)])
        for s in range(sub):
            t = f / fps + s * dt
            loose = min(1.0, t / .30)
            g = 2.3 * dt * dt * (.15 + .85 * loose)
            for m, x in enumerate(parts):
                p, q, i, j, r, k, a, b, th = x
                v = (p - q) * (.985 if m == 0 else .975)
                N = p + v
                N[:, 1] -= g
                N[:, 0] -= .55 * dt * dt * loose * (1 + .5 * np.sin(t * 5 + p[:, 1] * 9))
                N[:, 2] -= .50 * dt * dt * loose * np.sin(t * 4 + p[:, 0] * 7)
                w = np.ones(len(p))
                if m:
                    N[:b] = parts[0][0][e1].mean(0) + off[m - 1]
                    w[:b] = 0
                x[1] = p.copy()
                p = N
                rr = r * (1 + .10 * loose) if m == 0 else r
                for _ in range(9):
                    project(p, w, i, j, rr, k * .85)
                    bend(p, w, a, b, .05, .03)
                    collide(p, x[1], w, D, th, .16 * (1 - loose) + .012, .0003 * (1 - loose))
                x[0] = p
    np.savez(OUT / "fall.npz", n=n, nu=nu, nv=nv, uv=z["uv"], L=L, dims=[[parts[k + 1][6], parts[k + 1][7]] for k in range(2)], uv0=z["t0_uv"], uv1=z["t1_uv"],
             P=np.stack([x[0] for x in frames]), T0=np.stack([x[1] for x in frames]), T1=np.stack([x[2] for x in frames]), knot=np.stack([x[3] for x in frames]))
    print("fall:", n, "frames; cloth height over time", [round(float(x[0][:, 1].mean()), 2) for x in frames[::8]])


if __name__ == "__main__":
    if "fall" in sys.argv:
        fall()
        sys.exit()
    import time
    t = time.time()
    wrap()
    print(round(time.time() - t, 1), "s")
