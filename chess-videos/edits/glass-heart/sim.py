"""Splinters: a glass piece is cut into convex cells (Voronoi cells clipped by the skin of the piece), thrown, slowed down, left lying on the board.

Time tau is the clock of the splinters; plan of the shot decides how fast it runs. Units: squares and tau."""
import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection, cKDTree

G = 2.6                                                  # gravity
BOARD = 4.28                                             # beyond this they fall to the floor


def cells(V, N, n, rng, stretch=2.2, minr=.0):
    """V, N skin of the piece (z up, centre at x = y = 0). -> list of (vertices relative to centre, faces), centres"""
    top = V[:, 2].max()
    t = cKDTree(V)
    P = []
    while len(P) < n:                                    # points inside the piece
        q = np.c_[rng.uniform(V[:, 0].min(), V[:, 0].max(), 4000), rng.uniform(V[:, 1].min(), V[:, 1].max(), 4000), rng.uniform(0, top, 4000)]
        d, i = t.query(q)
        inside = ((q - V[i]) * N[i]).sum(1) < -.004
        P += list(q[inside])
    P = np.array(P[:n])
    A = np.linalg.qr(rng.normal(size=(3, 3)))[0] @ np.diag([1, 1, 1 / stretch])          # stretched metric: long splinters
    A = A @ np.linalg.qr(rng.normal(size=(3, 3)))[0]
    Q = P @ A.T
    kd = cKDTree(Q)
    out, cen = [], []
    skin = t.query(P, k=1)[1]
    M = A.T @ A
    for k in range(n):
        nb = kd.query(Q[k], k=min(n, 26))[1][1:]
        a = 2 * (P[nb] - P[k]) @ M
        b = -(np.einsum("ij,jk,ik->i", P[nb], M, P[nb]) - P[k] @ M @ P[k])
        hs = [np.c_[a, b]]
        # skin: tangent planes at a few skin points near the cell
        s = t.query(P[k] + rng.normal(0, .05, (10, 3)), k=1)[1]
        s = np.r_[skin[k], s]
        nn = N[s]
        ok = (nn * (P[k] - V[s])).sum(1) < -.002
        hs.append(np.c_[nn[ok], -(nn[ok] * V[s][ok]).sum(1)])
        r = .22                                          # never larger than this
        for ax in np.eye(3):
            hs += [np.r_[ax, -(P[k] @ ax + r)][None], np.r_[-ax, P[k] @ ax - r][None]]
        H = np.vstack(hs)
        H /= np.linalg.norm(H[:, :3], axis=1, keepdims=True)
        try:
            X = HalfspaceIntersection(H, P[k]).intersections
            X = X[np.isfinite(X).all(1)]
            h = ConvexHull(X)
        except Exception:
            continue
        v = X[h.vertices]
        ix = {o: i for i, o in enumerate(h.vertices)}
        F = np.array([[ix[i] for i in s] for s in h.simplices])
        c = v.mean(0)
        fn = np.cross(v[F[:, 1]] - v[F[:, 0]], v[F[:, 2]] - v[F[:, 0]])
        fl = (fn * (v[F[:, 0]] - c)).sum(1) < 0
        F[fl] = F[fl][:, ::-1]
        out.append(((v - c) * .985, F))
        cen.append(c)
    return out, np.array(cen)


def dust(n, V, N, rng, size=(.006, .030)):
    """thin sharp needles and flakes from the skin"""
    out, cen = [], []
    i = rng.choice(len(V), n)
    for k in range(n):
        s = size[0] * (size[1] / size[0]) ** rng.random()
        v = rng.normal(size=(4, 3))
        v = v / np.linalg.norm(v, axis=1, keepdims=True) * s * [1.9, .8, .30]
        v -= v.mean(0)
        try:
            h = ConvexHull(v)
        except Exception:
            continue
        F = h.simplices.copy()
        fn = np.cross(v[F[:, 1]] - v[F[:, 0]], v[F[:, 2]] - v[F[:, 0]])
        fl = (fn * v[F[:, 0]]).sum(1) < 0
        F[fl] = F[fl][:, ::-1]
        out.append((v, F))
        cen.append(V[i[k]] - N[i[k]] * .02)
    return out, np.array(cen)


def quat(axis, ang):
    s = np.sin(ang / 2)
    return np.c_[np.cos(ang / 2), axis * s[:, None]]


def rot(q):
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


class Burst:
    """thrown = velocity field: away from the point of the blow plus the direction of the blow"""
    def __init__(s, V, N, at, blow, hit, n=520, ndust=700, seed=5, power=1.0, up=.9, avoid=(), other=(-.62, .70)):
        r = np.random.default_rng(seed)
        A, ca = cells(V, N, n, r)
        B, cb = dust(ndust, V, N, r)
        s.parts, s.cen = A + B, np.vstack([ca, cb]) if len(B) else ca
        m = len(s.parts)
        s.size = np.array([np.linalg.norm(v, axis=1).max() for v, _ in s.parts])
        d = s.cen - np.asarray(hit)
        dist = np.linalg.norm(d, axis=1, keepdims=True)
        e = d / np.maximum(dist, 1e-6)
        k = np.exp(-dist / .55)
        small = np.clip(.10 / np.maximum(s.size, .012), .55, 3.2)[:, None] ** .55
        s.v = (e * (1.15 + 1.4 * k) + np.asarray(blow) * (.55 + 1.7 * k) + r.normal(0, .30, (m, 3)) + [0, 0, up * .55]) * small * power
        s.v[:, 2] += up * .5 * r.random(m)
        o = r.random(m) < .24                                                          # some fly on, towards the king
        s.v[o, :2] = s.v[o, :2] * .5 + np.array(other) * r.uniform(.3, 1.5, (o.sum(), 1))
        ax = r.normal(size=(m, 3))
        s.ax = ax / np.linalg.norm(ax, axis=1, keepdims=True)
        s.w = r.uniform(1.5, 7.5, m) * small[:, 0] * r.choice([-1, 1], m)
        s.at = np.array([*at, 0.0])
        s.rng = r
        s.avoid = [np.array(a) for a in avoid]                                         # (x, y, radius) of standing pieces
        s.integrate()

    def integrate(s, dt=.01, T=4.0):
        """steps with bounces; stored on a grid of tau"""
        m = len(s.parts)
        n = int(T / dt) + 1
        P, Q = np.empty((n, m, 3), np.float32), np.empty((n, m), np.float32)
        p, v, w = s.cen + s.at, s.v.copy(), s.w.copy()
        a = np.zeros(m)
        flat = np.minimum(.35 * s.size, .05)
        for i in range(n):
            P[i], Q[i] = p, a
            v[:, 2] -= G * dt
            p = p + v * dt
            a = a + w * dt
            on = np.maximum(abs(p[:, 0]), abs(p[:, 1])) < BOARD
            ground = np.where(on, 0.0, -.9)
            hit = p[:, 2] < ground + flat
            hit &= (p[:, 2] > ground - .5) | ~on
            v[hit, 2] = np.where(v[hit, 2] < -.12, -v[hit, 2] * .32, 0)
            v[hit, :2] *= .72
            w[hit] *= .62
            p[hit, 2] = ground[hit] + flat[hit]
            for c in s.avoid:
                d = p[:, :2] - c[:2]
                r = np.linalg.norm(d, axis=1)
                k = (r < c[2]) & (p[:, 2] < 1.1)
                p[k, :2] = c[:2] + d[k] / np.maximum(r[k], 1e-6)[:, None] * c[2]
                v[k, :2] *= .5
        s.P, s.Q, s.dt = P, Q, dt

    def near(s, cam, spots, seed=2):
        """large pieces that fly past the lens: (u, v) in the picture, distance, size. They are thrown there in the first instants and then hang"""
        r = np.random.default_rng(seed)
        s.close = []
        for u, v, dep, size in spots:
            k = cam.lens / 36
            ray = cam.fw + (u - .5) / k * cam.rt - (v - .5) * 16 / 9 / k * cam.up
            q = r.normal(size=(9, 3))
            q = q / np.linalg.norm(q, axis=1, keepdims=True) * size * [1.0, .55, .20]
            h = ConvexHull(q)
            F = h.simplices.copy()
            fn = np.cross(q[F[:, 1]] - q[F[:, 0]], q[F[:, 2]] - q[F[:, 0]])
            fl = (fn * q[F[:, 0]]).sum(1) < 0
            F[fl] = F[fl][:, ::-1]
            ax = r.normal(size=3)
            s.close.append((q, F, s.at + [0, 0, r.uniform(.4, 1.1)], cam.loc + ray * dep, ((u - .5) * cam.rt - (v - .5) * .6 * cam.up) * .55, ax / np.linalg.norm(ax), r.uniform(0, 6), r.uniform(1.0, 2.6)))

    def close_at(s, tau):
        V, F, o = [], [], 0
        for q, f, a, b, d, ax, p0, w in s.close:
            e = 1 - (1 - min(1.0, tau / .15)) ** 2.5
            p = a + (b - a) * e + d * max(0, tau - .10) + np.array([0, 0, -.65 * G * max(0, tau - .50) ** 2])
            V.append(q @ rot(quat(ax[None], np.array([p0 + w * (tau + 2 * min(tau, .15))])))[0].T + p)
            F.append(f + o)
            o += len(q)
        return np.vstack(V), np.vstack(F)

    def mesh(s, tau, keep=None, scale=None):
        """one mesh of all splinters at time tau -> V, F"""
        f = min(max(tau, 0) / s.dt, len(s.P) - 1.001)
        i, u = int(f), f - int(f)
        p, a = s.P[i] * (1 - u) + s.P[i + 1] * u, s.Q[i] * (1 - u) + s.Q[i + 1] * u
        if hasattr(s, "late") and .52 < tau < 2:         # what flew highest comes down with the mate, spread over the picture
            e = tau - .52
            p = p.copy()
            p[s.late, :2] += s.late_side * e
            p[s.late, 2] = np.maximum(p[s.late, 2] - 9 * e * e, .02)
        R = rot(quat(s.ax, a))
        V, F, o = [], [], 0
        for k, (v, fa) in enumerate(s.parts):
            if keep is not None and not keep[k]:
                continue
            q = v @ R[k].T
            if scale is not None:
                q = q * scale
            z = p[k, 2]
            lo = q[:, 2].min()
            g = 0.0 if max(abs(p[k, 0]), abs(p[k, 1])) < BOARD else -.9
            if z + lo < g + .002 and z > g - .3:
                z = g + .002 - lo                         # nothing sinks into the board
            V.append(q + [p[k, 0], p[k, 1], z])
            F.append(fa + o)
            o += len(v)
        return np.vstack(V), np.vstack(F)
