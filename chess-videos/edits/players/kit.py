"""Clothes and boots for a body.  Runs once per kind in build/edits/players/venv (gpytoolbox, scikit-image); called by assets.py.

shirt and shorts   cut out of the body's surface, pulled smooth, widened, remeshed to even triangles: the cloth that cloth.py lets fall
socks and gloves   a second skin
boots              modelled as a distance field: upper, sole plate, studs"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree

from body import J

UP = np.array([0, 0, 1.0])


def compact(V, F, *att):
    used = np.unique(F)
    m = np.full(len(V), -1)
    m[used] = np.arange(len(used))
    return (V[used], m[F].astype(np.int32), *(a[used] for a in att))


def clip(V, F, f, *att):
    """keep the part of the triangles where f >= 0; cut edges get new points"""
    f = np.where(np.abs(f) < 1e-7, 1e-7, f)
    s = f[F] > 0
    k = s.sum(1)
    out = [F[k == 3]]
    A, new, idx = [V, *att], [[] for _ in range(1 + len(att))], {}
    n = len(V)

    def cut(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in idx:
            t = f[a] / (f[a] - f[b])
            for q, x in zip(new, A):
                q.append(x[a] + t * (x[b] - x[a]))
            idx[key] = n + len(idx)
        return idx[key]
    tri = []
    for t, q in zip(F[(k == 1) | (k == 2)], s[(k == 1) | (k == 2)]):
        if q.sum() == 1:
            i = int(np.argmax(q))
            a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
            tri.append((a, cut(a, b), cut(a, c)))
        else:
            i = int(np.argmin(q))
            a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
            p, r = cut(b, a), cut(c, a)
            tri += [(b, c, r), (b, r, p)]
    if tri:
        out.append(np.array(tri))
        A = [np.concatenate([x, np.array(q)]) for x, q in zip(A, new)]
    return compact(A[0], np.concatenate(out).astype(np.int64), *A[1:])


def edges(F):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    u, c = np.unique(e, axis=0, return_counts=True)
    return u, c


def border(F):
    u, c = edges(F)
    return u[c == 1]


def lap(F, n, fix_border=True):
    """uniform mean of the neighbours; border points only see the border"""
    u, c = edges(F)
    b = np.zeros(n, bool)
    b[u[c == 1].ravel()] = True
    e = np.concatenate([u[c == 1], u[(c > 1) & ~b[u[:, 0]]], u[(c > 1) & ~b[u[:, 1]]][:, ::-1]]) if fix_border else u
    if fix_border:
        be = u[c == 1]
        i = np.concatenate([be[:, 0], be[:, 1], u[c > 1][:, 0], u[c > 1][:, 1]])
        j = np.concatenate([be[:, 1], be[:, 0], u[c > 1][:, 1], u[c > 1][:, 0]])
        keep = np.concatenate([np.ones(2 * len(be), bool), ~b[u[c > 1][:, 0]], ~b[u[c > 1][:, 1]]])
        i, j = i[keep], j[keep]
    else:
        i, j = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    A = coo_matrix((np.ones(len(i)), (i, j)), (n, n)).tocsr()
    return diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


def vnormals(V, F):
    n = np.zeros_like(V)
    a = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for i in range(3):
        np.add.at(n, F[:, i], a)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def pull(V, F, tree, bV, bN, gap, n=60, lam=.6, border_free=True):
    """smooth, but never closer to the body than gap (per point)"""
    A = lap(F, len(V))
    for _ in range(n):
        V = V + lam * (A @ V - V)
        d, i = tree.query(V, k=4)
        w = 1 / (d + 1e-4)
        w /= w.sum(1, keepdims=True)
        b, m = (bV[i] * w[..., None]).sum(1), (bN[i] * w[..., None]).sum(1)
        m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
        s = ((V - b) * m).sum(1)
        q = s < gap
        V[q] += ((gap - s)[:, None] * m)[q]
    return V


def limb(p, a, b, c):
    """place along a limb: 0 at a, 1 at b, 2 at c"""
    t = (p - a) @ (b - a) / ((b - a) @ (b - a))
    u = (p - b) @ (c - b) / ((c - b) @ (c - b))
    return np.where((t < 1) & (u < .02), t, np.where(t < 1, np.minimum(t, 1), 1) + np.maximum(u, 0) * (t > .8))


SIDE = dict(l=("LeftArm", "LeftForeArm", "LeftHand", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase"), r=("RightArm", "RightForeArm", "RightHand", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"))


def along(V, W, R):
    """for every point: which limb (0 trunk, 1 left arm, 2 right arm, 3 left leg, 4 right leg) and how far along it"""
    arm = {s: W[:, [J[n] for n in J if n.startswith(p) and any(q in n for q in ("Arm", "ForeArm", "Hand", "Finger"))]].sum(1) + W[:, J[p[0] + "Thumb"]] for s, p in (("l", "Left"), ("r", "Right"))}
    leg = {s: W[:, [J[p + "UpLeg"], J[p + "Leg"], J[p + "Foot"], J[p + "ToeBase"]]].sum(1) for s, p in (("l", "Left"), ("r", "Right"))}
    ta = {s: limb(V, *(R[J[n]] for n in SIDE[s][:3])) for s in "lr"}
    tl = {s: limb(V, *(R[J[n]] for n in SIDE[s][3:6])) for s in "lr"}
    return arm, leg, ta, tl


def boxy(v, z0, z1, limb, k):
    """a shirt does not follow the waist: between the chest (z1) and the hem (z0) it hangs almost straight"""
    c = np.array([0, np.median(v[(v[:, 2] > z0) & (v[:, 2] < z1), 1])])
    a, r = np.arctan2(v[:, 0], v[:, 1] - c[1]), np.hypot(v[:, 0], v[:, 1] - c[1])
    n = 48
    b = ((a + np.pi) / (2 * np.pi) * n).astype(int) % n

    def prof(m):
        q = np.array([np.median(r[m & (b == i)]) if (m & (b == i)).any() else np.nan for i in range(n)])
        i = np.arange(n)
        ok = ~np.isnan(q)
        q = np.interp(i, np.r_[i[ok] - n, i[ok], i[ok] + n], np.tile(q[ok], 3))
        for _ in range(3):
            q = (np.roll(q, 1) + q + np.roll(q, -1)) / 3
        return np.interp((a + np.pi) / (2 * np.pi) * n - .5, np.r_[-1, i, n], np.r_[q[-1], q, q[0]])
    hi, lo = prof((np.abs(v[:, 2] - z1) < .02) & (limb < .3)), prof(np.abs(v[:, 2] - z0 - .03) < .025)
    t = np.clip((v[:, 2] - z0) / (z1 - z0), 0, 1)
    want = lo + t * (hi - lo)
    m = (limb < .3) & (v[:, 2] < z1)
    s = np.where(m, np.maximum(1, 1 + k * (want / np.maximum(r, 1e-6) - 1)), 1)
    out = v.copy()
    out[:, 0], out[:, 1] = v[:, 0] * s, c[1] + (v[:, 1] - c[1]) * s
    return out


def garment(V, F, W, f, gap_wrap, gap, h, iters=50, floor=None, shape=None):
    """cut, pull smooth, remesh, widen"""
    import gpytoolbox as gp
    bN = vnormals(V, F)
    tree = cKDTree(V)
    v, t, w = clip(V, F, f, W)
    # keep the largest piece only
    from scipy.sparse.csgraph import connected_components
    u, _ = edges(t)
    nc, lab = connected_components(coo_matrix((np.ones(len(u)), (u[:, 0], u[:, 1])), (len(v), len(v))), directed=False)
    big = np.argmax(np.bincount(lab))
    v, t, w = compact(v, t[lab[t[:, 0]] == big], w)
    v = v + gap_wrap(v)[:, None] * vnormals(v, t)
    v = pull(v, t, tree, V, bN, gap_wrap(v), iters)
    if floor is not None:                               # a straight hem
        v, t, w = clip(v, t, v[:, 2] - floor, w)
    v2, t2 = gp.remesh_botsch(np.asarray(v, float), np.asarray(t, np.int32), 14, h, True)
    v2, t2 = compact(v2, t2)
    v2 = pull(v2, t2, tree, V, bN, gap_wrap(v2), 12, .4)
    n2 = vnormals(v2, t2) * ([1, 1, .25] if floor is not None else [1, 1, 1])
    v2 = v2 + np.maximum(gap(v2) - gap_wrap(v2), 0)[:, None] * n2
    if shape is not None:
        v2 = shape(v2)
    A = lap(t2, len(v2))
    for _ in range(6):
        v2 = v2 + .4 * (A @ v2 - v2)
    d, i = tree.query(v2, k=6)
    q = 1 / (d + 2e-3) ** 2
    q /= q.sum(1, keepdims=True)
    return v2, t2, (W[i] * q[..., None]).sum(1)


def ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def longer(v, t, w, below, by, h, V, W):
    """sew more rows of cloth to the hem"""
    b = border(t)
    b = b[(v[b[:, 0], 2] < below) & (v[b[:, 1], 2] < below)]
    nx = {}
    for p, q in b:
        nx.setdefault(int(p), []).append(int(q))
        nx.setdefault(int(q), []).append(int(p))
    s0 = int(b[0, 0])
    loop, prev, cur = [s0], -1, s0
    while True:
        c = [q for q in nx[cur] if q != prev]
        prev, cur = cur, c[0]
        if cur == s0:
            break
        loop.append(cur)
    # which way round do the triangles run?
    e = {(int(f[i]), int(f[(i + 1) % 3])) for f in t for i in range(3)}
    if (loop[0], loop[1]) in e:
        loop = loop[::-1]
    L = np.array(loop)
    n, rows = len(L), max(1, int(round(by / (h * .92))))
    c = v[L].mean(0)
    out, tri, last = [], [], L
    r = v[L] - c
    r[:, 2] = 0
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    for k in range(1, rows + 1):
        p = v[L] + r * (.10 * by * k / rows) - np.array([0, 0, by * k / rows])
        new = len(v) + len(out) * n + np.arange(n)
        out.append(p)
        for i in range(n):
            j = (i + 1) % n
            a, b_, c_, d = last[i], last[j], new[i], new[j]
            tri += [(a, b_, c_), (b_, d, c_)] if (i + k) % 2 else [(a, b_, d), (a, d, c_)]
        last = new
    v2 = np.concatenate([v] + out)
    d, i = cKDTree(V).query(np.concatenate(out), k=6)
    q = 1 / (d + 2e-3) ** 2
    q /= q.sum(1, keepdims=True)
    w0 = (W[i] * q[..., None]).sum(1)
    hip = np.zeros_like(w0)
    hip[:, J["Hips"]] = 1
    t2 = np.concatenate([t, np.array(tri, t.dtype)])
    # no dent at the seam
    A, z = lap(t2, len(v2)), v2[:, 2].copy()
    m = ramp(-z, -below - .10, -below - .02)[:, None]
    for _ in range(60):
        v2 = v2 + .5 * m * (A @ v2 - v2)
    v2[:, 2] = z
    return v2, t2, np.concatenate([w, .5 * w0 + .5 * hip])


def shirt(V, F, W, R, long=False, h=.0112, neck=.098):
    """neck: radius of the neck, the collar lies round it"""
    arm, leg, ta, tl = along(V, W, R)
    a = np.array([0, np.sin(.46), np.cos(.46)])
    near = (arm["l"] + arm["r"] < .25) & (np.abs(V[:, 0]) < .2)
    d = (V - R[J["Neck"]]) @ a
    wide_ = lambda q: np.abs(V[near & (np.abs(d - q) < .007), 0]).max(initial=0)
    off = next((q for q in np.arange(-.075, .05, .003) if wide_(q) < 1.17 * neck + .004), -.027)              # how low the neckline can be cut without slipping off the shoulders
    c = R[J["Neck"]] + a * off
    hem = R[J["LeftUpLeg"], 2] - .060
    cut = 1.90 if long else .72
    f = np.minimum(-(V - c) @ a, V[:, 2] - hem)
    L = np.linalg.norm(R[J["LeftForeArm"]] - R[J["LeftArm"]])
    for s in "lr":
        f = np.where(arm[s] > .25, np.minimum(f, (cut - ta[s]) * L), f)
    f = np.where((leg["l"] + leg["r"] > .5) & (V[:, 2] < hem + .02), np.minimum(f, V[:, 2] - hem), f)
    zc, zw = R[J["Spine1"], 2], R[J["LowerBack"], 2]
    A0 = {s: R[J[n]] for s, n in (("l", "LeftArm"), ("r", "RightArm"))}

    def side_t(p):
        t = np.maximum(limb(p, *(R[J[n]] for n in SIDE["l"][:3])) * (p[:, 0] < 0), limb(p, *(R[J[n]] for n in SIDE["r"][:3])) * (p[:, 0] > 0))
        out = np.abs(p[:, 0]) > abs(A0["l"][0]) * .92
        return np.where(out, t, 0)

    def wrap(p):
        return .007 + .010 * ramp(-p[:, 2], -zw - .06, -hem) + .002 * ramp(side_t(p), .1, .6)

    def wide(p):
        low = ramp(-p[:, 2], -zc, -zw + .02)
        return .010 + .016 * low + (.0055 if not long else .007) * ramp(side_t(p), .15, .65)
    lim = lambda p: np.where((np.abs(p[:, 0]) > abs(A0["l"][0]) * .80) & (p[:, 2] > zc - .30), 1.0, 0.0)
    v, t, w = garment(V, F, W, f, wrap, wide, h, floor=hem + .012, shape=lambda p: boxy(p, hem + .012, zc - .055, lim(p), .72))
    v, t, w = longer(v, t, w, hem + .03, .062, h, V, W)
    return dict(V=v, F=t, W=w, hem=hem, sleeve=cut)


def shorts(V, F, W, R, h=.0120):
    arm, leg, ta, tl = along(V, W, R)
    top, hip = R[J["LowerBack"], 2] + .012, R[J["LeftUpLeg"], 2]
    f = top - V[:, 2]
    L = np.linalg.norm(R[J["LeftLeg"]] - R[J["LeftUpLeg"]])
    cut = .74
    for s in "lr":
        f = np.where(leg[s] > .5, np.minimum(f, (cut - tl[s]) * L), f)
    f = np.where((arm["l"] + arm["r"]) > .3, -1, f)
    axis = {s: (R[J[SIDE[s][3]]], R[J[SIDE[s][4]]]) for s in "lr"}

    def outer(p):
        """1 on the outside and front of the thigh, 0 between the legs"""
        s = np.where(p[:, 0] < 0, -1.0, 1.0)
        a, b = axis["l"] if False else axis["r"]
        t = np.clip((hip - p[:, 2]) / (hip - R[J["LeftLeg"], 2]), 0, 1)
        cx = abs(a[0]) + t * (abs(b[0]) - abs(a[0]))
        return np.clip(.5 + (np.abs(p[:, 0]) - cx) / .11, 0, 1) + 0 * s

    def low(p):
        return ramp(-p[:, 2], -hip - .05, -hip + .30)

    def wrap(p):
        return .005 + .009 * low(p) * (.35 + .65 * outer(p))

    def wide(p):
        return .005 + .006 * ramp(-p[:, 2], -top, -top + .10) + .058 * low(p) * (.30 + .70 * outer(p))
    v, t, w = garment(V, F, W, f, wrap, wide, h)
    return dict(V=v, F=t, W=w, top=top, cut=cut)


def shell(V, F, N, W, f, off):
    """second skin: the part of the body where f >= 0, lifted by off(points)"""
    v, t, n, w = clip(V, F, f, N, W)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    return v + off(v)[:, None] * n, t, w


# ---- boots ------------------------------------------------------------------------------------------------------------------------------
def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def ellipsoid(X, Y, Z, c, r):
    x, y, z = (X - c[0]) / r[0], (Y - c[1]) / r[1], (Z - c[2]) / r[2]
    k0 = np.sqrt(x * x + y * y + z * z) + 1e-9
    k1 = np.sqrt((x / r[0]) ** 2 + (y / r[1]) ** 2 + (z / r[2]) ** 2) + 1e-9
    return k0 * (k0 - 1) / k1


def cone(X, Y, Z, a, b, ra, rb):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1] + (Z - a[2]) * d[2]) / (d @ d), 0, 1)
    return np.sqrt((X - a[0] - t * d[0]) ** 2 + (Y - a[1] - t * d[1]) ** 2 + (Z - a[2] - t * d[2]) ** 2) - (ra + t * (rb - ra))


def outline(u, w):
    """half widths of the sole (inner, outer) at place u = 0 heel .. 1 toe, for a boot 1 long"""
    k = np.array([0, .03, .10, .22, .38, .52, .66, .78, .88, .95, .985, 1.0])
    out = np.array([0, .062, .108, .118, .112, .130, .158, .165, .143, .098, .052, 0])
    inn = np.array([0, .062, .104, .108, .092, .096, .135, .155, .142, .102, .056, 0])
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(k, inn)(np.clip(u, 0, 1)) * w, PchipInterpolator(k, out)(np.clip(u, 0, 1)) * w


def boot(L=.285, ankle=(.066, 0, .105), shaft=(.062, 0, .165)):
    """right boot, heel at x = 0, toe at x = L, ground of the sole at z = 0, outside at y > 0 -> parts [(V, F, name)]"""
    from skimage.measure import marching_cubes
    h = .0032
    x, y, z = np.arange(-.03, L + .03, h), np.arange(-.075, .075, h), np.arange(-.012, .19, h)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    k = L / .285
    d = ellipsoid(X, Y, Z, (.040 * k, 0, .042), (.044, .036, .046))                                  # heel
    d = smin(d, cone(X, Y, Z, (.050 * k, 0, .040), (.150 * k, .001, .034), .036, .035), .020)          # waist
    d = smin(d, ellipsoid(X, Y, Z, (.198 * k, .002, .024), (.078 * k, .047, .032)), .022)              # ball and toe box
    d = smin(d, ellipsoid(X, Y, Z, (.235 * k, -.003, .018), (.052 * k, .038, .024)), .015)
    d = smin(d, cone(X, Y, Z, (.078 * k, 0, .092), (.172 * k, 0, .040), .036, .026), .030)             # instep
    d = smin(d, cone(X, Y, Z, (ankle[0], ankle[1] * .5, ankle[2] - .035), shaft, .0360, .0375), .022)          # collar
    d = np.maximum(d, -(Z - .004 - .010 * np.clip((X / L - .72) / .28, 0, 1) ** 2))                    # flat below, toe spring
    v, f, *_ = marching_cubes(d.astype(np.float32), 0.0, spacing=(h, h, h))
    v = v + [x[0], y[0], z[0]]
    f = f[:, ::-1]
    A = lap(f, len(v), False)
    for _ in range(3):
        v = v + .5 * (A @ v - v)
        v = v - .52 * (A @ v - v)
    # open at the ankle, square to the shin; a little lower over the instep
    ax = (np.asarray(shaft) - ankle) / np.linalg.norm(np.asarray(shaft) - ankle)
    q = v - ankle
    v, f = clip(v, f, .030 + .004 * np.cos(q[:, 0] / .045 * np.pi / 2) - .16 * np.maximum(0, q[:, 0] - .010) - q @ ax)
    parts = [(v, f, "upper")]
    # sole plate: outline extruded, with toe spring
    n = 60
    u = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    inn, out = outline(u, L * 1.045)
    loop = np.concatenate([np.stack([u * L, out], 1), np.stack([u[::-1] * L, -inn[::-1]], 1)[1:-1]])
    loop[:, 0] = loop[:, 0] * 1.02 - .010 * L
    spring = lambda X_: .010 * np.clip((X_ / L - .72) / .28, 0, 1) ** 2
    m = len(loop)
    c = loop.mean(0)
    lay = []
    for zz, sc in ((.010, .985), (.010, 1.0), (.0015, 1.0), (-.002, .95)):
        q = c + (loop - c) * sc
        lay.append(np.c_[q, zz + spring(q[:, 0])])
    V = np.concatenate(lay + [np.array([[c[0], c[1], .010]]), np.array([[c[0], c[1], -.002]])])
    T = []
    for a in range(3):
        for i in range(m):
            j_ = (i + 1) % m
            p, q, r, s = a * m + i, a * m + j_, (a + 1) * m + i, (a + 1) * m + j_
            T += [(p, r, q), (q, r, s)]
    for i in range(m):
        j_ = (i + 1) % m
        T += [(4 * m, i, j_), (4 * m + 1, 3 * m + j_, 3 * m + i)]
    parts.append((V, np.array(T), "sole"))
    # studs: a ring of six in front, four under the heel
    st = [(.86, .30), (.86, -.42), (.74, .66), (.74, -.72), (.60, .62), (.60, -.66), (.20, .60), (.20, -.62), (.08, .50), (.08, -.52)]
    for a, b in st:
        i_, o_ = outline(np.array([a]), L)
        cx, cy = a * L, (o_[0] if b > 0 else i_[0]) * b
        g = 10
        t = np.arange(g) * 2 * np.pi / g
        z0 = spring(np.array([cx]))[0]
        r = np.concatenate([np.c_[cx + .0085 * np.cos(t), cy + .0085 * np.sin(t), np.full(g, z0)], np.c_[cx + .0052 * np.cos(t), cy + .0052 * np.sin(t), np.full(g, z0 - .0125)], [[cx, cy, z0 - .0125]]])
        q = [(i, i + g, (i + 1) % g) for i in range(g)] + [((i + 1) % g, i + g, (i + 1) % g + g) for i in range(g)] + [(2 * g, (i + 1) % g + g, i + g) for i in range(g)]
        parts.append((r, np.array(q), "stud"))
    return parts
