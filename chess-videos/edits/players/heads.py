"""The heads: our Staunton pieces as helmets.  Origin = top of the neck, z up, the face looks to +y, metres.

Every smooth surface is a patch of its own (corners are double), and every sharp edge is kept as a line for the ink.
face(kind) says where the visor and the eyes are; toon.py paints them from the place on the head, sharp at any size."""
import math

import numpy as np

N = 84                                                  # steps round the axis


class Mesh:
    def __init__(self):
        self.V, self.F, self.L, self.n = [], [], [], 0

    def add(self, v, f):
        self.V.append(np.asarray(v, float))
        self.F.append(np.asarray(f, np.int64) + self.n)
        self.n += len(v)
        return self.n - len(v)

    def line(self, idx, closed=False):
        idx = list(idx) + ([idx[0]] if closed else [])
        self.L += [(a, b) for a, b in zip(idx, idx[1:])]

    def done(self):
        return np.concatenate(self.V), np.concatenate(self.F).astype(np.int32), np.array(self.L, np.int32).reshape(-1, 2)


def smooth(pts, n=7):
    a = np.asarray(pts, float)
    q = np.vstack([2 * a[0] - a[1], a, 2 * a[-1] - a[-2]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    seg = lambda p0, p1, p2, p3: .5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)
    return np.vstack([seg(*q[i:i + 4]) for i in range(len(a) - 1)] + [a[-1:]])


def lathe(m, prof, lines=(0, -1), n=N):
    """turn a smooth piece of profile (r, z), listed so that the outside is on the right hand when going up; lines = which of its ends are edges"""
    p = np.asarray(prof, float)
    k = len(p)
    t = np.arange(n) * 2 * np.pi / n
    v = np.stack([p[:, 0, None] * np.sin(t), p[:, 0, None] * np.cos(t), np.repeat(p[:, 1, None], n, 1)], 2).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(k - 1), np.arange(n), indexing="ij")
    a, b, c, d = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
    f = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])
    o = m.add(v, f)
    for q in lines:
        q = q % k
        if p[q, 0] > 1e-4:
            m.line(o + q * n + np.arange(n), True)
    return o


def ring(m, r, z0, z1, out):
    """half-round moulding"""
    t = np.linspace(-np.pi / 2, np.pi / 2, 11)
    lathe(m, np.c_[r + out * np.cos(t), (z0 + z1) / 2 + (z1 - z0) / 2 * np.sin(t)])


def ball(m, c, r, n=28, k=16):
    t, p = np.linspace(0, np.pi, k), np.arange(n) * 2 * np.pi / n
    v = np.stack([np.outer(np.sin(t), np.sin(p)), np.outer(np.sin(t), np.cos(p)), np.repeat(-np.cos(t)[:, None], n, 1)], 2).reshape(-1, 3) * r + np.asarray(c)
    i, j = np.meshgrid(np.arange(k - 1), np.arange(n), indexing="ij")
    a, b, c_, d = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
    m.add(v, np.concatenate([np.stack([a, c_, b], -1).reshape(-1, 3), np.stack([b, c_, d], -1).reshape(-1, 3)]))


def grid(m, P, edges=(1, 1, 1, 1)):
    """patch from a grid of points P[i, j]; edges: which of the four sides are ink lines (i = 0, i = end, j = 0, j = end)"""
    a, b = P.shape[:2]
    i, j = np.meshgrid(np.arange(a - 1), np.arange(b - 1), indexing="ij")
    p, q, r, s = i * b + j, i * b + j + 1, (i + 1) * b + j, (i + 1) * b + j + 1
    o = m.add(P.reshape(-1, 3), np.concatenate([np.stack([p, q, r], -1).reshape(-1, 3), np.stack([q, s, r], -1).reshape(-1, 3)]))
    for e, idx in zip(edges, (np.arange(b), (a - 1) * b + np.arange(b), np.arange(a) * b, np.arange(a) * b + b - 1)):
        if e:
            m.line(o + idx)


def at(r, t, z):
    return np.stack([r * np.sin(t), r * np.cos(t), np.broadcast_to(z, np.broadcast(r, t).shape)], -1)


def merlon(m, t0, t1, ro0, ro1, ri, z0, z1):
    """one tooth of the battlements"""
    t = np.linspace(t0, t1, 9)
    Z = np.linspace(z0, z1, 4)
    out = np.stack([at(np.full(9, ro0 + (ro1 - ro0) * (z - z0) / (z1 - z0)), t, z) for z in Z])
    inn = np.stack([at(np.full(9, ri), t, z) for z in Z])
    grid(m, out[:, ::-1], (0, 1, 1, 1))
    grid(m, inn, (0, 1, 1, 1))
    R = np.linspace(ri, ro1, 4)
    grid(m, np.stack([at(np.full(9, r), t, z1) for r in R]), (0, 0, 0, 0))
    for tt, flip in ((t0, 1), (t1, 0)):
        g = np.stack([np.stack([at(np.array(ri + (ro0 + (ro1 - ro0) * (z - z0) / (z1 - z0) - ri) * k), np.array(tt), z) for k in np.linspace(0, 1, 4)]) for z in Z])
        grid(m, g[:, ::-1] if flip else g, (0, 0, 0, 0))


def rook():
    m = Mesh()
    ring(m, .094, -.052, -.012, .026)
    lathe(m, smooth([(.094, -.012), (.096, .002), (.108, .020), (.122, .034)]), (0,))
    lathe(m, [(.128, .036), (.1295, .060), (.1315, .095), (.1335, .130), (.136, .170), (.1385, .200)])
    lathe(m, [(.122, .034), (.128, .036)], ())
    lathe(m, [(.1385, .200), (.156, .206)], ())
    lathe(m, [(.156, .206), (.157, .222)], (0,))
    n = 6
    gap = math.radians(23)
    for k in range(n):                                  # a tooth in the middle of the front
        c = 2 * np.pi * k / n
        w = np.pi / n - gap / 2
        merlon(m, c - w, c + w, .157, .160, .116, .222, .292)
        a = np.linspace(c + w, c + w + gap, 5)
        grid(m, np.stack([at(np.full(5, r), a, .222) for r in (.116, .157)]), (0, 1, 0, 0))
    lathe(m, [(.116, .222), (.116, .206)], ())
    lathe(m, [(.116, .206), (.0, .206)], ())
    return m.done()


def crown_wall(m, r0, r1, z0, h, tip, n, thick):
    """coronet: a flared wall whose upper edge runs in n arcs from point to point"""
    k = 12 * n
    t = np.arange(k + 1) * 2 * np.pi / k
    u = (t * n / (2 * np.pi)) % 1.0
    top = z0 + h + tip * (np.abs(2 * u - 1) ** 1.7)
    rows = 6
    R = lambda z: r0 + (r1 - r0) * ((z - z0) / (h + tip)) ** 1.25
    o = np.stack([at(R(z0 + (top - z0) * q), t, z0 + (top - z0) * q) for q in np.linspace(0, 1, rows)])
    i = np.stack([at(R(z0 + (top - z0) * q) - thick, t, z0 + (top - z0) * q) for q in np.linspace(0, 1, rows)])
    grid(m, o[:, ::-1], (0, 1, 0, 0))
    grid(m, i, (0, 1, 0, 0))
    grid(m, np.stack([i[-1], o[-1]]), (0, 0, 0, 0))
    for a in range(n):
        q = 2 * np.pi * a / n
        ball(m, at(np.array(R(z0 + h + tip) - thick / 2), np.array(q), z0 + h + tip + .010), .0135, 18, 11)


def queen():
    m = Mesh()
    ring(m, .088, -.060, -.026, .030)
    ring(m, .084, -.026, -.006, .017)
    lathe(m, smooth([(.082, -.006), (.084, .030), (.093, .075), (.110, .125), (.131, .168), (.148, .196)]), (0,))
    ring(m, .148, .196, .212, .010)
    crown_wall(m, .150, .186, .212, .030, .046, 9, .010)
    lathe(m, smooth([(.140, .214), (.112, .238), (.066, .262), (.026, .274)]), ())
    ball(m, (0, 0, .300), .031)
    return m.done()


def king():
    m = Mesh()
    ring(m, .096, -.060, -.024, .032)
    ring(m, .092, -.024, -.004, .018)
    lathe(m, smooth([(.090, -.004), (.094, .034), (.105, .080), (.124, .128), (.143, .168), (.152, .190)]), (0,))
    lathe(m, [(.152, .190), (.165, .194)], ())
    lathe(m, [(.165, .194), (.169, .208), (.170, .224)])
    lathe(m, [(.170, .224), (.156, .229)], ())
    lathe(m, smooth([(.156, .229), (.140, .246), (.104, .266), (.062, .279), (.030, .284)]), (0,))
    ring(m, .022, .283, .297, .010)
    # flared cross
    h, w, a, f, d = .062, .056, .0135, 5.4, .0135
    s = np.linspace(0, 1, 6)
    arm = lambda L: np.stack([L * s, a + f * (L * s) ** 2 * 1.0], 1)
    up, side = arm(h)[1:], arm(w)[1:]
    q = [np.stack([side[:, 0], side[:, 1]], 1), np.stack([up[::-1][:, 1], up[::-1][:, 0]], 1)]
    # outline, counter-clockwise, starting at the right arm's lower corner
    right = np.concatenate([np.stack([side[::1, 0], -side[::1, 1]], 1), np.stack([side[::-1, 0], side[::-1, 1]], 1)])
    top = np.concatenate([np.stack([up[::1, 1], up[::1, 0]], 1), np.stack([-up[::-1, 1], up[::-1, 0]], 1)])
    pts = np.concatenate([right, top, -right, -top])
    c = np.array([0, .297 + h])
    n = len(pts)
    cent = lambda y: np.concatenate([np.stack([pts[:, 0], np.full(n, y), pts[:, 1] + c[1]], 1), [[0, y, c[1]]]])
    fr = m.add(cent(d), [(n, (i + 1) % n, i) for i in range(n)])
    ba = m.add(cent(-d), [(n, i, (i + 1) % n) for i in range(n)])
    m.line(fr + np.arange(n), True)
    m.line(ba + np.arange(n), True)
    for i in range(n):
        j = (i + 1) % n
        v = [[pts[i, 0], d, pts[i, 1] + c[1]], [pts[j, 0], d, pts[j, 1] + c[1]], [pts[i, 0], -d, pts[i, 1] + c[1]], [pts[j, 0], -d, pts[j, 1] + c[1]]]
        o = m.add(v, [(0, 1, 2), (1, 3, 2)])
        p, e, g = pts[i - 1], pts[i], pts[j]
        ang = math.degrees(math.acos(np.clip(np.dot(e - p, g - e) / (np.linalg.norm(e - p) * np.linalg.norm(g - e) + 1e-12), -1, 1)))
        if ang > 40:
            m.L.append((o, o + 2))
    return m.done()


def pawn(r=.138, tall=1.0):
    """a ball on a collar; r and tall make the difference within the family"""
    m = Mesh()
    ring(m, .080, -.058, -.018, .044)
    lathe(m, [(.080, -.018), (.074, -.008), (.076, .004)], (0,))
    z = .118 * r / .138
    t = np.linspace(math.asin(.076 / r), np.pi, 34)
    q = np.c_[r * np.sin(t), z - r * np.cos(t)]
    q[:, 1] = q[0, 1] + (q[:, 1] - q[0, 1]) * tall
    lathe(m, q, (0,))
    return m.done()


def bishop():
    m = Mesh()
    ring(m, .082, -.062, -.030, .034)
    ring(m, .078, -.030, -.010, .018)
    lathe(m, smooth([(.074, -.010), (.092, .018), (.114, .060), (.1245, .108), (.119, .156), (.099, .206), (.070, .252), (.040, .288), (.026, .302)]), (0,))
    ball(m, (0, 0, .322), .028)
    return m.done()


# ---- the knight: a horse, modelled as a distance field (needs scikit-image, only when the assets are built) ---------------------------------
def _ell(X, Y, Z, c, r, tilt=0.0):
    """ellipsoid; tilt turns it in the side view, degrees, nose down"""
    x, y, z = X - c[0], Y - c[1], Z - c[2]
    a = math.radians(tilt)
    y, z = y * math.cos(a) - z * math.sin(a), y * math.sin(a) + z * math.cos(a)
    x, y, z = x / r[0], y / r[1], z / r[2]
    k0 = np.sqrt(x * x + y * y + z * z) + 1e-9
    k1 = np.sqrt((x / r[0]) ** 2 + (y / r[1]) ** 2 + (z / r[2]) ** 2) + 1e-9
    return k0 * (k0 - 1) / k1


def _cone(X, Y, Z, a, b, ra, rb, flat=1.0):
    """round cone; flat < 1 squeezes it from the sides"""
    a, b = np.asarray(a, float) * [1 / flat, 1, 1], np.asarray(b, float) * [1 / flat, 1, 1]
    X = X / flat
    d = b - a
    t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1] + (Z - a[2]) * d[2]) / (d @ d), 0, 1)
    return (np.sqrt((X - a[0] - t * d[0]) ** 2 + (Y - a[1] - t * d[1]) ** 2 + (Z - a[2] - t * d[2]) ** 2) - (ra + t * (rb - ra))) * min(1.0, flat)


def _smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def _smax(a, b, k):
    return -_smin(-a, -b, k)


def knight():
    from skimage.measure import marching_cubes
    h = .0036
    x, y, z = np.arange(-.135, .1351, h), np.arange(-.185, .360, h), np.arange(-.150, .330, h)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    A = np.abs(X)
    # neck: rises from the shoulders and arches forward
    d = _cone(X, Y, Z, (0, -.020, -.130), (0, -.040, .010), .104, .088, .92)
    d = _smin(d, _cone(X, Y, Z, (0, -.040, .010), (0, -.006, .130), .088, .070, .84), .05)
    # skull, cheeks, nose
    d = _smin(d, _ell(X, Y, Z, (0, .045, .135), (.066, .092, .070), 24), .045)
    d = _smin(d, _ell(X, Y, Z, (0, .052, .062), (.060, .066, .080), 14), .035)                            # jaw
    d = _smin(d, _cone(X, Y, Z, (0, .085, .110), (0, .262, -.022), .060, .040, .86), .040)
    d = _smin(d, _ell(X, Y, Z, (0, .272, -.034), (.043, .046, .040), 34), .026)
    d = _smin(d, _ell(X, Y, Z, (0, .236, -.074), (.030, .040, .022), 38), .016)                           # chin
    d = _smin(d, _cone(X, Y, Z, (0, .100, .160), (0, .240, .030), .026, .020, .8), .030)                  # bridge of the nose
    d = _smin(d, _ell(A, Y, Z, (.050, .092, .148), (.020, .034, .014), 34), .014)                         # brow
    d = _smax(d, -_ell(A, Y, Z, (.074, .098, .128), (.016, .026, .013), 34), .008)                        # eye socket
    d = _smax(d, -_cone(A, Y, Z, (.030, .150, .040), (.048, .100, .010), .012, .006), .024)               # under the cheekbone
    d = _smax(d, -_ell(A, Y, Z, (.034, .306, -.024), (.010, .013, .009), 30), .008)                       # nostril
    d = _smax(d, -_cone(X, Y, Z, (0, .300, -.068), (0, .196, -.052), .0034, .0010, 40), .006)             # mouth
    d = _smax(d, -_cone(A, Y, Z, (.066, -.006, .040), (.070, .060, -.018), .006, .004), .016)             # behind the jaw
    # ears
    e = _cone(A, Y, Z, (.034, -.002, .190), (.046, .010, .292), .0215, .0030)
    e = _smax(e, -_cone(A, Y, Z, (.040, .022, .212), (.047, .021, .290), .0130, .0020), .004)
    d = _smin(d, e, .012)
    # mane: blades, one over the other, from the poll down the neck, and a forelock
    m = np.full(X.shape, 9.0)
    way = np.array([(-.020, .212), (-.066, .176), (-.104, .122), (-.126, .060), (-.134, -.004), (-.130, -.066)])
    tip = np.array([(-.066, .238), (-.122, .186), (-.158, .116), (-.176, .040), (-.178, -.034), (-.168, -.100)])
    for (py, pz), (qy, qz) in zip(way, tip):
        m = np.minimum(m, _cone(X, Y, Z, (0, py + .030, pz - .030), (0, qy, qz), .034, .004, .62))
    m = np.minimum(m, _cone(X, Y, Z, (0, .010, .206), (0, .096, .176), .017, .003, .8))
    d = _smin(d, m, .006)
    v, f, *_ = marching_cubes(d.astype(np.float32), 0.0, spacing=(h, h, h))
    v = v + [x[0], y[0], z[0]]
    import fast_simplification as fs
    v, f = fs.simplify(v.astype(np.float32), f[:, ::-1].astype(np.int32), target_reduction=.35, agg=2)
    # smooth without shrinking
    from scipy.sparse import coo_matrix, diags
    i = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    j = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    G = (coo_matrix((np.ones(len(i)), (i, j)), (len(v), len(v))).tocsr() > 0).astype(float)
    G = diags(1 / np.asarray(G.sum(1)).ravel()) @ G
    for _ in range(4):
        v = v + .5 * (G @ v - v)
        v = v - .52 * (G @ v - v)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if (n * (v[f].mean(1) - [0, .03, .06])).sum() < 0:
        f = f[:, ::-1]
    return np.asarray(v, float), f.astype(np.int32), np.zeros((0, 2), np.int32)


HEADS = dict(rook=rook, queen=queen, king=king, pawn=pawn, bishop=bishop, knight=knight,
             pawn_tall=lambda: pawn(.126, 1.07), pawn_barrel=lambda: pawn(.148, .93), pawn_small=lambda: pawn(.144), pawn_bull=lambda: pawn(.140, .97), pawn_lank=lambda: pawn(.130, 1.03))

WIDE = dict(rook=(1.15, 1.15, 1.02), queen=(1.13, 1.13, 1.0), king=(1.14, 1.14, 1.0), pawn=(1.14, 1.14, 1.08), bishop=(1.16, 1.16, 1.03), knight=(1.10, 1.06, 1.06))       # against the first drawing

# visor: middle height, half height, half angle (degrees), slant (rise per metre along the arc), how much the lower edge drops to the middle,
#        brow (how much the upper edge drops to the middle; 0 = the shadow begins straight under the ledge of the battlements or the crown)
# eyes: distance of the middle from the nose line (metres along the arc), height, half length, half height, tilt (degrees, inner corner down)
FACE = dict(
    rook=dict(visor=(.147, .0530, 86, .0, .012, .0), eye=(.0570, .1465, .0530, .0245, 18)),
    queen=dict(visor=(.1450, .0505, 84, .0, .016, .0), eye=(.0550, .1435, .0510, .0215, 23)),
    king=dict(visor=(.1395, .0500, 86, .0, .014, .0), eye=(.0570, .1380, .0530, .0235, 19)),
    pawn=dict(visor=(.130, .042, 78, .0, .0, .012), eye=(.0560, .130, .0490, .0245, 14)),
    bishop=dict(visor=(.120, .0320, 84, .17, .004, .004), eye=(.0550, .120, .0500, .0200, 13)),
    knight=dict(visor=(9, 0, 0, 0, 0, 0), eye=(.098, .128, .027, .0125, 0)),                  # his eyes sit at the sides: place from the front, height
)

# the pawns look at the world with the same eyes, but every one in his own way
for _k, _v, _e in (("pawn_tall", (.128, .036, 78, .0, .0, .010), (.0520, .128, .0460, .0190, 9)), ("pawn_barrel", (.122, .041, 76, .0, .0, .004), (.0610, .120, .0500, .0215, 6)),
                   ("pawn_small", (.132, .047, 78, .0, .0, .010), (.0575, .131, .0510, .0290, 17)), ("pawn_bull", (.120, .040, 78, .0, .0, .018), (.0560, .117, .0500, .0215, 24)),
                   ("pawn_lank", (.128, .039, 78, .0, .0, .012), (.0530, .128, .0470, .0225, 19))):
    FACE[_k] = dict(visor=_v, eye=_e)
    WIDE[_k] = WIDE["pawn"]

if __name__ == "__main__":
    for k, f in HEADS.items():
        v, t, l = f()
        print(k, len(v), "points", len(t), "triangles", len(l), "edges, z %.3f to %.3f, widest %.3f" % (v[:, 2].min(), v[:, 2].max(), np.hypot(v[:, 0], v[:, 1]).max()))
