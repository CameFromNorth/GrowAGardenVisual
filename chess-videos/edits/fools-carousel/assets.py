"""Everything that is built once: meshes (rings, ruff, bell, rim, bulbs, curtain) and textures (walnut, marble, brass inlay).

Units are squares of the board.  Seen from Black's side: +x is right on the screen (a-file), +y is away from us (first rank), z is up."""
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/fools-carousel"
MESH, TEX = BUILD / "mesh", BUILD / "tex"
KINDS = ("pawn", "knight", "bishop", "rook", "queen", "king")
R0 = dict(pawn=.345, knight=.385, bishop=.365, rook=.385, queen=.415, king=.425)
S = .92                                                 # size of the pieces
HALF, BAND, RIM = 4.0, .10, .40                         # playing area, walnut band round it, width of the brass rim
NB = 72                                                 # bulbs


def normals(V, F):
    N = np.zeros_like(V)
    f = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for j in range(3):
        np.add.at(N, F[:, j], f)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


def write(name, V, F, uv=None):
    MESH.mkdir(parents=True, exist_ok=True)
    V, F = np.asarray(V, "<f4"), np.asarray(F, "<i4")
    cols = [V, normals(V, F).astype("<f4")] + ([np.asarray(uv, "<f4")] if uv is not None else [])
    p = MESH / f"{name}.ply"
    with open(p, "wb") as h:
        h.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\n"
                 + ("property float u\nproperty float v\n" if uv is not None else "") + f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        h.write(np.hstack(cols).astype("<f4").tobytes())
        g = np.empty(len(F), dtype=[("n", "u1"), ("v", "<i4", 3)])
        g["n"], g["v"] = 3, F
        h.write(g.tobytes())
    return p


def grid(P, wrap_u=False, wrap_v=False):
    """faces of a grid of points P[nu, nv, 3]"""
    nu, nv = P.shape[:2]
    i, j = np.meshgrid(np.arange(nu if wrap_u else nu - 1), np.arange(nv if wrap_v else nv - 1), indexing="ij")
    a, b, c, d = i * nv + j, (i + 1) % nu * nv + j, (i + 1) % nu * nv + (j + 1) % nv, i * nv + (j + 1) % nv
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])


def lathe(pts, n=240):
    pts = np.asarray(pts, float)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = np.stack([pts[None, :, 0] * np.cos(a)[:, None], pts[None, :, 0] * np.sin(a)[:, None], np.repeat(pts[None, :, 1], n, 0)], -1)
    return P.reshape(-1, 3), grid(P, wrap_u=True)


def torus(R, r, z, n=240, m=24, sq=1.0):
    t = np.linspace(0, 2 * np.pi, m, endpoint=False)
    P = np.stack([R + r * np.cos(t), z + r * sq * np.sin(t)], 1)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    Q = np.stack([P[None, :, 0] * np.cos(a)[:, None], P[None, :, 0] * np.sin(a)[:, None], np.repeat(P[None, :, 1], n, 0)], -1)
    return Q.reshape(-1, 3), grid(Q, True, True)


def join(*parts):
    V, F, o = [], [], 0
    for v, f in parts:
        V.append(v)
        F.append(f + o)
        o += len(v)
    return np.concatenate(V), np.concatenate(F)


def tube(path, r, m=20):
    """round wire along a curve in the xz plane"""
    path = np.asarray(path, float)
    T = np.gradient(path, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    B = np.array([0, 1.0, 0])
    N = np.cross(B, T)
    a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    r = np.broadcast_to(r, len(path))
    P = path[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * N[:, None] + np.sin(a)[None, :, None] * B)
    return P.reshape(-1, 3), grid(P, False, True)


def read(p):
    """points and triangles of a binary ply of the photo set (x y z nx ny nz, uchar + 3 int)"""
    f = open(p, "rb")
    nv = nf = 0
    while True:
        l = f.readline().decode().strip()
        nv = int(l.split()[-1]) if l.startswith("element vertex") else nv
        nf = int(l.split()[-1]) if l.startswith("element face") else nf
        if l == "end_header":
            break
    V = np.frombuffer(f.read(nv * 24), "<f4").reshape(nv, 6)[:, :3]
    return V.copy(), np.frombuffer(f.read(nf * 13), dtype=[("n", "u1"), ("v", "<i4", 3)])["v"].copy()


def light_pieces():
    """the pieces of the photo set with a fifth of their triangles: every picture builds its search tree from them"""
    import sys
    sys.path.insert(0, str(BUILD / "pylib"))            # pip install --target build/edits/fools-carousel/pylib --no-deps fast-simplification
    import fast_simplification as fs
    for k in KINDS:
        V, F = read(ROOT / f"build/edits/photo_set/mesh/{k}.ply")
        if k == "king":                                  # his cross is brass and made in cross(), the turned one goes
            F = F[V[F][..., 2].max(1) < 1.7035]
        v, f = fs.simplify(V, F, target_reduction=1 - (110000 if k == "knight" else 62000) / len(F), agg=2)
        write(f"piece_{k}", v, f)
        v, f = fs.simplify(V, F, target_reduction=1 - (24000 if k == "knight" else 15000) / len(F), agg=3)
        write(f"piece_{k}_lo", v, f)                    # for the pictures from high above
        print(k, len(F), "->", len(f))


# ---- pieces ----------------------------------------------------------------------------------------------------------------------
def rings():
    for k, R in R0.items():
        for lo, n, m in (("", 168, 16), ("_lo", 56, 8)):
            write(f"ring_{k}{lo}", *join(torus(R * .792, .0225, .208, n, m, sq=.9), torus(R * .905, .0125, .121, n, m)))


def ruff(per=44, nr=34, lo=""):
    """pleated velvet collar round the neck of the knight: round organ folds, a little uneven; the neck is oval, so the collar is too"""
    n, z, amp, wide = 29, .392, .030, .150
    nt = n * per
    q = np.random.default_rng(8)
    a = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    wob = lambda k, s: sum(q.normal(0, s) * np.sin(m * a + q.uniform(0, 6.28)) for m in range(2, k))
    w = n * a + wob(9, .10)
    am, rr, dz = 1 + wob(12, .035), 1 + wob(14, .008), wob(7, .0025)
    P = []
    for j in range(nr + 1):
        s = j / nr
        g = np.sin(np.pi / 2 * min(1, s * 1.25)) ** .9
        t = a - .60 / n * g * np.sin(2 * w)
        ax, ay = .228 + wide * s, .152 + (wide + .030) * s
        P.append(np.stack([.030 + ax * rr * np.cos(t), ay * rr * np.sin(t),
                           z + .15 * (ax * np.cos(t)) + dz * s + am * amp * g * np.sin(w) - .070 * s ** 1.4 + .006 * max(0, (s - .8) / .2) ** 2], 1))
    P = np.array(P).transpose(1, 0, 2)
    write("ruff" + lo, P.reshape(-1, 3), grid(P, wrap_u=True))


HOOK = np.array([-.355, 0, 1.232])                      # the bell of the knight hangs here, before his forehead
BELL_R = .092


def bell(nu=260, nv=160, lo=""):
    """a small jingle bell with its eye, hem and slit; origin = the point where it hangs.  And the golden stem that carries it"""
    r = BELL_R
    u, v = np.linspace(0, 2 * np.pi, nu, endpoint=False), np.linspace(1e-3, np.pi - 1e-3, nv)
    U, Vv = np.meshgrid(u, v, indexing="ij")
    d = np.stack([np.sin(Vv) * np.cos(U), np.sin(Vv) * np.sin(U), np.cos(Vv)], -1)
    rad = np.full(U.shape, r)
    rad += .0085 * np.exp(-(d[..., 2] / .085) ** 4)     # the hem where the halves meet
    rad -= .0030 * np.exp(-((np.abs(d[..., 2]) - .125) / .035) ** 2)
    low = d[..., 2] < -.18
    for x, y in ((d[..., 0], d[..., 1]), (d[..., 1], d[..., 0])):
        rad -= .030 * low * np.clip(1 - (np.abs(x) / .075) ** 6, 0, 1) * (d[..., 2] < -.32)                 # two slits crossing at the bottom
        for s in (-1, 1):
            q = np.sqrt((x / .15) ** 2 + ((y * s - .93) / .15) ** 2)
            rad -= .030 * (d[..., 2] < 0) * np.clip(1 - q ** 6, 0, 1)
    P = d * rad[..., None] - np.array([0, 0, r + .030])
    a = np.linspace(0, 2 * np.pi, 60)
    eye = tube(np.stack([.021 * np.cos(a), 0 * a, .021 * np.sin(a) - .016], 1), .0062)
    write("bell" + lo, *join((P.reshape(-1, 3), grid(P, wrap_u=True)), eye))
    t = np.linspace(0, 1, 70)
    b = lambda p0, p1, p2, p3: ((1 - t) ** 3)[:, None] * p0 + (3 * t * (1 - t) ** 2)[:, None] * p1 + (3 * t * t * (1 - t))[:, None] * p2 + (t ** 3)[:, None] * p3
    c = b(*(np.array(q) for q in ((-.030, 0, 1.03), (.035, 0, 1.36), (-.300, 0, 1.47), (-.355, 0, 1.232))))   # out of the forelock, over the brow
    e = np.linspace(-1.0, 3.4, 30)
    hk = np.stack([-.355 - .013 * np.cos(e) + .013, 0 * e, 1.232 + .013 * np.sin(e)], 1)                      # small curl at the end
    write("hook" + lo, *join(tube(c, np.interp(t, [0, .15, 1], [.020, .0145, .0075])), tube(hk, .0074)))


def cross(n=260, lo=""):
    """brass cross of the kings, and the brass ball on the queens"""
    hh, hw, arm, dep, fl = .172, .150, .040, .046, .34
    x, y = np.meshgrid(np.linspace(-hw - .02, hw + .02, n), np.linspace(-hh - .02, hh + .02, n), indexing="ij")
    sd = lambda a, b, L: np.minimum((arm + fl * np.abs(b) ** 1.25 - np.abs(a)) * .94, L - np.abs(b))
    d = np.maximum(sd(x, y, hh), sd(y, x, hw))
    bev = .022
    h = dep * np.sqrt(np.clip(1 - (1 - np.clip(d / bev, 0, 1)) ** 2, 0, 1))
    k = d > -.0006 * 260 / n
    parts = []
    for s in (1, -1):
        P = np.stack([x, s * h, y + 1.824], -1)
        f = grid(P)
        f = f[k.reshape(-1)[f].all(1)]
        parts.append((P.reshape(-1, 3), f if s < 0 else f[:, ::-1]))
    v, f = join(*parts)
    u, f = np.unique(f, return_inverse=True)
    write("cross" + lo, v[u], f.reshape(-1, 3))
    a = np.linspace(-np.pi / 2 + .25, np.pi / 2, 60)
    write("orb" + lo, *lathe(np.stack([.074 * np.cos(a), 1.632 + .074 * np.sin(a)], 1), 120 if not lo else 40))


# ---- the brass rim ------------------------------------------------------------------------------------------------------------------
def path(off, n):
    """closed path round the board, `off` outside the playing area, corners rounded; returns points and arc length"""
    a, r = HALF + off, .30 + off
    L = 2 * (a - r)
    seg = [L, r * np.pi / 2] * 4
    tot = sum(seg)
    s = np.linspace(0, 1, n, endpoint=False)            # the same share of the way on every offset path, so the rows fit together
    a0, r0 = HALF, .30
    seg0 = [2 * (a0 - r0), (r0 + .25) * np.pi / 2] * 4
    e = np.r_[0, np.cumsum(seg0)] / sum(seg0)
    out = np.zeros((n, 2))
    for k in range(8):
        m = (s >= e[k]) & (s < e[k + 1])
        u = (s[m] - e[k]) / (e[k + 1] - e[k])
        q = k // 2
        c, sn = math.cos(q * np.pi / 2), math.sin(q * np.pi / 2)
        if k % 2 == 0:
            x, y = -(a - r) + L * u, np.full(m.sum(), -a)
        else:
            t = -np.pi / 2 + u * np.pi / 2
            x, y = a - r + r * np.cos(t), -(a - r) + r * np.sin(t)
        out[m] = np.stack([c * x - sn * y, sn * x + c * y], 1)
    return out, s * sum(seg0)


BULB_S = BAND + .125                                    # the bulbs sit here, seen from the edge of the playing area


def rim(n=5600, m_=46, lo=""):
    prof = [(0, 0), (.004, .012), (.014, .030), (.030, .037), (.046, .030), (.056, .014),                            # inner bead
            (.064, -.012), (.085, -.034), (.125, -.042), (.165, -.034), (.186, -.012),                               # channel of the bulbs
            (.194, .016), (.206, .034), (.222, .040), (.238, .034), (.248, .022),                                    # second bead
            (.256, .014), (.275, .012), (.295, .010), (.315, .006), (.335, .000), (.350, -.004),                     # field with the ornament
            (.358, .004), (.370, .012), (.384, .008), (.396, -.012), (.402, -.050), (.400, -.12)]                    # outer edge
    prof = np.array(prof)
    k = np.r_[0, np.cumsum(np.hypot(*np.diff(prof, axis=0).T))]
    q = np.linspace(0, k[-1], m_)
    ps, pz = np.interp(q, k, prof[:, 0]), np.interp(q, k, prof[:, 1])
    P = np.zeros((n, len(ps), 3))
    per = None
    for j, (s, z) in enumerate(zip(ps, pz)):
        xy, l = path(BAND + s, n)
        per = l[-1] + l[1]
        zz = np.full(n, z)
        if .206 <= s <= .240:                           # a string of pearls
            m = round(per / .062)
            f = (l * m / per) % 1 - .5
            zz += .014 * np.sqrt(np.clip(1 - (f / .46) ** 2, 0, 1)) * np.clip(1 - ((s - .222) / .019) ** 2, 0, 1) ** .5 - .006
        if .254 < s < .352:                             # guilloche: two interlaced strands and a rosette in every eye
            m = round(per / .36)
            f = l * m / per * 2 * np.pi
            v = (s - .303) / .046
            h = np.zeros(n)
            for sg in (1, -1):
                d = (v - sg * .62 * np.sin(f)) / np.sqrt(1 + (.62 * .046 * 2 * np.pi / .36 * np.cos(f)) ** 2)
                h = np.maximum(h, np.clip(1 - (d / .30) ** 2, 0, 1) ** .5 * (1 + .12 * sg * np.cos(f)))
            for ph in (np.pi / 2, 3 * np.pi / 2):
                x = ((f - ph + np.pi) % (2 * np.pi) - np.pi) / (2 * np.pi) * .36 / .046
                rr = np.hypot(x, v)
                h = np.maximum(h, np.clip(1 - (rr / .30) ** 2, 0, 1) ** .5 * .9)
            zz += .014 * h - .005
        P[:, j] = np.c_[xy, zz]
    write("rim" + lo, P.reshape(-1, 3), grid(P, wrap_u=True)[:, ::-1])
    xy, l = path(BULB_S, n)
    i = (np.arange(NB) + .5) * n // NB
    B = xy[i.astype(int)]
    if not lo:
        np.save(BUILD / "bulbs.npy", B)
    if lo:
        B = np.load(BUILD / "bulbs.npy")
    pr = [(.0, .078)] + [(.040 * math.sin(a), .038 + .040 * math.cos(a)) for a in np.linspace(.12, 2.45, 22)] + [(.021, -.004), (.021, -.03)]
    v, f = lathe(pr, 40)
    V, F, uv = [], [], []
    for m, (x, y) in enumerate(B):
        V.append(v + [x, y, -.018])
        F.append(f[:, ::-1] + m * len(v))
        uv.append(np.tile([(m + .5) / NB, .5], (len(v), 1)))
    write("bulbs", np.concatenate(V), np.concatenate(F), np.concatenate(uv))
    v, f = join(torus(.036, .0095, -.010, *((20, 6) if lo else (40, 10))), torus(.026, .008, .004, *((20, 6) if lo else (40, 10))))
    write("cups" + lo, *join(*[(v + [x, y, -.022], f) for x, y in B]))
    # the wooden body under the rim: a moulded box
    pr = np.array([(.395, -.10), (.385, -.14), (.36, -.17), (.355, -.55), (.365, -.62), (.42, -.68), (.47, -.72), (.49, -.78), (.49, -.95)])
    nb, ns = (400, 2) if lo else (1000, 4)
    P = np.zeros((nb, len(pr) * ns, 3))
    t = np.linspace(0, len(pr) - 1, len(pr) * ns)
    for j, u in enumerate(t):
        xy, l = path(BAND + np.interp(u, range(len(pr)), pr[:, 0]), nb)
        P[:, j] = np.c_[xy, np.full(nb, np.interp(u, range(len(pr)), pr[:, 1]))]
    write("body" + lo, P.reshape(-1, 3), grid(P, wrap_u=True)[:, ::-1])


def curtain():
    """velvet all round, far away, with a gold fringe that touches the floor; its light is baked: brighter at the bottom, dark in the folds"""
    nt, nz = 3600, 24
    q = np.random.default_rng(5)
    a = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    w = 46 * a + sum(q.normal(0, .5) * np.sin(k * a + q.uniform(0, 6.28)) for k in range(3, 26))
    f = np.sin(w) + .35 * np.sin(2 * w + 1.0) + .2 * np.sin(3.1 * w + a * 5)

    def panels(name, r, z, uvz):
        P = np.stack([np.stack([(r + .36 * f) * np.cos(a), (r + .36 * f) * np.sin(a), np.full(nt, h)], 1) for h in z], 1)
        uv = np.stack([np.repeat(a[:, None] / (2 * np.pi), len(z), 1), np.repeat(uvz[None], nt, 0)], -1)
        P, uv, m = np.concatenate([P, P[:1]]), np.concatenate([uv, uv[:1] + [1, 0]]), nt // 12
        for k in range(12):                             # twelve panels: those between the camera and the board are taken away
            c = slice(k * m, (k + 1) * m + 1)
            write(f"{name}{k}", P[c].reshape(-1, 3), grid(P[c])[:, ::-1], uv[c].reshape(-1, 2))
    z = np.linspace(-.80, 14, nz)
    panels("curtain", 14.8, z, (z + .95) / 14.95)
    z = np.linspace(-.95, -.52, 8)
    panels("fringe", 14.74, z, (z + .95) / .43)
    H, W = 256, 4096
    x = np.arange(W) / W * nt
    g = np.interp(x, np.arange(nt), -f, period=nt)      # -f: towards us
    g = np.clip(.5 + .42 * g, 0, 1.3) ** 1.7
    y = (np.arange(H)[::-1, None] + .5) / H * 14.95 - .95                                                      # row 0 of the picture is v = 1
    v = .16 + .95 * np.exp(-((y - .3) / 3.4) ** 2)
    v *= 1 - .75 * np.clip((y - 6) / 14, 0, 1)
    b = 1 + .25 * np.cos(2 * np.pi * np.arange(W) / W * 6)[None]                                               # pools of the footlights
    np.save(BUILD / "curtain.npy", np.stack([g[None] * v * b * c for c in (.95, .030, .028)], -1).astype(np.float32))
    W = 16384
    th = q.normal(0, 1, W)
    th = np.clip(.62 + .30 * np.convolve(th, [.25, .5, .25], "same") / .6, .1, 1.4)                           # threads
    g = np.interp(np.arange(W) / W * nt, np.arange(nt), np.clip(.55 + .40 * -f, .08, 1.4) ** 1.3, period=nt)
    y = np.linspace(1, 0, 64)[:, None]                  # 1 = the braid at the top
    br = np.where(y > .72, .85 + .5 * np.cos((y - .86) / .07 * np.pi / 2) ** 2, .80 * (.65 + .5 * y))
    t = np.where(y > .72, 1 + .25 * np.sin(np.arange(W) * .55)[None], th[None])
    np.save(BUILD / "fringe.npy", np.stack([g[None] * br * t * c for c in (1.0, .56, .17)], -1).astype(np.float32))


# ---- textures -----------------------------------------------------------------------------------------------------------------------
def noise(shape, sx, sy, r):
    a = r.normal(0, 1, (int(shape[0] / sy) + 8, int(shape[1] / sx) + 8)).astype(np.float32)
    M = np.float32([[1 / sx, 0, 2 + r.random()], [0, 1 / sy, 2 + r.random()]])
    return cv2.warpAffine(a, M, (shape[1], shape[0]), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)


def walnut(n, r):
    """one plank of polished walnut, grain along x: soft bands of colour, fine fibres and pores, a little figure across the grain"""
    y, x = np.mgrid[:n, :n].astype(np.float32) / n
    wob = .060 * noise((n, n), n * 1.1, n * .30, r) + .010 * noise((n, n), n * .45, n * .07, r) + .0035 * noise((n, n), n * .12, n * .03, r)
    c, k = r.uniform(-1.2, 2.2), r.uniform(9, 15)
    d = np.sqrt((y - c + wob) ** 2 + (r.uniform(.05, .22) * (x - r.uniform(-.2, 1.2))) ** 2)
    warp = d * k + .35 * noise((n, n), n * 2.0, n * .12, r)
    p = warp % 1.0
    late = np.where(p < .82, (p / .82) ** 2.6, 1 - (p - .82) / .18)                                            # slowly darker, then back
    amp = np.clip(.55 + .35 * noise((n, n), n * 1.5, n * .10, r), .1, 1.1)
    band = noise((n, n), n * 1.6, n * .16, r)
    fibre = .55 * noise((n, n), n * .22, 1.2, r) + .45 * noise((n, n), n * .40, 2.6, r)
    pores = np.clip(noise((n, n), 22, 1.1, r) - 1.75, 0, 1.4) * (.35 + .65 * late)
    fig = noise((n, n), n * .055, n * .5, r) * np.clip(noise((n, n), n * .6, n * .5, r), 0, 1.5)
    l = np.clip(1.06 - .46 * late * amp + .16 * band + .075 * fibre + .05 * fig, .2, 1.7)
    col = np.array([.150, .071, .034])[None, None] * l[..., None] ** np.array([1.0, 1.15, 1.32])
    return np.clip(col * (1 - .55 * np.clip(pores, 0, 1))[..., None], .003, 1), .08 * np.clip(pores, 0, 1)


def marble(n, r):
    y, x = np.mgrid[:n, :n].astype(np.float32) / n
    a = r.uniform(0, 3.14)
    w = sum(noise((n, n), n * s, n * s, r) * s for s in (.5, .22, .1, .045)) * .75
    u = x * math.cos(a) + y * math.sin(a) + w * .55
    v1 = np.exp(-(np.abs(((u * r.uniform(1.0, 1.7) + r.random()) % 1) - .5) / .020) ** .85)
    u2 = x * math.sin(a + .5) - y * math.cos(a + .5) + w * .8
    v2 = np.exp(-(np.abs(((u2 * r.uniform(1.4, 2.4) + r.random()) % 1) - .5) / .008) ** .8)
    m = np.clip(.5 + .5 * noise((n, n), n * .3, n * .3, r), 0, 1)
    cloud = .5 * noise((n, n), n * .33, n * .33, r) + .3 * noise((n, n), n * .12, n * .12, r)
    base = np.array([.600, .520, .395])[None, None] * (1 + .055 * cloud)[..., None]
    vein = np.clip(.62 * v1 * m + .45 * v2 * (1 - .4 * m), 0, .8)[..., None]
    return np.clip(base * (1 - vein) + np.array([.235, .165, .095]) * vein, 0, 1), 0 * x


def board(px=640):
    """colour, share of brass and height of the playing area with its band; px per square"""
    TEX.mkdir(parents=True, exist_ok=True)
    r = np.random.default_rng(17)
    A = HALF + BAND + .02
    N = int(round(2 * A * px))
    o = int(round((A - HALF) * px))
    C, Rg = np.zeros((N, N, 3), np.float32), np.full((N, N), .10, np.float32)
    for q, (sl, tr) in enumerate((((slice(0, o + 8), slice(0, N)), 0), ((slice(N - o - 8, N), slice(0, N)), 0), ((slice(0, N), slice(0, o + 8)), 1), ((slice(0, N), slice(N - o - 8, N)), 1))):
        w, _ = walnut(1024, r)                          # the band round the squares
        w = cv2.resize(w.astype(np.float32), (N, 1024))[:o + 8] * .55
        C[sl] = w.transpose(1, 0, 2) if tr else w
    for j in range(8):                                  # row 0 = top of the picture = +y = first rank
        for i in range(8):                              # column 0 = left = h-file
            light = (i + j) % 2 == 0                    # h1 is a light square
            c, p = (marble if light else walnut)(px, r)
            if not light:
                c = c * r.uniform(.86, 1.14)
                if r.random() < .5:
                    c, p = c[::-1], p[::-1]
                c, p = c.transpose(1, 0, 2), p.T        # grain runs away from us
            else:
                c = c * r.uniform(.95, 1.04)
            C[o + j * px:o + (j + 1) * px, o + i * px:o + (i + 1) * px] = c
            Rg[o + j * px:o + (j + 1) * px, o + i * px:o + (i + 1) * px] = (.075 if light else .115) + p
    t = (np.arange(N) + .5 - o) / px                    # position in squares
    dist = np.abs(t - np.round(np.clip(t, 0, 8)))
    line = lambda w: np.clip((w / 2 - dist) * px + .5, 0, 1)
    inside = np.clip((np.minimum(t, 8 - t) + .017) * px, 0, 1)
    B = np.maximum(line(.026)[:, None] * inside[None], line(.026)[None] * inside[:, None]).astype(np.float32)
    e = np.minimum(t, 8 - t)                            # second fine line round the outside
    f = np.minimum(e[None], e[:, None])
    B = np.maximum(B, np.clip((.007 - np.abs(f + .052)) * px + .5, 0, 1))
    B *= 1 - .22 * np.clip(noise((N, N), 26, 26, r) - .9, 0, 1)                                                # a little wear
    dk = cv2.GaussianBlur(B, (0, 0), 3.2)               # the joint beside the brass is darker
    C *= (1 - .45 * np.clip(dk * 1.6, 0, 1) * (1 - B))[..., None]
    sc = np.zeros((N, N), np.float32)                   # hair scratches in the polish
    for _ in range(420):
        x, y, a, l = r.uniform(0, N), r.uniform(0, N), r.uniform(0, 3.14), r.uniform(60, 420)
        cv2.line(sc, (int(x), int(y)), (int(x + l * math.cos(a)), int(y + l * math.sin(a))), float(r.uniform(.2, .8)), 1, cv2.LINE_AA)
    Rg = np.clip(Rg + .05 * np.clip(noise((N, N), 90, 90, r), 0, 2) * .5 + .10 * sc, .04, .5)
    h = -np.clip(np.abs(cv2.GaussianBlur(B, (0, 0), 1.6) - .5) * -2 + 1, 0, 1)                                 # a fine groove on both sides of the brass
    np.save(TEX / "colour.npy", C.astype(np.float16))
    np.save(TEX / "brass.npy", B.astype(np.float16))
    np.save(TEX / "rough.npy", Rg.astype(np.float16))
    np.save(TEX / "height.npy", (h * .5 + .5).astype(np.float16))
    cv2.imwrite(str(TEX / "board.jpg"), np.clip(cv2.resize((C * (1 - B[..., None]) + np.array([.75, .50, .20]) * B[..., None]), (1200, 1200), interpolation=cv2.INTER_AREA), 0, 1)[..., ::-1] ** (1 / 2.2) * 255)


def main():
    MESH.mkdir(parents=True, exist_ok=True)
    light_pieces(), rings(), ruff(), ruff(14, 12, "_lo"), bell(), bell(60, 40, "_lo"), cross(), cross(80, "_lo"), rim(), rim(2000, 30, "_lo"), curtain(), board()
    print("assets done")


if __name__ == "__main__":
    main()
