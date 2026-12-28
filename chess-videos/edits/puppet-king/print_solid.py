"""Our own chess set as signed distance fields + a small ray marcher -> G-buffers for the inking pass (ink.py).

Units: one square = 1.  Pieces stand on y = 0.  x = file (a=0.5), z = rank (rank 1 = 0.5), camera looks anywhere.
Lathe parts come from hand-made profiles (2D distance tables), crown/battlements/cross/slit are cut analytically,
the knight is a carved slab: a side silhouette (ours, drawn below) with a bulging thickness.
"""
import hashlib
import math
from pathlib import Path

import numba as nb
import numpy as np

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent.parent / "build/edits/puppet-king"
CACHE = BUILD / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

P, N, B, R, Q, K = 1, 2, 3, 4, 5, 6
GR = 400                                              # table cells per unit
RW, YH, Y0 = 260, 860, .06                            # table size (r, y), y offset


def _cr(p0, p1, p2, p3, n=10):
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    return .5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


def smooth(pts, n=10):
    """Catmull-Rom through pts, end points repeated"""
    a = np.asarray(pts, float)
    q = np.vstack([a[:1], a, a[-1:]])
    return np.vstack([_cr(q[i], q[i + 1], q[i + 2], q[i + 3], n) for i in range(len(a) - 1)] + [a[-1:]])


def ring(r, y0, y1, out):
    """half-round moulding between y0 and y1, standing `out` proud of radius r"""
    t = np.linspace(-np.pi / 2, np.pi / 2, 14)
    return np.c_[r + out * np.cos(t), (y0 + y1) / 2 + (y1 - y0) / 2 * np.sin(t)]


def ball(cy, rad, r0=0.0, top=True):
    """ball around the axis starting where its radius is r0 (below) up to the axis"""
    a0 = -math.pi / 2 + (math.asin(min(1, r0 / rad)) if r0 else 0)
    t = np.linspace(a0, math.pi / 2, 26)
    return np.c_[rad * np.cos(t), cy + rad * np.sin(t)]


def base(Rb, h=1.0):
    return [np.array([[0, 0], [Rb * .97, 0], [Rb, .02 * h], [Rb, .085 * h], [Rb * .97, .11 * h], [Rb * .885, .125 * h]]),
            ring(Rb * .80, .125 * h, .20 * h, Rb * .085), np.array([[Rb * .77, .205 * h]])]


def profiles():
    pr = {}
    pr[P] = np.vstack(base(.345) + [smooth([(.262, .21), (.19, .30), (.135, .43), (.115, .54)]),
                                    ring(.12, .545, .60, .085), np.array([[.118, .605]]), ball(.765, .172, .10)])
    pr[R] = np.vstack(base(.385) + [smooth([(.292, .21), (.235, .32), (.205, .50), (.198, .68), (.225, .775)]),
                                    ring(.225, .785, .84, .065), np.array([[.268, .845], [.292, 1.10], [.283, 1.115], [.205, 1.115], [.205, 1.0], [0, 1.0]])])
    pr[B] = np.vstack(base(.365) + [smooth([(.277, .21), (.195, .34), (.135, .58), (.118, .80)]),
                                    ring(.12, .80, .85, .10), ring(.115, .86, .90, .055),
                                    smooth([(.11, .905), (.165, .97), (.197, 1.06), (.187, 1.14), (.135, 1.25), (.055, 1.345)]), ball(1.385, .052, .035)])
    pr[Q] = np.vstack(base(.415) + [smooth([(.315, .21), (.225, .38), (.160, .68), (.135, .98)]),
                                    ring(.135, .985, 1.045, .125), ring(.13, 1.05, 1.09, .07),
                                    smooth([(.13, 1.095), (.155, 1.22), (.205, 1.36), (.285, 1.50)]), np.array([[.292, 1.525], [.262, 1.53]]),
                                    smooth([(.225, 1.475), (.16, 1.525), (.075, 1.575)]), ball(1.625, .062, .05)])
    pr[K] = np.vstack(base(.425) + [smooth([(.322, .21), (.235, .40), (.170, .74), (.148, 1.05)]),
                                    ring(.148, 1.055, 1.115, .125), ring(.14, 1.12, 1.16, .07),
                                    smooth([(.14, 1.165), (.17, 1.30), (.215, 1.44), (.268, 1.56)]), np.array([[.275, 1.585], [.262, 1.605]]),
                                    smooth([(.24, 1.61), (.165, 1.655), (.06, 1.685), (.04, 1.70)]), np.array([[0, 1.70]])])
    pr[N] = np.vstack(base(.385) + [smooth([(.292, .21), (.282, .235)]), ring(.262, .235, .275, .02), np.array([[.24, .28], [.20, .30], [0, .30]])])
    return pr


# ---- the knight's head: side view, facing -x; drawn by hand for this edit --------------------------------------------
def knight_outline():
    a = smooth([(-.225, .27), (-.215, .36), (-.150, .47), (-.085, .565), (-.075, .645)], 8)                  # chest up to the throat
    b = smooth([(-.075, .645), (-.135, .640), (-.190, .610), (-.235, .565)], 8)                              # jaw line to the chin
    c = smooth([(-.235, .565), (-.290, .545), (-.345, .570), (-.375, .615), (-.372, .665)], 8)               # lip and muzzle
    d = smooth([(-.372, .665), (-.340, .735), (-.285, .815), (-.225, .900), (-.180, .985)], 8)               # nose up to the brow
    e = np.array([[-.150, 1.045], [-.118, 1.150], [-.070, 1.085], [-.035, 1.165], [.010, 1.070]])            # ears
    f = smooth([(.010, 1.070), (.090, 1.030), (.170, .940), (.235, .800), (.268, .640), (.270, .470), (.245, .340), (.235, .27)], 40)
    t = np.linspace(0, 1, len(f))                                                                            # locks of the mane
    saw = (t * 7.0) % 1.0
    nrm = np.c_[np.gradient(f[:, 1]), -np.gradient(f[:, 0])]
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    f = f - nrm * (.030 * (1 - saw) ** 1.6 * (np.clip(t * 9, 0, 1) * np.clip((1 - t) * 6, 0, 1)))[:, None]
    return np.vstack([a, b[1:], c[1:], d[1:], e, f])


def ibase(Rb):
    return [np.array([[0, 0], [Rb * .97, 0], [Rb, .015], [Rb, .062], [Rb * .97, .080], [Rb * .90, .088]]),
            ring(Rb * .80, .088, .140, Rb * .09), np.array([[Rb * .77, .144]])]


def icon_profiles():
    """compact, big-headed versions for the flat board: about one square high, readable at phone size"""
    pr = {}
    pr[P] = np.vstack(ibase(.290) + [smooth([(.218, .148), (.150, .215), (.112, .300), (.105, .345)]), ring(.105, .350, .398, .085),
                                     np.array([[.100, .402]]), ball(.528, .152, .09)])
    pr[R] = np.vstack(ibase(.335) + [smooth([(.254, .148), (.212, .225), (.198, .33), (.200, .43), (.225, .485)]), ring(.225, .490, .538, .055),
                                     np.array([[.268, .542], [.292, .775], [.284, .788], [.212, .788], [.212, .69], [0, .69]])])
    pr[B] = np.vstack(ibase(.325) + [smooth([(.246, .148), (.170, .225), (.130, .315), (.122, .355)]), ring(.122, .358, .405, .095),
                                     smooth([(.112, .410), (.178, .475), (.212, .565), (.195, .665), (.125, .765), (.055, .825)]), ball(.862, .053, .036)])
    pr[Q] = np.vstack(ibase(.355) + [smooth([(.270, .148), (.200, .235), (.160, .345), (.152, .395)]), ring(.150, .398, .445, .105),
                                     smooth([(.140, .450), (.168, .545), (.232, .665), (.330, .790)]), np.array([[.338, .812], [.300, .818]]),
                                     smooth([(.26, .765), (.17, .805), (.075, .840)]), ball(.892, .062, .05)])
    pr[K] = np.vstack(ibase(.355) + [smooth([(.272, .148), (.205, .235), (.168, .345), (.160, .400)]), ring(.158, .403, .450, .105),
                                     smooth([(.150, .455), (.185, .545), (.238, .630), (.292, .705)]), np.array([[.300, .728], [.286, .745]]),
                                     smooth([(.255, .750), (.165, .785), (.060, .808), (.045, .82)]), np.array([[0, .82]])])
    pr[N] = np.vstack(ibase(.335) + [np.array([[.250, .150], [.235, .175], [.19, .185], [0, .185]])])
    return pr


# feature sizes: [battlement y, notch half width] / [scallop y, radius, count] / [slit x, y, half length, half width] / [cross y, half height, half width, arm, depth] / knight [y0, scale]
FE = np.zeros((13, 6))
FE[R], FE[R + 6] = (.985, .052, 6, 0, 0, 0), (.680, .050, 6, 0, 0, 0)
FE[Q], FE[Q + 6] = (1.558, .070, 9, 0, 0, 0), (.830, .092, 8, 0, 0, 0)
FE[B], FE[B + 6] = (.10, 1.165, .17, .020, 0, 0), (.085, .600, .155, .021, 0, 0)
FE[K], FE[K + 6] = (1.815, .125, .110, .030, .030, 0), (.918, .112, .112, .036, .045, 0)
FE[N], FE[N + 6] = (.27, 1.0, 0, 0, 0, 0), (.165, .775, 0, 0, 0, 0)


def _poly_sdf(poly, gx, gy):
    """signed distance (negative inside) of a closed polygon on a grid"""
    return _poly_sdf_nb(np.ascontiguousarray(poly, np.float64), gx.astype(np.float64), gy.astype(np.float64)).astype(np.float32)


@nb.njit(cache=True, parallel=False)
def _poly_sdf_nb(V, gx, gy):
    out = np.empty((len(gy), len(gx)))
    n = len(V)
    for j in range(len(gy)):
        py = gy[j]
        for i in range(len(gx)):
            px = gx[i]
            d, s = 1e18, 1.0
            k = n - 1
            for m in range(n):
                ex, ey = V[k, 0] - V[m, 0], V[k, 1] - V[m, 1]
                wx, wy = px - V[m, 0], py - V[m, 1]
                l2 = ex * ex + ey * ey
                t = 0.0 if l2 == 0 else min(1.0, max(0.0, (wx * ex + wy * ey) / l2))
                bx, by = wx - ex * t, wy - ey * t
                q = bx * bx + by * by
                if q < d:
                    d = q
                c1, c2, c3 = py >= V[m, 1], py < V[k, 1], ex * wy > ey * wx
                if (c1 and c2 and c3) or (not c1 and not c2 and not c3):
                    s = -s
                k = m
            out[j, i] = s * math.sqrt(d)
    return out


KG = 420                                              # knight table cells per unit
KX0, KY0, KNX, KNY = -.55, .15, 440, 470


def tables():
    f = CACHE / "solid_tables.npz"
    key = hashlib.md5(repr((GR, KG, [(k, v.round(4).tolist()) for q in (profiles(), icon_profiles()) for k, v in q.items()], knight_outline().round(4).tolist())).encode()).hexdigest()
    if f.exists():
        z = np.load(f)
        if str(z["key"]) == key:
            return z["T"], z["S"]
    T = np.zeros((13, YH, RW), np.float32)
    gr, gy = (np.arange(RW)) / GR, np.arange(YH) / GR - Y0
    for k, p in list(profiles().items()) + [(k + 6, p) for k, p in icon_profiles().items()]:
        poly = np.vstack([p, p[::-1] * [-1, 1]])      # mirror -> closed outline, exact distance through the axis
        T[k] = _poly_sdf(poly, gr, gy)
    S = _poly_sdf(knight_outline(), np.arange(KNX) / KG + KX0, np.arange(KNY) / KG + KY0)
    np.savez(f, T=T, S=S, key=key)
    return T, S


@nb.njit(cache=True, inline="always", fastmath=True)
def _tab(T, k, r, y):
    a = r * GR
    b = (y + Y0) * GR
    ex = 0.0
    if a > RW - 2:
        ex += (a - (RW - 2)) / GR
        a = RW - 2.001
    if b < 0:
        ex += -b / GR
        b = 0.0
    if b > YH - 2:
        ex += (b - (YH - 2)) / GR
        b = YH - 2.001
    i, j = int(a), int(b)
    u, v = a - i, b - j
    q = (T[k, j, i] * (1 - u) + T[k, j, i + 1] * u) * (1 - v) + (T[k, j + 1, i] * (1 - u) + T[k, j + 1, i + 1] * u) * v
    return q + ex


@nb.njit(cache=True, inline="always", fastmath=True)
def _tabS(S, x, y):
    a = (x - KX0) * KG
    b = (y - KY0) * KG
    ex = 0.0
    if a < 0:
        ex += -a / KG
        a = 0.0
    if a > KNX - 2:
        ex += (a - (KNX - 2)) / KG
        a = KNX - 2.001
    if b < 0:
        ex += -b / KG
        b = 0.0
    if b > KNY - 2:
        ex += (b - (KNY - 2)) / KG
        b = KNY - 2.001
    i, j = int(a), int(b)
    u, v = a - i, b - j
    return (S[j, i] * (1 - u) + S[j, i + 1] * u) * (1 - v) + (S[j + 1, i] * (1 - u) + S[j + 1, i + 1] * u) * v + ex


@nb.njit(cache=True, inline="always", fastmath=True)
def _box(x, y, z, a, b, c):
    qx, qy, qz = abs(x) - a, abs(y) - b, abs(z) - c
    o = math.sqrt(max(qx, 0.0) ** 2 + max(qy, 0.0) ** 2 + max(qz, 0.0) ** 2)
    return o + min(max(qx, max(qy, qz)), 0.0)


@nb.njit(cache=True, fastmath=True)
def piece_sdf(T, S, F, k, x, y, z, sy, sx):
    """distance to piece k (1..6 real, 7..12 board icon) at the local point.  sy, sx: extra squash factors."""
    x /= sx
    z /= sx
    y /= sy
    r = math.sqrt(x * x + z * z)
    d = _tab(T, k, r, y)
    b = k if k < 7 else k - 6
    f = F[k]
    if b == R:                                        # battlements
        if y > f[0] - .1:
            a = math.atan2(z, x) + .28
            w = 2 * math.pi / f[2]
            a = a - w * math.floor(a / w + .5)
            cut = max(max(abs(math.sin(a)) * r - f[1], f[0] - y), .12 - r)
            d = max(d, -cut)
    elif b == Q:                                      # coronet
        if y > f[0] - .25 and r > .15:
            a = math.atan2(z, x) + .17
            w = 2 * math.pi / f[2]
            a = a - w * math.floor(a / w + .5)
            s = math.sin(a) * r
            cut = f[1] - math.sqrt(s * s + (y - f[0]) ** 2 + (max(0.0, .235 - r) * 3) ** 2)
            d = max(d, cut)
            if k > 6:                                 # icon: a bead on every point
                a = math.atan2(z, x) + .17 + math.pi / f[2]
                a = a - w * math.floor(a / w + .5)
                c, s = math.cos(a) * r - .332, math.sin(a) * r
                d = min(d, math.sqrt(c * c + s * s + (y - .850) ** 2) - .043)
    elif b == B:                                      # the mitre's slit
        if y > f[1] - .25:
            ca, sa = math.cos(.62), math.sin(.62)
            u, v = (x - f[0]) * ca + (y - f[1]) * sa, -(x - f[0]) * sa + (y - f[1]) * ca
            cut = -max(abs(v) - f[3], abs(u - .10) - f[2])
            d = max(d, cut)
    elif b == K:                                      # flared cross
        if y > f[0] - .3:
            cy = y - f[0]
            q = .30 if k < 7 else .42
            w1 = f[3] + q * abs(cy) ** 1.5
            w2 = f[3] + q * abs(x) ** 1.5
            c1 = max(max(abs(x) - w1, abs(cy) - f[1]), abs(z) - f[4])
            c2 = max(max(abs(cy) - w2, abs(x) - f[2]), abs(z) - f[4])
            d = min(d, min(c1, c2) * .8)
    elif b == N:
        g = f[1]
        X, Y, Z = x / g, (y - f[0]) / g + .27, z / g
        s = _tabS(S, X, Y)
        if s < .25:
            q = max(-s, 0.0)
            hw = .155 - .060 * min(1.0, max(0.0, (Y - .45) / .55))                 # slab half width, slimmer at the top
            hw -= .030 * min(1.0, max(0.0, (-.14 - X) / .2))                       # and at the muzzle
            e = min(1.0, q / .085)
            h = hw * math.sqrt(max(0.0, 1 - (1 - e) ** 2))
            c = math.sqrt((X + .115) ** 2 + (Y - .745) ** 2)
            h += .018 * math.exp(-(c / .085) ** 2)                                 # cheek
            dk = max(s, (abs(Z) - h) * .62)
            d = min(d, dk * g)
    return d * min(sx, sy)


@nb.njit(cache=True, fastmath=True)
def scene_sdf(T, S, F, kinds, px, pz, rot, lift, tilt, sy, sx, x, y, z, floor):
    """distance and id; pieces are found through their board cell (with neighbours); far pieces only bound the step"""
    d, who = (y if floor else 9.0), -1                # floor
    for n in range(len(kinds)):
        dx, dz = x - px[n], z - pz[n]
        dy = y - lift[n]
        q = dx * dx + dz * dz
        far = math.sqrt(q) - .62 if tilt[n, 0] == 0 and tilt[n, 1] == 0 else math.sqrt(q + (dy - .9) ** 2) - 1.35
        if far > .30:
            if far < d:
                d = far
                who = n
            continue
        c, s = math.cos(rot[n]), math.sin(rot[n])
        lx, lz = dx * c + dz * s, -dx * s + dz * c
        ly = dy
        if tilt[n, 0] != 0:                           # lean about the local z axis, pivot at mid height
            ct, st = math.cos(tilt[n, 0]), math.sin(tilt[n, 0])
            h = ly - .7
            lx, h = lx * ct + h * st, -lx * st + h * ct
            ly = h + .7
        if tilt[n, 1] != 0:
            ct, st = math.cos(tilt[n, 1]), math.sin(tilt[n, 1])
            h = ly - .7
            lz, h = lz * ct + h * st, -lz * st + h * ct
            ly = h + .7
        e = piece_sdf(T, S, F, kinds[n], lx, ly, lz, sy, sx)
        if e < d:
            d = e
            who = n
    return d, who


@nb.njit(cache=True, fastmath=True, parallel=True)
def march(T, S, F, kinds, px, pz, rot, lift, tilt, sy, sx, eye, fw, rt, up, fx, W, H, cx, cy, light, floor, ortho):
    dep = np.full((H, W), 1e9, np.float32)
    ids = np.full((H, W), -2, np.int16)               # -2 sky, -1 floor, n piece
    nor = np.zeros((H, W, 3), np.float32)
    pos = np.zeros((H, W, 3), np.float32)
    sha = np.zeros((H, W), np.float32)                # 1 = in cast shadow
    for j in nb.prange(H):
        for i in range(W):
            u, v = (i + .5 - cx) / fx, -(j + .5 - cy) / fx
            if ortho:
                ox, oy, oz = eye[0] + rt[0] * u + up[0] * v, eye[1] + rt[1] * u + up[1] * v, eye[2] + rt[2] * u + up[2] * v
                dx, dy, dz = fw[0], fw[1], fw[2]
            else:
                ox, oy, oz = eye[0], eye[1], eye[2]
                dx, dy, dz = fw[0] + rt[0] * u + up[0] * v, fw[1] + rt[1] * u + up[1] * v, fw[2] + rt[2] * u + up[2] * v
                q = 1 / math.sqrt(dx * dx + dy * dy + dz * dz)
                dx *= q
                dy *= q
                dz *= q
            t, hit, who = .02, False, -2
            for _ in range(220):
                x, y, z = ox + dx * t, oy + dy * t, oz + dz * t
                d, who = scene_sdf(T, S, F, kinds, px, pz, rot, lift, tilt, sy, sx, x, y, z, floor)
                if d < .0006 * (1 + t * .15) and who != -2:
                    hit = floor or who != -1
                    if hit:
                        break
                t += d * .92
                if t > 60:
                    break
            if not hit:
                continue
            x, y, z = ox + dx * t, oy + dy * t, oz + dz * t
            dep[j, i] = t
            ids[j, i] = who
            pos[j, i, 0], pos[j, i, 1], pos[j, i, 2] = x, y, z
            if who == -1:
                nx, ny, nz = 0.0, 1.0, 0.0
            else:
                e = .0016
                a = scene_sdf(T, S, F, kinds, px, pz, rot, lift, tilt, sy, sx, x + e, y, z, floor)[0] - scene_sdf(T, S, F, kinds, px, pz, rot, lift, tilt, sy, sx, x - e, y, z, floor)[0]
                b = scene_sdf(T, S, F, kinds, px, pz, rot, lift, tilt, sy, sx, x, y + e, z, floor)[0] - scene_sdf(T, S, F, kinds, px, pz, rot, lift, tilt, sy, sx, x, y - e, z, floor)[0]
                c = scene_sdf(T, S, F, kinds, px, pz, rot, lift, tilt, sy, sx, x, y, z + e, floor)[0] - scene_sdf(T, S, F, kinds, px, pz, rot, lift, tilt, sy, sx, x, y, z - e, floor)[0]
                q = 1 / math.sqrt(a * a + b * b + c * c + 1e-20)
                nx, ny, nz = a * q, b * q, c * q
            nor[j, i, 0], nor[j, i, 1], nor[j, i, 2] = nx, ny, nz
            # shadow ray
            if nx * light[0] + ny * light[1] + nz * light[2] > 0:
                t2 = .015
                bx, by, bz = x + nx * .004, y + ny * .004, z + nz * .004
                for _ in range(90):
                    d, w2 = scene_sdf(T, S, F, kinds, px, pz, rot, lift, tilt, sy, sx, bx + light[0] * t2, by + light[1] * t2, bz + light[2] * t2, floor)
                    if w2 == -1:
                        d = max(d, .02)
                    elif d < .0012:
                        sha[j, i] = 1
                        break
                    t2 += max(d, .004)
                    if t2 > 9 or by + light[1] * t2 > 2.6:
                        break
    return dep, ids, nor, pos, sha


def norm(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def render(pieces, eye, target, fov=35, W=800, H=600, roll=0, light=(-.55, .75, -.45), floor=True, ortho=None, center=(.5, .5), sy=1.0, sx=1.0):
    """pieces: list of dicts(kind, x, z, white, rot=0, lift=0, tilt=(0,0)).  ortho = view height in units (then fov is unused)."""
    T, S = tables()
    n = max(1, len(pieces))
    kinds = np.zeros(n, np.int64); px = np.full(n, 99.); pz = np.full(n, 99.); rot = np.zeros(n); lift = np.zeros(n); tilt = np.zeros((n, 2))
    for i, p in enumerate(pieces):
        kinds[i], px[i], pz[i], rot[i], lift[i] = p["kind"], p["x"], p["z"], p.get("rot", 0), p.get("lift", 0)
        tilt[i] = p.get("tilt", (0, 0))
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    fw = norm(target - eye)
    rt = norm(np.cross([0, 1, 0], fw))                # x to the right when looking to +z
    up = np.cross(fw, rt)
    if roll:
        c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll))
        rt, up = rt * c + up * s, up * c - rt * s
    fx = H / ortho if ortho else H / (2 * math.tan(math.radians(fov) / 2))
    L = norm(light)
    dep, ids, nor, pos, sha = march(T, S, FE, kinds, px, pz, rot, lift, tilt, sy, sx, eye, fw, rt, up, fx, W, H, W * center[0], H * center[1], L, floor, bool(ortho))
    white = np.array([p["white"] for p in pieces] + [True], bool)
    return dict(depth=dep, id=ids, n=nor, p=pos, sh=sha, L=L, eye=eye, fw=fw, rt=rt, up=up, fx=fx, cx=W * center[0], cy=H * center[1], white=white, W=W, H=H,
                px=px, pz=pz, rot=rot, lift=lift, tilt=tilt, kinds=kinds, sy=sy, sx=sx, ortho=ortho)


def project(g, x, y, z):
    v = np.array([x, y, z], float) - g["eye"]
    a, b, c = v @ g["rt"], v @ g["up"], v @ g["fw"]
    if g["ortho"]:
        c = 1.0
    return g["cx"] + g["fx"] * a / c, g["cy"] - g["fx"] * b / c


if __name__ == "__main__":
    import time

    import cv2
    ps = [dict(kind=k, x=i * 1.0 + .5, z=.5, white=True, rot=0) for i, k in enumerate((P, R, N, B, Q, K))]
    t = time.time()
    g = render(ps, eye=(3, 2.2, -7), target=(3, .85, .5), fov=24, W=1500, H=700)
    print("render", time.time() - t)
    lam = np.clip((g["n"] * g["L"]).sum(-1), 0, 1) * (1 - g["sh"])
    im = np.where(g["id"] >= 0, 60 + 190 * lam, np.where(g["id"] == -1, 215 - 120 * g["sh"], 255))
    cv2.imwrite(str(BUILD / "solid_test.png"), im.astype(np.uint8))
