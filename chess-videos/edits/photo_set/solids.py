"""Our own Staunton set as signed distance fields -> triangle meshes.   python solids.py [resolution]

Units: one board square = 1; pieces stand on y = 0 (z = 0 in the exported meshes).  The turned parts come from hand-made
profiles, crown / battlements / cross / slit are cut analytically, the knight is a carved slab: a side silhouette with a
bulging thickness and grooves for eye, nostril, mouth, jaw and mane.  Everything here was drawn for this project.
"""
import math
import os
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np

HERE = Path(__file__).resolve().parent
MESH = HERE.parent.parent / "build/edits/photo_set/mesh"
KIND = dict(pawn=1, knight=2, bishop=3, rook=4, queen=5, king=6)
TOP = dict(pawn=.94, knight=1.17, bishop=1.44, rook=1.12, queen=1.69, king=1.95)      # heights in squares
TOPC = dict(pawn=.68, knight=.86, bishop=.915, rook=.79, queen=.955, king=1.03)       # compact board versions
GR, RW, YH, Y0 = 500, 300, 1040, .06                  # profile table: cells per unit, size, y offset
KG, KX0, KY0, KNX, KNY = 500, -.55, .15, 520, 560     # knight table


def smooth(pts, n=12):
    """Catmull-Rom through pts"""
    a = np.asarray(pts, float)
    q = np.vstack([a[:1], a, a[-1:]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    seg = lambda p0, p1, p2, p3: .5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)
    return np.vstack([seg(*q[i:i + 4]) for i in range(len(a) - 1)] + [a[-1:]])


def ring(r, y0, y1, out):
    t = np.linspace(-np.pi / 2, np.pi / 2, 18)
    return np.c_[r + out * np.cos(t), (y0 + y1) / 2 + (y1 - y0) / 2 * np.sin(t)]


def ball(cy, rad, r0=0.0):
    a0 = -math.pi / 2 + (math.asin(min(1, r0 / rad)) if r0 else 0)
    t = np.linspace(a0, math.pi / 2, 36)
    return np.c_[rad * np.cos(t), cy + rad * np.sin(t)]


def base(R):
    return [np.array([[0, 0], [R * .97, 0], [R, .02], [R, .085], [R * .97, .11], [R * .885, .125]]), ring(R * .80, .125, .20, R * .085), np.array([[R * .77, .205]])]


def profiles():
    pr = {}
    pr[1] = np.vstack(base(.345) + [smooth([(.262, .21), (.19, .30), (.135, .43), (.115, .54)]), ring(.12, .545, .60, .085), np.array([[.118, .605]]), ball(.765, .172, .10)])
    pr[4] = np.vstack(base(.385) + [smooth([(.292, .21), (.235, .32), (.205, .50), (.198, .68), (.225, .775)]), ring(.225, .785, .84, .065),
                                    np.array([[.268, .845], [.292, 1.10], [.283, 1.115], [.205, 1.115], [.205, 1.0], [0, 1.0]])])
    pr[3] = np.vstack(base(.365) + [smooth([(.277, .21), (.195, .34), (.135, .58), (.118, .80)]), ring(.12, .80, .85, .10), ring(.115, .86, .90, .055),
                                    smooth([(.11, .905), (.165, .97), (.197, 1.06), (.187, 1.14), (.135, 1.25), (.055, 1.345)]), ball(1.385, .052, .035)])
    pr[5] = np.vstack(base(.415) + [smooth([(.315, .21), (.225, .38), (.160, .68), (.135, .98)]), ring(.135, .985, 1.045, .125), ring(.13, 1.05, 1.09, .07),
                                    smooth([(.13, 1.095), (.155, 1.22), (.205, 1.36), (.285, 1.50)]), np.array([[.292, 1.525], [.262, 1.53]]),
                                    smooth([(.225, 1.475), (.16, 1.525), (.075, 1.575)]), ball(1.625, .062, .05)])
    pr[6] = np.vstack(base(.425) + [smooth([(.322, .21), (.235, .40), (.170, .74), (.148, 1.05)]), ring(.148, 1.055, 1.115, .125), ring(.14, 1.12, 1.16, .07),
                                    smooth([(.14, 1.165), (.17, 1.30), (.215, 1.44), (.268, 1.56)]), np.array([[.275, 1.585], [.262, 1.605]]),
                                    smooth([(.24, 1.61), (.165, 1.655), (.06, 1.685), (.04, 1.70)]), np.array([[0, 1.70]])])
    pr[2] = np.vstack(base(.385) + [smooth([(.292, .21), (.282, .235)]), ring(.262, .235, .275, .02), np.array([[.24, .28], [.20, .30], [0, .30]])])
    return pr


def cbase(R):
    return [np.array([[0, 0], [R * .97, 0], [R, .015], [R, .062], [R * .97, .080], [R * .90, .088]]), ring(R * .80, .088, .140, R * .09), np.array([[R * .77, .144]])]


def profiles_compact():
    """short, wide, big-headed: about one square high, for a flat board"""
    pr = {}
    pr[1] = np.vstack(cbase(.290) + [smooth([(.218, .148), (.150, .215), (.112, .300), (.105, .345)]), ring(.105, .350, .398, .085), np.array([[.100, .402]]), ball(.528, .152, .09)])
    pr[4] = np.vstack(cbase(.335) + [smooth([(.254, .148), (.212, .225), (.198, .33), (.200, .43), (.225, .485)]), ring(.225, .490, .538, .055),
                                     np.array([[.268, .542], [.292, .775], [.284, .788], [.212, .788], [.212, .69], [0, .69]])])
    pr[3] = np.vstack(cbase(.325) + [smooth([(.246, .148), (.170, .225), (.130, .315), (.122, .355)]), ring(.122, .358, .405, .095),
                                     smooth([(.112, .410), (.178, .475), (.212, .565), (.195, .665), (.125, .765), (.055, .825)]), ball(.862, .053, .036)])
    pr[5] = np.vstack(cbase(.355) + [smooth([(.270, .148), (.200, .235), (.160, .345), (.152, .395)]), ring(.150, .398, .445, .105),
                                     smooth([(.140, .450), (.168, .545), (.232, .665), (.330, .790)]), np.array([[.338, .812], [.300, .818]]),
                                     smooth([(.26, .765), (.17, .805), (.075, .840)]), ball(.892, .062, .05)])
    pr[6] = np.vstack(cbase(.355) + [smooth([(.272, .148), (.205, .235), (.168, .345), (.160, .400)]), ring(.158, .403, .450, .105),
                                     smooth([(.150, .455), (.185, .545), (.238, .630), (.292, .705)]), np.array([[.300, .728], [.286, .745]]),
                                     smooth([(.255, .750), (.165, .785), (.060, .808), (.045, .82)]), np.array([[0, .82]])])
    pr[2] = np.vstack(cbase(.335) + [np.array([[.250, .150], [.235, .175], [.19, .185], [0, .185]])])
    return pr


# battlement y, notch, start y | coronet y, notch radius, points, bead radius | slit x, y, half length, half width | cross y, half height, half width, arm, half depth, flare | knight foot y, scale
FE = np.zeros((2, 7, 6))
FE[0, 4], FE[1, 4] = (.985, .052, .88, 0, 0, 0), (.680, .050, .58, 0, 0, 0)
FE[0, 5], FE[1, 5] = (1.558, .070, 9, 0, 0, 0), (.830, .092, 8, .043, 0, 0)
FE[0, 3], FE[1, 3] = (.10, 1.165, .17, .020, 0, 0), (.085, .600, .155, .021, 0, 0)
FE[0, 6], FE[1, 6] = (1.815, .125, .112, .031, .034, .32), (.918, .112, .112, .036, .045, .42)
FE[0, 2], FE[1, 2] = (.27, 1.0, 0, 0, 0, 0), (.165, .775, 0, 0, 0, 0)


# ---- the knight, side view, facing -x -------------------------------------------------------------------------------
def knight_outline():
    a = smooth([(-.225, .27), (-.215, .36), (-.150, .47), (-.085, .565), (-.075, .645)])                     # chest up to the throat
    b = smooth([(-.075, .645), (-.135, .640), (-.190, .610), (-.235, .565)])                                 # jaw line to the chin
    c = smooth([(-.235, .565), (-.290, .545), (-.345, .570), (-.375, .615), (-.372, .665)])                  # lip and muzzle
    d = smooth([(-.372, .665), (-.340, .735), (-.285, .815), (-.225, .900), (-.180, .985)])                  # nose up to the brow
    e = np.array([[-.150, 1.045], [-.118, 1.150], [-.070, 1.085], [-.035, 1.165], [.010, 1.070]])            # ears
    f = smooth([(.010, 1.070), (.090, 1.030), (.170, .940), (.235, .800), (.268, .640), (.270, .470), (.245, .340), (.235, .27)], 60)
    t = np.linspace(0, 1, len(f))                                                                            # locks of the mane: soft scallops
    n = np.c_[np.gradient(f[:, 1]), -np.gradient(f[:, 0])]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    s = (t * 7.0) % 1.0
    f = f - n * (.026 * (1 - np.sin(np.pi * np.clip(s * .94 + .06, 0, 1)) ** .7) * np.clip(t * 9, 0, 1) * np.clip((1 - t) * 6, 0, 1))[:, None]
    return np.vstack([a, b[1:], c[1:], d[1:], e, f])


GROOVES = [                                           # points, widths, depth
    ([(-.363, .601), (-.312, .592), (-.250, .616)], (.014, .012, .004), .010),                               # mouth
    ([(-.088, .598), (-.032, .655), (-.008, .740), (-.030, .830)], (.006, .024, .020, .004), .016),          # jaw
    ([(-.060, .545), (-.014, .440), (-.026, .320)], (.004, .020, .004), .010),                               # neck muscle
    ([(.058, 1.050), (.020, .975), (-.004, .870)], (.030, .020, .004), .020),                                # mane
    ([(.146, .972), (.082, .892), (.048, .780)], (.034, .022, .004), .022),
    ([(.208, .884), (.130, .802), (.088, .690)], (.036, .024, .004), .023),
    ([(.244, .776), (.162, .700), (.114, .588)], (.036, .024, .004), .023),
    ([(.266, .662), (.178, .590), (.128, .478)], (.036, .024, .004), .023),
    ([(.270, .545), (.184, .478), (.138, .380)], (.034, .022, .004), .022),
    ([(.262, .430), (.186, .372), (.150, .305)], (.028, .018, .004), .018),
]


def knight_relief():
    """side-view height map: > 0 is carved away, < 0 is raised"""
    gx, gy = np.arange(KNX) / KG + KX0, np.arange(KNY) / KG + KY0
    X, Y = np.meshgrid(gx, gy)
    G = np.zeros(X.shape)
    for pts, wd, dep in GROOVES:
        c = smooth(pts, 14)
        w = np.interp(np.linspace(0, len(pts) - 1, len(c)), range(len(pts)), wd)
        g = np.zeros(X.shape)
        for (x0, y0), (x1, y1), w0 in zip(c[:-1], c[1:], w):
            ex, ey = x1 - x0, y1 - y0
            h = np.clip(((X - x0) * ex + (Y - y0) * ey) / (ex * ex + ey * ey + 1e-12), 0, 1)
            q = np.hypot(X - x0 - ex * h, Y - y0 - ey * h)
            g = np.maximum(g, dep * (w0 / max(wd)) ** .8 * np.exp(-(q / (.55 * w0 + .005)) ** 2))
        G = np.maximum(G, g)
    # eye: a ball in an almond socket under a brow
    ca, sa = math.cos(.58), math.sin(.58)
    u, v = (X + .172) * ca + (Y - .868) * sa, -(X + .172) * sa + (Y - .868) * ca
    e = np.sqrt((u / .046) ** 2 + ((v + .10 * (u / .046) ** 2 * .02) / .025) ** 2)
    G += .017 * np.exp(-((e - 1.0) / .30) ** 2) - .010 * np.exp(-(e / .62) ** 2)
    b = np.sqrt((u / .070) ** 2 + ((v - .046 + .012 * (u / .05) ** 2) / .015) ** 2)
    G -= .011 * np.exp(-b ** 2)
    # nostril and the flare around it
    n = np.sqrt(((X + .322) / .022) ** 2 + ((Y - .650) / .015) ** 2)
    G += .018 * np.exp(-n ** 2) - .006 * np.exp(-((n - 2.0) / .8) ** 2)
    # cheek
    G -= .016 * np.exp(-(((X + .105) / .095) ** 2 + ((Y - .745) / .090) ** 2) ** 1.4)
    return G.astype(np.float32)


@nb.njit(cache=True)
def _poly(V, gx, gy):
    out = np.empty((len(gy), len(gx)), np.float32)
    n = len(V)
    for j in range(len(gy)):
        for i in range(len(gx)):
            px, py, d, s, k = gx[i], gy[j], 1e18, 1.0, n - 1
            for m in range(n):
                ex, ey, wx, wy = V[k, 0] - V[m, 0], V[k, 1] - V[m, 1], px - V[m, 0], py - V[m, 1]
                l2 = ex * ex + ey * ey
                t = 0.0 if l2 == 0 else min(1.0, max(0.0, (wx * ex + wy * ey) / l2))
                q = (wx - ex * t) ** 2 + (wy - ey * t) ** 2
                d = min(d, q)
                c1, c2, c3 = py >= V[m, 1], py < V[k, 1], ex * wy > ey * wx
                if (c1 and c2 and c3) or (not c1 and not c2 and not c3):
                    s = -s
                k = m
            out[j, i] = s * math.sqrt(d)
    return out


@nb.njit(cache=True, inline="always", fastmath=True)
def _bil(A, a, b):
    a = min(max(a, 0.0), A.shape[1] - 1.001)
    b = min(max(b, 0.0), A.shape[0] - 1.001)
    i, j = int(a), int(b)
    u, v = a - i, b - j
    return (A[j, i] * (1 - u) + A[j, i + 1] * u) * (1 - v) + (A[j + 1, i] * (1 - u) + A[j + 1, i + 1] * u) * v


@nb.njit(cache=True, fastmath=True)
def sdf(T, S, G, F, k, x, y, z):
    r = math.sqrt(x * x + z * z)
    d = _bil(T, r * GR, (y + Y0) * GR)
    f = F[k]
    if k == 4 and y > f[2]:                           # battlements
        a, w = math.atan2(z, x) + .28, math.pi / 3
        a -= w * math.floor(a / w + .5)
        d = max(d, -max(max(abs(math.sin(a)) * r - f[1], f[0] - y), .12 - r))
    elif k == 5 and y > f[0] - .26 and r > .15:       # coronet
        a, w = math.atan2(z, x) + .17, 2 * math.pi / f[2]
        b = a - w * math.floor(a / w + .5)
        s = math.sin(b) * r
        d = max(d, f[1] - math.sqrt(s * s + (y - f[0]) ** 2 + (max(0.0, .235 - r) * 3) ** 2))
        if f[3] > 0:                                  # beads on the points
            b = a + w / 2 - w * math.floor((a + w / 2) / w + .5)
            c, s = math.cos(b) * r - .332, math.sin(b) * r
            d = min(d, math.sqrt(c * c + s * s + (y - f[0] - .020) ** 2) - f[3])
    elif k == 3 and y > f[1] - .26:                   # the mitre's slit
        ca, sa = math.cos(.62), math.sin(.62)
        u, v = (x - f[0]) * ca + (y - f[1]) * sa, -(x - f[0]) * sa + (y - f[1]) * ca
        d = max(d, -max(abs(v) - f[3], abs(u - .10) - f[2]))
    elif k == 6 and y > f[0] - .31:                   # flared cross
        cy = y - f[0]
        c1 = max(max(abs(x) - f[3] - f[5] * abs(cy) ** 1.5, abs(cy) - f[1]), abs(z) - f[4])
        c2 = max(max(abs(cy) - f[3] - f[5] * abs(x) ** 1.5, abs(x) - f[2]), abs(z) - f[4])
        d = min(d, min(c1, c2) * .8)
    elif k == 2 and y > f[0] - .06:
        g = f[1]
        x, y, z = x / g, (y - f[0]) / g + .27, z / g
        s = _bil(S, (x - KX0) * KG, (y - KY0) * KG)
        hw = .155 - .060 * min(1.0, max(0.0, (y - .45) / .55)) - .030 * min(1.0, max(0.0, (-.14 - x) / .2))
        e = min(1.0, max(-s, 0.0) / .085)
        h = hw * math.sqrt(max(0.0, 1 - (1 - e) ** 2)) - _bil(G, (x - KX0) * KG, (y - KY0) * KG) * min(1.0, e * 3)
        d = min(d, max(s, (abs(z) - h) * .62) * g)
    return d


@nb.njit(parallel=True, fastmath=True, cache=True)
def volume(T, S, G, F, k, xs, ys, zs):
    out = np.empty((len(xs), len(ys), len(zs)), np.float32)
    for i in nb.prange(len(xs)):
        for j in range(len(ys)):
            for m in range(len(zs)):
                out[i, j, m] = sdf(T, S, G, F, k, xs[i], ys[j], zs[m])
    return out


def build(res=300):
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    MESH.mkdir(parents=True, exist_ok=True)
    S = _poly(knight_outline(), np.arange(KNX) / KG + KX0, np.arange(KNY) / KG + KY0)
    G = knight_relief()
    for c, (pr, tops) in enumerate(((profiles(), TOP), (profiles_compact(), TOPC))):
        for name, k in KIND.items():
            t = time.time()
            p = pr[k]
            T = _poly(np.vstack([p, p[::-1] * [-1, 1]]), np.arange(RW) / GR, np.arange(YH) / GR - Y0)
            xs, zs = np.arange(-.47, .47, 1 / res), np.arange(-.47, .47, 1 / res)
            ys = np.arange(-.03, tops[name] + .06, 1 / res)
            g = volume(T, S, G, FE[c], k, xs, ys, zs)
            g = gaussian_filter(g, (.0060 if k == 2 else .0022) * res, mode="nearest")     # round the carving, keep turned edges crisp
            g = np.maximum(g, -ys[None, :, None])                                          # flat foot
            v, f, n, _ = marching_cubes(g, 0.0, spacing=(1 / res,) * 3)
            v += np.array([xs[0], ys[0], zs[0]])
            n = n / np.maximum(1e-9, np.linalg.norm(n, axis=1, keepdims=True))
            if (n * (v - [0, .4, 0])).sum(1).mean() < 0:
                n = -n
            V, N = v[:, [0, 2, 1]].astype("<f4"), n[:, [0, 2, 1]].astype("<f4")             # y up -> z up
            fn = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
            if (fn * N[f[:, 0]]).sum(1).mean() < 0:
                f = f[:, ::-1]
            name += "_c" * c
            tmp = MESH / f"{name}.tmp"
            with open(tmp, "wb") as h:
                h.write(("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(V)}\n" + "".join(f"property float {a}\n" for a in ("x", "y", "z", "nx", "ny", "nz")) +
                         f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
                h.write(np.hstack([V, N]).tobytes())
                a = np.empty(len(f), dtype=[("n", "u1"), ("i", "<i4", 3)])
                a["n"], a["i"] = 3, f
                h.write(a.tobytes())
            os.replace(tmp, MESH / f"{name}.ply")
            print(f"{name}: {len(V)} points, {len(f)} triangles, {time.time() - t:.1f} s", flush=True)


if __name__ == "__main__":
    build(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
