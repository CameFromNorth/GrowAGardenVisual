"""Everything that is made of cubes, as numpy grids: the six pieces, trees, lamps, clouds, pixel letters, and the way from a grid to a mesh.

A grid is an int8 array [x, y, z]; 0 is air, every other number is a material of its model (see world.py)."""
import numpy as np
from scipy import ndimage as nd

C = 24                                                  # cubes to one square of the board
BODY, GLOW, TRIM = 1, 2, 3
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
S = 20                                                  # footprint of a piece grid
ax = np.arange(S) - S / 2 + .5
X, Y = np.meshgrid(ax, ax, indexing="ij")
R = np.hypot(X, Y)
BOX = np.maximum(np.abs(X), np.abs(Y))


def lathe(prof, k=.22):
    """list of (height, radius[, material]); the outline is a circle with a little of a square in it"""
    g = np.zeros((S, S, sum(p[0] for p in prof)), np.int8)
    z = 0
    q = (1 - k) * R + k * BOX * 1.12
    for p in prof:
        g[..., z:z + p[0]][q <= p[1]] = p[2] if len(p) > 2 else BODY
        z += p[0]
    return g


def ball(g, z, r, sq=1.0, mat=BODY):
    zz = np.arange(g.shape[2]) + .5
    d = np.sqrt(R[..., None] ** 2 + ((zz - z) * sq) ** 2)
    g[(d <= r) & (g == 0)] = mat
    return g


def grow(g, h):
    return np.concatenate([g, np.zeros((S, S, h - g.shape[2]), np.int8)], 2)


FOOT = [(2, 8.6), (1, 8.6, TRIM), (1, 7.6), (1, 6.6)]
FOOTS = [(2, 7.6), (1, 7.6, TRIM), (1, 6.6), (1, 5.5)]


def pawn():
    g = grow(lathe(FOOTS + [(1, 4.6), (2, 3.7), (3, 3.1), (1, 4.2), (1, 5.3, GLOW), (1, 4.0)]), 21)
    return ball(g, 16.0, 4.7)


def rook():
    g = lathe(FOOT + [(1, 6.0), (2, 5.4), (5, 5.0), (1, 5.4), (1, 6.4, GLOW), (1, 7.0), (3, 7.6), (3, 7.6)])
    top = g.shape[2]
    inner = R <= 5.0
    g[inner, top - 3:] = 0
    gap = ((np.abs(X) < 1.6) | (np.abs(Y) < 1.6))
    g[gap, top - 2:] = 0
    d = (np.abs(np.abs(X) - np.abs(Y)) < .1) & (R > 5)
    for z in (7, 8, 9, 10):                              # arrow slits that glow
        g[(np.abs(X) < 1.1) & (np.abs(Y) > 4.0) & (g[..., z] > 0), z] = GLOW
        g[(np.abs(Y) < 1.1) & (np.abs(X) > 4.0) & (g[..., z] > 0), z] = GLOW
    return g


def bishop():
    g = grow(lathe(FOOT + [(1, 5.4), (2, 4.3), (4, 3.4), (1, 4.6), (1, 5.8, GLOW), (1, 4.2)]), 30)
    zz = np.arange(30) + .5
    r = np.interp(zz, [14.5, 16, 18.5, 21, 23.5, 25.5, 27], [3.2, 4.6, 5.3, 4.9, 3.8, 2.4, 1.2], 0, 0)
    g[(R[..., None] <= r) & (g == 0)] = BODY
    ball(g, 27.6, 1.7)
    for x in range(S):                                   # the cut in the mitre, seen from the front and the back
        for z in range(18, 28):
            u = ax[x]
            if u > -.6 and abs((z - 19.5) - (u + .5) * 1.25) < 1.0:
                m = g[x, :, z] > 0
                g[x, m, z] = GLOW
    return g


def queen():
    g = grow(lathe(FOOT + [(1, 5.8), (2, 4.6), (3, 3.7), (5, 3.1), (1, 4.6), (1, 6.0, GLOW), (1, 4.2), (1, 4.0), (2, 4.6), (2, 5.6), (2, 6.6)]), 33)
    top = 26
    th = np.arctan2(Y, X)
    pt = np.cos(8 * th) > -.05
    ring = (R <= 7.6) & (R > 4.6)
    g[ring & pt, top:top + 2] = BODY
    g[ring & (np.cos(8 * th) > .55), top + 2] = GLOW
    g[R <= 4.7, top] = BODY
    ball(g, 27.4, 3.7)
    ball(g, 31.0, 1.6, mat=GLOW)
    return g


def king():
    g = grow(lathe(FOOT + [(1, 6.2), (2, 5.2), (3, 4.4), (5, 3.9), (1, 5.2), (1, 6.4, GLOW), (1, 4.8), (2, 4.9), (3, 5.7), (2, 6.6), (1, 6.9, TRIM), (1, 5.6), (1, 4.2)]), 38)
    z = 28
    g[(np.abs(X) < 1.2) & (np.abs(Y) < 1.2), z:z + 10] = GLOW
    g[(np.abs(X) < 3.6) & (np.abs(Y) < 1.2), z + 4:z + 7] = GLOW
    return g


HORSE = """
.........##.........
........###.........
.......######.......
.....#########m.....
....###########m....
...############mm...
..##############m...
.###############mm..
.################m..
#################mm.
######..#########m..
.###...##########mm.
......###########m..
.....############m..
.....############...
....############....
....############....
....###########.....
"""


def knight():
    g = grow(lathe(FOOT + [(1, 6.8), (1, 7.2, GLOW), (1, 6.4)]), 26)
    a = [r for r in HORSE.strip().split("\n")]
    n = len(a)
    m = np.array([[c != "." for c in r] for r in a])
    mane = np.array([[c == "m" for c in r] for r in a])
    d = nd.distance_transform_edt(np.pad(m, ((1, 0), (1, 1)), constant_values=False))[1:, 1:-1]
    half = np.minimum(4.6, .9 + d * .95)
    half = np.where(mane, 1.2, half)
    for i in range(n):
        z = 7 + n - i
        for x in range(S):
            if m[i, x] and z < 26:
                w = np.abs(ax) <= half[i, x]
                g[x, w, z] = TRIM if mane[i, x] else BODY
    z = 7 + n - 5
    for x in (6, 7):                                     # eyes, nostrils
        y = np.flatnonzero(g[x, :, z])
        g[x, [y[0], y[-1]], z] = GLOW
        g[x, [y[0], y[-1]], z - 1] = GLOW
    # ears
    for y in (6, 7, 12, 13):
        g[9:11, y, 24:26] = BODY
    g[:, 9:11, 25][g[:, 9:11, 25] == BODY] = 0
    return g


PIECES = dict(p=pawn, n=knight, b=bishop, r=rook, q=queen, k=king)

FACES = [((1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]), ((-1, 0, 0), [(0, 1, 0), (0, 0, 0), (0, 0, 1), (0, 1, 1)]),
         ((0, 1, 0), [(1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)]), ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
         ((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]), ((0, 0, -1), [(0, 1, 0), (1, 1, 0), (1, 0, 0), (0, 0, 0)])]


def surface(g, seed=0, bottom=True):
    """grid -> vertices (n*4, 3) in cells, material per face, a random number per cube on every face"""
    p = np.pad(g, 1)
    rnd = np.random.default_rng(seed).random(g.shape).astype(np.float32)
    V, M, Q = [], [], []
    for d, c in FACES:
        if d == (0, 0, -1) and not bottom:
            continue
        n = p[1 + d[0]:p.shape[0] - 1 + d[0], 1 + d[1]:p.shape[1] - 1 + d[1], 1 + d[2]:p.shape[2] - 1 + d[2]]
        i = np.argwhere((g > 0) & (n == 0))
        V.append((i[:, None] + np.array(c)[None]).reshape(-1, 3))
        M.append(g[tuple(i.T)])
        Q.append(rnd[tuple(i.T)])
    return np.concatenate(V).astype(np.float32), np.concatenate(M), np.concatenate(Q)


if __name__ == "__main__":
    import sys

    import cv2
    out = []
    for k, f in PIECES.items():
        g = f()
        V, M, Q = surface(g)
        print(KIND[k], g.shape, (g > 0).sum(), len(M))
        im = np.zeros((40, S + 2, 3), np.uint8) + 40
        for x in range(S):
            for z in range(g.shape[2]):
                c = g[x, :, z]
                if c.any():
                    y = np.flatnonzero(c)[0]
                    im[39 - z, x + 1] = [(0, 0, 0), (215, 220, 225), (200, 220, 40), (150, 150, 90)][c[y]]
                    im[39 - z, x + 1] = (im[39 - z, x + 1] * (1 - .045 * y)).astype(np.uint8)
        out.append(im)
    cv2.imwrite(sys.argv[1], cv2.resize(np.hstack(out), None, fx=12, fy=12, interpolation=cv2.INTER_NEAREST))
