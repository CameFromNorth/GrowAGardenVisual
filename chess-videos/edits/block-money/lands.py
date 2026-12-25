"""Seven landscapes made of cubes (numpy only) and their skies.  World frame = frame of the board at rest: board at z = 0, ground about z = -9, we look towards +y."""
import math

import numpy as np
from numba import njit, prange
from scipy import ndimage as nd

import voxels as X

GZ = -10.0
A = lambda *a: np.array(a, float)
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)


def noise(shape, scale, seed, octaves=4, gain=.5):
    r = np.random.default_rng(seed)
    out, amp = np.zeros(shape), 1.0
    for _ in range(octaves):
        n = (max(3, int(shape[0] / scale) + 4), max(3, int(shape[1] / scale) + 4))
        g = r.normal(0, 1, n)
        c = np.meshgrid(np.arange(shape[0]) / scale + 1, np.arange(shape[1]) / scale + 1, indexing="ij")
        out += amp * nd.map_coordinates(g, c, order=3, mode="reflect")
        amp *= gain
        scale = max(1.2, scale / 2)
    return out


# ---- skies -----------------------------------------------------------------------------------------------------------------
# zenith, horizon, sun colour, sun direction, glow (wide, narrow), clouds (cover, height, cell, lit, shade), stars, fog (density, colour gain), moon radius
SKY = dict(
    meadow=dict(zen=(.06, .22, .68), hor=(.42, .66, .94), sun=(1.0, .93, .80), dir=unit((-.62, .42, .62)), glow=(.35, .9), cloud=(.06, 70, 7, (1.25, 1.22, 1.18), (.62, .70, .84)), stars=0, fog=.0014, moon=0),
    canyon=dict(zen=(.10, .27, .56), hor=(.92, .60, .36), sun=(1.0, .70, .40), dir=unit((.62, .40, .62)), glow=(.35, 1.2), cloud=(-.05, 80, 8, (1.35, .92, .62), (.62, .42, .42)), stars=0, fog=.0016, moon=0),
    snow=dict(zen=(.035, .12, .44), hor=(.34, .48, .82), sun=(1.0, .78, .62), dir=unit((-.66, .42, .55)), glow=(.35, 1.1), cloud=(-.22, 75, 8, (1.15, .92, .84), (.40, .46, .66)), stars=0, fog=.0019, moon=0),
    moon=dict(zen=(.004, .010, .032), hor=(.030, .085, .17), sun=(.62, .80, 1.0), dir=unit((-.115, .97, .120)), glow=(.10, .7), cloud=(-.05, 62, 7, (.10, .16, .26), (.018, .034, .066)), stars=1.0, fog=.0030, moon=.052),
    blossom=dict(zen=(.14, .30, .74), hor=(.86, .50, .54), sun=(1.0, .84, .68), dir=unit((.55, .72, .42)), glow=(.40, 1.2), cloud=(-.25, 70, 7, (1.15, .92, .90), (.88, .70, .78)), stars=0, fog=.0042, moon=0),
    void=dict(zen=(.0, .0, .0), hor=(.0012, .0016, .0028), sun=(.5, .7, 1.0), dir=unit((-.5, .7, .6)), glow=(0, 0), cloud=(-9, 70, 7, (0, 0, 0), (0, 0, 0)), stars=0, fog=0, moon=0),
    red=dict(zen=(.004, .001, .002), hor=(.62, .034, .008), sun=(1.0, .30, .08), dir=unit((.12, .96, .06)), glow=(.20, 1.1), cloud=(.12, 62, 7, (.80, .075, .02), (.030, .005, .007)), stars=.25, fog=.0036, moon=0),
)


def cloud_field(kind):
    cover = SKY[kind]["cloud"][0]
    n = noise((512, 512), 26, 5 + len(kind), 4, .55)
    return np.clip(np.floor((n + cover - .62) * 4.2 + 1), 0, 6).astype(np.float64)


@njit(parallel=False, fastmath=True, cache=True)
def _sky(D, zen, hor, scol, sd, glow, K, hc, cs, lit, shade, stars, moon, drift, disc, gam):
    n = D.shape[0]
    out = np.empty((n, 3))
    m = K.shape[0]
    for i in range(n):
        x, y, z = D[i]
        e = max(z, 0.0)
        g = e ** gam
        ca = min(1.0, max(-1.0, x * sd[0] + y * sd[1] + z * sd[2]))
        ang = math.acos(ca)
        w = glow[0] * math.exp(-ang * 1.9) + glow[1] * math.exp(-(ang / .16) ** 1.2) * .6
        c0 = hor[0] * (1 - g) + zen[0] * g + scol[0] * w
        c1 = hor[1] * (1 - g) + zen[1] * g + scol[1] * w
        c2 = hor[2] * (1 - g) + zen[2] * g + scol[2] * w
        if stars > 0 and z > 0:
            u, v = math.atan2(x, y) * 150, math.asin(min(1.0, z)) * 150
            iu, iv = math.floor(u), math.floor(v)
            h = math.sin(iu * 127.1 + iv * 311.7) * 43758.5453
            h -= math.floor(h)
            if h > .972:
                h2 = math.sin(iu * 269.5 + iv * 183.3) * 43758.5453
                h2 -= math.floor(h2)
                if abs(u - iu - .5) < .13 + .12 * h2 and abs(v - iv - .5) < .13 + .12 * h2:
                    b = stars * (.15 + 1.6 * h2 ** 6) * min(1.0, z * 6)
                    c0 += b
                    c1 += b
                    c2 += b
        if moon > 0:                                    # a moon laid out of small cubes
            px, pz = x / max(y, 1e-3) - sd[0] / sd[1], z / max(y, 1e-3) - sd[2] / sd[1]
            q = moon / 11
            a, b = math.floor(px / q) + .5, math.floor(pz / q) + .5
            r = math.sqrt(a * a + b * b)
            if y > 0 and r < 10.6:
                h = math.sin(a * 12.9 + b * 78.2) * 43758.5
                h -= math.floor(h)
                s = .86 + .14 * h
                if (a + 3) ** 2 + (b - 3) ** 2 < 9 or (a - 4) ** 2 + (b + 2) ** 2 < 6 or (a + 1) ** 2 + (b + 6) ** 2 < 5:
                    s *= .62
                fu, fv = px / q - math.floor(px / q), pz / q - math.floor(pz / q)
                if min(fu, 1 - fu, fv, 1 - fv) < .06:
                    s *= .82
                c0, c1, c2 = 3.0 * s, 3.3 * s, 3.5 * s
        elif disc > 0 and ca > disc:
            c0, c1, c2 = c0 + scol[0] * 9, c1 + scol[1] * 9, c2 + scol[2] * 9
        if z > .012 and hc > 0:
            t = hc / z
            top = (hc + 6 * cs) / z
            X0, Y0 = (x * t) / cs + drift + 256, (y * t) / cs + 40
            ix, iy = math.floor(X0), math.floor(Y0)
            sx, sy = (1 if x > 0 else -1), (1 if y > 0 else -1)
            dx, dy = abs(cs / x) if x != 0 else 1e18, abs(cs / y) if y != 0 else 1e18
            tx = t + ((ix + (sx > 0)) - X0) * cs / x if x != 0 else 1e18
            ty = t + ((iy + (sy > 0)) - Y0) * cs / y if y != 0 else 1e18
            side = 2
            hit = False
            for _ in range(60):
                k = K[ix % m, iy % m]
                zz = (z * t - hc) / cs
                if k > zz + 1e-6:
                    hit = True
                    break
                if tx < ty:
                    t = tx
                    tx += dx
                    ix += sx
                    side = 0
                else:
                    t = ty
                    ty += dy
                    iy += sy
                    side = 1
                if t > top:
                    break
            if hit:
                if side == 2:
                    l = .10 + .05 * k
                    fu, fv = x * t / cs + drift, y * t / cs
                    fu -= math.floor(fu)
                    fv -= math.floor(fv)
                else:
                    nrm = -sx * sd[0] if side == 0 else -sy * sd[1]
                    l = .34 + .62 * max(0.0, nrm) + .10 * zz
                    # light that comes through the thin edges near the sun
                    l += .55 * math.exp(-ang * 2.2)
                    fu = (y * t / cs) if side == 0 else (x * t / cs + drift)
                    fu -= math.floor(fu)
                    fv = zz - math.floor(zz)
                if min(fu, 1 - fu, fv, 1 - fv) < .045:
                    l *= .90
                l = min(1.15, l)
                f = math.exp(-t / 1500.0) * min(1.0, (z - .012) / .03)
                r0, r1, r2 = shade[0] + (lit[0] - shade[0]) * l, shade[1] + (lit[1] - shade[1]) * l, shade[2] + (lit[2] - shade[2]) * l
                c0, c1, c2 = c0 + (r0 - c0) * f, c1 + (r1 - c1) * f, c2 + (r2 - c2) * f
        out[i, 0], out[i, 1], out[i, 2] = c0, c1, c2
    return out


_K = {}


def sky(kind, D, drift=0.0, disc=.99985):
    s = SKY[kind]
    if kind not in _K:
        _K[kind] = cloud_field(kind)
    c = s["cloud"]
    f = lambda v: np.array(v, np.float64)
    sh = D.shape
    return _sky(np.ascontiguousarray(D, np.float64).reshape(-1, 3), f(s["zen"]), f(s["hor"]), f(s["sun"]), f(s["dir"]), f(s["glow"]), _K[kind], float(c[1]) if c[0] > -5 else -1.0, float(c[2]), f(c[3]), f(c[4]),
                float(s["stars"]), float(s["moon"]), float(drift), float(disc) if kind not in ("void",) else 0.0, .34 if kind == "red" else .55).reshape(sh)


def equirect(kind, h=384):
    """picture for the light of the world; Blender: u = .5 at -y ... use the same convention as its environment texture"""
    v, u = np.meshgrid((np.arange(h) + .5) / h, (np.arange(2 * h) + .5) / (2 * h), indexing="ij")
    el, az = (.5 - v) * np.pi, (u - .5) * 2 * np.pi       # u = .5 is +x in Blender, u grows clockwise (towards -y)
    D = np.stack([np.cos(el) * np.cos(-az), np.cos(el) * np.sin(-az), np.sin(el)], -1)
    im = sky(kind, D, disc=2.0)
    if kind != "void":
        g = np.asarray(SKY[kind]["hor"]) * .35 * GROUND.get(kind, np.ones(3))
        im = np.where(D[..., 2:3] < 0, g * (1 - .5 * np.clip(-D[..., 2:3], 0, 1)), im)
    return im


GROUND = dict(meadow=A(.55, .75, .35), canyon=A(1, .75, .5), snow=A(1.4, 1.4, 1.4), moon=A(.5, .8, .9), blossom=A(1, .8, .75), red=A(.25, .2, .2))


# ---- cubes of the ground -----------------------------------------------------------------------------------------------------
def terrain(Hh, col, side, x0, y0, s, seed=0, zlow=None):
    """Hh = height in blocks of size s (integers), col/side = colour (nx, ny, 3) of the top and a function(z) for the walls"""
    r = np.random.default_rng(seed)
    nx, ny = Hh.shape
    V, T = [], []
    I, J = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    f = lambda k: np.array(X.FACES[k][1], float)
    base = np.stack([I, J, Hh - 1], -1).reshape(-1, 1, 3).astype(float)
    V.append((base + f(4)[None]).reshape(-1, 3))
    T.append(col.reshape(-1, 3) * r.uniform(.90, 1.10, (nx * ny, 1)))
    P = np.pad(Hh, 1, mode="edge")
    for k, (dx, dy) in ((0, (1, 0)), (1, (-1, 0)), (3, (0, -1))):                 # the back is never seen
        nb = P[1 + dx:nx + 1 + dx, 1 + dy:ny + 1 + dy]
        d = Hh - nb
        for lev in range(int(min(d.max(), 40))):
            i, j = np.nonzero(d > lev)
            z = Hh[i, j] - 1 - lev
            V.append((np.stack([i, j, z], -1)[:, None].astype(float) + f(k)[None]).reshape(-1, 3))
            T.append(side(z, lev, col[i, j], i, j) * r.uniform(.84, 1.12, (len(i), 1)))
    V = np.concatenate(V) * s + [x0, y0, 0]
    T = np.concatenate(T)
    return V, np.clip(T, 0, 1), r.random(len(T)), None, "land"


def tree(kind, seed):
    r = np.random.default_rng(seed)
    if kind == "pine":
        n, h = 17, 34
        g = np.zeros((n, n, h), np.int8)
        a = np.arange(n) - n // 2
        x, y = np.meshgrid(a, a, indexing="ij")
        q = np.hypot(x, y)
        g[8, 8, :h - 3] = 2
        for z in range(5, h):
            rad = (h - z) / h * 8.2 * (.62 + .38 * ((h - z) % 5) / 4) + .3
            g[(q <= rad + r.uniform(-.7, .5, q.shape)) & (g[..., z] == 0), z] = 1 if (h - z) % 5 else 3
        return g, .34
    n, h = 26, 26
    g = np.zeros((n, n, h), np.int8)
    a = np.arange(n) - n / 2 + .5
    x, y, z = np.meshgrid(a, a, np.arange(h) + .5, indexing="ij")
    th = 12 if kind == "round" else 10
    for k in range(th + 4):
        w = 1.7 if k < 2 else 1.1
        ox = 1.6 * math.sin(k * .22 + seed)
        g[(np.abs(x[..., 0] - ox) < w) & (np.abs(y[..., 0]) < w), k] = 2
    for k in range(9 if kind == "round" else 13):
        ph = r.uniform(0, 6.28)
        rr = r.uniform(0, 5.5) if kind == "round" else r.uniform(2, 8.5)
        c = (rr * math.cos(ph), rr * math.sin(ph), th + (r.uniform(2, 9) if kind == "round" else r.uniform(1, 6)))
        ra = r.uniform(3.4, 5.2)
        d = np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + ((z - c[2]) * (1.25 if kind == "round" else 1.6)) ** 2)
        g[(d < ra + r.uniform(-.9, .6, d.shape)) & (g == 0)] = 1
    g[(g == 1) & (r.random(g.shape) < .10)] = 0
    m = (g == 1) & (r.random(g.shape) < .22)
    g[m] = 3
    return g, .36


def tree_mesh(kind, seed, leaf, leaf2, trunk, snow=None):
    g, s = tree(kind, seed)
    V, M, Q = X.surface(g, seed, bottom=True)
    V = (V - [g.shape[0] / 2, g.shape[1] / 2, 0]) * s
    r = np.random.default_rng(seed)
    pal = np.array([(0, 0, 0), leaf, trunk, leaf2], float)
    T = pal[M] * r.uniform(.78, 1.22, (len(M), 1))
    zf = V.reshape(-1, 4, 3).mean(1)[:, 2]
    T *= (.72 + .45 * zf / zf.max())[:, None]
    if snow is not None:
        up = np.ptp(V.reshape(-1, 4, 3)[..., 2], axis=1) < 1e-6
        T[up & (M != 2) & (r.random(len(M)) < .85)] = snow
    return V, np.clip(T, 0, 1), Q, None, "leaf"


def tuft(seed, col, tip=None, n=9, hmax=.95):
    """grass out of thin upright bars, bent in steps; tip = colour of a small cube on top (a flower)"""
    r = np.random.default_rng(seed)
    V, T = [], []
    f = np.array([X.FACES[i][1] for i in range(5)], float)
    for _ in range(n):
        x, y = r.uniform(-.42, .42, 2)
        w, h = r.uniform(.05, .09), r.uniform(.35, 1) * hmax
        lx, ly = r.uniform(-.09, .09, 2)
        c = np.asarray(col) * r.uniform(.7, 1.25)
        for k in range(3):
            lo, hi = A(x + lx * k, y + ly * k, h * k / 3), A(x + lx * k + w, y + ly * k + w, h * (k + 1) / 3)
            V.append((lo + f * (hi - lo)).reshape(-1, 3))
            T += [c * (.55 + .3 * k)] * 5
        if tip is not None and r.random() < .5:
            q = .16
            lo = A(x + lx * 2 - q / 2, y + ly * 2 - q / 2, h)
            V.append((lo + f * q).reshape(-1, 3))
            T += [np.asarray(tip) * r.uniform(.85, 1.1)] * 5
    T = np.clip(np.array(T), 0, 1)
    return np.concatenate(V), T, r.random(len(T)), None, "blade"


def spread(r, H1, x0, y0, n, ok, yr=None, xr=None):
    """random places on the ground"""
    nx, ny = H1.shape
    i = r.integers(0, nx, n * 3)
    j = (ny * r.random(n * 3) ** 1.0).astype(int)
    m = ok[i, j]
    if yr:
        m &= (j + y0 >= yr[0]) & (j + y0 < yr[1])
    if xr:
        m &= np.abs(i + x0) < xr
    i, j = i[m][:n], j[m][:n]
    return np.c_[i + x0 + .5, j + y0 + .5, H1[i, j]]


def build(kind):
    d = dict(mesh=[], inst=[], water=None, lamps=[])
    if kind == "void":
        return d
    r = np.random.default_rng(len(kind) * 7)
    nx, ny, x0, y0 = 240, 200, -120, -30
    x, y = np.meshgrid(np.arange(nx) + x0 + .5, np.arange(ny) + y0 + .5, indexing="ij")
    fx0, fy0, fs = -640, 168, 4
    fnx, fny = 320, 190
    X2, Y2 = np.meshgrid(np.arange(fnx) * fs + fx0 + fs / 2, np.arange(fny) * fs + fy0 + fs / 2, indexing="ij")
    n1, n2 = noise((nx, ny), 34, 3), noise((nx, ny), 9, 4, 3)
    f1 = noise((fnx, fny), 32, 5, 5, .52)
    ridge = 1 - np.abs(noise((fnx, fny), 30, 6, 5, .5)) * 1.25
    dist = np.clip((Y2 - fy0) / 420, 0, 1)
    grass = lambda c, v: np.clip(np.asarray(c) * (1 + .28 * v[..., None]), 0, 1)

    def walls(earth, stone, depth=3):
        def f(z, lev, top, i, j):
            c = np.where((np.arange(len(z)) * 0 + lev)[:, None] < 1, top * .82, np.where((lev < depth), np.asarray(earth), np.asarray(stone)))
            return c * (1 + .12 * np.sin(z * 1.9 + .3 * i))[:, None]
        return f

    if kind == "meadow":
        rv = 9 + 16 * np.sin(y * .035 + .6) + .10 * y           # a river through the valley
        w = np.abs(x - rv) / (4.5 + .03 * np.maximum(y, 0))
        hh = GZ + np.round(1.4 + n1 * 1.6 + n2 * .5 + np.clip((np.abs(x) - 26) / 9, 0, 12) ** 1.12 * (1 + .25 * n1) + np.clip((y - 90) / 22, 0, 4) * (.3 + .4 * np.clip(n1 + .4, 0, 2)))
        hh = np.where(w < 1, GZ - 2, np.where(w < 1.5, np.minimum(hh, GZ + 1), hh))
        col = grass((.165, .30, .050), n2)
        col = np.where((w < 1.45)[..., None], (.52, .44, .28), col)
        d["mesh"].append(terrain(hh, col, walls((.23, .13, .065), (.30, .29, .28)), x0, y0, 1.0, 1))
        far = np.round(f1 * 1.6 + 1 + (.12 + dist) * 12 * np.clip(ridge, 0, 1) ** 2 * (1 + .3 * f1)) - 2.0
        hz = far * fs
        fc = np.where((hz > 26)[..., None], (.85, .88, .93), np.where((hz > 12)[..., None], (.34, .35, .38), (.12, .24, .06)))
        d["mesh"].append(terrain(far, fc, lambda z, lev, top, i, j: np.where((top[:, :1] > .7), top * .9, np.where((z * fs > 12)[:, None], (.30, .31, .34), (.14, .20, .07))), fx0, fy0, fs, 2))
        d["water"] = (GZ + .35, (.012, .10, .11))
        ok = (w > 1.6)
        tr = [((.12, .27, .04), (.20, .36, .06)), ((.09, .22, .05), (.15, .30, .06)), ((.20, .30, .04), (.28, .38, .06))]
        for k, (a, b) in enumerate(tr):
            p = np.r_[spread(r, hh, x0, y0, 170, ok & (np.abs(x - 2) > 15 + 9 * np.sin(y * .1) + .10 * y) & (y > 8)), spread(r, hh, x0, y0, 14, ok & (np.abs(x) > 12) & (y > 24) & (y < 90))]
            d["inst"].append((*tree_mesh("round", k + 1, a, b, (.16, .10, .055)), p, r.uniform(.75, 1.35, len(p)), r.integers(0, 4, len(p)) * np.pi / 2))
        for k in range(3):
            p = spread(r, hh, x0, y0, 5200, ok, (-28, 62), 60)
            d["inst"].append((*tuft(k, (.19, .36, .05)), p + r.uniform(-.4, .4, p.shape) * [1, 1, 0], r.uniform(.6, 1.2, len(p)), r.uniform(0, 6, len(p))))
        for k, c in enumerate(((.95, .92, .85), (.95, .62, .05), (.80, .10, .10), (.35, .30, .85))):
            q = noise((nx, ny), 7, 20 + k, 2)
            p = spread(r, hh, x0, y0, 900, ok & (q > .7), (-28, 60), 50)
            d["inst"].append((*tuft(10 + k, (.17, .32, .05), c, 8, .8), p, r.uniform(.8, 1.2, len(p)), r.uniform(0, 6, len(p))))

    elif kind == "canyon":
        c1 = 15 + 5 * np.sin(y * .05) + .10 * y + 4 * n2
        t = np.clip((np.abs(x + 3 * np.sin(y * .07)) - c1) / 5.5, 0, 9)
        steps = np.floor(t) * 7 + np.clip((t % 1) * 5 - 4, 0, 1) * 7
        hh = GZ + np.round(np.minimum(steps, 34 + 6 * n1) + .7 * n2 + np.clip((y - 120) / 10, 0, 1) * 0)
        band = lambda z: np.array([(.50, .17, .06), (.62, .25, .09), (.44, .13, .055), (.70, .36, .16), (.55, .20, .075), (.36, .11, .06)])[(np.floor(z / 2).astype(int) % 6)]
        col = band(hh) * 1.08
        col = np.where((hh < GZ + 2.5)[..., None], (.62, .36, .17), col)
        riv = np.abs(x - 6 * np.sin(y * .045) - 2) < 3.4 + .8 * n2
        hh = np.where(riv, GZ - 2, hh)
        d["mesh"].append(terrain(hh, col, lambda z, lev, top, i, j: band(z), x0, y0, 1.0, 1))
        mesa = (noise((fnx, fny), 20, 9, 3) > .30) & (np.abs(X2) > 34 + .04 * Y2)
        far = np.round(np.where(mesa, 9 + 2 * np.clip(f1, -1, 2) + dist * 7, -1.5 + .4 * f1))
        d["mesh"].append(terrain(far, band(far * 3) * 1.05, lambda z, lev, top, i, j: band(z * 3), fx0, fy0, fs, 2))
        d["water"] = (GZ - .4, (.02, .10, .09))
        ok = ~riv & (hh < GZ + 9)
        for k in range(2):
            p = spread(r, hh, x0, y0, 900, ok, (-28, 70), 40)
            d["inst"].append((*tuft(k + 30, (.34, .30, .10)), p, r.uniform(.5, 1.1, len(p)), r.uniform(0, 6, len(p))))
        p = spread(r, hh, x0, y0, 60, ok & (np.abs(x) > 9))
        d["inst"].append((*tree_mesh("round", 5, (.24, .27, .07), (.32, .32, .08), (.20, .12, .06)), p, r.uniform(.4, .8, len(p)), r.integers(0, 4, len(p)) * np.pi / 2))

    elif kind == "snow":
        hh = GZ + np.round(1 + n1 * 2.2 + n2 * .5 + np.clip((np.abs(x + 4) - 20) / 7, 0, 14) ** 1.25 * (1 + .3 * n1))
        lake = ((x - 2) / 15) ** 2 + ((y - 34) / 24) ** 2 < 1 + .2 * n2
        hh = np.where(lake, GZ - 1, hh)
        col = np.clip(np.array((.80, .84, .92)) * (1 + .05 * n2[..., None]), 0, .93)
        steep = np.hypot(*np.gradient(nd.gaussian_filter(hh, 1))) > 2.1
        col = np.where(steep[..., None], (.22, .23, .27), col)
        d["mesh"].append(terrain(hh, col, lambda z, lev, top, i, j: np.where((np.arange(len(z)) * 0 + lev)[:, None] < 1, top * .95, (.20, .21, .25)), x0, y0, 1.0, 1))
        far = np.round(-1 + f1 * 2 + (.22 + dist) * 15 * np.clip(ridge, 0, 1) ** 1.7 * (1 + .3 * f1))
        g = np.hypot(*np.gradient(far))
        fc = np.where((g > 2.6)[..., None], (.26, .28, .34), (.82, .86, .94))
        d["mesh"].append(terrain(far, fc, lambda z, lev, top, i, j: np.where(((lev + i * 3 + j) % 5 < 3)[:, None], (.24, .26, .32), (.74, .78, .87)), fx0, fy0, fs, 2))
        d["water"] = (GZ + .3, (.015, .07, .10))
        ok = ~lake
        for k in range(3):
            p = np.r_[spread(r, hh, x0, y0, 330, ok & (np.abs(x + 2) > 17 + .06 * y) & (y > 4)), spread(r, hh, x0, y0, 10, ok & (np.abs(x) > 13) & (y > 16) & (y < 70))]
            d["inst"].append((*tree_mesh("pine", k + 1, (.035, .085, .065), (.05, .11, .075), (.12, .08, .055), (.80, .85, .93)), p, r.uniform(.8, 1.7, len(p)), r.integers(0, 4, len(p)) * np.pi / 2))

    elif kind == "moon":
        isl = [(-24, 44, 13), (26, 62, 16), (-46, 96, 20), (52, 120, 22), (-13, 20, 4.5), (17, 24, 4.0), (-34, 14, 7), (36, 22, 8), (-20, -8, 5), (22, -6, 5.5)]
        e = np.zeros_like(x)
        for a, b, c in isl:
            e = np.maximum(e, 1 - np.hypot(x - a, y - b) / (c * (1 + .18 * n2)))
        hh = np.where(e > 0, GZ + 1 + np.round(e * 7 + .5 * n1 * e), GZ - 3)
        col = np.where((hh < GZ + 2)[..., None], (.30, .27, .20), grass((.05, .12, .06), n2))
        d["mesh"].append(terrain(hh, col, walls((.12, .09, .065), (.14, .15, .17)), x0, y0, 1.0, 1))
        far = np.round(np.where(np.abs(X2) > 90 + .25 * Y2, 9 * np.clip(ridge, 0, 1) ** 2 * (1 + dist), -4))
        d["mesh"].append(terrain(far, np.broadcast_to(A(.04, .07, .08), (fnx, fny, 3)).copy(), lambda z, lev, top, i, j: np.broadcast_to(A(.05, .06, .075), (len(z), 3)).copy(), fx0, fy0, fs, 2))
        d["water"] = (GZ + .4, (.004, .022, .034))
        for k in range(3):
            p = spread(r, hh, x0, y0, 34, e > .22)
            d["inst"].append((*tree_mesh("pine" if k == 0 else "round", k + 4, (.03, .085, .055), (.045, .12, .07), (.10, .07, .05)), p, r.uniform(.6, 1.15, len(p)), r.integers(0, 4, len(p)) * np.pi / 2))
            p = spread(r, hh, x0, y0, 1100, e > .12)
            d["inst"].append((*tuft(k + 40, (.05, .16, .07)), p, r.uniform(.6, 1.2, len(p)), r.uniform(0, 6, len(p))))
        for a, b in ((-12.5, 18), (16.5, 21.5), (-20, 36), (24, 50), (-31, 12), (33, 18), (-41, 84), (44, 104), (-17, -6), (20, -5), (30, 56), (-27, 40)):
            i, j = int(a - x0), int(b - y0)
            if e[i, j] > 0:
                d["lamps"].append(((a, b, hh[i, j]), 2.6))

    elif kind == "blossom":
        hh = GZ + np.round(1 + n1 * 1.7 + n2 * .45 + np.clip((np.abs(x) - 22) / 8, 0, 9) ** 1.2)
        path = np.abs(x - 5 * np.sin(y * .06)) < 3.2 + .7 * n2
        hh = np.where(path, np.minimum(hh, GZ + 1), hh)
        col = grass((.17, .27, .07), n2)
        pet = noise((nx, ny), 8, 31, 3)
        col = np.where((pet > .15)[..., None], (.78, .42, .48), col)
        col = np.where(path[..., None], (.56, .47, .38), col)
        d["mesh"].append(terrain(hh, col, walls((.25, .15, .09), (.34, .32, .31)), x0, y0, 1.0, 1))
        far = np.round(-1 + f1 * 2 + dist * 20 * np.clip(ridge, 0, 1) ** 2)
        d["mesh"].append(terrain(far, np.broadcast_to(A(.45, .38, .42), (fnx, fny, 3)).copy(), lambda z, lev, top, i, j: np.broadcast_to(A(.38, .34, .40), (len(z), 3)).copy(), fx0, fy0, fs, 2))
        tr = [((.86, .40, .50), (.95, .62, .68)), ((.80, .30, .42), (.92, .52, .60)), ((.93, .66, .70), (.97, .80, .80))]
        for k, (a, b) in enumerate(tr):
            p = np.r_[spread(r, hh, x0, y0, 200, ~path & (np.abs(x) > 11 + .05 * y) & (y > 6)), spread(r, hh, x0, y0, 9, ~path & (np.abs(x) > 9) & (np.abs(x) < 22) & (y > 10) & (y < 40))]
            d["inst"].append((*tree_mesh("wide", k + 2, a, b, (.13, .075, .06)), p, r.uniform(.95, 1.6, len(p)), r.integers(0, 4, len(p)) * np.pi / 2))
        for k in range(3):
            p = spread(r, hh, x0, y0, 2600, ~path, (-28, 50), 50)
            d["inst"].append((*tuft(k + 50, (.20, .33, .07) if k else (.70, .38, .45)), p, r.uniform(.5, 1.0, len(p)), r.uniform(0, 6, len(p))))
        for a, b in ((-6, 14), (8, 20), (-5, 32), (7, 44), (-9, 58), (-8, -4), (9, 0)):
            d["lamps"].append(((a, b, hh[int(a - x0), int(b - y0)]), 3.0))

    elif kind == "red":
        hh = GZ + np.round(1 + n1 * 2.0 + n2 * .8 + np.clip((np.abs(x) - 24) / 7, 0, 9) ** 1.25 * (1 + .4 * n1))
        lava = np.abs(x + 4 - 9 * np.sin(y * .05)) < 2.6 + .9 * n2
        hh = np.where(lava, GZ - 1, hh)
        col = np.clip(np.array((.045, .030, .030)) * (1 + .5 * n2[..., None]), .008, 1)
        d["mesh"].append(terrain(hh, col, lambda z, lev, top, i, j: np.broadcast_to(A(.05, .032, .03), (len(z), 3)).copy(), x0, y0, 1.0, 1))
        far = np.round(-2 + f1 * 1.5 + dist * 16 * np.clip(ridge, 0, 1) ** 2.2)
        d["mesh"].append(terrain(far, np.broadcast_to(A(.03, .016, .016), (fnx, fny, 3)).copy(), lambda z, lev, top, i, j: np.broadcast_to(A(.03, .016, .016), (len(z), 3)).copy(), fx0, fy0, fs, 2))
        d["water"] = (GZ + .2, (.05, .006, .003))
        for k in range(2):
            p = spread(r, hh, x0, y0, 130, ~lava & (np.abs(x) > 14) & (y > 6))
            d["inst"].append((*tree_mesh("wide", k + 9, (.05, .02, .018), (.09, .03, .02), (.03, .02, .02)), p, r.uniform(.6, 1.3, len(p)), r.integers(0, 4, len(p)) * np.pi / 2))
            p = spread(r, hh, x0, y0, 2600, ~lava, (-28, 50), 50)
            d["inst"].append((*tuft(k + 60, (.07, .035, .03)), p, r.uniform(.5, 1.1, len(p)), r.uniform(0, 6, len(p))))
    return d


if __name__ == "__main__":
    import sys

    import cv2
    out = []
    for k in SKY:
        f = 1500 / 3
        xx, yy = np.meshgrid(np.arange(360) - 180, np.arange(300) - 260)
        D = np.stack([xx, np.full(xx.shape, f), -yy], -1)
        D = D / np.linalg.norm(D, axis=-1, keepdims=True)
        im = sky(k, D)
        im = 1 - np.exp(-1.4 * im)
        out.append((np.clip(im, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1])
    cv2.imwrite(sys.argv[1], np.hstack(out))
