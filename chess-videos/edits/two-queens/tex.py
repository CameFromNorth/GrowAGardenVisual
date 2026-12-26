"""Pictures that both worlds share (3D shots and board film): polished stone, water on it, the city behind the rain.   python tex.py"""
import math

import cv2
import numpy as np

import plan as P

T = P.BUILD / "tex"
PPS = 448                                               # px a square
M = .5                                                  # rim of the slab, in squares
N = int((8 + 2 * M) * PPS)
cv2.setNumThreads(1)


def fbm(h, w, seed, cell, octs=6, gain=.55):
    """tileless value noise; cell = size of the coarsest blob in px"""
    r = np.random.default_rng(seed)
    a, k = np.zeros((h, w), np.float32), 1.0
    for o in range(octs):
        c = cell / 2 ** o
        if c < 1.5:
            break
        g = r.normal(0, 1, (int(h / c) + 3, int(w / c) + 3)).astype(np.float32)
        x = (np.arange(w, dtype=np.float32) + .5) / c + r.uniform(0, 1)
        y = (np.arange(h, dtype=np.float32) + .5) / c + r.uniform(0, 1)
        a += k * cv2.remap(g, np.broadcast_to(x[None], (h, w)).copy(), np.broadcast_to(y[:, None], (h, w)).copy(), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        k *= gain
    return (a - a.mean()) / a.std()


def warp(a, dx, dy):
    h, w = a.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    return cv2.remap(a, x + dx, y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def veins(n, seed, cell, width, wob, stretch=2.6):
    """thin lines where a noise passes zero: drawn out along one direction like in real marble, thickness and strength vary"""
    f = fbm(n, n, seed, cell, 3, .42)
    y, x = np.mgrid[:n, :n].astype(np.float32)
    f = cv2.remap(f, (x + wob * fbm(n, n, seed + 1, cell * .9, 3, .45)) / stretch, y + wob * fbm(n, n, seed + 2, cell * .9, 3, .45), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    g = np.hypot(cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3) / 8)
    d = np.abs(f) / np.maximum(g, 4e-4)                 # distance in px
    s = np.clip(.30 + .75 * fbm(n, n, seed + 3, cell * .8, 4), 0, 1.3)
    e = np.exp(-(d / (width * (.25 + s))) ** 1.25) * np.clip(s, 0, 1)
    M = cv2.getRotationMatrix2D((n / 2, n / 2), 33, 1.45)
    return cv2.warpAffine(e, M, (n, n), flags=cv2.INTER_LINEAR)


def stone(kind, n, seed):
    """linear rgb, one big slab from which every square is cut"""
    c1, c2 = fbm(n, n, seed, 420, 6), fbm(n, n, seed + 5, 90, 5)
    v = np.maximum(veins(n, seed + 10, 620, 3.4, 90), .50 * veins(n, seed + 20, 330, 1.5, 50))
    if kind == "black":
        a = np.array((.0400, .0275, .0520), np.float32) * np.clip(1 + .34 * c1 + .16 * c2, .45, 2.4)[..., None]          # deep plum, so that lacquer stands out
        a = a + np.array((.46, .34, .40), np.float32) * (v ** 1.2)[..., None] * .62
    else:
        a = np.array((.205, .0090, .0270), np.float32) * np.clip(1 + .34 * c1 + .16 * c2, .30, 2.2)[..., None]
        a = a + np.array((.040, .006, .008), np.float32) * np.clip(c1 - .7, 0, 2)[..., None]
        a = a * (1 - .60 * np.clip(veins(n, seed + 40, 420, 7, 60), 0, 1))[..., None]
        a = a + np.array((.50, .17, .175), np.float32) * (v ** 1.2)[..., None] * .46
    return a


def coords():
    y, x = np.mgrid[:N, :N].astype(np.float32)
    return (x + .5) / PPS - M, 8 + M - (y + .5) / PPS     # row 0 is the far edge (rank 8)


def board():
    X, Y = coords()
    big = N + 700
    bl, wi = stone("black", big, 11), stone("wine", big, 71)
    a = np.zeros((N, N, 3), np.float32)
    rng = np.random.default_rng(4)
    a[:] = np.rot90(bl)[200:200 + N, 200:200 + N] * .45  # the rim stays darker
    for f in range(8):
        for r in range(8):
            s = wi if (f + r) % 2 else bl               # a1 is black
            x0, y0 = int((f + M) * PPS), int((7 - r + M) * PPS)
            i, j = rng.integers(0, big - PPS, 2)
            q = np.rot90(s[i:i + PPS, j:j + PPS], rng.integers(4))
            a[y0:y0 + PPS, x0:x0 + PPS] = q * rng.uniform(.88, 1.14)
    inside = (X > 0) & (X < 8) & (Y > 0) & (Y < 8)
    fx, fy = np.abs(X - np.round(X)), np.abs(Y - np.round(Y))
    e = np.where(inside, np.minimum(fx, fy), 9)
    seam = np.exp(-(e / .007) ** 2)
    a *= (1 - .85 * np.exp(-(e / .016) ** 2))[..., None]
    a += np.array((.36, .17, .125), np.float32) * (seam * .55)[..., None]                       # a hair of rose gold between the stones
    d = np.maximum(np.abs(X - 4), np.abs(Y - 4)) - 4
    for at, w, k in ((.0, .020, 1.0), (.085, .008, .6)):
        l = np.exp(-(np.abs(d - at) / w) ** 4)[..., None] * k
        a = a * (1 - l) + np.array((.62, .30, .215), np.float32) * l
    metal = np.clip(np.exp(-(np.abs(d) / .020) ** 4) + .6 * np.exp(-(np.abs(d - .085) / .008) ** 4) + .5 * seam, 0, 1)
    np.save(T / "albedo.npy", a.astype(np.float16))
    np.save(T / "metal.npy", metal.astype(np.float16))
    s = np.where(a <= .0031308, a * 12.92, 1.055 * np.clip(a, 1e-9, None) ** (1 / 2.4) - .055)
    cv2.imwrite(str(T / "albedo.png"), (np.clip(s, 0, 1) * 65535).astype(np.uint16)[..., ::-1])
    cv2.imwrite(str(T / "metal.png"), (np.clip(metal, 0, 1) * 255).astype(np.uint8))
    return a


def water():
    """height of the water in squares: a film that breaks into islands, and beads"""
    n = N // 2
    p = PPS / 2
    f = fbm(n, n, 201, 260, 5, .5) + .35 * fbm(n, n, 207, 60, 3)
    film = np.clip(f * 1.4 + .3, 0, 1)                    # 1 = under water
    film = film * film * (3 - 2 * film)
    h = film * .010
    rng = np.random.default_rng(9)
    bead = np.zeros((n, n), np.float32)
    for r0, r1, cnt in ((.030, .052, 330), (.014, .030, 2600), (.006, .014, 9000)):
        for _ in range(cnt):
            r = rng.uniform(r0, r1) * p
            x, y = rng.uniform(0, n, 2)
            if film[min(n - 1, int(y)), min(n - 1, int(x))] > .35:
                continue
            q = int(r + 2)
            x0, y0 = int(x), int(y)
            if x0 < q or y0 < q or x0 > n - q - 1 or y0 > n - q - 1:
                continue
            yy, xx = np.mgrid[-q:q + 1, -q:q + 1]
            e = ((xx - (x - x0)) ** 2 + ((yy - (y - y0)) * rng.uniform(.9, 1.15)) ** 2) / r ** 2
            c = np.sqrt(np.clip(1 - e, 0, 1)) * r / p * .42
            s = bead[y0 - q:y0 + q + 1, x0 - q:x0 + q + 1]
            np.maximum(s, c, out=s)
    h = np.maximum(h, bead) + .0004 * fbm(n, n, 220, 34, 3) * film
    np.save(T / "water.npy", h.astype(np.float32))
    np.save(T / "film.npy", film.astype(np.float16))
    cv2.imwrite(str(T / "water.png"), np.clip(h / .03 * 65535, 0, 65535).astype(np.uint16))


def disc(im, x, y, r, col, soft=.09, rim=.35):
    """bokeh: a slightly brighter edge, a little uneven inside"""
    q = int(r * 1.15 + 2)
    x0, y0 = int(round(x)), int(round(y))
    a, b, c, d = max(0, x0 - q), max(0, y0 - q), min(im.shape[1], x0 + q + 1), min(im.shape[0], y0 + q + 1)
    if c <= a or d <= b:
        return
    yy, xx = np.mgrid[b:d, a:c].astype(np.float32)
    e = np.hypot(xx - x, yy - y) / r
    v = np.clip((1 - e) / soft + .5, 0, 1) * (1 - rim + rim * np.clip(e, 0, 1) ** 5)
    im[b:d, a:c] += v[..., None] * np.asarray(col, np.float32)


ROSE, VIOLET, MAG, WARM, ICE = (1.0, .16, .30), (.42, .14, 1.0), (1.0, .10, .62), (1.0, .56, .34), (.66, .60, 1.0)


def city(w, h, hor, scale, seed, lum=1.0, blur=1.0):
    """linear rgb: night sky, soft towers, lamps far out of focus; the lower part is left dark. hor = row of the horizon"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:h, :w].astype(np.float32)
    u = np.clip((hor - y) / (hor + 1e-6), -1, 1)
    im = np.zeros((h, w, 3), np.float32)
    im += np.array((.0065, .0040, .0150), np.float32) + np.array((.120, .020, .080), np.float32) * np.exp(-np.abs(u) * 7.5)[..., None] + np.array((.024, .008, .050), np.float32) * np.exp(-np.abs(u) * 2.6)[..., None]
    im *= np.clip(1 + .30 * fbm(h, w, seed + 1, 420 * scale, 4), .3, 2)[..., None]
    for lay, (dk, bl) in enumerate(((.34, 26), (.55, 12))):                 # towers in the haze, two rows
        m = np.zeros((h, w), np.float32)
        cx = -60.0 * rng.random()
        while cx < w:
            bw = rng.uniform(70, 210) * scale
            bh = (rng.uniform(.10, .30) + (.42 - .15 * lay) * rng.random() ** 3) * hor
            m[int(hor - bh):hor, max(0, int(cx)):max(0, int(cx + bw))] = 1
            if rng.random() < .3:
                q = cx + bw * .5
                m[int(hor - bh * 1.22):hor, max(0, int(q - 9 * scale)):max(0, int(q + 9 * scale))] = 1
            cx += bw * rng.uniform(.75, 1.5)
        m = cv2.GaussianBlur(m, (0, 0), bl * scale)
        im *= (1 - dk * m * np.clip(.35 + u * 4, 0, 1))[..., None]
    win = np.zeros_like(im)                              # windows: small, dim, in loose groups
    for _ in range(int(w / scale / 26)):
        gx, gy, col = rng.uniform(0, w), hor - rng.uniform(.03, .42) * hor, np.array([ROSE, VIOLET, MAG, WARM, ICE][rng.choice(5, p=[.22, .34, .16, .16, .12])])
        for _ in range(rng.integers(3, 11)):
            disc(win, gx + rng.normal(0, 34) * scale, gy + rng.normal(0, 52) * scale, rng.uniform(9, 15) * scale * blur, col * rng.uniform(.012, .085) * lum, .16, .2)
    im += win * (y < hor)[..., None]
    for _ in range(int(w / scale / 15)):                 # signs and street lamps: a few very bright, most dim
        col = np.array([ROSE, VIOLET, MAG, WARM, ICE][rng.choice(5, p=[.30, .28, .20, .15, .07])])
        r = rng.uniform(15, 44) * scale * blur
        yy = hor - abs(rng.normal(0, .10)) * hor + rng.uniform(-4, 8) * scale
        disc(im, rng.uniform(0, w), yy, r, col * (.05 + 1.05 * rng.random() ** 3.2) * lum * (24 * scale / r) ** .6)
    for _ in range(int(w / scale / 105)):                # a few large ones, close
        col = np.array([ROSE, VIOLET, MAG][rng.integers(3)])
        disc(im, rng.uniform(0, w), hor - rng.uniform(-.02, .62) * hor, rng.uniform(48, 92) * scale * blur, col * rng.uniform(.03, .10) * lum, .07, .5)
    return im


def street(im, hor, seed, strength=.8):
    """wet asphalt: the lights once more, upside down, drawn long, broken up by flat ripples, lost in mist"""
    h, w = im.shape[:2]
    g = h - hor
    src = im[max(0, hor - int(g / 1.9)):hor][::-1]
    src = cv2.resize(src, (w, g), interpolation=cv2.INTER_LINEAR)
    lng = cv2.filter2D(src, -1, np.ones((151, 1), np.float32) / 151)
    lng = .6 * lng + .4 * cv2.filter2D(lng, -1, np.ones((301, 1), np.float32) / 301)
    v = np.linspace(0, 1, g, dtype=np.float32)
    y, x = np.mgrid[:g, :w].astype(np.float32)
    wave = lambda hy, wx, sd: cv2.resize(fbm(max(8, int(g / hy)), max(8, int(w / wx)) + 8, seed + sd, 3.2, 2), (w, g), interpolation=cv2.INTER_CUBIC)
    n2, n3, n4 = wave(5, 90, 3), wave(26, 420, 4), wave(3.4, 46, 6)
    lng = cv2.remap(lng, x + (8 + 26 * v[:, None]) * n2 + (6 + 18 * v[:, None]) * n3, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    lng *= np.clip(.80 + .38 * n4, .12, 1.6)[..., None]
    lng = cv2.GaussianBlur(lng, (0, 0), 9.0, sigmaY=1.7)
    im[hor:] = lng * strength * (np.clip(v / .035, .35, 1) * (1.02 - .92 * v ** .55))[:, None, None] + np.array((.0055, .0035, .0095), np.float32)
    d = (np.arange(h) - hor).astype(np.float32)
    m = np.where(d < 0, np.exp(-(d / 34) ** 2), np.exp(-(d / 60) ** 2))[:, None, None]             # mist where the street begins
    return im * (1 - .55 * m) + m * np.array((.074, .020, .066), np.float32)


def backdrop():
    w, h, hor = 1500, 2400, 700                         # screen + 210 / 240 px on every side
    im = city(w, h, hor, 1.0, 31, 1.0)
    im = street(im, hor, 77, .85)
    im = cv2.GaussianBlur(im, (0, 0), 2.0)
    np.save(T / "backdrop.npy", im.astype(np.float16))
    dark = im.copy()
    cv2.imwrite(str(T / "backdrop.png"), show(dark))


def panorama():
    """360 degrees for the reflections and for the far picture in the 3D shots"""
    w, h = 4096, 2048
    im = city(w, h, h // 2, .95, 57, 1.0, blur=.85)
    im[h // 2:] = street(im, h // 2, 5, .5)[h // 2:]
    b = 200                                             # close the ring
    k = np.linspace(0, 1, b, dtype=np.float32)[None, :, None]
    im[:, :b] = im[:, :b] * k + im[:, -b:][:, ::-1] * (1 - k)
    cv2.imwrite(str(T / "panorama.hdr"), im[..., ::-1].astype(np.float32))
    cv2.imwrite(str(T / "panorama.png"), show(im))


def card():
    """what the wet stone mirrors from high above the far edge: long, soft strips of coloured light"""
    w, h = 1200, 1000
    rng = np.random.default_rng(12)
    im = np.zeros((h, w, 3), np.float32)
    y, x = np.mgrid[:h, :w].astype(np.float32)
    for _ in range(26):
        col = np.array([ROSE, VIOLET, MAG, WARM, ICE][rng.choice(5, p=[.28, .32, .20, .10, .10])], np.float32)
        cx, cy, sx, sy = rng.uniform(0, w), rng.uniform(100, h - 100), rng.uniform(9, 46), rng.uniform(120, 420)
        im += np.exp(-((x - cx) / sx) ** 2 - ((y - cy) / sy) ** 4)[..., None] * col * rng.uniform(.10, 1.0) * (20 / sx) ** .5
    im += np.array((.05, .018, .075), np.float32)
    im *= np.clip(np.minimum(np.minimum(x, w - x) / 160, np.minimum(y, h - y) / 160), 0, 1)[..., None]
    cv2.imwrite(str(T / "card.hdr"), cv2.GaussianBlur(im, (0, 0), 7)[..., ::-1])


def show(a, e=1.0):
    a = np.clip(a * e, 0, None)
    a = a / (1 + .25 * a) * 1.25
    return (np.clip(np.where(a <= .0031308, a * 12.92, 1.055 * np.clip(a, 1e-9, None) ** (1 / 2.4) - .055), 0, 1) * 255).astype(np.uint8)[..., ::-1]


if __name__ == "__main__":
    import sys
    T.mkdir(parents=True, exist_ok=True)
    for f in sys.argv[1:] or ("board", "water", "card", "backdrop", "panorama"):
        globals()[f]()
        print(f, flush=True)
