"""finish a rendered still: haze, light, fire, water, lines, words"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fx
import shots
from look import OUT, load

FONT = OUT / "fonts"
LAMPS = [((-9.5, 12.0, 9.5), (-.4, .5, 0), 1.0), ((9.5, 12.0, 9.5), (.4, .5, 0), .85), ((-11.6, -8.0, 9.5), (-.5, -.3, 0), .55), ((-11.8, 3.0, 9.5), (-.5, .1, 0), .5)]
WHITE, COLD = np.array([1, .965, .92]), np.array([.10, .30, 1.0])
BLUE = np.array([.03, .20, 1.0])


def sq(s):
    return np.array([ord(s[0]) - 97 - 3.5, int(s[1]) - 4.5])


def lamps(k, col=WHITE):
    return [(p, t, col * a * k) for p, t, a in LAMPS]


def beams(k, col=WHITE, n=9, seed=2):
    """narrow shafts from the balcony lights down to the pitch"""
    r = np.random.default_rng(seed)
    out = []
    for i in range(n):
        x = -7.5 + 15 * i / (n - 1)
        out.append(((x, 12.55 - .03 * abs(x) ** 2.0 * (abs(x) > 4), 4.0), (x * .45 + r.uniform(-1.2, 1.2), r.uniform(-4.5, 1.5), 0), col * k * r.uniform(.6, 1.3), math.cos(math.radians(r.uniform(2.6, 4.2)))))
    return out


def ground(rgb, W, light, zmax=.10):
    """add light on the grass itself: light = (h, w, 3) irradiance; keeps the structure of the turf"""
    m = np.clip((zmax - W[..., 2]) / .04, 0, 1)[..., None]
    l = rgb.mean(2, keepdims=True)
    base = cv2.GaussianBlur(l, (0, 0), rgb.shape[0] / 100)[..., None]
    tex = np.clip(l / np.maximum(base, 1e-4), .25, 3.0) ** 1.2
    return rgb + light * tex * m


def seg_dist(W, a, b):
    d = np.array(b) - a
    q = np.clip(((W[..., 0] - a[0]) * d[0] + (W[..., 1] - a[1]) * d[1]) / (d @ d), 0, 1)
    return np.hypot(W[..., 0] - a[0] - d[0] * q, W[..., 1] - a[1] - d[1] * q), q


def path3(pts, n=80):
    """smooth curve through points"""
    p = np.array(pts, float)
    q = np.vstack([p[:1] * 2 - p[1:2], p, p[-1:] * 2 - p[-2:-1]])
    out = []
    for i in range(len(p) - 1):
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        a, b, c, d = q[i:i + 4]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.vstack(out + [p[-1:]])


def line(img, Z, cam, P, px, col, soft=.05):
    fx.segments(img, Z, cam, P[:-1], P[1:], px, col, soft=soft, px=True, conserve=False)


def bracket(img, Z, cam, c, hw, h, col, px=1.0, frac=.24, z0=.02):
    """corner brackets of a 3-D box around a statue"""
    X = [c[0] - hw, c[0] + hw]
    Y = [c[1] - hw, c[1] + hw]
    S = [z0, h]
    A, B = [], []
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                p = np.array([X[i], Y[j], S[k]])
                for ax, full in ((0, 2 * hw), (1, 2 * hw), (2, h - z0)):
                    q = p.copy()
                    q[ax] += (1 if (i, j, k)[ax] == 0 else -1) * min(full * frac, .22)
                    A.append(p)
                    B.append(q)
    fx.segments(img, Z, cam, np.array(A), np.array(B), px, col, soft=.03, px=True, conserve=False)


def flame(img, Z, cam, curve, rad, col, core, n=160, seed=1, power=1.0, fade=1.2, turb=1.0, near=(.9, 1.9)):
    """a blue, flame-like trail: many thin strands that follow a curve and curl"""
    r = np.random.default_rng(seed)
    m = len(curve)
    t = np.linspace(0, 1, m)
    d = np.gradient(curve, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    s = np.cross(d, [0, 0, 1.0])
    s /= np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-6)
    u = np.cross(s, d)
    for i in range(n):
        a, q = r.uniform(0, 2 * np.pi), r.random() ** .7
        ph, f1, f2 = r.uniform(0, 6.28, 3), r.uniform(3, 9), r.uniform(9, 22)
        wob = (np.sin(t * f1 + ph[0]) * .45 + np.sin(t * f2 + ph[1]) * .22) * turb
        aa = a + wob * 1.6 + t * r.uniform(-2, 2)
        R = rad * q * (1.0 + 1.3 * (1 - t)) * (1 + .5 * wob)
        P = curve + s * (np.cos(aa) * R)[:, None] + u * (np.sin(aa) * R)[:, None]
        P[:, 2] = np.maximum(P[:, 2], .012)
        t0, t1 = r.uniform(0, .75), 1.0
        t1 = t0 + r.uniform(.15, .6)
        k = np.clip((t - t0) / .12, 0, 1) * np.clip((t1 - t) / .12, 0, 1) * t ** fade
        c = (np.array(col) * (.35 + .65 * q) + np.array(core) * (1 - q) ** 2)[None] * (k * r.uniform(.3, 1) * power)[:, None]
        w = rad * r.uniform(.012, .07) * (.6 + .8 * (1 - t))
        ok = k[:-1] > .004
        fx.segments(img, Z, cam, P[:-1][ok], P[1:][ok], w[:-1][ok], c[:-1][ok], soft=.05, conserve=True, near=near)


def drops(img, Z, cam, P, V, shutter, rad, col, minpx=.7):
    fx.segments(img, Z, cam, P - V * shutter / 2, P + V * shutter / 2, rad, col, soft=.02, minpx=minpx)


def rain(img, Z, cam, n, seed, col, lo, hi, length, rad, wind=(.05, .02)):
    r = np.random.default_rng(seed)
    P = r.uniform(lo, hi, (n, 3))
    L = length * r.uniform(.5, 1.4, n)
    B = P + np.c_[L * wind[0], L * wind[1], L]
    fx.segments(img, Z, cam, P, B, rad * r.uniform(.5, 1.4, n), np.array(col)[None] * r.lognormal(-.2, .7, n)[:, None], soft=.02, minpx=.65)


# ------------------------------------------------------------------------------------------------ type
def ttf(name, size):
    return ImageFont.truetype(str(FONT / name), size)


def write(im, items):
    """items: (text, x, y, size, font, colour, anchor, tracking)"""
    h, w = im.shape[:2]
    ss = 2
    L = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(L)
    k = w / 1080 * ss
    for tx, x, y, size, f, col, anc, tr in items:
        F = ttf(f, max(6, int(size * k)))
        W_ = d.textlength(tx, font=F) + tr * k * (len(tx) - 1)
        x0 = x * k - (W_ / 2 if anc == "m" else W_ if anc == "r" else 0)
        for i, ch in enumerate(tx):                       # tracking, kerning kept
            off = d.textlength(tx[:i + 1], font=F) - d.textlength(ch, font=F)
            d.text((x0 + off + i * tr * k, y * k), ch, font=F, fill=(*col, 255) if len(col) == 3 else col, anchor="ls")
    a = np.asarray(L.resize((w, h), Image.LANCZOS)).astype(np.float32)
    A = a[..., 3:] / 255
    return im * (1 - A) + a[..., :3] * A


def words(rows, x, y, size=132, gap=.86):
    """the film's lines; *word* is blue"""
    f = "SairaExtraCondensed-Bold.ttf"
    m = ImageFont.truetype(str(FONT / f), 400)
    out = []
    for i, row in enumerate(rows):
        cx = x
        for w in row.split(" "):
            b = w[0] == "*"
            w = w.strip("*")
            out.append((w, cx, y + i * size * gap, size, f, (78, 150, 255) if b else (250, 250, 248), "l", .5))
            cx += (m.getlength(w + " ")) * size / 400 + .5 * (len(w) + 1)
    return out


def bug(im, minute, score="0 - 0", x=60, y=205, alpha=.62):
    """our own small scoreboard; the minute is the move number"""
    h, w = im.shape[:2]
    k = w / 1080
    im = im.astype(np.float32)
    H = 54
    cells = [(0, 210, (12, 13, 16), .72), (210, 316, (240, 240, 236), .95), (316, 566, (12, 13, 16), .72), (566, 650, (12, 13, 16), .50)]
    for a, b, c, al in cells:
        xs, xe, ys, ye = int((x + a) * k), int((x + b) * k), int(y * k), int((y + H) * k)
        im[ys:ye, xs:xe] = im[ys:ye, xs:xe] * (1 - al) + np.array(c, np.float32) * al
    S, M = "SairaExtraCondensed-Bold.ttf", "SairaExtraCondensed-Medium.ttf"
    b = y + 41
    return write(im, [("MORPHY", x + 105, b, 42, S, (245, 245, 242), "m", 2.5), (score, x + 263, b, 44, S, (10, 11, 14), "m", 2),
                      ("DUKE & COUNT", x + 441, b, 42, S, (245, 245, 242), "m", 2.5), (f"{minute}'", x + 608, b, 42, M, (245, 245, 242), "m", 1)])


# ------------------------------------------------------------------------------------------------ the three pictures
def tactical(rgb, Z, cam):
    W = cam.world(Z)
    v = fx.volume(cam, Z, lamps(.20) + beams(26.0), .024, 40)
    d = np.clip(Z, 0, 60)[..., None]
    x = far_soft(rgb, Z, 19.5, 3.0) * np.exp(-d * .010)
    far = np.maximum(np.abs(W[..., 0]), np.abs(W[..., 1])) - 4.1       # light falls off outside the board
    x = x * (1 - .55 * np.clip(far / 2.6, 0, 1) ** .8 * (W[..., 2] < 1.6))[..., None]
    # the last move: soft light on the two squares
    X, Y = W[..., 0], W[..., 1]
    L = np.zeros(x.shape, np.float32)
    for s, k in (("f3", .035), ("b3", .080)):
        c = sq(s)
        q = np.maximum(np.abs(X - c[0]), np.abs(Y - c[1]))
        L += (np.clip((.5 - q) / .03, 0, 1) * k * (.55 + .9 * np.clip(q / .5, 0, 1) ** 3))[..., None] * np.array([1, .97, .85], np.float32)
    x = ground(x, W, L)
    x = x + v
    rain(x, Z, cam, 4200, 3, (.075, .078, .082), (-7, -4, .3), (7, 12, 6), .24, .0024)
    x = fx.bloom(x, 1.0, 1.1)
    im = fx.grade(x, 1.80, 1.06, (1.0, 1.0, 1.0), (.006, .007, .010), .30, .010, 1, 1.06)
    return bug(im, 7)


def vision(rgb, Z, cam):
    W = cam.world(Z)
    X, Y = W[..., 0], W[..., 1]
    lum = rgb.mean(2, keepdims=True)
    x = (rgb * .55 + lum * np.array([.10, .30, .80], np.float32) * .75)
    x = x * (1 + 1.5 * np.clip((.06 - W[..., 2]) / .03, 0, 1) * (np.maximum(np.abs(X), np.abs(Y)) < 4.4))[..., None].astype(np.float32)   # the turf glimmers: black statues stand out
    v = fx.volume(cam, Z, lamps(.8, np.array([.08, .24, .85])) + beams(12.0, np.array([.08, .24, .85]), 7), .028, 40)
    x = x * np.exp(-np.clip(Z, 0, 60) * .012)[..., None] + v
    b3, b8, d7, d1, d8 = (sq(s) for s in ("b3", "b8", "d7", "d1", "d8"))
    hero = path3([(*d1, .10), (-.5, 0, .10), (-.5, 3.3, .12), (-.10, 4.05, .42), (.18, 5.0, .86)], 60)
    queen = path3([(*b3, .10), (-2.5, 1, .10), (*b8, .10)], 60)
    t = np.linspace(0, 1, 90)[:, None]
    knight = np.c_[d7 * (1 - t) + b8 * t, .12 + 1.75 * t * (1 - t) * 1.25]
    L = np.zeros(x.shape, np.float32)
    d, _ = seg_dist(W, d1, d8 + [0, .5])
    L += (np.exp(-(d / .030) ** 2) * .55 + np.exp(-d / .16) * .12)[..., None] * np.array([.05, .26, 1.0], np.float32)
    d, _ = seg_dist(W, b3, b8)
    L += (np.exp(-(d / .022) ** 2) * .22 + np.exp(-d / .12) * .025)[..., None] * np.array([.65, .82, 1.0], np.float32)
    for s, k in (("b8", 1.0), ("d8", 1.6)):               # target squares
        c = sq(s)
        q = np.maximum(np.abs(X - c[0]), np.abs(Y - c[1]))
        L += (np.exp(-((q - .44) / .016) ** 2) * k * .35 + np.clip((.44 - q) / .02, 0, 1) * k * .03)[..., None] * np.array([.12, .42, 1.0], np.float32)
    x = ground(x, W, L)
    line(x, Z, cam, hero, 1.7, (.35, .9, 3.0))
    line(x, Z, cam, hero, 6.0, (.004, .03, .16))
    line(x, Z, cam, queen, 1.2, (.55, .75, 1.1))
    line(x, Z, cam, knight, 1.2, (.55, .75, 1.1))
    # dashes that run along the king's escape? no: only what will happen
    w = (.60, .72, .95)
    TOP = dict(P=.82, N=1.03, B=1.10, R=.95, Q=1.15, K=1.24)
    main = [("e8", "K", .43, 1.35), ("d7", "N", .43, 1.15), ("b3", "Q", .43, 1.15), ("d1", "R", .42, 1.5), ("b8", "", .43, 1.15)]
    for s, p, hw, px in main:
        bracket(x, Z, cam, sq(s), hw, TOP.get(p, .82) + .06, np.array(w) * (1.5 if s in ("e8",) else 1.0), px)
    for s, p in (("e6", "Q"), ("f8", "B"), ("g5", "B"), ("h8", "R")):
        bracket(x, Z, cam, sq(s), .42, TOP[p] + .05, np.array(w) * .33, .9)
    r = np.random.default_rng(4)
    # rain that stands still
    n = 2600
    P = np.c_[r.uniform(-5, 5, n), -7 + 13 * r.random(n) ** 1.3, r.uniform(.05, 6.5, n)]
    L_ = r.uniform(.004, .020, n)
    q = r.lognormal(-.3, .8, n)[:, None] * np.array([.55, .85, 1.5])
    fx.segments(x, Z, cam, P, P + np.c_[L_ * .03, L_ * .01, L_], r.uniform(.0022, .0055, n), q * .75, soft=.02, minpx=.75, near=(2.0, 3.2))
    x = fx.bloom(x, 1.15, .75)
    im = fx.grade(x, 2.3, 1.0, (.92, .98, 1.10), (.004, .010, .030), .38, .010, 2, 1.08).astype(np.float32)
    # names of the squares, tracked
    it = []
    S, M = "SairaExtraCondensed-Bold.ttf", "SairaExtraCondensed-Medium.ttf"
    for s, p, hw, px in main:
        c = sq(s)
        P = np.array([(c[0] + a * hw, c[1] + b * hw, TOP.get(p, .82) + .06) for a in (-1, 1) for b in (-1, 1)])
        q = cam.p(P) * [1080 / cam.w, 1080 / cam.w, 1]
        sc = np.clip(9.5 / q[:, 2].mean(), .75, 1.5)
        xx, yy = q[:, 0].min(), q[:, 1].min() - 10
        yy = max(yy, 60)
        it += [(s, xx, yy, 46 * sc, S, (255, 255, 255), "l", 1), (f"x {int(c[0] + 4.5)}  y {int(c[1] + 4.5)}", xx + 48 * sc, yy, 25 * sc, M, (170, 200, 245), "l", .5)]
    it += words(["he had already", "*seen* it."], 60, 300)
    return write(im, it)


SCREEN = np.array([(-3.2, 15.2, 10.2), (3.2, 15.2, 10.2), (3.2, 15.2, 7.2), (-3.2, 15.2, 7.2)])


def screen(x, Z, cam, text, power=1.6, sub="MORPHY  v  DUKE & COUNT", light=1.0):
    """the giant screen, drawn into the picture behind everything that stands in front of it"""
    W_, H_ = 1280, 600
    im = Image.new("RGB", (W_, H_), (5, 6, 9))
    d = ImageDraw.Draw(im)
    f = ttf("SairaExtraCondensed-ExtraBold.ttf", 470)
    d.text((640, 372), text, font=f, fill=(250, 250, 246), anchor="ms")
    d.text((640, 528), sub, font=ttf("SairaExtraCondensed-Medium.ttf", 84), fill=(200, 200, 196), anchor="ms")
    a = (np.asarray(im).astype(np.float32) / 255) ** 2.2
    X, Y = np.meshgrid(np.arange(W_), np.arange(H_))
    a *= (.80 + .20 * ((X % 5 > 0) & (Y % 5 > 0)))[..., None]                     # the LED grid
    q = cam.p(SCREEN)
    if (q[:, 2] < .3).any():
        return x
    M = cv2.getPerspectiveTransform(np.float32([(0, 0), (W_, 0), (W_, H_), (0, H_)]), q[:, :2].astype(np.float32))
    b = cv2.warpPerspective(a, M, (cam.w, cam.h), flags=cv2.INTER_AREA)
    m = np.clip((Z - q[:, 2].min() + .6) / .3, 0, 1)[..., None]
    return x + b * m * power


def far_soft(x, Z, z0, px):
    """the stands fall a little out of focus"""
    s = px * x.shape[0] / 1920
    m = cv2.GaussianBlur(np.clip((Z - z0) / 1.0, 0, 1).astype(np.float32), (0, 0), s * .7)[..., None]
    y = x
    for a in (0, 1):                                      # two box passes: closer to a lens disc than a gaussian
        k = max(1, int(round(s * 1.6)) | 1)
        y = cv2.blur(y, (k, k))
    return x * (1 - m) + y * m


def goal(rgb, Z, cam):
    if "raw" in sys.argv:
        return fx.grade(rgb, 1.0)
    W = cam.world(Z)
    r = np.random.default_rng(11)
    v = fx.volume(cam, Z, lamps(.5) + beams(30.0, n=13), .030, 40)
    x = rgb * np.exp(-np.clip(Z, 0, 60) * .010)[..., None] + v
    c = np.array([-.5, 3.5])
    if "one" in sys.argv:
        x = screen(x, Z, cam, "1 - 0", 1.5)
    # shock ring through the wet grass
    R = np.hypot(W[..., 0] - c[0], W[..., 1] - c[1])
    ring = np.exp(-((R - .98) / .07) ** 2) * .8 + np.exp(-((R - .80) / .16) ** 2) * .20
    L = ring[..., None] * np.array([.30, .55, 1.0], np.float32)
    d, q = seg_dist(W, np.array([-.5, -2.0]), c)
    edge = np.exp(-(d / .30) ** 4) * .16 + np.exp(-(d / .07) ** 2) * .22          # the wet track the rook has cut
    L += edge[..., None] * np.array([.03, .20, 1.0], np.float32) * (.15 + .85 * q[..., None] ** 2)
    x = ground(x, W, L)
    # fire behind the rook and behind the ball
    tr = path3([(-.5, -.6, .16), (-.5, 1.0, .20), (-.5, 2.3, .24), (-.5, 3.25, .34)], 50)
    flame(x, Z, cam, tr, .20, (.02, .16, 1.15), (.35, .65, 1.4), 240, 3, .06, .9)
    tb = path3([(-.47, 2.2, .26), (-.22, 3.25, .46), (.02, 4.0, .70), (.30, 4.7, .89), (.44, 5.14, .97)], 40)
    flame(x, Z, cam, tb, .085, (.02, .18, 1.3), (.6, .9, 1.5), 110, 5, .07, .8, .8)
    line(x, Z, cam, tb[:-34], 1.6, (.10, .30, 1.2))
    # turf torn out by the blow
    t = .16
    n = 1500
    a = r.normal(np.pi * 1.15, 1.25, n)
    s, u = r.gamma(2.4, .42, n) * 1.9, r.gamma(2.2, .50, n) * 2.4
    P = np.c_[c[0] + np.cos(a) * (.34 + s * t), c[1] + np.sin(a) * (.34 + s * t), .02 + u * t - 4.9 * t * t]
    V = np.c_[np.cos(a) * s, np.sin(a) * s, u - 9.8 * t]
    kind = r.random(n) < .45
    k = (P[:, 2] > .01) & ((np.sin(a) > -.1) | (~kind & (r.random(n) < .25)))
    size = np.where(kind, r.gamma(2.0, .0012, n) + .0012, .0013)
    d = r.normal(0, 1, (n, 3))
    d *= (np.where(kind, .0, r.uniform(.008, .022, n)) / np.linalg.norm(d, axis=1))[:, None]
    col = np.where(kind[:, None], [[.040, .026, .014]], [[.10, .24, .035]]) * r.uniform(.5, 1.7, (n, 1))
    fx.matter(x, Z, cam, (P - V / 500 - d)[k], (P + V / 500 + d)[k], size[k], col[k])
    # water: a crown around the rook, thrown away from the king, and a cloud off the net
    n = 12000
    a = r.normal(np.pi * 1.12, 1.2, n)
    s, u = r.gamma(2.6, .42, n) * 1.9, r.gamma(2.0, .55, n) * 2.2
    P = np.c_[c[0] + np.cos(a) * (.36 + s * t), c[1] + np.sin(a) * (.36 + s * t), .02 + u * t - 4.9 * .8 * t * t]
    V = np.c_[np.cos(a) * s, np.sin(a) * s, u - 9.8 * .8 * t]
    k = (P[:, 2] > .012) & ((np.sin(a) > -.15) | (r.random(n) < .22))       # little of it in front of the two statues
    col = np.array([.95, 1.0, 1.1])[None] * r.lognormal(-.2, .9, n)[:, None]
    drops(x, Z, cam, P[k], V[k], 1 / 230, r.gamma(1.5, .0006, n)[k] + .0004, col[k] * .75)
    n = 3600
    q = r.normal(0, 1, (n, 3))
    q /= np.linalg.norm(q, axis=1)[:, None]
    q[:, 1] = -np.abs(q[:, 1])
    rr = .22 + r.gamma(1.8, .16, n)
    P = np.array([.46, 5.30, .98]) + q * rr[:, None] * [1, .8, 1]
    drops(x, Z, cam, P, q * rr[:, None] * 5, 1 / 230, r.gamma(1.6, .0006, n) + .0005, np.array([.95, 1.0, 1.1])[None] * r.lognormal(-.2, .9, n)[:, None] * .5)
    # mist that hangs in the light
    n = 420
    a = r.normal(np.pi * 1.1, 1.3, n)
    s = r.gamma(3, .13, n)
    P = np.c_[c[0] + np.cos(a) * (.34 + s), c[1] + np.sin(a) * (.34 + s), r.gamma(2, .07, n) * (1 + s)]
    fx.segments(x, Z, cam, P, P + r.normal(0, .05, (n, 3)), r.uniform(.03, .11, n), np.array([.0040, .0046, .0058]), soft=.25, conserve=False)
    rain(x, Z, cam, 1500, 3, (.20, .21, .23), (-3, 2.6, .05), (3, 11, 8), .07, .0013)
    # flash guns all over the stands
    n = 170
    a = r.uniform(-1.0, 1.0, n)
    P = np.c_[a * 13, np.full(n, 12.0) + r.uniform(0, 5, n), r.uniform(1.2, 7.2, n)]
    fx.segments(x, Z + 3, cam, P, P + [0, 0, .001], r.uniform(.012, .03, n), np.array([9.0, 9.2, 9.6])[None] * r.lognormal(0, .8, n)[:, None], soft=3.0, conserve=True)
    x = fx.bloom(x, 1.25, .9)
    return fx.grade(x, 1.15, 1.06, (1, 1, 1.02), (.004, .008, .018), .28, .010, 3, 1.10)


if __name__ == "__main__":
    for n in [a for a in sys.argv[1:] if a in shots.CAM]:
        rgb, Z = load(OUT / f"{n}.exr")
        s = shots.CAM[n]
        cam = fx.Cam(s["loc"], s["target"], s["hfov"], rgb.shape[1], rgb.shape[0], s.get("roll", 0), s.get("fstop"), s.get("focus"))
        im = globals()[n](rgb.copy(), Z, cam)
        cv2.imwrite(str(OUT / f"{n}{'_b' if 'one' in sys.argv else ''}.png"), np.clip(im, 0, 255)[..., ::-1].astype(np.uint8))
