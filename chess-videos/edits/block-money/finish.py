"""From the 3D pictures to the film: sky, haze, light shafts, drifting cubes, focus, name tag, subtitles, whips, flashes, bloom, grain.

finish.py frames TAG [scale=1] [range=a-b] [step=1] [out=DIR]   |   finish.py still TAG f1,f2,... out.png [scale=1] [cols=]"""
import math
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont

cv2.setNumThreads(1)
import film as F
import lands as L
import letters
import plan as P
import stage as S
import world as W

FONT = str(Path(__file__).resolve().parent / "fonts/Lexend.ttf")
HOME = S.home_matrix()
FAR = 5000.0


# ---- pictures with depth -----------------------------------------------------------------------------------------------------
@lru_cache(8)
def load(path):
    a, z = S.load(path)
    z = np.where((z > FAR) | (a[..., 3] < .02), FAR, z).astype(np.float32)
    return a, z


def rays(M, f, w, h):
    k = w / 1080
    x, y = np.meshgrid((np.arange(w) + .5) / k - 540, (np.arange(h) + .5) / k - 960)
    d = np.stack([x / f, -y / f, -np.ones_like(x)], -1)
    n = np.linalg.norm(d, axis=-1, keepdims=True)
    return (d / n) @ np.asarray(M)[:3, :3].T, 1 / n[..., 0]


@njit(fastmath=True, cache=True)
def _splat(z, A, k0, f0, f1, W1, H1):
    """depth of the new camera from the depth of an old one; A = new camera <- old camera"""
    h, w = z.shape
    out = np.full((H1, W1), np.float32(1e9))
    cx, cy = 540 * k0, 960 * k0
    for j in range(h):
        for i in range(w):
            d = z[j, i]
            x, y = (i + .5 - cx) / (f0 * k0) * d, -(j + .5 - cy) / (f0 * k0) * d
            X = A[0, 0] * x + A[0, 1] * y - A[0, 2] * d + A[0, 3]
            Y = A[1, 0] * x + A[1, 1] * y - A[1, 2] * d + A[1, 3]
            Z = -(A[2, 0] * x + A[2, 1] * y - A[2, 2] * d + A[2, 3])
            if Z < .02:
                continue
            u, v = X / Z * f1 * k0 + cx - .5, -Y / Z * f1 * k0 + cy - .5
            iu, iv = int(math.floor(u)), int(math.floor(v))
            for a in range(2):
                for b in range(2):
                    p, q = iu + a, iv + b
                    if 0 <= p < W1 and 0 <= q < H1 and Z < out[q, p]:
                        out[q, p] = Z
    return out


@njit(fastmath=True, cache=True)
def _fetch(img, z, d, B, k0, f0, f1, tol):
    """colour of every new pixel out of the old picture, and how far it can be trusted"""
    H1, W1 = d.shape
    h, w = z.shape
    out = np.zeros((H1, W1, 4), np.float32)
    ok = np.zeros((H1, W1), np.float32)
    cx, cy = 540 * k0, 960 * k0
    for j in range(H1):
        for i in range(W1):
            D = d[j, i]
            x, y = (i + .5 - cx) / (f1 * k0) * D, -(j + .5 - cy) / (f1 * k0) * D
            X = B[0, 0] * x + B[0, 1] * y - B[0, 2] * D + B[0, 3]
            Y = B[1, 0] * x + B[1, 1] * y - B[1, 2] * D + B[1, 3]
            Z = -(B[2, 0] * x + B[2, 1] * y - B[2, 2] * D + B[2, 3])
            if Z < .02:
                continue
            u, v = X / Z * f0 * k0 + cx - .5, -Y / Z * f0 * k0 + cy - .5
            u0, v0 = u, v
            u, v = min(max(u, 0.0), w - 1.001), min(max(v, 0.0), h - 1.001)
            iu, iv = int(u), int(v)
            a, b = u - iu, v - iv
            w00, w10, w01, w11 = (1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b
            for c in range(4):
                out[j, i, c] = img[iv, iu, c] * w00 + img[iv, iu + 1, c] * w10 + img[iv + 1, iu, c] * w01 + img[iv + 1, iu + 1, c] * w11
            zz = z[int(v + .5), int(u + .5)]
            t = 1.0 if zz > Z * (1 - tol) - .05 else .02       # something nearer hides the place in the old picture
            e = max(0.0, abs(u0 - u) - 1) + max(0.0, abs(v0 - v) - 1)
            ok[j, i] = t * math.exp(-e * .2)
    return out, ok


def warp(src, M1, f1, strict=False):
    """src = [(rgba, z, M, f, weight)] -> the scene seen from another place"""
    h, w = src[0][1].shape
    k = w / 1080
    d = np.full((h, w), 1e9, np.float32)
    for a, z, M0, f0, q in src:
        s = _splat(z, np.linalg.inv(M1) @ M0, k, f0, f1, w, h).astype(np.float32)
        d = np.where(s < d * .985, s, d)
    hole = d > 1e8
    m = cv2.erode(d, np.ones((3, 3), np.uint8))          # single lost pixels: from the neighbours; larger holes: from the background beside them
    d = np.where(hole & (m < 1e8), m, d)
    for _ in range(40):
        hole = d > 1e8
        if not hole.any():
            break
        g = cv2.dilate(np.where(hole, 0, d), np.ones((5, 5), np.uint8))
        d = np.where(hole & (g > 0), g, d)
    d = np.where(d > 1e8, FAR, d).astype(np.float32)
    s, t = np.zeros((h, w, 4), np.float32), np.zeros((h, w, 1), np.float32)
    for a, z, M0, f0, q in src:
        c, ok = _fetch(a, z, d, np.linalg.inv(M0) @ M1, k, f0, f1, .02)
        if strict:                                       # a layer with alpha: what was hidden stays empty
            c *= np.clip((ok - .1) * 2, 0, 1)[..., None]
        ok = (ok * q + 1e-6)[..., None]
        s += c * ok
        t += ok
    return s / t, d


def drift(k, b):
    """in the board film the camera breathes a little; the middle of the board stays where it is"""
    a0, a1 = P.SHOTS[k][:2]
    u = (b - a0) / (a1 - a0)
    s = {"M1": 1, "M2": -1, "M3": 1, "M4": -1, "M5": 1, "M6": -1}[k]
    x = s * (.42 - .84 * u)
    c, d = S.home()
    p = np.array(c) + [x, 0, .10 * math.sin(b * .9)]
    return S.rot(S.TILT) @ W.look(p, np.array(c) + np.array(d) * 15.2)


def scene(tag, f):
    """-> rgba, depth, camera, focal length, world, focus distance, shot"""
    b = P.bt(f)
    k = P.shot(b)
    kind, mode = P.SHOTS[k][2:]
    D = P.OUT / tag
    if mode == "home":
        M = drift(k, b)
        a, z = F.home_picture(D, k, f, load)
        a, z = warp([(a, z, HOME, S.F_HOME, 1.0)], M, S.F_HOME, True)
        if kind != "void":                               # board and landscape are two layers, so nothing is torn when the camera moves
            a2, z2 = warp([(*load(D / f"{k}_land.exr"), HOME, S.F_HOME * F.LAND_F, 1.0)], M, S.F_HOME)
            z = np.where(a[..., 3] > .5, z, z2)
            a = a + a2 * (1 - a[..., 3:4])
        return a, z, M, S.F_HOME, kind, 15.5, k
    if mode == "real" and not (D / f"{k}_{f:04d}.exr").exists():     # preview: only every second picture was made
        f = max(int(x.stem.split("_")[1]) for x in D.glob(f"{k}_*.exr") if int(x.stem.split("_")[1]) <= f)
        b = P.bt(f)
    M, fo = F.matrix(k, b)
    foc = float(np.linalg.norm(np.array(P.cam(k, b)[4]) - np.asarray(M)[:3, 3]))
    p = D / f"{k}_{f:04d}.exr"
    if p.exists():
        a, z = load(p)
    elif mode == "top":
        a, z = load(sorted(D.glob("T_*.exr"))[0])
        u = (f - P.span("T")[0] + 1) / 9                 # the covered squares light up
        if u < 1:
            a = load(sorted(D.glob("X_*.exr"))[-1])[0] * (1 - u) + a * u
    else:
        q = sorted(int(x.stem.split("_")[1]) for x in D.glob(f"{k}_*.exr"))
        lo = max([g for g in q if g <= f] or [q[0]])
        hi = min([g for g in q if g >= f] or [q[-1]])
        w = 0 if hi == lo else (f - lo) / (hi - lo)
        src = []
        for g, v in ([(lo, 1 - w), (hi, w)] if hi != lo else [(lo, 1.0)]):
            m, ff = F.matrix(k, P.bt(g))
            src.append((*load(D / f"{k}_{g:04d}.exr"), m, ff, max(v, 1e-3) ** 1.5))
        a, z = warp(src, M, fo)
    return a, z, M, fo, kind, foc, k


# ---- air ---------------------------------------------------------------------------------------------------------------------
DUST = dict(meadow=("mote", 90, (1.2, 1.15, .75), .022, (.25, .1, .06)), canyon=("mote", 130, (1.3, .8, .4), .024, (.8, .1, .10)), snow=("flake", 520, (1.0, 1.05, 1.15), .050, (-.5, -.2, -1.5)),
            moon=("fly", 70, (1.6, 2.4, .6), .045, (.1, 0, .12)), blossom=("petal", 260, (1.05, .42, .55), .075, (.9, -.2, -.75)), void=("mote", 80, (.35, .5, .6), .018, (.05, 0, .10)),
            red=("ember", 300, (3.4, .75, .10), .035, (.35, -.1, 1.5)))


def dust(img, z, M, f, kind, t):
    """small cubes in the air in front of us: blossom, snow, embers, fireflies"""
    typ, n, col, size, vel = DUST[kind]
    r = np.random.default_rng(len(kind) * 31)
    lo, hi = np.array([-11, -9, -4.0]), np.array([11, 17, 9.0])
    p = r.uniform(0, 1, (n, 3)) * (hi - lo)
    ph, sz = r.uniform(0, 6.28, (n, 3)), r.uniform(.6, 1.4, n) * size
    q = p + np.array(vel) * t + .25 * np.sin(ph + t * np.array([1.3, .9, 1.1]))
    q = q % (hi - lo) + lo
    I = np.linalg.inv(M)
    c = q @ I[:3, :3].T + I[:3, 3]
    h, w = z.shape
    k = w / 1080
    lay = np.zeros((h, w, 4), np.float32)
    for i in np.argsort(c[:, 2]):
        d = -c[i, 2]
        if d < 1.2:
            continue
        x, y = 540 * k + c[i, 0] / d * f * k, 960 * k - c[i, 1] / d * f * k
        if not (0 <= x < w and 0 <= y < h) or z[int(y), int(x)] < d:
            continue
        s = max(sz[i] / d * f * k, .8 * k)
        a = ph[i, 0] + t * (2.5 if typ in ("petal", "flake") else .5)
        sq = 1.0 if typ in ("ember", "fly", "mote") else .35 + .65 * abs(math.cos(ph[i, 1] + t * 3.1))
        e = np.array([(math.cos(a), math.sin(a)), (-math.sin(a) * sq, math.cos(a) * sq)]) * s
        poly = np.array([e[0] + e[1], e[0] - e[1], -e[0] - e[1], -e[0] + e[1]]) * .7 + [x, y]
        v = 1.0
        if typ == "fly":
            v = max(0, math.sin(ph[i, 2] + t * 2.2)) ** 2
        if typ == "ember":
            v = .55 + .45 * math.sin(ph[i, 2] + t * 7)
        al = min(1.0, (d - 1.2) / 1.5) * (1 if typ in ("flake", "petal", "ember") else .7)
        cv2.fillPoly(lay, [np.round(poly * 16).astype(np.int32)], tuple(float(u * v * al) for u in col) + (float(al if typ in ("flake", "petal") else al * .3),), cv2.LINE_AA, 4)
    lay = cv2.GaussianBlur(lay, (0, 0), .8 * k)
    return img * (1 - lay[..., 3:4]) + lay[..., :3] * (.9 if kind in ("snow", "blossom") else 1.0)


def shafts(img, sky_a, M, f, kind, w, h):
    """rays of light: what is bright near the sun, smeared away from it"""
    g = dict(meadow=.10, canyon=.16, snow=.14, moon=.05, blossom=.34, red=.16).get(kind, 0)
    d = np.linalg.inv(np.asarray(M))[:3, :3] @ L.SKY[kind]["dir"]
    if not g or d[2] > -.25:
        return img
    k = w / 1080
    cx, cy = 540 * k + d[0] / -d[2] * f * k, 960 * k - d[1] / -d[2] * f * k
    s = 4
    m = cv2.resize(np.clip(img, 0, 3) * sky_a, (w // s, h // s), interpolation=cv2.INTER_AREA)
    X, Y = np.meshgrid(np.arange(w // s) + .5, np.arange(h // s) + .5)
    acc = np.zeros_like(m)
    c = (cx / s, cy / s)
    for i in range(28):
        q = 1 - .62 * i / 28
        acc += cv2.remap(m, ((X - c[0]) * q + c[0]).astype(np.float32), ((Y - c[1]) * q + c[1]).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * (1 - i / 34)
    return img + g * cv2.resize(acc / 18, (w, h), interpolation=cv2.INTER_CUBIC) * np.asarray(L.SKY[kind]["sun"], np.float32)


def disc(r):
    n = int(math.ceil(r))
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    k = np.clip(r + .5 - np.hypot(x, y), 0, 1).astype(np.float32)
    return k / k.sum()


def focus(img, z, d0, ap, w):
    """depth of field out of the depth picture; ap = blur in px (at 1080) of something infinitely far away"""
    k = w / 1080
    c = ap * k * (1 - d0 / np.maximum(z, .05))
    far, near = np.clip(c, 0, 26 * k), np.clip(-c, 0, 26 * k)
    lev = [0, 2.5 * k, 6 * k, 13 * k, 26 * k]
    img = np.minimum(img, 12).astype(np.float32)
    out, stack = img.copy(), [img]
    wf = (c > -.8 * k).astype(np.float32)
    top = max(far.max(), .01)
    for r in lev[1:]:
        ww = np.clip(far / r * 1.6, 0.02, 1).astype(np.float32) * wf + 1e-4
        if r > top * 2.5:
            stack.append(stack[-1])
            continue
        a = cv2.filter2D(img * ww[..., None], -1, disc(r), borderType=cv2.BORDER_REFLECT)
        stack.append(a / cv2.filter2D(ww, -1, disc(r), borderType=cv2.BORDER_REFLECT)[..., None])
    for i in range(len(lev) - 1):
        u = np.clip((far - lev[i]) / (lev[i + 1] - lev[i]), 0, 1)[..., None]
        out = out * (1 - u) + stack[i + 1] * u
    if near.max() > 1.0 * k:
        for r in lev[2:]:
            m = np.clip((near - r * .45) / (r * .4), 0, 1).astype(np.float32)
            if m.max() <= 0:
                continue
            al = cv2.filter2D(m, -1, disc(r), borderType=cv2.BORDER_REFLECT)[..., None]
            co = cv2.filter2D(img * m[..., None], -1, disc(r), borderType=cv2.BORDER_REFLECT) / np.maximum(al, 1e-4)
            al = np.clip(al * 1.25, 0, 1)
            out = out * (1 - al) + co * al
    return out


# ---- type --------------------------------------------------------------------------------------------------------------------
@lru_cache(64)
def text(s, px, weight):
    f = ImageFont.truetype(FONT, px)
    f.set_variation_by_axes([weight])
    x0, y0, x1, y1 = f.getbbox(s)
    im = Image.new("L", (int(x1 - x0) + 8, int(px * 1.5)))
    ImageDraw.Draw(im).text((4 - x0, int(px * .15)), s, font=f, fill=255)
    return np.asarray(im, np.float32) / 255


def put(img, a, x, y, col, k=1.0):
    """a = alpha picture, x, y = its upper left corner"""
    x, y = int(round(x)), int(round(y))
    h, w = a.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x1 > x0 and y1 > y0:
        m = a[y0 - y:y1 - y, x0 - x:x1 - x, None] * k
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - m) + np.asarray(col, np.float32) * m


def tag(img, p, M, f, cell, k, glow, alpha=1.0, box=.34):
    """the name of the man who mates, floating above his king"""
    c = np.linalg.inv(np.asarray(M)) @ np.r_[p, 1]
    if c[2] > -.3:
        return
    x, y = 540 + c[0] / -c[2] * f, 960 - c[1] / -c[2] * f
    a = letters.word("anderssen", max(1.5, cell * k))
    h, w = a.shape
    x0, y0 = x * k - w / 2, y * k - h
    q = 1.6 * cell * k
    x0 = min(max(x0, 60 * k), img.shape[1] - 60 * k - w)
    pad = int(9 * cell * k)
    g = cv2.GaussianBlur(np.pad(a, pad), (0, 0), 2.6 * cell * k)
    g2 = cv2.GaussianBlur(np.pad(a, pad), (0, 0), 1.0 * cell * k)
    b = np.ones((int(h + q * 1.3), int(w + 2 * q)), np.float32)
    put(img, b, x0 - q, y0 - q * .9, (.004, .006, .008), box * alpha)
    X, Y = int(round(x0)) - pad, int(round(y0)) - pad
    H, Wd = img.shape[:2]
    u0, v0, u1, v1 = max(0, X), max(0, Y), min(Wd, X + g.shape[1]), min(H, Y + g.shape[0])
    if u1 > u0 and v1 > v0:
        img[v0:v1, u0:u1] += ((g * .9 + g2 * .5)[v0 - Y:v1 - Y, u0 - X:u1 - X, None] * np.array((.25, 1.0, .92), np.float32) * glow * alpha)
    put(img, a, x0, y0, (1.9, 2.05, 2.05), alpha)


def boxed(img, s, px, y, k, al):
    """words in a small black box"""
    a = text(s, int(round(px * k)), 500)
    h, w = int(px * 1.56 * k), a.shape[1] + int(px * .73 * k)
    x0, y0 = img.shape[1] / 2 - w / 2, y * k - h / 2
    put(img, np.ones((h, w), np.float32), x0, y0, (.012, .012, .014), .70 * al)
    put(img, a, x0 + px * .365 * k, y0 + h / 2 - px * .75 * k, (.93, .93, .93), al)


def subtitle(img, t, k, y=1408):
    for ws, end in P.WORDS:
        if ws[0][0] - .02 <= t < end:
            s = " ".join(q for a, q in ws if a - .02 <= t)
            al = min(1, (t - ws[0][0] + .05) / .07) * min(1, (end - t) / .05)
            boxed(img, s, *((70, y) if t < 10 else (62, 1446)), k, al)


def line(img, s, px, weight, y, k, al, x=540, col=(.95, .93, .90)):
    a = text(s, int(round(px * k)), weight)
    put(img, a, x * k - a.shape[1] / 2, y * k, col, al)


# ---- movement of the finished picture ------------------------------------------------------------------------------------------
def vblur(img, L_):
    n = int(L_) | 1
    return img if n < 3 else cv2.blur(img, (1, n), borderType=cv2.BORDER_REFLECT)


def shift(img, dx, dy, s=1.0):
    h, w = img.shape[:2]
    A = np.array([[s, 0, dx + (1 - s) * w / 2], [0, s, dy + (1 - s) * h / 2]], np.float32)
    return cv2.warpAffine(img, A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def zoomblur(img, amt, n=9):
    """the edge of the picture runs away from the middle, the middle stays sharp"""
    if amt < .002:
        return img
    h, w = img.shape[:2]
    acc = np.zeros_like(img)
    for i in range(n):
        acc += shift(img, 0, 0, 1 + amt * i / (n - 1))
    acc /= n
    y, x = np.mgrid[:h, :w]
    r = np.hypot((x / w - .5) * 1.5, (y / h - .52) * 1.7)
    m = np.clip((r - .28) / .42, 0, 1).astype(np.float32)[..., None]
    return img * (1 - m) + acc * m


def move(img, f, q, k):
    """whips at the cuts, a push on every landing"""
    b, h = P.bt(f), img.shape[0]
    for c in P.WHIP:
        d = (b - c) * P.TB * 30                          # frames after the cut
        if -4 <= d < 0:
            u = (d + 4.5) / 4.5
            off, vel = -.42 * h * u ** 3, .42 * h * 3 * u ** 2 / 4.5
            return vblur(shift(img, 0, off, 1 + .10 * u ** 2), vel * 1.1)
        if 0 <= d < 7:
            u = max(0.0, 1 - (d + .5) / 7)
            off, vel = .30 * h * u ** 3.4, .30 * h * 3.4 * u ** 2.4 / 7
            return vblur(shift(img, 0, off, 1 + .06 * u ** 2), vel * 1.1)
    s, dx, dy, z = 1.0, 0.0, 0.0, (.004 if k[0] == "M" else .012)
    for c in P.FLASH:
        d = (b - c) * P.TB * 30
        if -3 <= d < 0:
            z += .05 * (d + 3.5)
        if 0 <= d < 14:
            z += .10 * math.exp(-d / 3.5)
    for p, c in P.KEEP.items():
        d = (b - c) * P.TB * 30
        if 0 <= d < 14:
            p_ = {44: 1.5, 45: 2.2, 22: 1.4, 36: 1.5, 38: 1.5}.get(p, .8)
            s += .011 * p_ * math.exp(-d / 3.2)
            dx += 5 * q * p_ * math.exp(-d / 3) * math.sin(d * 2.4)
            dy += 7 * q * p_ * math.exp(-d / 3) * math.cos(d * 2.1)
    if s != 1 or dx or dy:
        img = shift(img, dx, dy, s)
    return zoomblur(img, z)


def white(f):
    w = 0.0
    for c in P.FLASH:
        n = f - math.ceil(P.t_of(c) * P.FPS - 1e-6)       # frames since the first one of the new place
        if 0 <= n < 9:
            w = max(w, (1.0, .97, .74, .52, .34, .20, .11, .05, .02)[n])
    return w


GRADE = dict(meadow=(.95, 1.14, (1.0, 1.0, .98)), canyon=(1.0, 1.10, (1.02, 1.0, .96)), snow=(.86, 1.16, (.98, 1.0, 1.04)), moon=(1.25, 1.12, (.96, 1.0, 1.06)), blossom=(.74, 1.18, (1.02, .985, 1.0)),
             void=(1.05, 1.08, (1.0, 1.0, 1.0)), red=(1.10, 1.08, (1.0, 1.0, 1.0)))


def tone(x, kind):
    e, sat, bal = GRADE[kind]
    x = np.maximum(x * e, 0) * np.array(bal, np.float32)
    g = x @ np.array((.25, .65, .10), np.float32)
    x = np.maximum(g[..., None] + (x - g[..., None]) * sat, 0) * .72
    return np.clip((x * (2.51 * x + .03)) / (x * (2.43 * x + .59) + .14), 0, 1) ** (1 / 2.2)


APER = dict(A=34, B=20, C=14, D=14, E=12, F=20, H2=16, H3=16, X=8, T=0, Z=10, Y=9)
NAME = dict(B=("f1", 2.06, 9.0, 1.0), D=("f1", 2.06, 6.0, .8), E=("f1", 2.06, 7.0, .8), F=("f1", 2.06, 9.0, 1.1), H2=("g7", 1.42, 8.0, 1.0), H3=("f6", 1.75, 8.4, 1.0), Y=("e2", 2.06, 9.0, 1.3))


def frame(tag_, f, scale=1.0, words=True):
    b, t = P.bt(f), f / P.FPS
    a, z, M, fo, kind, foc, k = scene(tag_, f)
    w, h = int(round(1080 * scale)), int(round(1920 * scale))
    if a.shape[1] != w:
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC if w > a.shape[1] else cv2.INTER_AREA)
        z = cv2.resize(z, (w, h), interpolation=cv2.INTER_NEAREST)
    q = w / 1080
    home = P.SHOTS[k][3] == "home"
    D, c = rays(M, fo, w, h)
    al = np.clip(a[..., 3:4], 0, 1)
    sky = L.sky(kind, D, drift=t * .05).astype(np.float32) if kind != "void" else np.zeros((h, w, 3), np.float32) + .0012
    dist = np.where(z >= FAR * .98, 0, z) / c.astype(np.float32)
    rgb = np.maximum(a[..., :3], 0)
    if kind == "void":                                   # the light ends a few squares away
        if not home:
            rgb = rgb * np.exp(-np.maximum(0, dist - foc - 1.0) * .115)[..., None]
    else:
        hz = D[::4, ::4].copy()
        hz[..., 2] = np.maximum(.015, np.abs(hz[..., 2]) * .3)
        hz /= np.linalg.norm(hz, axis=-1, keepdims=True)
        fog = cv2.resize(L.sky(kind, hz, disc=2.0).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        T = np.exp(-L.SKY[kind]["fog"] * np.maximum(0, dist - 17))[..., None]
        rgb = rgb * T + fog * (1 - T) * al
    if home:                                             # the squares of the last move are softly lit (the picture knows its depth, so statues stay on top)
        p, u = F.ply(b, k)
        if u > 0 or p > 39:
            at = (np.asarray(M)[:3, 3] + D * dist[..., None]) @ S.rot(S.TILT)[:3, :3]
            m = F.GAME[p - 1]
            col = np.array(W.TURQ if p % 2 else W.EMBER, np.float32)
            for s_, on in ((m["a"], P.smooth(u * 2)), (m["b"], P.smooth((u - .85) * 6))):
                e = np.maximum(np.abs(at[..., 0] - P.sq(s_)[0]), np.abs(at[..., 1] - P.sq(s_)[1]))
                g = ((e < .5) & (np.abs(at[..., 2]) < .05)) * (.22 + .78 * np.clip((e - .30) / .2, 0, 1) ** 2)
                fade = .35 + .65 * math.exp(-max(0, b - P.KEEP[p]) / 3)
                rgb = rgb + (g * on * fade * dict(moon=.5, void=.45).get(kind, .85))[..., None].astype(np.float32) * col
    img = (rgb + sky * (1 - al)).astype(np.float32)
    if kind == "moon":                                   # the moon on the water glitters, but does not burn out
        img = np.where(img > 1, 1 + (img - 1) * .25, img)
    img = shafts(img, 1 - al * .85, M, fo, kind, w, h)
    zz = np.where(al[..., 0] < .5, FAR, z)
    ap = APER.get(k, 4.0)
    if k == "X":
        ap *= 1 - P.smooth((b - 44.9) / 1.2)
    if ap > .5:
        img = focus(img, zz, foc, ap, w)
    img = dust(img, zz, np.asarray(M), fo, kind, t)
    m = np.minimum(img, 5.0).astype(np.float32)          # the glow of everything bright
    hot = np.maximum(m - .75, 0)
    img = img + sum(cv2.GaussianBlur(hot if g < 3 else m, (0, 0), s_ * q) * u for g, (s_, u) in enumerate(((5, .22), (16, .18), (48, .15), (90, .028))))
    if k in NAME:
        sq, z0, cell, glow = NAME[k]
        at = next(x for ch, _, x in F.state(b, k)[0] if ch == "K") if z0 > 1.9 else P.sq(sq)
        tag(img, at + [0, 0, z0], M, fo, cell, q, glow, P.smooth((b - 55.0) / .8) if k == "Y" else 1.0)
    elif k == "X":                                       # above the bishop that mates, until the camera rises
        tag(img, P.sq("e7") + [.36, 0, 1.66], M, fo, 6.0, q, 1.4, P.smooth((b - 43.5) / .3) * (1 - P.smooth((b - 45.0) / .5)))
    elif k == "T":
        tag(img, P.sq("e2") + [0, -.80, 0], M, fo, 5.6, q, 1.6, P.smooth((b - 46.6) / .4), .74)
    elif home:
        p = next(x for ch, n, x in F.state(b, k)[0] if ch == "K")
        tag(img, (S.rot(S.TILT) @ np.r_[p + [0, -.78, 0], 1])[:3], M, fo, 5.2, q, .7, 1.0, .74)
    img = move(img, f, q, k)
    y, x = np.mgrid[:h, :w]
    v = 1 - .34 * np.clip(np.hypot((x / w - .5) * 1.25, (y / h - .5) * 1.25) - .30, 0, 1) ** 1.4
    img = img * v[..., None].astype(np.float32)
    if f < 15:                                           # the first picture is already half lit: no black start in the feed
        img = img * (.45 + .55 * P.smooth(t / .45))
    img = tone(img, kind).astype(np.float32)
    img = img + (.55 if home else .30) * (img - cv2.GaussianBlur(img, (0, 0), 1.3 * q))
    wh = white(f)
    if wh:
        img = img * (1 - wh) + np.array((.955, .95, .94), np.float32) * wh
    if words:
        subtitle(img, t, q)
        if P.t_of(44.6) <= t < P.t_of(51):
            u = P.out3((t - P.t_of(44.6)) / .25) * (1 - P.smooth((t - P.t_of(50.4)) / .2))
            boxed(img, "mate.", 96, 250, q, u)
        if k == "Y":
            u = P.smooth((t - P.t_of(56)) / .5)
            line(img, "the immortal game, 1851", 50, 500, 212, q, u)
            line(img, "the finish as it was published", 30, 400, 282, q, u * .75)
            line(img, "CamefromXegave", 36, 500, 346, q, u * .95)
    g = np.random.default_rng(f).normal(0, 1, (h, w)).astype(np.float32)
    lum = img.mean(2, keepdims=True)
    img = img + cv2.GaussianBlur(g, (0, 0), .7)[..., None] * (.020 * (1 - lum) + .006)
    if f > P.N - 5:
        img = img * (P.N - f) / 5
    return (np.clip(img, 0, 1) * 255 + .5).astype(np.uint8)


if __name__ == "__main__":
    arg = dict(a.split("=") for a in sys.argv[3:] if "=" in a)
    if sys.argv[1] == "still":
        sc = float(arg.get("scale", 1))
        ims = [frame(sys.argv[2], int(f), sc) for f in sys.argv[3].split(",")]
        n = int(arg.get("cols", len(ims)))
        cv2.imwrite(sys.argv[4], np.vstack([np.hstack(ims[i:i + n]) for i in range(0, len(ims), n)])[..., ::-1])
    else:
        out = Path(arg.get("out", P.OUT / f"{sys.argv[2]}_f"))
        out.mkdir(parents=True, exist_ok=True)
        a, z = (int(x) for x in arg.get("range", f"0-{P.N}").split("-"))
        for f in range(a, z, int(arg.get("step", 1))):
            p = out / f"{f:04d}.jpg"
            if not p.exists():
                cv2.imwrite(str(p)[:-4] + ".tmp.jpg", frame(sys.argv[2], f, float(arg.get("scale", 1)))[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 97])
                Path(str(p)[:-4] + ".tmp.jpg").rename(p)
