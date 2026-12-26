"""Disco chess set: solids of revolution (plus a cut-out knight) traced once with numba into light layers.

Every sprite keeps its normals as separate light layers (front light, rim left / right, light from the floor, sparkle), so the
renderer can relight each piece for every frame with the colours of the club. The white king has a gold crown and sunglasses
and is traced at YAWS angles so that he can really spin."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from numba import njit, prange
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "build/edits/disco-king/pieces_v10.npz"
PPU = 400                      # sprite pixels per tile at level 0
W, H = int(1.24 * PPU), int(1.72 * PPU)
BASE = (W / 2, H - 0.30 * PPU)  # where the centre of the foot sits in the sprite
ELEV = math.radians(33)
YAWS = 40
G = 500                        # profile grid cells per unit
TYPES = "PNBRQK"

# (radius, height) of the turned profile
_FOOT = [(0.0, 0.0), (.375, 0.0), (.392, .035), (.385, .085), (.335, .115), (.315, .135), (.325, .16), (.285, .20)]
PROFILE = {
    "P": _FOOT + [(.17, .30), (.125, .42), (.118, .47), (.215, .495), (.215, .525), (.13, .55)],
    "N": _FOOT + [(.255, .235), (.265, .27), (.20, .30), (0, .30)],
    "B": _FOOT + [(.18, .32), (.135, .48), (.122, .62), (.235, .65), (.235, .685), (.145, .71), (.20, .78), (.222, .86),
                  (.19, .965), (.11, 1.055), (.045, 1.10), (0, 1.11)],
    "R": _FOOT + [(.225, .30), (.20, .44), (.198, .56), (.285, .60), (.292, .64), (.292, .86), (.0, .86)],
    "Q": _FOOT + [(.19, .33), (.142, .52), (.13, .68), (.25, .71), (.25, .75), (.15, .775), (.165, .86), (.215, 1.0),
                  (.29, 1.14), (.245, 1.15), (.15, 1.125), (.09, 1.17), (0, 1.18)],
    "K": _FOOT + [(.20, .33), (.155, .50), (.145, .64), (.265, .67), (.265, .715), (.17, .74), (.188, .84), (.225, .98),
                  (.262, 1.11), (.262, 1.15), (.20, 1.165), (.13, 1.215), (.05, 1.24), (0, 1.245)],
}
HEIGHT = {"P": .80, "N": 1.10, "B": 1.20, "R": .90, "Q": 1.29, "K": 1.46}


def profile_grid(kind):
    """Signed distance (units) of the half profile, index [z, r], r from 0 to 1, z from -0.2 to 1.6."""
    pts = np.array(PROFILE[kind], float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    u = np.linspace(0, d[-1], 700)
    r, z = PchipInterpolator(d, pts[:, 0])(u), PchipInterpolator(d, pts[:, 1])(u)
    if kind == "P":            # round head
        a = np.linspace(-1.1, math.pi / 2, 60)
        r = np.r_[r, .185 * np.cos(a)]; z = np.r_[z, .625 + .185 * np.sin(a)]
    poly = np.r_[np.c_[r, z], [[0, z[-1]]], [[-.3, z[-1]]], [[-.3, 0]]]
    return _sd(poly, 1.5)[:, G // 2:].copy()


def _sd(poly, w):
    """exact signed distance from a filled polygon, drawn at 3x and smoothed so that no pixel steps show in the normals"""
    s = 3
    im = np.zeros((int(1.8 * G * s), int(w * G * s)), np.uint8)
    cv2.fillPoly(im, [np.round((poly + [.5, .2]) * G * s * 16).astype(np.int32)], 255, shift=4)
    inn = cv2.distanceTransform(im, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    out = cv2.distanceTransform(255 - im, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    d = cv2.GaussianBlur((out - inn).astype(np.float32) / (G * s), (0, 0), 7)
    return cv2.resize(d, (int(w * G), int(1.8 * G)), interpolation=cv2.INTER_AREA)


# horse head, side view, facing left (x, z)
HORSE = [(.20, .24), (.215, .40), (.225, .55), (.205, .70), (.155, .84), (.085, .945), (.035, .985), (.02, 1.075), (-.035, 1.01),
         (-.075, .955), (-.135, .90), (-.185, .815), (-.255, .725), (-.315, .655), (-.325, .595), (-.29, .55), (-.235, .55),
         (-.20, .585), (-.15, .605), (-.085, .615), (-.05, .585), (-.085, .52), (-.15, .44), (-.185, .35), (-.195, .24)]


def horse_grid():
    p = np.array(HORSE + HORSE[:1])
    q = []
    for i in range(len(p) - 1):          # Catmull-Rom through the points
        a, b, c, d = p[i - 1 if i else -2], p[i], p[i + 1], p[(i + 2) if i + 2 < len(p) else 1]
        for t in np.linspace(0, 1, 12, endpoint=False):
            q.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - 3 * c + d - a) * t ** 3))
    return _sd(np.array(q), 1.0)


@njit(cache=True)
def _samp(g, x, y):
    h, w = g.shape
    x = min(max(x, 0.0), w - 1.001); y = min(max(y, 0.0), h - 1.001)
    i, j = int(x), int(y); fx, fy = x - i, y - j
    return (g[j, i] * (1 - fx) + g[j, i + 1] * fx) * (1 - fy) + (g[j + 1, i] * (1 - fx) + g[j + 1, i + 1] * fx) * fy


@njit(cache=True)
def _box(x, y, z, a, b, c, r):
    qx, qy, qz = abs(x) - a + r, abs(y) - b + r, abs(z) - c + r
    return math.sqrt(max(qx, 0) ** 2 + max(qy, 0) ** 2 + max(qz, 0) ** 2) + min(max(qx, max(qy, qz)), 0.0) - r


@njit(cache=True)
def sdf(kind, shades, g, hg, x, y, z):
    """distance, material (0 body, 1 gold, 2 lens). y points away from the viewer."""
    r = math.sqrt(x * x + y * y)
    d = _samp(g, r * G, (z + .2) * G)
    m = 0
    if kind == 0:
        pass
    elif kind == 1:                       # knight
        s = _samp(hg, (x + .5) * G, (z + .2) * G)
        th = .155 - .16 * max(0.0, z - .55)      # thinner towards the ears
        q = abs(y) - th
        rr = .055
        a, b = s + rr, q + rr
        e = min(max(a, b), 0.0) + math.sqrt(max(a, 0.0) ** 2 + max(b, 0.0) ** 2) - rr
        ex = math.sqrt((x + .135) ** 2 + (z - .775) ** 2 + (abs(y) - th) ** 2) - .032   # eye
        d = min(d, e)
        if ex < d:
            d, m = ex, 1
        if x > .0 and .36 < z < .92:      # mane: soft grooves along the neck
            d += .009 * (.5 + .5 * math.sin(z * 60 + x * 22)) * min(1.0, max(0.0, s + .13) * 14) * min(1.0, x * 9)
    elif kind == 2:                       # bishop: slit + ball
        c, s = math.cos(.62), math.sin(.62)
        u, v = (x + .11) * c + (z - .90) * s, -(x + .11) * s + (z - .90) * c
        d = max(d, -_box(u, y, v, .17, .5, .018, .004))
        b = math.sqrt(r * r + (z - 1.135) ** 2) - .062
        if b < d:
            d, m = b, 1
    elif kind == 3:                       # rook: hollow + notches
        d = max(d, -(max(r - .19, .74 - z)))
        a = math.atan2(y, x + 1e-9) + .39
        k = a / (math.pi / 3); f = (k - math.floor(k) - .5) * (math.pi / 3)
        d = max(d, -(max(abs(f) * r - .062, .745 - z)))
    elif kind == 4:                       # queen: scalloped coronet + ball
        a = math.atan2(y, x + 1e-9)
        k = a / (math.pi / 4); f = (k - math.floor(k) - .5) * (math.pi / 4)
        cx, cy = r - .30, .30 * f
        d = max(d, -(math.sqrt(cx * cx * .6 + cy * cy + (z - 1.16) ** 2) - .072))
        b = math.sqrt(r * r + (z - 1.225) ** 2) - .068
        if b < d:
            d, m = b, 1
        if .70 < z < .76 and r > .2:
            m = 1
    else:                                 # king
        if z > 1.085 and r > .15 or (.665 < z < .725 and r > .2):
            m = 1
        c = min(_box(x, y, z - 1.345, .034, .034, .125, .012), _box(x, y, z - 1.36, .098, .034, .034, .012))
        if c < d:
            d, m = c, 1
        if shades:
            # glasses: two big lenses tilted a little upwards, bridge and arms
            ca, sa = math.cos(.30), math.sin(.30)
            yy, zz = y + .285, z - .965
            v, w = yy * ca + zz * sa, -yy * sa + zz * ca       # v along the lens axis, w up the lens
            for sg in (-1.0, 1.0):
                u = x - sg * .150
                # soft trapezoid (70s aviator): rounder outside, lower inside
                e = math.sqrt((u * .92) ** 2 + (w * 1.06 + .10 * u * sg) ** 2)
                cur = .10 * u * u + .06 * abs(x)                 # wrap round the head
                le = max(e - .118, abs(v - cur) - .012)
                fr = math.sqrt((e - .124) ** 2 + (v - cur) ** 2) - .0215
                if le < d:
                    d, m = le, 2
                if fr < d:
                    d, m = fr, 1
                arm = _box(x - sg * .262, y + .13, z - .985, .014, .15, .016, .006)
                if arm < d:
                    d, m = arm, 1
            br = _box(x, v - .004, w - .030, .045, .013, .014, .006)
            if br < d:
                d, m = br, 1
    return d, m


@njit(cache=True)
def _pixel(res, kind, shades, g, hg, cy, sy, X, Yv, ce, se):
    # view basis: right (1,0,0), up (0,se,ce), towards the viewer (0,-ce,se)
    oy, oz = Yv * se - ce * 2.2, Yv * ce + se * 2.2
    t, hit, m, qx, qy, pz = 0.0, False, 0, 0.0, 0.0, 0.0
    for _ in range(140):
        py = oy + ce * t
        pz = oz - se * t
        qx = X * cy + py * sy
        qy = -X * sy + py * cy
        d, m = sdf(kind, shades, g, hg, qx, qy, pz)
        if d < .0007:
            hit = True
            break
        t += d * .8
        if t > 4.4:
            break
    if not hit:
        return
    e = .0035
    dx = sdf(kind, shades, g, hg, qx + e, qy, pz)[0] - sdf(kind, shades, g, hg, qx - e, qy, pz)[0]
    dy = sdf(kind, shades, g, hg, qx, qy + e, pz)[0] - sdf(kind, shades, g, hg, qx, qy - e, pz)[0]
    dz = sdf(kind, shades, g, hg, qx, qy, pz + e)[0] - sdf(kind, shades, g, hg, qx, qy, pz - e)[0]
    n = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9
    nx, ny, nz = dx / n, dy / n, dz / n
    ao = 0.0
    for k in range(1, 6):
        s = .035 * k
        ao += max(0.0, s - sdf(kind, shades, g, hg, qx + nx * s, qy + ny * s, pz + nz * s)[0]) / (k * .8)
    wx, wy = nx * cy - ny * sy, nx * sy + ny * cy
    res[0] = 1
    res[1] = wx
    res[2] = wy * se + nz * ce
    res[3] = -wy * ce + nz * se
    res[4] = m
    res[5] = max(0.0, 1 - ao * 3.0)
    res[6] = pz


@njit(cache=True, parallel=True)
def trace(kind, shades, g, hg, yaw, w, h, ppu, bx, by, elev):
    """alpha, view-space normal, material, ambient occlusion, height"""
    out = np.zeros((h, w, 7), np.float32)
    ce, se = math.cos(elev), math.sin(elev)
    cy, sy = math.cos(yaw), math.sin(yaw)
    for j in prange(h):
        for i in range(w):
            _pixel(out[j, i], kind, shades, g, hg, cy, sy, (i + .5 - bx) / ppu, (by - j - .5) / ppu, ce, se)
    return out


GOLD = np.array([1.0, .70, .22], np.float32)


def layers(o, white):
    """traced buffer (2x) -> premultiplied light layers, 8 channels at 1x: front rgb, rimL, rimR, floor, sparkle, alpha"""
    a = o[..., 0]
    n = o[..., 1:4]
    m, ao, z = o[..., 4], o[..., 5], o[..., 6]
    nx, ny, nz = n[..., 0], n[..., 1], n[..., 2]
    key = np.clip(nx * -.42 + ny * .58 + nz * .70, 0, 1)
    fill = np.clip(nx * .5 + ny * .1 + nz * .55, 0, 1)
    fres = np.clip(1 - nz, 0, 1)
    body = np.array([.97, .93, .86] if white else [.095, .085, .125], np.float32)
    alb = np.repeat(body[None, None], a.shape[0], 0).repeat(a.shape[1], 1)
    gold = (m == 1) * 1.0
    gc = GOLD if white else np.array([.17, .155, .22], np.float32)     # dark gunmetal on the black set
    alb = alb * (1 - gold[..., None]) + gc * gold[..., None]
    lens = (m == 2) * 1.0
    alb = alb * (1 - lens[..., None]) + np.array([.10, .03, .12], np.float32) * lens[..., None]
    lit = (.20 + .72 * key ** 1.15 + .20 * fill) * (.35 + .65 * ao)
    front = alb * lit[..., None]
    # a darker edge on white pieces keeps them apart from a bright floor
    if white:
        front *= (1 - .50 * np.clip((fres - .62) / .38, 0, 1) ** 1.5)[..., None]
    e = fres ** (2.2 if white else 1.55) * (.5 + .5 * ao)
    rl = e * np.clip(-nx * 1.25 + .22 * ny + .05, 0, 1)
    rr = e * np.clip(nx * 1.25 + .22 * ny + .05, 0, 1)
    under = np.clip(-ny * .9 + .28, 0, 1) * np.exp(-np.clip(z, 0, 2) * 2.6) * (.4 + .6 * ao)

    def spec(lx, ly, lz, p):
        v = np.array([lx, ly, lz + 1.0]); v /= np.linalg.norm(v)
        return np.clip(nx * v[0] + ny * v[1] + nz * v[2], 0, 1) ** p
    gl = 1 + (1.2 if white else .3) * gold + 1.2 * lens
    sp = (spec(-.55, .75, .35, 70) + .55 * spec(.7, .6, .3, 90) + .30 * spec(-.1, .95, .2, 30)) * gl * (.75 if white else .85)
    if white:
        rl, rr = rl * .62, rr * .62
    # gradient reflection across the lenses
    front += (lens * np.clip((1.04 - z) / .20, 0, 1) ** 1.3)[..., None] * np.array([1.0, .30, .36], np.float32) * .85
    out = np.dstack([front, rl, rr, under, sp, np.ones_like(a)]).astype(np.float32) * a[..., None]
    return cv2.resize(out[..., :4], (out.shape[1] // 2, out.shape[0] // 2), interpolation=cv2.INTER_AREA), \
        cv2.resize(out[..., 4:], (out.shape[1] // 2, out.shape[0] // 2), interpolation=cv2.INTER_AREA)


def build():
    hg = horse_grid()
    store = {}
    for k, ch in enumerate(TYPES):
        g = profile_grid(ch)
        yaw = {"N": .30}.get(ch, 0.0)
        o = trace(k, False, g, hg, yaw, W * 2, H * 2, PPU * 2, BASE[0] * 2, BASE[1] * 2, ELEV)
        for white in (True, False):
            if ch == "K" and white:
                continue
            store[("w" if white else "b") + ch] = np.dstack(layers(o, white)).astype(np.float16)
        if ch == "K":
            fr = []
            for i in range(YAWS):
                o = trace(k, True, g, hg, 2 * math.pi * i / YAWS, W * 2, H * 2, PPU * 2, BASE[0] * 2, BASE[1] * 2, ELEV)
                fr.append(np.dstack(layers(o, True)).astype(np.float16))
            store["wK"] = np.stack(fr)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **store)


class Set:
    """mip levels of every sprite: get(name, yaw, px_per_tile) -> (array HxWx8 float32, px per tile of that level)"""
    LEVELS = (1.0, .5, .36, .26)

    def __init__(self):
        if not CACHE.exists():
            build()
        raw = np.load(CACHE)
        self.s = {}
        for n in raw.files:
            a = raw[n].astype(np.float32)
            a = a if a.ndim == 4 else a[None]
            self.s[n] = []
            for lv in self.LEVELS:
                if lv == 1.0:
                    self.s[n].append(list(a))
                    continue
                sz = (int(round(W * lv)), int(round(H * lv)))
                self.s[n].append([np.dstack([cv2.resize(x[..., :4], sz, interpolation=cv2.INTER_AREA),
                                             cv2.resize(x[..., 4:], sz, interpolation=cv2.INTER_AREA)]) for x in a])

    def get(self, name, yaw, ppt):
        lv = 0
        for i, s in enumerate(self.LEVELS):
            if s * PPU >= ppt * .97:
                lv = i
        fr = self.s[name][lv]
        a = fr[int(round(yaw / (2 * math.pi) * len(fr))) % len(fr)]
        return a, a.shape[1] / W


if __name__ == "__main__":
    import time
    t = time.time(); build(); print("built", round(time.time() - t, 1), "s")
    s = Set()
    rows = []
    for col in "wb":
        r = []
        for ch in "PNBRQK":
            a, _ = s.get(col + ch, 0, 400)
            bg = np.full(a.shape[:2] + (3,), (.55, .22, .06) if col == "w" else (.7, .42, .12), np.float32)
            rgb = a[..., :3] + a[..., 3:4] * np.array([1, .2, .6]) + a[..., 4:5] * np.array([.2, .8, 1.]) + \
                a[..., 5:6] * np.array([1, .5, .1]) * .5 + a[..., 6:7] * .8
            r.append(bg * (1 - a[..., 7:8]) + rgb)
        rows.append(np.hstack(r))
    r = [np.full((H, W, 3), .15, np.float32) * (1 - s.get("wK", i * 2 * math.pi / 6, 400)[0][..., 7:8]) + s.get("wK", i * 2 * math.pi / 6, 400)[0][..., :3] +
         s.get("wK", i * 2 * math.pi / 6, 400)[0][..., 6:7] * .8 for i in range(6)]
    rows.append(np.hstack(r))
    im = np.clip(np.vstack(rows), 0, 1)[..., ::-1]
    cv2.imwrite(str(ROOT / "build/edits/disco-king/pieces.png"), cv2.resize((im * 255).astype(np.uint8), None, fx=.62, fy=.62, interpolation=cv2.INTER_AREA))
