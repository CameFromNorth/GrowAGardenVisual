"""Ink on paper: noise, screentone, focus/speed lines, brush lettering, and the inking of solid.py renders.

All drawings are float32 coverage maps in 0..1: K = black ink, T = tone level (turned into dots at the final size),
W = white ink on top, C = red ink.  `Art` keeps them apart so a panel can draw itself: lines, then blacks, then tone.
"""
import math

import cv2
import numpy as np

PITCH = 9.0                                           # screentone pitch in final pixels
PAPER = np.array([250, 249, 246], np.float32)         # RGB
INK = np.array([14, 13, 16], np.float32)
RED = np.array([214, 20, 32], np.float32)


# ---------------------------------------------------------------- noise
def rng(seed):
    return np.random.default_rng(seed)


def vnoise(h, w, cell, seed=0, oct=1):
    """smooth value noise in -1..1, feature size `cell` px (number or (cy, cx))"""
    r, out, amp, tot = rng(seed), 0, 1.0, 0
    cy, cx = (cell, cell) if np.isscalar(cell) else cell
    for _ in range(oct):
        gh, gw = int(math.ceil(h / cy)) + 3, int(math.ceil(w / cx)) + 3
        g = r.uniform(-1, 1, (gh, gw)).astype(np.float32)
        oy, ox = r.uniform(0, 1, 2)
        yy = (np.arange(h) / cy + 1 + oy * .9).astype(np.float32)
        xx = (np.arange(w) / cx + 1 + ox * .9).astype(np.float32)
        out = out + amp * cv2.remap(g, np.broadcast_to(xx[None], (h, w)).copy(), np.broadcast_to(yy[:, None], (h, w)).copy(), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        tot += amp
        amp *= .5
        cy, cx = max(1.5, cy / 2), max(1.5, cx / 2)
    return np.clip(out / tot * 1.15, -1, 1)


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def warp(a, amp, cell, seed):
    """hand wobble: displace an image by smooth noise (px)"""
    h, w = a.shape[:2]
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(a, X + amp * vnoise(h, w, cell, seed), Y + amp * vnoise(h, w, cell, seed + 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- screentone
def dots(level, pitch=PITCH, angle=45, ox=0.0, oy=0.0):
    """tone level (0..1 ink share, any smooth map at final size) -> round dots, inverted to white dots above ~.55"""
    h, w = level.shape
    a = math.radians(angle)
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32) + ox, np.arange(h, dtype=np.float32) + oy)
    u, v = (X * math.cos(a) + Y * math.sin(a)) / pitch, (-X * math.sin(a) + Y * math.cos(a)) / pitch
    fu, fv = u - np.floor(u) - .5, v - np.floor(v) - .5
    d = np.sqrt(fu * fu + fv * fv) * pitch            # px from the dot centre
    gu, gv = u - np.round(u), v - np.round(v)
    d2 = np.sqrt(gu * gu + gv * gv) * pitch           # px from the hole centre
    L = np.clip(level, 0, 1)
    r1 = np.sqrt(L / math.pi) * pitch
    r2 = np.sqrt((1 - L) / math.pi) * pitch
    a1 = np.clip(r1 - d + .5, 0, 1) * (L > .012)
    a2 = 1 - np.clip(r2 - d2 + .5, 0, 1) * (L < .988)
    k = ss(.50, .56, L)
    return (a1 * (1 - k) + a2 * k).astype(np.float32)


# ---------------------------------------------------------------- pen and brush marks (final-size maps)
def focus_lines(h, w, cx, cy, r0, r1, n=160, seed=0, width=(1.5, 9), aspect=1.0, jitter=.35, cluster=.5, scale=3):
    """lines rushing to (cx, cy): wedges, wide outside, needle-thin at their inner end (r0..r0*(1+jitter))"""
    r = rng(seed)
    im = np.zeros((h, w), np.uint8)
    S = 1 << 4
    ang = np.sort(r.uniform(0, 2 * np.pi, n))
    if cluster:                                       # bundles of lines instead of an even comb
        c = r.uniform(0, 2 * np.pi, max(3, n // 9))
        k = r.random(n) < cluster
        ang[k] = r.choice(c, k.sum()) + r.normal(0, .035, k.sum())
    for a in ang:
        ri = r0 * (1 + jitter * r.uniform(-.2, 1) + (.5 * jitter if r.random() < .15 else 0))
        wd = r.uniform(*width) * (1.0 if r.random() < .8 else 1.7)
        ca, sa = math.cos(a), math.sin(a) * aspect
        p0 = (cx + ri * ca, cy + ri * sa)
        p1 = (cx + r1 * ca, cy + r1 * sa)
        q = math.hypot(ca, sa)
        nx, ny = -sa / q * wd / 2 * r1 / max(r1, 1) , ca / q * wd / 2
        poly = np.array([p0, (p1[0] + nx, p1[1] + ny), (p1[0] - nx, p1[1] - ny)])
        cv2.fillPoly(im, [np.round(poly * S).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return im.astype(np.float32) / 255


def speed_lines(h, w, angle, n=90, seed=0, width=(1.2, 7), length=(.35, 1.1), pad=.2):
    """parallel lines, tapered at both ends, along `angle` (deg)"""
    r = rng(seed)
    im = np.zeros((h, w), np.uint8)
    a = math.radians(angle)
    ux, uy = math.cos(a), math.sin(a)
    D = math.hypot(h, w)
    for _ in range(n):
        o = r.uniform(-.55, .55) * D
        L = r.uniform(*length) * D
        s = r.uniform(-.6, .6) * D
        wd = r.uniform(*width) * (1 if r.random() < .85 else 1.8)
        c = (w / 2 - uy * o + ux * s, h / 2 + ux * o + uy * s)
        p = np.array([(c[0] - ux * L / 2, c[1] - uy * L / 2), (c[0] - uy * wd / 2 - ux * L * .1, c[1] + ux * wd / 2 - uy * L * .1),
                      (c[0] + ux * L / 2, c[1] + uy * L / 2), (c[0] + uy * wd / 2 - ux * L * .1, c[1] - ux * wd / 2 - uy * L * .1)])
        cv2.fillPoly(im, [np.round(p * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return im.astype(np.float32) / 255


def flash(h, w, cx, cy, r0, spikes=64, seed=0, depth=.45, aspect=1.0, fine=2):
    """solid black field with a spiky white burst around (cx, cy): 1 = black"""
    r = rng(seed)
    n = spikes * 2
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + r.normal(0, .25 * np.pi / spikes, n)
    rad = np.where(np.arange(n) % 2 == 0, 1.0, 1 + depth * r.uniform(.3, 1.6, n)) * r0 * (1 + .07 * r.normal(size=n))
    k = r.random(n) < .12
    rad[k & (np.arange(n) % 2 == 1)] *= 1.7
    p = np.c_[cx + rad * np.cos(ang), cy + rad * np.sin(ang) * aspect]
    im = np.full((h, w), 255, np.uint8)
    cv2.fillPoly(im, [np.round(p * 16).astype(np.int32)], 0, cv2.LINE_AA, 4)
    # loose white needles outside the burst, loose black ones inside
    out = im.astype(np.float32) / 255
    for i in range(fine):
        nd = focus_lines(h, w, cx, cy, r0 * 1.05, r0 * 1.05 * (1.9 + .5 * i), n=spikes, seed=seed + 7 + i, width=(1, 3.5), aspect=aspect, jitter=.1, cluster=.3)
        out = out * (1 - nd * .0) if i else out
    return out


def splatter(h, w, seed=0, n=60, big=9, box=None):
    """ink drops"""
    r = rng(seed)
    im = np.zeros((h, w), np.uint8)
    x0, y0, x1, y1 = box or (0, 0, w, h)
    for _ in range(n):
        x, y = r.uniform(x0, x1), r.uniform(y0, y1)
        q = big * r.power(.35) * .6 + .6
        q = min(big, r.exponential(big * .22) + .7)
        e = r.uniform(.7, 1.0)
        cv2.ellipse(im, (int(x * 16), int(y * 16)), (int(q * 16), int(q * e * 16)), r.uniform(0, 180), 0, 360, 255, -1, cv2.LINE_AA, 4)
    return warp(im.astype(np.float32) / 255, 1.2, 9, seed + 3)


def rough(mask, amp=1.6, cell=7, seed=0, dry=0.0, ang=0.0, soft=1.0):
    """turn a clean shape into brushed ink: ragged edge, optional dry-brush streaks along `ang` (deg)"""
    h, w = mask.shape
    m = cv2.GaussianBlur(mask, (0, 0), max(.6, amp * .8))
    n = .62 * vnoise(h, w, cell, seed, 2) + .38 * vnoise(h, w, cell * 3.2, seed + 5)
    e = m + n * .30 * min(1.0, amp / 1.6)
    out = ss(.5 - .20 / soft, .5 + .20 / soft, e)
    if dry:
        a = math.radians(ang)
        D = int(math.hypot(h, w)) + 8
        st = vnoise(D, D, (2.6, 150), seed + 11) * .7 + vnoise(D, D, (6.5, 260), seed + 12) * .5
        M = cv2.getRotationMatrix2D((D / 2, D / 2), -math.degrees(a), 1)
        M[0, 2] += w / 2 - D / 2
        M[1, 2] += h / 2 - D / 2
        st = cv2.warpAffine(st, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        reg = vnoise(h, w, 90, seed + 21)
        out = out * (1 - ss(1.05 - dry, 1.25 - dry, st * 1.0 + reg * .45 + .35))
    return out.astype(np.float32)


# ---------------------------------------------------------------- drawing container
class Art:
    """K ink lines+blacks, L line work only, T tone level, W white ink, C red; all final-size float maps"""

    def __init__(s, h, w):
        s.h, s.w = h, w
        s.K = np.zeros((h, w), np.float32)
        s.L = np.zeros((h, w), np.float32)
        s.T = np.zeros((h, w), np.float32)
        s.C = np.zeros((h, w), np.float32)

    def rgb(s, pitch=PITCH, ox=0, oy=0, angle=45):
        t = dots(s.T, pitch, angle, ox, oy)
        k = np.maximum(s.K, t)[..., None]
        im = PAPER * (1 - k) + INK * k
        c = s.C[..., None]
        return im * (1 - c) + RED * c


# ---------------------------------------------------------------- inking a render
def _down(a, k):
    return a if k == 1 else cv2.resize(a, (a.shape[1] // k, a.shape[0] // k), interpolation=cv2.INTER_AREA)


def _spread(edge, val):
    """for every pixel: distance to the nearest edge pixel and that pixel's value"""
    d, lab = cv2.distanceTransformWithLabels((~edge).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    m = np.zeros(lab.max() + 1, np.float32)
    m[lab[edge]] = val[edge]
    return d, m[lab]


KN_MARKS = [                                          # pen strokes on the knight, side view: points, widths at the points (units)
    ([(-.215, .884), (-.176, .916), (-.122, .902)], (.006, .012, .003)),
    ([(-.343, .650), (-.322, .672), (-.303, .655)], (.006, .014, .005)),
    ([(-.366, .600), (-.310, .590), (-.252, .614)], (.009, .008, .002)),
    ([(-.088, .598), (-.032, .655), (-.010, .740), (-.036, .822)], (.004, .014, .011, .002)),
    ([(-.306, .738), (-.246, .826)], (.002, .008)),
    ([(-.114, 1.120), (-.110, 1.050)], (.010, .002)),
    ([(-.058, .540), (-.016, .440), (-.030, .330)], (.002, .011, .002)),
    ([(.060, 1.040), (.022, .970), (-.006, .880)], (.022, .013, .002)),
    ([(.140, .965), (.082, .890), (.044, .795)], (.024, .014, .002)),
    ([(.200, .880), (.130, .802), (.084, .705)], (.026, .015, .002)),
    ([(.236, .775), (.162, .700), (.112, .600)], (.026, .015, .002)),
    ([(.258, .662), (.178, .590), (.128, .490)], (.026, .015, .002)),
    ([(.262, .545), (.184, .478), (.138, .390)], (.026, .014, .002)),
    ([(.256, .430), (.186, .372), (.150, .310)], (.022, .012, .002)),
]


def knight_marks(X, Y, mul=1.0):
    """signed distance (units, negative = ink) to the knight's pen strokes and eye"""
    d = np.full(X.shape, 9., np.float32)
    for pts, wd in KN_MARKS:
        a = np.array(pts, float)
        t = np.linspace(0, len(a) - 1, 9)
        if len(a) > 2:                                # quadratic-ish smoothing
            c = np.array([np.interp(t, range(len(a)), a[:, 0]), np.interp(t, range(len(a)), a[:, 1])]).T
            c[1:-1] = .25 * c[:-2] + .5 * c[1:-1] + .25 * c[2:]
        else:
            c = np.array([np.interp(t, range(len(a)), a[:, 0]), np.interp(t, range(len(a)), a[:, 1])]).T
        w = np.interp(t, range(len(a)), wd) * .5 * mul
        for (x0, y0), (x1, y1), w0, w1 in zip(c[:-1], c[1:], w[:-1], w[1:]):
            ex, ey = x1 - x0, y1 - y0
            h = np.clip(((X - x0) * ex + (Y - y0) * ey) / (ex * ex + ey * ey + 1e-12), 0, 1)
            d = np.minimum(d, np.hypot(X - x0 - ex * h, Y - y0 - ey * h) - (w0 + (w1 - w0) * h))
    # eye: almond, leaning along the head
    ca, sa = math.cos(.62), math.sin(.62)
    u, v = (X + .176) * ca + (Y - .870) * sa, -(X + .176) * sa + (Y - .870) * ca
    m = .85 + .15 * mul
    e = (np.sqrt((u / (.036 * m)) ** 2 + (v / (.0175 * m)) ** 2) - 1) * .0175 * m
    spark = np.hypot(u + .006, v - .006) - .0062 * m
    return np.minimum(d, np.maximum(e, -spark))


def ink_scene(g, k=2, seed=0, line=5.0, crease=2.3, hatch=9.0, halo=3.5, board=True, tone_sq=.36, white_tone=.30, black_hi=.62, shadow="black",
              lift_dark=0.0, fog=None, wob=1.0, rim=True, hl_feather=.30, boil=0, floor_ink=2.0, neg=False, mark=1.0, crease_b=None, crown_b=1.0, kn_hi=True, tone_floor_fn=None):
    """G-buffers rendered at k x final size -> Art at final size.
    neg = scratchboard: white lines on black (the splash pages)."""
    H, W = g["depth"].shape
    idm, dep, n, p, sh = g["id"], g["depth"], g["n"], g["p"], g["sh"]
    obj = idm >= 0
    fl = idm == -1
    white = g["white"][np.where(obj, idm, -1)] & obj
    black = obj & ~white
    nl = (n * g["L"]).sum(-1)
    lit = np.where(sh > 0, np.minimum(nl, -.05), nl)
    view = g["p"] - g["eye"]
    view = view / np.maximum(1e-6, np.linalg.norm(view, axis=-1, keepdims=True)) if not g["ortho"] else np.broadcast_to(g["fw"], p.shape)
    facing = np.clip(-(n * view).sum(-1), 0, 1)
    ppu = g["fx"] / np.maximum(dep, .05) if not g["ortho"] else np.full_like(dep, g["fx"])                       # hi-res px per unit
    # --- edges
    sil = np.zeros((H, W), bool)
    cre = np.zeros((H, W), bool)
    for ax in (0, 1):
        a = [slice(None)] * 2
        b = [slice(None)] * 2
        a[ax], b[ax] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        ida, idb = idm[a], idm[b]
        any_o = (ida >= 0) | (idb >= 0)
        dz = np.abs(dep[a] - dep[b])
        jump = dz > .035 + .012 * np.minimum(dep[a], dep[b]) * 0 + 6 * np.minimum(dep[a], dep[b]) / g["fx"] / np.maximum(.08, np.minimum(facing[a], facing[b]))
        s_ = any_o & ((ida != idb) | jump)
        nd = (n[a] * n[b]).sum(-1)
        c_ = (ida >= 0) & (ida == idb) & ~s_ & (nd < .90)
        sil[a] |= s_
        cre[a] |= c_
    # --- line weight: heavier away from the light, uneven like a G-pen
    zref = np.median(dep[obj]) if obj.any() else 1
    scale = np.clip((zref / np.maximum(dep, .05)) ** .55, .55, 1.5) if not g["ortho"] else np.ones_like(dep)
    val = np.where(obj, .72 + .55 * ss(.35, -.55, nl), .85) * np.where(obj, scale, 1)
    val = cv2.blur(val.astype(np.float32), (3, 3))
    ds, vs = _spread(sil, val) if sil.any() else (np.full((H, W), 1e6, np.float32), np.ones((H, W), np.float32))
    dc, vc = _spread(cre, val) if cre.any() else (np.full((H, W), 1e6, np.float32), np.ones((H, W), np.float32))
    nz = vnoise(H, W, 46 * k, seed + 100 * boil)
    nz2 = vnoise(H, W, 17 * k, seed + 1 + 100 * boil)
    wS = line * k * .5 * vs * (1 + .22 * nz + .12 * nz2)
    wC = crease * k * .5 * vc * (1 + .45 * nz + .2 * nz2) * ss(-1.02, -.55, nz2 + .15)
    aa = .7 * k * .5
    lines = np.maximum(ss(aa, -aa, ds - wS), ss(aa, -aa, dc - wC) * obj)
    # --- hatching coordinate: rings that follow the turned form
    r = np.zeros((H, W), np.float32)
    hy = np.zeros((H, W), np.float32)
    phi = np.zeros((H, W), np.float32)
    kn = np.zeros((H, W), bool)
    for i in range(len(g["px"])):
        m = idm == i
        if not m.any():
            continue
        dx, dz_ = p[..., 0][m] - g["px"][i], p[..., 2][m] - g["pz"][i]
        r[m] = np.hypot(dx, dz_)
        hy[m] = p[..., 1][m] - g["lift"][i]
        phi[m] = np.arctan2(dz_, dx)
        kn[m] = g["kinds"][i] in (2, 8)
    q = hy + .85 * r + .035 * np.sin(phi * 1.0 + 1)
    q = np.where(kn, hy * .8 + (p[..., 0] - np.where(obj, g["px"][np.where(obj, idm, 0)], 0)) * .62 + .85 * r * 0, q)
    pu = np.where(obj, ppu, 1)
    f = pu / (hatch * k)
    f = 2.0 ** (np.round(np.log2(np.maximum(f, .5)) * 2) / 2)                          # constant spacing per object band
    hc = q * f + .16 * vnoise(H, W, 60 * k, seed + 9 + 100 * boil)
    li = np.floor(hc)
    fr = np.abs(hc - li - .5)
    r_ = rng(seed + 31 + boil)
    jt = r_.uniform(-1, 1, 4096).astype(np.float32)[(li.astype(np.int64) * 7 + np.where(obj, idm, 0) * 131) & 4095]
    # --- white pieces: paper, feathered shade, tone on the dark side
    sh_edge = .30 + .16 * jt
    Tn = np.clip((sh_edge - lit) / .62, 0, 1)                                         # 0 at the feather tips, 1 deep in shade
    ha_w = ss(.06, -.06, fr - .40 * Tn ** 1.15) * (Tn > .02)
    deep = ss(-.42, -.60, np.where(sh > 0, -.30 + .8 * np.minimum(nl, 0), nl) + .06 * jt)
    kw = np.maximum(ha_w, deep) * white
    tone = np.where(white, white_tone * ss(.12, -.10, lit + .05 * nz2), 0)
    # --- black pieces: solid, one feathered highlight, a rim light on the dark side
    hv = g["L"] - (view if not g["ortho"] else g["fw"])
    hv = hv / np.linalg.norm(hv, axis=-1, keepdims=True)
    spec = np.clip((n * hv).sum(-1), 0, 1)
    spec = np.where(sh > 0, 0, spec)
    hi0 = black_hi + (1 - black_hi) * .42                                             # where the light is solid white
    Tb = np.clip((spec - (hi0 - hl_feather * (1 - hi0) - .10 * (jt * .5 + .5))) / (.13 + .5 * (1 - hi0)), 0, 1)
    hl = np.where(Tb >= 1, 1, ss(.06, -.06, fr - .5 * Tb ** 1.1) * (Tb > .03))
    if not kn_hi:
        hl = np.where(kn, 0, hl)
    kb = black * (1 - hl)
    if rim:
        side = (n * g["rt"]).sum(-1)                                                  # right side of every form
        rm = ss(.40, .30, facing) * ss(.12, .22, facing) * ss(.25, .55, side + .1 * nz) * (nl < .35)
        kb = kb * (1 - rm * ss(-.75, -.45, nz2 + .3 * nz))
    ink = np.maximum(kw, kb)
    rad = np.zeros((H, W), np.float32)                                               # outward component of the normal
    m = obj
    idx = np.where(obj, idm, 0)
    dx, dz_ = p[..., 0] - g["px"][idx], p[..., 2] - g["pz"][idx]
    rr = np.maximum(np.hypot(dx, dz_), 1e-4)
    rad = (n[..., 0] * dx + n[..., 2] * dz_) / rr
    kd = g["kinds"][idx]
    ly_ = p[..., 1] - g["lift"][idx]
    inner = obj & (((kd == 4) & (ly_ > .95) & ((rad < -.3) | ((n[..., 1] > .9) & (ly_ < 1.06))))
                   | ((kd == 10) & (ly_ > .66) & ((rad < -.3) | ((n[..., 1] > .9) & (ly_ < .74))))
                   | ((kd == 11) & (ly_ > .74) & (rr < .31) & ((rad < -.2) | (n[..., 1] > .55)) & (ly_ < .86)))
    ink = np.where(inner, np.where(white, 1.0, crown_b), ink)
    # creases inside black shapes are cut in white
    ink = np.where(black, ink * (1 - ss(aa, -aa, dc - wC * (.85 if crease_b is None else crease_b / crease)) * ss(-.9, -.4, nz2 + .2)), np.maximum(ink, lines))
    ink = np.where(~obj, np.maximum(ink, lines), ink)
    # occlusion contours inside / between black pieces: white line on the far side
    if black.any():
        both = black & (ds < line * k * .42)
        ink = np.where(both, 1.0 * (ds < wS * .55), ink)
    # --- floor: board squares in tone, cast shadows
    fk = np.zeros((H, W), np.float32)
    if fl.any():
        x, z = p[..., 0], p[..., 2]
        onb = fl & (x > 0) & (x < 8) & (z > 0) & (z < 8)
        ix, iz = np.floor(x).astype(int), np.floor(z).astype(int)
        dark = ((ix + iz) % 2 == 0) & onb
        far = np.ones((H, W), np.float32) if fog is None else ss(fog[1], fog[0], dep)
        if board:
            tone = np.where(dark, tone_sq * far, tone)
            ex = np.minimum(np.abs(x - np.round(x)), 9) * ppu
            ez = np.minimum(np.abs(z - np.round(z)), 9) * ppu * np.clip(facing, .05, 1)
            ln = np.maximum(ss(1.0, -.2, ex - floor_ink * k * .5 * scale), ss(1.0, -.2, ez - floor_ink * k * .5 * scale))
            brd = np.maximum(ss(0, .02, x) * ss(8.0, 7.98, x), 0)
            fk = np.maximum(fk, ln * onb * far)
            edge = np.minimum(np.minimum(np.abs(x), np.abs(x - 8)), np.minimum(np.abs(z), np.abs(z - 8))) * ppu
            fk = np.maximum(fk, ss(1, -.5, edge - 3.2 * k * scale * .5) * fl * (x > -.05) * (x < 8.05) * (z > -.05) * (z < 8.05))
        shw = sh * fl
        if shadow == "black":
            fk = np.maximum(fk, ss(.35, .65, cv2.GaussianBlur(shw, (0, 0), .8 * k)))
        elif shadow == "hatch":
            X, Y = np.meshgrid(np.arange(W), np.arange(H))
            hs = (X * .45 + Y) / (hatch * k * .72) + .3 * nz
            soft = cv2.GaussianBlur(shw, (0, 0), 5 * k)
            fk = np.maximum(fk, ss(.10, -.10, np.abs(hs - np.floor(hs) - .5) - .40 * ss(.25, .75, soft)) * (soft > .2))
        ink = np.where(fl, np.maximum(ink, fk), ink)
    # --- the knight's eye, nostril, jaw and mane
    for i in range(len(g["px"])):
        if g["kinds"][i] not in (2, 8):
            continue
        m = idm == i
        if not m.any():
            continue
        v = p[m] - np.array([g["px"][i], g["lift"][i], g["pz"][i]])
        c, s_ = math.cos(g["rot"][i]), math.sin(g["rot"][i])
        lx, lz, ly = v[:, 0] * c + v[:, 2] * s_, -v[:, 0] * s_ + v[:, 2] * c, v[:, 1]
        nzl = -n[m][:, 0] * s_ + n[m][:, 2] * c
        for a_, (ta) in enumerate(g["tilt"][i]):
            if ta:
                ct, st = math.cos(ta), math.sin(ta)
                h = ly - .7
                if a_ == 0:
                    lx, h = lx * ct + h * st, -lx * st + h * ct
                else:
                    lz, h = lz * ct + h * st, -lz * st + h * ct
                ly = h + .7
        import print_solid as solid
        y0, sc = solid.FE[g["kinds"][i]][:2]
        X, Y = lx / g["sx"] / sc, (ly / g["sy"] - y0) / sc + .27
        d = knight_marks(X.astype(np.float32), Y.astype(np.float32), mark) * sc * ppu[m]
        cov = ss(aa, -aa, d) * (np.abs(nzl) > .22) * (Y > .285)
        q_ = ink[m]
        ink[m] = np.maximum(q_, cov) if g["white"][i] else q_ * (1 - cov)
        lines[m] = np.maximum(lines[m], cov) if g["white"][i] else lines[m]
    # --- white keyline around every piece (over whatever is behind it)
    if halo and obj.any():
        dn = cv2.distanceTransform((~obj).astype(np.uint8), cv2.DIST_L2, 5)
        wo = wS * 1.0
        hb = ss(aa, -aa, dn - wo - halo * k * scale * (1 + .2 * nz)) * ~obj
        ow = ss(aa, -aa, dn - wo) * ~obj
        blk_near = cv2.dilate(black.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=int(line * k)) > 0
        keep = np.where(blk_near & ~cv2.dilate(white.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=int(line * k * .7)).astype(bool), 0, ow)
        ink = np.where(obj, ink, np.maximum(ink * (1 - hb), keep))
        tone = np.where(obj, tone, tone * (1 - hb))
        lines = np.where(obj, lines, np.maximum(lines * (1 - hb), keep))
    art = Art(H // k, W // k)
    w1 = wob
    f1 = lambda a: warp(_down(a.astype(np.float32), k), w1, 70, seed + 40 + 100 * boil) if w1 else _down(a.astype(np.float32), k)
    art.K = np.clip(f1(ink), 0, 1)
    art.L = np.clip(f1(np.where(obj | fl, np.maximum(lines, fk * (1 - sh)), lines)), 0, 1)
    art.T = np.clip(f1(tone), 0, 1)
    art.O = np.clip(f1(obj.astype(np.float32)), 0, 1)
    art.S = np.clip(f1(((idm == -2)).astype(np.float32)), 0, 1)
    return art


if __name__ == "__main__":
    import time

    import print_solid as S
    ps = [dict(kind=k, x=i * 1.0 + .5, z=.5, white=w, rot=0) for i, k in enumerate((S.P, S.R, S.N, S.B, S.Q, S.K)) for w in (True,)]
    ps += [dict(kind=k, x=i * 1.0 + .5, z=2.5, white=False, rot=0) for i, k in enumerate((S.K, S.Q, S.B, S.N, S.R, S.P))]
    g = S.render(ps, eye=(3, 3.0, -7), target=(3, .75, 1.2), fov=27, W=2800, H=1800)
    t = time.time()
    a = ink_scene(g)
    print("ink", time.time() - t)
    cv2.imwrite(str(S.BUILD / "ink_test.png"), a.rgb()[..., ::-1])
