"""Pictures.  render.py            the film -> build/edits/three-ways/film.mp4 (frames go straight into ffmpeg, 2 processes)
render.py still -9,0.1,4.3        stills at these beats -> build/edits/three-ways/still_*.jpg"""
import json
import math
import subprocess
import sys
from functools import lru_cache
from multiprocessing import Pool

import chess
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import plan as P

cv2.setNumThreads(1)
W, H, SQ, BX, BY = P.W, P.H, P.SQ, P.BX, P.BY
SPR = P.BUILD / "sprites"
NAMES = {1: "pawn", 2: "knight", 3: "bishop", 4: "rook", 5: "queen", 6: "king"}
SECS = P.sections()
EV = json.load(open(P.HERE / "evals.json"))
G3, QSTART = chess.G3, chess.C3
A = lambda *c: np.array(c, np.float32)


def clamp(x, a=0., b=1.):
    return min(max(x, a), b)


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease(x):                                            # slow start, firm landing
    x = clamp(x)
    return 4 * x ** 3 if x < .42 else 1 - (1 - 4 * .42 ** 3) * ((1 - x) / .58) ** 2.6


def out(x):
    return 1 - (1 - clamp(x)) ** 3


def back(x):                                            # overshoot
    x = clamp(x)
    return 1 + 2.9 * (x - 1) ** 3 + 1.9 * (x - 1) ** 2


# ---- drawing: premultiplied layers put on a float RGB picture -----------------------------------------------------------------------------
def blit(F, rgb, a, M, alpha=1.0, add=False):
    h, w = a.shape
    c = M @ np.array([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1.]])
    x0, x1 = max(0, int(c[0].min()) - 1), min(W, int(c[0].max()) + 2)
    y0, y1 = max(0, int(c[1].min()) - 1), min(H, int(c[1].max()) + 2)
    if x1 <= x0 or y1 <= y0 or alpha <= .002:
        return
    M = M.copy()
    # pixel centres
    M[0, 2] += .5 * (M[0, 0] + M[0, 1]) - .5 - x0
    M[1, 2] += .5 * (M[1, 0] + M[1, 1]) - .5 - y0
    sz = (x1 - x0, y1 - y0)
    r = cv2.warpAffine(rgb, M, sz, flags=cv2.INTER_LINEAR)
    R = F[y0:y1, x0:x1]
    if add:
        R += r * alpha
        return
    m = cv2.warpAffine(a, M, sz, flags=cv2.INTER_LINEAR)[..., None]
    R *= 1 - m * alpha
    R += r * alpha


def paint(F, a, M, col, alpha=1.0):
    blit(F, a[..., None] * A(*col), a, M, alpha)


def at(s, x, y, ox=0., oy=0.):
    return np.array([[s, 0, x - s * ox], [0, s, y - s * oy]], np.float64)


@lru_cache(None)
def font(size, wght=800):
    f = ImageFont.truetype(str(P.HERE / "fonts/InterTight-VF.ttf"), size)
    f.set_variation_by_axes([wght])
    return f


@lru_cache(None)
def word(text, size, track=-.045, wght=800):
    f = font(size * 2, wght)
    x, xs = 0., []
    for i, c in enumerate(text):
        xs.append(x)
        x += (f.getlength(text[i:i + 2]) - f.getlength(text[i + 1:i + 2]) if i + 1 < len(text) else f.getlength(c)) + track * size * 2
    pad = int(.3 * size)
    im = Image.new("L", (int(x) + 2 * pad, int(2.8 * size)), 0)
    d = ImageDraw.Draw(im)
    for c, q in zip(text, xs):
        d.text((pad + q, 2 * size), c, font=f, fill=255, anchor="ls")
    a = np.asarray(im, np.float32) / 255
    sh = cv2.GaussianBlur(a, (0, 0), .10 * size)
    return a, sh, pad, 2 * size, x / 2


def text(F, s, x, y, size, col, alpha=1.0, zoom=1.0, anchor="l", track=-.045, wght=800):
    a, sh, ox, oy, w = word(s, size, track, wght)
    if anchor == "c":
        ox = ox + w
    if anchor == "r":
        ox = ox + 2 * w
    if sum(col) > 200:                                  # dark type on a light pill has no shadow
        paint(F, sh, at(zoom / 2, x, y + .035 * size, ox, oy), (0, 4, 6), alpha * .75)
    paint(F, a, at(zoom / 2, x, y, ox, oy), col, alpha)


# ---- fixed pictures -----------------------------------------------------------------------------------------------------------------------
@lru_cache(None)
def grounds():
    y, x = np.mgrid[:H, :W].astype(np.float32)
    g = np.random.default_rng(4)
    r = np.hypot((x - 540) / 900, (y - 1000) / 1250)
    base = A(6, 10, 13) + A(17, 27, 32) * np.exp(-(r / .62) ** 2)[..., None]
    base += A(10, 24, 26) * (np.exp(-((x + y * .55 - 760) / 260) ** 2) * np.clip(1 - y / 1100, 0, 1) * .5)[..., None]      # a slanted band of light
    glow = np.exp(-(np.hypot((x - 420) / 700, (y - 860) / 720)) ** 2)[..., None]
    grain = cv2.GaussianBlur(g.normal(0, 1, (H + 64, W + 64)).astype(np.float32), (0, 0), .8)[..., None] * 3.0
    return base, glow, grain


@lru_cache(None)
def board():
    """the board at twice its size, with frame, bevels, satin sheen and coordinates; margin 70 px"""
    s, m = SQ * 2, 140
    n = 8 * s
    g = np.random.default_rng(9)
    y, x = np.mgrid[:n, :n].astype(np.float32)
    fine = cv2.GaussianBlur(g.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 1.2)
    brushed = cv2.GaussianBlur(g.normal(0, 1, (n, n)).astype(np.float32), (0, 0), sigmaX=60, sigmaY=.8)
    brushed /= brushed.std()
    cloud = cv2.resize(g.normal(0, 1, (12, 12)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
    lum = 1 + .012 * brushed + .02 * cloud + .02 * fine
    lum *= 1.10 - .20 * (x + y) / (2 * n) + .10 * np.exp(-((x + .8 * y - .62 * n) / (.16 * n)) ** 2)
    c, r = (x // s).astype(int), (y // s).astype(int)
    light = ((c + r) % 2 == 0)[..., None]
    img = np.where(light, A(166, 190, 191), A(47, 74, 83)) * lum[..., None]
    u, v = np.minimum(x % s, s - 1 - x % s), np.minimum(y % s, s - 1 - y % s)
    e = np.minimum(u, v)
    img *= (1 - .16 * np.exp(-e / 9))[..., None]
    img += np.where(light, 20, 13) * (np.exp(-(y % s) / 2.2) + .6 * np.exp(-(x % s) / 2.2))[..., None]      # lit upper and left edge
    N = n + 2 * m
    rgb, a = np.zeros((N, N, 3), np.float32), np.zeros((N, N), np.float32)
    cv2.rectangle(a, (m - 22, m - 22), (m + n + 21, m + n + 21), 1, -1)
    sh = cv2.GaussianBlur(np.roll(a, 34, 0), (0, 0), 38) * .85
    tg = cv2.GaussianBlur(a, (0, 0), 30)
    fr = np.zeros_like(rgb) + A(18, 28, 33)
    yy = np.mgrid[:N, :N][0].astype(np.float32)
    fr += 16 * np.exp(-np.abs(yy - (m - 21)) / 3)[..., None]
    fr[m:m + n, m:m + n] = img
    k = a[..., None]
    alpha = a + (1 - a) * sh
    rgb = fr * k
    return np.clip(rgb, 0, 255), alpha, (tg * (1 - a))[..., None] * A(*P.TEAL), m, tg * (1 - a)


@lru_cache(None)
def tile():
    """light on a square: full at the edge, a little thinner inside"""
    s = SQ * 2
    y, x = np.mgrid[:s, :s].astype(np.float32)
    e = np.minimum(np.minimum(x, s - 1 - x), np.minimum(y, s - 1 - y))
    return (.66 + .34 * np.exp(-e / 20)).astype(np.float32)


@lru_cache(None)
def disc(soft=0.0, n=256):
    y, x = np.mgrid[:n, :n].astype(np.float32)
    r = np.hypot(x - n / 2 + .5, y - n / 2 + .5) / (n / 2)
    if soft:
        return np.clip(np.exp(-(r / soft) ** 2) - math.exp(-1 / soft ** 2), 0, 1).astype(np.float32)
    return np.clip((.94 - r) * n / 2 + .5, 0, 1).astype(np.float32)


@lru_cache(None)
def pill(w, h, r):
    im = Image.new("L", (w * 2 + 8, h * 2 + 8), 0)
    ImageDraw.Draw(im).rounded_rectangle((4, 4, w * 2 + 4, h * 2 + 4), r * 2, fill=255)
    return np.asarray(im, np.float32) / 255


@lru_cache(None)
def piece(sym):
    """[(rgb premultiplied, alpha, foot x, foot y, px per square)] large and small"""
    k, c = NAMES[chess.Piece.from_symbol(sym).piece_type], "w" if sym.isupper() else "b"
    im = cv2.imread(str(SPR / f"cold_{c}_{k}.png"), -1).astype(np.float32)
    fx, fy, U = np.load(SPR / f"foot_{k}.npy")
    rgb, a = im[..., 2::-1].copy(), im[..., 3] / 255
    if c == "w":
        g = rgb.mean(-1, keepdims=True)
        rgb = np.clip((g + (rgb - g) * .45) * 1.10 + A(7, 4, -3), 0, 255)
    else:
        g = rgb.mean(-1, keepdims=True)
        rgb = np.clip((g + (rgb - g) * .5) * 1.05 + A(-2, 2, 2), 0, 255)
    m = 24
    a = cv2.copyMakeBorder(a, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
    rgb = cv2.copyMakeBorder(rgb, m, m, m, m, cv2.BORDER_REPLICATE)
    d = cv2.distanceTransform((a < .5).astype(np.uint8), cv2.DIST_L2, 5)
    wd, tone, st = (5.5, A(10, 18, 22), .85) if c == "w" else (6.5, A(196, 226, 222), .92)
    o = np.clip(wd - d + .5, 0, 1).astype(np.float32) * st
    p = rgb * a[..., None] + tone * (o * (1 - a))[..., None]
    a = a + o * (1 - a)
    res = []
    for q in (1., .5):
        if q < 1:
            h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
            p, a = (cv2.resize(v[:h, :w], (w // 2, h // 2), interpolation=cv2.INTER_AREA) for v in (p, a))
        res.append((p.astype(np.float32), a.astype(np.float32), (fx + m) * q, (fy + m) * q, U * q))
    return res


# ---- who stands where ---------------------------------------------------------------------------------------------------------------------
def track():
    """every piece keeps its number through the film: states[section] = [(beat or None, {id: (symbol, square)}, move)]"""
    b = P.start()
    ids = {s: i for i, s in enumerate(b.piece_map())}
    first = dict(ids)
    res = []

    def walk(ids, b, ms):
        b, ids = b.copy(), dict(ids)
        L = [(None, {i: (b.piece_at(s).symbol(), s) for s, i in ids.items()}, None, b.copy())]
        for bt, m, san in ms:
            assert m in b.legal_moves and not b.is_castling(m) and not b.is_en_passant(m)
            hit = ids.pop(m.to_square, None)
            ids[m.to_square] = ids.pop(m.from_square)
            b.push(m)
            assert set(ids) == set(b.piece_map())
            L.append((bt, {i: (b.piece_at(s).symbol(), s) for s, i in ids.items()}, (m, san, hit), b.copy()))
        return L, ids
    main, fin = walk(first, b, SECS[1][4])
    for k, (_, _, _, sb, ms) in enumerate(SECS):
        res.append(main if k == 1 else walk(fin, sb, ms)[0])
    return res


STATES = track()


def sec_at(b):
    return max(k for k, s in enumerate(SECS) if s[0] <= b + 1e-6)


def cell(s):                                            # centre of a square on the board layer, Black's side below
    return BX + (7 - chess.square_file(s) + .5) * SQ, BY + (chess.square_rank(s) + .5) * SQ


def value(bd):
    k, v = EV[bd.epd()][:2]
    if k == "mate":
        return 0., "mate" if v == 0 else ("M%d" % abs(v) if v > 0 else "\u2212M%d" % abs(v))
    return 1 / (1 + math.exp(-.00368208 * v)), ("%+.1f" % (v / 100)).replace("-", "\u2212")


def evals():
    """[(beat, share of White, label, landing?)] in film order"""
    L = []
    for (b0, _, _, _, _), st in zip(SECS, STATES):
        for bt, _, _, bd in st:
            L.append((b0 if bt is None else bt, *value(bd)))
    return L


EVALS = evals()
LANDS = [(bt, mv, k) for k, st in enumerate(STATES) for bt, _, mv, _ in st if bt is not None]
MATES = [bt for k, st in enumerate(STATES) for bt, _, _, bd in st if bt is not None and bd.is_checkmate()]


# ---- camera -------------------------------------------------------------------------------------------------------------------------------
ZOOM = [(-9, 1.20), (-6.02, 1.25), (-6, 1.03), (-4, 1.0), (-.3, 1.08), (0, 1.40), (.8, 1.24), (2.5, 1.17), (4, 1.21), (4.05, 1.29), (4.8, 1.22), (6, 1.24), (6.3, 1.17), (10, 1.21), (10.05, 1.31),
        (10.8, 1.22), (12, 1.24), (12.3, 1.17), (16, 1.20), (16.05, 1.26), (16.8, 1.20), (18, 1.21), (18.35, 1.0), (P.LOOP, 1.03), (21, 1.20)]


def camera(b):
    k = max(i for i, z in enumerate(ZOOM) if z[0] <= b + 1e-9)
    if k == len(ZOOM) - 1:
        z = ZOOM[-1][1]
    else:
        (a, u), (c, v) = ZOOM[k], ZOOM[k + 1]
        q = (b - a) / (c - a)
        z = u + (v - u) * (out(q) if c - a < .9 and v < u else smooth(q))
    sx = sy = 0.
    for bt, mv, _ in LANDS:
        d = (b - bt) * P.BEAT
        if 0 <= d < .5:
            amp = 24 if bt == 0 else 16 if bt in MATES else 8 if mv[2] is not None else 3.5
            e = amp * math.exp(-d * 9)
            sx, sy = sx + e * math.sin(d * 71), sy + e * math.cos(d * 83)
    px = P.BAR[0]
    # board layer -> screen: the left edge with the bar and the top edge stay where they are
    return np.array([[z, 0, px - z * px + sx], [0, z, BY - z * BY + sy]], np.float64), z


# ---- one frame ----------------------------------------------------------------------------------------------------------------------------
def arrow(F, C, z, a, bq, col, u, alpha=1.0, stop=.20):
    """a broad arrow from square a to square bq, u = how much of it is there"""
    if u <= 0:
        return
    (x0, y0), (x1, y1) = cell(a), cell(bq)
    L = math.hypot(x1 - x0, y1 - y0)
    d = np.array([(x1 - x0) / L, (y1 - y0) / L])
    n = np.array([-d[1], d[0]])
    p0 = np.array([x0, y0]) + d * SQ * .10
    tip = p0 + d * (L - SQ * (.10 + stop)) * u
    hl, hw, sw = SQ * .42, SQ * .33, SQ * .135
    neck = tip - d * hl
    if np.dot(neck - p0, d) < 0:
        p0 = neck
    pts = np.array([p0 + n * sw * .8, neck + n * sw, neck + n * hw, tip, neck - n * hw, neck - n * sw, p0 - n * sw * .8])
    lo = pts.min(0) - 30
    sz = (pts.max(0) + 30 - lo) * 2
    a_ = np.zeros((int(sz[1]), int(sz[0])), np.uint8)
    q = np.round((pts - lo) * 2 * 16).astype(np.int32)
    cv2.fillPoly(a_, [q], 255, cv2.LINE_AA, 4)
    m = a_.astype(np.float32) / 255
    m = np.clip((cv2.GaussianBlur(m, (0, 0), 7) - .5) * 9 + .5, 0, 1)                    # round corners
    yy, xx = np.mgrid[:m.shape[0], :m.shape[1]].astype(np.float32)
    s = ((xx / 2 + lo[0] - p0[0]) * d[0] + (yy / 2 + lo[1] - p0[1]) * d[1]) / max(1, np.dot(tip - p0, d))
    e = (xx / 2 + lo[0] - p0[0]) * n[0] + (yy / 2 + lo[1] - p0[1]) * n[1]
    M = C @ np.array([[.5, 0, lo[0]], [0, .5, lo[1]], [0, 0, 1.]])
    paint(F, cv2.GaussianBlur(m, (0, 0), 14), M @ np.array([[1, 0, 6], [0, 1, 12], [0, 0, 1.]]), (0, 6, 8), alpha * .7)
    rgb = np.clip(A(*col) * (.80 + .26 * np.clip(s, 0, 1))[..., None] - 26 * np.clip(e / (SQ * .3), -1, 1)[..., None] * np.sign(n[1] or 1), 0, 255)
    ma = m * np.clip(.55 + .6 * s, 0, 1).astype(np.float32)
    blit(F, (rgb * ma[..., None]).astype(np.float32), ma, M, alpha * .97)


STOP = lambda s: .47 if chess.square_file(s) == 6 else .18              # from below the arrow ends at the foot of the queen


def badge(F, C, z, sq, u, alpha=1.0):
    if u <= 0:
        return
    x, y = cell(sq)
    x, y = C @ np.array([x + SQ * .50, y - SQ * .46, 1.])
    r = SQ * .33 * z * u
    paint(F, disc(.55), at(r * 3.2 / 256, x, y + r * .12, 128, 128), (0, 8, 10), alpha * .85)
    paint(F, disc(), at(2.32 * r / 256, x, y, 128, 128), (236, 252, 249), alpha)
    paint(F, disc(), at(2.0 * r / 256, x, y, 128, 128), (14, 160, 142), alpha)
    paint(F, disc(), at(2.0 * r * .90 / 256, x, y - r * .03, 128, 128), (24, 184, 163), alpha)
    text(F, "!!", x + r * .02, y + r * .50, 100, (255, 255, 255), alpha, zoom=r / 100 * 1.42, anchor="c", track=.0, wght=900)


def people(F, C, z, b, k):
    """highlighted squares, shadows, pieces, the one that moves"""
    b0, b1, col, _, _ = SECS[k]
    st = STATES[k]
    n = max(i for i, s in enumerate(st) if s[0] is None or s[0] <= b + 1e-6)
    now, bd = st[n][1], st[n][3]
    nxt = st[n + 1] if n + 1 < len(st) else None
    hue = col or P.TEAL
    q = tile()
    put = lambda s, c, al: paint(F, q, C @ np.array([[.5, 0, cell(s)[0] - SQ / 2], [0, .5, cell(s)[1] - SQ / 2], [0, 0, 1.]]), c, al)
    # squares of the last move
    if n > 0:
        m = st[n][2][0]
        fl = math.exp(-(b - st[n][0]) * 3)
        put(m.from_square, hue, .36)
        put(m.to_square, hue, .62 + .3 * fl)
    elif k != 1:
        put(G3, P.TEAL, .70)
    danger = k == 1 and -2 <= b < -.62
    if danger:
        put(QSTART, P.CORAL, .55 + .25 * math.sin((b + 2) * math.pi * 2) ** 2)
    if bd.is_check():
        ks = bd.king(bd.turn)
        mate = bd.is_checkmate()
        u = out((b - st[n][0]) / .35)
        if mate:                                        # where the king cannot go
            for s in bd.attacks(ks):
                if bd.piece_at(s) is None or bd.color_at(s) != bd.turn:
                    if s != m.to_square:
                        put(s, (235, 60, 74), .50 * u)
        put(ks, (240, 44, 62), (.95 if mate else .75) * u)
    # pieces: where they are in this frame
    P_ = {}
    if b - b0 < .55 and k > 0:                          # back to the start of the section: everybody slides home
        prev = STATES[k - 1][-1][1]
        u = ease((b - b0) / .5)
        for i, (sy, s) in now.items():
            x, y = cell(s)
            if i in prev:
                x0, y0 = cell(prev[i][1])
                P_[i] = (sy, x0 + (x - x0) * u, y0 + (y - y0) * u, 1., 0., None)
            else:
                P_[i] = (sy, x, y, u, 0., None)
    else:
        for i, (sy, s) in now.items():
            P_[i] = (sy, *cell(s), 1., 0., None)
    mover = None
    if nxt and b > nxt[0] - P.SLIDE:
        m, san, hit = nxt[2]
        u = (b - nxt[0] + P.SLIDE) / P.SLIDE
        i = next(i for i, v in now.items() if v[1] == m.from_square)
        (x0, y0), (x1, y1) = cell(m.from_square), cell(m.to_square)
        du = P.FPS ** -1 / (P.SLIDE * P.BEAT) * .5
        far = math.hypot(x1 - x0, y1 - y0) * abs(ease(u + .8 * du) - ease(u - .8 * du)) * z
        nb = int(clamp(far / 7, 2, 14)) * 2 + 1
        pos = [(x0 + (x1 - x0) * ease(u + v * du), y0 + (y1 - y0) * ease(u + v * du)) for v in np.linspace(-.8, .8, nb)]
        e = ease(u)
        P_[i] = (now[i][0], *pos[nb // 2], 1., math.sin(math.pi * clamp(e)) , pos)
        mover = i
        put(m.from_square, hue, .36 * out(u * 2))
        if hit is not None:
            v = P_[hit]
            P_[hit] = (*v[:3], 1 - smooth((u - .70) / .28), v[4], None)
    pop = {}
    if n > 0:                                           # the piece that has just landed gives a little
        d = (b - st[n][0]) * P.BEAT
        i = next(i for i, v in now.items() if v[1] == st[n][2][0].to_square)
        pop[i] = .13 * math.exp(-d * 11) * math.cos(d * 26)
    order = sorted(P_, key=lambda i: (i == mover, P_[i][2]))
    sh = disc(.5)
    for i in order:
        sy, x, y, al, lift, _ = P_[i]
        w = SQ * (1.18 + .25 * lift)
        fx, fy = x + SQ * (.07 + .16 * lift), y + SQ * (.33 + .10 * lift)
        M = C @ np.array([[w / 256, 0, fx - w / 2], [0, w * .55 / 256, fy - w * .275], [0, 0, 1.]])
        paint(F, sh, M, (0, 5, 8), al * (.95 - .30 * lift))
    for i in order:
        sy, x, y, al, lift, pos = P_[i]
        s = SQ * 1.13 * (1 + .10 * lift + pop.get(i, 0)) * z
        p, a, fx, fy, U = piece(sy)[0 if s > 165 else 1]
        base = SQ * .34 - SQ * .10 * lift
        put_ = lambda xx, yy, aa: blit(F, p, a, at(s / U, *(C @ np.array([xx, yy + base, 1.])), fx, fy), aa)
        if pos and math.hypot(pos[0][0] - pos[-1][0], pos[0][1] - pos[-1][1]) > 9:
            for j, (xx, yy) in enumerate(pos):          # a mean of five places = motion blur
                put_(xx, yy, 1 / (j + 1))
        else:
            put_(x, y, al)
    return P_


def bar(F, C, b):
    j = max(i for i, e in enumerate(EVALS) if e[0] <= b + 1e-6)
    v, lab = EVALS[j][1:]
    v0 = EVALS[j - 1][1] if j else v
    d = b - EVALS[j][0]
    v = v0 + (v - v0) * (back(d / .55) if v > 0 else out(d / .45))
    v = clamp(v, 0, 1)
    x, w = P.BAR
    h = 8 * SQ
    m = pill(w, h, 12)
    y = np.arange(m.shape[0], dtype=np.float32)[:, None] / 2 - 2
    xx = np.arange(m.shape[1], dtype=np.float32)[None] / m.shape[1]
    q = np.clip(h * v - y + .5, 0, 1)[..., None]        # White on top: his side of the board
    shade = (1.05 - .22 * (2 * xx - .8) ** 2)[..., None]
    rgb = (q * A(236, 245, 244) + (1 - q) * A(9, 14, 17)) * shade
    if 0 < v < 1:
        rgb = rgb + (np.exp(-((y - h * v) / 4.5) ** 2) * (1 + 1.2 * math.exp(-d * 4)))[..., None] * A(*P.TEAL)
    T = np.array([[.5, 0, x - 2], [0, .5, BY - 2], [0, 0, 1.]])
    big = pill(w + 8, h + 8, 16)
    paint(F, big, C @ np.array([[.5, 0, x - 6], [0, .5, BY - 6], [0, 0, 1.]]), (128, 160, 164), 1)
    blit(F, (np.clip(rgb, 0, 255) * m[..., None]).astype(np.float32), m, C @ T)
    # the number, always at the same place
    g = math.exp(-d * 5) if j else 0
    mate = "M" in lab or lab == "mate"
    paint(F, pill(148, 64, 16), at(.5, 30, 544), tuple(np.clip(A(240, 248, 247) * (1 - .0 * g), 0, 255)), 1)
    text(F, lab, 106, 592, 46 if not mate else 46, (10, 20, 24), 1, zoom=1 + .22 * g, anchor="c", track=-.02)


def chips(F, b):
    """1 2 3: what has been tried"""
    if b < .5:
        return
    a = out((b - .5) / .4) if b < 6 else 1
    gone = 1 - clamp((b - 20.2) / .3)
    for i, g in enumerate(P.GHOSTS):
        x, y, r = 236 + i * 74, 577, 31
        on, done = g["on"] <= b < g["off"], b >= g["at"]
        u = 1 + (.35 * math.exp(-(b - g["on"]) * 5) if b >= g["on"] else 0) + (.35 * math.exp(-(b - g["at"]) * 5) if done else 0)
        c = g["col"] if on or done else (58, 76, 82)
        al = a * gone
        paint(F, disc(), at(2 * r * u / 256, x, y, 128, 128), c, al * (1 if on or not done else .55))
        if done:
            for s in (1, -1):
                L, th = 17 * u * out((b - g["at"]) / .3 + .2), 9
                M = np.array([[.7071 * L / 40, -s * .7071 * th / 24, 0], [s * .7071 * L / 40, .7071 * th / 24, 0]])
                q = pill(38, 10, 5)
                M = np.array([[.7071 * 2 * L / q.shape[1], -s * .7071 * th / 20, 0], [s * .7071 * 2 * L / q.shape[1], .7071 * th / 20, 0]])
                c0 = M @ np.array([q.shape[1] / 2, q.shape[0] / 2, 0])
                M[:, 2] = np.array([x, y]) - c0[:2]
                paint(F, q, M, (8, 14, 17), al)
        else:
            text(F, str(i + 1), x, y + 15, 42, (8, 14, 17) if on else (178, 196, 200), al, anchor="c")
    if b >= P.END:
        text(F, "all three lose.", 470, 594, 62, P.WHITE, out((b - P.END - .5) / .4) * gone)


def frame(f):
    t = f / P.FPS
    b = P.b_of(t)
    if f == 0:
        b = P.B0
    k = sec_at(b)
    b0, b1, col, _, _ = SECS[k]
    C, z = camera(b)
    base, glow, grain = grounds()
    beat = math.exp(-((b % 1) * 3.2))
    hit = math.exp(-b * 1.1) if b >= 0 else 0
    hush = smooth((b + 4.2) / 3.6) if b < 0 else 0
    if k == 0:
        hush = 0
    hue = A(*(col or P.TEAL))
    F = base + glow * hue * (.13 + .05 * beat + .55 * hit) * (1 - .7 * hush)
    rgb, a, tg, m, ta = board()
    M = C @ np.array([[.5, 0, BX - m / 2], [0, .5, BY - m / 2], [0, 0, 1.]])
    blit(F, ta[..., None] * hue, ta, M, .34 + .20 * beat + .5 * hit, add=True)
    blit(F, rgb, a, M)
    people(F, C, z, b, k)
    # arrows and badge
    g3 = lambda: piece_again(F, C, z)
    if k in (0, len(SECS) - 1):
        for i, (g, s) in enumerate(zip(P.GHOSTS, (chess.H2, chess.F2, chess.G5))):
            u = 1 if k == 0 else out((b - P.LOOP - .12 * i) / .3)
            if b >= P.CUT - .25:
                u *= 1 - smooth((b - P.CUT + .25) / .25) if k == 0 else 1
            arrow(F, C, z, s, G3, g["col"], u, stop=STOP(s))
        g3()
    if col and SECS[k][4]:
        d, m1 = SECS[k][4][0][0], SECS[k][4][0][1]
        u = out((b - b0 - .05) / .35)
        al = 1 - smooth((b - d + .45) / .3)
        if al > 0:
            arrow(F, C, z, m1.from_square, G3, col, u, al, STOP(m1.from_square))
    if k == 1 and b >= 0:
        badge(F, C, z, G3, back(b / .38 + .15))
    elif k == len(SECS) - 1:
        badge(F, C, z, G3, back((b - P.END - .45) / .38), 1 - smooth((b - P.LOOP) / .25))
    # the blow
    if 0 <= b < 2.2:
        x, y = C @ np.array([*cell(G3), 1.])
        d = b * P.BEAT
        r = 90 + 1900 * d
        yy, xx = np.ogrid[:H:4, :W:4]
        q = np.exp(-((np.hypot(xx - x, yy - y) - r) / (40 + 120 * d)) ** 2).astype(np.float32) * math.exp(-d * 3.4)
        F += cv2.resize(q, (W, H), interpolation=cv2.INTER_LINEAR)[..., None] * A(*P.TEAL) * .75
        g = np.random.default_rng(7)
        s = disc(.42)
        for ang, sp, sz in zip(g.uniform(0, 6.283, 46), g.uniform(300, 1300, 46), g.uniform(7, 22, 46)):
            v = sp * (1 - math.exp(-d * 4)) / 4 * 2.2
            blit(F, s[..., None] * A(150, 255, 236), s, at(sz * 2 / 256, x + math.cos(ang) * v, y + math.sin(ang) * v + 260 * d * d, 128, 128), 1.1 * math.exp(-d * 3), add=True)
    if hush > 0:                                        # the light closes around the corner where it happens
        c = C @ np.array([BX + 3.4 * SQ, BY + 2.3 * SQ, 1.])
        yy, xx = np.ogrid[:H:8, :W:8]
        q = 1 - .72 * hush * (1 - np.exp(-((xx - c[0]) / 520) ** 2 - ((yy - c[1]) / 420) ** 2)).astype(np.float32)
        F *= cv2.resize(q, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    bar(F, C, b)
    chips(F, b)
    # words
    for a0, a1, lines in P.CAPS:
        if a0 <= b < a1:
            for i, (s, x, y, size, c) in enumerate(lines):
                u = 1 if a0 == P.B0 else out((b - a0 - .10 * i) / .22 + .35)
                if a0 == P.END and i == 1:
                    u = out((b - a0 - .10) / .22 + .35)
                v = smooth((b - a1 + .14) / .14) if a1 < P.B1 else 0
                text(F, s, x - 46 * (1 - u), y, size, c, u * (1 - v))
    for i, g in enumerate(P.GHOSTS):
        if g["on"] <= b < g["off"]:
            u = out((b - g["on"]) / .22 + .3)
            text(F, g["head"], 50 - 40 * (1 - u), 248, 112, g["col"], u)
            if b >= g["at"]:
                d = (b - g["at"]) * P.BEAT
                size = 262 if g["word"] == "mate." else 156
                text(F, g["word"], 44, 478 if size > 200 else 436, size, P.WHITE, 1, zoom=1 + (.20 if size > 200 else .07) * math.exp(-d * 15))
            pw = 262
            paint(F, pill(pw, 58, 29), at(.5, 1044 - pw, 546), g["col"], u)
            text(F, "not played", 1044 - pw / 2 - 2, 590, 47, (8, 14, 17), u, anchor="c")
    if b >= P.END:
        text(F, P.SIGN, 540, 1690, 46, (190, 208, 210), out((b - P.END - .3) / .4) * (1 - smooth((b - P.LOOP) / .25)), anchor="c", track=0, wght=650)
    # flashes on the cuts and on the blow
    fl = .55 * math.exp(-b * P.BEAT * 14) if b >= 0 else 0
    if fl > .01:
        F += (A(205, 255, 246) - F) * fl
    if k > 1 and b - b0 < 1:
        q = .20 * math.exp(-(b - b0) * P.BEAT * 13)
        F += (hue - F) * q
    for bt in MATES:
        if 0 <= b - bt < 1:
            F += (A(255, 235, 235) - F) * (.26 * math.exp(-(b - bt) * P.BEAT * 14))
    g = np.random.default_rng(f)
    i, j = g.integers(0, 64, 2)
    F += grain[i:i + H, j:j + W] * .7
    return np.clip(F + .5, 0, 255).astype(np.uint8)


def piece_again(F, C, z):
    """the queen on g3 stands on the points of the arrows"""
    x, y = cell(G3)
    s = SQ * 1.13 * z
    p, a, fx, fy, U = piece("q")[0 if s > 165 else 1]
    blit(F, p, a, at(s / U, *(C @ np.array([x, y + SQ * .34, 1.])), fx, fy))


def _raw(f):
    return frame(f).tobytes()


if __name__ == "__main__":
    if len(sys.argv) > 2:
        for s in sys.argv[2].split(","):
            f = round(P.t_of(float(s)) * P.FPS) if float(s) > P.B0 else 0
            cv2.imwrite(str(P.BUILD / f"still_{s}.jpg"), frame(min(f, P.NF - 1))[..., ::-1], [1, 93])
        sys.exit()
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(P.FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
                           "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-maxrate", "22M", "-bufsize", "30M", "-threads", "2", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
                           "-color_trc", "bt709", str(P.BUILD / "film.mp4")], stdin=subprocess.PIPE)
    with Pool(2) as po:
        for n, r in enumerate(po.imap(_raw, range(P.NF), chunksize=2)):
            ff.stdin.write(r)
            if n % 60 == 0:
                print(n, flush=True)
    ff.stdin.close()
    assert ff.wait() == 0
