"""Chalk on the blackboard: the start position as the negative of our own board, and the real moves of the game in our own handwriting."""
import importlib.util

import cv2
import numpy as np
import skia

import plan
from board import SQ, X0, Y0, noise_tile

PPU = 760                                               # px per unit of the blackboard
_s = importlib.util.spec_from_file_location("hand14", plan.ROOT / "edits/stress-relief-game14/hand.py")
hand = importlib.util.module_from_spec(_s)
_s.loader.exec_module(hand)


def grain(shape, seed, lo=.30, hi=.95):
    """how much chalk sticks: fine tooth of the slate, a little streaky"""
    n = noise_tile(seed)
    r = np.random.default_rng(seed + 50)
    f = cv2.GaussianBlur(np.tile(r.normal(0, 1, (1024, 1024)).astype(np.float32), (2, 2)), (0, 0), 1.0)[:1024, :1024]
    f = f / f.std() * .8 + n * .35
    f = 1 / (1 + np.exp(-(f + .55) * 2.4))
    f = lo + (hi - lo) * f
    h, w = shape
    return np.tile(f, (h // 1024 + 1, w // 1024 + 1))[:h, :w].astype(np.float32)


def write(img, s, x, y, size, w, seed=0, alpha=1.0):
    """our one-line handwriting; (x, y) baseline start in px"""
    sf = skia.Surface.MakeRasterN32Premul(img.shape[1], img.shape[0])
    cv = sf.getCanvas()
    cv.translate(x, y)
    lines, wd = hand.layout(s, size)
    for j, p in enumerate(lines):
        if len(p) < 2:
            continue
        q = skia.Paint(AntiAlias=True, Color=skia.ColorWHITE, StrokeWidth=w, Style=skia.Paint.kStroke_Style, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
        cv.drawPath(hand.path_of(hand.wobble(p, .8, hand.seed(s, j, seed))), q)
    a = sf.makeImageSnapshot().toarray()[..., 3].astype(np.float32) / 255
    np.maximum(img, a * alpha, out=img)
    return wd


def blackboard(piece_L, piece_A, piece_B, dia, left, bottom, w=4.6, h=2.6):
    """mask of the whole blackboard (its lower left corner at (left, bottom)); dia = (centre x, z, size).
    piece_L, piece_A: the pieces alone, light and alpha, piece_B: alpha of the black ones; the picture holds the squares and a strip above them, where the heads stick out"""
    W, H = int(w * PPU), int(h * PPU)
    img = np.zeros((H, W), np.float32)
    X = lambda u: (u - left) * PPU
    Y = lambda z: H - (z - bottom) * PPU
    n = int(round(dia[2] * PPU))
    top = int(round(n * (piece_L.shape[0] / piece_L.shape[1] - 1)))
    y, x = np.mgrid[-top:n, :n].astype(np.float32)
    s = n / 8
    dark = (np.floor(x / s) + np.floor(y / s)) % 2 == 1
    hatch = .5 + .5 * np.sin((x + y) / n * 2 * np.pi * 62 + 1.2 * np.sin(y / 31) + .7 * np.sin(x / 17))
    d = np.where(dark & (y >= 0), .10 + .46 * hatch ** 2, 0).astype(np.float32)
    for k in range(9):                                  # grid
        q = int(round(k * s))
        cv2.line(d, (q, top), (q, top + n), .55, 2, cv2.LINE_AA)
        cv2.line(d, (0, top + q), (n, top + q), .55, 2, cv2.LINE_AA)
    pl, pa, pb = (cv2.resize(v, (n, n + top), interpolation=cv2.INTER_AREA) for v in (piece_L, piece_A, piece_B))
    e = np.clip(cv2.morphologyEx(pa, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) * 1.4, 0, 1) * (1 - pb)
    c = np.clip((.62 - cv2.GaussianBlur(pl, (0, 0), 1.0)) / .50, 0, 1) ** .7                # negative: black pieces are filled with chalk
    d = d * (1 - pa) + pb * (.10 + .84 * c)
    d = np.maximum(d, e * .92)                          # white ones are only outlined
    solid = np.clip(cv2.GaussianBlur(pb, (0, 0), 1.0), 0, 1)
    x0, y0 = int(round(X(dia[0]) - n / 2)), int(round(Y(dia[1]) - n / 2)) - top
    ya, yb = max(0, y0), min(H, y0 + n + top)
    img[ya:yb, x0:x0 + n] = d[ya - y0:yb - y0]
    fill = np.zeros((H, W), np.float32)
    fill[ya:yb, x0:x0 + n] = solid[ya - y0:yb - y0]
    # the moves, two columns, right of the diagram
    game, _ = plan.game()
    san = [m["san"].replace("O-O", "0-0") for m in game]
    xx, yy, step = X(dia[0] + dia[2] / 2 + .16), Y(dia[1] + dia[2] / 2 + .05), .118 * PPU
    for k in range(9):
        write(img, f"{k + 1}. {san[2 * k]} {san[2 * k + 1]}", xx, yy + (k + 1) * step, .066 * PPU, 4.6, k)
    write(img, "...", xx + 20, yy + 10.0 * step, .066 * PPU, 4.6, 77)
    img = cv2.GaussianBlur(img, (0, 0), .8)
    g = grain(img.shape, 9)
    m = np.clip(img * (g + (1 - g) * .62 * fill) * 1.15, 0, 1)
    # what an old duster leaves: long soft smears
    r = np.random.default_rng(4)
    sm = np.zeros((H // 8, W // 8), np.float32)
    for _ in range(26):
        p = r.uniform(0, 1, 2) * [W / 8, H / 8]
        a, l = r.normal(-.5, .5), r.uniform(40, 150)
        q = np.array([p, p + l * np.array([np.cos(a), np.sin(a)])])
        z = np.zeros_like(sm)
        cv2.line(z, tuple(int(v) for v in q[0]), tuple(int(v) for v in q[1]), 1.0, int(r.integers(8, 22)), cv2.LINE_AA)
        sm = np.maximum(sm, cv2.GaussianBlur(z, (0, 0), 5) * r.uniform(.2, 1))
    sm = cv2.resize(sm, (W, H), interpolation=cv2.INTER_CUBIC)
    return np.clip(m + .085 * sm * grain(img.shape, 12, .5, 1.0), 0, 1)
