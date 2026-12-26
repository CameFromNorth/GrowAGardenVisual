"""Look B: daylight, cream and stone, one orange.   look_b.py -> stills b1 (first picture), b2 (12.exf7+), b3 (mate)"""
import math
import sys
from functools import lru_cache
from pathlib import Path

import chess
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P                                        # noqa: E402

B, W, H, SQ, BX, BY = P.BUILD, P.W, P.H, P.SQ, P.BX, P.BY
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
ORANGE, INK = np.array([1.0, .235, .006], np.float32), np.array([.012, .011, .012], np.float32)
FOOT, PX = .80, SQ * 1.13
AREA, LIN, CUB = cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC


def font(size, name="BricolageGrotesque-Bold.ttf"):
    return ImageFont.truetype(str(Path(__file__).parent / "fonts" / name), size)


def words(I, s, size, base, col=INK, x=56, track=-.045):
    """left-aligned, tight, very large"""
    f = font(size * 2)
    q = x * 2.0 - f.getbbox(s[0], anchor="ls")[0]
    m = Image.new("L", (2 * W, 2 * H), 0)
    d = ImageDraw.Draw(m)
    for c in s:
        d.text((q, 2 * base), c, font=f, fill=255, anchor="ls")
        q += f.getlength(c) + track * size * 2
    a = cv2.resize(np.asarray(m, np.float32) / 255, (W, H), interpolation=AREA)[..., None]
    I[:] = I * (1 - a) + np.asarray(col, np.float32) * a
    return q / 2


def noise(seed, n, base, oct_=5):
    r, a = np.random.default_rng(seed), np.zeros((n, n), np.float32)
    for o in range(oct_):
        k = base * 2 ** o
        a += cv2.resize(r.normal(0, 1, (k + 3, k + 3)).astype(np.float32), (n, n), interpolation=CUB) / 1.7 ** o
    return a / a.std()


@lru_cache(None)
def stone():
    """the board, 2 px per px, with a frame: limestone and a darker, warm stone, every square its own slab"""
    k, rim = 2, 30
    q, n = int(SQ * k), int(8 * SQ * k)
    A, G = noise(4, n, 6), noise(9, n, 90, 4)
    y, x = np.mgrid[:n, :n]
    i, j = x // q, y // q
    u, v = (x % q).astype(np.float32), (y % q).astype(np.float32)
    shift = np.random.default_rng(2).normal(0, 1, (8, 8)).astype(np.float32)[j, i]
    t = (1 + .022 * A + .012 * G + .020 * shift)[..., None]
    c = np.where(((i + j) % 2 == 0)[..., None], np.array([.905, .82, .66], np.float32), np.array([.205, .318, .400], np.float32)) * t
    hi, lo = np.exp(-np.minimum(u, v) / 2.6), np.exp(-np.minimum(q - 1 - u, q - 1 - v) / 2.6)
    c = c * (1 + .16 * hi - .30 * lo)[..., None]
    m = n + 2 * rim * k
    T = np.ones((m, m, 3), np.float32) * np.array([.94, .885, .775], np.float32) * (1 + .012 * noise(5, m, 8))[..., None]
    T[rim * k - 4:rim * k + n + 4, rim * k - 4:rim * k + n + 4] *= .55
    T[rim * k:rim * k + n, rim * k:rim * k + n] = c
    return T, rim


@lru_cache(None)
def piece(c, k):
    l = (cv2.imread(str(B / f"sprites/{c}_{k}.png"), -1)[..., ::-1].astype(np.float32) / 65535) ** 2 * 8
    a = cv2.imread(str(B / f"sprites/{c}_{k}_m.png"), 0).astype(np.float32) / 255
    if c == "w":                                        # firmer modelling and a fine warm contour, so that white stands out from cream
        d = cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5)
        l = np.minimum(l, 1.25) ** 1.35 * .93 * (1 - .78 * np.exp(-(d / 4.6) ** 1.4))[..., None]
    if c == "o":
        d = cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5)
        l = l * (1 - .45 * np.exp(-(d / 4.0) ** 1.4))[..., None]
    return np.dstack([l * a[..., None], a]), np.load(B / f"sprites/{c}_{k}.npy")


@lru_cache(None)
def shade(k):
    return cv2.imread(str(B / f"sprites/s_{k}.png"), 0).astype(np.float32) / 255


def foot(s):
    return BX + (chess.square_file(s) + .5) * SQ, BY + (7 - chess.square_rank(s) + FOOT) * SQ


def board(pos, cam, track=(), full=(), him=None, orange=(), beams=(), lift=None):
    """cam = (world x, zoom, screen x): the upper edge of the board always stands at BY"""
    cx, z, sx = cam
    M = np.float32([[z, 0, sx - z * cx], [0, z, BY - z * BY]])
    pt = lambda x, y: (M[0, 0] * x + M[0, 2], M[1, 1] * y + M[1, 2])
    n = noise(11, 512, 4, 4)
    g = cv2.resize(n, (W, H), interpolation=CUB)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    table = np.array([.930, .845, .690], np.float32)
    I = np.ones((H, W, 3), np.float32) * table * (1.04 - .10 * yy / H + .008 * g)[..., None]
    T, rim = stone()
    x0, y0 = pt(BX - rim, BY - rim)
    x1, y1 = pt(BX + 8 * SQ + rim, BY + 8 * SQ + rim)
    s = np.zeros((H, W), np.float32)                    # the slab lies on the table
    cv2.rectangle(s, (int(x0 + 15 * z), int(y0 + 11 * z)), (int(x1 + 15 * z), int(y1 + 11 * z)), 1.0, -1)
    I *= 1 - .50 * cv2.GaussianBlur(s, (0, 0), 7 * z)[..., None] * np.array([.8, .9, 1.0], np.float32)
    A = np.float32([[z / 2, 0, x0], [0, z / 2, y0]])
    t = cv2.warpAffine(T, A, (W, H), flags=AREA if z < 1.5 else LIN, borderValue=(-1, -1, -1))
    m = (t[..., :1] >= 0).astype(np.float32)
    I = I * (1 - m) + np.maximum(t, 0) * m

    def quad(sq, col, a, inset=0.0):
        x, y = BX + chess.square_file(sq) * SQ + inset, BY + (7 - chess.square_rank(sq)) * SQ + inset
        (a0, b0), (a1, b1) = pt(x, y), pt(x + SQ - 2 * inset, y + SQ - 2 * inset)
        q = np.zeros((H, W), np.uint8)
        cv2.rectangle(q, (round(a0 * 16), round(b0 * 16)), (round(a1 * 16) - 16, round(b1 * 16) - 16), 255, -1, cv2.LINE_AA, 4)
        q = (q.astype(np.float32) / 255 * a)[..., None]
        tex = I.mean(-1, keepdims=True) / max(1e-3, float((I.mean(-1) * q[..., 0]).sum() / max(q.sum(), 1)))
        I[:] = I * (1 - q) + np.asarray(col, np.float32) * (.65 + .35 * tex) * q
    for q in track:
        quad(q, (1.0, .50, .125), 1.0)
    for q in full:
        quad(q, (1.0, .30, .02), 1.0)
    for a, b, wd in beams:                              # the lines of the mate
        p, q = (pt(BX + (chess.square_file(v) + .5) * SQ, BY + (7.5 - chess.square_rank(v)) * SQ) for v in (a, b))
        l = np.zeros((H, W), np.uint8)
        cv2.line(l, tuple(int(v * 16) for v in p), tuple(int(v * 16) for v in q), 255, int(wd * SQ * z), cv2.LINE_AA, 4)
        l = (l.astype(np.float32) / 255)[..., None] * .88
        I = I * (1 - l) + ORANGE * np.array([1, 1.25, 2.5], np.float32) * l
    px, sh = PX * z, np.zeros((H, W), np.float32)
    items = sorted(pos.items(), key=lambda q: -chess.square_rank(q[0]))
    for q, p in items:
        k = KIND[p.lower()]
        S, (fx, fy) = shade(k), pt(*foot(q))
        r = px / 150
        sh = np.maximum(sh, cv2.warpAffine(S, np.float32([[r, 0, fx - r * S.shape[1] / 2], [0, r, fy - r * S.shape[0] / 2]]), (W, H), flags=AREA if r < .8 else LIN))
    I *= 1 - sh[..., None] * np.array([.60, .565, .50], np.float32)
    for q, p in items:
        k = KIND[p.lower()]
        c = "o" if q == him or q in orange else "w" if p.isupper() else "b"
        S, (ox, oy, U) = piece(c, k)
        r, (fx, fy) = px / U, pt(*foot(q))
        if r < .55:                                     # shrink in two steps: no jagged edges
            S, r, ox, oy = cv2.resize(S, None, fx=.5, fy=.5, interpolation=AREA), r * 2, ox / 2, oy / 2
        L = cv2.warpAffine(S, np.float32([[r, 0, fx - r * ox], [0, r, fy - r * oy]]), (W, H), flags=LIN)
        I = I * (1 - L[..., 3:]) + L[..., :3]
    return I


def develop(I, seed=1, sat=1.0):
    x = np.maximum(I, 0)
    x = np.where(x < .72, x, .72 + (1 - np.exp(-(x - .72) / .36)) * .30)
    v = np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 1e-9, None) ** (1 / 2.4) - .055)
    v = v + .30 * (v - .5) * v * (1 - v)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    v = v * (1 - .055 * (((xx - 540) / 540) ** 2 + ((yy - 960) / 960) ** 2) / 2)[..., None]
    v += np.random.default_rng(seed).normal(0, .0065, (H, W, 1)).astype(np.float32)
    return np.clip(v * 255 + .5, 0, 255).astype(np.uint8)


def at(ply):
    return P.game()[0][ply - 1]


def save(name, I):
    cv2.imwrite(str(B / f"stills/{name}.png"), develop(I)[..., ::-1])


def hook():
    I = (cv2.imread(str(B / "plates/hook.png"), -1)[..., ::-1].astype(np.float32) / 65535) ** 2 * 8
    I = cv2.resize(I, (W, H), interpolation=CUB) if I.shape[0] != H else I.copy()
    I *= .92
    words(I, "nobody", 262, 330)
    words(I, "looked at him.", 146, 484)
    save("b1", I)


def middle():
    m = at(23)
    I = board(m["after"], (BX + 5.05 * SQ, 1.40, 540), track=[chess.E2, chess.E3, chess.E4, chess.E5, chess.E6], full=[], him=chess.F7)
    words(I, "in three steps", 142, 300)
    words(I, "he took a rook.", 142, 450, ORANGE * np.array([1, 1, 1]))
    save("b2", I)


def mate():
    m = at(37)
    I = board(m["after"], (540, 1.0, 540), track=[chess.E2, chess.E3, chess.E4, chess.E5, chess.E6, chess.E8], full=[chess.F8, chess.F7],
              orange=(chess.D6, chess.F1), beams=((chess.F1, chess.F8, .30), (chess.D6, chess.F8, .30)))
    words(I, "mate.", 262, 312, ORANGE)
    words(I, "through the door", 104, 432)
    words(I, "he left open.", 104, 540)
    save("b3", I)


if __name__ == "__main__":
    for f in sys.argv[1:] or ("hook", "middle", "mate"):
        globals()[f]()
