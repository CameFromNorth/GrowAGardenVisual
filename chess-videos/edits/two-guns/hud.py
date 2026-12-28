"""What lies on the picture: the row of eight (each one crossed out when he is beaten) and the small slanted board that plays the real moves in time."""
import math

import cv2
import numpy as np
import skia

import plan as P

DIR = P.BUILD / "icons"                                 # the eight heads as flat drawings, made by edits/players/icons.py: a7.png and a7_dim.png (beaten)
CELL, GAP, HIGH, SK = 80, 6, 88, .16
TOP = 246


def sm(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def portraits():
    return {n + e: skia.Image.open(str(DIR / f"{n}{e}.png")).withDefaultMipmaps() for n in P.MEN for e in ("", "_dim")}


class Hud:
    def __init__(s):
        s.pic = portraits()

    # ------------------------------------------------------------ the row of eight
    def shown(s, b):
        """how much of the row is there"""
        if b < 107.9 or P.DARK - .02 <= b < P.GUN1 + .24 or P.GUN2 - .01 <= b < P.GUN2 + .24 or b > 146.4:
            return 0.0
        return sm((146.4 - b) / .3)

    def row(s, c, b):
        o = s.shown(b)
        if o <= 0:
            return
        dead = P.beaten(b)
        w = 8 * CELL + 7 * GAP
        for k, n in enumerate(P.MEN):
            d0 = b - (108 + .22 * k)                    # they step in one after the other
            if d0 < 0:
                continue
            pop = 1 + .55 * math.exp(-d0 * P.BEAT / .05)
            d = b - dead[n] if n in dead else -1
            t = d * P.BEAT
            jolt = math.exp(-t / .07) if d >= 0 else 0
            x, y = 540 - w / 2 + k * (CELL + GAP), TOP - 60 * (1 - o)
            c.save()
            c.translate(x + CELL / 2 + 9 * jolt * math.sin(t * 90), y + HIGH / 2 + 5 * jolt)
            c.scale(pop * (1 + .22 * jolt), pop * (1 + .22 * jolt))
            p = skia.Path()
            q = SK * HIGH / 2
            p.addPoly([skia.Point(-CELL / 2 + q, -HIGH / 2), skia.Point(CELL / 2 + q, -HIGH / 2), skia.Point(CELL / 2 - q, HIGH / 2), skia.Point(-CELL / 2 - q, HIGH / 2)], True)
            col = skia.Color(6, 11, 22, int(232 * o)) if d < 0 else skia.Color(*(int(a + (z - a) * min(1, t / .5)) for a, z in zip((40, 120, 255), (18, 58, 150))), int(240 * o))
            c.drawPath(p, skia.Paint(Color=col, AntiAlias=True))
            c.save()
            c.clipPath(p, True)
            im = s.pic[n if d < 0 else n + "_dim"]
            hh = HIGH * 1.02
            ww = hh * im.width() / im.height()
            r = skia.Rect(-ww / 2, HIGH / 2 - hh, ww / 2, HIGH / 2)                        # they rise from the lower edge of the cell
            c.drawImageRect(im, r, skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear), skia.Paint(Alphaf=o * (1 if d < 0 else .8)))
            c.restore()
            last = b >= P.LEFT and n == "h7" and d < 0
            beat_ = .5 + .5 * math.cos((b % 1) * 2 * math.pi) if last else 0
            c.drawPath(p, skia.Paint(Color=skia.Color(150 + int(90 * beat_), 178 + int(70 * beat_), 255, int((130 + 125 * beat_) * o)) if d < 0 else skia.Color(120, 176, 255, int(230 * o)), Style=skia.Paint.kStroke_Style, StrokeWidth=2.2 + 2.5 * beat_, AntiAlias=True))
            if d >= 0:                                  # crossed out: two strokes with a brush
                for j, (a, z) in enumerate((((-.40, -.40), (.40, .42)), ((.42, -.38), (-.40, .40)))):
                    e = sm((t - .05 * j) / .07)
                    if e <= 0:
                        continue
                    x0, y0, x1, y1 = a[0] * CELL, a[1] * HIGH, z[0] * CELL, z[1] * HIGH
                    x1, y1 = x0 + (x1 - x0) * e, y0 + (y1 - y0) * e
                    L = math.hypot(x1 - x0, y1 - y0) or 1
                    nx, ny = -(y1 - y0) / L, (x1 - x0) / L
                    h = skia.Path()
                    h.addPoly([skia.Point(x0 - nx * 2, y0 - ny * 2), skia.Point(x0 + (x1 - x0) * .4 - nx * 8, y0 + (y1 - y0) * .4 - ny * 8), skia.Point(x1, y1), skia.Point(x0 + (x1 - x0) * .5 + nx * 7, y0 + (y1 - y0) * .5 + ny * 7), skia.Point(x0 + nx * 5, y0 + ny * 5)], True)
                    c.drawPath(h, skia.Paint(Color=skia.Color(4, 8, 20, int(255 * o)), Style=skia.Paint.kStrokeAndFill_Style, StrokeWidth=6, AntiAlias=True))
                    c.drawPath(h, skia.Paint(Color=skia.Color(244, 249, 255, int(255 * o)), AntiAlias=True))
            c.restore()

    # ------------------------------------------------------------ the small board
    SIZE, PX, PY = 356, 46, 1140                        # its place: lower left, over the grass

    def place(s, b):
        """how far it has slid in (0..1)"""
        if 140.24 <= b < 141.0:                         # once more: the double check
            return 1.0
        return sm((b - 111.05) / .3) * sm((137.9 - b) / .3)

    def panel(s, a, small, b, k):
        """small: float picture of the board (square) -> laid on the picture as a slanted panel"""
        o = s.place(b)
        if o <= 0:
            return a
        n = small.shape[0]
        S_, sl = s.SIZE * k, .13
        x0, y0 = (s.PX - 560 * (1 - o)) * k, s.PY * k
        jolt = sum(math.exp(-(b - x) * P.BEAT / .06) for i, x in P.LAND.items() if i >= 34 and 0 <= b - x < .6) * 5 * k
        y0 += jolt
        q = S_ / n
        M = np.float32([[q, -sl * q, x0 + sl * S_], [0, q, y0]])
        h, w = a.shape[:2]
        im = cv2.warpAffine(small, M, (w, h), flags=cv2.INTER_AREA if q < 1 else cv2.INTER_LINEAR)
        P_ = np.array([[x0 + sl * S_, y0], [x0 + sl * S_ + S_, y0], [x0 + S_, y0 + S_], [x0, y0 + S_]], np.float32)
        m, e, d = (np.zeros((h, w), np.uint8) for _ in range(3))
        f = lambda g: [np.round((P_ + (P_ - P_.mean(0)) / np.linalg.norm(P_ - P_.mean(0), axis=1, keepdims=True) * g * 1.41 * k) * 16).astype(np.int32)]
        cv2.fillPoly(m, f(0), 255, cv2.LINE_AA, 4)
        cv2.fillPoly(e, f(7), 255, cv2.LINE_AA, 4)
        cv2.fillPoly(d, f(13), 255, cv2.LINE_AA, 4)
        m, e, d = (x.astype(np.float32)[..., None] / 255 for x in (m, e, d))
        a = a * (1 - d) + np.array([4, 7, 16], np.float32) * d
        a = a * (1 - e) + np.array([244, 249, 255], np.float32) * e
        return a * (1 - m) + im * m
