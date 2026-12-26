"""Captions, start lights, rev counter, result board."""
import math

import skia

import art
import game as G
from art import SMP, c4, font

T = G.T
CXT = 520                                              # text centre (keeps 110 px free on the right)
CARD, LOOP = 302, 317.4                                # result board in / out (beats)
WHITE, INK = (255, 255, 255), (12, 10, 30)
#  in, out (beats), lines, colour, size, y of the first baseline
CAPS = [
    (112, 119.7, ["CAN 3 PAWNS", "OUTRUN A QUEEN?"], (255, 62, 140), 104, 262),
    (122.6, 133.4, ["McDONNELL", "vs LA BOURDONNAIS"], (38, 226, 255), 76, 226, "London, 1834"),
    (137, 150, ["WATCH", "THESE THREE"], (255, 190, 36), 98, 250),
    (176.4, 185, ["PASSED PAWN.", "OPEN ROAD."], (255, 62, 140), 96, 250),
    (204.1, 211.5, ["THIRD ENGINE", "IS ON"], (255, 190, 36), 98, 250),
    (218.0, 224, ["WHITE TAKES", "A ROOK"], (150, 160, 205), 94, 236),
    (224, 230, ["GO!"], (70, 255, 130), 230, 350),
    (244, 250.5, ["ONE SQUARE", "TO GO"], (255, 190, 36), 104, 258),
    (256.2, 263, ["ALL THREE", "FLAT OUT"], (38, 226, 255), 104, 258),
    (268, 274.5, ["TWO PAWNS,", "ONE SQUARE AWAY"], (255, 62, 140), 88, 250),
    (280, 286, ["BLACK GIVES", "UP THE QUEEN"], (255, 62, 60), 98, 258),
    (288.2, 296.0, ["PHOTO FINISH"], (38, 226, 255), 120, 300),
    (296.0, 301.8, ["WHITE RESIGNS"], (255, 190, 36), 110, 300),
]


def cl(x, a=0., b=1.):
    return max(a, min(b, x))


def ss(x):
    x = cl(x)
    return x * x * (3 - 2 * x)


class Hud:
    def __init__(self, sc):
        self.sc = sc
        self.steps = sc.steps
        self.pt = [r["t"] for r in sc.plies]

    def text(self, c, s, x, y, size, col=WHITE, stroke=0, off=None, align=0, w="black", sx=1.0, a=1.0, maxw=None):
        f = font(size, w, sx)
        wd = f.measureText(s)
        if maxw and wd > maxw:
            return self.text(c, s, x, y, size * maxw / wd, col, stroke, off, align, w, sx, a)
        X = x - wd / 2 if align == 0 else x - wd if align > 0 else x
        if off:
            for k in (1.0, .5):
                c.drawString(s, X + off[0] * k, y + off[1] * k, f, skia.Paint(Color=c4(off[2], a), AntiAlias=True, Style=skia.Paint.kStrokeAndFill_Style, StrokeWidth=stroke or 1, StrokeJoin=skia.Paint.kRound_Join))
        if stroke:
            c.drawString(s, X, y, f, skia.Paint(Color=c4(INK, a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=stroke, StrokeJoin=skia.Paint.kRound_Join))
        c.drawString(s, X, y, f, skia.Paint(Color=c4(col, a), AntiAlias=True))
        return wd

    def draw(self, c, t, b):
        if 122 <= b < CARD + .4:
            self.dash(c, t, b)
        if b < 122:
            self.lights(c, b, ((114, 0), (116, 1), (118, 2)), 120, 492)
        if 218.8 <= b < 226:
            self.lights(c, b, ((220, 0), (221, 1), (222, 2)), 224, 440)
        for cap in CAPS:
            if cap[0] <= b < cap[1]:
                self.caption(c, b, *cap)
        if CARD - .2 <= b < LOOP + 1.6:
            self.card(c, b)

    def caption(self, c, b, b0, b1, lines, col, size, y, sub=None):
        first = b0 == 112
        for k, s in enumerate(lines):
            u = 1.0 if first else cl((b - b0 - .12 * k) / .7)
            u = 1 - (1 - u) ** 4
            v = cl((b - b1 + .6) / .6) ** 2
            x = CXT + (1 - u) * 1100 - v * 1200
            if u <= 0:
                continue
            yy = y + k * size * 1.04
            f = font(size, "black")
            wd = min(860, f.measureText(s))
            if len(lines) > 1 and k == len(lines) - 1 or len(lines) == 1 and s != "GO!":   # slanted slab behind the last line
                p = skia.Path(); h = size * .80
                p.moveTo(x - wd / 2 - 26, yy - h - 4); p.lineTo(x + wd / 2 + 44, yy - h - 4); p.lineTo(x + wd / 2 + 26, yy + 16); p.lineTo(x - wd / 2 - 44, yy + 16); p.close()
                c.save(); c.translate(9, 10); c.drawPath(p, skia.Paint(Color=c4(INK), AntiAlias=True)); c.restore()
                c.drawPath(p, skia.Paint(Color=c4(col), AntiAlias=True))
                lum = .3 * col[0] + .59 * col[1] + .11 * col[2]
                self.text(c, s, x, yy, size, INK if lum > 120 else WHITE, maxw=860)
            else:
                big = s == "GO!"
                sc = 1 + (.35 * math.exp(-(b - b0) / .35) if big else 0)
                c.save(); c.translate(x, yy - size * .35); c.scale(sc, sc); c.translate(-x, -(yy - size * .35))
                self.text(c, s, x, yy, size, WHITE, stroke=size * .15, off=(8, 9, INK if not big else col), maxw=860)
                c.restore()
        if sub:
            a = ss((b - b0 - .8) / .6) * (1 - ss((b - b1 + .8) / .5))
            self.text(c, sub, CXT, y + len(lines) * size * 1.04 + 4, 50, WHITE, stroke=9, w="xb", a=a)
        if lines[-1] == "THESE THREE":                  # three little racers under the words
            for i in range(3):
                u = 1 - (1 - cl((b - b0 - .8 - .5 * i) / .8)) ** 3
                v = cl((b - b1 + .6) / .6) ** 2
                w = 128
                c.drawImageRect(self.sc.rac[i], skia.Rect.MakeXYWH(CXT - 200 + i * 136 - v * 1200, 372 + (1 - u) * 60, w, w), SMP, skia.Paint(Alphaf=u))

    def lights(self, c, b, reds, go, y):
        """three start lamps on a gantry"""
        x0, R = 540, 44
        a = 1 - ss((b - go - 1.0) / .8)
        if a <= 0:
            return
        dy = -(1 - a) * 300 - (1 - ss((b - reds[0][1] - go + 7) / .8 if go != 120 else 1)) * 300
        c.save(); c.translate(0, dy)
        c.drawRoundRect(skia.Rect.MakeXYWH(x0 - 202, y - 62, 404, 124), 26, 26, skia.Paint(Color=c4((190, 205, 245)), AntiAlias=True))
        c.drawRoundRect(skia.Rect.MakeXYWH(x0 - 196, y - 56, 392, 112), 22, 22, skia.Paint(Color=c4((14, 13, 32)), AntiAlias=True))
        for at, k in reds:
            x = x0 - 124 + 124 * k
            on = b >= at or b >= go
            col = ((70, 255, 130) if b >= go else (255, 42, 56)) if on else (52, 40, 62)
            c.drawCircle(x, y, R, skia.Paint(Color=c4(col), AntiAlias=True))
            if on:
                c.drawCircle(x - 12, y - 14, 11, skia.Paint(Color=c4((255, 255, 255), .75), AntiAlias=True))
                g = skia.GradientShader.MakeRadial(skia.Point(x, y), 170, [c4(col, .55), c4(col, 0)])
                c.drawCircle(x, y, 170, skia.Paint(Shader=g, BlendMode=skia.BlendMode.kPlus))
        c.restore()

    # ---------------------------------------------------------------- rev counter: squares driven by the three pawns
    def dash(self, c, t, b):
        n = sum(1 for x in self.pt if x <= t)
        s = self.steps[n]
        prev = self.steps[n - 1] if n else 0
        age = t - self.pt[n - 1] if n else 9
        val = s / 15 if s == prev else (prev + (s - prev) * (1 - math.exp(-age / .07))) / 15
        gear = 1 + s // 3
        pg = 1 + prev // 3
        y0 = (1 - ss((b - 122) / 2)) * 420 + ss((b - CARD + 1.2) / 1.6) * 420
        c.save(); c.translate(0, y0)
        cx, cy, R = 540, 2010, 545
        A0, A1 = 226., 314.
        # face
        c.drawCircle(cx, cy, R + 26, skia.Paint(Color=c4((190, 205, 245)), AntiAlias=True))
        c.drawCircle(cx, cy, R + 20, skia.Paint(Color=c4((13, 12, 30)), AntiAlias=True))
        rev = val
        if s:                                           # the engine breathes on the beat, dips after a gear change
            rev = val + .012 * math.exp(-((b % 2) / .6)) + .006 * math.sin(t * 50)
            if gear != pg and age < .5:
                rev -= .10 * math.sin(math.pi * cl(age / .5)) * (1 if age > .1 else 0)
        nseg = 45
        for k in range(nseg):
            u = (k + .5) / nseg
            a = A0 + (A1 - A0) * u
            red = u > .8
            lit = u <= rev
            col = (255, 52, 72) if red else (38, 226, 255) if u < .4 else (255, 190, 36) if u > .6 else (150, 240, 170)
            c.save(); c.rotate(a + 90, cx, cy)
            c.drawRoundRect(skia.Rect.MakeXYWH(cx - 6.5, cy - R + 4, 13, 46 if k % 5 != 2 else 58), 4, 4, skia.Paint(Color=c4(col, 1 if lit else .20), AntiAlias=True))
            c.restore()
        a = A0 + (A1 - A0) * cl(rev, 0, 1.01)            # needle
        c.save(); c.rotate(a + 90, cx, cy)
        p = skia.Path(); p.moveTo(cx - 9, cy - R + 74); p.lineTo(cx - 3, cy - R - 6); p.lineTo(cx + 3, cy - R - 6); p.lineTo(cx + 9, cy - R + 74); p.close()
        c.drawPath(p, skia.Paint(Color=c4(INK), Style=skia.Paint.kStroke_Style, StrokeWidth=8, AntiAlias=True)); c.drawPath(p, skia.Paint(Color=c4(WHITE), AntiAlias=True))
        c.restore()
        # gear
        pop = 1 + (.5 * math.exp(-age / .12) if gear != pg else 0)
        c.save(); c.translate(600, 1584); c.scale(pop, pop)
        self.text(c, str(gear), 0, 14, 78, (255, 235, 150) if gear != pg and age < .5 else WHITE)
        c.restore()
        self.text(c, "GEAR", 568, 1596, 40, (176, 190, 235), w="xb", align=1)
        # three lanes: how far each pawn has come from its start square to the finish line
        for i in range(3):
            pc = next(q for q in self.sc.pieces if q.racer == i)
            r0, r1, tl = 6, 6, -9
            for (tt, q, _) in pc.path:
                if tt <= t:
                    r0, r1, tl = r1, q // 8, tt
            r = r0 + (r1 - r0) * (1 - math.exp(-(t - tl) / .08))
            y, x0, x1 = 1652 + i * 62, 262, 806
            c.drawRoundRect(skia.Rect.MakeLTRB(x0, y - 4, x1, y + 4), 4, 4, skia.Paint(Color=c4((62, 62, 110)), AntiAlias=True))
            x = x1 - (x1 - x0) * r / 6
            c.drawRoundRect(skia.Rect.MakeLTRB(x0 - 34, y - 5, x, y + 5), 5, 5, skia.Paint(Color=c4(art.COL[i]), AntiAlias=True))
            for a_ in range(2):
                for b_ in range(4):
                    c.drawRect(skia.Rect.MakeXYWH(x1 + a_ * 14, y - 28 + b_ * 14, 14, 14), skia.Paint(Color=c4(WHITE if (a_ + b_) % 2 else (40, 40, 70))))
            c.drawImageRect(self.sc.rac[i], skia.Rect.MakeXYWH(x - 34, y - 40, 68, 68), SMP)
        c.restore()

    # ---------------------------------------------------------------- result board
    def card(self, c, b):
        rows = [(2, "1st", "f2", "move 27"), (0, "2nd", "d2", "move 33"), (1, "3rd", "e2", "move 37")]
        u = 1 - (1 - cl((b - CARD) / 1.4)) ** 4
        v = cl((b - LOOP) / 1.2) ** 2
        a = u * (1 - v)
        c.drawRect(skia.Rect.MakeWH(1080, 1920), skia.Paint(Color=c4((8, 7, 28), .74 * a)))
        c.save(); c.translate(-(1 - u) * 300 - v * 1200, 0)
        self.text(c, "THEY DID.", CXT, 372, 146, WHITE, stroke=20, off=(9, 10, (255, 62, 140)), a=a)
        self.text(c, "3 pawns outran a queen", CXT, 452, 56, (214, 224, 255), w="xb", a=a, maxw=860)
        c.restore()
        for k, (i, pl, sq, mv) in enumerate(rows):
            w = 1 - (1 - cl((b - CARD - .8 - .8 * k) / 1.1)) ** 4
            if w <= 0:
                continue
            x0, y0 = 70 + (1 - w) * 1100 - v * 1200, 520 + k * 232
            p = skia.Path(); p.moveTo(x0 + 36, y0); p.lineTo(x0 + 900, y0); p.lineTo(x0 + 864, y0 + 200); p.lineTo(x0, y0 + 200); p.close()
            c.save(); c.translate(10, 12); c.drawPath(p, skia.Paint(Color=c4((4, 4, 16)), AntiAlias=True)); c.restore()
            c.drawPath(p, skia.Paint(Color=c4((30, 30, 66)), AntiAlias=True))
            q = skia.Path(); q.moveTo(x0 + 36, y0); q.lineTo(x0 + 264, y0); q.lineTo(x0 + 228, y0 + 200); q.lineTo(x0, y0 + 200); q.close()
            c.drawPath(q, skia.Paint(Color=c4(art.COL[i]), AntiAlias=True))
            self.text(c, pl, x0 + 128, y0 + 132, 92, INK)
            c.drawImageRect(self.sc.rac[i], skia.Rect.MakeXYWH(x0 + 262, y0 + 6, 186, 186), SMP)
            self.text(c, sq, x0 + 462, y0 + 134, 96, WHITE, align=-1)
            self.text(c, mv, x0 + 846, y0 + 128, 52, (200, 212, 250), w="xb", align=1)
        z = ss((b - CARD - 3) / 1.2) * (1 - v)
        self.text(c, "McDonnell – La Bourdonnais", CXT, 1300, 56, WHITE, w="xb", a=z, maxw=860)
        self.text(c, "London 1834  ·  0–1", CXT, 1374, 56, WHITE, w="xb", a=z)
        self.text(c, "CamefromXegave", CXT, 1470, 42, (168, 182, 230), w="xb", a=z)
