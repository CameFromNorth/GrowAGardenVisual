"""Type: Saira, narrowest, heaviest, slanted.  Words are shot in from the right, stop dead on the beat and keep one fine cut of speed.  And the match clock."""
import math
from pathlib import Path

import numpy as np
import skia

import plan as P

HERE = Path(__file__).resolve().parent
WHITE, BLUE, DEEP = skia.Color(247, 250, 255), skia.Color(58, 132, 255), skia.Color(4, 8, 18)


def smooth(x):
    x = min(1, max(0, x))
    return x * x * (3 - 2 * x)


class Type:
    def __init__(s):
        s.tf = skia.Typeface.MakeFromFile(str(HERE / "fonts/Saira-CondensedBlackItalic.ttf"))

    def font(s, size):
        f = skia.Font(s.tf, size)
        f.setSubpixel(True)
        f.setEdging(skia.Font.Edging.kAntiAlias)
        return f

    @staticmethod
    def parts(ln):
        out, hot, buf = [], False, ""
        for ch in ln:
            if ch in "{}":
                if buf:
                    out.append((buf, hot))
                buf, hot = "", ch == "{"
            else:
                buf += ch
        if buf:
            out.append((buf, hot))
        return out

    def width(s, ln, f):
        return sum(f.measureText(a) for a, _ in s.parts(ln))

    def path(s, ln, f, x, y):
        """glyph outlines of the white and of the blue part"""
        w, b = skia.Path(), skia.Path()
        for tx, hot in s.parts(ln):
            g = f.textToGlyphs(tx)
            pos = f.getPos(g, skia.Point(x, y))
            for gl, p in zip(g, pos):
                q = f.getPath(gl)
                if q is not None:
                    q.offset(p.x(), p.y())
                    (b if hot else w).addPath(q)
            x += f.measureText(tx)
        return w, b

    def line(s, c, ln, cx, y, size, d=9.0, out=1.0, shade=1.0, streak=1.0):
        """one line with its baseline at y.  d: seconds since it landed (< 0 = still flying in), out: 1 .. 0 leaving"""
        f = s.font(size)
        w = s.width(ln, f)
        x = cx - w / 2
        fly = max(0.0, -d / .10)
        if fly > 1.6:
            return
        dx = 760 * fly ** 1.4 - 900 * (1 - out) ** 2
        jolt = 9 * math.exp(-max(0, d) / .05) * math.sin(max(0, d) * 90) if d >= 0 else 0
        W_, B_ = s.path(ln, f, x + dx + jolt, y)
        a = int(255 * min(1, 1.15 - .5 * fly) * smooth(out * 1.6))
        if a <= 3:
            return
        if shade:                                       # a calm ground so that every word can be read
            for q in (W_, B_):
                c.drawPath(q, skia.Paint(Color=skia.Color(2, 4, 10, int(.80 * a * shade)), AntiAlias=True, Style=skia.Paint.kStrokeAndFill_Style, StrokeWidth=size * .16, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, size * .11)))
        # cut and torn only while they come and go; in between the words stand whole
        cut_ = max(1.0 if d < 0 else math.exp(-d / .065), smooth((1 - out) * 1.8))
        S_ = streak * (4.0 * fly + 2.6 * (cut_ if d >= 0 else 0) + 4 * (1 - out))
        if S_ > .05:
            r = np.random.default_rng(int(size) + len(ln))
            c.save()
            u = skia.Path(W_)
            u.addPath(B_)
            for k in range(26):
                yy = y - size * r.uniform(-.02, .74)
                h = size * r.uniform(.006, .022)
                L = size * r.uniform(.25, 1.0) * S_
                xe = x + dx + w * r.uniform(.15, 1.0)
                p = skia.Path()
                p.addPoly([skia.Point(xe, yy - h), skia.Point(xe + L, yy - h * .2), skia.Point(xe, yy + h)], True)
                col = skia.Color(120, 170, 255, int(a * .55)) if r.random() < .5 else skia.Color(240, 246, 255, int(a * .5))
                c.drawPath(p, skia.Paint(Color=col, AntiAlias=True))
            c.restore()
        if B_.countPoints():
            c.drawPath(B_, skia.Paint(Color=skia.Color(40, 110, 255, int(a * .85)), AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, size * .13)))
        # two halves, cut on a slant and pushed apart by a hair
        cut = y - size * .335
        whole = cut_ < .03
        for up in (True,) if whole else (True, False):
            c.save()
            q = skia.Path()
            m = 2000
            sl = .055
            if up:
                q.addPoly([skia.Point(-m, -m), skia.Point(3 * m, -m), skia.Point(3 * m, cut - sl * (3 * m - cx)), skia.Point(-m, cut + sl * (m + cx))], True)
            else:
                q.addPoly([skia.Point(-m, cut + sl * (m + cx) + size * .024 * cut_), skia.Point(3 * m, cut - sl * (3 * m - cx) + size * .024 * cut_), skia.Point(3 * m, 3 * m), skia.Point(-m, 3 * m)], True)
            if not whole:
                c.translate(size * (.060 if up else -.040) * cut_, 0)
                c.clipPath(q, True)
            for pth, col in ((W_, WHITE), (B_, BLUE)):
                p = skia.Paint(Color=col, AntiAlias=True)
                if col == BLUE:                         # lit from above, so that blue stays bright on a phone
                    p.setShader(skia.GradientShader.MakeLinear([skia.Point(0, y - size * .76), skia.Point(0, y)], [skia.Color(150, 204, 255), skia.Color(66, 144, 255), skia.Color(30, 100, 255)], [0.0, .42, 1.0]))
                p.setAlpha(a)
                c.drawPath(pth, p)
            c.restore()

    def block(s, c, txt, top, bottom, ds, out=1.0, maxw=930, big=250, cx=540, gap=.10, shade=1.0, fs=None):
        """lines of a sentence, each as large as the room allows.  ds: seconds since each line landed; fs: relative sizes"""
        ls = txt.split("|")
        n = len(ls)
        f = s.font(100)
        fs = fs or [1.0] * n
        size = min([big] + [maxw / (s.width(l, f) / 100) / q for l, q in zip(ls, fs)])
        size = min(size, (bottom - top) / (sum(fs) * .78 + gap * (n - 1)))
        tot = size * (sum(fs) * .78 + gap * (n - 1))
        y = top + (bottom - top - tot) / 2
        for i, (l, q) in enumerate(zip(ls, fs)):
            z = size * q
            if ds[i] > -.17:
                s.line(c, l, cx + (i - (n - 1) / 2) * size * -.10, y + z * .74, z, ds[i], out, shade)
            y += z * .78 + size * gap

    PLACE = {76: (226, 456, 260), 78: (226, 560, 250), 98.6: (232, 470, 200), 104: (232, 500, 220), 108: (356, 610, 210), 136: (350, 530, 230), 147: (226, 456, 280), 150: (232, 640, 230), 155.3: (232, 500, 210)}

    def words(s, c, t):
        for a, b, tx, on in P.SUBS:
            ta, tb = P.T(a), P.T(b)
            if ta - .16 <= t < tb + .10:
                top, bot, big = s.PLACE.get(a, (232, 456, 200))
                s.block(c, tx, top, bot, [t - P.T(o) if o > P.B_IN else 9.0 for o in on], 1 - smooth((t - tb + .19) / .14), big=big)
        for i, tx in P.COUNT.items():                   # one. two. three.: under the row, on the hit
            ta, tb = P.T(P.LAND[i]), P.T(P.LAND[i] + 1.4)
            if ta - .16 <= t < tb + .10:
                s.block(c, "{" + tx + "}", 350, 520, [t - ta], 1 - smooth((t - tb + .19) / .14), big=215)
        k = smooth((t - P.T(156.5)) / .3) * smooth((P.T(160.6) - t) / .15)
        if k > 0:                                       # small: this game was never played
            f = s.font(46)
            tx = "game composed by CamefromXegave"
            c.drawString(tx, 540 - f.measureText(tx) / 2, 1560, f, skia.Paint(Color=skia.Color(200, 220, 255, int(235 * k)), AntiAlias=True))

    def tag(s, c, tx, k, y=300):
        """a small slanted plate for what was not played"""
        f = s.font(62)
        w = f.measureText(tx) + 70
        x0, h = 540 - w / 2, 80
        c.save()
        c.translate(-60 * (1 - k), 0)
        p = skia.Path()
        p.addPoly([skia.Point(x0 + 17, y), skia.Point(x0 + w + 17, y), skia.Point(x0 + w, y + h), skia.Point(x0, y + h)], True)
        c.drawPath(p, skia.Paint(Color=skia.Color(247, 250, 255, int(255 * k)), AntiAlias=True))
        c.drawString(tx, x0 + 41, y + 61, f, skia.Paint(Color=skia.Color(6, 14, 34, int(255 * k)), AntiAlias=True))
        c.restore()

    def clock(s, c, t, txt, x=540, y=150, k=1.0, hot=0.0):
        """a slanted plate; the added minutes stand on a blue one"""
        m, plus = (txt.split("+") + [""])[:2]
        f = s.font(74)
        w = 168.0
        w2 = 104.0 if plus else 0
        c.save()
        c.translate(x, y)
        c.scale(k, k)
        sk = .20

        def plate(x0, x1, col, h=78):
            p = skia.Path()
            p.addPoly([skia.Point(x0 + sk * h, 0), skia.Point(x1 + sk * h, 0), skia.Point(x1, h), skia.Point(x0, h)], True)
            c.drawPath(p, skia.Paint(Color=col, AntiAlias=True))
            return p
        W2 = w + (w2 + 8 if plus else 0)
        L = -W2 / 2 - 8
        p = plate(L, L + w, skia.Color(6, 11, 22, 235))
        c.drawPath(p, skia.Paint(Color=skia.Color(150, 178, 220, 120), Style=skia.Paint.kStroke_Style, StrokeWidth=2, AntiAlias=True))
        if hot:
            c.drawPath(p, skia.Paint(Color=skia.Color(247, 250, 255, int(255 * hot)), AntiAlias=True))
        col = DEEP if hot > .5 else WHITE
        tw = f.measureText("00:00") if ":" in m else f.measureText(m)
        c.drawString(m, L + w / 2 - tw / 2 + 8, 65, f, skia.Paint(Color=col, AntiAlias=True))
        if plus:
            plate(L + w + 8, L + w + 8 + w2, skia.Color(28, 98, 250))
            f2 = s.font(74)
            tw = f2.measureText("+" + plus)
            c.drawString("+" + plus, L + w + 8 + w2 / 2 - tw / 2 + 8, 65, f2, skia.Paint(Color=WHITE, AntiAlias=True))
        c.restore()
