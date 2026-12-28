"""Text that is first braille and then letters.  Plain grade 1 braille (letters, digits with number sign, full stop, colon)."""
import math
from pathlib import Path

import cv2
import numpy as np
import skia

import plan as P
import weave as Wv

HERE = Path(__file__).resolve().parent
_L = "abcdefghij"
_D = {"a": 1, "b": 12, "c": 14, "d": 145, "e": 15, "f": 124, "g": 1245, "h": 125, "i": 24, "j": 245}
DOTS = {c: {int(x) for x in str(v)} for c, v in _D.items()}
DOTS |= {chr(ord("k") + i): DOTS[c] | {3} for i, c in enumerate(_L)}
DOTS |= dict(u=DOTS["a"] | {3, 6}, v=DOTS["b"] | {3, 6}, w={2, 4, 5, 6}, x=DOTS["c"] | {3, 6}, y=DOTS["d"] | {3, 6}, z=DOTS["e"] | {3, 6})
DOTS |= {str((i + 1) % 10): DOTS[c] for i, c in enumerate(_L)}
DOTS |= {".": {2, 5, 6}, ":": {2, 5}, ",": {2}, "#": {3, 4, 5, 6}}
SIZE = 104
INK, TEAL, DTEAL, WHITE = skia.Color(26, 27, 30), skia.Color(52, 232, 206), skia.Color(0, 142, 126), skia.Color(246, 250, 249)


def smooth(x):
    x = min(1, max(0, x))
    return x * x * (3 - 2 * x)


class Words:
    def __init__(s):
        s.tf = skia.Typeface.MakeFromFile(str(HERE / "fonts/AtkinsonHyperlegibleNext-720.ttf"))      # static cut of the variable font at weight 720
        s.f = skia.Font(s.tf, SIZE)
        s.f.setSubpixel(True)
        s.f.setEdging(skia.Font.Edging.kAntiAlias)
        s.small = skia.Font(s.tf, 40)
        s.small.setSubpixel(True)
        s.strips = {}

    def layout(s, line):
        """[(char, x, advance, teal)], width; a number gets its braille sign as an extra cell that has no letter"""
        out, x, red, num = [], 0.0, False, False
        for ch in line:
            if ch in "{}":
                red = ch == "{"
                continue
            if ch.isdigit() and not num:
                num = True
                out.append(("#", x - 44, 44, red))      # stands in front of the number while it is braille
            if not ch.isdigit():
                num = False
            w = s.f.measureText(ch) - 1.5
            out.append((ch, x, w, red))
            x += w
        return out, x

    def strip(s, w, k):
        """a piece of gauze bandage, w px long, frayed ends"""
        key = (int(w), k)
        if key not in s.strips:
            h, W = 142, int(w)
            op, H = Wv.weave(h * 2, W * 2, max(8, W // 7), 20, fill=.78, seed=20 + k, wobble=.10)
            sh = .80 + .24 * cv2.GaussianBlur(H, (0, 0), .9) + .05 * Wv.vn(h * 2, W * 2, (40, 260), 31 + k)
            al = .55 + .45 * op
            r = np.random.default_rng(40 + k)
            Y, X = np.mgrid[0:h * 2, 0:W * 2].astype(np.float32)
            jag = np.repeat(r.uniform(0, 34, h * 2 // 7 + 2), 7)[:h * 2][:, None]
            jag2 = np.repeat(r.uniform(0, 34, h * 2 // 7 + 2), 7)[:h * 2][:, None]
            e = np.minimum(X - jag, 2 * W - 1 - X - jag2)
            al *= np.clip(e, 0, 1) * np.clip(np.minimum(Y, 2 * h - 1 - Y) - 2 + 1.2 * Wv.vn(h * 2, W * 2, 30, 7), 0, 1)
            v = np.clip(sh, 0, 1) * 255
            a = np.dstack([v, v, v, al * 255])
            a = cv2.resize(a, (W, h), interpolation=cv2.INTER_AREA)
            a[..., :3] *= a[..., 3:] / 255
            s.strips[key] = skia.Image.fromarray(a.round().astype(np.uint8).copy(order="C"), alphaType=skia.kPremul_AlphaType)
        return s.strips[key]

    def cell(s, c, ch, x, w, y, k, col, a, emboss):
        """braille cell of character ch, squeezed by k"""
        if ch == " " or k <= .01:
            return
        cx, cy, p, r = x + w / 2, y - 36, 23.0, 8.6
        d = DOTS.get(ch, set())
        for n in range(1, 7):
            px, py = cx + (-.5 if n < 4 else .5) * p, cy + ((n - 1) % 3 - 1) * p * k
            on = n in d
            if emboss:
                if on:
                    c.drawOval(skia.Rect(px - r + 2, py - r * k + 3, px + r + 2, py + r * k + 3), skia.Paint(Color=skia.Color(60, 62, 66, int(120 * a)), AntiAlias=True))
                    c.drawOval(skia.Rect(px - r, py - r * k, px + r, py + r * k), skia.Paint(Color=skia.Color(40, 42, 46, int(255 * a)), AntiAlias=True))
                else:
                    c.drawOval(skia.Rect(px - 3, py - 3 * k, px + 3, py + 3 * k), skia.Paint(Color=skia.Color(120, 122, 126, int(150 * a)), AntiAlias=True))
            else:
                q = skia.Paint(Color=col, AntiAlias=True)
                q.setAlpha(int((255 if on else 52) * a))
                rr = r if on else 3.2
                c.drawOval(skia.Rect(px - rr, py - rr * k, px + rr, py + rr * k), q)

    def draw(s, c, t):
        for a, b, txt, mark, when in P.SUBS:
            ta, tb = P.T(a), P.T(b)
            pre = 0.0 if a < 0 else .30
            if not ta - pre <= t < tb:
                continue
            paper = 4 <= a < 12
            lines = txt.split("|")
            y = 268.0 if len(lines) == 2 else 330.0
            if mark.startswith("_"):                    # a smaller line below
                y = 212.0
                f = skia.Font(s.tf, 56)
                k = smooth((t - ta - .42) / .2) * smooth((tb - t) / .11)
                w = f.measureText(mark[1:])
                q = skia.Paint(Color=skia.Color(214, 228, 225), AntiAlias=True)
                q.setAlpha(int(255 * k))
                c.drawString(mark[1:], 536 - w / 2, 402 + 10 * (1 - k), f, q)
            elif mark:
                f = s.small
                w = f.measureText(mark)
                al = smooth((t - ta) / .1) * smooth((tb - t) / .1)
                q = skia.Paint(Color=skia.Color(150, 160, 160, int(235 * al)), AntiAlias=True)
                c.drawString(mark, 540 - w / 2, y - 98, f, q)
            n0 = 0
            fit = min(1.0, (860 if paper else 930) / max(s.layout(ln)[1] for ln in lines))
            c.save()
            c.translate(536, y + 40)
            c.scale(fit, fit)
            c.translate(-536, -(y + 40))
            for li, ln in enumerate(lines):
                tl = P.T(when[li]) if when else ta      # this line flips on its own beat
                cells, w = s.layout(ln)
                x0 = 536 - w / 2
                yy = y + li * 116
                c.save()
                if paper:
                    rot, sw = (-1.1, .8)[li % 2], w + 96
                    k = smooth((t - tl + pre) / .16)
                    o = smooth((tb - t) / .10)
                    c.translate(536, yy - 36)
                    c.rotate(rot)
                    c.translate(-536, -(yy - 36))
                    im = s.strip(sw, li)
                    c.save()
                    c.clipRect(skia.Rect(x0 - 60, yy - 140, x0 - 60 + (sw + 24) * k, yy + 80))
                    L = 536 - sw / 2
                    c.drawRect(skia.Rect(L + 10, yy - 96, L + sw - 6, yy + 36), skia.Paint(Color=skia.Color(20, 22, 26, int(105 * o)), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 9)))
                    c.drawImage(im, L, yy - 36 - 71, skia.SamplingOptions(skia.FilterMode.kLinear), skia.Paint(Alphaf=o))
                    c.restore()
                for i, (ch, x, adv, hot) in enumerate(cells):
                    n = n0 + i
                    d = t - tl - .0042 * n              # the flip runs along the line, a quarter of a second in all
                    p = 1.0 if a < 0 else min(1, max(0, d / .15))
                    ap = 1.0 if a < 0 else smooth((t - tl + pre - .004 * n) / .10)
                    out = smooth((tb - t) / .11)
                    col = (DTEAL if hot else INK) if paper else (TEAL if hot else WHITE)
                    if p < .5:
                        s.cell(c, ch, x0 + x, adv, yy, math.cos(math.pi * p), col, ap * out, paper)
                    elif ch != "#":
                        k = -math.cos(math.pi * p) * (1 + .10 * math.exp(-max(0, d - .15) / .05) * (d > .15))
                        c.save()
                        c.translate(x0 + x, yy - 36)
                        c.scale(1, k)
                        if not paper:
                            g = skia.Paint(Color=col if hot else skia.Color(120, 200, 190), AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 15 if hot else 9))
                            g.setAlpha(int((190 if hot else 60) * out))
                            c.drawString(ch, 0, 36, s.f, g)
                            sh = skia.Paint(Color=skia.Color(0, 0, 0, int(150 * out)), AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 5))
                            c.drawString(ch, 0, 39, s.f, sh)
                        q = skia.Paint(Color=col, AntiAlias=True)
                        q.setAlpha(int(255 * out))
                        c.drawString(ch, 0, 36, s.f, q)
                        c.restore()
                n0 += len(cells)
                c.restore()
            c.restore()
