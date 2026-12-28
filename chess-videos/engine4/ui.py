"""Screen-space layer of Stil 4 (drawn on top of the board render, never motion blurred, never rotated):
eval bar + readout chip, move ticker, captions with word pops, big class pops (BRILLIANT / BLUNDER /
CHECKMATE), engine-review recap card, zoom punches and light leaks."""
from __future__ import annotations

import math
from functools import lru_cache

import cairocffi as cairo
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine2 import ease as E
from engine2.sprites import _to_surface

from . import sprites4 as S4
from . import theme as TH

ACCENT = {"yellow": (1.0, 0.84, 0.20), "white": (1, 1, 1), "red": (1.0, 0.30, 0.32), "pink": (1.0, 0.45, 0.75)}


def acc(c):
    if isinstance(c, (list, tuple)):
        return tuple(c)
    if c in TH.CLS:
        r = TH.CLS[c][0]
        return tuple(min(1.0, x * 1.12 + 0.06) for x in r)      # a touch brighter for text on dark
    return ACCENT[c]


@lru_cache(maxsize=4096)
def _surf(key):
    kind, args = key[0], key[1:]
    if kind == "text":
        im = S4.text_img(*args)
    elif kind == "pill":
        im = S4.pill_img(*args)
    else:
        raise KeyError(kind)
    arr = np.asarray(im).astype(np.float32) / 255
    return _to_surface(arr), im.width, im.height


def blit(ctx, key, cx, cy, scale=1.0, alpha=1.0, rot=0.0):
    if alpha <= 0.003 or scale <= 0.01:
        return
    s, w, h = _surf(key)
    ctx.save()
    ctx.translate(cx, cy)
    if rot:
        ctx.rotate(rot)
    ctx.scale(scale, scale)
    ctx.translate(-w / 2, -h / 2)
    ctx.set_source_surface(s, 0, 0)
    ctx.get_source().set_filter(cairo.FILTER_GOOD)
    ctx.paint_with_alpha(min(1.0, alpha))
    ctx.restore()


def _rrect(ctx, x, y, w, h, r):
    r = min(r, w / 2, h / 2)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def cp_frac(cp):
    if cp >= 9999:
        return 1.0
    if cp <= -9999:
        return 0.0
    return min(0.96, max(0.04, 1 / (1 + math.exp(-0.00368208 * cp))))


def _word_width(word, size):
    f = _font(size)
    return f.getlength(word)


@lru_cache(maxsize=None)
def _font(size):
    return ImageFont.truetype(str(TH.FONT_X), size)


class UI:
    def __init__(self, tl, W, H, renderer=None):
        self.tl, self.W, self.H, self.R = tl, W, H, renderer
        self.k = W / TH.W                         # layout scale (drafts)
        self.ev = sorted(tl.ui, key=lambda u: u.t_on)
        self.surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        # eval bar keyframes: (t, from_frac, to_frac, slam, label, kind)
        self.eval_keys = []
        cur = 0.5
        lbl = "0.0"
        for u in self.ev:
            if u.kind == "eval":
                tgt = cp_frac(float(u.data["cp"]))
                self.eval_keys.append((u.t_on, None, tgt, bool(u.data.get("slam")), u.data.get("label", ""), u))
        self.bar_vis = [(u.t_on, bool(u.data.get("show", True)), float(u.data.get("fade", 0.3))) for u in self.ev
                        if u.kind == "evalbar"]
        self.init_eval = tl.script4.get("eval_start", {"cp": 30, "label": "+0.3"})

    # ------------------------------------------------------------------ eval
    def eval_state(self, t):
        """-> (bar fraction, readout label, time of the last update, time of the last slam)."""
        anim = (cp_frac(float(self.init_eval["cp"])), cp_frac(float(self.init_eval["cp"])), -1e9, 1.0, False)

        def f(an, x):
            v0, v1, t0, d, slam = an
            uu = (x - t0) / d
            if uu >= 1:
                return v1
            if uu <= 0:
                return v0
            e = E.outBack(uu, 1.9) if slam else E.outCubic(uu)
            return v0 + (v1 - v0) * e

        label = self.init_eval["label"]
        last_t, slam_t = None, None
        for (tk, _, tgt, slam, lb, u) in self.eval_keys:
            if t < tk:
                break
            anim = (f(anim, tk), tgt, tk, 0.55 if slam else 0.40, slam)
            label, last_t = lb, tk
            if slam:
                slam_t = tk
        return f(anim, t), label, last_t, slam_t

    def bar_alpha(self, t):
        a = 1.0
        for (tk, show, fade) in self.bar_vis:
            if t < tk:
                break
            u = min(1.0, (t - tk) / max(fade, 1e-3))
            a = u if show else 1 - u
        return a

    def draw_eval(self, ctx, t):
        a = self.bar_alpha(t)
        if a <= 0.01:
            return
        k = self.k
        x, w = TH.EVAL_X * k, TH.EVAL_W * k
        y0, y1 = TH.EVAL_Y0 * k, TH.EVAL_Y1 * k
        h = y1 - y0
        v, label, last_t, slam_t = self.eval_state(t)
        v_draw = min(1.0, max(0.0, v))
        ctx.save()
        # backing + outline
        _rrect(ctx, x - 5 * k, y0 - 5 * k, w + 10 * k, h + 10 * k, 12 * k)
        ctx.set_source_rgba(0.05, 0.02, 0.10, 0.55 * a)
        ctx.fill()
        _rrect(ctx, x, y0, w, h, 8 * k)
        ctx.clip()
        ctx.set_source_rgba(0.13, 0.11, 0.17, a)
        ctx.paint()
        flip = bool(getattr(self.tl, "flip", False))          # board seen from Black: White's share at the top
        wy = (y0 + h * v_draw) if flip else (y1 - h * v_draw)
        g = cairo.LinearGradient(x, 0, x + w, 0)
        g.add_color_stop_rgba(0, 0.90, 0.89, 0.95, a)
        g.add_color_stop_rgba(0.5, 1.0, 1.0, 1.0, a)
        g.add_color_stop_rgba(1, 0.86, 0.85, 0.92, a)
        if flip:
            ctx.rectangle(x, y0, w, wy - y0)
        else:
            ctx.rectangle(x, wy, w, y1 - wy)
        ctx.set_source(g)
        ctx.fill()
        # boundary accent line
        ctx.rectangle(x, wy - 2 * k, w, 4 * k)
        ctx.set_source_rgba(1.0, 0.84, 0.25, 0.9 * a)
        ctx.fill()
        # midline tick
        ctx.rectangle(x, y0 + h / 2 - 1 * k, w * 0.35, 2 * k)
        ctx.set_source_rgba(0.6, 0.5, 0.9, 0.6 * a)
        ctx.fill()
        ctx.restore()
        # slam flash on the bar
        if slam_t is not None and 0 <= t - slam_t < 0.6:
            u = (t - slam_t) / 0.6
            ctx.save()
            _rrect(ctx, x - 8 * k, y0 - 8 * k, w + 16 * k, h + 16 * k, 14 * k)
            ctx.set_line_width(6 * k * (1 - u))
            ctx.set_source_rgba(1, 1, 1, 0.9 * (1 - u) * a)
            ctx.stroke()
            ctx.restore()
        # readout chip above the bar
        if label:
            white_adv = v >= 0.5
            pop = 1.0
            if last_t is not None and 0 <= t - last_t < 0.3:
                pop = 1 + 0.35 * math.exp(-(t - last_t) / 0.08) * math.sin(min(math.pi, (t - last_t) / 0.3 * math.pi))
            fs = int(round(30 * k))
            fill = (0.10, 0.07, 0.16) if white_adv else (1, 1, 1)
            key = ("text", label, fs, fill, (1, 1, 1) if white_adv else (0.1, 0.07, 0.16), 0, None, 0.0, None, 0.0)
            s, tw, th = _surf(key)
            cw = max(w + 26 * k, tw * 0.62 + 10 * k)
            cx, cy = x + w / 2 + (cw - (w + 26 * k)) / 2 * 0 , y0 - 42 * k
            cx = max(cx, 10 * k + cw / 2)
            ctx.save()
            ctx.translate(cx, cy)
            ctx.scale(pop, pop)
            _rrect(ctx, -cw / 2, -24 * k, cw, 48 * k, 14 * k)
            ctx.set_source_rgba(*((1, 1, 1) if white_adv else (0.13, 0.10, 0.20)), 0.96 * a)
            ctx.fill_preserve()
            ctx.set_line_width(2 * k)
            ctx.set_source_rgba(1.0, 0.84, 0.25, 0.9 * a)
            ctx.stroke()
            ctx.restore()
            blit(ctx, key, cx, cy + 2 * k, pop, a)

    # ------------------------------------------------------------------ ticker
    def draw_ticker(self, ctx, t):
        k = self.k
        for u in self.ev:
            succ = u.data.get("_succ", False)
            if u.kind != "ticker" or not (u.t_on <= t < u.t_off + (0.0 if succ else 0.15)):
                continue
            a = min(1.0, (t - u.t_on) / 0.12)
            if t > u.t_off:
                a *= 1 - (t - u.t_off) / 0.15
            kind = u.data["kind"]
            rise = (1 - E.outCubic(min(1.0, (t - u.t_on) / 0.22))) * 26 * k
            cy = TH.TICKER_Y * k + rise
            fs = int(round(50 * k))
            tkey = ("text", u.data["text"], fs, (1, 1, 1), (0.06, 0.03, 0.12), int(3 * k), None, 0.0, None, 0.0)
            _, tw, th = _surf(tkey)
            pkey = ("pill", kind, int(round(30 * k)), None)
            _, pw, ph = _surf(pkey)
            gap = 16 * k
            text_w = tw - 2 * (int(fs * 0.45) + int(3 * k))
            total = text_w + gap + pw
            x0 = self.W / 2 - total / 2
            # dark backing capsule
            ctx.save()
            _rrect(ctx, x0 - 28 * k, cy - 44 * k, total + 56 * k, 88 * k, 44 * k)
            ctx.set_source_rgba(0.06, 0.03, 0.12, 0.62 * a)
            ctx.fill()
            if u.data.get("engine"):            # engine line: dashed ghost outline, never a verdict pill
                _rrect(ctx, x0 - 28 * k, cy - 44 * k, total + 56 * k, 88 * k, 44 * k)
                ctx.set_dash([14 * k, 9 * k])
                ctx.set_line_width(3.5 * k)
                ctx.set_source_rgba(*TH.ENGINE_RGB, 0.95 * a)
                ctx.stroke()
            ctx.restore()
            blit(ctx, tkey, x0 + text_w / 2, cy + 3 * k, 1.0, a)
            blit(ctx, pkey, x0 + text_w + gap + pw / 2, cy + 3 * k, 1.0, a)

    # ------------------------------------------------------------------ captions
    def _layout(self, text, size, maxw):
        words = text.split()
        lines, cur, w = [], [], 0.0
        sp = _word_width(" ", size)
        for wd in words:
            if wd == "/":
                lines.append(cur)
                cur, w = [], 0.0
                continue
            ww = _word_width(wd, size)
            if cur and w + sp + ww > maxw:
                lines.append(cur)
                cur, w = [], 0.0
            cur.append(wd)
            w += (sp if len(cur) > 1 else 0) + ww
        if cur:
            lines.append(cur)
        return lines

    def draw_text(self, ctx, u, t):
        k = self.k
        d = u.data
        size = int(round(float(d.get("size", 76)) * k))
        a_out = 1.0
        if t > u.t_off:
            a_out = 1 - (t - u.t_off) / 0.16
            if a_out <= 0:
                return
        hl = [h.strip(".,!?…'\"").upper() for h in d.get("hl", [])]   # "3." / "QUEEN…" match the stripped word
        hlc = acc(d.get("hl_color", "yellow"))
        fill = acc(d.get("color", "white"))
        lines = self._layout(d["text"], size, TH.CAPTION_MAXW * k)
        lh = size * 1.18
        cy0 = float(d.get("y", TH.CAPTION_Y)) * k - (len(lines) - 1) * lh / 2
        sp = _word_width(" ", size)
        stag = float(d.get("stagger", 0.055))
        inst = bool(d.get("instant"))           # fully drawn from its first frame (hook on frame 0)
        if inst:
            stag = 0.0
        i = 0
        for li, line in enumerate(lines):
            widths = [_word_width(wd, size) for wd in line]
            tot = sum(widths) + sp * (len(line) - 1)
            x = self.W / 2 - tot / 2
            for wd, ww in zip(line, widths):
                tt = t - u.t_on - i * stag + (0.25 if inst else 0.0)
                i += 1
                if tt < 0:
                    x += ww + sp
                    continue
                uu = min(1.0, tt / 0.20)
                sc = 1.0 + 0.45 * (1 - E.outBack(uu, 2.0)) if d.get("pop", True) else 1.0
                al = min(1.0, tt / 0.08) * a_out
                is_hl = wd.strip(".,!?…'\"").upper() in hl
                col = hlc if is_hl else fill
                glow = hlc if is_hl and d.get("glow", True) else None
                key = ("text", wd, size, col, (0.06, 0.03, 0.12), None, None, 0.55, glow, 0.0)
                yy = cy0 + li * lh - (1 - a_out) * 20 * k
                blit(ctx, key, x + ww / 2, yy, sc, al)
                x += ww + sp

    # ------------------------------------------------------------------ big pop
    def draw_pop(self, ctx, u, t):
        k = self.k
        d = u.data
        tau = t - u.t_on
        kind = d.get("kind", "brilliant")
        col = acc(kind) if kind != "mate" else (1, 1, 1)
        glow = TH.CLS[kind][0] if kind != "mate" else (0.95, 0.25, 0.35)
        size = int(round(float(d.get("size", 128)) * k))
        a = min(1.0, tau / 0.05)
        sc = 1 + 1.3 * (1 - E.outExpo(min(1.0, tau / 0.22)))
        if t > u.t_off:
            uo = (t - u.t_off) / 0.2
            if uo >= 1:
                return
            a *= 1 - uo
            sc *= 1 + 0.25 * uo
        sh = math.exp(-tau / 0.12) * 14 * k
        jx, jy = sh * math.sin(tau * 90), sh * math.cos(tau * 77)
        key = ("text", d["text"], size, col, (1, 1, 1), int(size * 0.06), None, 0.5, glow, 0.02)
        rot = math.radians(float(d.get("rot", -4)))
        y = float(d.get("y", 470)) * k
        blit(ctx, key, self.W / 2 + jx, y + jy, sc, a, rot)
        if d.get("sub"):
            sa = a * min(1.0, max(0.0, (tau - 0.15) / 0.15))
            skey = ("text", d["sub"], int(size * 0.30), (1, 1, 1), (0.06, 0.03, 0.12), 0, None, 0.0, None, 0.04)
            _, sw_, sh_ = _surf(skey)
            pad_ = int(size * 0.30 * 0.45)
            cw, ch = sw_ - 2 * pad_ + 44 * k, size * 0.30 * 1.55
            ctx.save()
            ctx.translate(self.W / 2, y + size * 0.80)
            ctx.rotate(rot)
            _rrect(ctx, -cw / 2, -ch / 2, cw, ch, ch / 2)
            ctx.set_source_rgba(*[c * 0.55 for c in glow], 0.92 * sa)
            ctx.fill_preserve()
            ctx.set_line_width(2.5 * k)
            ctx.set_source_rgba(1, 1, 1, 0.9 * sa)
            ctx.stroke()
            ctx.restore()
            blit(ctx, skey, self.W / 2, y + size * 0.80 + 2 * k, 1.0, sa, rot)

    # ------------------------------------------------------------------ recap card
    def draw_recap(self, ctx, u, t):
        k = self.k
        rows = self.tl.game["classes"][:u.data.get("upto")]   # --resigned-mate: the engine line is not counted
        order = ["brilliant", "great", "best", "excellent", "good", "book", "inaccuracy", "mistake", "blunder", "miss",
                 "forced"]
        cnt = {c: [0, 0] for c in order}
        for r in rows:
            cnt[r["class"]][0 if r["color"] == "white" else 1] += 1
        show = [c for c in order if sum(cnt[c]) > 0]
        compact = bool(u.data.get("compact"))  # short songs: <= 5 rows, faster build-up
        if compact:
            keep = ["brilliant", "great", "best", "mistake", "blunder", "miss", "inaccuracy", "excellent", "good",
                    "book", "forced"]
            show = [c for c in order if c in [x for x in keep if sum(cnt[x]) > 0][:5]]
        tau = t - u.t_on
        if compact:
            tau = tau * 1.6 + 0.1
        a = min(1.0, tau / 0.15)
        if t > u.t_off:
            a *= max(0.0, 1 - (t - u.t_off) / 0.2)
        if a <= 0:
            return
        sc = E.outBack(min(1.0, tau / 0.35), 1.6)
        cx = self.W / 2
        pw, rh = 900 * k, 86 * k
        head = 190 * k
        ph = head + rh * len(show) + 110 * k
        cy = float(u.data.get("y", 1010)) * k
        ctx.save()
        ctx.translate(cx, cy)
        ctx.scale(0.85 + 0.15 * sc, 0.85 + 0.15 * sc)
        ctx.translate(-pw / 2, -ph / 2)
        _rrect(ctx, 0, 0, pw, ph, 34 * k)
        ctx.set_source_rgba(0.07, 0.03, 0.15, 0.90 * a)
        ctx.fill_preserve()
        ctx.set_line_width(3 * k)
        ctx.set_source_rgba(0.75, 0.62, 1.0, 0.7 * a)
        ctx.stroke()
        g = self.tl.game
        blit(ctx, ("text", "ENGINE REVIEW", int(30 * k), (1.0, 0.84, 0.25), (0.06, 0.03, 0.12), 0, None, 0.0, None, 0.22),
             pw / 2, 52 * k, 1.0, a)
        wn, bn = g["white_short"], g["black_short"]

        def name_key(name, col):            # long names (PRAGGNANANDHAA) shrink to stay inside their column
            size = int(40 * k)
            while True:
                key_ = ("text", name, size, col, (0.06, 0.03, 0.12), 0, None, 0.0, None, 0.0)
                if size <= int(24 * k) or _surf(key_)[1] <= pw * 0.37:
                    return key_
                size -= max(1, int(2 * k))
        blit(ctx, name_key(wn, (1, 1, 1)), pw * 0.16, 118 * k, 1.0, a)
        blit(ctx, name_key(bn, (0.80, 0.76, 0.90)), pw * 0.80, 118 * k, 1.0, a)
        blit(ctx, ("text", g.get("result", "1-0"), int(40 * k), (1.0, 0.84, 0.25), (0.06, 0.03, 0.12), 0, None, 0.0, None, 0.0),
             pw * 0.5, 118 * k, 1.0, a)
        if u.data.get("note"):                 # e.g. "KARJAKIN RESIGNED · REAL MOVES ONLY"
            blit(ctx, ("text", u.data["note"], int(22 * k), (0.62, 0.86, 1.0), (0.06, 0.03, 0.12), 0, None, 0.0, None,
                       0.12), pw / 2, 162 * k, 1.0, a)
        for i, c in enumerate(show):
            ta = tau - 0.25 - i * 0.07
            if ta < 0:
                continue
            ra = min(1.0, ta / 0.12) * a
            y = head + rh * (i + 0.5)
            dx = (1 - E.outCubic(min(1.0, ta / 0.25))) * 40 * k
            if i % 2 == 0:
                ctx.rectangle(30 * k, y - rh / 2, pw - 60 * k, rh)
                ctx.set_source_rgba(1, 1, 1, 0.05 * ra)
                ctx.fill()
            blit(ctx, ("pill", c, int(29 * k), None), pw / 2 + dx, y, 1.0, ra)
            for j, xx in ((0, 0.16), (1, 0.80)):
                n = cnt[c][j]
                colr = acc(c) if n else (0.45, 0.42, 0.52)
                blit(ctx, ("text", str(n), int(52 * k), colr, (0.06, 0.03, 0.12), 0, None, 0.0, None, 0.0),
                     pw * xx, y + 3 * k, 1.0, ra)
        blit(ctx, ("text", u.data.get("footer", ""), int(25 * k), (0.78, 0.74, 0.88), (0.06, 0.03, 0.12), 0, None, 0.0,
                   None, 0.04), pw / 2, ph - 50 * k, 1.0, a * min(1.0, max(0.0, (tau - 0.6) / 0.3)))
        ctx.restore()

    # ------------------------------------------------------------------ engine-line tag
    def draw_tag(self, ctx, u, t):
        """small dashed capsule with caps text (e.g. "ENGINE LINE · NOT PLAYED") at y; marks the engine section."""
        k = self.k
        a = min(1.0, (t - u.t_on) / 0.2)
        if t > u.t_off:
            a *= max(0.0, 1 - (t - u.t_off) / 0.2)
        if a <= 0:
            return
        fs = int(round(float(u.data.get("size", 34)) * k))
        key = ("text", u.data["text"], fs, TH.ENGINE_RGB, (0.06, 0.03, 0.12), 0, None, 0.0, None, 0.10)
        _, tw, th = _surf(key)
        pad = int(fs * 0.45)
        w = tw - 2 * pad + 60 * k
        h = fs * 1.9
        cx, cy = self.W / 2, float(u.data.get("y", 262)) * k
        pulse = 0.85 + 0.15 * math.sin((t - u.t_on) * 5.0)
        ctx.save()
        _rrect(ctx, cx - w / 2, cy - h / 2, w, h, h / 2)
        ctx.set_source_rgba(0.06, 0.03, 0.12, 0.78 * a)
        ctx.fill_preserve()
        ctx.set_dash([16 * k, 10 * k], (t - u.t_on) * 40 * k)
        ctx.set_line_width(3.5 * k)
        ctx.set_source_rgba(*TH.ENGINE_RGB, 0.95 * a * pulse)
        ctx.stroke()
        ctx.restore()
        blit(ctx, key, cx, cy + 2 * k, 1.0, a)

    # ------------------------------------------------------------------ frame effects (before the UI)
    def punch_state(self, t):
        """-> (scale offset s, centre x, centre y) of the zoom punch at time t (s = 0: none)."""
        s, cx, cy = 0.0, self.W / 2, self.H / 2
        for u in self.ev:
            if u.kind != "punch":
                continue
            tau = t - u.t_on
            if tau < -0.06 or tau > 0.8:
                continue
            st = float(u.data.get("strength", 0.10))
            if tau < 0:
                v = st * 0.25 * (1 + tau / 0.06)          # tiny anticipation
                v = -abs(v)
            else:
                v = st * math.exp(-tau / float(u.data.get("tau", 0.13)))
            if abs(v) > abs(s):
                s = v
                if "xy" in u.data:
                    cx, cy = u.data["xy"][0] * self.k, u.data["xy"][1] * self.k
                elif "sq" in u.data and self.R is not None:
                    cam, _ = self.R.camera(t)
                    cx, cy = cam.to_screen(*self.tl.sq_xy(u.data["sq"]))
        return s, cx, cy

    def punch(self, img, t):
        s, cx, cy = self.punch_state(t)
        if abs(s) < 0.002:
            return img
        M = cv2.getRotationMatrix2D((float(cx), float(cy)), 0, 1 + s)
        return cv2.warpAffine(img, M, (self.W, self.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # ------------------------------------------------------------------ badge label pills (screen space)
    def _pill_hidden(self, o, kind):
        """one word at a time: a big pop with the same class (BRILLIANT / BLUNDER ...) replaces the pill."""
        for u in self.ev:
            if u.kind == "pop" and u.data.get("kind") == kind and u.t_on < o.t_off and u.t_off + 0.2 > o.t_on - 0.05:
                return True
        return False

    def draw_pills(self, ctx, t, punch):
        if self.R is None:
            return
        s, pcx, pcy = punch
        k = self.k
        for p in getattr(self.R, "pill_screen", []):
            o, kind = p["o"], p["kind"]
            if self._pill_hidden(o, kind):
                continue
            key = ("pill", kind, 72, p["text"])
            _, w, h = _surf(key)
            sc = p["scale"] * (1 + s)
            x = pcx + (p["x"] - pcx) * (1 + s)         # follow the punch so the pill stays by its badge ...
            y = pcy + (p["y"] - pcy) * (1 + s)
            hw, hh = w * sc / 2 * 0.86, h * sc / 2 * 0.70   # (sprite has a shadow margin)
            x0, x1 = TH.SAFE_LEFT * k + hw, self.W - TH.SAFE_RIGHT * k - hw
            y0, y1 = TH.SAFE_TOP * k + hh, self.H - TH.SAFE_BOTTOM * k - hh
            y1 = min(y1, (TH.TICKER_Y - 44) * k - hh)  # never on top of the move ticker under the board
            x = min(max(x, x0), x1) if x0 <= x1 else self.W / 2      # ... but never leaves the safe zone
            y = min(max(y, y0), y1) if y0 <= y1 else self.H / 2
            y = self._clear_of_text(t, x, y, hw, hh, y0, y1)        # ... and never touches a caption / headline
            blit(ctx, key, x, y, sc, p["alpha"])

    PILL_GAP = 18                                 # px at 1080 wide: min. gap between a pill and caption text

    def _text_rects(self, t):
        """screen boxes (x0, y0, x1, y1) of the captions and big pops visible at t"""
        k = self.k
        out = []
        for u in self.ev:
            if u.t_on - 0.05 > t:
                break
            if u.kind == "text" and t <= u.t_off + 0.16:
                d = u.data
                size = int(round(float(d.get("size", 76)) * k))
                lines = self._layout(d["text"], size, TH.CAPTION_MAXW * k)
                lh = size * 1.18
                cy0 = float(d.get("y", TH.CAPTION_Y)) * k - (len(lines) - 1) * lh / 2
                sp = _word_width(" ", size)
                wmax = max(sum(_word_width(w_, size) for w_ in ln) + sp * (len(ln) - 1) for ln in lines) * 1.1
                out.append((self.W / 2 - wmax / 2, cy0 - size * 0.62, self.W / 2 + wmax / 2,
                            cy0 + (len(lines) - 1) * lh + size * 0.62))
            elif u.kind == "pop" and t <= u.t_off + 0.2:
                d = u.data
                size = int(round(float(d.get("size", 128)) * k))
                _, w_, h_ = _surf(("text", d["text"], size, (1, 1, 1), (1, 1, 1), int(size * 0.06), None, 0.5,
                                   (1, 1, 1), 0.02))
                y = float(d.get("y", 470)) * k
                bot = y + (size * 0.80 + size * 0.30 * 0.8 if d.get("sub") else size * 0.55)
                out.append((self.W / 2 - w_ * 0.5, y - size * 0.6, self.W / 2 + w_ * 0.5, bot))
        return out

    def _clear_of_text(self, t, x, y, hw, hh, y0, y1):
        """move a pill vertically (below, else above) so it keeps PILL_GAP px from every caption box"""
        g = self.PILL_GAP * self.k
        rects = self._text_rects(t)
        for _ in range(4):
            hit = None
            for (a0, b0, a1, b1) in rects:
                if x + hw > a0 - g and x - hw < a1 + g and y + hh > b0 - g and y - hh < b1 + g:
                    hit = (a0, b0, a1, b1)
                    break
            if hit is None:
                return y
            below = hit[3] + g + hh
            above = hit[1] - g - hh
            if below <= y1 and (abs(below - y) <= abs(above - y) or above < y0):
                y = below
            elif above >= y0:
                y = above
            else:
                y = below
        return y

    def leaks(self, img, t):
        act = [u for u in self.ev if u.kind == "leak" and u.t_on <= t <= u.t_on + u.data.get("dur_s", 1.0)]
        if not act:
            return img
        h, w = self.H // 8, self.W // 8
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        add = np.zeros((h, w, 3), np.float32)
        for u in act:
            dur = u.data.get("dur_s", 1.0)
            p = (t - u.t_on) / dur
            env = math.sin(math.pi * min(1.0, p)) ** 1.3 * float(u.data.get("strength", 0.55))
            col = np.array(TH.cls_rgb(u.data["color"]) if u.data.get("color") in TH.CLS else ACCENT.get(u.data.get("color"), (1, .6, .3)),
                           np.float32)
            warm = np.array([1.0, 0.55, 0.25], np.float32)
            for (x0, y0, x1, y1, r, c) in ((-0.2, 0.1, 1.2, 0.5, 0.55, col), (1.1, 0.9, -0.1, 0.35, 0.45, warm)):
                cxp = (x0 + (x1 - x0) * p) * w
                cyp = (y0 + (y1 - y0) * p) * h
                rr = r * w
                d2 = ((xx - cxp) ** 2 + (yy - cyp) ** 2) / (rr * rr)
                add += c * np.exp(-d2 * 1.6)[..., None] * env
        add = cv2.resize(add, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        f = img.astype(np.float32) / 255
        f = 1 - (1 - f) * (1 - np.clip(add, 0, 1))        # screen blend
        return np.clip(f * 255 + 0.5, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------ velocity effects (STYLE4.md "Velocity preset")
    def fx(self, img, t):
        """RGB split (chromatic offset that decays) and one inverted-colour flash, before the UI layer."""
        for u in self.ev:
            if u.kind == "rgb" and u.t_on <= t <= u.t_off:
                amt = float(u.data.get("strength", 12)) * math.exp(-(t - u.t_on) / float(u.data.get("tau", 0.2)))
                d = int(round(amt * self.k))
                if d >= 1:
                    img = img.copy()
                    img[:, :, 0] = np.roll(img[:, :, 0], d, axis=1)
                    img[:, :, 2] = np.roll(img[:, :, 2], -d, axis=1)
            elif u.kind == "invert" and u.t_on <= t <= u.t_off:
                a = float(u.data.get("strength", 0.85)) * math.exp(-(t - u.t_on) / float(u.data.get("tau", 0.16)))
                if a > 0.01:
                    f = img.astype(np.float32)
                    img = np.clip(f + a * (255.0 - 2.0 * f) + 0.5, 0, 255).astype(np.uint8)
        return img

    def blackout(self, img, t):
        """hard cut to black with one big word (drawn over everything)."""
        for u in self.ev:
            if u.kind == "blackout" and u.t_on <= t <= u.t_off:
                ctx = cairo.Context(self.surf)
                ctx.set_operator(cairo.OPERATOR_CLEAR)
                ctx.paint()
                ctx.set_operator(cairo.OPERATOR_OVER)
                tau = t - u.t_on
                sc = 1.0 + 0.6 * (1 - E.outExpo(min(1.0, tau / 0.18)))
                size = int(round(float(u.data.get("size", 190)) * self.k))
                key = ("text", u.data["text"], size, (1, 1, 1), (0.06, 0.03, 0.12), 0, None, 0.0, None, 0.04)
                blit(ctx, key, self.W / 2, float(u.data.get("y", 900)) * self.k, sc, min(1.0, tau / 0.04))
                self.surf.flush()
                buf = np.ndarray((self.H, self.surf.get_stride() // 4, 4), np.uint8,
                                 buffer=self.surf.get_data())[:, :self.W]
                rgb = buf[..., [2, 1, 0]].astype(np.float32)
                return np.clip(rgb + 0.5, 0, 255).astype(np.uint8)          # on black: premultiplied = final
        return img

    # ------------------------------------------------------------------ compose
    def apply(self, img, t):
        bo = self.blackout(img, t)
        if bo is not img:
            return bo
        ps = self.punch_state(t)
        img = self.punch(img, t)
        img = self.leaks(img, t)
        img = self.fx(img, t)
        ctx = cairo.Context(self.surf)
        ctx.set_operator(cairo.OPERATOR_CLEAR)
        ctx.paint()
        ctx.set_operator(cairo.OPERATOR_OVER)
        self.draw_pills(ctx, t, ps)
        self.draw_eval(ctx, t)
        self.draw_ticker(ctx, t)
        for u in self.ev:
            if u.kind == "recap" and u.t_on <= t <= u.t_off + 0.2:
                self.draw_recap(ctx, u, t)
            elif u.kind == "tag" and u.t_on <= t <= u.t_off + 0.2:
                self.draw_tag(ctx, u, t)
        for u in self.ev:
            if u.kind == "text" and u.t_on <= t <= u.t_off + 0.16:
                self.draw_text(ctx, u, t)
            elif u.kind == "pop" and u.t_on <= t <= u.t_off + 0.2:
                self.draw_pop(ctx, u, t)
        self.surf.flush()
        buf = np.ndarray((self.H, self.surf.get_stride() // 4, 4), np.uint8, buffer=self.surf.get_data())[:, :self.W]
        a = buf[..., 3:4].astype(np.float32) / 255
        if a.max() == 0:
            return img
        rgb = buf[..., [2, 1, 0]].astype(np.float32)          # premultiplied
        out = rgb + img.astype(np.float32) * (1 - a)
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)
