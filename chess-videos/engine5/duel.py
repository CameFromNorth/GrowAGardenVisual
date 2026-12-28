"""Stil 5 screen layer: player bars with the real clocks, match scoreboard (hook + finale), saucer + tractor beam.

The board, pieces, badges, glows and flashes are engine4's renderer, untouched. A Stil 5 script is a Stil 4 script
(shots / ply cues / game rows) plus a "duel" block; all of its times are beats on the same grid:
  players   {white|black: {name, rating}}
  clocks    [[white_s, black_s] after every ply]  (from the PGN's %clk)
  board     {"in": [b0, b1], "scramble": [b0, b1], "out": [b0, b1]}   bars slide in / big-clock layout / leave
  score     {"hook": {...}, "final": {...}}       see Scoreboard
  gambit    {"ply": n, "sq": "f7", "text": ..., "leave": beat}
  pops      [{at, for, text, sub, color, y, size}]
"""
from __future__ import annotations

import math
from functools import lru_cache

import cairocffi as cairo
import cv2
import numpy as np

from engine2 import ease as E
from engine2.timeline import Knock
from engine4 import sprites4 as S4
from engine4 import theme as TH
from engine4 import timeline4 as T4
from engine4.render import Renderer
from engine4.ui import UI, _rrect, _surf, _word_width, blit

INK = (0.06, 0.03, 0.12)
WHITE = (1.0, 1.0, 1.0)
DIM = (0.72, 0.68, 0.84)
LIME = (0.52, 1.0, 0.36)
AMBER = (1.0, 0.70, 0.18)
RED = (1.0, 0.27, 0.30)
GOLD = (1.0, 0.84, 0.25)
CX = 516                                   # optical centre of board + captions (px)

# layouts at 1080x1920: normal play / time scramble.  sq, board x0, y0; bars: x0, x1, top y+h, bottom y+h, clock size
LAY = {
    "play": dict(sq=104.0, x0=100.0, y0=508.0, bx0=38.0, bx1=932.0, ty=366.0, th=122.0, by=1360.0, bh=122.0, clk=74.0),
    "race": dict(sq=112.0, x0=36.0, y0=424.0, bx0=22.0, bx1=946.0, ty=226.0, th=180.0, by=1338.0, bh=180.0, clk=132.0),
}


def cam_for(lay, zoom=1.0, focus=None, amt=0.0, rot=0.0, dy=0.0):
    """engine2 camera key that puts the board exactly where the layout says (zoom about the focus square)."""
    L = LAY[lay]
    sq = L["sq"]
    cx = 4.0 - (L["x0"] + 4 * sq - TH.W / 2) / sq
    cy = 4.0 - (L["y0"] + 4 * sq - TH.H / 2) / sq
    if focus:
        cx, cy = cx + (focus[0] - cx) * amt, cy + (focus[1] - cy) * amt
    span = TH.W / sq / zoom
    return {"at": [round(cx, 3), round(cy + dy, 3)], "span": round(span, 3), "span_v": round(span, 3), "rot": rot}


def compile5(sc, fps=30):
    beat, t0 = 60.0 / sc["bpm"], float(sc["first_beat"])
    tl = T4.compile4(sc, fps, beat_time=lambda b: t0 + b * beat, t_end=sc["length_s"])
    tl.B = lambda b: t0 + b * beat
    tl.ply_t = [None] * len(sc["game"]["moves"])
    b = 0.0
    for sh in sc["shots"]:
        for c in sh["cues"]:
            if c["do"] == "ply":
                tl.ply_t[c["n"]] = tl.B(b + c["at"] + c["dur"])
        b += sh["dur"]
    g = sc["duel"].get("gambit")
    if g:                                     # the captured pawn goes up in the beam instead of being knocked away
        tg = tl.ply_t[g["ply"]]
        for pc in tl.pieces:
            if pc.knock and abs(pc.knock.t - tg) < 1e-3:
                g["_pawn"] = pc.name
                pc.knock = Knock(tg, 0, 0, 0, 0, 0, life=0.0)
    return tl


def fmt_clock(v):
    v = max(0.0, v)
    if v < 10:
        d = math.floor(v * 10 + 1e-6)
        return f"0:0{d // 10}.{d % 10}"
    s = int(math.floor(v + 1e-6))
    return f"{s // 60}:{s % 60:02d}"


def _mix(a, b, u):
    return tuple(x + (y - x) * u for x, y in zip(a, b))


class DuelUI(UI):
    def __init__(self, tl, W, H, renderer=None):
        super().__init__(tl, W, H, renderer)
        self.d = tl.script4["duel"]
        self.B = tl.B
        self.beat = tl.beat
        self.rows = tl.game["classes"]
        from engine4.render import background
        self.back = background(W, H)
        self.pieces = {c: renderer.pmips[c + "K"][0] for c in "wb"} if renderer else {}

    # ------------------------------------------------------------------ state
    def u(self, t, span, ease=E.inOutCubic):
        a, b = self.B(span[0]), self.B(span[1])
        return ease(min(1.0, max(0.0, (t - a) / (b - a))))

    def layout(self, t):
        m = self.u(t, self.d["board"]["scramble"])
        a, b = LAY["play"], LAY["race"]
        L = {k: a[k] + (b[k] - a[k]) * m for k in a}
        L["m"] = m
        return L

    def clock(self, side, t):
        """(seconds on this side's clock at video time t, is this side to move)"""
        T, C = self.tl.ply_t, self.d["clocks"]
        n = sum(1 for x in T if x <= t)       # plies on the board
        j = 0 if side == "white" else 1
        now = C[n - 1][j] if n else self.d["start_clock"]
        turn = (n % 2 == 0) == (side == "white") and n < len(T)
        if turn and n:
            u = (t - T[n - 1]) / (T[n] - T[n - 1])
            now = now + (C[n][j] - now) * min(1.0, max(0.0, u))
        return now, turn and n < len(T), n

    # ------------------------------------------------------------------ player bars
    def _digits(self, ctx, s, xr, cy, size, col, a):
        """clock text, right-aligned at xr, every digit in a fixed cell (no jitter while it counts)."""
        size = int(round(size))
        cell = max(_word_width(c, size) for c in "0123456789")
        x = xr
        for ch in reversed(s):
            w = cell if ch.isdigit() else _word_width(ch, size) * 1.15
            blit(ctx, ("text", ch, size, col, INK, 0, None, 0.0, None, 0.0), x - w / 2, cy, 1.0, a)
            x -= w
        return xr - x

    def draw_bar(self, ctx, side, t, L, a):
        k = self.k
        top = side == self.d.get("top", "black")
        y, h = (L["ty"], L["th"]) if top else (L["by"], L["bh"])
        x0, x1, m = L["bx0"] * k, L["bx1"] * k, L["m"]
        slide = (1 - a) * 70 * k * (-1 if top else 1)
        y, h = y * k + slide, h * k
        v, turn, n = self.clock(side, t)
        p = self.d["players"][side]
        warn = AMBER if v < 30 else None
        if v < 10:
            warn = RED
        ph = ((t - self.B(0)) / self.beat) % 1.0
        pulse = math.exp(-ph * 5.0) if (warn == RED or (m > 0.5 and warn)) else 0.0
        lit = 1.0 if turn else 0.0
        # panel
        acc = warn or (0.62, 0.45, 1.0)
        if turn:
            for i, g in enumerate((16, 9, 4)):
                _rrect(ctx, x0 - g * k, y - g * k, x1 - x0 + 2 * g * k, h + 2 * g * k, (26 + g) * k)
                ctx.set_source_rgba(*acc, (0.10 + 0.05 * i) * a * (1 + 0.9 * pulse))
                ctx.fill()
        _rrect(ctx, x0, y, x1 - x0, h, 26 * k)
        g = cairo.LinearGradient(0, y, 0, y + h)
        c0, c1 = ((0.20, 0.11, 0.38), (0.13, 0.07, 0.27)) if turn else ((0.115, 0.065, 0.225), (0.085, 0.045, 0.175))
        g.add_color_stop_rgba(0, *c0, 0.985 * a)
        g.add_color_stop_rgba(1, *c1, 0.985 * a)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_line_width((3.5 if turn else 2.0) * k)
        ctx.set_source_rgba(*(acc if turn else (0.55, 0.45, 0.80)), (0.95 if turn else 0.40) * a)
        ctx.stroke()
        # king chip
        ch = h * (0.70 - 0.10 * m)
        cx, cy = x0 + 18 * k + ch / 2, y + h / 2 - 3 * k
        _rrect(ctx, cx - ch / 2, cy - ch / 2, ch, ch, ch * 0.24)
        ctx.set_source_rgba(*((0.50, 0.40, 0.78) if side == "white" else (0.90, 0.87, 0.96)), a)
        ctx.fill()
        if self.R is not None:
            self.R._draw_mip(ctx, self.pieces[side[0]], cx, cy, ch * 0.92, 0.0, alpha=a)
        # name, rating
        nx = x0 + 18 * k + ch + 18 * k
        fs = int(round((41 + 3 * m) * k))
        dy = (20 + 9 * m) * k
        nk = ("text", p["name"], fs, WHITE if turn else (0.86, 0.83, 0.94), INK, 0, self.font_b, 0.0, None, 0.0)
        pad = int(fs * 0.45)
        blit(ctx, nk, nx - pad + _surf(nk)[1] / 2, cy - dy + 2 * k, 1.0, a)
        rk = ("text", str(p["rating"]), int(round(31 * k)), GOLD if p.get("gold") else DIM, INK, 0, self.font_b, 0.0, None, 0.02)
        rp = int(int(round(31 * k)) * 0.45)
        blit(ctx, rk, nx - rp + _surf(rk)[1] / 2, cy + dy + 4 * k, 1.0, a)
        # last move with its badge (this side's), fades as soon as the clocks take over
        last = n - 1 if n and (n - 1) % 2 == (0 if side == "white" else 1) else n - 2
        if last >= 0:
            r = self.rows[last]
            tau = t - self.tl.ply_t[last]
            pop = E.outBack(min(1.0, tau / 0.2), 1.8)
            fade = 1.0 if last == n - 1 else 0.55
            by_, bs = cy + 2 * k, 46 * k
            ms = int(round(38 * k))
            mk = ("text", r["san"], ms, WHITE, INK, 0, self.font_b, 0.0, None, 0.0)
            tw = _surf(mk)[1] - 2 * int(ms * 0.45)
            if m < 0.5:
                bx = 585 * k - (tw + 12 * k + bs) / 2
                yy = by_
            else:                               # race layout: the move sits right of the rating
                bx = nx + 104 * k
                yy = cy + dy + 2 * k
                bs, ms = 42 * k, ms
            am = a * fade * abs(1 - 2 * min(1.0, max(0.0, m)))
            if self.R is not None and am > 0.02:
                self.R._draw_mip(ctx, S4.badge_mip(r["class"]), bx + bs / 2, yy, bs * (0.6 + 0.4 * pop), 0.0, alpha=am)
            blit(ctx, mk, bx + bs + 12 * k + tw / 2, yy, 1.0, am)
        # clock
        size = L["clk"] * k * (1 + 0.035 * pulse) * (1 - 0.12 * m if v < 10 else 1.0)     # tenths: room for the name
        col = warn or (WHITE if turn else (0.84, 0.81, 0.94))
        if warn and not turn and n < len(self.rows):          # after the last move both clocks stay bright
            col = _mix(warn, (0.30, 0.18, 0.40), 0.12)
        s = fmt_clock(v)
        self._digits(ctx, s, x1 - (26 + 4 * m) * k, y + h / 2 - 3 * k + 3 * k, size, col, a)
        # time bar along the bottom edge: what is left of the three minutes
        w = (x1 - x0 - 44 * k)
        yb = y + h - 13 * k
        _rrect(ctx, x0 + 22 * k, yb, w, 6 * k, 3 * k)
        ctx.set_source_rgba(1, 1, 1, 0.10 * a)
        ctx.fill()
        fr = max(0.012, v / self.d["start_clock"])
        _rrect(ctx, x0 + 22 * k, yb, w * fr, 6 * k, 3 * k)
        ctx.set_source_rgba(*(warn or ((0.62, 0.45, 1.0) if turn else (0.45, 0.38, 0.66))), 0.95 * a)
        ctx.fill()

    font_b = str(TH.FONT_X)

    # ------------------------------------------------------------------ eval bar in this layout
    def draw_eval5(self, ctx, t, L, a):
        a *= max(0.0, 1 - 1.6 * L["m"])
        if a <= 0.01:
            return
        k = self.k
        x, w = 38 * k, 40 * k
        y0, y1 = L["y0"] * k, (L["y0"] + 8 * L["sq"]) * k
        y0 += 46 * k                          # the readout chip sits on top of the bar, level with the 8th rank
        h = y1 - y0
        v, label, last_t, slam_t = self.eval_state(t)
        v = min(1.0, max(0.0, v))
        ctx.save()
        _rrect(ctx, x - 4 * k, y0 - 4 * k, w + 8 * k, h + 8 * k, 11 * k)
        ctx.set_source_rgba(0.05, 0.02, 0.10, 0.55 * a)
        ctx.fill()
        _rrect(ctx, x, y0, w, h, 8 * k)
        ctx.clip()
        ctx.set_source_rgba(0.13, 0.11, 0.17, a)
        ctx.paint()
        wy = y1 - h * v
        g = cairo.LinearGradient(x, 0, x + w, 0)
        for o, c in ((0, (0.90, 0.89, 0.95)), (0.5, (1, 1, 1)), (1, (0.86, 0.85, 0.92))):
            g.add_color_stop_rgba(o, *c, a)
        ctx.rectangle(x, wy, w, y1 - wy)
        ctx.set_source(g)
        ctx.fill()
        ctx.rectangle(x, wy - 2 * k, w, 4 * k)
        ctx.set_source_rgba(*GOLD, 0.9 * a)
        ctx.fill()
        ctx.rectangle(x, y0 + h / 2 - k, w * 0.35, 2 * k)
        ctx.set_source_rgba(0.6, 0.5, 0.9, 0.6 * a)
        ctx.fill()
        ctx.restore()
        if label:
            wa = not label.startswith("-")
            pop = 1.0
            if last_t is not None and 0 <= t - last_t < 0.3:
                q = t - last_t
                pop = 1 + 0.25 * math.exp(-q / 0.08) * math.sin(min(math.pi, q / 0.3 * math.pi))
            fs = int(round(25 * k))
            key = ("text", label, fs, INK if wa else WHITE, WHITE, 0, None, 0.0, None, 0.0)
            cw = max(58 * k, _surf(key)[1] - 2 * int(fs * 0.45) + 14 * k)
            cx, cy = x + w / 2, L["y0"] * k + 16 * k
            ctx.save()
            ctx.translate(cx, cy)
            ctx.scale(pop, pop)
            _rrect(ctx, -cw / 2, -21 * k, cw, 42 * k, 12 * k)
            ctx.set_source_rgba(*(WHITE if wa else (0.13, 0.10, 0.20)), 0.97 * a)
            ctx.fill_preserve()
            ctx.set_line_width(2 * k)
            ctx.set_source_rgba(*GOLD, 0.9 * a)
            ctx.stroke()
            ctx.restore()
            blit(ctx, key, cx, cy + 1.5 * k, pop, a)

    # ------------------------------------------------------------------ pops
    def pop(self, ctx, p, t):
        k = self.k
        t0, t1 = self.B(p["at"]), self.B(p["at"] + p["for"])
        if not t0 - 1e-6 <= t <= t1 + 0.2:
            return
        tau = t - t0
        a = min(1.0, (tau + 0.02) / 0.05)
        sc = 1 + 1.1 * (1 - E.outExpo(min(1.0, (tau + 0.01) / 0.22)))
        if t > t1:
            u = (t - t1) / 0.2
            a *= max(0.0, 1 - u)
            sc *= 1 + 0.2 * u
        size = int(round(p.get("size", 112) * k))
        col = tuple(p["color"])
        sh = math.exp(-tau / 0.12) * 12 * k
        rot = math.radians(p.get("rot", -3))
        x, y = p.get("x", CX) * k + sh * math.sin(tau * 90), p["y"] * k + sh * math.cos(tau * 77)
        ek = ("text", p["text"], size, col, WHITE if p.get("edge", True) else INK, int(size * 0.06), None, 0.5,
              tuple(c * 0.8 for c in col), 0.02)
        room = 2 * (min(p.get("x", CX), 1080 - p.get("x", CX)) - 56) * k      # the slam-in never touches the frame edges
        sc = min(sc, max(1.0, room / (_surf(ek)[1] - 2 * int(size * 0.45))))
        blit(ctx, ek, x, y, sc, a, rot)
        if p.get("sub"):
            sa = a * min(1.0, max(0.0, (tau - 0.15) / 0.15))
            fs = int(round(p.get("sub_size", 34) * k))
            sk = ("text", p["sub"], fs, WHITE, INK, 0, None, 0.0, None, 0.03)
            cw = _surf(sk)[1] - 2 * int(fs * 0.45) + 44 * k
            yy = p["y"] * k + size * 0.80
            ctx.save()
            ctx.translate(p.get("x", CX) * k, yy)
            ctx.rotate(rot)
            _rrect(ctx, -cw / 2, -fs * 0.80, cw, fs * 1.6, fs * 0.8)
            ctx.set_source_rgba(*[c * 0.33 for c in col], 0.96 * sa)
            ctx.fill_preserve()
            ctx.set_line_width(2.5 * k)
            ctx.set_source_rgba(1, 1, 1, 0.9 * sa)
            ctx.stroke()
            ctx.restore()
            blit(ctx, sk, p.get("x", CX) * k, yy + 2 * k, 1.0, sa, rot)

    # ------------------------------------------------------------------ alien gambit
    def saucer_state(self, t):
        """-> None or (x, y, tilt, beam alpha, pawn progress 0..1 or None) in px"""
        g = self.d.get("gambit")
        if not g or self.R is None:
            return None
        hit, leave = self.tl.ply_t[g["ply"]], self.B(g["leave"])
        t_in, t_out = hit - 0.42, leave + 0.50
        if not t_in <= t <= t_out:
            return None
        cam, _ = self.R.camera(max(t, hit + 0.001))
        sx, sy = cam.to_screen(*self.tl.sq_xy(g["sq"]))
        k = self.k
        hx, hy = sx, g.get("hover_y", 640) * k
        bob = 7 * k * math.sin((t - hit) * 5.2)
        if t < hit:
            u = E.outCubic((t - t_in) / (hit - t_in))
            return hx + (1 - u) * 760 * k, hy - (1 - u) * 330 * k, 0.42 * (1 - u) - 0.06, 0.0, None
        if t > leave:
            u = E.inCubic(min(1.0, (t - leave) / (t_out - leave)))
            return hx - u * 1000 * k, hy + bob - u * 420 * k, -0.35 * min(1.0, 3 * u), 0.0, None
        beam = min(1.0, (t - hit) / 0.07) * min(1.0, max(0.0, (leave - t) / 0.16))
        pu = min(1.0, (t - hit) / (leave - hit - 0.12))
        return hx, hy + bob, 0.05 * math.sin((t - hit) * 4.1), beam, pu

    def draw_saucer(self, ctx, t):
        st = self.saucer_state(t)
        if st is None:
            return
        k = self.k
        x, y, tilt, beam, pu = st
        g = self.d["gambit"]
        R = 172 * k                           # hull half width
        cam, _ = self.R.camera(t)
        sx, sy = cam.to_screen(*self.tl.sq_xy(g["sq"]))
        if beam > 0.01:
            half = cam.s * 0.56
            yb = sy + cam.s * 0.40
            y0 = y + R * 0.20
            for i, (f, al) in enumerate(((1.35, 0.16), (1.0, 0.30), (0.55, 0.26))):
                w0, w1 = R * 0.36 * f, half * f
                ctx.move_to(x - w0, y0)
                ctx.line_to(x + w0, y0)
                ctx.line_to(sx + w1, yb)
                ctx.curve_to(sx + w1 * 0.7, yb + 22 * k, sx - w1 * 0.7, yb + 22 * k, sx - w1, yb)
                ctx.close_path()
                gr = cairo.LinearGradient(0, y0, 0, yb)
                gr.add_color_stop_rgba(0, 0.80, 1.0, 0.66, min(1.0, al * 1.9) * beam)
                gr.add_color_stop_rgba(1, *LIME, al * 0.75 * beam)
                ctx.set_source(gr)
                ctx.fill()
            for i in range(4):                # rings travelling up the beam
                u = ((t * 1.35) + i / 4) % 1.0
                yy = yb + (y0 - yb) * u
                w = half + (R * 0.36 - half) * u
                ctx.save()
                ctx.translate(sx + (x - sx) * u, yy)
                ctx.scale(1, 0.20)
                ctx.arc(0, 0, w * 0.97, 0, 2 * math.pi)
                ctx.restore()
                ctx.set_line_width(3.2 * k)
                ctx.set_source_rgba(0.88, 1.0, 0.78, 0.50 * beam * math.sin(math.pi * u))
                ctx.stroke()
        if pu is not None and pu < 1.0 and g.get("_pawn"):
            e = E.inOutSine(pu)
            px, py = sx + (x - sx) * e, sy + (y + R * 0.10 - sy) * e
            a = min(1.0, (1 - pu) / 0.12)
            self.R._draw_mip(ctx, self.R.pmips[g["_pawn"]][0], px, py, cam.s * (1.02 - 0.50 * e),
                             0.35 * math.sin(pu * 9) + e * 1.1, alpha=a)
        # hull
        ctx.save()
        ctx.translate(x, y)
        ctx.rotate(tilt)
        for f, al in ((1.55, 0.05), (1.32, 0.08), (1.16, 0.12)):       # green aura
            ctx.save()
            ctx.scale(1, 0.42)
            ctx.arc(0, 0, R * f, 0, 2 * math.pi)
            ctx.restore()
            ctx.set_source_rgba(*LIME, al)
            ctx.fill()
        ctx.save()                            # glass dome
        ctx.translate(0, -R * 0.13)
        ctx.scale(1, 0.92)
        ctx.arc(0, 0, R * 0.44, math.pi, 2 * math.pi)
        ctx.close_path()
        ctx.restore()
        gr = cairo.RadialGradient(-R * 0.14, -R * 0.40, R * 0.03, 0, -R * 0.20, R * 0.50)
        gr.add_color_stop_rgba(0, 0.95, 1.0, 0.90, 0.95)
        gr.add_color_stop_rgba(0.45, 0.52, 0.95, 0.60, 0.85)
        gr.add_color_stop_rgba(1, 0.14, 0.42, 0.38, 0.92)
        ctx.set_source(gr)
        ctx.fill_preserve()
        ctx.set_line_width(3 * k)
        ctx.set_source_rgba(0.90, 1.0, 0.85, 0.85)
        ctx.stroke()

        def ell(rx, ry, dy):
            ctx.save()
            ctx.translate(0, dy)
            ctx.scale(rx, ry)
            ctx.arc(0, 0, 1, 0, 2 * math.pi)
            ctx.restore()
        ell(R * 0.52, R * 0.14, R * 0.20)     # belly
        ctx.set_source_rgba(0.70, 1.0, 0.55, 0.95)
        ctx.fill()
        ell(R, R * 0.265, 0)
        gr = cairo.LinearGradient(0, -R * 0.27, 0, R * 0.27)
        gr.add_color_stop_rgb(0, 0.86, 0.82, 0.97)
        gr.add_color_stop_rgb(0.42, 0.50, 0.41, 0.76)
        gr.add_color_stop_rgb(1, 0.13, 0.08, 0.27)
        ctx.set_source(gr)
        ctx.fill_preserve()
        ctx.set_line_width(4 * k)
        ctx.set_source_rgba(*LIME, 0.95)
        ctx.stroke()
        ell(R * 0.62, R * 0.115, -R * 0.075)  # deck line
        ctx.set_line_width(2.5 * k)
        ctx.set_source_rgba(1, 1, 1, 0.35)
        ctx.stroke()
        for i in range(7):                    # rim lights, running
            an = math.pi * (0.10 + 0.80 * i / 6)
            lx, ly = R * 0.80 * math.cos(an), R * 0.165 * math.sin(an)
            on = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 13 - i * 1.1))
            for rr, al in ((17, 0.25), (9.5, 1.0)):
                ctx.arc(lx, ly, rr * k, 0, 2 * math.pi)
                ctx.set_source_rgba(*_mix((0.30, 0.55, 0.30), (0.88, 1.0, 0.72), on), al * (0.35 + 0.65 * on))
                ctx.fill()
        ctx.restore()

    # ------------------------------------------------------------------ scoreboard
    def _txt(self, ctx, s, x, y, size, col, a=1.0, scale=1.0, glow=None, sw=None, rot=0.0, track=0.0):
        if glow is not None:                  # the glow eats the narrow word spaces
            s = s.replace(" ", "\u00a0\u00a0") if size < 120 else s
        blit(ctx, ("text", s, int(round(size * self.k)), col, INK, sw, None, 0.5, glow, track), x * self.k, y * self.k,
             scale, a, rot)

    def draw_score(self, ctx, t, q):
        """q: the block to draw (hook or final). Marks: X = a game Witty Alien lost, ½ = the draw."""
        k = self.k
        fin = q["kind"] == "final"
        A = 1.0
        z = 1.0
        if fin:
            u = self.u(t, q["in"])
            A, z = u, 1.10 - 0.10 * E.outCubic(u)
            reset = self.u(t, q["reset"]) if t >= self.B(q["reset"][0]) else 0.0
        else:
            u = self.u(t, q["out"], E.inCubic)
            A, z = 1 - u, 1 + 0.22 * u
            reset = 0.0
        if A <= 0.004:
            return
        ctx.save()
        ctx.translate(540 * k, 975 * k)        # block: y 345-1490, inside the safe area
        ctx.scale(z * 1.04, z * 1.04)
        ctx.translate(-540 * k, -860 * k)
        r_out, r_in = min(1.0, reset / 0.45), max(0.0, (reset - 0.55) / 0.45)   # old state out, then the hook's first frame
        keep = A * (1 - r_out)
        T0 = 0.07                             # the first stamp is already hitting on frame 0
        st = [self.B(b) - (T0 if (i == 0 and not fin) else 0) for i, b in enumerate(q["stamps"])] if not fin else []
        nx = 9 if fin else sum(1 for x in st if t >= x - 1e-6)
        # headline
        if not fin:
            g10 = self.B(q["game10"])
            if t < g10 + 0.02:
                a = A * min(1.0, max(0.0, (g10 - t) / 0.10))
                self._txt(ctx, q["line1"][0], 540, 300, 78, WHITE, a)
                self._txt(ctx, q["line1"][1], 540, 396, 84, RED, a, glow=RED)
        else:
            l1, l2 = self.B(q["line1_at"]), self.B(q["line2_at"])
            for at, s, y, sz, col, gl in ((l1, q["line1"], 300, 76, WHITE, None), (l2, q["line2"], 396, 76, LIME, LIME)):
                if t >= at:
                    e = min(1.0, (t - at) / 0.22)
                    self._txt(ctx, s, 540, y, sz, col, keep * min(1.0, (t - at) / 0.08), 1 + 0.35 * (1 - E.outBack(e, 2.0)), gl)
            if reset > 0:                      # dissolve into the hook's first frame
                self._txt(ctx, q["loop1"][0], 540, 300, 78, WHITE, A * r_in)
                self._txt(ctx, q["loop1"][1], 540, 396, 84, RED, A * r_in, glow=RED)
        # names
        for cx_, nm, rt, sd in ((300, q["left"][0], q["left"][1], "b"), (780, q["right"][0], q["right"][1], "w")):
            self._txt(ctx, nm, cx_, 548, 56, WHITE, A)
            self._txt(ctx, rt, cx_, 612, 34, GOLD if sd == "b" else DIM, A, sw=0)
        # score panel
        _rrect(ctx, 145 * k, 662 * k, 790 * k, 250 * k, 40 * k)
        gr = cairo.LinearGradient(0, 662 * k, 0, 912 * k)
        gr.add_color_stop_rgba(0, 0.20, 0.11, 0.38, 0.92 * A)
        gr.add_color_stop_rgba(1, 0.10, 0.055, 0.21, 0.92 * A)
        ctx.set_source(gr)
        ctx.fill_preserve()
        ctx.set_line_width(3.5 * k)
        ctx.set_source_rgba(0.62, 0.45, 1.0, 0.8 * A)
        ctx.stroke()
        half = fin and t >= self.B(q["stamp10"])
        ls, rs = (f"{nx}½" if half else str(nx)), ("½" if half else "0")
        last = st[nx - 1] if (st and nx) else (self.B(q["stamp10"]) if half else -9)
        bump = 1 + 0.22 * math.exp(-max(0.0, t - last) / 0.07) if t - last < 0.6 else 1.0
        self._txt(ctx, "–", 540, 772, 150, DIM, A, sw=0)
        if reset > 0:
            self._txt(ctx, ls, 316, 785, 172, WHITE, keep, sw=0)
            self._txt(ctx, rs, 762, 785, 172, LIME, keep, sw=0)
            self._txt(ctx, "0", 318, 785, 210, WHITE, A * r_in, sw=0)
            self._txt(ctx, "0", 762, 785, 210, DIM, A * r_in, sw=0)
        else:
            self._txt(ctx, ls, 316 if half else 318, 785, 172 if half else 210, WHITE, A, bump, sw=0)
            self._txt(ctx, rs, 762, 785, 172 if half else 210, LIME if half else DIM, A, bump if half else 1.0, glow=LIME if half else None, sw=0)
        # ten boxes
        s_, gp = 142, 20
        for i in range(10):
            bx = 145 + (i % 5) * (s_ + gp) + s_ / 2
            by = 962 + (i // 5) * (s_ + gp) + s_ / 2
            x_on = i < nx
            tau = (t - st[i]) if (x_on and not fin) else 9.0
            jig = 0.0
            if tau < 0.35:
                jig = math.exp(-tau / 0.09) * 9 * math.sin(tau * 85)
            ten = i == 9
            act = ten and not fin and t >= self.B(q["game10"])
            won = ten and half and r_out < 1
            ph = ((t - self.B(0)) / self.beat) % 1.0
            _rrect(ctx, (bx - s_ / 2 + jig) * k, (by - s_ / 2) * k, s_ * k, s_ * k, 26 * k)
            base = (0.13, 0.075, 0.26)
            fa = keep if (x_on or won) else 0.0
            ctx.set_source_rgba(*base, 0.92 * A)
            ctx.fill_preserve()
            if x_on:
                ctx.set_source_rgba(0.42, 0.07, 0.16, 0.90 * fa)
                ctx.fill_preserve()
            if won:
                ctx.set_source_rgba(0.12, 0.42, 0.14, 0.95 * fa)
                ctx.fill_preserve()
            if act:
                ctx.set_source_rgba(*GOLD, 0.25 * math.exp(-ph * 3) * A)
                ctx.fill_preserve()
            ctx.set_line_width((5 if (act or won) else 3) * k)
            ec = LIME if won else GOLD if act else (0.62, 0.45, 1.0)
            ctx.set_source_rgba(*ec, (0.95 if (act or won) else 0.55) * A)
            ctx.stroke()
            if not x_on or reset > 0:
                self._txt(ctx, str(i + 1), bx, by, 58, GOLD if act else (0.50, 0.42, 0.72),
                          A * (1.0 if not x_on and not won else r_in) * (1 if not won else 1), sw=0)
            if x_on:
                e = min(1.0, tau / 0.16)
                sc = 1 + 1.5 * (1 - E.outExpo(e)) if not fin else 1.0
                r = 38 * sc
                aa = keep * min(1.0, 0.25 + tau / 0.04)
                for (lw, col) in ((26, INK), (17, RED)):
                    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
                    ctx.set_line_width(lw * sc ** 0.5 * k)
                    ctx.set_source_rgba(*col, aa)
                    for sg in (1, -1):
                        ctx.move_to((bx + jig - r) * k, (by - sg * r) * k)
                        ctx.line_to((bx + jig + r) * k, (by + sg * r) * k)
                    ctx.stroke()
            if won:
                tq = t - self.B(q["stamp10"])
                sc = 1 + 1.6 * (1 - E.outExpo(min(1.0, tq / 0.20)))
                for rr in (1, 2):
                    u_ = min(1.0, tq / (0.45 * rr))
                    if u_ < 1:
                        g_ = 70 * E.outCubic(u_) * rr
                        _rrect(ctx, (bx - s_ / 2 - g_) * k, (by - s_ / 2 - g_) * k, (s_ + 2 * g_) * k, (s_ + 2 * g_) * k,
                               (26 + g_) * k)
                        ctx.set_line_width(7 * (1 - u_) * k)
                        ctx.set_source_rgba(*LIME, (1 - u_) * keep)
                        ctx.stroke()
                self._txt(ctx, "½", bx, by + 2, 92, WHITE, keep * min(1.0, tq / 0.04 + 0.2), sc, glow=LIME, sw=0)
        if not fin and t >= self.B(q["game10"]):
            tq = t - self.B(q["game10"])
            sc = 1 + 1.4 * (1 - E.outExpo(min(1.0, tq / 0.22)))
            self._txt(ctx, q["line2"], 540, 340, 148, GOLD, A * min(1.0, tq / 0.04 + 0.2), sc, glow=(1.0, 0.6, 0.1),
                      rot=math.radians(-3))
        ft = q["footer"]
        self._txt(ctx, ft, 540, 1340, 30, DIM, A, sw=0, track=0.02)
        ctx.restore()

    # ------------------------------------------------------------------ compose
    def score_block(self, t):
        for q in (self.d["score"]["hook"], self.d["score"]["final"]):
            if q["kind"] == "hook" and t <= self.B(q["out"][1]):
                return q
            if q["kind"] == "final" and t >= self.B(q["in"][0]):
                return q
        return None

    def cover(self, t):
        """how much of the picture the scoreboard's backdrop hides (1 = the board need not be rendered)."""
        q = self.score_block(t)
        if q is None:
            return 0.0
        return 1 - self.u(t, q["out"], E.inOutSine) if q["kind"] == "hook" else self.u(t, q["in"], E.inOutSine)

    def compose(self, img, t):
        cov = self.cover(t)
        ps = self.punch_state(t)
        if cov < 1:
            img = self.leaks(self.punch(img, t), t)
        if cov > 0:
            glow = 1 + 0.10 * math.exp(-(((t - self.B(0)) / self.beat) % 1.0) * 4)
            b = np.clip(self.back * glow, 0, 1) * 255 * cov
            img = np.clip((img.astype(np.float32) * (1 - cov) if img is not None else 0) + b + 0.5, 0, 255).astype(np.uint8)
            if ps[0] and cov == 1:
                img = self.punch(img, t)
        ctx = cairo.Context(self.surf)
        ctx.set_operator(cairo.OPERATOR_CLEAR)
        ctx.paint()
        ctx.set_operator(cairo.OPERATOR_OVER)
        bd = self.d["board"]
        a = self.u(t, bd["in"], E.outCubic) * (1 - self.u(t, bd["out"]))
        if a > 0.004:
            L = self.layout(t)
            self.draw_eval5(ctx, t, L, a)
            self.draw_saucer(ctx, t)
            for side in ("black", "white"):
                self.draw_bar(ctx, side, t, L, a)
        off = (CX - 540) * self.k
        ctx.save()
        ctx.translate(off, 0)
        for u in self.ev:
            if u.kind == "text" and u.t_on <= t <= u.t_off + 0.16:
                self.draw_text(ctx, u, t)
        ctx.restore()
        for p in self.d["pops"]:
            self.pop(ctx, p, t)
        q = self.score_block(t)
        if q:
            self.draw_score(ctx, t, q)
        self.surf.flush()
        buf = np.ndarray((self.H, self.surf.get_stride() // 4, 4), np.uint8, buffer=self.surf.get_data())[:, :self.W]
        al = buf[..., 3:4].astype(np.float32) / 255
        out = buf[..., [2, 1, 0]].astype(np.float32) + img.astype(np.float32) * (1 - al)
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)


class Frames:
    """board renderer + screen layer for one script; frame(i) -> uint8 RGB"""

    def __init__(self, sc, W, H, fps=30, hq=True):
        self.tl = compile5(sc, fps)
        self.R = Renderer(self.tl, W, H, grain=hq, mblur=hq)
        self.U = DuelUI(self.tl, W, H, self.R)
        self.fps = fps

    def frame(self, i):
        t = i / self.fps
        img = None if self.U.cover(t) >= 1.0 else self.R.frame(i)
        return self.U.compose(img, t)
