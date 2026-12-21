"""Frame renderer for Stil 4 -- derived from engine2/render.py (Stil 2, untouched) with a colourful
theme: gradient background with colour blobs instead of black, violet/lavender board with a frame and
a floating shadow, Stil 4 move-class badges with springy pops and label pills, softer vignette.

Original Stil 2 notes:

Per output frame:
  * N sub-frames across a 180-degree shutter (N adapts to on-screen motion) are drawn
    into three layers -- board, emission (light sources, half res), overlay (pieces,
    arrows, badges; premultiplied RGBA) -- and averaged: true temporal motion blur.
  * The averaged emission layer is bloomed (multi-scale gaussian, radius in board
    units so glows scale with zoom) and added onto the board *under* the overlay,
    exactly like the reference (light pools around squares, white halo under arrows).
  * Post: impact exposure/chromatic kick, flashes, vignette, film grain (also dithers
    the dark gradients against banding).
"""
from __future__ import annotations

import math

import cairocffi as cairo
import cv2
import numpy as np

from engine2 import ease as E
from engine2 import sprites
from engine2.timeline import (COLORS, Timeline, camera_state, color, dim_at, flash_at, isolate_at, piece_state,
                              shake_at)

from . import sprites4
from . import theme as TH

LIGHT = np.array(TH.LIGHT)
DARK = np.array(TH.DARK)
ARROW_BLACK = (0.03, 0.03, 0.035)
SHUTTER = 0.5          # fraction of a frame interval


WHITE_FLASH_CAP = 0.42     # max white-flash amount (0.9 washed whole frames out; measured: darkest 2 % of the frame stays <= ~0.5)
COLOR_FLASH_CAP = 0.6


def _surf_to_np(surf, w, h, ch=4):
    buf = surf.get_data()
    arr = np.ndarray((h, surf.get_stride() // 4, 4), np.uint8, buffer=buf)[:, :w]
    return arr


class Camera:
    def __init__(self, W, H, cx, cy, span, rot, dx=0.0, dy=0.0, drot=0.0):
        self.W, self.H = W, H
        self.cx, self.cy, self.span = cx, cy, span
        self.rot = math.radians(rot + drot)
        self.s = W / span
        self.ox = W / 2 + dx * W
        self.oy = H / 2 + dy * W

    def apply(self, ctx, k=1.0):
        ctx.translate(self.ox * k, self.oy * k)
        ctx.rotate(self.rot)
        ctx.scale(self.s * k, self.s * k)
        ctx.translate(-self.cx, -self.cy)

    def to_screen(self, x, y):
        c, s = math.cos(self.rot), math.sin(self.rot)
        X, Y = (x - self.cx) * self.s, (y - self.cy) * self.s
        return self.ox + c * X - s * Y, self.oy + s * X + c * Y


def _arrow_poly(p0, p1, prog, shaft=0.22, head_w=0.56, head_l=0.46, start_off=0.0, end_off=0.0):
    """Polygon (board units) of a straight arrow drawn to 'prog' of its length."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    Lf = math.hypot(dx, dy)
    L = Lf - end_off
    if L < 1e-6 or Lf < 1e-6:
        return []
    ux, uy = dx / Lf, dy / Lf
    nx, ny = -uy, ux
    L1 = start_off + (L - start_off) * prog
    sx, sy = p0[0] + ux * start_off, p0[1] + uy * start_off
    tipx, tipy = p0[0] + ux * L1, p0[1] + uy * L1
    hl = min(head_l, max(0.0, L1 - start_off))
    bx, by = tipx - ux * hl, tipy - uy * hl
    hw = head_w * min(1.0, hl / head_l) if head_l > 0 else head_w
    sw = shaft / 2
    return [(sx + nx * sw, sy + ny * sw), (bx + nx * sw, by + ny * sw), (bx + nx * hw / 2, by + ny * hw / 2),
            (tipx, tipy), (bx - nx * hw / 2, by - ny * hw / 2), (bx - nx * sw, by - ny * sw),
            (sx - nx * sw, sy - ny * sw)]


def _poly(ctx, pts):
    if not pts:
        return
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.close_path()


def _shards(p0, p1, t_rel, seed):
    """Arrow shatter: list of (polygon, alpha) in board units."""
    rng = np.random.default_rng(seed)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    n = max(6, int(L * 2.6))
    cuts = np.sort(rng.uniform(0.05, 0.95, n - 1))
    cuts = np.concatenate([[0], cuts, [1]])
    out = []
    life = 0.75
    if t_rel > life:
        return out
    u = t_rel / life
    for i in range(n):
        a, b = cuts[i] * L, cuts[i + 1] * L
        w = rng.uniform(0.08, 0.16) if i < n - 1 else 0.40
        j1, j2 = rng.uniform(-0.18, 0.18, 2)
        loc = [(a + j1, -w / 2), (b + j2, -w * rng.uniform(.1, .5)), (b - j2, w / 2), (a - j1, w * rng.uniform(.1, .5))]
        # each shard: drifts a little forward + sideways, slow spin, shrinks while fading
        side = rng.uniform(-1, 1) * 0.55
        fwd = rng.uniform(0.2, 0.9)
        spin = rng.uniform(-1.6, 1.6)
        d = E.outCubic(u)
        cx_l, cy_l = (a + b) / 2, 0
        sc = 1 - 0.6 * u
        pts = []
        cs, sn = math.cos(spin * d), math.sin(spin * d)
        for (lx, ly) in loc:
            lx2, ly2 = (lx - cx_l) * sc, ly * sc
            rx, ry = lx2 * cs - ly2 * sn, lx2 * sn + ly2 * cs
            gx = cx_l + rx + fwd * d
            gy = ry + side * d
            pts.append((p0[0] + ux * gx + nx * gy, p0[1] + uy * gx + ny * gy))
        out.append((pts, (1 - u) ** 1.2))
    return out


def _bezier(p0, pv, p1, n=40):
    pts = []
    for i in range(n + 1):
        u = i / n
        x = (1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * pv[0] + u * u * p1[0]
        y = (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * pv[1] + u * u * p1[1]
        pts.append((x, y))
    return pts


def _curve_ctrl(p0, p1, bend):
    mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy) or 1
    return (mx - dy / L * bend * L, my + dx / L * bend * L)


def blur(img, sigma):
    """Gaussian blur of an HxWxC float image; large radii via pyramid down/up."""
    if sigma < 0.5:
        return img
    h, w = img.shape[:2]
    f = 1
    while sigma / f > 10 and min(h, w) / (f * 2) > 16:
        f *= 2
    if f > 1:
        small = cv2.resize(img, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma / f)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(img, (0, 0), sigma)


class Renderer:
    """Layers per sub-frame (all accumulated over the shutter, then composited once):
         B  board (RGB)                       squares, coordinates, board light
         P  paint (premult RGBA, half res)    glow squares, label tint, arrow/curve halos, blocked marks
         A  additive light (RGB, half res)    light sweep, shard sparkle
         M  mid (premult RGBA)                arrow + curve bodies  (under the pieces, like the reference)
         O  overlay (premult RGBA)            shadows, pieces, label text, badges, shards
       Composite: B -> paint(blur(P)) as soft-edged colour -> + luminous haze(P) + A -> M -> O -> post.
    """

    def __init__(self, tl: Timeline, W: int, H: int, grain=True, mblur=True, max_sub=40):
        self.pill_screen = []
        self.tl, self.W, self.H = tl, W, H
        self.aspect = H / W
        self.grain = grain
        self.mblur = mblur
        self.max_sub = max_sub
        self.EW, self.EH = W // 2, H // 2
        self.surf_b = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
        self.surf_p = cairo.ImageSurface(cairo.FORMAT_ARGB32, self.EW, self.EH)
        self.surf_a = cairo.ImageSurface(cairo.FORMAT_RGB24, self.EW, self.EH)
        self.surf_h = cairo.ImageSurface(cairo.FORMAT_RGB24, self.EW, self.EH)   # arrow halo clouds
        # engine rule: an arrow whose target square carries a label (at any overlapping time)
        # stops at that square's near edge, so the label text stays readable
        for o in tl.overlays:
            if o.kind == "arrow" and not isinstance(o.data.get("end"), (int, float)):
                for lb in tl.overlays:
                    if lb.kind == "label" and lb.sq == o.data.get("to") and lb.t_on < o.t_off and o.t_on < lb.t_off:
                        o.data["end"] = "edge"
        self.surf_m = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        self.surf_o = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
        v = 1 - 0.36 * np.clip((r - 0.60) / 0.85, 0, 1) ** 1.5
        self.bg = background(W, H)
        self.surf_bg = sprites._to_surface(np.concatenate([self.bg, np.ones((H, W, 1), np.float32)], 2))
        self.vignette = v[..., None].astype(np.float32)
        rng = np.random.default_rng(11)
        self.noise = [rng.normal(0, 1, (H, W)).astype(np.float32) for _ in range(6)]
        self.pmips = {}
        for c in "wb":
            for p in "KQRBNP":
                self.pmips[c + p] = sprites.piece_mips(c + p)
        self.coords = {}
        for i in range(8):
            for light in (0, 1):
                rgb = TH.COORD_ON_LIGHT if light else TH.COORD_ON_DARK
                self.coords[(str(i + 1), light)] = sprites.coord_mip(str(i + 1), rgb)
                self.coords[("abcdefgh"[i], light)] = sprites.coord_mip("abcdefgh"[i], rgb)

    # ------------------------------------------------------------------ helpers
    def camera(self, t):
        cx, cy, span, rot, sh = camera_state(self.tl, t, self.aspect)
        dx, dy, dr, ch, ex = shake_at(self.tl, t)
        return Camera(self.W, self.H, cx, cy, span, rot, dx, dy, dr), sh

    def _draw_mip(self, ctx, mip, cx, cy, size, rot, flipx=1.0, alpha=1.0):
        """Draw sprite centred at device (cx,cy) with its longer side = 'size' px."""
        if alpha <= 0.002 or size < 1:
            return
        px, surf, w, h = mip.pick(size)
        sc = size / max(w, h)
        ctx.save()
        ctx.translate(cx, cy)
        ctx.rotate(rot)
        fx = flipx if abs(flipx) > 2e-3 else 2e-3
        ctx.scale(sc * fx, sc)
        ctx.translate(-w / 2, -h / 2)
        ctx.set_source_surface(surf, 0, 0)
        ctx.get_source().set_filter(cairo.FILTER_GOOD)
        if alpha >= 0.999:
            ctx.paint()
        else:
            ctx.paint_with_alpha(alpha)
        ctx.restore()

    @staticmethod
    def _alpha(o, t, fade_in=0.12, fade_out=0.18):
        if t < o.t_on or t > o.t_off + fade_out:
            return 0.0
        a = min(1.0, (t - o.t_on) / fade_in) if fade_in > 0 else 1.0
        if t > o.t_off:
            a *= 1 - (t - o.t_off) / fade_out
        return max(0.0, a)

    @staticmethod
    def _clear(surf):
        c = cairo.Context(surf)
        c.set_operator(cairo.OPERATOR_CLEAR)
        c.paint()
        c.set_operator(cairo.OPERATOR_OVER)
        return c

    # ------------------------------------------------------------------ one sub-frame
    def draw(self, t):
        tl = self.tl
        cam, sh = self.camera(t)
        W, H = self.W, self.H
        dim = dim_at(tl, t)
        board_a, keep, others_a = isolate_at(tl, t)
        sqpx = cam.s

        cb = cairo.Context(self.surf_b)
        cb.set_source_surface(self.surf_bg, 0, 0)
        cb.paint()
        cp = self._clear(self.surf_p)
        ca_ = cairo.Context(self.surf_a)
        ca_.set_source_rgb(0, 0, 0)
        ca_.paint()
        cm = self._clear(self.surf_m)
        ch_ = cairo.Context(self.surf_h)
        ch_.set_source_rgb(0, 0, 0)
        ch_.paint()
        co = self._clear(self.surf_o)
        for c, k in ((cb, 1.0), (cp, 0.5), (ca_, 0.5), (cm, 1.0), (ch_, 0.5)):
            c.save()
            cam.apply(c, k)
        ca_.set_operator(cairo.OPERATOR_ADD)
        ch_.set_operator(cairo.OPERATOR_ADD)

        # ---------------- board
        bmul = (1 - dim) * board_a
        if board_a > 0.003:
            # floating shadow + frame (fade with isolate, not with dim: the board stays an object)
            for k in range(7):
                g_ = 0.10 + k * 0.09
                cb.rectangle(-g_ + 0.10, -g_ + 0.22, 8 + 2 * g_, 8 + 2 * g_)
                cb.set_source_rgba(0.02, 0.0, 0.06, 0.07 * board_a)
                cb.fill()
            fr = 0.13
            cb.rectangle(-fr, -fr, 8 + 2 * fr, 8 + 2 * fr)
            cb.set_source_rgba(*(np.array(TH.DARK) * 0.42 * (0.4 + 0.6 * (1 - dim))), board_a)
            cb.fill()
            cb.rectangle(-fr, -fr, 8 + 2 * fr, 8 + 2 * fr)
            cb.set_line_width(0.025)
            cb.set_source_rgba(0.85, 0.75, 1.0, 0.35 * board_a)
            cb.stroke()
        if bmul > 0.003:
            cb.set_source_rgb(*(LIGHT * bmul))
            cb.rectangle(0, 0, 8, 8)
            cb.fill()
            cb.set_source_rgb(*(DARK * bmul))
            for f in range(8):
                for r in range(8):
                    if (f + r) % 2 == 1:
                        cb.rectangle(f, r, 1, 1)
            cb.fill()
            g = cairo.RadialGradient(cam.cx, cam.cy, 0, cam.cx, cam.cy, max(4.0, cam.span * 0.8))
            g.add_color_stop_rgba(0, 1, 1, 1, 0.06 * bmul)
            g.add_color_stop_rgba(1, 1, 1, 1, 0.0)
            cb.set_source(g)
            cb.rectangle(0, 0, 8, 8)
            cb.fill()
        cb.restore()
        if bmul > 0.05 and sqpx > 40:
            ca = min(1.0, (sqpx - 40) / 40) * bmul
            for i in range(8):
                rank_lbl = str(8 - i) if not tl.flip else str(i + 1)
                x, y = cam.to_screen(0.13, i + 0.15)
                self._draw_mip(cb, self.coords[(rank_lbl, i % 2 == 0)], x, y, sqpx, cam.rot, alpha=ca)
                file_lbl = "abcdefgh"[i] if not tl.flip else "abcdefgh"[7 - i]
                x, y = cam.to_screen(i + 0.88, 7.85)
                self._draw_mip(cb, self.coords[(file_lbl, i % 2 == 1)], x, y, sqpx, cam.rot, alpha=ca)
        cb.save()
        cam.apply(cb)

        badges, labels, arrows = [], [], []
        for o in tl.overlays:
            if o.kind == "glow":
                a = self._alpha(o, t, 0.10, 0.25)
                if a <= 0:
                    continue
                x, y = tl.sq_xy(o.sq)
                rgb = color(o.data.get("color", "teal"))
                inten = float(o.data.get("intensity", 1.0))
                tau = t - o.t_on
                pop = 1 + 0.5 * math.exp(-tau / 0.10) if tau >= 0 else 1
                pulse = 1 + float(o.data.get("pulse", 0.0)) * math.sin(2 * math.pi * tau / (tl.beat * 2))
                k = min(1.0, a * inten) * board_a
                # soft-edged solid colour (paint) + luminous spill (haze, from the same layer)
                cp.set_source_rgba(*rgb, k)
                grow = 0.06 * (pop - 1)
                cp.rectangle(x - 0.5 - grow, y - 0.5 - grow, 1 + 2 * grow, 1 + 2 * grow)
                cp.fill()
                if pulse != 1:
                    ca_.set_source_rgb(*(np.array(rgb) * 0.25 * (pulse - 1 + 0.1) * k))
                    ca_.rectangle(x - 0.5, y - 0.5, 1, 1)
                    ca_.fill()
            elif o.kind == "label":
                a = self._alpha(o, t, 0.08, 0.2)
                if a <= 0:
                    continue
                x, y = tl.sq_xy(o.sq)
                cp.set_source_rgba(*color(o.data.get("color", "pink")), a)
                cp.rectangle(x - 0.5, y - 0.5, 1, 1)
                cp.fill()
                labels.append((o, a))
            elif o.kind == "mark":
                a = self._alpha(o, t, 0.08, 0.2)
                if a <= 0:
                    continue
                x, y = tl.sq_xy(o.sq)
                cp.set_source_rgba(*color(o.data.get("color", "red")), 0.55 * a * board_a)
                cp.rectangle(x - 0.5, y - 0.5, 1, 1)
                cp.fill()
                badges.append((o, a))
            elif o.kind in ("arrow", "curve"):
                a = self._alpha(o, t, 0.0, 0.15)
                if a > 0 or ("shatter_t" in o.data and t >= o.data["shatter_t"]):
                    arrows.append((o, a))
            elif o.kind == "badge":
                a = self._alpha(o, t, 0.0, 0.15)
                if a > 0:
                    badges.append((o, a))
            elif o.kind == "sweep":
                dur = float(o.data.get("dur", 0.9))
                u = (t - o.t_on) / dur
                if 0 <= u <= 1:
                    ang = math.radians(float(o.data.get("angle", 35)))
                    pos = -3 + 14 * E.inOutSine(u)
                    dxs, dys = math.cos(ang), math.sin(ang)
                    inten = float(o.data.get("intensity", 0.5)) * math.sin(math.pi * u) * board_a
                    for ctx_, wdt, k in ((ca_, 1.3, 1.0), (cb, 0.6, 0.35)):
                        g = cairo.LinearGradient(pos * dxs - wdt * dxs, pos * dys - wdt * dys,
                                                 pos * dxs + wdt * dxs, pos * dys + wdt * dys)
                        g.add_color_stop_rgba(0, 1, 1, 1, 0)
                        g.add_color_stop_rgba(0.5, 1, 1, 1, inten * k)
                        g.add_color_stop_rgba(1, 1, 1, 1, 0)
                        ctx_.save()
                        ctx_.rectangle(0, 0, 8, 8)
                        ctx_.clip()
                        ctx_.set_source(g)
                        ctx_.paint()
                        ctx_.restore()

        # ---------------- arrows / curves: halo -> paint, body -> mid layer (under pieces)
        for (o, a) in arrows:
            p0, p1 = o.data["p0"], o.data["p1"]
            draw_t = float(o.data.get("draw", 0.5)) * tl.beat
            prog = E.outCubic((t - o.t_on) / max(1e-3, draw_t))
            if o.kind == "arrow":
                st = o.data.get("shatter_t")
                if st is not None and t >= st:
                    for pts, sa in _shards(p0, p1, t - st, (hash((p0, p1)) % 997)):
                        _poly(cm, pts)
                        cm.set_source_rgba(1, 1, 1, sa)
                        cm.fill()
                        _poly(ca_, pts)
                        ca_.set_source_rgb(sa * 0.9, sa * 0.9, sa * 0.9)
                        ca_.fill()
                    continue
                s0 = float(o.data.get("start", 0.0))
                e0 = o.data.get("end", 0.12)
                if e0 == "edge":           # stop at the target square's border (e.g. an "M1" label)
                    dx_, dy_ = p1[0] - p0[0], p1[1] - p0[1]
                    L_ = math.hypot(dx_, dy_) or 1
                    e0 = 0.5 / max(abs(dx_ / L_), abs(dy_ / L_)) + 0.05
                e0 = float(e0)
                halo = float(o.data.get("halo", 1.0)) * (0.45 if o.data.get("dash") else 1.0)
                hc = color(o.data.get("halo_color", "white"))
                # halo: an uneven cloud of soft blobs along the drawn part of the arrow (blurred wide in post)
                dxh, dyh = p1[0] - p0[0], p1[1] - p0[1]
                Lh = math.hypot(dxh, dyh) or 1
                uxh, uyh = dxh / Lh, dyh / Lh
                Ld = s0 + (Lh - e0 - s0) * prog
                rng_h = np.random.default_rng(int(abs(p0[0] * 131 + p0[1] * 17 + p1[0] * 7 + p1[1])) % 9973)
                k_ = 0.0
                hv = 0.37 * a * halo
                while k_ <= Ld + 1e-6:
                    r_ = rng_h.uniform(0.26, 0.42) * (1.35 if Ld - k_ < 0.5 else 1.0)
                    jx, jy = rng_h.uniform(-0.08, 0.08, 2)
                    ch_.arc(p0[0] + uxh * k_ + jx, p0[1] + uyh * k_ + jy, r_, 0, 2 * math.pi)
                    ch_.set_source_rgb(hv * rng_h.uniform(0.75, 1.0), hv, hv)
                    ch_.fill()
                    k_ += 0.3
                # the origin square sits in light too (like the reference)
                ch_.set_source_rgb(hv * 0.9, hv * 0.9, hv * 0.9)
                ch_.rectangle(p0[0] - 0.40, p0[1] - 0.40, 0.80, 0.80)
                ch_.fill()
                _poly(cm, _arrow_poly(p0, p1, prog, shaft=0.25, head_w=0.62, head_l=0.52, start_off=s0, end_off=e0))
                style = o.data.get("style", "black")
                rgb_ = ARROW_BLACK if style == "black" else color(style)
                if o.data.get("dash"):        # engine line (--resigned-mate): a ghost arrow, translucent body + dashes
                    cm.set_source_rgba(*rgb_, 0.28 * a)
                    cm.fill_preserve()
                    cm.save()
                    cm.set_dash([0.16, 0.10])
                    cm.set_line_width(0.055)
                    cm.set_line_join(cairo.LINE_JOIN_ROUND)
                    cm.set_source_rgba(*rgb_, 0.95 * a)
                    cm.stroke()
                    cm.restore()
                else:
                    cm.set_source_rgba(*rgb_, a)
                    cm.fill()
            else:
                pv = o.data.get("pv") or _curve_ctrl(p0, p1, float(o.data.get("bend", 0.28)))
                pts = _bezier(p0, pv, p1, 60)
                n = max(2, int(len(pts) * prog))
                seg = pts[:n]
                rgb = color(o.data.get("color", "red"))
                w = float(o.data.get("width", 0.15))
                (xa, ya), (xb, yb) = seg[-2], seg[-1]
                Lh = math.hypot(xb - xa, yb - ya) or 1
                ux, uy = (xb - xa) / Lh, (yb - ya) / Lh
                hl, hw = 0.38, 0.50
                tip = (xb, yb)
                base = (tip[0] - ux * hl, tip[1] - uy * hl)
                head = [tip, (base[0] - uy * hw / 2, base[1] + ux * hw / 2), (base[0] + uy * hw / 2, base[1] - ux * hw / 2)]
                body = [p for p in seg if math.hypot(p[0] - tip[0], p[1] - tip[1]) > hl * 0.8] or seg[:1]
                for ctx_, ww, alpha in ((cp, w * 1.9, 0.5 * a), (cm, w, a)):
                    ctx_.set_line_width(ww)
                    ctx_.set_line_cap(cairo.LINE_CAP_ROUND)
                    ctx_.set_line_join(cairo.LINE_JOIN_ROUND)
                    ctx_.move_to(*body[0])
                    for p in body[1:]:
                        ctx_.line_to(*p)
                    ctx_.set_source_rgba(*rgb, alpha)
                    ctx_.stroke()
                    if ctx_ is cp:
                        ctx_.set_line_width(ww * 0.8)
                        _poly(ctx_, head)
                        ctx_.stroke_preserve()
                        ctx_.fill()
                    else:
                        _poly(ctx_, head)
                        ctx_.fill()
        cb.restore()

        # ---------------- pieces (shadow offset fixed in screen space -> raised layer / parallax)
        pstates = []
        for pc in tl.pieces:
            ps = piece_state(pc, t)
            if ps is None:
                continue
            a = ps["alpha"]
            if keep is not None and pc.pid not in keep:
                a *= others_a
            if a <= 0.003:
                continue
            ps["alpha"] = a
            pstates.append(ps)
        pstates.sort(key=lambda p: (p["moving"], p["lift"]))
        for ps in pstates:
            sx, sy = cam.to_screen(ps["x"], ps["y"])
            size = sqpx * 1.0 * (1 + ps["lift"] * 0.5)
            pm, sm = self.pmips[ps["name"]]
            off = sqpx * (1 + ps["lift"] * 4.0)
            sh_a = 0.5 * ps["alpha"] * max(0.25, 1 - ps["lift"] * 0.6) * (0.35 + 0.65 * board_a)
            rot = cam.rot + math.radians(ps["rot"])
            self._draw_mip(co, sm, sx + 0.045 * off, sy + 0.065 * off, size * (1.25 + 0.1 * ps["lift"]), rot,
                           ps["flip"], sh_a)
            self._draw_mip(co, pm, sx, sy, size, rot, ps["flip"], ps["alpha"])

        # ---------------- label text, badges (corner discs)
        for (o, a) in labels:
            x, y = tl.sq_xy(o.sq)
            sx, sy = cam.to_screen(x, y)
            mip = sprites.text_mip(o.data.get("text", "M1"), (0.16, 0.10, 0.12))
            lr = math.atan2(math.sin(cam.rot), math.cos(cam.rot))
            lr = max(-math.radians(15), min(math.radians(15), lr))      # keep text near upright
            self._draw_mip(co, mip, sx, sy, sqpx, lr, alpha=a)
        self.badge_screen = []
        self.pill_screen = []
        for (o, a) in badges:
            x, y = tl.sq_xy(o.sq)
            corner = o.data.get("corner", "tr")
            ox = 0.40 if "r" in corner else -0.40
            oy = -0.40 if "t" in corner else 0.40
            sx, sy = cam.to_screen(x + ox, y + oy)
            tau = t - o.t_on
            kind = o.data.get("kind", "great") if o.kind == "badge" else "blocked"
            if kind in TH.CLS:
                big = not TH.CLS[kind][3]
                dur_pop = 0.42 if big else 0.26
                sc = E.outBack(min(1.0, tau / dur_pop), 3.2 if big else 2.0)
                wob = math.radians(14) * math.sin(tau * 18) * math.exp(-tau / 0.18) if big else 0.0
                size = sqpx * float(o.data.get("size", 0.50 if big else 0.38)) * sc
                # coloured ring burst behind the badge (big classes)
                if big and 0 <= tau < 0.6:
                    u = tau / 0.6
                    co.save()
                    co.arc(sx, sy, size * (0.5 + 1.1 * E.outCubic(u)), 0, 2 * math.pi)
                    co.set_line_width(max(1.0, size * 0.10 * (1 - u)))
                    co.set_source_rgba(*TH.cls_rgb(kind), 0.9 * (1 - u) * a)
                    co.stroke()
                    co.restore()
                self._draw_mip(co, sprites4.badge_mip(kind), sx, sy, size, wob, alpha=a)
                self.badge_screen.append((o, sx, sy, size, a))
                if o.data.get("pill") and tau > 0.05:
                    # the label pill is screen-space UI: recorded here, drawn by engine4/ui.py AFTER the zoom punch,
                    # clamped inside the TikTok safe zone, and dropped when a big pop shows the same word
                    ps = max(0.85, min(1.7, sqpx / TH.SQ)) * float(o.data.get("pill_scale", 1.0))
                    pm = sprites4.pill_mip(kind, 72, o.data.get("pill_text"))      # 2x base: always down-sampled
                    pw, ph = pm.w0 * ps * 34 / 72, pm.h0 * ps * 34 / 72
                    u = min(1.0, (tau - 0.05) / 0.30)
                    psc = E.outBack(u, 2.2)
                    side = o.data.get("pill_side") or ("left" if sx > self.W * 0.55 else "right")
                    px_ = sx + (size * 0.45 + pw * 0.5 * psc) * (1 if side == "right" else -1)
                    py_ = sy - size * 0.05
                    self.pill_screen.append({"o": o, "kind": kind, "text": o.data.get("pill_text"), "x": px_,
                                             "y": py_, "scale": ps * 34 / 72 * psc, "alpha": a * min(1.0, u * 3)})
            else:
                sc = E.outBack(min(1.0, tau / 0.28), 2.4)
                size = sqpx * float(o.data.get("size", 0.40 if o.kind == "badge" else 0.30)) * sc
                self._draw_mip(co, sprites.badge_mip(kind), sx, sy, size, cam.rot * 0.25 if o.kind == "badge" else 0.0, alpha=a)

        for c in (cp, ca_, cm, ch_):
            c.restore()
        for s_ in (self.surf_b, self.surf_p, self.surf_a, self.surf_m, self.surf_o, self.surf_h):
            s_.flush()
        b = _surf_to_np(self.surf_b, W, H)[..., 2::-1].astype(np.float32)
        p = _surf_to_np(self.surf_p, self.EW, self.EH)[..., [2, 1, 0, 3]].astype(np.float32)
        ad = _surf_to_np(self.surf_a, self.EW, self.EH)[..., 2::-1].astype(np.float32)
        m = _surf_to_np(self.surf_m, W, H)[..., [2, 1, 0, 3]].astype(np.float32)
        o = _surf_to_np(self.surf_o, W, H)[..., [2, 1, 0, 3]].astype(np.float32)
        hh = _surf_to_np(self.surf_h, self.EW, self.EH)[..., 2:3].astype(np.float32)
        return [b, p, ad, m, o, hh]

    def _motion_px(self, ta, tb):
        ca, _ = self.camera(ta)
        cb_, _ = self.camera(tb)
        pts = [(0, 0), (8, 0), (0, 8), (8, 8), (4, 4)]
        d = 0.0
        for (x, y) in pts:
            xa, ya = ca.to_screen(x, y)
            xb, yb = cb_.to_screen(x, y)
            # only count points near the visible frame
            d = max(d, math.hypot(xa - xb, ya - yb) * (1.0 if -self.W < xa < 2 * self.W else 0.3))
        for pc in self.tl.pieces:
            pa, pb = piece_state(pc, ta), piece_state(pc, tb)
            if not pa or not pb:
                continue
            if pa["x"] == pb["x"] and pa["y"] == pb["y"] and pa["rot"] == pb["rot"] and pa["flip"] == pb["flip"]:
                continue
            xa, ya = ca.to_screen(pa["x"], pa["y"])
            xb, yb = cb_.to_screen(pb["x"], pb["y"])
            r = ca.s * 0.5 * (1 + pa["lift"] * 0.5)
            dd = math.hypot(xa - xb, ya - yb) + abs(math.radians(pa["rot"] - pb["rot"])) * r + abs(pa["flip"] - pb["flip"]) * r \
                + abs(pa["lift"] - pb["lift"]) * ca.s * 0.5
            d = max(d, dd)
        return d

    # ------------------------------------------------------------------ full frame
    # ------------------------------------------------------------------ full frame
    def frame(self, fi: int) -> np.ndarray:
        tl = self.tl
        t = fi / tl.fps
        dt = SHUTTER / tl.fps
        ta, tb = t - dt / 2, t + dt / 2
        for sh in tl.shots:                    # never blend across a cut
            if sh.t0 <= t < sh.t1:
                ta, tb = max(ta, sh.t0), min(tb, sh.t1 - 1e-4)
                break
        n = 1
        if self.mblur:
            d = self._motion_px(ta, tb)
            n = int(min(self.max_sub, max(1, math.ceil(d / 1.5))))
        acc = None
        for k in range(n):
            ts = ta + (tb - ta) * ((k + 0.5) / n) if n > 1 else t
            layers = self.draw(ts)
            if acc is None:
                acc = layers
            else:
                for i in range(6):
                    acc[i] += layers[i]
        inv = 1.0 / (255.0 * n)
        acc = [x * inv for x in acc]
        cam, _ = self.camera(t)
        return self.post(t, *acc, cam)

    def post(self, t, B, P, A, M, O, Hh, cam):
        tl = self.tl
        W, H = self.W, self.H
        sq = cam.s * 0.5                       # px per square in the half-res light layers
        img = B
        if P[..., 3].max() > 0.002:
            # soft-edged colour: blur premultiplied paint, boost coverage so the core stays solid
            Pb = blur(P, max(0.8, 0.14 * sq))
            cov = np.clip(Pb[..., 3:4] * 1.5, 0, 1)
            col = Pb[..., :3] / np.maximum(Pb[..., 3:4], 1e-4)
            haze = 0.30 * blur(P[..., :3], max(1.0, 0.45 * sq)) + 0.22 * blur(P[..., :3], max(1.0, 1.1 * sq))
            paint = np.concatenate([col * cov, cov, haze], 2)
            paint = cv2.resize(paint, (W, H), interpolation=cv2.INTER_LINEAR)
            img = img * (1 - paint[..., 3:4]) + paint[..., :3] + paint[..., 4:]
        if A.max() > 0.002:
            Ab = 0.6 * blur(A, max(0.8, 0.12 * sq)) + 0.7 * blur(A, max(1.0, 0.45 * sq))
            img = img + cv2.resize(Ab, (W, H), interpolation=cv2.INTER_LINEAR)
        if Hh.max() > 0.002:
            # arrow halo: wide gaussian cloud, screen-blended, peak kept below pure white
            hb = 0.75 * blur(Hh, max(1.0, 0.22 * sq)) + 0.55 * blur(Hh, max(1.0, 0.55 * sq))
            hb = cv2.resize(hb, (W, H), interpolation=cv2.INTER_LINEAR)
            if hb.ndim == 2:
                hb = hb[..., None]
            amt = np.clip(hb * 1.25, 0, 0.82)
            img = 1 - (1 - img) * (1 - amt)
        img = M[..., :3] + img * (1 - M[..., 3:4])
        img = O[..., :3] + img * (1 - O[..., 3:4])
        dx, dy, dr, ch, ex = shake_at(tl, t)
        if ex > 0.01:
            img = img * (1 + 0.20 * min(ex, 1.5))
        img = np.where(img > 0.85, 0.85 + 0.15 * np.tanh((img - 0.85) / 0.15), img)
        if ch > 0.02:
            k = 0.004 * min(ch, 1.5)
            M1 = cv2.getRotationMatrix2D((W / 2, H / 2), 0, 1 + k)
            M2 = cv2.getRotationMatrix2D((W / 2, H / 2), 0, 1 - k)
            img = np.stack([cv2.warpAffine(np.ascontiguousarray(img[..., 0]), M1, (W, H), borderMode=cv2.BORDER_REPLICATE),
                            img[..., 1],
                            cv2.warpAffine(np.ascontiguousarray(img[..., 2]), M2, (W, H), borderMode=cv2.BORDER_REPLICATE)], 2)
        img = img * self.vignette
        # flashes: stacked white flashes (shot transition + cue on the same frame) are combined and capped so the
        # pieces stay readable on the brightest frame; colour flashes are capped too. Fades to black are not capped.
        white = 0.0
        for (rgb, a) in flash_at(tl, t):
            a = min(1.0, a)
            rgb = np.array(rgb, np.float32)
            if rgb.sum() > 2.9:
                white = 1 - (1 - white) * (1 - a)
            elif rgb.sum() < 0.05:
                img = img * (1 - a)
            else:
                a = min(a, COLOR_FLASH_CAP)
                img = img * (1 - a * 0.85) + rgb * a * 0.9
        if white > 0:
            img = img + (0.97 - img) * min(white, WHITE_FLASH_CAP)
        if self.grain:
            fi = int(round(t * tl.fps))
            nz = np.roll(self.noise[fi % len(self.noise)], (fi * 7919) % H, axis=0)
            img = img + 0.0030 * nz[..., None]
        return np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)


def background(W, H):
    """Static gradient + soft colour blobs (float RGB 0..1)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    v = yy / H
    top, mid, bot = (np.array(c, np.float32) for c in (TH.BG_TOP, TH.BG_MID, TH.BG_BOT))
    w1 = np.clip(1 - np.abs(v - 0.5) * 2, 0, 1)[..., None]
    img = np.where(v[..., None] < 0.5, top * (1 - w1) + mid * w1, bot * (1 - w1) + mid * w1)
    for (bx, by, br), col, st in TH.BLOBS:
        d = np.sqrt(((xx / W - bx)) ** 2 + ((yy / H - by) * H / W) ** 2) / br
        img = img + np.array(col, np.float32) * st * np.exp(-d * d * 2.2)[..., None]
    return np.clip(img, 0, 1).astype(np.float32)
