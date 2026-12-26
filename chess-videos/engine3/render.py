"""Stil 3 frame renderer.

A frame = static background (gradient, clouds, brand label, board frame, squares, coordinates)
+ three dynamic regions, each cached by a signature so still frames cost almost nothing:
  header  (title cross-fade, logo / timer dial, divider)
  board   (square glows, ghosts, pieces, neon lines, move trails, flashes, rings, bursts, badges, brackets)
  caption (tag + serif caption with gold words, question card, rewind icon, end card)
Videos are rendered in parallel contiguous segments (one process + one x264 each) and concatenated.
"""
from __future__ import annotations

import math
import os
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import chess
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import style as S
from .assets import draw_tracked, font, ghost_sprite, monogram, piece_sprite, tracked_width
from .captions import layout as cap_layout
from .script import (FADE_IN, LINE_GROW, PATH_GROW, TRAIL_FADE, TRAVEL_DELAY, Timeline)

HEADER_H = 326
BOARD_Y0, BOARD_Y1 = 326, 1376        # board region (incl. frame, brackets, file letters)
CAP_Y0 = 1376


def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def ease_io(p):
    p = clamp(p)
    return 4 * p ** 3 if p < 0.5 else 1 - (-2 * p + 2) ** 3 / 2


def ease_out(p):
    p = clamp(p)
    return 1 - (1 - p) ** 3


def mix(c1, c2, p):
    return tuple(int(round(a + (b - a) * p)) for a, b in zip(c1, c2))


def with_alpha(img: Image.Image, a: float) -> Image.Image:
    if a >= 0.999:
        return img
    out = img.copy()
    out.putalpha(img.getchannel("A").point(lambda v: int(v * a)))
    return out


class Renderer:
    def __init__(self, tl: Timeline, scale: float = 1.0, fps: int = 30):
        self.tl = tl
        self.k = scale
        self.fps = fps
        self.W, self.H = int(round(S.W * scale)) // 2 * 2, int(round(S.H * scale)) // 2 * 2
        self.sq = self.s(S.SQ)
        self.bx, self.by = self.s(S.BOARD_X), self.s(S.BOARD_Y)
        self.flip = tl.flipped
        self.base = self._background()                      # RGB, whole frame
        self.reg_board = (0, self.s(BOARD_Y0), self.W, self.s(BOARD_Y1))
        self.reg_head = (0, 0, self.W, self.s(HEADER_H))
        self.reg_cap = (0, self.s(CAP_Y0), self.W, self.H)
        self.base_board = self.base.crop(self.reg_board).convert("RGBA")
        self.base_head = self.base.crop(self.reg_head).convert("RGBA")
        self.base_cap = self.base.crop(self.reg_cap).convert("RGBA")
        self.cache = {}
        self.ev_index = {id(e): n for n, e in enumerate(tl.events)}
        # caption runs: beat i shows its caption, or the last non-empty one
        self.eff = []
        last = None
        for b in tl.beats:
            if b.caption.strip():
                last = b
            self.eff.append(last)

    def s(self, v):
        return int(round(v * self.k))

    # ------------------------------------------------------------ static background
    def _background(self) -> Image.Image:
        W, H = self.W, self.H
        ys = np.array([0, 300, 520, 1380, 1520, 1720, 1920]) * self.k
        cols = np.array([S.BG_TOP, (16, 26, 41), S.BG_MID, S.BG_MID, (17, 27, 42), (10, 18, 30), S.BG_BOT], float)
        y = np.arange(H)
        grad = np.stack([np.interp(y, ys, cols[:, c]) for c in range(3)], 1)          # H x 3
        img = np.repeat(grad[:, None, :], W, 1)
        # soft clouds: multi-octave value noise, stronger in the middle band
        rng = np.random.default_rng(7)
        cl = np.zeros((H, W))
        for oct_, amp in ((6, 1.0), (12, 0.55), (24, 0.3), (48, 0.15)):
            g = rng.random((oct_ * 2 + 1, oct_ + 1))
            im = Image.fromarray((g * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
            cl += (np.asarray(im, float) / 255 - 0.5) * amp
        band = np.interp(y, ys, [0.4, 0.7, 1.0, 1.0, 0.9, 0.6, 0.3])[:, None]
        img += cl[..., None] * band[..., None] * np.array([7, 9, 13])
        # darker edges top/bottom corners (vignette)
        xx = (np.arange(W) / W - 0.5)[None, :]
        yy = (y / H - 0.5)[:, None]
        img *= (1 - 0.18 * np.clip((xx ** 2 + yy ** 2) * 2.2 - 0.2, 0, 1))[..., None]
        img += rng.normal(0, 0.9, (H, W, 1))            # fine grain against banding
        base = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
        # board frame with a soft shadow
        x0, y0, x1, y1 = [self.s(v) for v in S.FRAME_BOX]
        sh = Image.new("L", (W, H), 0)
        ImageDraw.Draw(sh).rounded_rectangle((x0 - 4, y0 + 6, x1 + 4, y1 + 14), self.s(14), fill=150)
        sh = sh.filter(ImageFilter.GaussianBlur(self.s(18)))
        shadow = Image.new("RGBA", (W, H), (0, 2, 8, 0))
        shadow.putalpha(sh)
        base = Image.alpha_composite(base, shadow)
        d = ImageDraw.Draw(base)
        d.rounded_rectangle((x0, y0, x1, y1), self.s(S.FRAME_R), fill=S.FRAME + (255,))
        # squares
        for sq in chess.SQUARES:
            x, y_ = self.sq_xy(sq)
            light = (chess.square_file(sq) + chess.square_rank(sq)) % 2 == 1
            d.rectangle((x, y_, x + self.sq - 1, y_ + self.sq - 1), fill=(S.LIGHT if light else S.DARK) + (255,))
        # coordinates
        fr = font("sans", self.s(S.COORD_SIZE), "SemiBold")
        ff = font("sans", self.s(S.COORD_SIZE), "Regular")
        for i in range(8):
            rank = 8 - i if not self.flip else i + 1
            d.text((self.s(S.RANK_X), self.by + i * self.sq + self.sq // 2), str(rank), font=fr,
                   fill=S.COORD + (255,), anchor="mm")
            file = "abcdefgh"[i if not self.flip else 7 - i]
            d.text((self.bx + i * self.sq + self.sq // 2, self.s(S.FILE_Y)), file, font=ff,
                   fill=S.COORD + (255,), anchor="mm")
        # brand label (letter-spaced caps)
        fb = font("sans", self.s(S.BRAND_SIZE), "Bold")
        draw_tracked(d, (self.s(S.BRAND_POS[0]), self.s(S.BRAND_POS[1])), S.BRAND, fb, S.BRAND_C + (255,),
                     S.BRAND_TRACK * self.k)
        return base.convert("RGB")

    # ------------------------------------------------------------ geometry
    def sq_xy(self, sq: int) -> tuple[int, int]:
        f, r = chess.square_file(sq), chess.square_rank(sq)
        if self.flip:
            f, r = 7 - f, 7 - r
        return self.bx + f * self.sq, self.by + (7 - r) * self.sq

    def fr_xy(self, f: float, r: float) -> tuple[float, float]:
        """centre of (file, rank) in frame pixels (floats allowed)."""
        if self.flip:
            f, r = 7 - f, 7 - r
        return self.bx + (f + 0.5) * self.sq, self.by + (7 - r + 0.5) * self.sq

    def sq_c(self, sq):
        return self.fr_xy(chess.square_file(sq), chess.square_rank(sq))

    # ------------------------------------------------------------ cached sprites
    @lru_cache(maxsize=None)
    def square_sprite(self, color: str, style: str) -> tuple[Image.Image, int]:
        """Glowing square: fill + border + outer glow. style: glow | last_to | last_from | flash."""
        sq = self.sq
        pad = self.s(26)
        n = sq + 2 * pad
        im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
        if style in ("last_to", "last_from"):
            d = ImageDraw.Draw(im)
            if style == "last_to":
                d.rectangle((pad, pad, pad + sq - 1, pad + sq - 1), fill=(255, 236, 200, 26),
                            outline=(236, 210, 160, 120), width=max(1, self.s(2)))
            else:
                d.rectangle((pad, pad, pad + sq - 1, pad + sq - 1), fill=(255, 236, 200, 16))
            return im, pad
        if style == "flash":
            d = ImageDraw.Draw(im)
            d.rectangle((pad, pad, pad + sq - 1, pad + sq - 1), fill=(255, 250, 236, 235))
            im = Image.alpha_composite(im.filter(ImageFilter.GaussianBlur(self.s(10))), im)
            return im, pad
        core, glow = S.ANNO[color]
        g = Image.new("RGBA", (n, n), glow + (0,))
        m = Image.new("L", (n, n), 0)
        ImageDraw.Draw(m).rectangle((pad, pad, pad + sq - 1, pad + sq - 1), outline=200 if color != "target" else 120,
                                    width=self.s(6))
        g.putalpha(m.filter(ImageFilter.GaussianBlur(self.s(8))))
        im = Image.alpha_composite(im, g)
        d = ImageDraw.Draw(im)
        a0, a1 = S.GLOW_FILL[color]
        fill = Image.new("RGBA", (sq, sq), glow + (0,))
        fa = np.linspace(a0, a1, sq).astype(np.uint8)
        fill.putalpha(Image.fromarray(np.repeat(fa[:, None], sq, 1)))
        im.alpha_composite(fill, (pad, pad))
        ins = self.s(3) if color == "target" else 0
        d.rectangle((pad + ins, pad + ins, pad + sq - 1 - ins, pad + sq - 1 - ins), outline=S.GLOW_BORDER[color] + (230,),
                    width=max(1, self.s(2.5)))
        return im, pad

    @lru_cache(maxsize=None)
    def radial(self, color: str, radius: int) -> Image.Image:
        core, glow = S.ANNO.get(color, S.ANNO["target"])
        n = radius * 2
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        r = np.sqrt((xx - radius + 0.5) ** 2 + (yy - radius + 0.5) ** 2) / radius
        a = np.clip(1 - r, 0, 1) ** 1.4
        rgb = np.array(glow, np.float32)[None, None] * (1 - a[..., None] ** 2) + \
            np.array((255, 246, 228), np.float32)[None, None] * a[..., None] ** 2
        return Image.fromarray(np.concatenate([rgb, a[..., None] * 255], 2).clip(0, 255).astype(np.uint8), "RGBA")

    @lru_cache(maxsize=None)
    def streak(self, color: str, length: int, thick: int) -> Image.Image:
        """Horizontal lens-flare streak."""
        core, glow = S.ANNO.get(color, S.ANNO["target"])
        h = thick * 6
        yy, xx = np.mgrid[0:h, 0:length].astype(np.float32)
        u = (xx - length / 2) / (length / 2)
        v = (yy - h / 2) / (thick / 2)
        a = np.clip(1 - np.abs(u), 0, 1) ** 1.6 * (np.exp(-v ** 2) * 0.9 + 0.35 * np.exp(-(v / 4) ** 2))
        a = np.clip(a, 0, 1)
        rgb = np.array(glow, np.float32)[None, None] * (1 - a[..., None]) + np.array((255, 250, 236))[None, None] * a[..., None]
        return Image.fromarray(np.concatenate([rgb, a[..., None] * 255], 2).clip(0, 255).astype(np.uint8), "RGBA")

    @lru_cache(maxsize=4096)
    def line_sprite(self, f_sq: int, t_sq: int, color: str, grow_q: int, alpha_q: int):
        """Neon line between square centres (cropped sprite, offset)."""
        core, glow = S.ANNO[color]
        x0, y0 = self.sq_c(f_sq)
        x1, y1 = self.sq_c(t_sq)
        g = grow_q / 10.0
        x1, y1 = x0 + (x1 - x0) * g, y0 + (y1 - y0) * g
        pad = self.s(30)
        bx0, by0 = int(min(x0, x1)) - pad, int(min(y0, y1)) - pad
        bw, bh = int(abs(x1 - x0)) + 2 * pad + 1, int(abs(y1 - y0)) + 2 * pad + 1
        ss = 2
        m_glow = Image.new("L", (bw, bh), 0)
        ImageDraw.Draw(m_glow).line((x0 - bx0, y0 - by0, x1 - bx0, y1 - by0), fill=200, width=self.s(12))
        m_glow = m_glow.filter(ImageFilter.GaussianBlur(self.s(9)))
        im = Image.new("RGBA", (bw, bh), glow + (0,))
        im.putalpha(m_glow)
        hi = Image.new("L", (bw * ss, bh * ss), 0)
        dd = ImageDraw.Draw(hi)
        w = max(2, int(round(self.s(4) * ss)))
        P = lambda x, y: ((x - bx0) * ss, (y - by0) * ss)  # noqa: E731
        dd.line(P(x0, y0) + P(x1, y1), fill=255, width=w)
        r = w * 0.9
        for (x, y) in ((x0, y0), (x1, y1)):
            cx, cy = P(x, y)
            dd.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
        hi = hi.resize((bw, bh), Image.LANCZOS)
        c = Image.new("RGBA", (bw, bh), core + (0,))
        c.putalpha(hi)
        im = Image.alpha_composite(im, c)
        return with_alpha(im, alpha_q / 10.0), (bx0, by0)

    @lru_cache(maxsize=None)
    def badge_sprite(self, kind: str, scale_q: int) -> Image.Image:
        glyph, col = S.BADGE[kind]
        k = scale_q / 10.0
        w, h = int(self.s(52) * k), int(self.s(42) * k)
        ss = 3
        im = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        bw = max(2, int(self.s(2.4) * ss * k))
        d.rounded_rectangle((0, 0, w * ss - 1, h * ss - 1), int(self.s(8) * ss * k), fill=(16, 24, 40, 245),
                            outline=col + (255,), width=bw)
        f = font("sans", max(6, int(self.s(28) * ss * k)), "ExtraBold")
        d.text((w * ss / 2, h * ss / 2), glyph, font=f, fill=col + (255,), anchor="mm")
        return im.resize((w, h), Image.LANCZOS)

    # ------------------------------------------------------------ state at t
    def overlay_alpha(self, o, t):
        if t < o.t_on:
            return 0.0
        a = clamp((t - o.t_on) / FADE_IN) if o.kind not in ("lastmove", "check") else 1.0
        if t >= o.t_off:
            if o.fade_out <= 0:
                return 0.0
            a *= clamp(1 - (t - o.t_off) / o.fade_out)
        return a

    def active(self, t):
        out = []
        for o in self.tl.overlays:
            if o.t_on <= t and (t < o.t_off or (o.fade_out > 0 and t < o.t_off + o.fade_out)):
                out.append(o)
        return out

    def board_state(self, t):
        """(static board, moving event or None, set-transition event or None)."""
        board = self.tl.start_board
        mov = trans = None
        for e in self.tl.events:
            if e.t0 > t:
                break
            if e.kind == "move" and t < e.t1 + TRAIL_FADE:
                mov = e
            if e.kind == "set" and t < e.t1:
                trans = e
            board = e.after
        return board, mov, trans

    # ------------------------------------------------------------ board region
    def board_sig(self, t):
        board, mov, trans = self.board_state(t)
        q = lambda x: round(x * self.fps)  # noqa: E731  (one step per frame while animating)
        parts = [board.board_fen()]
        if mov is not None:
            parts.append(("m", self.ev_index[id(mov)], q(min(t - mov.t0, mov.t1 - mov.t0 + TRAIL_FADE))))
        if trans is not None:
            parts.append(("s", self.ev_index[id(trans)], q(t - trans.t0)))
        for o in self.active(t):
            a = self.overlay_alpha(o, t)
            anim = o.kind in ("burst", "ring", "flash", "ghostfade", "badge") or a < 1 or \
                (o.kind == "line" and t - o.t_on < LINE_GROW)
            parts.append((o.uid, q(t - o.t_on) if anim else -1, round(a * 20)))
        parts.append(("br", round(self.bracket_p(t) * 20)))
        return tuple(parts)

    def bracket_p(self, t):
        p = 0.0
        for c in self.tl.cards:
            if c.t_on <= t < c.t_off + 0.25:
                p = max(p, min(ease_out((t - c.t_on) / 0.3), clamp(1 - (t - c.t_off) / 0.25)))
        for b in self.tl.beats:
            for (t0, n) in b.countdowns:
                if t0 - 0.1 <= t < t0 + n + 0.25:
                    p = max(p, min(ease_out((t - t0 + 0.1) / 0.3), clamp(1 - (t - t0 - n) / 0.25)))
        return p

    def paste(self, img, spr, xy):
        x, y = int(round(xy[0])), int(round(xy[1] - self.reg_board[1]))
        img.alpha_composite(spr, (max(0, x), max(0, y)),
                            (max(0, -x), max(0, -y)) if (x < 0 or y < 0) else (0, 0))

    def draw_board(self, t) -> Image.Image:
        sig = self.board_sig(t)
        if self.cache.get("bsig") == sig:
            return self.cache["bimg"]
        board, mov, trans = self.board_state(t)
        if trans is not None and trans.style != "cut" and t < trans.t1:
            p = (t - trans.t0) / max(1e-6, trans.t1 - trans.t0)
            if trans.style == "fade":
                a = self._board_img(t, trans.before, None, exclude_new=True)
                b = self._board_img(t, trans.after, None)
                img = Image.blend(a, b, ease_io(p))
            else:
                img = self._board_img(t, trans.before if p < 0.5 else trans.after, None)
                img = self._glitch(img, p)
        else:
            img = self._board_img(t, board, mov)
        self.cache["bsig"], self.cache["bimg"] = sig, img
        return img

    def _glitch(self, img, p):
        """Rewind transition (reference: brightened, slightly torn board with scanlines while it rewinds)."""
        amp = math.sin(math.pi * clamp(p)) ** 0.7
        rng = np.random.default_rng(int(p * 97) + 3)
        a = np.asarray(img).copy()
        h = a.shape[0]
        y = 0
        while y < h:
            bh = int(rng.integers(self.s(10), self.s(60)))
            if rng.random() < 0.35:
                dx = int(rng.normal(0, self.s(14) * amp))
                a[y:y + bh] = np.roll(a[y:y + bh], dx, axis=1)
            y += bh
        out = Image.fromarray(a, "RGBA")
        veil = Image.new("RGBA", out.size, (190, 205, 228, int(46 * amp)))
        out = Image.alpha_composite(out, veil)
        d = ImageDraw.Draw(out)
        for _ in range(int(10 * amp)):                     # thin bright scanlines
            yy = int(rng.integers(0, h))
            x0 = int(rng.integers(0, out.width // 2))
            d.line((x0, yy, x0 + int(rng.integers(self.s(80), self.s(420))), yy),
                   fill=(230, 238, 250, int(120 * amp)), width=1)
        # only the board frame glitches; the background around it stays put
        x0, y0, x1, y1 = [self.s(v) for v in S.FRAME_BOX]
        oy = self.reg_board[1]
        m = Image.new("L", out.size, 0)
        ImageDraw.Draw(m).rectangle((x0, y0 - oy, x1, y1 - oy), fill=255)
        res = img.copy()
        res.paste(out, (0, 0), m)
        return res

    def _board_img(self, t, board, mov, exclude_new=False):
        img = self.base_board.copy()
        act = [] if exclude_new else self.active(t)
        sq = self.sq
        # 1. square glows (under pieces); line-end glows first so explicit glows win
        act = sorted(act, key=lambda o: 0 if o.kind == "line" else 1)
        explicit = {q for o in act if o.kind == "glow" and self.overlay_alpha(o, t) > 0 for q in o.data["squares"]}
        for o in act:
            a = self.overlay_alpha(o, t)
            if a <= 0:
                continue
            if o.kind == "lastmove":
                for n, s_ in enumerate(o.data["squares"]):
                    spr, pad = self.square_sprite("target", "last_from" if n == 0 else "last_to")
                    x, y = self.sq_xy(s_)
                    self.paste(img, with_alpha(spr, a), (x - pad, y - pad))
            elif o.kind in ("glow", "check"):
                spr, pad = self.square_sprite(o.data["color"], "glow")
                for s_ in o.data["squares"]:
                    x, y = self.sq_xy(s_)
                    self.paste(img, with_alpha(spr, a), (x - pad, y - pad))
            elif o.kind == "line":
                if o.data["to"] in explicit:
                    continue                     # an explicit glow on that square wins
                for s_ in (o.data["to"],):
                    spr, pad = self.square_sprite(o.data["color"], "glow")
                    x, y = self.sq_xy(s_)
                    self.paste(img, with_alpha(spr, a * 0.75), (x - pad, y - pad))
            elif o.kind == "flash":
                p = (t - o.t_on) / (o.t_off - o.t_on)
                spr, pad = self.square_sprite("target", "flash")
                x, y = self.sq_xy(o.data["square"])
                self.paste(img, with_alpha(spr, (1 - p) ** 2), (x - pad, y - pad))
            elif o.kind == "burst":
                p = (t - o.t_on) / (o.t_off - o.t_on)
                env = clamp(p / 0.12) * (1 - ease_io(clamp((p - 0.35) / 0.65)))
                r = int(sq * (1.05 + 0.25 * ease_out(p)))
                spr = self.radial(o.data["color"], r)
                cx, cy = self.sq_c(o.data["square"])
                self.paste(img, with_alpha(spr, env), (cx - r, cy - r))
                r2 = int(sq * 0.62)
                self.paste(img, with_alpha(self.radial(o.data["color"], r2), env * 0.9), (cx - r2, cy - r2))
        # 2. ghosts
        for o in act:
            if o.kind in ("ghost", "ghostfade"):
                a = self.overlay_alpha(o, t)
                if o.kind == "ghostfade":
                    p = (t - o.t_on) / (o.t_off - o.t_on)
                    a = 0.9 * (1 - ease_out(p))
                if mov is not None and o.kind == "ghostfade" and t < mov.t0 + TRAVEL_DELAY:
                    continue
                spr, pad = ghost_sprite(o.data["piece"], sq)
                x, y = self.sq_xy(o.data["square"])
                self.paste(img, with_alpha(spr, a), (x - pad, y - pad))
        # 3. pieces
        skip = set()
        moving = None
        travel_p = 1.0
        if mov is not None and t < mov.t1:
            skip.add(mov.move.to_square)
            if mov.move.to_square != mov.move.from_square:
                skip.add(mov.move.from_square)
            travel_p = clamp((t - mov.t0 - TRAVEL_DELAY) / (mov.t1 - mov.t0 - TRAVEL_DELAY))
            moving = mov
            src = mov.before
        else:
            src = board
        for s_, pc in src.piece_map().items() if moving is not None else board.piece_map().items():
            if s_ in skip:
                continue
            if moving is not None and self._rook_castle(moving, s_):
                continue
            spr, pad = piece_sprite(pc.symbol(), sq)
            x, y = self.sq_xy(s_)
            self.paste(img, spr, (x - pad, y - pad))
        if moving is not None:
            cap = moving.before.piece_at(moving.move.to_square)
            if cap is not None and travel_p < 0.92:     # captured piece stays until the mover arrives
                spr, pad = piece_sprite(cap.symbol(), sq)
                x, y = self.sq_xy(moving.move.to_square)
                self.paste(img, with_alpha(spr, 1 - clamp((travel_p - 0.75) / 0.17)), (x - pad, y - pad))
        # 4. lines (over pieces)
        for o in act:
            if o.kind != "line":
                continue
            a = self.overlay_alpha(o, t)
            if a <= 0:
                continue
            g = 10 if not o.data.get("grow", True) else int(round(10 * ease_out((t - o.t_on) / LINE_GROW)))
            spr, (x, y) = self.line_sprite(o.data["from"], o.data["to"], o.data["color"], max(1, g),
                                           int(round(a * 10)))
            self.paste(img, spr, (x, y))
        # 5. trail + moving piece
        if mov is not None:
            self._trail(img, t, mov)
        if moving is not None:
            pc = moving.before.piece_at(moving.move.from_square)
            if moving.move.promotion and travel_p >= 1:
                pc = chess.Piece(moving.move.promotion, pc.color)
            fx, fy = self._path_point(moving.path, ease_io(travel_p))
            cx, cy = self.fr_xy(fx, fy)
            spr, pad = piece_sprite(pc.symbol(), sq)
            lift = math.sin(math.pi * travel_p) * self.s(6)
            self.paste(img, spr, (cx - sq / 2 - pad, cy - sq / 2 - pad - lift))
            rk = self._rook_castle(moving, None)
            if rk:
                (rf, rt), rpc = rk
                p = ease_io(travel_p)
                x0, y0 = self.sq_c(rf)
                x1, y1 = self.sq_c(rt)
                spr, pad = piece_sprite(rpc.symbol(), sq)
                self.paste(img, spr, (x0 + (x1 - x0) * p - sq / 2 - pad, y0 + (y1 - y0) * p - sq / 2 - pad))
        # 6. rings, burst streaks
        for o in act:
            if o.kind == "ring":
                self._ring(img, t, o)
            elif o.kind == "burst":
                p = (t - o.t_on) / (o.t_off - o.t_on)
                env = clamp(p / 0.1) * (1 - ease_io(clamp((p - 0.3) / 0.7)))
                L = int(sq * (2.6 + 1.6 * ease_out(p)))
                spr = self.streak(o.data["color"], L, max(2, self.s(9)))
                cx, cy = self.sq_c(o.data["square"])
                self.paste(img, with_alpha(spr, env), (cx - L / 2, cy - spr.height / 2))
                self._ring(img, t, o, color=S.ANNO[o.data["color"]][0], r0=0.35, r1=0.95, width=2.5, rings=1)
        # 7. badges
        for o in act:
            if o.kind != "badge":
                continue
            a = self.overlay_alpha(o, t)
            p = clamp((t - o.t_on) / 0.28)
            k = 1.18 * ease_out(p / 0.6) if p < 0.6 else 1.18 - 0.18 * ease_io((p - 0.6) / 0.4)
            spr = self.badge_sprite(o.data["kind"], max(1, int(round(k * 10))))
            x, y = self.sq_xy(o.data["square"])
            cx, cy = x + sq * 0.06, y + sq * 0.02
            self.paste(img, with_alpha(spr, a), (cx - spr.width / 2, cy - spr.height / 2))
        # 8. card brackets
        bp = self.bracket_p(t)
        if bp > 0:
            self._brackets(img, bp)
        return img

    def _rook_castle(self, mov, square):
        """For castling: ((rook_from, rook_to), rook_piece) - or, with a square, whether it is that rook's origin."""
        b = mov.before
        if not b.is_castling(mov.move):
            return None if square is None else False
        k = mov.move
        rank = chess.square_rank(k.from_square)
        if b.is_kingside_castling(k):
            rf, rt = chess.square(7, rank), chess.square(5, rank)
        else:
            rf, rt = chess.square(0, rank), chess.square(3, rank)
        if square is not None:
            return square == rf
        return (rf, rt), b.piece_at(rf)

    @staticmethod
    def _path_point(path, p):
        segs = [(path[i], path[i + 1]) for i in range(len(path) - 1)]
        lens = [math.dist(a, b) for a, b in segs]
        tot = sum(lens) or 1.0
        d = p * tot
        for (a, b), L in zip(segs, lens):
            if d <= L or (a, b) == segs[-1]:
                u = d / L if L else 1.0
                return a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u
            d -= L
        return path[-1]

    def _trail(self, img, t, mov):
        if not mov.trail:
            return
        sq = self.sq
        grow = ease_out((t - mov.t0) / PATH_GROW)
        fade = 1.0 if t < mov.t1 else 1 - clamp((t - mov.t1) / TRAIL_FADE)
        if fade <= 0:
            return
        travel = ease_io(clamp((t - mov.t0 - TRAVEL_DELAY) / (mov.t1 - mov.t0 - TRAVEL_DELAY)))
        pts = [self.fr_xy(*p) for p in mov.path]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        pad = sq
        bx0, by0 = int(min(xs)) - pad, int(min(ys)) - pad
        bw, bh = int(max(xs) - min(xs)) + 2 * pad, int(max(ys) - min(ys)) + 2 * pad
        ss = 2

        def partial(u):
            """polyline from the start to fraction u (local supersampled coords)."""
            out = [((pts[0][0] - bx0) * ss, (pts[0][1] - by0) * ss)]
            segs = list(zip(pts[:-1], pts[1:]))
            lens = [math.dist(a, b) for a, b in segs]
            d = u * sum(lens)
            for (a, b), L in zip(segs, lens):
                if d >= L:
                    out.append(((b[0] - bx0) * ss, (b[1] - by0) * ss))
                    d -= L
                else:
                    v = d / L if L else 0
                    out.append(((a[0] + (b[0] - a[0]) * v - bx0) * ss, (a[1] + (b[1] - a[1]) * v - by0) * ss))
                    break
            return out

        if mov.capture:
            # white-gold light streak from the origin to the travelling piece, tail fading
            core, glow = S.STREAK
            m = Image.new("L", (bw * ss, bh * ss), 0)
            line = partial(max(travel, 0.02))
            ImageDraw.Draw(m).line(line, fill=255, width=int(sq * 0.62 * ss), joint="curve")
            m = m.resize((bw, bh), Image.BILINEAR).filter(ImageFilter.GaussianBlur(self.s(7)))
            # tail fade: alpha grows towards the piece
            x0, y0 = pts[0][0] - bx0, pts[0][1] - by0
            yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
            dist = np.sqrt((xx - x0) ** 2 + (yy - y0) ** 2)
            tot = max(1.0, travel * sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:])))
            ramp = np.clip(0.25 + 0.75 * dist / tot, 0, 1)
            a = (np.asarray(m, np.float32) * ramp * fade * 0.9).astype(np.uint8)
            lay = Image.new("RGBA", (bw, bh), core + (0,))
            lay.putalpha(Image.fromarray(a))
            g = Image.new("RGBA", (bw, bh), glow + (0,))
            g.putalpha(Image.fromarray(a).filter(ImageFilter.GaussianBlur(self.s(10))))
            self.paste(img, Image.alpha_composite(g, lay), (bx0, by0))
            return
        core, glow = S.TRAIL
        line = partial(grow)
        if len(line) < 2:
            return
        # two parallel rails offset perpendicular to each segment
        m = Image.new("L", (bw * ss, bh * ss), 0)
        d = ImageDraw.Draw(m)
        off = sq * 0.085 * ss
        w = max(2, int(self.s(3.2) * ss))
        for sgn in (-1, 1):
            for (ax, ay), (bx_, by_) in zip(line[:-1], line[1:]):
                L = math.hypot(bx_ - ax, by_ - ay) or 1
                nx, ny = -(by_ - ay) / L * off * sgn, (bx_ - ax) / L * off * sgn
                d.line((ax + nx, ay + ny, bx_ + nx, by_ + ny), fill=255, width=w)
        # rounded corners / caps
        for (x, y) in line:
            r = off + w / 2
            d.ellipse((x - r, y - r, x + r, y + r), outline=255, width=w)
        m = m.resize((bw, bh), Image.LANCZOS)
        glow_m = m.filter(ImageFilter.GaussianBlur(self.s(6)))
        a = fade * 0.95
        g = Image.new("RGBA", (bw, bh), glow + (0,))
        g.putalpha(glow_m.point(lambda v: int(min(255, v * 1.6) * a)))
        c = Image.new("RGBA", (bw, bh), core + (0,))
        c.putalpha(m.point(lambda v: int(v * a)))
        self.paste(img, Image.alpha_composite(g, c), (bx0, by0))

    def _ring(self, img, t, o, color=(236, 240, 246), r0=0.42, r1=1.25, width=3.0, rings=2):
        p = clamp((t - o.t_on) / (o.t_off - o.t_on))
        sq = self.sq
        n = int(sq * 3)
        ss = 2
        m = Image.new("L", (n * ss, n * ss), 0)
        d = ImageDraw.Draw(m)
        for k in range(rings):
            pk = clamp(p * 1.15 - 0.15 * k)
            if pk <= 0:
                continue
            r = sq * (r0 + (r1 - r0) * ease_out(pk)) * ss
            a = int(255 * (1 - pk) ** 1.3)
            c = n * ss / 2
            d.ellipse((c - r, c - r, c + r, c + r), outline=a, width=max(2, int(self.s(width) * ss)))
        m = m.resize((n, n), Image.LANCZOS)
        g = Image.new("RGBA", (n, n), color + (0,))
        g.putalpha(m.filter(ImageFilter.GaussianBlur(self.s(4))))
        c_ = Image.new("RGBA", (n, n), color + (0,))
        c_.putalpha(m)
        cx, cy = self.sq_c(o.data["square"])
        self.paste(img, Image.alpha_composite(g, c_), (cx - n / 2, cy - n / 2))

    def _brackets(self, img, p):
        x0, y0, x1, y1 = self.s(24), self.s(362), self.s(1054), self.s(1372)
        off = (1 - p) * self.s(36)
        L = self.s(58)
        w = max(2, self.s(3))
        col = (205, 215, 230, int(235 * p))
        lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        oy = self.reg_board[1]
        for (cx, cy, sx, sy) in ((x0 - off, y0 - off, 1, 1), (x1 + off, y0 - off, -1, 1),
                                 (x0 - off, y1 + off, 1, -1), (x1 + off, y1 + off, -1, -1)):
            cy -= oy
            d.line((cx, cy, cx + sx * L, cy), fill=col, width=w)
            d.line((cx, cy, cx, cy + sy * L), fill=col, width=w)
        img.alpha_composite(lay)

    # ------------------------------------------------------------ header region
    def title_at(self, t):
        cur, prev, t_change = self.tl.titles[0][1].replace("'", "\u2019"), None, -9.0
        for tc, txt in self.tl.titles:
            txt = txt.replace("'", "\u2019")
            if tc <= t and txt != cur:
                prev, cur, t_change = cur, txt, tc
            elif tc <= t:
                cur = txt
        return cur, prev, t_change

    def card_at(self, t):
        for c in self.tl.cards:
            if c.t_on <= t < c.t_off:
                return c
        return None

    def dial_state(self, t):
        """(visibility 0..1, hand angle) for the card / countdown timer dial."""
        vis, ang = 0.0, 0.0
        for c in self.tl.cards:
            if c.t_on <= t < c.t_off + 0.25:
                vis = max(vis, min(ease_out((t - c.t_on) / 0.3), clamp(1 - (t - c.t_off) / 0.25)))
                ang = (t - c.t_on) / max(0.5, c.t_off - c.t_on) * 360
        for b in self.tl.beats:
            for (t0, n) in b.countdowns:
                if t0 - 0.1 <= t < t0 + n + 0.25:
                    vis = max(vis, min(ease_out((t - t0 + 0.1) / 0.3), clamp(1 - (t - t0 - n) / 0.25)))
                    ang = clamp((t - t0) / n) * 360
        return vis, ang

    def draw_header(self, t):
        cur, prev, tc = self.title_at(t)
        p = clamp((t - tc) / 0.45)
        vis, ang = self.dial_state(t)
        sig = (cur, prev if p < 1 else None, round(p * 30), round(vis * 20), round(ang / 6) if vis > 0 else 0)
        if self.cache.get("hsig") == sig:
            return self.cache["himg"]
        img = self.base_head.copy()
        d = ImageDraw.Draw(img)
        tx, ty = self.s(S.TITLE_POS[0]), self.s(S.TITLE_POS[1])

        def title_font(text):
            size = S.TITLE_SIZE
            while size > 50 and font("serif", self.s(size), "Bold").getlength(text) > self.s(S.TITLE_MAXW):
                size -= 2
            return font("serif", self.s(size), "Bold")
        if prev is not None and p < 1:
            a = 1 - ease_io(p * 1.6)
            if a > 0:
                lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
                ImageDraw.Draw(lay).text((tx, ty - self.s(10) * (1 - a)), prev, font=title_font(prev),
                                         fill=S.TITLE_C + (int(255 * a),), anchor="ls")
                img.alpha_composite(lay)
        a = ease_io(clamp((p - 0.25) / 0.75)) if prev is not None else 1.0
        if a > 0:
            lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            ImageDraw.Draw(lay).text((tx, ty + self.s(10) * (1 - a)), cur, font=title_font(cur),
                                     fill=S.TITLE_C + (int(255 * a),), anchor="ls")
            img.alpha_composite(lay)
        # divider (shorter while the dial is shown)
        x0, y, x1, th = S.DIVIDER
        x1v = x1 - (x1 - 790) * vis
        d.rectangle((self.s(x0), self.s(y), self.s(x1v), self.s(y) + max(1, self.s(th)) - 1), fill=S.DIVIDER_C + (255,))
        # logo (right-aligned): monogram | wordmark
        la = 1 - vis
        if la > 0.01:
            lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            dl = ImageDraw.Draw(lay)
            fw = font("serif", self.s(S.LOGO_WORD_SIZE), "Medium")
            word = S.BRAND
            ww = tracked_width(fw, word, S.LOGO_WORD_TRACK * self.k)
            rx, base = self.s(S.LOGO_WORD[0]), self.s(S.LOGO_WORD[1])
            draw_tracked(dl, (rx - ww, base), word, fw, S.LOGO_C + (235,), S.LOGO_WORD_TRACK * self.k)
            bar_x = rx - ww - self.s(13)
            _, by0, by1 = S.LOGO_BAR
            dl.line((bar_x, self.s(by0), bar_x, self.s(by1)), fill=S.LOGO_BAR_C + (255,), width=max(1, self.s(1.5)))
            ms = self.s(S.LOGO_MARK[2])
            mono = monogram(ms)
            lay.alpha_composite(mono, (int(bar_x - self.s(12) - ms), self.s(S.LOGO_MARK[1])))
            img.alpha_composite(with_alpha(lay, la))
        if vis > 0.01:
            self._dial(img, vis, ang)
        self.cache["hsig"], self.cache["himg"] = sig, img
        return img

    def _dial(self, img, vis, ang):
        cx, cy, r = self.s(892), self.s(262), self.s(58)
        ss = 3
        n = (r + self.s(8)) * 2
        lay = Image.new("RGBA", (n * ss, n * ss), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        c = n * ss / 2
        col = (214, 222, 234, int(230 * vis))
        w = max(2, int(self.s(3) * ss))
        R = r * ss
        for k in range(24):          # dashed ring
            a0 = k * 15
            d.arc((c - R, c - R, c + R, c + R), a0, a0 + 9, fill=col, width=w)
        a = math.radians(ang - 90)
        d.line((c, c, c + math.cos(a) * R * 0.62, c + math.sin(a) * R * 0.62), fill=col, width=w)
        d.ellipse((c - w, c - w, c + w, c + w), fill=col)
        lay = lay.resize((n, n), Image.LANCZOS)
        img.alpha_composite(lay, (cx - n // 2, cy - n // 2))

    # ------------------------------------------------------------ caption region
    def beat_at(self, t):
        bs = self.tl.beats
        for b in bs:
            if b.t0 <= t < b.t1:
                return b
        return bs[-1] if t >= bs[-1].t1 else bs[0]

    def draw_caption(self, t):
        tl = self.tl
        ec = tl.end_card
        card = self.card_at(t)
        b = self.beat_at(t)
        rew = self._rewind_icon(t)
        if ec and t >= ec[0]:
            p = t - ec[0]
            sig = ("end", round(min(p, 3.0) * 30))
        elif card is not None:
            p = t - card.t_on
            sig = ("card", id(card), round(min(p, 2.5) * 30), round(rew * 20))
        else:
            eb = self.eff[b.index]
            if eb is None:
                sig = ("none", round(rew * 20))
            else:
                start = eb.t0 if eb.index == b.index else eb.t0
                p = t - start
                dimp = clamp((t - (b.t1 - 0.5)) / 0.35) if b.dim else 0.0
                sig = ("cap", eb.index, round(min(p, 0.6) * 30), round(dimp * 10), round(rew * 20))
        if self.cache.get("csig") == sig:
            return self.cache["cimg"]
        img = self.base_cap.copy()
        if sig[0] == "end":
            self._end_card(img, t - ec[0])
        elif sig[0] == "card":
            self._card(img, card, t - card.t_on)
        elif sig[0] == "cap":
            self._caption(img, eb, t - eb.t0, sig[3] / 10)
        if rew > 0 and sig[0] != "end":
            self._draw_rewind(img, rew)
        self.cache["csig"], self.cache["cimg"] = sig, img
        return img

    def _rewind_icon(self, t):
        for e in self.tl.events:
            if e.kind == "set" and e.style == "rewind" and e.t0 - 0.05 <= t < e.t0 + 1.0:
                p = (t - e.t0) / 1.0
                return clamp(p / 0.12) * (1 - clamp((p - 0.6) / 0.4))
        return 0.0

    def _draw_rewind(self, img, a):
        cx, cy = self.s(905), self.s(1408) - self.reg_cap[1]
        h = self.s(50)
        w = self.s(40)
        lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        col = (230, 236, 244, int(240 * a))
        for k in (0, 1):
            x = cx - k * w * 0.95
            d.polygon([(x, cy - h / 2), (x, cy + h / 2), (x - w, cy)], fill=col)
        img.alpha_composite(lay.filter(ImageFilter.GaussianBlur(0.6)))

    def _caption(self, img, b, p, dimp):
        oy = self.reg_cap[1]
        enter = ease_out(p / 0.42)
        a = 0.55 + 0.45 * enter
        col = mix(S.CAPTION_DIM, S.CAPTION_C, enter * (1 - dimp * 0.8))
        gold = mix(S.CAPTION_DIM, S.GOLD, enter * (1 - dimp * 0.8))
        dy = self.s(16) * (1 - enter)
        lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        if b.tag:
            ft = font("sans", self.s(S.TAG_SIZE), "SemiBold")
            d.text((self.s(S.TAG_POS[0]), self.s(S.TAG_POS[1]) - oy + dy), b.tag, font=ft,
                   fill=mix(S.CAPTION_DIM, S.TAG_C, enter) + (int(255 * a),), anchor="ls")
            base = S.CAP_BASE_TAG
        else:
            base = S.CAP_BASE_NOTAG
        size, lines = cap_layout(b.caption.replace("'", "\u2019"), tuple(h.replace("'", "\u2019") for h in b.highlight))
        if size is None:
            return
        f = font("serif", self.s(size), "Bold")
        sp = f.getlength(" ")
        y = self.s(base) - oy + dy
        for ln in lines:
            x = self.s(S.CAP_X)
            for word, g in ln:
                d.text((x, y), word, font=f, fill=(gold if g else col) + (int(255 * a),), anchor="ls")
                x += f.getlength(word) + sp
            y += self.s(S.CAP_LINE * size / S.CAP_SIZE)
        img.alpha_composite(lay)

    def _card(self, img, c, p):
        oy = self.reg_cap[1]
        lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        x = self.s(44)
        if c.tag:
            a = ease_out(p / 0.3)
            ft = font("sans", self.s(S.CARD_TAG_SIZE), "Bold")
            q = self.s(9)
            ty = self.s(1404) - oy
            d.rectangle((x, ty - q - self.s(1), x + q, ty - self.s(1)), fill=S.TAG_C + (int(255 * a),))
            draw_tracked(d, (x + q + self.s(10), ty), c.tag.upper(), ft, S.TAG_C + (int(255 * a),), 3.2 * self.k)
        size, lines = cap_layout(c.text.replace("'", "\u2019"), (), "sans")
        if size is None:
            return
        f = font("sans", self.s(size), "SemiBold")
        sp = f.getlength(" ")
        y = self.s(1466) - oy
        n = 0
        for ln in lines:
            xx = x
            for word, _ in ln:
                wa = clamp((p - 0.15 - n * 0.13) / 0.14)
                if wa > 0:
                    d.text((xx, y), word, font=f, fill=(244, 246, 250, int(255 * wa)), anchor="ls")
                xx += f.getlength(word) + sp
                n += 1
            y += self.s(size * 1.22)
        img.alpha_composite(lay)

    def _end_card(self, img, p):
        oy = self.reg_cap[1]
        lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        enter = ease_out(p / 0.6)
        f = font("serif", self.s(S.END_NAME_SIZE), "Bold")
        y = self.s(1478) - oy + self.s(14) * (1 - enter)
        d.text((self.s(S.CAP_X), y), S.CHANNEL, font=f, fill=mix(S.CAPTION_DIM, S.CAPTION_C, enter) +
               (int(255 * (0.4 + 0.6 * enter)),), anchor="ls")
        nx = self.s(S.CAP_X) + f.getlength(S.CHANNEL)
        cy = y - self.s(20)
        hx = nx + self.s(120)
        bx = hx + self.s(140)
        icon_a = ease_out((p - 0.25) / 0.4)
        # heart: outline -> pink fill with a pop at 1.15 s
        hp = clamp((p - 1.15) / 0.35)
        hk = 1.0 + 0.28 * math.sin(math.pi * hp) if 0 < hp < 1 else 1.0
        self._heart(lay, hx, cy, self.s(38) * hk, filled=p >= 1.15, a=icon_a)
        # bell: grey outline -> gold, swings and rings at 1.75 s
        bp = p - 1.75
        swing = 16 * math.exp(-max(0, bp) * 3.2) * math.sin(max(0, bp) * 22) if bp > 0 else 0
        self._bell(lay, bx, cy, self.s(36), gold=bp >= 0, angle=swing, a=icon_a)
        if 0 < bp < 1.2:
            ra = (1 - clamp(bp / 1.2)) * icon_a
            for sgn in (-1, 1):
                r = self.s(54)
                box = (bx - r, cy - r, bx + r, cy + r)
                start = -35 if sgn > 0 else 145
                d.arc(box, start, start + 70, fill=S.BELL + (int(230 * ra),), width=max(2, self.s(4)))
        img.alpha_composite(lay)

    def _heart(self, lay, cx, cy, r, filled, a):
        ss = 4
        n = int(r * 2.6)
        m = Image.new("L", (n * ss, n * ss), 0)
        d = ImageDraw.Draw(m)
        pts = []
        for k in range(120):
            th = 2 * math.pi * k / 120
            x = 16 * math.sin(th) ** 3
            y = -(13 * math.cos(th) - 5 * math.cos(2 * th) - 2 * math.cos(3 * th) - math.cos(4 * th))
            pts.append(((n / 2 + x * r / 16) * ss, (n / 2 + y * r / 16) * ss))
        if filled:
            d.polygon(pts, fill=255)
            col = S.HEART
        else:
            d.line(pts + [pts[0]], fill=255, width=int(self.s(3.5) * ss), joint="curve")
            col = (210, 214, 222)
        m = m.resize((n, n), Image.LANCZOS).point(lambda v: int(v * a))
        self._icon(lay, m, col, cx, cy, glow=filled)

    def _bell(self, lay, cx, cy, r, gold, angle, a):
        ss = 4
        n = int(r * 2.8)
        m = Image.new("L", (n * ss, n * ss), 0)
        d = ImageDraw.Draw(m)
        c = n * ss / 2
        R = r * ss
        body = [(c - R * 0.78, c + R * 0.55), (c - R * 0.62, c + R * 0.28), (c - R * 0.6, c - R * 0.25),
                (c - R * 0.4, c - R * 0.68), (c, c - R * 0.82), (c + R * 0.4, c - R * 0.68), (c + R * 0.6, c - R * 0.25),
                (c + R * 0.62, c + R * 0.28), (c + R * 0.78, c + R * 0.55)]
        if gold:
            d.polygon(body, fill=255)
        else:
            d.line(body + [body[0]], fill=255, width=int(self.s(3.5) * ss), joint="curve")
        d.ellipse((c - R * 0.17, c + R * 0.6, c + R * 0.17, c + R * 0.92), fill=255)
        d.ellipse((c - R * 0.1, c - R * 1.0, c + R * 0.1, c - R * 0.8), fill=255)
        m = m.rotate(angle, resample=Image.BICUBIC, center=(c, c - R * 0.9))
        m = m.resize((n, n), Image.LANCZOS).point(lambda v: int(v * a))
        self._icon(lay, m, S.BELL if gold else (210, 214, 222), cx, cy, glow=gold)

    def _icon(self, lay, m, col, cx, cy, glow):
        n = m.width
        pad = self.s(16)
        big = Image.new("L", (n + 2 * pad, n + 2 * pad), 0)
        big.paste(m, (pad, pad))
        out = Image.new("RGBA", big.size, (0, 0, 0, 0))
        if glow:
            g = Image.new("RGBA", big.size, col + (0,))
            g.putalpha(big.filter(ImageFilter.GaussianBlur(self.s(9))).point(lambda v: int(v * 0.55)))
            out = Image.alpha_composite(out, g)
        # vertical shading: lighter top, darker bottom (soft 3D look)
        hh = big.height
        shade = np.linspace(1.12, 0.82, hh)[:, None, None]
        body = np.clip(np.array(col, np.float32)[None, None] * shade, 0, 255).repeat(big.width, 1)
        b = Image.fromarray(np.concatenate([body, np.asarray(big, np.float32)[..., None]], 2).astype(np.uint8), "RGBA")
        out = Image.alpha_composite(out, b)
        lay.alpha_composite(out, (int(cx - out.width / 2), int(cy - out.height / 2)))

    # ------------------------------------------------------------ frame
    def frame(self, t) -> Image.Image:
        if "frame" not in self.cache:
            self.cache["frame"] = self.base.copy()
            self.cache["parts"] = {}
        fr = self.cache["frame"]
        parts = self.cache["parts"]
        for key, reg, fn in (("h", self.reg_head, self.draw_header), ("b", self.reg_board, self.draw_board),
                             ("c", self.reg_cap, self.draw_caption)):
            im = fn(t)
            if parts.get(key) is not im:
                fr.paste(im.convert("RGB"), reg[:2])
                parts[key] = im
        return fr


# ---------------------------------------------------------------- video
def _segment_worker(args):
    tl, scale, fps, k0, k1, path, crf, preset, threads = args
    r = Renderer(tl, scale, fps)
    W, H = r.W, r.H
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-threads", str(threads), "-x264-params", "log-level=error", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    last = None
    lastb = None
    for k in range(k0, k1):
        im = r.frame(k / fps)
        sig = (r.cache.get("hsig"), r.cache.get("bsig"), r.cache.get("csig"))
        if sig != last:
            lastb = im.tobytes()
            last = sig
        p.stdin.write(lastb)
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg segment encode failed")
    return k1 - k0


def render_video(tl: Timeline, out: Path, audio_wav: Path, scale: float = 1.0, fps: int = 30,
                 workers: int = 0, crf: int = 20, preset: str = "medium", threads: int = 1) -> dict:
    import multiprocessing as mp
    t0 = time.time()
    n = int(math.ceil(tl.duration * fps - 1e-6))
    workers = workers or max(1, min(4, os.cpu_count() or 1))
    workdir = Path(tempfile.mkdtemp(prefix=f"r3_{tl.script['id']}_", dir=str(out.parent.parent / "build" / "work")
                                    if (out.parent.parent / "build").exists() else None))
    bounds = [round(n * i / workers) for i in range(workers + 1)]
    jobs = [(tl, scale, fps, bounds[i], bounds[i + 1], workdir / f"seg{i:02d}.mp4", crf, preset, threads)
            for i in range(workers) if bounds[i + 1] > bounds[i]]
    ctx = mp.get_context("fork")
    with ctx.Pool(len(jobs)) as pool:
        pool.map(_segment_worker, jobs)
    lst = workdir / "list.txt"
    lst.write_text("".join(f"file '{j[5]}'\n" for j in jobs))
    tmp = out.parent / f".{out.stem}.{os.getpid()}.partial.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-i", str(audio_wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                    "-b:a", "160k", "-t", f"{n / fps:.3f}", "-movflags", "+faststart", str(tmp)], check=True)
    os.replace(tmp, out)
    for f in workdir.iterdir():
        f.unlink()
    workdir.rmdir()
    wall = time.time() - t0
    return {"wall": wall, "frames": n, "fps": n / wall}


def render_stills(tl: Timeline, times, outdir: Path, scale: float = 1.0, fps: int = 30) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    r = Renderer(tl, scale, fps)
    paths = []
    for t in times:
        p = outdir / f"{tl.script['id']}_{t:06.2f}.png"
        r.frame(t).save(p)
        paths.append(p)
    return paths
