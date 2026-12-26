"""Frame renderer: samples a Timeline at each frame time and pipes RGB frames to ffmpeg."""
from __future__ import annotations

import math
import os
import random
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import chess
import numpy as np
from PIL import Image, ImageDraw

from . import assets, audio
from .assets import FONT_BOLD, FONT_EXTRABOLD, FONT_SEMIBOLD, font
from .captions import fit_caption
from .layout import (ARROW, BADGES, BG_CENTER, BG_EDGE, BUBBLE, COUNTDOWN, DARK, FRAME,
                     FRAME_INNER, HIGHLIGHT, LASTMOVE, LIGHT, TEXT, TILE_BG, Layout)
from .script import BADGE_POP, FADE_IN, FADE_OUT, MOVE_DUR, Timeline

SS = 4  # supersampling factor for vector shapes


def ease_in_out(p: float) -> float:
    p = min(1.0, max(0.0, p))
    return 4 * p * p * p if p < 0.5 else 1 - (-2 * p + 2) ** 3 / 2


def ease_out(p: float) -> float:
    p = min(1.0, max(0.0, p))
    return 1 - (1 - p) ** 3


def pop_scale(p: float) -> float:
    """0 -> overshoot 1.18 -> settle 1.0"""
    p = min(1.0, max(0.0, p))
    if p < 0.6:
        return 1.18 * ease_out(p / 0.6)
    return 1.18 - 0.18 * ease_in_out((p - 0.6) / 0.4)


def is_light(sq: int) -> bool:
    return (chess.square_file(sq) + chess.square_rank(sq)) % 2 == 1


class Renderer:
    def __init__(self, tl: Timeline, scale: float = 1.0, fps: int = 30):
        self.tl = tl
        self.L = Layout(scale)
        self.fps = fps
        self.W, self.H = self.L.size
        L = self.L
        self.sq = L.sq
        self.margin = L.s(34)
        self.region = (L.board_x - self.margin, L.board_y - self.margin,
                       L.board_x + 8 * L.sq + self.margin, L.board_y + 8 * L.sq + self.margin)
        self.background = self._make_background()
        rx0, ry0, rx1, ry1 = self.region
        self.board_base = self.background.crop(self.region)
        bx, by, bw, bh = L.bubble
        tipx, _, _ = L.tail
        self.bub_region = (tipx - L.s(2), by - L.s(4), bx + bw + L.s(4), by + bh + L.s(4))
        self.bubble_base = self._make_bubble_base()
        self.labels = self._make_labels()
        self._board_cache = (None, None)
        self._bubble_cache = (None, None)
        self.frame = self.background.copy()
        self.mouth = None
        self.blinks = set()

    # ------------------------------------------------------------ statics
    def _make_background(self) -> Image.Image:
        L = self.L
        W, H = self.W, self.H
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        cx, cy = W / 2, L.board_y + 4 * L.sq
        r = np.sqrt(((xx - cx) / (W * 0.85)) ** 2 + ((yy - cy) / (H * 0.50)) ** 2)
        k = np.clip(1 - r, 0, 1) ** 1.6
        c0, c1 = np.array(BG_EDGE, np.float32), np.array(BG_CENTER, np.float32)
        img = c0 + (c1 - c0) * k[..., None]
        rng = np.random.default_rng(3)
        img += rng.uniform(-0.6, 0.6, img.shape[:2])[..., None]   # dither against banding
        bg = Image.fromarray(np.clip(img + 0.5, 0, 255).astype(np.uint8), "RGB")

        # board frame with a soft shadow
        fw = L.frame_w
        x0, y0 = L.board_x - fw, L.board_y - fw
        x1, y1 = L.board_x + 8 * L.sq + fw, L.board_y + 8 * L.sq + fw
        sh = Image.new("L", (W, H), 0)
        ImageDraw.Draw(sh).rounded_rectangle((x0 - L.s(3), y0 - L.s(1), x1 + L.s(3), y1 + L.s(6)),
                                             radius=L.frame_r + L.s(4), fill=110)
        from PIL import ImageFilter
        sh = sh.filter(ImageFilter.GaussianBlur(L.s(7)))
        bg.paste(Image.new("RGB", (W, H), (4, 5, 7)), (0, 0), sh)
        self._shape(bg, (x0, y0, x1, y1), L.frame_r, FRAME)
        d = ImageDraw.Draw(bg)
        # a hairline of slightly lighter wood inside the frame
        d.rectangle((L.board_x - 1, L.board_y - 1, L.board_x + 8 * L.sq, L.board_y + 8 * L.sq),
                    outline=FRAME_INNER)
        for f in range(8):
            for rk in range(8):
                x, y = L.board_x + f * L.sq, L.board_y + (7 - rk) * L.sq
                light = (f + rk) % 2 == 1
                d.rectangle((x, y, x + L.sq - 1, y + L.sq - 1), fill=LIGHT if light else DARK)
        # labels are drawn later (above highlights) -> also draw them here for the base
        # avatar tile background + bubble drawn per frame
        return bg

    def _shape(self, img, box, r, color, ss=SS):
        """Anti-aliased rounded rectangle."""
        x0, y0, x1, y1 = [int(v) for v in box]
        w, h = x1 - x0, y1 - y0
        m = assets.rounded_mask(w, h, r, ss)
        img.paste(Image.new("RGB", (w, h), color), (x0, y0), m)

    def _make_labels(self) -> dict:
        """RGBA label images keyed by square (only edge squares carry labels)."""
        L = self.L
        f = font(FONT_SEMIBOLD, max(8, L.s(17)))
        out = {}
        flipped = self.tl.flipped
        for sq in chess.SQUARES:
            file, rank = chess.square_file(sq), chess.square_rank(sq)
            vf, vr = (7 - file, 7 - rank) if flipped else (file, rank)
            texts = []
            col = DARK if is_light(sq) else LIGHT
            if vf == 0:
                texts.append(("rank", str(rank + 1)))
            if vr == 0:
                texts.append(("file", "abcdefgh"[file]))
            if not texts:
                continue
            im = Image.new("RGBA", (L.sq, L.sq), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            for kind, t in texts:
                if kind == "rank":
                    d.text((L.s(6), L.s(3)), t, font=f, fill=col)
                else:
                    bb = d.textbbox((0, 0), t, font=f)
                    d.text((L.sq - L.s(6) - bb[2], L.sq - L.s(4) - bb[3]), t, font=f, fill=col)
            out[sq] = im
        # bake labels into the board base
        for sq, im in out.items():
            x, y = self.sq_px(sq)
            self.board_base.paste(im, (x, y), im)
        return out

    def _make_bubble_base(self) -> Image.Image:
        L = self.L
        rx0, ry0, rx1, ry1 = self.bub_region
        base = self.background.crop(self.bub_region).copy()
        bx, by, bw, bh = L.bubble
        self._shape(base, (bx - rx0, by - ry0, bx - rx0 + bw, by - ry0 + bh), L.bubble_r, BUBBLE)
        # tail: small triangle pointing left at the avatar (anti-aliased)
        tipx, cy, hh = L.tail
        m = Image.new("L", ((rx1 - rx0) * SS, (ry1 - ry0) * SS), 0)
        dm = ImageDraw.Draw(m)
        dm.polygon([((tipx - rx0) * SS, (cy - ry0) * SS), ((bx - rx0 + L.s(4)) * SS, (cy - hh - ry0) * SS),
                    ((bx - rx0 + L.s(4)) * SS, (cy + hh - ry0) * SS)], fill=255)
        m = m.resize((rx1 - rx0, ry1 - ry0), Image.LANCZOS)
        base.paste(Image.new("RGB", base.size, BUBBLE), (0, 0), m)
        return base

    # ------------------------------------------------------------ geometry
    def sq_px(self, sq: int) -> tuple[int, int]:
        """Top-left of square inside the board region image."""
        x, y = self.L.square_xy(chess.square_file(sq), chess.square_rank(sq), self.tl.flipped)
        return x - self.region[0], y - self.region[1]

    def sq_center(self, sq: int) -> tuple[float, float]:
        x, y = self.sq_px(sq)
        return x + self.sq / 2, y + self.sq / 2

    # ------------------------------------------------------------ overlays
    @staticmethod
    def overlay_alpha(o, t: float) -> float:
        fo = getattr(o, "fade_out", FADE_OUT)
        if t < o.t_on or t >= o.t_off + fo:
            return 0.0
        if o.kind == "lastmove":
            return 1.0 if t < o.t_off else 0.0
        a = min(1.0, (t - o.t_on) / FADE_IN)
        if t >= o.t_off:
            a *= 1 - (t - o.t_off) / fo
        return max(0.0, a)

    @lru_cache(maxsize=256)
    def arrow_image(self, frm: int, to: int, color: str) -> tuple[Image.Image, tuple[int, int]]:
        sq = self.sq
        x0, y0 = self.sq_center(frm)
        x1, y1 = self.sq_center(to)
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        ux, uy = dx / dist, dy / dist
        px_, py_ = -uy, ux
        shaft = sq * 0.19
        head_w = sq * 0.60
        head_l = sq * 0.42
        tip_back = sq * 0.12
        tx, ty = x1 - ux * tip_back, y1 - uy * tip_back
        bx, by = tx - ux * head_l, ty - uy * head_l
        pad = sq
        minx, miny = min(x0, tx) - pad, min(y0, ty) - pad
        maxx, maxy = max(x0, tx) + pad, max(y0, ty) + pad
        W, H = int(maxx - minx), int(maxy - miny)
        m = Image.new("L", (W * SS, H * SS), 0)
        d = ImageDraw.Draw(m)

        def P(x, y):
            return ((x - minx) * SS, (y - miny) * SS)
        hs = shaft / 2
        # shaft (slightly overlapping the head to avoid a seam) + round start cap
        ex, ey = bx + ux * 2, by + uy * 2
        d.polygon([P(x0 + px_ * hs, y0 + py_ * hs), P(ex + px_ * hs, ey + py_ * hs),
                   P(ex - px_ * hs, ey - py_ * hs), P(x0 - px_ * hs, y0 - py_ * hs)], fill=255)
        cx, cy = P(x0, y0)
        d.ellipse((cx - hs * SS, cy - hs * SS, cx + hs * SS, cy + hs * SS), fill=255)
        d.polygon([P(tx, ty), P(bx + px_ * head_w / 2, by + py_ * head_w / 2),
                   P(bx - px_ * head_w / 2, by - py_ * head_w / 2)], fill=255)
        m = m.resize((W, H), Image.LANCZOS)
        rgb, alpha = ARROW[color]
        im = Image.new("RGBA", (W, H), rgb + (0,))
        im.putalpha(m.point(lambda v: int(v * alpha)))
        return im, (int(minx), int(miny))

    @lru_cache(maxsize=512)
    def badge_image(self, kind: str, scale_q: int) -> Image.Image:
        scale = scale_q / 100
        col, glyph = BADGES[kind]
        R = self.sq * 0.255 * scale
        size = int(math.ceil(R * 2 + 8))
        if size < 4:
            return Image.new("RGBA", (4, 4), (0, 0, 0, 0))
        big = Image.new("RGBA", (size * SS, size * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(big)
        c = size * SS / 2
        rr = R * SS
        ring = min(max(2.0, self.sq * 0.042 * scale) * SS, rr * 0.35)
        if rr < 2 * SS:
            return Image.new("RGBA", (size, size), (0, 0, 0, 0))
        d.ellipse((c - rr - SS * 1.2, c - rr - SS * 1.2 + SS, c + rr + SS * 1.2, c + rr + SS * 1.2 + SS),
                  fill=(0, 0, 0, 55))                      # faint drop shadow
        d.ellipse((c - rr, c - rr, c + rr, c + rr), fill=(255, 255, 255, 255))
        d.ellipse((c - rr + ring, c - rr + ring, c + rr - ring, c + rr - ring), fill=col + (255,))
        fs = int(R * (1.15 if len(glyph) == 1 else 0.95) * SS)
        if glyph == "✓":
            # draw a check mark as a polyline (Poppins has no ✓ glyph)
            w = rr * 0.16
            pts = [(c - rr * 0.42, c + rr * 0.02), (c - rr * 0.12, c + rr * 0.32), (c + rr * 0.45, c - rr * 0.30)]
            d.line(pts, fill=(255, 255, 255, 255), width=int(w), joint="curve")
            for p in (pts[0], pts[2]):
                d.ellipse((p[0] - w / 2, p[1] - w / 2, p[0] + w / 2, p[1] + w / 2), fill=(255, 255, 255, 255))
        else:
            f = font(FONT_EXTRABOLD, max(6, fs))
            bb = d.textbbox((0, 0), glyph, font=f, anchor="mm")
            d.text((c, c + SS * 0.5 * scale), glyph, font=f, fill=(255, 255, 255, 255), anchor="mm")
        return big.resize((size, size), Image.LANCZOS)

    @lru_cache(maxsize=64)
    def solid(self, color: tuple, alpha_q: int) -> tuple[Image.Image, Image.Image]:
        return (Image.new("RGB", (self.sq, self.sq), color),
                Image.new("L", (self.sq, self.sq), int(alpha_q * 255 / 100)))

    # ------------------------------------------------------------ board
    def board_state(self, t: float):
        """Return (kind, data) describing pieces at time t."""
        ev = None
        for e in self.tl.events:
            if e.t0 <= t:
                ev = e
            else:
                break
        if ev is None:
            return ("static", self.tl.start_board, None)
        if t >= ev.t1:
            return ("static", ev.after, None)
        p = (t - ev.t0) / (ev.t1 - ev.t0)
        if ev.kind == "move":
            return ("move", ev, ease_in_out(p))
        return ("set", ev, ease_in_out(p))

    def _draw_pieces(self, img: Image.Image, board: chess.Board, skip=(), moving=()):
        px = self.L.piece_px
        off = (self.sq - px) // 2
        for sq, pc in board.piece_map().items():
            if sq in skip:
                continue
            x, y = self.sq_px(sq)
            im = assets.piece_image(pc.symbol(), px)
            img.paste(im, (x + off, y + off), im)
        for sym, (x, y) in moving:
            im = assets.piece_image(sym, px)
            img.paste(im, (int(round(x - px / 2)), int(round(y - px / 2))), im)

    def _move_layers(self, ev, p):
        """skip squares and moving sprites for a move event at eased progress p."""
        b, mv = ev.before, ev.move
        pc = b.piece_at(mv.from_square)
        skip = {mv.from_square}
        moving = []
        (x0, y0), (x1, y1) = self.sq_center(mv.from_square), self.sq_center(mv.to_square)
        sym = pc.symbol()
        if p >= 1.0 and mv.promotion:
            sym = chess.Piece(mv.promotion, pc.color).symbol()
        if b.is_castling(mv):
            # python-chess encodes castling as king move (e1g1 / e1h1 in chess960)
            rank = chess.square_rank(mv.from_square)
            kingside = chess.square_file(mv.to_square) > chess.square_file(mv.from_square)
            r_from = chess.square(7 if kingside else 0, rank)
            r_to = chess.square(5 if kingside else 3, rank)
            k_to = chess.square(6 if kingside else 2, rank)
            (kx1, ky1) = self.sq_center(k_to)
            (rx0, ry0), (rx1, ry1) = self.sq_center(r_from), self.sq_center(r_to)
            skip |= {r_from}
            moving.append((sym, (x0 + (kx1 - x0) * p, y0 + (ky1 - y0) * p)))
            moving.append((b.piece_at(r_from).symbol(), (rx0 + (rx1 - rx0) * p, ry0 + (ry1 - ry0) * p)))
            return skip, moving
        moving.append((sym, (x0 + (x1 - x0) * p, y0 + (y1 - y0) * p)))
        return skip, moving

    def board_signature(self, t: float):
        kind, a, p = self.board_state(t)
        sig = [kind, id(a), None if p is None else round(p, 3)]
        for o in self.tl.overlays:
            al = self.overlay_alpha(o, t)
            if al <= 0:
                continue
            extra = 0
            if o.kind == "badge":
                extra = int(round(pop_scale((t - o.t_on) / BADGE_POP) * 100))
            sig.append((o.uid, round(al, 2), extra))
        return tuple(sig)

    def draw_board(self, t: float) -> Image.Image:
        sig = self.board_signature(t)
        if self._board_cache[0] == sig:
            return self._board_cache[1]
        kind, a, p = self.board_state(t)
        if kind == "set":
            img_a = self._compose_board(t, a.before, None)
            img_b = self._compose_board(t, a.after, None)
            img = Image.blend(img_a, img_b, p)
        elif kind == "move":
            skip, moving = self._move_layers(a, p)
            img = self._compose_board(t, a.before, (skip, moving))
        else:
            img = self._compose_board(t, a, None)
        self._board_cache = (sig, img)
        return img

    def _compose_board(self, t, board, move_layers):
        img = self.board_base.copy()
        sq = self.sq
        overlays = [(o, self.overlay_alpha(o, t)) for o in self.tl.overlays]
        overlays = [(o, al) for o, al in overlays if al > 0]
        # square fills: last move first, then highlights, then check
        order = {"lastmove": 0, "highlight": 1, "check": 2}
        touched = set()
        for o, al in sorted([x for x in overlays if x[0].kind in order], key=lambda x: order[x[0].kind]):
            for s in o.data["squares"]:
                if o.kind == "lastmove":
                    col = LASTMOVE["light" if is_light(s) else "dark"]
                else:
                    pair = HIGHLIGHT[o.data.get("color", "yellow")]
                    col = pair[0] if is_light(s) else pair[1]
                c, m = self.solid(col, int(round(al * 100)))
                img.paste(c, self.sq_px(s), m)
                touched.add(s)
        for s in touched:
            if s in self.labels:
                lab = self.labels[s]
                img.paste(lab, self.sq_px(s), lab)
        # pieces
        if move_layers:
            skip, moving = move_layers
            self._draw_pieces(img, board, skip=skip, moving=())
            # captured piece stays until the mover arrives (it is in `board` unless en passant)
            self._draw_pieces_moving(img, moving)
        else:
            self._draw_pieces(img, board)
        # arrows
        for o, al in overlays:
            if o.kind == "arrow":
                im, (x, y) = self.arrow_image(o.data["from"], o.data["to"], o.data["color"])
                if al < 0.999:
                    im = im.copy()
                    im.putalpha(im.getchannel("A").point(lambda v: int(v * al)))
                img.paste(im, (x, y), im)
        # badges
        for o, al in overlays:
            if o.kind == "badge":
                sc = pop_scale((t - o.t_on) / BADGE_POP)
                bim = self.badge_image(o.data["kind"], int(round(sc * 100)))
                x, y = self.sq_px(o.data["square"])
                cx, cy = x + sq - sq * 0.09, y + sq * 0.08
                if al < 0.999:
                    bim = bim.copy()
                    bim.putalpha(bim.getchannel("A").point(lambda v: int(v * al)))
                img.paste(bim, (int(round(cx - bim.width / 2)), int(round(cy - bim.height / 2))), bim)
        return img

    def _draw_pieces_moving(self, img, moving):
        self._draw_pieces(img, chess.Board(None), moving=moving)

    # ------------------------------------------------------------ bubble
    def beat_at(self, t: float):
        bs = self.tl.beats
        for b in bs:
            if b.t0 <= t < b.t1:
                return b
        return bs[-1]

    @lru_cache(maxsize=256)
    def caption_image(self, text: str) -> Image.Image:
        L = self.L
        bx, by, bw, bh = L.bubble
        size, lines = fit_caption(text)
        if size is None:
            size, lines = L.font_min, [text]
        f = font(FONT_BOLD, L.s(size))
        im = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        pitch = L.s(size) * L.line_gap
        cap = L.s(size) * 0.74
        block = pitch * (len(lines) - 1) + cap
        y_top = (bh - block) / 2
        for i, line in enumerate(lines):
            # 'ls' anchor = left/baseline: place baseline so caps are centred as a block
            base_y = y_top + cap + i * pitch
            d.text((bw / 2, base_y), line, font=f, fill=TEXT + (255,), anchor="ms")
        return im

    def countdown_image(self, number: int, frac: float) -> Image.Image:
        L = self.L
        bx, by, bw, bh = L.bubble
        im = Image.new("RGBA", (bw * SS, bh * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        cx, cy = bw * SS / 2, bh * SS / 2
        R = L.s(40) * SS
        wdt = max(2, int(L.s(7) * SS))
        remain = 1 - frac
        if remain > 0.002:
            start = -90 + 360 * frac
            d.arc((cx - R, cy - R, cx + R, cy + R), start=start, end=270, fill=COUNTDOWN + (255,), width=wdt)
            # round caps
            for ang in (start, 270):
                a = math.radians(ang)
                ex, ey = cx + (R - wdt / 2) * math.cos(a), cy + (R - wdt / 2) * math.sin(a)
                d.ellipse((ex - wdt / 2, ey - wdt / 2, ex + wdt / 2, ey + wdt / 2), fill=COUNTDOWN + (255,))
        f = font(FONT_BOLD, L.s(52) * SS)
        d.text((cx, cy + L.s(2) * SS), str(number), font=f, fill=TEXT + (255,), anchor="mm")
        return im.resize((bw, bh), Image.LANCZOS)

    def bubble_signature(self, t: float):
        b = self.beat_at(t)
        for (t0, n) in b.countdowns:
            if t0 <= t < t0 + n:
                el = t - t0
                k = int(el)
                frac = el - k
                return ("cd", n - k, round(frac, 3))
        cap = self.effective_caption(b.index)
        prev = self.effective_caption(b.index - 1) if b.index > 0 else None
        p = (t - b.t0) / 0.16
        if prev == cap or p >= 1 or not self.tl.script.get("caption_pop", False):
            p = 1.0
        return ("cap", cap, round(p, 2))

    def effective_caption(self, i: int) -> str:
        """An empty caption keeps the previous beat's caption on screen."""
        while i >= 0:
            if self.tl.beats[i].caption:
                return self.tl.beats[i].caption
            i -= 1
        return ""

    def draw_bubble(self, t: float) -> Image.Image:
        sig = self.bubble_signature(t)
        if self._bubble_cache[0] == sig:
            return self._bubble_cache[1]
        img = self.bubble_base.copy()
        L = self.L
        bx, by, bw, bh = L.bubble
        ox, oy = bx - self.bub_region[0], by - self.bub_region[1]
        if sig[0] == "cd":
            im = self.countdown_image(sig[1], sig[2])
            img.paste(im, (ox, oy), im)
        elif sig[1]:
            im = self.caption_image(sig[1])
            p = sig[2]
            if p < 1:
                sc = 0.92 + 0.08 * ease_out(p)
                w, h = max(1, int(im.width * sc)), max(1, int(im.height * sc))
                im = im.resize((w, h), Image.LANCZOS)
                al = ease_out(min(1, p * 1.6))
                im.putalpha(im.getchannel("A").point(lambda v: int(v * al)))
                img.paste(im, (ox + (bw - w) // 2, oy + (bh - h) // 2), im)
            else:
                img.paste(im, (ox, oy), im)
        self._bubble_cache = (sig, img)
        return img

    # ------------------------------------------------------------ avatar
    def prepare_mouth(self, voice: np.ndarray, n_frames: int):
        """Plan the presenter's face for every frame (expression, gaze, blinks, mouth)."""
        from . import director
        env = audio.mouth_envelope(voice, self.fps, n_frames)
        levels = audio.mouth_levels_calm(env, self.fps)
        self.faces = director.plan(self.tl, self.fps, n_frames, levels)

    def avatar_image(self, k: int) -> Image.Image:
        from . import avatar
        x, y, size = self.L.tile
        faces = getattr(self, "faces", None)
        if not faces:
            b = self.beat_at(k / self.fps)
            return avatar.tile(b.expression, 0, "open", "center", size, TILE_BG, self.L.tile_r)
        f = faces[min(k, len(faces) - 1)]
        img = avatar.tile(f.expr, f.level, f.state, f.gaze, size, TILE_BG, self.L.tile_r)
        if f.blend_from is not None and f.blend < 1.0:
            prev = avatar.tile(*f.blend_from, size, TILE_BG, self.L.tile_r)
            img = Image.blend(prev, img, f.blend)
        return img

    # ------------------------------------------------------------ frame
    def render_frame(self, t: float, k: int) -> Image.Image:
        fr = self.frame
        fr.paste(self.draw_board(t), self.region[:2])
        fr.paste(self.draw_bubble(t), self.bub_region[:2])
        x, y, size = self.L.tile
        av = self.avatar_image(k)
        # tile has rounded (transparent) corners: restore background first
        fr.paste(self.background.crop((x, y, x + size, y + size)), (x, y))
        fr.paste(av, (x, y), av)
        return fr


def render_video(tl: Timeline, out: Path, scale: float = 1.0, fps: int = 30, draft: bool = False,
                 workdir: Path | None = None, threads: int = 0, keep_work: bool = False, log=print,
                 include_voice: bool = True) -> dict:
    """Render to `out`. Safe to run concurrently: every call uses its own temp work dir and
    writes the mp4 under a temporary name that is atomically renamed when complete.
    threads: x264 threads (0 = ffmpeg auto = all cores)."""
    import shutil
    import tempfile
    out = Path(out)
    base = Path(__file__).resolve().parent.parent / "build" / "work"
    base.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix=f"{out.stem}.", dir=workdir or base))
    t_start = time.time()
    try:
        mix, voice = audio.master(tl, workdir, include_voice=include_voice)
        r = Renderer(tl, scale, fps)
        n = int(math.ceil(tl.duration * fps))
        r.prepare_mouth(voice, n)
        W, H = r.W, r.H
        vcodec = (["-c:v", "libx264", "-preset", "veryfast", "-crf", "26"] if draft else
                  ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-tune", "animation"])
        if threads:
            vcodec += ["-threads", str(threads)]
        tmp_out = out.with_name(f".{out.stem}.{os.getpid()}.partial.mp4")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-r", str(fps), "-i", "-", "-i", str(mix), *vcodec, "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-movflags", "+faststart",
               "-shortest", str(tmp_out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for k in range(n):
                t = k / fps
                proc.stdin.write(r.render_frame(t, k).tobytes())
        finally:
            proc.stdin.close()
            proc.wait()
        if proc.returncode != 0:
            if tmp_out.exists():
                tmp_out.unlink()
            raise RuntimeError("ffmpeg failed")
        os.replace(tmp_out, out)
    finally:
        if not keep_work:
            shutil.rmtree(workdir, ignore_errors=True)
    wall = time.time() - t_start
    return {"frames": n, "duration": tl.duration, "wall": wall}


def render_stills(tl: Timeline, times: list[float], outdir: Path, scale: float = 1.0, fps: int = 30,
                  voice: np.ndarray | None = None) -> list[Path]:
    r = Renderer(tl, scale, fps)
    n = int(math.ceil(tl.duration * fps))
    if voice is not None:
        r.prepare_mouth(voice, n)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for t in times:
        k = int(round(t * fps))
        im = r.render_frame(t, k).copy()
        p = outdir / f"{tl.script['id']}_{t:07.2f}.png"
        im.save(p)
        paths.append(p)
    return paths
