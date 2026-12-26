"""Geometry and colours of the frame.

All numbers are for the 1080x1920 master; ``Layout(scale)`` multiplies them
for draft renders. Values were measured on the 720x1280 reference Short and
multiplied by 1.5.
"""
from __future__ import annotations

from dataclasses import dataclass

W, H = 1080, 1920

# colours (RGB)
BG_EDGE = (10, 12, 16)
BG_CENTER = (21, 26, 31)
LIGHT = (237, 220, 193)
DARK = (173, 125, 86)
FRAME = (61, 43, 30)
FRAME_INNER = (72, 52, 37)
TILE_BG = (55, 64, 80)
BUBBLE = (241, 237, 227)
TEXT = (20, 18, 16)
COUNTDOWN = (246, 184, 46)

# last-move highlight: per square colour, light / dark square (sampled)
LASTMOVE = {"light": (241, 215, 148), "dark": (207, 162, 84)}
# square highlight colours: (on light, on dark)
HIGHLIGHT = {
    "red": ((233, 169, 142), (193, 106, 72)),
    "check": ((236, 110, 86), (204, 82, 58)),
    "green": ((196, 222, 160), (140, 170, 90)),
    "yellow": ((241, 215, 148), (207, 162, 84)),
    "blue": ((178, 205, 230), (120, 150, 180)),
}
# arrows: RGBA (alpha applied to the whole arrow so overlaps don't double up)
ARROW = {
    "red": ((228, 82, 52), 0.88),
    "yellow": ((243, 178, 46), 0.88),
    "orange": ((243, 150, 40), 0.88),
    "green": ((78, 170, 104), 0.88),
    "blue": ((70, 140, 220), 0.85),
}
# move-quality badges: background colour, glyph
BADGES = {
    "great": ((78, 164, 67), "!"),
    "brilliant": ((27, 172, 166), "!!"),
    "best": ((129, 182, 76), "✓"),
    "good": ((129, 182, 76), "✓"),
    "mate": ((230, 70, 46), "#"),
    "mistake": ((240, 150, 30), "?"),
    "inaccuracy": ((240, 190, 45), "?!"),
    "blunder": ((214, 52, 40), "??"),
}


@dataclass
class Layout:
    scale: float = 1.0

    def s(self, v: float) -> int:
        return int(round(v * self.scale))

    @property
    def size(self):
        return self.s(W), self.s(H)

    # board
    @property
    def sq(self) -> int:
        return self.s(96)

    @property
    def board_x(self) -> int:
        return self.s(156)

    @property
    def board_y(self) -> int:
        return self.s(489)

    @property
    def frame_w(self) -> int:
        return self.s(12)

    @property
    def frame_r(self) -> int:
        return self.s(10)

    # avatar tile
    @property
    def tile(self):
        return (self.s(156), self.s(273), self.s(182))   # x, y, size

    @property
    def tile_r(self) -> int:
        return self.s(16)

    # speech bubble
    @property
    def bubble(self):
        return (self.s(363), self.s(282), self.s(561), self.s(164))  # x, y, w, h

    @property
    def bubble_r(self) -> int:
        return self.s(24)

    @property
    def tail(self):
        # tip x, centre y, half height of base
        return (self.s(345), self.s(364), self.s(13))

    # caption typography
    font_max = 43
    font_min = 30
    font_readable = 34
    line_gap = 1.24          # line pitch in em
    text_pad_x = 26
    text_pad_y = 12
    max_lines = 3

    @property
    def piece_px(self) -> int:
        return self.s(86)

    def square_xy(self, file: int, rank: int, flipped: bool) -> tuple[int, int]:
        """Top-left pixel of a square (file/rank 0..7)."""
        if flipped:
            file, rank = 7 - file, 7 - rank
        return self.board_x + file * self.sq, self.board_y + (7 - rank) * self.sq
