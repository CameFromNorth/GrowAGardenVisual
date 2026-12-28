"""Caption fitting for the speech bubble (shared by renderer and validator)."""
from __future__ import annotations

from .assets import FONT_BOLD, font
from .layout import Layout


def wrap(text: str, fnt, max_w: int) -> list[str] | None:
    """Greedy word wrap; explicit '\\n' in the caption forces a break.
    Returns None if a single word is wider than max_w."""
    lines: list[str] = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split():
            trial = (cur + " " + word).strip()
            if fnt.getlength(trial) <= max_w:
                cur = trial
            else:
                if not cur:
                    return None
                lines.append(cur)
                cur = word
                if fnt.getlength(cur) > max_w:
                    return None
        lines.append(cur)
    return lines


def fit_caption(text: str, lay: Layout | None = None):
    """Largest font size (1080p px) such that the caption fits in the bubble.

    Returns (size_1080, lines) or (None, None) if it cannot fit at font_min.
    """
    lay = lay or Layout(1.0)
    base = Layout(1.0)
    bx, by, bw, bh = base.bubble
    max_w = bw - 2 * base.text_pad_x
    max_h = bh - 2 * base.text_pad_y
    for size in range(base.font_max, base.font_min - 1, -1):
        f = font(FONT_BOLD, size)
        lines = wrap(text, f, max_w)
        if lines is None or len(lines) > base.max_lines:
            continue
        pitch = size * base.line_gap
        total = pitch * (len(lines) - 1) + size * 0.74   # cap-height based, like the reference
        if total <= max_h:
            return size, lines
    return None, None
