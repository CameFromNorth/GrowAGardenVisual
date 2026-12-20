"""Caption layout: serif sentence-case lines, gold-highlighted words, max 3 lines."""
from __future__ import annotations

import re
from functools import lru_cache

from . import style as S
from .assets import font


def gold_mask(text: str, highlight) -> list[bool]:
    m = [False] * len(text)
    for h in highlight or ():
        for mt in re.finditer(re.escape(h), text):
            for k in range(mt.start(), mt.end()):
                m[k] = True
    return m


def tokens(text: str, highlight) -> list[list[tuple[str, bool]]]:
    """Paragraphs (split at '\\n') -> words with a gold flag (word is gold if most of its letters are)."""
    mask = gold_mask(text, highlight)
    out, pos = [], 0
    for para in text.split("\n"):
        ws = []
        for mt in re.finditer(r"\S+", para):
            seg = mask[pos + mt.start(): pos + mt.end()]
            ws.append((mt.group(0), sum(seg) * 2 > len(seg)))
        out.append(ws)
        pos += len(para) + 1
    return out


def wrap(paras, f, maxw) -> list[list[tuple[str, bool]]]:
    space = f.getlength(" ")
    lines = []
    for ws in paras:
        cur, w = [], 0.0
        for word, g in ws:
            lw = f.getlength(word)
            if cur and w + space + lw > maxw:
                lines.append(cur)
                cur, w = [], 0.0
            w += (space if cur else 0) + lw
            cur.append((word, g))
        lines.append(cur)
    return lines


def best_two(ws, f, maxw, text, highlight):
    """Best 2-line break: short longest line, no break inside a gold phrase, prefer breaks after , : . ; ! ?"""
    space = f.getlength(" ")
    widths = [f.getlength(w) for w, _ in ws]
    best, best_score = None, None
    for k in range(1, len(ws)):
        w1 = sum(widths[:k]) + space * (k - 1)
        w2 = sum(widths[k:]) + space * (len(ws) - k - 1)
        if max(w1, w2) > maxw:
            continue
        score = max(w1, w2)
        if ws[k - 1][1] and ws[k][1]:
            score += maxw                         # would split a highlighted phrase
        if ws[k - 1][0][-1] in ",:;.!?":
            score -= 0.18 * maxw                  # natural pause
        if len(ws) - k == 1 or k == 1:
            score += 0.25 * maxw                  # orphan word
        if best_score is None or score < best_score:
            best, best_score = [ws[:k], ws[k:]], score
    return best


@lru_cache(maxsize=512)
def layout(text: str, highlight: tuple = (), kind: str = "serif"):
    """-> (font size at scale 1, lines) or (None, None) if it does not fit in 3 lines."""
    paras = tokens(text, highlight)
    base = S.CAP_SIZE if kind == "serif" else S.CARD_SIZE
    maxw = S.CAP_MAXW if kind == "serif" else 820
    weight = "Bold" if kind == "serif" else "SemiBold"
    for max_lines in (2, 3):
        for size in range(base, S.CAP_MIN_SIZE - 1, -2):
            f = font(kind, size, weight)
            lines = wrap(paras, f, maxw)
            if len(lines) <= max_lines:
                if len(lines) == 2 and len(paras) == 1:
                    lines = best_two(paras[0], f, maxw, text, highlight) or lines
                return size, lines
    return None, None


def fits(text: str, tag: str = "") -> bool:
    return layout(text, ())[0] is not None
