"""Stil 4 palette and 1080x1920 layout (scale 1.0). Colours are sRGB 0..1."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FONT_X = ROOT / "assets" / "fonts" / "Poppins-ExtraBold.ttf"
FONT_B = ROOT / "assets" / "fonts" / "Poppins-Bold.ttf"
FONT_S = ROOT / "assets" / "fonts" / "Poppins-SemiBold.ttf"

CHANNEL = "CamefromXegave"

# ---------------------------------------------------------------- board + background
LIGHT = (0.925, 0.900, 0.965)        # lavender-white squares
DARK = (0.520, 0.420, 0.800)         # saturated violet squares
COORD_ON_LIGHT = (0.52, 0.42, 0.80)
COORD_ON_DARK = (0.93, 0.90, 0.97)
BG_TOP = (0.075, 0.040, 0.170)
BG_MID = (0.150, 0.065, 0.300)
BG_BOT = (0.040, 0.050, 0.160)
BLOBS = [  # (x, y, radius) in frame fractions, colour, strength
    ((0.12, 0.16, 0.55), (1.00, 0.20, 0.55), 0.30),
    ((0.92, 0.86, 0.60), (0.05, 0.75, 1.00), 0.26),
    ((0.85, 0.12, 0.35), (0.55, 0.30, 1.00), 0.22),
]

# ---------------------------------------------------------------- move classes (our own badges, familiar colours)
CLS = {
    #  kind          colour                 glyph   label          quiet
    "brilliant":  ((0.10, 0.74, 0.68), "!!", "BRILLIANT", False),
    "great":      ((0.33, 0.55, 0.90), "!", "GREAT MOVE", False),
    "best":       ((0.47, 0.73, 0.22), "star", "BEST", False),
    "excellent":  ((0.40, 0.78, 0.30), "check", "EXCELLENT", False),
    "good":       ((0.52, 0.64, 0.42), "check", "GOOD", True),
    "book":       ((0.66, 0.50, 0.35), "book", "BOOK", True),
    "inaccuracy": ((0.96, 0.78, 0.20), "?!", "INACCURACY", False),
    "mistake":    ((0.96, 0.55, 0.16), "?", "MISTAKE", False),
    "blunder":    ((0.88, 0.18, 0.20), "??", "BLUNDER", False),
    "miss":       ((0.94, 0.32, 0.46), "x", "MISS", False),
    "forced":     ((0.56, 0.60, 0.64), "arrow", "FORCED", True),
    "mate":       ((0.12, 0.10, 0.16), "#", "CHECKMATE", False),
    # not a verdict: marks moves the engine plays after a resignation (--resigned-mate), never moves of the game
    "engine":     ((0.46, 0.52, 0.66), "dots", "ENGINE LINE", True),
}
ENGINE_RGB = (0.62, 0.86, 1.00)        # ghost colour of the engine line (dashed arrows, glows, tag outline)


def cls_rgb(kind):
    return CLS[kind][0]


# ---------------------------------------------------------------- layout (px at 1080x1920)
W, H = 1080, 1920
SAFE_TOP, SAFE_BOTTOM, SAFE_LEFT, SAFE_RIGHT = 220, 400, 60, 150   # conservative TikTok UI margins
SQ = 110                                   # home board square size
BOARD_X0 = 100                             # home board left edge
BOARD_Y0 = 560                             # home board top edge
HOME_SPAN = W / SQ                         # squares across the frame width
HOME_CX = 4.0 - (BOARD_X0 + 4 * SQ - W / 2) / SQ
HOME_CY = 4.0 - (BOARD_Y0 + 4 * SQ - H / 2) / SQ
EVAL_X, EVAL_W = 38, 40                    # eval bar (left of the board)
EVAL_Y0, EVAL_Y1 = BOARD_Y0, BOARD_Y0 + 8 * SQ
CAPTION_Y = 330                            # centre of the caption block (inside the safe top area)
CAPTION_MAXW = W - SAFE_LEFT - SAFE_RIGHT - 30
TICKER_Y = BOARD_Y0 + 8 * SQ + 70          # move ticker pill under the board (above the bottom safe zone)
