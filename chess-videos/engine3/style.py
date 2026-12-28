"""Stil 3 geometry and colours, measured in pixels on the 1080x1920 reference (build/style3/ref/).

All numbers are for scale 1.0 (1080x1920); `Layout(scale)` scales them for drafts.
"""
from __future__ import annotations

BRAND = "CAMEFROMXEGAVE"      # small letter-spaced caps label, top-left
CHANNEL = "CamefromXegave"    # end-card name / wordmark
MONOGRAM = "CX"

# ------------------------------------------------------------------ colours (sampled)
BG_TOP = (8, 16, 27)
BG_MID = (21, 33, 50)          # around the board / sides (lighter band)
BG_BOT = (4, 11, 21)
FRAME = (12, 20, 30)           # dark board frame
LIGHT = (96, 104, 120)         # light squares
DARK = (38, 43, 56)            # dark squares
COORD = (166, 178, 192)        # rank numbers / file letters
BRAND_C = (169, 200, 228)      # "FROMXEGAVE" label
TITLE_C = (238, 234, 227)      # serif title (warm cream)
DIVIDER_C = (65, 76, 93)
LOGO_C = (214, 219, 222)
LOGO_BAR_C = (94, 102, 114)
TAG_C = (171, 198, 224)        # topic tag above the caption
CAPTION_C = (236, 233, 228)
CAPTION_DIM = (128, 134, 146)  # caption while entering / dimmed
GOLD = (236, 178, 92)          # highlighted words, target lines
PIECE_WHITE = (242, 243, 246)
PIECE_WHITE_LINE = (16, 20, 30)
PIECE_BLACK = (14, 16, 22)
PIECE_BLACK_LINE = (196, 204, 218)

# annotation colours: (core, glow)
ANNO = {
    "threat": ((255, 206, 236), (236, 52, 160)),   # pink: attack / threat
    "defend": ((214, 240, 255), (64, 160, 255)),   # blue: defence / protection
    "target": ((255, 240, 212), (214, 156, 88)),   # gold/tan: target / open line
    "check": ((255, 170, 170), (230, 50, 70)),     # red: king in check / mated
}
# square glow: fill alpha (top, bottom), border colour, border inset (px at 1080p)
GLOW_FILL = {"threat": (110, 165), "defend": (70, 110), "target": (64, 92), "check": (95, 140)}
GLOW_BORDER = {"threat": (255, 150, 214), "defend": (150, 205, 255), "target": (240, 214, 168), "check": (255, 120, 130)}
TRAIL = ((190, 236, 255), (80, 180, 255))          # quiet-move path (cyan)
STREAK = ((255, 246, 222), (255, 200, 110))        # capture streak (white-gold)
BADGE = {   # kind -> (glyph, border colour)
    "great": ("!", (232, 184, 76)), "brilliant": ("!!", (96, 220, 220)), "best": ("✓", (110, 210, 130)),
    "good": ("✓", (110, 210, 130)), "mate": ("#", (232, 70, 90)), "mistake": ("?", (240, 150, 60)),
    "inaccuracy": ("?!", (236, 206, 90)), "blunder": ("??", (232, 70, 90)),
}
HEART = (240, 76, 110)
BELL = (236, 182, 80)

# ------------------------------------------------------------------ geometry (1080x1920)
W, H = 1080, 1920
MARGIN_X = 74
BRAND_POS = (74, 128)          # left, baseline   (cap top 111)
BRAND_SIZE = 23
BRAND_TRACK = 9.0
TITLE_POS = (73, 226)          # left, baseline
TITLE_SIZE = 78
TITLE_MAXW = 700               # the logo sits to the right
DIVIDER = (74, 269, 1007, 2)   # x0, y, x1, thickness
LOGO_MARK = (793, 108, 47)     # x, y, size of the monogram box
LOGO_BAR = (850, 108, 155)     # x, y0, y1
LOGO_WORD = (1007, 137)        # right edge, baseline
LOGO_WORD_SIZE = 15
LOGO_WORD_TRACK = 3.2
FRAME_BOX = (67, 342, 1057, 1333)
FRAME_R = 6
BOARD_X, BOARD_Y, SQ = 103, 377, 115
RANK_X = 38                    # centre x of rank numbers
FILE_Y = 1361                  # centre y of file letters
COORD_SIZE = 24
TAG_POS = (78, 1437)           # left, baseline
TAG_SIZE = 31
CAP_X = 75
CAP_BASE_TAG = 1520            # first caption baseline when a tag is shown
CAP_BASE_NOTAG = 1497          # ... when there is no tag (the reference lifts it)
CAP_SIZE = 56
CAP_MIN_SIZE = 44
CAP_LINE = 70
CAP_MAXW = 930
CAP_MAX_LINES = 3
CARD_SIZE = 60                 # question-card text (sans)
CARD_TAG_SIZE = 23
END_NAME_SIZE = 58
