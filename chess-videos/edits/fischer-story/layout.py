"""Sizes and places of the picture.  The film is laid out in a 1920 x 1080 world, the Shorts (--vertical) in 1080 x 1920; K shrinks it for drafts (--draft)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLUG = "fischer-story"
BUILD = ROOT / "build/edits" / SLUG
PRIVATE = ROOT / "edits/private"
GAMES = ROOT / "edits/games"
FPS = 30
K = .5 if "--draft" in sys.argv else 1.0
VERTICAL = "--vertical" in sys.argv
W0, H0 = (1080, 1920) if VERTICAL else (1920, 1080)       # the world
PW, PH = 1920, 1080                                     # the 3D pictures are always this size
W, H = int(W0 * K), int(H0 * K)                         # the picture
SQ, BX, BY = 121.0, 890.0, 61.0                         # board: square size, left and top edge
EDGE = 850.0                                            # the wall with the words ends here; behind it the board may come closer without touching them
MX, MY = 96, 54                                         # title-safe margin, 5 %
COL = (MX, 818)                                         # the column of words: left and right end
WIN = (W0 - EDGE, H0)                                   # the window the camera has for the board
if VERTICAL:                                            # the words stand on a wall above the board
    SQ, BX, BY = 128.0, 28.0, 662.0
    EDGE = 616.0                                        # the lower end of that wall
    COL = (64, 932)                                     # the buttons of the app stand right of it
    WIN = (W0, 2 * (BY + 4 * SQ - EDGE))
SHOT = 6.0                                              # seconds a 3D picture can run
STEP = 5                                                # every STEP-th frame of it is really rendered, the rest is optical flow
SHOT_NAMES = ("boy_king", "lone_king", "queen", "set_board", "sixty_four")
