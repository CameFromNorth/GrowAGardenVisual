"""shrink-chess as data: the song grid, the game, the lines, the camera."""
import os
from pathlib import Path

import sim

SLUG = "shrink-chess"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / "build/edits/shrink-chess"
SONG = ROOT / "music_in/discord-remix-eurobeat-brony.mp3"
FPS, W, H = 30, 1080, 1920

# ======== the song: 210 bpm; beat n of the song sounds at ZERO + n * BEAT.  Beats 329 to 421: a new bar at 329, a break without bass from 346.5,
# the full band on 353 (first ring), a new bar after a hush on 381 (second ring), a stop of two beats and the band again on 413 (third ring)
BEAT, ZERO, LEAD = 60 / 210, -.127, .030
B0, B1 = 329, 421
SONG_IN = ZERO + B0 * BEAT - LEAD
NF = round((B1 - B0) * BEAT * FPS)
DUR = NF / FPS
t_of = lambda b: (b - B0) * BEAT + LEAD                 # beat -> second of the film
b_of = lambda t: (t - LEAD) / BEAT + B0

# ======== the game, found by search.cpp (line "greedy 2": both sides searched, nobody was told to blunder) ==================================
MOVES = ("e2e4 e7e5 e1e2 e8e7 d2d4 d7d5 g1f3 b8c6 d1d3 d8d6 e2e3 e5d4 f3d4 c6e5 f2f4 e7f6 f4e5 d6e5 d4f3 d5e4 "
         "d3e4 e5f5 e4c6 f5e6 e3d4 e6c6 f3e5 c6e6 d4e4 e6e5")
GAME, END = sim.replay(MOVES)
LAND = [331 + 2 * i for i in range(10)] + [359 + 2 * i for i in range(10)] + [387 + 2 * i for i in range(10)]     # one move every two beats = 0.571 s
BURN = [353, 381, 413]                                  # the rings go on these beats
REBUILD = 417.2                                         # the board comes back: the last picture leads into the first

# ======== the words: (first beat, last beat, [(text, x, baseline, size, colour)]); w = ivory, e = ember ======================================
WORDS = [
    (328, 338.0, [("what if the board", 54, 262, 176, "w"), ("shrinks every 5 moves?", 54, 424, 156, "e")]),
    (338.4, 344.5, [("the bongcloud", 54, 262, 176, "w"), ("is now theory.", 54, 424, 176, "w")]),
    (344.9, 353.2, [("whatever stands", 54, 262, 176, "w"), ("on the edge burns.", 54, 424, 172, "e")]),
    (353.6, 361.0, [("14 pieces", 54, 262, 190, "e"), ("gone.", 54, 428, 190, "w")]),
    (363.0, 372.6, [("only the middle", 54, 262, 176, "w"), ("is safe now.", 54, 424, 176, "w")]),
    (373.6, 380.9, [("7 pawns", 54, 262, 190, "e"), ("on the edge.", 54, 428, 176, "w")]),
    (381.8, 389.6, [("16 squares", 54, 262, 190, "e"), ("left.", 54, 428, 190, "w")]),
    (394.7, 402.4, [("white leaves the queen.", 54, 262, 152, "w")]),
    (397.0, 402.4, [("black takes her.", 54, 414, 152, "e")]),
    (404.8, 413.2, [("black took everything.", 54, 262, 160, "w")]),
    (405.8, 413.2, [("but black's king is on the edge.", 54, 408, 122, "e")]),
    (413.6, 419.6, [("black was up a queen.", 54, 262, 164, "w")]),
    (415.0, 419.6, [("it didn't matter.", 54, 428, 180, "e")]),
]
SIGN = (414.2, 420.2, "CamefromXegave")

# ======== the camera: (square size, centre of the board on screen) for each size of the board, and pushes: (beat it arrives, leaves, square, zoom, kind) ========
VIEW = [(123.0, 540, 1130), (162.0, 540, 1126), (226.0, 540, 1142), (330.0, 540, 1140)]
PUSH = [(335, 336.9, "e2", 1.07), (363, 364.8, "d4", 1.06), (377, 379.0, "e5", 1.06), (397, 398.8, "c6", 1.07), (405, 412.9, "f6", 1.09)]
