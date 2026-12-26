"""The film as data: measured beats of the song, game, story lines, camera.  One step = two beats of the song (0.857 s); step 0 = 20...axb4."""
from pathlib import Path

import numpy as np

SLUG = NAME = "second-queen-2013"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/anand-carlsen-2013-g9.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 117.0, 72.0, 600.0                         # board: square size, left and top edge on screen

# ======== the song: After Dark, the last 29 s with its real end; 140 beats a minute =======================================================
# The drum machine keeps a straight grid; every second beat carries a loud stroke (bass drum and hat together, or snare), the beats between do not.
# beats.py measures those strokes: STEP0 is the first one (222.900 s), none is more than 2 ms off the grid.  The last bass drum is step 30 (248.61 s), the last stroke
# step 31 (249.47 s); then the last chord dies away in the recording.
SONG = ROOT / "music_in/after-dark.mp3"
STEP0, T = 222.900, 120 / 140
LAST = 31                                               # the last step with a stroke
B0, B1, KB = -.28, 33.6, 0
SONG_IN = STEP0 + B0 * T
BEAT = T
t_of = lambda b: float((b - B0) * T)                    # seconds of the film
b_of = lambda t: float(t / T + B0)
f_of = lambda b: t_of(b) * FPS
NF = round(t_of(B1) * FPS)
DUR = NF / FPS

# ======== the game: ply -> step of its landing (ply 40 = 20...axb4) ========================================================================
LAND = {40: 0, 41: 1, 42: 2, 43: 3, 44: 4,              # 20...axb4 21.Rxa6 Nxa6 22.f5 b3
        45: 5, 46: 6, 47: 7, 48: 8, 49: 9, 50: 10,      # 23.Qf4 Nc7 24.f6 g6 25.Qh4 Ne8
        51: 11, 52: 12, 53: 13, 54: 16,                 # 26.Qh6 b2 27.Rf4 b1=Q+
        55: 24, 56: 27}                                 # 28.Nf1 Qe1
JUMP = (-1, 999)                                        # no move is left out
# the line that was not played, shown on the board after ply 54 and marked as such; (san, step); the board goes back to the game on VAR[1]
LINE = [("Bf1", 19), ("Qd1", 20), ("Rh4", 21), ("Qh5", 22)]
LINE_AT = 54
VAR = (18, 23)
LOSER, FALL = "K", 1                                    # his king falls to the right: f1 is taken
_n = sorted(LAND)
KEY, KEY2, KEY3, KEY4 = 0, _n.index(54), _n.index(55) + len(LINE), _n.index(56) + len(LINE)      # the pawn takes, it queens, the mistake, the last move
KEYS = (KEY, KEY2, KEY3, KEY4)
SPECIAL = (40, 54, 55, 56)
BF, BN, BL = LAND[54], LAND[55], LAND[56]

# ======== the scenes: one board from the first to the last frame ===========================================================================
SC = 1                                                  # "too slow?"
# the light goes out but for two places: (from, to, step of the second line, piece that will move, index of its ply, the other square, lines)
HUSHES = [(14, BF - .02, 14.5, "b2", KEY2, "g1", [("white: two moves from mate.", 60, 352, 76, "k"), ("black needs one.", 60, 494, 122, "r")]),
          (25.5, BL - .02, 25.5, "b1", KEY4, "h4", [("the knight left g3.", 60, 352, 108, "k"), ("the line to h4 is open.", 60, 494, 94, "r")])]
hush = lambda b: next((h for h in HUSHES if h[0] <= b < h[1] + .02), None)
END = 30                                                # the last bass drum: "white resigned."
RESIGN = 31                                             # the last stroke of the song: his king hits the board

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("three more steps", 58, 206, 122, "k"), ("and it\u2019s a queen.", 58, 344, 122, "k")]
WHY = [("too slow?", 52, 520, 200, "r")]
HOOK_OUT = 3
NAME_TAG = ("magnus carlsen, 22 \u2013 chennai 2013", 70, 1590, 46, "k")
TAG_OUT = 5
CAPS = [                                                # first step, last step, lines
    (4, 6, [("two steps", 58, 336, 188, "k"), ("left.", 54, 520, 260, "r")]),
    (6, 8, [("but white", 58, 330, 184, "k"), ("wants mate first.", 58, 492, 116, "r")]),
    (8, 10, [("black\u2019s king", 58, 336, 164, "k"), ("is boxed in.", 54, 512, 168, "r")]),
    (10, 12, [("one knight", 58, 336, 178, "k"), ("guards g7.", 54, 516, 184, "r")]),
    (12, 14, [("one step", 58, 336, 200, "k"), ("left.", 54, 520, 260, "r")]),
    (18, 21, [("only 28.Bf1", 58, 336, 166, "k"), ("holds.", 54, 520, 240, "r")]),
    (21, 23, [("black must give", 58, 330, 130, "k"), ("the queen back.", 58, 490, 126, "r")]),
    (28.5, END, [("white\u2019s mate", 58, 336, 158, "k"), ("is gone.", 54, 520, 224, "r")])]
HELD = ()                                               # captions that are not thrown out
TAG = [("not played", 118, 1500, 66, "r"), ("28.Bf1 Qd1 29.Rh4 Qh5", 120, 1552, 48, "k"), ("stockfish: about equal", 120, 1598, 42, "k")]
BLOW = [(BF, "27...b1=Q+", 56, 430, 180, "r"), (BN, "28.Nf1??", 44, 430, 238, "r"), (BL, "28...Qe1", 44, 430, 238, "r")]
BLOW_OUT = 1.5
RESIGNED = [("white", 52, 290, 256, "k"), ("resigned.", 50, 500, 236, "r")]
SIGN = ("CamefromXegave", 70, 1590, 44, "k")
SIGN_IN = 32

# ======== red squares: (square, from step, to step, strength) ================================================================================
STEPS = [("b4", 0), ("b3", 4), ("b2", 12), ("b1", 16)]  # the walk of the pawn
RED = [("b4", KB, 1, 1)] + [(q, b, 99, .72) for q, b in STEPS] + [("b1", BF, 18, 1),
       ("g7", 10, 12.5, 1), ("h7", 13, BF, 1), ("h4", 13, BF, .72),               # where the mate is
       ("h4", 21, 23, .72), ("h7", 21, 22, 1),                                    # the same threat in the line that was not played
       ("h4", 25.5, 99, 1), ("e1", BL, 99, .72), ("f2", BL, 99, .72), ("g3", BL, 99, .72)]             # the diagonal the knight left
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
B4 = ((2.50, 4.45), 1.62, .03, "hit")                   # the picture of the first frame, and of the last: they meet when the film loops
OPEN = (2.3, 2.95)                                      # the first close-up ends: b4, a6 and the first three captures are in it
EVENTS = [
    (B0 - 2, B0 - 1, *OPEN, *B4),                                        # 20...axb4 21.Rxa6 Nxa6
    (6, 6, 8, 8, (4.4, 0), 1.10, .0, "cut top"),                         # Nc7 f6
    (10, 10, 12, 12, (4.9, 0), 1.10, .0, "cut top"),                     # Ne8 Qh6
    (BF - .8, BF, 17.3, 17.95, (2.55, 6.6), 1.60, -.03, "hit"),          # b1=Q+
    (18, 18, 23, 23, (4.0, 0), .80, .0, "cut top"),                      # the line that was not played: smaller, room for its label
    (BN - .8, BN, 25.0, 25.5, (5.4, 6.3), 1.60, .03, "hit"),             # Nf1
    (BL - .8, BL, 28.0, 28.5, (5.45, 6.0), 1.60, -.03, "hit"),           # Qe1
    (32.75, B1, 99, 99.5, *B4),
]
PUSH = [(B0, 4, .99, 1.01), (4, 6, .985, 1.015), (6, 8, .985, 1.015), (8, 10, .985, 1.02), (10, 12, .985, 1.02), (12, 14, .985, 1.02), (14, BF, .985, 1.04), (BF, 18, .985, 1.01),
        (18, 23, .985, 1.01), (23, 25.5, .985, 1.015), (25.5, BL, .985, 1.04), (BL, END, .985, 1.0), (END, 99, .985, 1.02)]
PUNCH = dict(move=.017, take=.036, key=.09)              # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., key=26.)                # the same in px
# how the light and the picture jump on the big moments: step -> (flash, its length, jump in px)
HITS = {KB: (.95, .45, 46), SC: (.30, .30, 26), BF: (.80, .3, 44), BN: (.60, .3, 36), BL: (.75, .3, 40), END: (.60, .28, 34), RESIGN: (.35, .28, 18)}


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {KB, BF, BN, BL, *(h[0] for h in HUSHES), *VAR})


def game():
    """the plies on the board, in order; the line that was not played stands in between with var=True"""
    import chess
    import chess.pgn

    def ply(b, m, i, land, var=False):
        assert m in b.legal_moves
        p, cap = b.piece_at(m.from_square), m.to_square if b.is_capture(m) else None
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san = b.san(m)
        b.push(m)
        return dict(ply=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=None, before=before, var=var,
                    after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), king=b.king(b.turn), land=land)
    b, out = (g := chess.pgn.read_game(open(PGN))).board(), []
    for i, m in enumerate(g.mainline_moves(), 1):
        q = ply(b, m, i, LAND.get(i))
        if i in LAND:
            out.append(q)
        if i == LINE_AT:
            v = b.copy()
            for n, (san, land) in enumerate(LINE, 1):
                out.append(ply(v, v.parse_san(san), i + n, land, True))
                assert out[-1]["san"] == san
    return out, b


if __name__ == "__main__":
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']}{' (not played)' if m['var'] else ''} {t_of(m['land']):.2f}" for m in game()[0]))
