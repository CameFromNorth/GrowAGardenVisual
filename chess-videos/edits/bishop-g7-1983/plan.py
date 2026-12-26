"""The film as data: measured beats of the song, game, story lines, camera.  One step = one beat; beat 0 = 21.Bxg7."""
from pathlib import Path

import numpy as np

SLUG = NAME = "bishop-g7-1983"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/kasparov-portisch-1983.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 117.0, 72.0, 600.0                         # board: square size, left and top edge on screen

# ======== the song: I Will Survive, 122.0 beats a minute, up to the place where the band stops ==============================================
# Seconds of the song, beats -2, -1, 0, ...: onsets found by beats.py; while the band plays no beat is more than 10 ms off a straight grid of 0.4918 s.
# Bars have four beats.  Beat 52 (145.48 s) is the last stroke of the band; the voice comes in alone on beat 55 (146.95 s), holds one word for three seconds and lets go at 150.0 s;
# by 150.15 s the level has fallen by 11 dB, at 150.45 s the next line begins, at 151.37 s the band.  The film ends in the gap, at 150.28 s.  No strokes after beat 55: those times only continue the grid.
SONG = ROOT / "music_in/i-will-survive.mp3"
BEATS = np.array([
118.918, 119.410, 119.907, 120.398, 120.893, 121.381, 121.865, 122.360, 122.849, 123.349, 123.837, 124.329, 124.818, 125.312, 125.799, 126.293, 126.782, 127.280, 127.769,
128.261, 128.752, 129.243, 129.736, 130.235, 130.727, 131.217, 131.708, 132.200, 132.687, 133.176, 133.673, 134.163, 134.657, 135.148, 135.640, 136.132, 136.617, 137.118,
137.606, 138.096, 138.593, 139.080, 139.575, 140.058, 140.547, 141.045, 141.544, 142.031, 142.524, 143.021, 143.509, 143.996, 144.489, 144.984, 145.481, 145.972, 146.462,
146.956, 147.442, 147.928, 148.410, 148.898, 149.384, 149.873, 150.371, 150.874, 151.377])
FIRST = -2
SONG_IN, SONG_OUT, KB = 119.774, 150.280, 0
T = BEAT = float(np.diff(BEATS).mean())      # mean length of a beat
_i = np.arange(len(BEATS)) + FIRST
t_of = lambda b: float(np.interp(b, _i, BEATS)) - SONG_IN                # seconds of the film
b_of = lambda t: float(np.interp(t + SONG_IN, BEATS, _i))
f_of = lambda b: t_of(b) * FPS
NF = round((SONG_OUT - SONG_IN) * FPS)
DUR = NF / FPS
B0, B1 = b_of(0), b_of(DUR)

# ======== the game: ply -> beat of its landing (ply 41 = 21.Bxg7) ==========================================================================
LAND = {41: 0, 42: 2, 43: 8, 44: 10, 45: 12, 46: 14, 47: 16, 48: 18,          # 21.Bxg7 Kxg7 22.Ne5 Rfd8 23.Qg4+ Kf8 24.Qf5 f6
        49: 20, 50: 22, 51: 24,                                               # 25.Nd7+ Rxd7 26.Rxd7
        60: 30, 61: 32, 62: 34, 63: 36, 64: 38, 65: 40, 66: 42, 67: 44, 68: 46, 69: 48}     # 30...Ne5 31.Qh7+ Ke6 32.Qg8+ Kf5 33.g4+ Kf4 34.Rd4+ Kf3 35.Qb3+
# 26...Qc5 27.Qh7 Rc7 28.Qh8+ Kf7 29.Rd3 Nc4 30.Rfd1 are not shown: on this beat the board goes to the position after them, with a card that says so.
JUMP = (60, 26)
LOSER = "k"
_n = sorted(LAND)
KEY, KEY2, KEY3 = _n.index(41), _n.index(43), _n.index(69)                    # the bishop, the quiet knight, the last check
KEYS = (KEY, KEY2, KEY3)
BF, BL = LAND[43], LAND[69]

# ======== the scenes: one board from the first to the last frame ===========================================================================
SC = 1                                                  # "why?"
# the light goes out but for two pieces: (from, to, beat of the second line, piece that will move, index of its ply, the king, lines)
HUSHES = [(5, BF - .02, 6, "f3", KEY2, "g7", [("no check. no capture.", 60, 352, 97, "k"), ("just a quiet knight.", 60, 494, 106, "r")])]
hush = lambda b: next((h for h in HUSHES if h[0] <= b < h[1] + .02), None)
END = 55                                                # the voice comes in alone: "black resigned."
RESIGN = END + .8                                       # his king hits the board

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("he gave a bishop", 58, 206, 121, "k"), ("for one pawn.", 58, 344, 141, "k")]
WHY = [("why?", 50, 520, 214, "r")]
HOOK_OUT = 5
NAME_TAG = ("garry kasparov, 20 – niksic 1983", 70, 1590, 46, "k")
TAG_OUT = 8
CAPS = [                                                # first beat, last beat, lines
    (11, 16, [("now watch", 58, 334, 186, "k"), ("the king.", 54, 522, 214, "r")]),
    (16, 20, [("one threat:", 58, 336, 178, "k"), ("mate on f7.", 54, 516, 184, "r")]),
    (20, 23, [("then he gave", 58, 336, 150, "k"), ("a knight.", 54, 518, 226, "r")]),
    (23, 26, [("and took", 58, 334, 208, "k"), ("a rook.", 54, 518, 270, "r")]),
    (26, 30, [("four moves", 58, 336, 178, "k"), ("later.", 54, 520, 260, "r")]),
    (30, 33, [("now black makes", 58, 330, 120, "k"), ("a mistake.", 54, 518, 200, "r")]),
    (33, 36, [("black’s king", 58, 336, 160, "k"), ("is driven out.", 54, 512, 154, "r")]),
    (36, 40, [("now every white move", 58, 330, 92, "k"), ("is a check.", 54, 518, 200, "r")]),
    (40, 43, [("even a pawn", 58, 336, 158, "k"), ("gives check.", 54, 518, 176, "r")]),
    (43, 48, [("step by step", 58, 336, 158, "k"), ("into white’s camp.", 58, 492, 114, "r")]),
    (52, END, [("every answer", 58, 336, 148, "k"), ("leads to mate.", 54, 512, 148, "r")])]
HELD = (END,)                                           # captions that are not thrown out
BLOW = [(BF, "22.Ne5!", 44, 430, 262, "r"), (BL, "35.Qb3+", 44, 430, 244, "r")]
BLOW_OUT = {BF: 3, BL: 4}
RESIGNED = [("black", 52, 290, 256, "k"), ("resigned.", 50, 500, 236, "r")]
SIGN = ("CamefromXegave", 70, 1590, 44, "k")
SIGN_IN = 57

# ======== red squares: (square, from beat, to beat, strength): the walk of the king, step by step =============================================
STEPS = [("g8", 2), ("g7", 2), ("f8", 14), ("f7", 26), ("e6", 34), ("f5", 38), ("f4", 42), ("f3", 46)]       # f7: 28...Kf7, one of the moves that are not shown
RED = [("g7", KB, 2, 1)] + [(q, b, 99, .72) for q, b in STEPS] + [("f3", BL, 99, 1)]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
G7 = ((6.0, 2.05), 1.75, .03, "hit")                    # the picture of the first frame, and of the last: they meet when the film loops
OPEN = (2.1, 3.2)                                       # the first close-up ends, with the king on g7
EVENTS = [
    (B0 - 2, B0 - 1, *OPEN, *G7),                                        # 21.Bxg7 Kxg7
    (BF - 1.2, BF, 10.4, 11.4, (4.9, 2.9), 1.60, -.03, "hit"),           # 22.Ne5 Rfd8
    (16, 16, 20, 20, (4.6, 0), 1.10, .0, "cut top"),                     # Qf5 f6
    (23, 23, 26, 26, (3.4, 0), 1.10, .0, "cut top"),                     # Rxd7
    (36, 36, 40, 40, (4.75, 0), 1.10, .0, "cut top"),                    # Qg8+ Kf5
    (43, 43, 46.9, 48, (4.6, 0), 1.10, .0, "cut top"),                   # Rd4+ Kf3
    (BL - .02, BL, 51.4, 52, (3.6, 5.3), 1.42, .03, "hit"),              # 35.Qb3+
    (59.9, B1, 99, 99.5, *G7),
]
PUSH = [(B0, 5, .99, 1.01), (5, BF, .985, 1.05), (BF, 16, .985, 1.01), (16, 20, .985, 1.015), (20, 23, .985, 1.02), (23, 26, .985, 1.02), (26, 30, .985, 1.02), (30, 33, .985, 1.015),
        (33, 36, .985, 1.02), (36, 40, .985, 1.02), (40, 43, .985, 1.02), (43, BL, .985, 1.03), (BL, END, .985, 1.03), (END, 99, .985, 1.02)]
PUNCH = dict(move=.017, take=.036, key=.09)              # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., key=26.)                # the same in px


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {KB, BF, BL, HUSHES[0][0], JUMP[1], END})


def game():
    """the plies on the board, in order"""
    import chess
    import chess.pgn
    b, out = (g := chess.pgn.read_game(open(PGN))).board(), []
    for i, m in enumerate(g.mainline_moves(), 1):
        assert m in b.legal_moves
        p, cap = b.piece_at(m.from_square), m.to_square if b.is_capture(m) else None
        before, san = {s: q.symbol() for s, q in b.piece_map().items()}, b.san(m)
        b.push(m)
        if i in LAND:
            out.append(dict(ply=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=None, before=before, var=False,
                            after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), king=b.king(b.turn), land=LAND[i]))
    return out, b


if __name__ == "__main__":
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']} {t_of(m['land']):.2f}" for m in game()[0]))
