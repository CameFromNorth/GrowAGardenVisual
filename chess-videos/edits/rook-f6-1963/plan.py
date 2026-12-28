"""rook-f6-1963 as data: measured beats of the song, game, story lines, camera.  One step = one beat; KB = 19.Rf6, in the air on the first frame."""
from pathlib import Path

import numpy as np

SLUG = NAME = "rook-f6-1963"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/fischer-benko-1963.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 117.0, 72.0, 600.0                         # board: square size, left and top edge on screen

# ======== the song: The Perfect Girl; the last sung/played stretch of the band, to the bar where everything stops =============================
# Machine-played, 129.00 bpm (beats.py): beat n lies at ZERO + n * BEAT seconds.  A bass drum on every beat, the snare on the even beats,
# bars begin on 7, 11, 15, ... 67, 71.  Beat 70 (172.60 s) is the last drum; on beat 71 (173.07 s) the band stops dead and rings out;
# at 173.98 s a keyboard comes in alone.  The film ends before it, in the quietest moment.
SONG = ROOT / "music_in/the-perfect-girl.mp3"
BEAT = T = 60 / 129.0
ZERO = 140.044
KB, END, FALL = 11, 67, 70
SONG_IN, SONG_OUT = ZERO + KB * BEAT - .13, 173.86
t_of = lambda b: ZERO + b * BEAT - SONG_IN              # seconds of the film
b_of = lambda t: (t + SONG_IN - ZERO) / BEAT
f_of = lambda b: t_of(b) * FPS
NF = int((SONG_OUT - SONG_IN) * FPS)
DUR = NF / FPS
B0, B1 = b_of(0), b_of(DUR)

# ======== the game, in pieces: (beat of the cut, ply of the game it starts after, [(san, beat of the landing)], not played?) ================
SEGS = [
    (-99, 36, [("Rf6", KB)], False),
    (18, 36, [("e5", 20), ("f5", 23)], True),
    (26, 36, [("Rf6", 27)], False),                     # the same move once more, now that one knows what it is for
    (32, 37, [("Bxf6", 34), ("e5", 36), ("h6", 38), ("Qxh6+", 40), ("Kg8", 42), ("Qh7#", 44)], True),
    (46, 37, [("Kg8", 47), ("e5", 49), ("h6", 51), ("Ne2", 55)], False),
    (57, 41, [("Nb5", 59), ("Qf5", 61), ("Bxf6", 63), ("Qh7#", 65)], True),
    (END, 41, [], False)]
KEY_BEATS = (KB, 27, 55, 65)                            # the moves that shake the picture most
LOSER = "k"
RESIGN = FALL                                           # his king hits the board, on the last drum
SC = 13                                                 # "why?"
# the light goes out but for two pieces: (from, to, beat of the second line, square of the piece that will move, the king, lines)
HUSHES = [(52, 55 - .02, 53, "c3", "g8", [("no check. no capture.", 58, 352, 100, "k"), ("just one quiet move.", 58, 494, 100, "r")])]
hush = lambda b: next((h for h in HUSHES if h[0] <= b < h[1] + .02), None)

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("he put his rook", 56, 226, 138, "k"), ("where it could be taken.", 58, 352, 94, "k")]
WHY = [("why?", 50, 556, 250, "r")]
HOOK_OUT = 15
NAME_TAG = ("bobby fischer, 20 – new york 1963", 70, 1590, 46, "k")
TAG_OUT = 18
CAPS = [                                                # first beat, last beat, lines
    (15, 18, [("watch", 58, 328, 226, "k"), ("this pawn.", 54, 520, 200, "r")]),
    (18, 23, [("without that move:", 58, 330, 114, "k"), ("a line to h7.", 54, 512, 172, "r")]),
    (23, 26, [("one pawn", 58, 326, 200, "k"), ("closes it.", 54, 526, 226, "r")]),
    (29, 32, [("now that pawn", 58, 330, 142, "k"), ("can’t move.", 54, 516, 184, "r")]),
    (32, 36, [("and if black", 58, 336, 176, "k"), ("takes it?", 54, 530, 228, "r")]),
    (36, 44, [("the line", 58, 326, 232, "k"), ("is open.", 54, 524, 230, "r")]),
    (46, 49, [("so black", 58, 336, 224, "k"), ("steps aside.", 54, 516, 176, "r")]),
    (49, 52, [("the same line", 58, 330, 150, "k"), ("opens again.", 54, 514, 166, "r")]),
    (57, END, [("save the knight,", 58, 330, 132, "k"), ("lose the king.", 54, 514, 156, "r")])]
HELD = (END, 44)                                        # captions that are not thrown out
TAGS = {18: [("not played", 118, 1500, 66, "r"), ("19.e5 f5", 120, 1552, 48, "k"), ("the game is level", 120, 1598, 42, "k")],
        32: [("not played", 118, 1500, 66, "r"), ("19...Bxf6 20.e5 h6 21.Qxh6+ Kg8 22.Qh7#", 120, 1552, 43, "k"), ("nothing stops the mate any more", 120, 1598, 42, "k")],
        57: [("not played", 118, 1500, 66, "r"), ("21...Nb5 22.Qf5 Bxf6 23.Qh7#", 120, 1552, 46, "k"), ("leave it there, and white wins it", 120, 1598, 42, "k")]}
BLOW = [(27, "19.Rf6!!", 44, 430, 262, "r", 2.0), (44, "mate.", 44, 430, 330, "r", 2.0), (55, "21.Ne2", 44, 430, 290, "r", 2.0)]
RESIGNED = [("black", 52, 304, 246, "k"), ("resigned.", 50, 510, 232, "r")]
SIGN = ("CamefromXegave", 70, 1590, 44, "k")
SIGN_IN = 69

# ======== red squares: (square, from beat, to beat, strength): the pawn, the rook, the line of the bishop to h7 =================================
LINE_ = ("e4", "f5", "g6", "h7")
RED = [("f6", KB, 15, 1), ("f7", 15, 17.9, 1)]
RED += [(q, 20, 22.95, .72) for q in LINE_[:3]] + [("h7", 20, 22.95, 1), ("e4", 23, 25.9, .72), ("f5", 23, 25.9, 1)]
RED += [("f6", 27, 31.9, 1), ("f7", 29, 31.9, .72)]
RED += [(q, 36, 45.9, .72) for q in LINE_[:3]] + [("h7", 36, 45.9, 1)]
RED += [(q, 49, 56.9, .72) for q in LINE_[:3]] + [("h7", 49, 56.9, 1)]
RED += [(q, 57, 66.9, .72) for q in LINE_[:3]] + [("h7", 57, 66.9, 1)]
RED += [("f6", END, 99, 1)] + [(q, END, 99, .72) for q in LINE_]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
F6 = ((5.3, 1.9), 1.75, .03, "hit")                     # the picture of the first frame, and of the last: they meet when the film loops
SMALL = ((4.0, 0), .80, .0, "cut top")                  # what was not played: smaller, room for its label
EVENTS = [
    (B0 - 2, B0 - 1, 13.6, 14.9, *F6),
    (18, 18, 26, 26, *SMALL),
    (26, 27, 28.6, 29.8, (5.3, 1.9), 1.65, -.03, "hit"),
    (32, 32, 46, 46, *SMALL),
    (46, 46, 52, 52, (4.75, 0), 1.15, .0, "cut top"),
    (54, 55, 56.5, 57, (4.6, 5.5), 1.55, .03, "hit"),
    (57, 57, END, END, *SMALL),
    (71, B1, 99, 99.5, *F6),
]
PUSH = [(B0, 18, .99, 1.01), (18, 26, .985, 1.015), (26, 32, .985, 1.02), (32, 46, .98, 1.02), (46, 52, .985, 1.015), (52, 55, .985, 1.05), (55, 57, .985, 1.0), (57, END, .985, 1.02),
        (END, 99, .985, 1.02)]
PUNCH = dict(move=.017, take=.036, key=.09)              # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., key=26.)                # the same in px
SLIPS = ((SC, 26), (KB, 46), (27, 46), (44, 30), (55, 40), (65, 30), (END, 36), (FALL, 26))                                     # the whole picture jumps, px
FLASH = ((SC, .30, .30), (KB, .95, .45), (23, .30, .30), (27, .75, .45), (44, .50, .40), (55, .75, .45), (65, .40, .3), (END, .60, .40), (FALL, .45, .30))    # beat, strength, length


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {27, 55} | {h[0] for h in HUSHES} | {s[0] for s in SEGS[1:]})


def game():
    """the plies on the board, in order, each with the number of its piece of the story -> plies, first position of every piece, final position"""
    import chess
    import chess.pgn

    show = lambda b: {s: q.symbol() for s, q in b.piece_map().items()}
    at = [(b := chess.pgn.read_game(open(PGN)).board()).copy()]
    for m in chess.pgn.read_game(open(PGN)).mainline_moves():
        b.push(m)
        at.append(b.copy())
    out, base = [], []
    for n, (_, start, moves, var) in enumerate(SEGS):
        b = at[start].copy()
        base.append(show(b))
        for san, land in moves:
            m = b.parse_san(san)
            assert b.san(m) == san
            p, cap, before = b.piece_at(m.from_square), m.to_square if b.is_capture(m) else None, show(b)
            b.push(m)
            out.append(dict(ply=b.ply(), san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=None, before=before, var=var, seg=n, after=show(b), check=b.is_check(), land=land))
            if not var:
                assert b.fen() == at[b.ply()].fen()
    return out, base, at[-1]


if __name__ == "__main__":
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']}{' (not played)' if m['var'] else ''} {t_of(m['land']):.2f}" for m in game()[0]))
