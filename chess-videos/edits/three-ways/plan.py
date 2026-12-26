"""The film as data: the stretch of the song, the moves and the beat each one lands on, the words, the colours, the camera."""
from pathlib import Path

import chess
import chess.pgn

SLUG = "three-ways"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / "build/edits/three-ways"
PGN = ROOT / "edits/games/levitsky-marshall-1912.pgn"
FPS, W, H = 30, 1080, 1920

# ---- song: beat 0 is where the bass comes back after four beats without it ----------------------------------------------------------------
SONG = ROOT / "music_in/all-the-stars.mp3"
BEAT, HIT = .6211, 179.210
B0, B1, LEAD = -9, 21, .030                             # first and last beat of the film; the cut starts 30 ms before its beat
SONG_IN = HIT + B0 * BEAT - LEAD
NF = round((B1 - B0) * BEAT * FPS)
DUR = NF / FPS


def t_of(b):
    return (b - B0) * BEAT + LEAD


def b_of(t):
    return (t - LEAD) / BEAT + B0


# ---- the board, seen from Black's side ----------------------------------------------------------------------------------------------------
SQ, BX, BY = 116, 122, 648                              # square, left edge, top edge
BAR = (32, 62)                                          # evaluation bar: left edge, width
TEAL, AMBER, CORAL, VIOLET, WHITE = (38, 214, 190), (255, 184, 77), (255, 104, 112), (170, 146, 255), (244, 248, 248)

# ---- moves: (beat of the landing, SAN) ----------------------------------------------------------------------------------------------------
FIRST_PLY = 42                                          # 21...Rh6
REAL = [(-5, "Rh6"), (-4, "Qg5"), (-3, "Rxh3"), (-2, "Rc5"), (0, "Qg3")]
GHOSTS = [                                              # first beat, last beat, colour, header, moves, the word and its beat
    dict(on=2.5, off=6, col=AMBER, head="the h-pawn takes.", moves=[(3, "hxg3"), (4, "Ne2#")], word="mate.", at=4),
    dict(on=6, off=12, col=CORAL, head="the f-pawn takes.", moves=[(7, "fxg3"), (8, "Ne2+"), (9, "Kh1"), (10, "Rxf1#")], word="mate.", at=10),
    dict(on=12, off=18, col=VIOLET, head="the queen takes.", moves=[(13, "Qxg3"), (14, "Ne2+"), (15, "Kh1"), (16, "Nxg3+"), (17, "Kg1")], word="a piece down.", at=16)]
SLIDE = .62                                             # how long a piece travels, in beats
CUT = -6                                                # opening picture -> the moves before
END = 18                                                # back to the real position
LOOP = 20.35                                            # the arrows of the first picture come back

# ---- words: (from beat, to beat, [(text, x, baseline, size, colour)]) ---------------------------------------------------------------------
CAPS = [
    (B0, CUT, [("three ways", 46, 330, 208, TEAL), ("to take the queen.", 50, 478, 120, WHITE)]),
    (CUT, -2.12, [("breslau, 1912.", 50, 338, 146, WHITE), ("marshall plays black.", 52, 470, 102, WHITE)]),
    (-2.12, -.02, [("white attacks", 50, 330, 146, WHITE), ("the queen.", 50, 480, 170, TEAL)]),
    (0, 2.5, [("he puts her where", 50, 338, 118, WHITE), ("three can take her.", 50, 476, 112, TEAL)]),
    (END, B1 + 1, [("white", 46, 300, 206, WHITE), ("resigned.", 46, 478, 206, TEAL)])]
SIGN = "CamefromXegave"


def start():
    """position before FIRST_PLY, after checking that REAL is what the PGN has"""
    g = chess.pgn.read_game(open(PGN))
    b, mv = g.board(), list(g.mainline_moves())
    for m in mv[:FIRST_PLY - 1]:
        b.push(m)
    c = b.copy()
    for m, (_, s) in zip(mv[FIRST_PLY - 1:], REAL, strict=True):
        assert c.san(m).rstrip("+#") == s, (c.san(m), s)
        c.push(m)
    return b


def sections():
    """[(first beat, last beat, colour or None, start position, [(beat, move, san)])]"""
    b = start()
    f = b.copy()
    for _, s in REAL:
        f.push_san(s)

    def run(x, ms):
        x, out = x.copy(), []
        for bt, s in ms:
            m = x.parse_san(s)
            assert x.san(m) == s, (x.san(m), s)
            out.append((bt, m, s))
            x.push(m)
        return out
    out = [(B0, CUT, None, f, []), (CUT, GHOSTS[0]["on"], None, b, run(b, REAL))]
    out += [(g["on"], g["off"], g["col"], f, run(f, g["moves"])) for g in GHOSTS]
    return out + [(END, B1 + 1, None, f, [])]


if __name__ == "__main__":
    print("%.2f s, %d frames, song %.3f-%.3f, hit at %.2f s" % (DUR, NF, SONG_IN, SONG_IN + DUR, t_of(0)))
