"""two-fools: every time in the film, in beats of the song, and the game itself.

Beat k of "Fools on Parade" is at 0.042 + k x 0.3335 s (steepest attacks of four bands, check.py measures it again); three beats are a bar.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/two-fools"
PGN = ROOT / "edits/games/schulder-boden-1853.pgn"
SONG = ROOT / "music_in/fools-on-parade.mp3"
FPS, W, H, NF = 30, 1080, 1920, 477
DUR = NF / FPS
SQ, BX, BY = 126.0, 36.0, 648.0                         # board: square size, left and top edge on screen at zoom 1
T, P0 = .3335, .042


def t_of(b):
    return P0 + b * T


def b_of(t):
    return (t - P0) / T


# ---- landings: one move on every beat, then the three moves of the end --------------------------------------------------------
LAND = [6 + i for i in range(27)] + [36, 39, 42]
QUEEN, OPEN, MATE = 27, 28, 29                          # plies 14...Qxc3+, 15.bxc3, 15...Ba3#
FOOL1 = 23                                              # 12...Bf5
DARK = (32.86, 36.0)                                    # the light goes out, all pieces freeze
DOWN = (4.85, 5.95)                                     # whip from the two bishops down to the board
FALL = (43.8, 44.7)                                     # the white king tips over
UP = (45.3, 46.25)                                     # and back up to the bishops: the first frame follows the last one
# ---- words: (first beat, last beat, lines), a line = (baseline, height of its tall letters, [(words, red)]) --------------------------------
WORDS = [
    (-1, 8.6, [(330, 132, [("in french, the bishop", 0)]), (546, 156, [("is called ", 0), ("the fool.", 1)])]),
    (13.0, 17.3, [(338, 182, [("nobody", 0)]), (552, 156, [("feared ", 0), ("them.", 1)])]),
    (33.15, 38.9, [(330, 150, [("he gave away", 0)]), (552, 176, [("his queen.", 1)])]),
    (42.0, 99, [(360, 132, [("two fools.", 0)]), (570, 180, [("mate.", 1)])]),
]
SMALL = (43.2, 99, 197, 48, "boden\u2019s mate   /   CamefromXegave")                 # sources disagree on year and place, so neither is shown
DUO = (-24, 63)                                         # frames of the picture of the two bishops, counted from the loop point


def game():
    import chess
    import chess.pgn
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), []
    for i, m in enumerate(g.mainline_moves()):
        p = b.piece_at(m.from_square)
        cap = None
        if b.is_capture(m):
            cap = m.to_square if not b.is_en_passant(m) else chess.square(chess.square_file(m.to_square), chess.square_rank(m.from_square))
        rook = None
        if b.is_castling(m):
            r = chess.square_rank(m.from_square)
            k = chess.square_file(m.to_square) == 6
            rook = (chess.square(7 if k else 0, r), chess.square(5 if k else 3, r))
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san = b.san(m)
        b.push(m)
        out.append(dict(i=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=rook, before=before,
                        after={s: q.symbol() for s, q in b.piece_map().items()}, land=LAND[i]))
    return out, b


if __name__ == "__main__":
    for m in game()[0]:
        print(f"{m['i'] + 1:2d} {m['i'] // 2 + 1}{'.' if m['i'] % 2 == 0 else '...'}{m['san']:7s} beat {m['land']:4.0f} t {t_of(m['land']):6.2f}")
