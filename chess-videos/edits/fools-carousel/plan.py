"""fools-carousel: every time in the film, in beats of the song (beat k at 0.042 + 0.3335 k s), and the game itself."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/fools-carousel"
PGN = ROOT / "edits/games/nn-greco-1620.pgn"
SONG = ROOT / "music_in/fools-on-parade.mp3"
FPS, W, H, NF = 30, 1080, 1920, 477
DUR = NF / FPS
T, P0 = .3335, .042
t_of = lambda b: P0 + b * T
b_of = lambda t: (t - P0) / T

LAND = [4 + i for i in range(23)] + [30, 33, 36]
QUEEN, SHUT, MATE = 23, 24, 25                          # plies 12...Qg1+, 13.Nxg1, 13...Nf2#
DARK, FALL = 26.5, 40.6


def game():
    import chess
    import chess.pgn
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), []
    for i, m in enumerate(g.mainline_moves()):
        p = b.piece_at(m.from_square)
        cap = m.to_square if b.is_capture(m) else None  # no en passant in this game
        rook = None
        if b.is_castling(m):
            r, k = chess.square_rank(m.from_square), chess.square_file(m.to_square) == 6
            rook = (chess.square(7 if k else 0, r), chess.square(5 if k else 3, r))
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san = b.san(m)
        b.push(m)
        out.append(dict(i=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=rook, before=before,
                        after={s: q.symbol() for s, q in b.piece_map().items()}, land=LAND[i]))
    return out, b
