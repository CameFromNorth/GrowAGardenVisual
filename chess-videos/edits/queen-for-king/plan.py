"""queen-for-king: every time in the edit, in beats of the song, and the game itself.

Beat n of "Stress Relief (sped up)" is at 0.085 + n x 0.38842 s (checked on every beat 88-211: the attacks sit +3 ms on average).
The cut runs from beat 88 to beat 208: both are phrase starts, and the last phrase has the chords of the first one.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/queen-for-king"
PGN = ROOT / "edits/games/letelier-fischer-1960.pgn"
SONG = ROOT / "music_in/stress-relief-sped-up.mp3"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 40.0, 612.0                         # board: square size, left and top edge on screen
T, P0 = .38842, .085
B0, B1 = 88, 208
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
NF = round((B1 - B0) * T * FPS)
DUR = NF / FPS
SONG_IN = P0 + B0 * T - LEAD


def t_of(b):
    return LEAD + (b - B0) * T


def b_of(t):
    return B0 + (t - LEAD) / T


def f_of(b):
    return t_of(b) * FPS


# ---- landings -------------------------------------------------------------------------------------------------------------
LAND = [97 + i for i in range(8)]                       # 1.d4 ... 4...O-O: the ordinary King's Indian moves, one per beat
LAND += [112.5 + 1.5 * i for i in range(38)]            # 5.e5 on 112.5 ... 15...exf3 on 144 (chorus) ... 23...Qxf4+ on 168
KEY = 168
GHOST = [184, 186]                                      # not played: 24.Kxf4 Bh6#; the king takes on the first beat of a phrase
# cuts after the sacrifice: her portrait and "white resigned" -> the blackboard -> the evening -> the first frame again
C1, C2, C3 = 180.5, 191.95, 207.0
# ---- pictures: (first beat with the picture on screen, last) ----------------------------------------------------------------
HOOK = (88, 96.4)
MOTHER = (105.1, 111.6)
QUEEN = (169.35, 180.5)
LAST = (191.9, 207.1)


def game():
    import chess
    import chess.pgn                                    # not in the environment that renders the 3D pictures
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), []
    for i, m in enumerate(g.mainline_moves()):
        assert m in b.legal_moves
        p, cap, rook = b.piece_at(m.from_square), None, None
        if b.is_en_passant(m):
            cap = chess.square(chess.square_file(m.to_square), chess.square_rank(m.from_square))
        elif b.is_capture(m):
            cap = m.to_square
        if b.is_castling(m):
            r = chess.square_rank(m.from_square)
            rook = (chess.square(7, r), chess.square(5, r)) if chess.square_file(m.to_square) == 6 else (chess.square(0, r), chess.square(3, r))
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san = b.san(m)
        b.push(m)
        out.append(dict(i=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=rook, before=before,
                        after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), land=LAND[i]))
    return out, b


if __name__ == "__main__":
    g, b = game()
    assert len(g) == len(LAND) == 46
    assert all(x < y for x, y in zip(LAND, LAND[1:]))
    print("dur %.3f s, %d frames, song from %.3f" % (DUR, NF, SONG_IN), b.fen())
    for m in g:
        print(f"{m['i']:2d} {m['i'] // 2 + 1}{'.' if m['i'] % 2 == 0 else '...'}{m['san']:7s} beat {m['land']:6.1f} t {t_of(m['land']):6.2f} frame {f_of(m['land']):7.1f}")
