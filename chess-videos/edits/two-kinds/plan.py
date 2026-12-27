"""two-kinds: every time in the edit, in beats of the song, and the game itself.

Beat n of "Stress Relief (sped up)" is at 0.059 + n x 0.38842 s: measured on the kicks of this stretch (beats.py); edits/queen-for-king used 0.085, 26 ms late here.
The cut runs from beat 363 to the real end of the song: the last chord comes on beat 468 and rings out.
Kick on the even beats, snare on the odd ones; every move lands on an even beat, two beats (0.777 s) apart.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLUG = "two-kinds"
BUILD = ROOT / "build/edits/two-kinds"
PGN = ROOT / "edits/games/tal-hecht-1962.pgn"
SONG = ROOT / "music_in/stress-relief-sped-up.mp3"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 40.0, 612.0                         # board: square size, left and top edge on screen
T, P0 = .38842, .059
B0 = 363
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
SONG_IN = P0 + B0 * T - LEAD
NF = 1256
DUR = NF / FPS
B1 = B0 + (DUR - LEAD) / T


def t_of(b):
    return LEAD + (b - B0) * T


def b_of(t):
    return B0 + (t - LEAD) / T


def f_of(b):
    return t_of(b) * FPS


# ---- the game: every ply from 11.e4 to 26.Bxa6, one every two beats; the only pause (six beats more) holds the line that was not played ------
FIRST, LASTP = 20, 50
LAND = [384 + 2 * i for i in range(21)]                 # 11.e4 ... 19.exf6 on 416, 19...bxa4 on 418 ... 21.Bf5 on 424
LAND += [436 + 2 * i for i in range(10)]                # 21...Nxh4, 22.Bxe6 on 438 ... 26.Bxa6 on 454
IX = dict(pawn=5, castle=10, nc4=12, exf6=16, gone=17, bf5=20, nxh4=21, back=22, nd6=23, bc4=26, bxa6=30)
KEY, TAKEN, BACK = 416, 418, 438
GHOST = [428, 430]                                      # not played: 21...Qxf5 22.Nd6+
RESIGN = 457.9
# ---- pictures: column (his title), board, blackboard, board, clock ----------------------------------------------------------------
C0, C2, C3, C4, C5, C6 = 370.3, 380.4, 425.2, 434.8, 455.4, 469.6
HOOK = (B0, C0)
HIT = 375                                               # the king hits the floor
# The two later pictures were rendered on an older clock: the column between its beats 382.3 and 390.9 with the hit on 387; after the
# fall that picture now runs at .62 of its speed.  The clock picture keeps its own beats.
THRONE = (382.3, 390.9)
LAST = (C5, C6)


def throne_frame(i):
    """frame of the film -> (fractional) frame of the rendered column picture"""
    b = b_of(i / FPS)
    q = 387 + (b - HIT) if b < HIT + 1.4 else 388.4 + (b - HIT - 1.4) * .62
    return max(f_of(THRONE[0]) + .5, min(q_max(), f_of(q)))


def q_max():
    return f_of(THRONE[1])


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
        if FIRST <= i <= LASTP:
            out.append(dict(i=len(out), ply=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=rook, before=before,
                            after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), land=LAND[len(out)]))
    return out, b


def label(m):
    return f"{m['ply'] // 2 + 1}{'.' if m['ply'] % 2 == 0 else '...'}{m['san']}"


if __name__ == "__main__":
    g, b = game()
    assert len(g) == len(LAND) == 31
    print("dur %.3f s, %d frames, song %.3f - %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR), b.fen())
    for m in g:
        print(f"{m['i']:2d} {label(m):9s} beat {m['land']:6.1f} t {t_of(m['land']):6.2f} frame {f_of(m['land']):7.1f}")
