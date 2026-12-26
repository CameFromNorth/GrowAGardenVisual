"""last-pawn: every time in the edit, in beats of the song, and the game itself.

Beat k of "I Will Survive" is at 21.538 + k x 0.49180 s (122 bpm, constant from the first drum on; fitted on the kicks 22-72 s).
Only the voice before k = 0.  Index i of the game lands on k = 1 + i up to 31.Na4 (k = 61); 31...Rxb2 waits for k = 64, the title line.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/last-pawn"
PGN = ROOT / "edits/games/ortueta-sanz-1933.pgn"
SONG = ROOT / "music_in/i-will-survive.mp3"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 40.0, 612.0                         # board: square size, left and top edge on screen
T, P0 = 60 / 122, 21.538
SONG_IN = 18.475                                        # a gap of the voice before the line that leads to the drums
B0 = (SONG_IN - P0) / T
B1 = 96.0
NF = round((B1 - B0) * T * FPS)
DUR = NF / FPS


def t_of(b):
    return (b - B0) * T


def b_of(t):
    return B0 + t / T


def f_of(b):
    return t_of(b) * FPS


# ---- landings ---------------------------------------------------------------------------------------------------------------
LAND = [1.0 + i for i in range(61)]                     # 1.e4 on the second beat of the drums ... 31.Na4 on 61
LAND += [64, 66, 69, 71, 74, 76, 77, 78, 81]            # Rxb2 | Nxb2 | c3 | Rxb6 | c4 | Rb4 | a5 | Nxc4 | c2
HERO = {0: "d7", 3: "d5", 55: "c4", 63: "c3", 69: "c2"}  # where the pawn we follow stands from that index on
GREAT = {61: "!!", 63: "!", 65: "!!", 67: "!", 69: "!!"}
# ---- pictures: (first beat, last beat).  A death starts on the blow, the piece meets the floor one beat later ---------------------------
PICS = dict(Hook=(B0, 0.0), Rook=(66.0, 68.5), Bishop=(71.0, 73.5), Brother=(78.0, 80.5), End=(87.0, B1))
LAST = [-5.49, -4.80, -4.12]                            # the first second: the three flames go out, on the notes of the voice
BACK = [95.35, 95.55, 95.75]                            # the last one: his crown gives them their fire back, and the poem starts again
RESIGN = 84.0
CROWN = (88.6, 91.6, 94.45, 95.75)                        # the flame starts to grow, is a crown, starts to sink, is small again
FIRE = [1.0, 1.22, 1.44, 1.70]                          # size of the pawn's flame: at first, then with the light of one, two, three others
GIFT = [68.0, 73.0, 80.0]                               # the beats on which their light reaches him
PHRASES = [(8.0, 1), (24.0, -1), (32.0, 1), (47.7, -1), (57.3, 1)]        # gusts of wind over the board: beat, direction
SWEEPS = [(11.55, 1.7, "king", 820, 230), (13.6, 1.3, "pawn", 200, 640), (24.6, 1.7, "king", 640, 160), (29.75, 1.5, "rook", 260, 700), (32.6, 1.6, "queen", 330, 850), (46.3, 1.5, "rook", 520, 190)]
#         shadows that pass over the wall: beat, length in beats, piece, from x, to x (both sides castle, the rook, the queen, the rook on f7)


def game():
    import chess
    import chess.pgn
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
                        after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), land=LAND[i], alive=len(b.piece_map())))
    return out, b


if __name__ == "__main__":
    g, b = game()
    assert len(g) == len(LAND) == 70
    assert all(x < y for x, y in zip(LAND, LAND[1:]))
    print("dur %.3f s, %d frames, song from %.3f, first beat %.3f" % (DUR, NF, SONG_IN, B0), b.fen())
    print("alive at the end", g[-1]["alive"], "captures", sum(m["cap"] is not None for m in g))
