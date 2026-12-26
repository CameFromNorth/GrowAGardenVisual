"""pride-and-sorrow: every time in the edit, and the game itself.

A step (b) is half a beat of "Space Song (sped up)", about 0.3697 s; the beats of the song (kick / snare) are the EVEN steps, 0.739 s apart.
BEATS are measured (beats.py).  Step 0 = 145.784 s, first chord of a phrase; step 56 = 166.495 s, the chorus; step 120 = 190.149 s, end of the chorus.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SLUG = "pride-and-sorrow"
BUILD = ROOT / "build/edits/pride-and-sorrow"
QFK = ROOT / "build/edits/queen-for-king"               # read only: piece meshes, board sprites, the queen's portrait
PGN = ROOT / "edits/games/paulsen-morphy-1857.pgn"
SONG = ROOT / "music_in/space-song-sped-up.mp3"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 40.0, 612.0                         # board: square size, left and top edge on screen
BEATS = np.array([
    145.784, 146.528, 147.271, 148.009, 148.747, 149.483, 150.227, 150.966, 151.703, 152.444, 153.179, 153.917, 154.661, 155.407, 156.137, 156.894,
    157.616, 158.360, 159.103, 159.827, 160.574, 161.313, 162.054, 162.798, 163.532, 164.272, 165.008, 165.751, 166.495, 167.233, 167.970, 168.715,
    169.460, 170.196, 170.932, 171.661, 172.407, 173.154, 173.885, 174.625, 175.363, 176.095, 176.838, 177.593, 178.334, 179.074, 179.816, 180.561,
    181.279, 182.014, 182.756, 183.514, 184.243, 184.988, 185.718, 186.461, 187.197, 187.938, 188.674, 189.420, 190.149])
B0, B1 = 0, 120
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
SONG_IN = float(BEATS[0]) - LEAD
T = float(BEATS[-1] - BEATS[0]) / B1
NF = round(B1 * T * FPS)
DUR = NF / FPS
_x, _y = np.arange(len(BEATS)) * 2.0, BEATS - SONG_IN


def t_of(b):
    return float(np.interp(b, _x, _y)) if 0 <= b <= B1 else LEAD + b * T


def b_of(t):
    return float(np.interp(t, _y, _x)) if _y[0] <= t <= _y[-1] else (t - LEAD) / T


def f_of(b):
    return t_of(b) * FPS


# ---- landings: ply -> step ------------------------------------------------------------------------------------------------------
P0, P1 = 16, 52                                         # shown: 8...b5 to 26...Re2
LAND = {16: 10, 17: 12, 18: 14}                         # 8...b5  9.Be2 Nxe4
LAND.update({19 + i: 24 + 2 * i for i in range(15)})    # 10.Nxe4 ... 17.Qa6 on 52, then one beat of nothing
LAND[34] = 56                                           # 17...Qxf3 on the first note of the chorus
LAND.update({35 + i: 66 + 2 * i for i in range(18)})    # 18.gxf3 ... 25...Bxf1 on 96, 26.Rxf1 Re2 on 100
KEY = 56
ply = lambda p: p - P0                                  # index in the list of moves
KEYI = ply(34)
# ---- pictures: (first step with the picture on screen, last) -----------------------------------------------------------------------
C1, C2, C3, C4, C5, C6, C7, C8 = 9.2, 15.2, 23.0, 57.3, 65.0, 102.0, 106.8, 119.1
HOOK, OFFICE, QUEEN, FALL, LAST = (0, C1 + .1), (C2 - .1, C3 + .1), (C4, C5), (C6, C7), (C7 - .1, C8 + .1)
BOARDS = ((C1, C2), (C3, C4), (C5, C6))
CRASH = 104                                             # the white king hits the floor


def game():
    import chess
    import chess.pgn                                    # not in the environment that renders the 3D pictures
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), []
    for n, m in enumerate(g.mainline_moves(), 1):
        assert m in b.legal_moves
        p, cap, rook = b.piece_at(m.from_square), None, None
        assert not b.is_en_passant(m)
        if b.is_capture(m):
            cap = m.to_square
        if b.is_castling(m):
            r = chess.square_rank(m.from_square)
            rook = (chess.square(7, r), chess.square(5, r)) if chess.square_file(m.to_square) == 6 else (chess.square(0, r), chess.square(3, r))
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san = b.san(m)
        b.push(m)
        if P0 <= n <= P1:
            out.append(dict(i=n - P0, ply=n, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=rook, before=before,
                            after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), land=LAND[n]))
        if n == P1:
            break
    return out, b


if __name__ == "__main__":
    g, b = game()
    print("dur %.3f s, %d frames, song %.3f-%.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR), b.fen())
    for m in g:
        print(f"{m['ply']:2d} {(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']:7s} step {m['land']:4d} t {t_of(m['land']):6.3f} frame {f_of(m['land']):7.1f}")
