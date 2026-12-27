"""birthday-queen: every time in the edit, in beats of the song, and the game itself.

Beat 0 is 103.687 s of "Another Love" (sped up), the first beat of a bar.  The beats are a measured table (bass drum and snare onsets, beats.py), about 0.406 s apart: one move on every second
beat.  A sung line ends just before beat 108 (147.74 s), the first beat of a new four bars; the film ends 0.37 s after that last blow, before the voice comes back.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SLUG = "birthday-queen"
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/carlsen-karjakin-2016-g4.pgn"
SONG = ROOT / "music_in/another-love-sped-up.mp3"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 40.0, 612.0                         # board: square size, left and top edge on screen
BEATS = np.array([
    103.687, 104.093, 104.517, 104.918, 105.330, 105.739, 106.148, 106.552, 106.967, 107.376, 107.788, 108.192, 108.610, 109.001, 109.428, 109.837,
    110.247, 110.656, 111.068, 111.474, 111.886, 112.281, 112.688, 113.114, 113.521, 113.939, 114.345, 114.757, 115.158, 115.573, 115.988, 116.391,
    116.800, 117.210, 117.622, 118.028, 118.437, 118.852, 119.262, 119.674, 120.083, 120.495, 120.902, 121.314, 121.723, 122.126, 122.530, 122.933,
    123.348, 123.755, 124.158, 124.556, 124.974, 125.383, 125.786, 126.196, 126.602, 127.011, 127.392, 127.821, 128.227, 128.631, 129.037, 129.447,
    129.853, 130.259, 130.666, 131.069, 131.478, 131.888, 132.291, 132.697, 133.107, 133.510, 133.919, 134.323, 134.717, 135.138, 135.548, 135.948,
    136.354, 136.761, 137.144, 137.579, 137.983, 138.369, 138.801, 139.199, 139.608, 140.015, 140.421, 140.827, 141.236, 141.640, 142.049, 142.453,
    142.850, 143.265, 143.677, 144.081, 144.481, 144.894, 145.300, 145.703, 146.113, 146.513, 146.917, 147.332, 147.738, 148.141, 148.533, 148.943])
_i = np.arange(len(BEATS))
T = float(np.diff(BEATS).mean())                        # mean length of a beat
B0, B1 = 0, 108.9
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
SONG_IN = float(BEATS[0]) - LEAD
R = .38842 / T                                          # queen-for-king was made on a beat of 0.388 s: its decay times, in our beats


def t_of(b):
    return float(np.interp(b, _i, BEATS)) - SONG_IN if b >= 0 else LEAD + b * T


def b_of(t):
    return float(np.interp(t + SONG_IN, BEATS, _i)) if t >= LEAD else (t - LEAD) / T


def f_of(b):
    return t_of(b) * FPS


NF = round(t_of(B1) * FPS)
DUR = NF / FPS

S = 1.53                                                # eight-years was made on a beat of 0.620 s: its decay times, in our beats

# ---- landings: the film shows the game from 34.Nb5 on, one ply on every second beat, nothing left out ----------------------------------------
SKIP = 66                                               # plies before the first one shown
LAND = list(range(18, 83, 2))                           # 34.Nb5 on 18, 42...Ra7 on 52 (no third repetition), 50.Qh6+ on 82
KEY, KEYI = 82, len(LAND) - 1                           # beat 82 (137.144 s) is the strongest blow of the stretch (beats.py)
FREE = 2                                                # the camera moves on with every landing from this ply on
GHOST = [89, 91]                                        # not played: 50...gxh6 51.Rxf7#
KNOCK = 99                                              # the black king falls on the board: "black resigned."
C1, C2, C3 = 97.6, 102.9, 108.5                         # "if black takes her" -> black resigned -> last scene -> first frame
# ---- pictures: (first beat with the picture on screen, last) ----------------------------------------------------------------
HOOK = (0, 8.8)
SISTER = (8.8, 17.1)
DARK = (87.1, C1)
FALLEN = (C1, C2)
LAST = (C2, C3)


def game():
    import chess
    import chess.pgn                                    # not in the environment that renders the 3D pictures
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), []
    for n, m in enumerate(g.mainline_moves()):
        assert m in b.legal_moves
        i = n - SKIP
        if i < 0:
            b.push(m)
            continue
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
        out.append(dict(i=i, ply=n, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=rook, before=before,
                        after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), land=LAND[i]))
    return out, b


def label(m):
    return f"{m['ply'] // 2 + 1}{'.' if m['ply'] % 2 == 0 else '...'}{m['san']}"


if __name__ == "__main__":
    g, b = game()
    assert len(g) == len(LAND) == 33
    print("dur %.3f s, %d frames, song from %.3f" % (DUR, NF, SONG_IN), b.fen())
    for m in g:
        print(f"{m['i']:2d} {label(m):10s} beat {m['land']:5.1f} t {t_of(m['land']):6.2f} frame {f_of(m['land']):7.1f}")
