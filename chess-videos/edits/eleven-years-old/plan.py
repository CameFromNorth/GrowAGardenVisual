"""eleven-years-old: every time in the edit, in beats of the song, and the game itself.

The song (High Hopes, sped up) was played by hand, so the beats are a measured table (beats.py), not a grid.  One step = an eighth, about 0.333 s;
the main beat is every ODD one, 21 + 8n the first of a bar.  21 (125.145 s): full drums; 29 (127.808 s) is the blow on which the drums stop and the voice stays; 57 (137.121 s) they come back; 101 (151.754 s) is the
strongest bass blow; 121-124 the drums are out again; 125 (159.698 s) they come back; 157 (170.366 s) is the last chord of the song, which rings out by itself.
"""
from pathlib import Path

import numpy as np

SLUG = "eleven-years-old"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
MODEL = ROOT / "build/edits/queen-for-king"              # meshes and board sprites of the model film, only read
PGN = ROOT / "edits/games/gukesh-ding-2024-g11.pgn"
SONG = ROOT / "music_in/high-hopes-sped-up.mp3"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 52.0, 640.0                         # board: square size, left and top edge on screen
FIRST = 20
BEATS = np.array([                                      # seconds of the song, beats 20, 21, ...
    124.800, 125.145, 125.471, 125.813, 126.146, 126.486, 126.811, 127.133,
    127.468, 127.808, 128.146, 128.496, 128.828, 129.144, 129.473, 129.813, 130.143, 130.470, 130.798, 131.133, 131.471,
    131.807, 132.147, 132.483, 132.810, 133.138, 133.459, 133.813, 134.140, 134.464, 134.798, 135.136, 135.463, 135.793,
    136.132, 136.475, 136.805, 137.121, 137.450, 137.791, 138.122, 138.462, 138.788, 139.121, 139.468, 139.810, 140.135,
    140.446, 140.772, 141.104, 141.449, 141.776, 142.109, 142.444, 142.770, 143.094, 143.420, 143.756, 144.089, 144.425,
    144.763, 145.106, 145.435, 145.760, 146.095, 146.425, 146.764, 147.107, 147.434, 147.773, 148.095, 148.414, 148.744,
    149.069, 149.416, 149.754, 150.095, 150.433, 150.750, 151.093, 151.432, 151.754, 152.078, 152.415, 152.734, 153.061,
    153.415, 153.759, 154.100, 154.425, 154.753, 155.082, 155.416, 155.741, 156.077, 156.415, 156.742, 157.084, 157.421,
    157.751, 158.072, 158.396, 158.739, 159.054, 159.367, 159.698, 160.058, 160.400, 160.734, 161.067, 161.400, 161.729,
    162.053, 162.397, 162.734, 163.077, 163.412, 163.743, 164.082, 164.401, 164.727, 165.059, 165.393, 165.727, 166.054,
    166.395, 166.719, 167.051, 167.384, 167.708, 168.048, 168.380, 168.705, 169.028, 169.363, 169.718, 170.042, 170.366,
])
BEATS = np.concatenate([BEATS, BEATS[-1] + .3328 * np.arange(1, 13)])      # after the last chord only a clock
_i = np.arange(len(BEATS)) + FIRST
T = .3328                                               # mean length of a beat
B0 = 21
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
SONG_IN = float(BEATS[B0 - FIRST]) - LEAD
SONG_OUT = 171.62                                       # the last chord has rung down by about 20 dB (171.0 s) to 33 dB
NF = round((SONG_OUT - SONG_IN) * FPS)
DUR = NF / FPS


def t_of(b):
    return float(np.interp(b, _i, BEATS)) - SONG_IN


def b_of(t):
    return float(np.interp(t + SONG_IN, BEATS, _i))


def f_of(b):
    return t_of(b) * FPS


B1 = b_of(DUR)
# ---- landings: every one on a main (odd) beat, two eighths apart = .665 s ------------------------------------------------------
START = 19                                              # the film begins with ply 20, 10...Nbd7; from there every move is shown
LAND = [35 + 2 * i for i in range(6)]                   # 10...Nbd7 ... 13.O-O
LAND += [63 + 2 * i for i in range(32)]                 # 13...Ne5 ... 22...Qxb6 on 99, 23.Rab1 on 101, 24.Rb5 on 105 ... 28.Rdb1 on 121, 29.Qxc6 on 125
KEY = 125
LASTPLY = len(LAND) - 1
# where the stroke itself sits more than 10 ms beside the smooth beat (measured, check.py), the piece follows the stroke
STROKE = {65: .035, 81: .014, 91: -.024}


def t_land(b):
    return t_of(b) + STROKE.get(b, 0.0)


GHOST = [139, 141]                                      # not played: 29...bxc6 30.Rxb8
C1, C2, C3 = 134.6, 146.3, 152.2                        # the light goes out (not played) -> on again (black resigns) -> the evening; the last frame meets the first
FALL = 149                                              # the black king lies on the board
# ---- pictures: (first beat with the picture on screen, last) ----------------------------------------------------------------
HOOK = (21, 30.6)
TALLY = (46.6, 61.2)
LAST = (C3, B1 + .5)


def song():
    """the whole song at 48 kHz, samples x 2 (the same decoder that measured the beats)"""
    import subprocess
    q = subprocess.run(["ffmpeg", "-v", "error", "-i", str(SONG), "-ar", "48000", "-ac", "2", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(q, np.float32).reshape(-1, 2).astype(np.float64)


def game():
    import chess
    import chess.pgn                                    # not in the environment that renders the 3D pictures
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), []
    for n, m in enumerate(g.mainline_moves()):
        assert m in b.legal_moves
        if n < START:
            b.push(m)
            continue
        i = n - START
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


if __name__ == "__main__":
    g, b = game()
    assert len(g) == len(LAND) == 38
    assert all(x < y for x, y in zip(LAND, LAND[1:]))
    print("dur %.3f s, %d frames, song from %.3f" % (DUR, NF, SONG_IN), b.fen())
    for m in g:
        print(f"{m['i']:2d} {m['ply'] // 2 + 1}{'.' if m['ply'] % 2 == 0 else '...'}{m['san']:7s} beat {m['land']:6.1f} t {t_of(m['land']):6.2f} frame {f_of(m['land']):7.1f}")
