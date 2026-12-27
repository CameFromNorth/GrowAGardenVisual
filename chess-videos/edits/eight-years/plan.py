"""eight-years: every time in the edit, in beats of the song, and the game itself.

Beat 0 is 184.187 s of "All the Stars".  The beats are a measured table (bass drum and snare onsets, beats.py), about 0.620 s apart: one move per beat.
The band stops together on beat 72 (228.80 s), the real end of the song; the film ends one second into its echo.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SLUG = "eight-years"
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/bernstein-capablanca-1914.pgn"
SONG = ROOT / "music_in/all-the-stars.mp3"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 40.0, 612.0                         # board: square size, left and top edge on screen
BEATS = np.array([
    184.187, 184.807, 185.428, 186.055, 186.662, 187.286, 187.907, 188.531, 189.143, 189.761, 190.388, 191.004, 191.622, 192.255, 192.864, 193.477,
    194.104, 194.722, 195.340, 195.964, 196.579, 197.213, 197.819, 198.458, 199.061, 199.662, 200.298, 200.901, 201.534, 202.141, 202.779, 203.380,
    204.016, 204.622, 205.258, 205.862, 206.508, 207.101, 207.740, 208.340, 208.976, 209.580, 210.218, 210.822, 211.455, 212.058, 212.697, 213.301,
    213.936, 214.540, 215.173, 215.794, 216.409, 217.010, 217.654, 218.258, 218.891, 219.518, 220.130, 220.748, 221.370, 221.976, 222.609, 223.230,
    223.848, 224.455, 225.088, 225.709, 226.330, 226.934, 227.569, 228.188, 228.800, 229.421, 230.042, 230.663])
_i = np.arange(len(BEATS))
T = float(np.diff(BEATS).mean())                        # mean length of a beat
B0, B1 = 0, 73.9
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

# ---- landings: the film shows the game from 5...O-O on, one ply on every beat, nothing left out ---------------------------------------
SKIP = 9                                                # plies before the first one shown
LAND = list(range(12, 61))                              # 5...O-O on 12, 11...c5 on 24 (the bass comes back), 29...Qb2 on 60
KEY, KEYI = 60, len(LAND) - 1                           # beat 60 is the strongest blow of the stretch (beats.py)
FREE = 2                                                # the camera moves on with every landing from this ply on
GHOST = [62, 63]                                        # not played: 30.Qxb2 Rd1#
FALL, KNOCK = 3, 67                                     # the last white king falls; the king of the portrait falls: "white resigned."
C1, C2, C3 = 66.0, 69.3, 73.4                           # "if white takes her" -> portrait -> last scene -> first frame
# ---- pictures: (first beat with the picture on screen, last) ----------------------------------------------------------------
HOOK = (0, 5.6)
FATHER = (5.6, 11.2)
DARK = (61.6, C1)
QUEEN = (C1, C2)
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
    assert len(g) == len(LAND) == 49
    print("dur %.3f s, %d frames, song from %.3f" % (DUR, NF, SONG_IN), b.fen())
    for m in g:
        print(f"{m['i']:2d} {label(m):10s} beat {m['land']:5.1f} t {t_of(m['land']):6.2f} frame {f_of(m['land']):7.1f}")
