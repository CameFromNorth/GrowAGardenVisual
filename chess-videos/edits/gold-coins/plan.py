"""gold-coins: every time in the edit, in beats of the song, and the game itself.

Beat 0 is 55.729 s of "Can You Feel My Heart" (sped up).  The beats are a measured table (beats.py), about 0.755 s apart: one move per beat, bass drum on
even beats, snare on odd ones.  The band lands together on beat 56 (98.017 s) and stops; the chord rings on alone and the film ends before the next note.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SLUG = "gold-coins"
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/levitsky-marshall-1912.pgn"
SONG = ROOT / "music_in/can-you-feel-my-heart-sped-up.mp3"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 40.0, 612.0                         # board: square size, left and top edge on screen
BEATS = np.array([
    55.729, 56.465, 57.243, 57.975, 58.742, 59.486, 60.261, 60.996, 61.778, 62.506, 63.283, 64.016, 64.792, 65.526, 66.302, 67.037,
    67.812, 68.547, 69.322, 70.057, 70.832, 71.567, 72.339, 73.079, 73.853, 74.588, 75.358, 76.099, 76.879, 77.606, 78.394, 79.118,
    79.894, 80.626, 81.404, 82.136, 82.903, 83.646, 84.414, 85.157, 85.929, 86.669, 87.448, 88.180, 88.956, 89.687, 90.455, 91.200,
    91.975, 92.710, 93.485, 94.220, 95.003, 95.728, 96.506, 97.239, 98.017, 98.751, 99.533, 100.261, 101.041])
_i = np.arange(len(BEATS))
T = float(np.diff(BEATS).mean())                        # mean length of a beat
B0, B1 = 0, 58.72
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

# ---- landings: the film shows the game from 7.O-O on, one ply on every beat, nothing left out ---------------------------------------
SKIP = 12                                               # plies before the first one shown
LAND = list(range(11, 45))                              # 7.O-O on 11, 23...Qg3 on 44
KEY, KEYI = 44, len(LAND) - 1                           # beat 44 is the strongest blow of the stretch (beats.py)
FREE = 2                                                # the camera moves on with every landing from this ply on
HOLD = 44.30                                            # from here on the board stands perfectly still
GHOST = [48, 49]                                        # not played: 24.hxg3 Ne2#
KNOCK = 53                                              # the white king falls: "white resigned."
GOLD = 54.9                                             # "as the story goes": the light turns warm, the coins come down
COINS = [55, 56]                                        # the first ones land, and the shower on the last blow of the band
C1, C3 = 52.35, 58.32                                   # "if a pawn takes her" -> last scene -> first frame
# ---- pictures: (first beat with the picture on screen, last) ----------------------------------------------------------------
HOOK = (0, 5.2)
FATHER = (5.2, 10.4)                                    # the winners' steps
DARK = (47.3, C1)
LAST = (C1, C3)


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
    assert len(g) == len(LAND) == 34
    print("dur %.3f s, %d frames, song from %.3f" % (DUR, NF, SONG_IN), b.fen())
    for m in g:
        print(f"{m['i']:2d} {label(m):10s} beat {m['land']:5.1f} t {t_of(m['land']):6.2f} frame {f_of(m['land']):7.1f}")
