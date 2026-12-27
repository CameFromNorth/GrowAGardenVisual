"""kings-indian-2010: every time in the edit, in beats of the song, and the game itself (So - Nakamura, Sinquefield Cup, St. Louis, 29 August 2015).

Beat 0 is 16.280 s of "Night Dancer" (slowed): the bass comes in.  The beats are measured (beats.py), about 0.591 s apart: one move per beat, the last moves take two.
Beat 62 is the last first beat of a bar; two more strokes, then the recording dies away.  The film ends with it.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SLUG = "kings-indian-2010"
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/so-nakamura-2015.pgn"
SONG = ROOT / "music_in/night-dancer-slowed-best-part.mp3"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 40.0, 612.0                         # board: square size, left and top edge on screen
BEATS = np.array([
    16.280, 16.883, 17.466, 18.061, 18.643, 19.240, 19.821, 20.420, 21.000, 21.597, 22.187, 22.780, 23.359, 23.959, 24.544, 25.140, 25.730, 26.325, 26.912, 27.503,
    28.082, 28.686, 29.266, 29.860, 30.441, 31.038, 31.622, 32.229, 32.813, 33.406, 33.986, 34.580, 35.167, 35.765, 36.355, 36.949, 37.527, 38.123, 38.706, 39.299,
    39.886, 40.477, 41.075, 41.661, 42.251, 42.847, 43.438, 44.030, 44.610, 45.206, 45.801, 46.396, 46.974, 47.573, 48.155, 48.750, 49.334, 49.926, 50.522, 51.111,
    51.697, 52.295, 52.875, 53.471, 54.059, 54.651, 55.242])
_i = np.arange(len(BEATS))
T = float(np.diff(BEATS).mean())                        # mean length of a beat
B0, B1 = 0, 65.08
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

# ---- landings: the film shows the game from 18.Nb5 to the mate, nothing left out -------------------------------------------------
SKIP = 34                                               # plies before the first one shown
LAND = [*range(12, 51), 52, 53, 55, 56, 58]             # 18.Nb5 on 12, 31.Rxf1 on 38, 37...Rf6+ on 52, 39...Qg5# on 58
KEY, KEYI = 38, 26                                      # 31.Rxf1: the first rook falls
GIFT, GIFTI = 52, 39                                    # 37...Rf6+: the second one
MATE, MATEI = 58, 43                                    # 39...Qg5#
FREE = 2                                                # the camera moves on with every landing from this ply on
FALL = 3                                                # the second rook of the first picture falls
C2, C3 = 62.0, 64.86                                    # last scene -> first frame
# ---- pictures: (first beat with the picture on screen, last) ----------------------------------------------------------------
HOOK = (0, 5.6)
TEAM = (5.6, 11.2)
BOARD = (11.2, C2)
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
        p = b.piece_at(m.from_square)
        assert not b.is_en_passant(m) and not b.is_castling(m)
        cap = m.to_square if b.is_capture(m) else None
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san = b.san(m)
        b.push(m)
        out.append(dict(i=i, ply=n, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=None, before=before,
                        after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), land=LAND[i]))
    return out, b


def label(m):
    return f"{m['ply'] // 2 + 1}{'.' if m['ply'] % 2 == 0 else '...'}{m['san']}"


if __name__ == "__main__":
    g, b = game()
    assert len(g) == len(LAND) == 44 and [g[k]["san"] for k in (KEYI, GIFTI, MATEI)] == ["Rxf1", "Rf6+", "Qg5#"]
    print("dur %.3f s, %d frames, song from %.3f" % (DUR, NF, SONG_IN), b.fen())
    for m in g:
        print(f"{m['i']:2d} {label(m):10s} beat {m['land']:5.1f} t {t_of(m['land']):6.2f} frame {f_of(m['land']):7.1f}")
