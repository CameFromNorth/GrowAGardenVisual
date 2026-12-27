"""dont-speak: every time in the edit, in beats of the song, and the game itself (Rotlewi - Rubinstein, Lodz, 26 December 1907).

"Don't Speak", 76 beats a minute (0.789 s a beat).  Beat 0 of the film is 114.06 s of the song, beat 52 is the band's last stroke (155.08 s): after it only the last bass note
rings on, and the film ends with it, before the singer comes in again at 158.2 s.
BEATS holds the measured strokes (beats.py).  In the guitar solo the drummer leaves the third beat of the bar out: no piece lands there.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SLUG = "dont-speak"
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/rotlewi-rubinstein-1907.pgn"
SONG = ROOT / "music_in/dont-speak.mp3"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 40.0, 612.0                         # board: square size, left and top edge on screen
T, LASTHIT = .789, 155.080                              # beat 52 + k of the song is at LASTHIT + k T, within 30 ms
OFF = {0: 9, 1: -2, 2: 2, 3: -8, 4: 13, 5: 2, 6: 4, 7: 8, 8: 28, 9: -2, 11: -13, 12: 4, 13: -26, 15: -27, 16: -13, 17: -17, 19: 8, 20: 12, 23: -17, 24: 25, 25: 5, 27: 6, 28: 7, 29: -4, 31: -9,
       32: -6, 33: 25, 35: -1, 36: -4, 37: 3, 38: -19, 39: 1, 40: -12, 41: -1, 42: 19, 43: 5, 44: 4, 45: 9, 46: -15, 47: 7, 48: -4, 49: -3, 50: 0, 51: 8, 52: 2}       # ms: measured stroke against that grid
BEATS = np.array([LASTHIT + (k - 52) * T + OFF.get(k, 0) / 1000 for k in range(60)])
_i = np.arange(len(BEATS))
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
SONG_IN = float(BEATS[0]) - LEAD


def t_of(b):
    return float(np.interp(b, _i, BEATS)) - SONG_IN if b >= 0 else LEAD + b * T


def b_of(t):
    return float(np.interp(t + SONG_IN, BEATS, _i)) if t >= LEAD else (t - LEAD) / T


def f_of(b):
    return t_of(b) * FPS


NF = round((157.70 - SONG_IN) * FPS)                    # the last note has sunk to a murmur; the singer enters at 158.2 s
DUR = NF / FPS
B1 = b_of(DUR)

# ---- landings: the film shows the game from 15.O-O to the end, nothing left out ----------------------------------------------------
SKIP = 28                                               # plies before the first one shown
LAND = [11, 12, 13, 15, 16, 17, 19, 20, 23, 24, 25, 27, 28, 29, 31, 32, 33, 35, 36, 37, 39, 40]
KEYI = len(LAND) - 1
KEY = LAND[KEYI]                                        # 25...Rh3, White resigned
RC3, GXH, RD2, QXD, BXE = 32, 33, 35, 36, 37            # 22...Rxc3 23.gxh4 23...Rd2 24.Qxd2 24...Bxe4+ ; 36 is the hardest stroke of the stretch
FREE = 1                                                # the camera moves on with every landing from this ply on
GHOST = [47, 49]                                        # not played: 26.Qxe4 Rxh2#
FALL = 2                                                # the queen of the first picture hits the floor
# ---- pictures: (first beat with the picture on screen, last) ----------------------------------------------------------------
HOOK = (0, 5)
SHY = (5, 9)
C1, C2, C3 = 45, 52, 55.08                              # final position -> "not played" -> last scene -> first frame
DARK = (C1, C2)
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
        assert not b.is_en_passant(m)
        cap = m.to_square if b.is_capture(m) else None
        rook = (chess.H1, chess.F1) if b.is_castling(m) else None
        assert rook is None or m.uci() == "e1g1"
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
    assert len(g) == len(LAND) == 22
    print("dur %.3f s, %d frames, song from %.3f to %.3f, last beat %.2f" % (DUR, NF, SONG_IN, SONG_IN + DUR, B1), b.fen())
    for m in g:
        print(f"{m['i']:2d} {label(m):10s} beat {m['land']:5.1f} t {t_of(m['land']):6.2f} frame {f_of(m['land']):7.1f}")
