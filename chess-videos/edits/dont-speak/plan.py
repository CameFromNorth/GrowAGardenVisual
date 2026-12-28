"""dont-speak: every time in the edit, in beats of the song, and the game itself (Rotlewi - Rubinstein, Lodz, 26 December 1907).

"Don't Speak", 76 beats a minute (0.790 s a beat), the final chorus: the film begins with the first sung word of the title line and runs for one whole round of twelve bars
and one stroke.  Beat 0 is 167.683 s of the song, the first beat of the chorus; the word begins just before it.  Beat 48 (205.608 s) is the first beat after the round:
the singer's last long note ends there, and the film stops before the next stroke and the next line.
BEATS holds the drum strokes measured with the singer taken out (separate.py, beats.py): bass drum on every even beat, snare on every odd one, no beat left out.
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
T = .790                                                # steady beat; the strokes lie within 32 ms of it
BEATS = np.array([
    167.683, 168.472, 169.292, 170.072, 170.864, 171.651, 172.440, 173.227, 174.009, 174.817, 175.604, 176.403, 177.193, 177.978, 178.770, 179.550, 180.348,
    181.140, 181.928, 182.705, 183.506, 184.282, 185.073, 185.868, 186.668, 187.455, 188.250, 189.013, 189.804, 190.595, 191.379, 192.160, 192.967, 193.763,
    194.564, 195.345, 196.151, 196.926, 197.715, 198.525, 199.298, 200.083, 200.871, 201.654, 202.445, 203.230, 204.026, 204.804, 205.608, 206.389, 207.174,
])
_i = np.arange(len(BEATS))
LEAD = .200                                             # the film starts 0.2 s before beat 0: there the title word is sung
SONG_IN = float(BEATS[0]) - LEAD


def t_of(b):
    return float(np.interp(b, _i, BEATS)) - SONG_IN if b >= 0 else LEAD + b * T


def b_of(t):
    return float(np.interp(t + SONG_IN, BEATS, _i)) if t >= LEAD else (t - LEAD) / T


def f_of(b):
    return t_of(b) * FPS


NF = round((206.375 - SONG_IN) * FPS)                   # the last sung note is over (206.15 s), the next stroke (206.39 s) not yet there
DUR = NF / FPS
B1 = b_of(DUR)

# ---- landings: the film shows the game from 15.O-O to the end, nothing left out ----------------------------------------------------
SKIP = 28                                               # plies before the first one shown
LAND = [*range(9, 25), 26, 28, 29, 30, 32, 34]          # one ply a beat, two beats round the sacrifices
KEYI = len(LAND) - 1
KEY = LAND[KEYI]                                        # 25...Rh3, White resigned
RC3, GXH, RD2, QXD, BXE = 24, 26, 28, 29, 30            # 22...Rxc3 23.gxh4 23...Rd2 24.Qxd2 24...Bxe4+ ; 29 is the hardest stroke under the game
FREE = 1                                                # the camera moves on with every landing from this ply on
GHOST = [41, 43]                                        # not played: 26.Qxe4 Rxh2#
FALL = 1                                                # the queen of the first picture hits the floor
# ---- pictures: (first beat with the picture on screen, last) ----------------------------------------------------------------
HOOK = (0, 4)
SHY = (4, 8)
C1, C2, C3 = 38, 46, 48.62                              # final position -> "not played" -> last scene -> first frame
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
