"""bishop-at-fifteen: every time in the edit, in beats of the song, and the game itself.

Beat 0 is 94.329 s of "After Dark", 140 beats a minute (a drum machine: beats.py finds every stroke within a few ms of this grid).
A stroke of the drums comes on every even beat, the heavy ones on every fourth; nothing lands on an odd beat.
The section of the song ends on beat 108 (140.61 s): the drums have stopped, the last chord dies away; the film ends 0.6 s into that.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SLUG = "bishop-at-fifteen"
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/fischer-reshevsky-1958.pgn"
SONG = ROOT / "music_in/after-dark.mp3"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 52.0, 612.0                         # board: square size, left and top edge on screen
T = 60 / 140
BEATS = 94.3286 + T * np.arange(116)
_i = np.arange(len(BEATS))
B0, B1 = 0, 109.4
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
SONG_IN = float(BEATS[0]) - LEAD
R = .38842 / T                                          # queen-for-king was made on a beat of 0.388 s: its decay times, in our beats


def t_of(b):
    return LEAD + b * T


def b_of(t):
    return (t - LEAD) / T


def f_of(b):
    return t_of(b) * FPS


NF = round(t_of(B1) * FPS)
DUR = NF / FPS

# ---- landings: from 3...cxd4 to 12.Qxd8 every ply is shown ------------------------------------------------------------------------------
SKIP, LASTPLY = 5, 23                                   # plies before the first one shown; number of the last one shown (12.Qxd8)
LAND = [2 * p + 6 for p in range(6, 20)] + [48, 52, 80, 84]
KEY, KEYI = 44, 13                                      # 10.Bxf7+ on the strongest attack of the stretch (beats.py)
TRAP, TAKE = 15, 17                                     # 11.Ne6, 12.Qxd8
FREE = 2                                                # the camera moves on with every landing from this ply on
MARKS = (53, 54, 55)                                    # she is attacked; c7 is closed; b6 is closed
GHOST = [64, 68, 72]                                    # not played: 11...Kxe6 12.Qd5+ Kf5
LINE = ["Kxe6", "Qd5+", "Kf5"]
DROP, FALL = 4, 100                                     # the bishop of frame 1 falls; the black king falls: "black resigned."
SUN = 104                                               # the last light
HOLDS = [(54.3, 61.7), (73, 78.4), (85.5, 92)]          # the picture stands still
# ---- pictures: (first beat with the picture on screen, last) ----------------------------------------------------------------
HOOK = (0, 8)
ALONE = (8, 16)
DARK = (62, 78.5)
KING = (92, 108.9)                                      # to the first frame


def _entry(b, m, i, ply, land):
    import chess
    p, cap, rook = b.piece_at(m.from_square), m.to_square if b.is_capture(m) else None, None
    if b.is_castling(m):
        r = chess.square_rank(m.from_square)
        rook = (chess.square(7, r), chess.square(5, r)) if chess.square_file(m.to_square) == 6 else (chess.square(0, r), chess.square(3, r))
    before = {s: q.symbol() for s, q in b.piece_map().items()}
    san = b.san(m)
    b.push(m)
    return dict(i=i, ply=ply, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=rook, before=before,
                after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), land=land)


def pgn():
    import chess.pgn                                    # not in the environment that renders the 3D pictures
    return chess.pgn.read_game(open(PGN))


def game():
    """-> the plies shown, the board after the last of them"""
    g = pgn()
    b, out = g.board(), []
    for n, m in enumerate(list(g.mainline_moves())[:LASTPLY]):
        assert m in b.legal_moves and not b.is_en_passant(m)
        if n < SKIP:
            b.push(m)
        else:
            out.append(_entry(b, m, n - SKIP, n, LAND[n - SKIP]))
    return out, b


def ghost():
    """the line that was not played, after 11.Ne6"""
    g = pgn()
    b, out = g.board(), []
    for m in list(g.mainline_moves())[:SKIP + TRAP + 1]:
        b.push(m)
    for n, s in enumerate(LINE):
        out.append(_entry(b, b.parse_san(s), n, SKIP + TRAP + 1 + n, GHOST[n]))
    return out, b


def label(m):
    return f"{m['ply'] // 2 + 1}{'.' if m['ply'] % 2 == 0 else '...'}{m['san']}"


if __name__ == "__main__":
    g, b = game()
    assert len(g) == len(LAND) == 18
    print("dur %.3f s, %d frames, song from %.3f" % (DUR, NF, SONG_IN), b.fen())
    for m in g:
        print(f"{m['i']:2d} {label(m):10s} beat {m['land']:5.1f} t {t_of(m['land']):6.2f} frame {f_of(m['land']):7.1f}")
