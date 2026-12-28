"""two-knights-2006: every time in the edit, in beats of the song, and the game itself.

"I Will Survive", 122 beats a minute, bass drum on every beat, snare on every second one.  Beat 0 of the film is 190.71 s of the song, a first beat of a bar.
Every ply lands on a snare beat, two beats (0.984 s) apart.  From 214.8 s on the singer is gone and the snare is at its hardest: that is where the king is hunted.
The song fades out by itself (from 229 s); the film ends inside its last seconds, at 236.45 s.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLUG = "two-knights-2006"
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/karjakin-anand-2006.pgn"
SONG = ROOT / "music_in/i-will-survive.mp3"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 40.0, 612.0                         # board: square size, left and top edge on screen
T, P0, K0 = .491782, 21.540, 344                        # beat k of the song is at P0 + k T; beat 0 of the film is beat 344
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
SONG_IN = P0 + K0 * T - LEAD
B0, B1 = 0, 93.0
R = .38842 / T                                          # queen-for-king was made on a beat of 0.388 s: its decay times, in our beats


def t_of(b):
    return LEAD + b * T


def b_of(t):
    return (t - LEAD) / T


def f_of(b):
    return t_of(b) * FPS


NF = round(t_of(B1) * FPS)
DUR = NF / FPS

# ---- landings: the film shows the game from 23.Qc3 on, one ply on every snare, nothing left out ---------------------------------------
SKIP = 44                                               # plies before the first one shown
LAND = list(range(15, 74, 2))                           # 23.Qc3 on 15, 24...Nc7 on 21, 32.Qxf8 on 51, 37...Qc4+ on 73
KEYI = len(LAND) - 1
KEY = LAND[KEYI]                                        # beat 73 is the hardest blow of the stretch (beats.py)
NC7, QC7, QE7, NA3, RF8, QF8 = 21, 23, 27, 37, 49, 51   # 24...Nc7 25.Qxc7 26.Qxe7 28...Nxa3+ 31...Rxf8 32.Qxf8
FREE = 1                                                # the camera moves on with every landing from this ply on
GHOST = [81, 83]                                        # not played: 38.Kb2 Qc2#
FALL = 4                                                # the knight of the first picture hits the floor
# ---- pictures: (first beat with the picture on screen, last) ----------------------------------------------------------------
HOOK = (0, 6.6)
MOTHER = (6.6, 13.0)
C1, C2, C3 = 78.6, 88.4, 92.7                           # final position -> "not played" -> last scene -> first frame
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
        p, cap, rook = b.piece_at(m.from_square), None, None
        if b.is_en_passant(m):
            cap = chess.square(chess.square_file(m.to_square), chess.square_rank(m.from_square))
        elif b.is_capture(m):
            cap = m.to_square
        assert not b.is_castling(m)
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
    assert len(g) == len(LAND) == 30
    print("dur %.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR), b.fen())
    for m in g:
        print(f"{m['i']:2d} {label(m):10s} beat {m['land']:5.1f} t {t_of(m['land']):6.2f} frame {f_of(m['land']):7.1f}")
