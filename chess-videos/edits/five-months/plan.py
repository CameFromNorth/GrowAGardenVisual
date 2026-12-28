"""five-months: every time in the film, in beats of the song, and the game itself.

"Queen St. (sped up)", 116.41 bpm.  Every bar: bass drum on beat 0, clap on 1 and 3, beat 2 has only a hi-hat; moves land on the three drums.
The film starts on bar 30 and ends with bar 51, the last one of the recording; the chords go round every four bars (beats 8, 24, 40, 56, 72)."""
from pathlib import Path

SLUG = "five-months"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/karpov-kasparov-1985-g24.pgn"
SONG = ROOT / "music_in/queen-st-sped-up.mp3"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 40.0, 612.0                         # board: square size, left and top edge on screen
T, BAR = 60 / 116.41, 30
B0, B1 = 0, 88
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
NF = round((B1 - B0) * T * FPS) + 4                     # the last frame waits until the last note has died away
DUR = NF / FPS
SONG_IN = .034 + BAR * 4 * T - LEAD


def t_of(b):
    return LEAD + (b - B0) * T


def b_of(t):
    return B0 + (t - LEAD) / T


def f_of(b):
    return t_of(b) * FPS


# ---- landings: ply -> beat ----------------------------------------------------------------------------------------------------
DRUMS = [b for b in range(88) if b % 4 != 2]
PLIES = list(range(48, 85))                             # 24...Rce8 25.Rd1 f5 ... 42...Nd4+: every move from here to the end
_D = [b for b in DRUMS if 15 <= b <= 56]                # 40.e5 (ply 79) on beat 56, the hit with the steepest rise of the stretch (check.py measures it)
LAND = dict(zip(PLIES, _D + [59, 60, 61, 63, 64]))      # the film holds its breath after 40.e5, then check follows check
MISTAKE, KEY = 56, 64
NK = len(PLIES) - 1                                     # index of the last move
GHOST = [71, 72, 73, 75]                                # not played: 43.Kg1 Nf3+ 44.Kh1 Qg1#
GHOST_SAN = ["Kg1", "Nf3+", "Kh1", "Qg1#"]
# ---- pictures: hook | score | board | the knight steps aside | blackboard | the king falls | evening | first frame ------------------------------
CH, CS, CF, C1, CR, C2, C3 = 9, 13, 65, 70, 78, 83, 87
FELL = 79                                               # the white king hits the floor: White resigns


def ply(b, m):
    import chess
    p, cap = b.piece_at(m.from_square), m.to_square if b.is_capture(m) else None
    assert m in b.legal_moves and not b.is_castling(m)
    if b.is_en_passant(m):                              # 26.gxf6 takes the pawn on f5
        cap = chess.square(chess.square_file(m.to_square), chess.square_rank(m.from_square))
    q = dict(a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=None, before={s: x.symbol() for s, x in b.piece_map().items()}, san=b.san(m))
    b.push(m)
    q.update(after={s: x.symbol() for s, x in b.piece_map().items()}, check=b.is_check())
    return q


def game():
    import chess
    import chess.pgn                                    # not in the environment that renders the 3D pictures
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), []
    for n, m in enumerate(g.mainline_moves(), 1):
        if n in LAND:
            out.append(dict(ply(b, m), i=len(out), ply=n, land=LAND[n]))
        else:
            b.push(m)
    return out, b


def ghost():
    b = game()[1].copy()
    return [ply(b, b.parse_san(s)) for s in GHOST_SAN]


if __name__ == "__main__":
    g, b = game()
    assert len(g) == len(LAND) == len(PLIES) == 37 and LAND[84] == KEY and LAND[79] == MISTAKE
    print("dur %.3f s, %d frames, song from %.3f" % (DUR, NF, SONG_IN), b.fen())
    for m in g:
        print(f"{m['i']:2d} {(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']:7s} beat {m['land']:3d} t {t_of(m['land']):6.2f}")
