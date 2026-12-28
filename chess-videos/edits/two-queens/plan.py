"""two-queens: every time in the film in beats of the song, the moves, the words.

Measured: 144.0 bpm; the kick of beat k starts at .3075 + k * 60 / 144 s of the song (attacks of beats 32-156, 5 ms bins).
The bass enters on beat 31/32 and is silent for three beats before 64, 96, 112 (and 128): those returns carry 18.Qg4, the fall of the black
queen and the mate that was not played."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/two-queens"
PGN = ROOT / "edits/games/adams-torre-1920.pgn"
SONG = ROOT / "music_in/my-jealousy-sped-up.mp3"
FPS, W, H = 30, 1080, 1920
BEAT, B0 = 60 / 144, 11.0                               # film second 0 = beat 11
SONG_T0 = .3075 + B0 * BEAT                             # where the film starts in the song
END = 125.5
NF = round((END - B0) * BEAT * FPS)
DUR = NF / FPS
t_of = lambda b: (b - B0) * BEAT
b_of = lambda t: B0 + t / BEAT

DROP, OFFER, FALL, MATE = 32, 64, 96, 112
LAND = [62 - 1.5 * (34 - n) for n in range(1, 35)] + [64, 68.5, 70, 74, 75.5, 80, 81.5, 83, 85, 87, 89]
LINE = ["Qxb7", "Rxe8+", "Rxe8", "Rxe8#"]               # not played
LINE_LAND = [102.5, 104.5, 106.5, 112]
CUT_A, CUT_B, CUT_C, CUT_D, CUT_E = 88, 101, 108, 116, 120      # 3D: the two queens | board, not played | 3D: the mate | board from above | 3D: alone


def game():
    """the 45 plies and the 4 that were not played"""
    import chess
    import chess.pgn
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), []
    ms = list(g.mainline_moves())
    assert len(ms) == len(LAND) == 45
    for i, m in enumerate(ms + LINE):
        m = b.parse_san(m) if isinstance(m, str) else m
        assert m in b.legal_moves
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        rook = None
        if b.is_castling(m):
            k = chess.square_file(m.to_square) > 4
            r = chess.square_rank(m.to_square)
            rook = (chess.square(7 if k else 0, r), chess.square(5 if k else 3, r))
        d = dict(i=i, san=b.san(m), a=m.from_square, b=m.to_square, piece=b.piece_at(m.from_square).symbol(), cap=b.is_capture(m), rook=rook, before=before,
                 land=(LAND + LINE_LAND)[i], played=i < 45)
        b.push(m)
        d.update(after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.king(b.turn) if b.is_check() else None, t=t_of(d["land"]))
        out.append(d)
    return out, b


if __name__ == "__main__":
    g, b = game()
    print(NF, "frames", DUR, "s, song from", SONG_T0)
    for m in g:
        print(m["i"] + 1, m["san"], m["land"], "%.2f s" % m["t"])
    assert b.is_checkmate()
