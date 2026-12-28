"""tate-1997: every time in the edit, and the game itself.

Times are in beats of "Space Song (sped up)" from the first note of the film: beat 0 = 207.154 s of the song, one beat = 0.3697 s (162.3 bpm).
    0   a loud chord (first frame)      16  the full band enters, +3.5 dB within a beat: 19.Nf5        32  bright chord: 24.f6
    48, 64, 96  the next bright chords  76  heaviest bar: "resigned"                                   96  mate        112  the chord of beat 0 again: the loop
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/tate-1997"
PGN = ROOT / "edits/games/tate-yudasin-1997.pgn"
SONG = ROOT / "music_in/space-song-sped-up.mp3"
SLUG = "tate-1997"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 121.0, 56.0, 624.0                         # board: square size, left and top edge on screen
T, FIRST, LEAD = .3697, 207.154, .030
SONG_IN = FIRST - LEAD                                  # the cut starts 30 ms before the first note
B1 = 112
NF = round(B1 * T * FPS)
DUR = NF / FPS
t_of = lambda b: LEAD + b * T
b_of = lambda t: (t - LEAD) / T
f_of = lambda b: t_of(b) * FPS

# ---- landings: ply -> beat --------------------------------------------------------------------------------------------------------
_L = [9.5, 11, 12.5, 14,                                # 17.Kh1 0-0  18.b4 Na4
      16, 18, 20, 21.5, 23, 24.5, 26, 27.5, 29, 30.5,   # 19.Nf5 exf5  20.Nd5 Qd8  21.exf5 Re8  22.Qh5 Nab6  23.Rh3 Nf8
      32, 34, 36, 37.5, 39, 40.5, 42, 43.5, 45, 46.5,   # 24.f6 Nxd5  25.fxg7 Kxg7  26.Bb2+ Kg8  27.g6 Bf6  28.gxf7+ Kh8
      48, 50, 52, 54, 56, 58, 60, 62,                   # 29.Rg1 Re1  30.Rxe1 Bxb2  31.Re8 Nf6  32.Rxd8 Rxd8
      64, 65.5, 67, 68.5, 70, 72, 74]                   # 33.Qh6 Ne4  34.Qh4 Nf6  35.Rg3 N8d7  36.Qg5
P0, LAST = 33, 71                                       # first ply on the board, last ply of the game
LAND = {P0 + i: b for i, b in enumerate(_L)}
LINE = ["Ng4", "Qxg4", "Ra8", "Qg8+", "Rxg8", "fxg8=Q#"]                                       # not played: Black's longest defence
LAND.update({72 + i: b for i, b in enumerate([86, 88, 90, 92, 94, 96])})
KEY, SECOND, MATE = 37, 47, 77                          # 19.Nf5, 24.f6, mate
# ---- scenes: knight under the lamp -> board -> the king falls -> board, not played -> mate in 3D -> knight and king -> (loop)
C1, C2, C3, C4, C5 = 8.0, 75.0, 82.4, 99.2, 105.0
CRASH = 76.0                                            # the king hits the table
MATE_B = LAND[MATE]


def game():
    import chess
    import chess.pgn                                    # not in the environment that renders the 3D pictures
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), []
    moves = list(g.mainline_moves())
    assert len(moves) == LAST
    for i in range(1, 78):
        m = moves[i - 1] if i <= LAST else b.parse_san(LINE[i - LAST - 1])
        assert m in b.legal_moves
        p, rook = b.piece_at(m.from_square), None
        assert not b.is_en_passant(m)
        cap = m.to_square if b.is_capture(m) else None
        if b.is_castling(m):
            r = chess.square_rank(m.from_square)
            rook = (chess.square(7, r), chess.square(5, r)) if chess.square_file(m.to_square) == 6 else (chess.square(0, r), chess.square(3, r))
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san = b.san(m)
        b.push(m)
        if i in LAND:
            out.append(dict(ply=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=rook, before=before,
                            after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), king=b.king(b.turn), land=LAND[i]))
    assert b.is_checkmate()
    return out, b


if __name__ == "__main__":
    import json
    g, b = game()
    json.dump(dict(final={str(k): v for k, v in g[-1]["after"].items()}), open(BUILD / "game.json", "w"))
    print("dur %.3f s, %d frames, song %.3f - %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR), b.fen())
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']} b{m['land']} {t_of(m['land']):.2f}" for m in g))
