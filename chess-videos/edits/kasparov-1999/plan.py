"""kasparov-1999: every time in the edit, and the game itself.

Times are in beats of "The Perfect Girl" from the first note of the film: beat 0 = 67.037 s of the song, one beat = 0.46504 s (129.02 bpm).
    0   the band plays (first frame)      16  the bass goes away: the king takes the knight and starts to run       32  the bass is back: 31...Kxa3
    48  loudest bar of the stretch: 36.Bf1, the quiet move          72  44.Qa7        80  last bar: the way he came
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/kasparov-1999"
PGN = ROOT / "edits/games/kasparov-topalov-1999.pgn"
SONG = ROOT / "music_in/the-perfect-girl.mp3"
SLUG = "kasparov-1999"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 121.0, 56.0, 624.0                         # board: square size, left and top edge on screen
T, FIRST, LEAD = .46504, 81.918 - 32 * .46504, .030
SONG_IN = FIRST - LEAD                                  # the cut starts 30 ms before the first beat
B1 = 88
NF = round(B1 * T * FPS)
DUR = NF / FPS
t_of = lambda b: LEAD + b * T
b_of = lambda t: (t - LEAD) / T
f_of = lambda b: t_of(b) * FPS

# ---- landings: ply -> beat --------------------------------------------------------------------------------------------------------
_L = [9.5, 11, 12.5, 14, 15.5, 17, 18.5, 20,            # 24.Rxd4 cxd4  25.Re7+ Kb6  26.Qxd4+ Kxa5  27.b4+ Ka4
      21.5, 23, 24.5, 26, 27.5, 29, 30.5, 32,           # 28.Qc3 Qxd5  29.Ra7 Bb7  30.Rxb7 Qc4  31.Qxf6 Kxa3
      33.5, 35, 36.5, 38, 39.5, 41, 42.5, 44,           # 32.Qxa6+ Kxb4  33.c3+ Kxc3  34.Qa1+ Kd2  35.Qb2+ Kd1
      48, 49.5, 51, 52.5, 54, 55.5, 57, 58.5,           # 36.Bf1 Rd2  37.Rd7 Rxd7  38.Bxc4 bxc4  39.Qxh8 Rd3
      60, 61.5, 63, 64.5, 66, 67.5, 69, 70.5, 72]       # 40.Qa8 c3  41.Qa4+ Ke1  42.f4 f5  43.Kc1 Rd2  44.Qa7
P0, LAST = 47, 87
LAND = {P0 + i: b for i, b in enumerate(_L)}
KEY = 71                                                # 36.Bf1
C1, C2 = 7.5, 73.4                                      # first picture -> board -> the king falls, and the way he came
CRASH, WAY = 74.0, 80.0


def game():
    import chess
    import chess.pgn                                    # not in the environment that renders the 3D pictures
    b, out = None, []
    g = chess.pgn.read_game(open(PGN))
    b = g.board()
    moves = list(g.mainline_moves())
    assert len(moves) == LAST and not g.errors
    for i, m in enumerate(moves, 1):
        assert m in b.legal_moves
        p = b.piece_at(m.from_square)
        cap = m.to_square if b.is_capture(m) else None
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san = b.san(m)
        assert i not in LAND or not (b.is_castling(m) or b.is_en_passant(m))
        b.push(m)
        if i in LAND:
            out.append(dict(ply=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=None, before=before,
                            after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), king=b.king(b.turn), land=LAND[i]))
    return out, b


def path(g):
    """the squares the black king has touched: [(beat, square)], from a7 on"""
    ks = [m for m in g if m["piece"] == "k"]
    return [(ks[0]["land"], ks[0]["a"])] + [(m["land"], m["b"]) for m in ks]


if __name__ == "__main__":
    import json
    g, b = game()
    json.dump(dict(final={str(k): v for k, v in g[-1]["after"].items()}, path=[s for _, s in path(g)]), open(BUILD / "game.json", "w"))
    print("dur %.3f s, %d frames, song %.3f - %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR), b.fen())
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']} b{m['land']} {t_of(m['land']):.2f}" for m in g))
    import chess
    print("the king:", [chess.square_name(s) for _, s in path(g)])
