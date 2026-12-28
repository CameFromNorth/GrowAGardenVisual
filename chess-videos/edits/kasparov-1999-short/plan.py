"""kasparov-1999-short: every time in the edit, and the game itself.  The short cut of edits/kasparov-1999.

Times are in beats of "The Perfect Girl" from the first note of the film: beat 0 = 65.642 s of the song, one beat = 0.46504 s (129.02 bpm).
    0   the band plays, with bass (first frame)     19  the bass goes away, the king is on a4        35  the bass is back: 33...Kxc3
    43  36.Bf1, the quiet move                      47  the band gets louder: 37...Rxd7              51  loudest bar: 39.Qxh8, the last decision        58  end
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/kasparov-1999-short"
PGN = ROOT / "edits/games/kasparov-topalov-1999.pgn"
SONG = ROOT / "music_in/the-perfect-girl.mp3"
SLUG = "kasparov-1999-short"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 121.0, 56.0, 624.0                         # board: square size, left and top edge on screen
T, FIRST, LEAD = .46504, 81.918 - 35 * .46504, .030
SONG_IN = FIRST - LEAD                                  # the cut starts 30 ms before the first beat
B1 = 58
NF = round(B1 * T * FPS)
DUR = NF / FPS
t_of = lambda b: LEAD + b * T
b_of = lambda t: (t - LEAD) / T
f_of = lambda b: t_of(b) * FPS

# ---- landings: ply -> beat --------------------------------------------------------------------------------------------------------
_L = [6.5 + 1.5 * i for i in range(24)]                 # 24.Rxd4 ... 25...Kb6 on 11 ... 33...Kxc3 on 35 ... 35...Kd1 on 41
_L += [43 + 4 * i / 3 for i in range(7)]                # 36.Bf1 Rd2  37.Rd7 Rxd7  38.Bxc4 bxc4  39.Qxh8 on 51: three moves to a bar
P0, LAST = 47, 87
LAND = {P0 + i: b for i, b in enumerate(_L)}
KEY = 71                                                # 36.Bf1
C1, C2 = 5.0, 52.65                                     # first picture -> board -> the king falls, and the way he came
CRASH, WAY = 53.25, 55.4
DECISION = 77                                           # 39.Qxh8; after it five moves are left out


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
    """the squares the black king has touched on the board that is shown: [(beat, square)], from a7 on"""
    ks = [m for m in g if m["piece"] == "k"]
    return [(ks[0]["land"], ks[0]["a"])] + [(m["land"], m["b"]) for m in ks]


if __name__ == "__main__":
    import json

    import chess
    g, b = game()
    way = [s for _, s in path(g)]
    for m in list(b.move_stack)[P0 + len(g) - 1:]:      # the moves that are left out: his last step
        if m.from_square == way[-1]:
            way.append(m.to_square)
    json.dump(dict(final={str(k): v.symbol() for k, v in b.piece_map().items()}, path=way), open(BUILD / "game.json", "w"))
    print("dur %.3f s, %d frames, song %.3f - %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR), b.fen())
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']} b{m['land']:.1f} {t_of(m['land']):.2f}" for m in g))
    print("the king:", [chess.square_name(s) for s in way])
