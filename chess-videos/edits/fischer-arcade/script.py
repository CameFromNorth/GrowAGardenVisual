"""All timings and texts of the edit, in song beats. t(beat) = T0 + P * beat (fit of 114 measured attacks, 5 ms residual)."""
from pathlib import Path
import chess, chess.pgn
ROOT = Path(__file__).resolve().parents[2]
SONG = ROOT / "music_in/gotham-ordinary-life-boosted-sped-up.mp3"
PGN = ROOT / "edits/games/byrne-fischer-1956.pgn"
T0, P, FPS = .2703, .59031, 30
END = 104
T = lambda b: T0 + P * b
DUR = T(END); NF = round(DUR * FPS)

LAND = [4.0] + [4 + .5 * i for i in range(1, 13)]                          # 1.Nf3 ... 7.Qxc4 : 12 half-beat plies
LAND += [float(n - 3) for n in range(14, 34)]                              # one ply per beat, 17.Kf1 on beat 30
LAND += [32, 36, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]                   # 17...Be6, 18.Bxb6, the windmill
LAND += [48, 49, 50, 51, 52, 54, 55, 56, 57, 58, 60, 62, 63, 64]           # 23...axb6 ... 30.Nxe1
LAND += [66, 67, 68, 69, 70, 71, 72, 73, 74, 76]                           # 30...Bd5 ... 35.Kg1
LAND += [80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92]               # 35...Bc5+ ... 41...Rc2#
STAGE_IN, SAC, MATE, KO, WIN, SCORE, ROLL = 3.0, 32, 92, 93.5, 95.2, 98.2, 103.1
VAL = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9, "K": 0}

# captions: (from beat, to beat, line 1, line 2, colours)
CAPS = [(4.6, 9.4, "HP = PIECE POINTS", "MATE = K.O.", "gold", "white"),
        (19, 22.6, "COUNTER ATTACK!", None, "red", None),
        (28, 31.8, "FISCHER'S QUEEN", "IS UNDER ATTACK", "white", "gold"),
        (36, 37.9, "BYRNE TAKES IT!", None, "blue", None),
        (65, 69.4, "BYRNE HAS", "THE QUEEN", "white", "blue"),
        (70, 74.4, "FISCHER HAS", "THE TEAM", "white", "red"),
        (76.5, 79.6, "FINAL ROUND", None, "gold", None)]


def game():
    g = chess.pgn.read_game(open(PGN)); b = g.board(); out = []
    hp = [39, 39]
    for n, nd in enumerate(g.mainline(), 1):
        m = nd.move; mover = b.piece_at(m.from_square); vic = None
        if b.is_capture(m):
            sq = m.to_square if b.piece_at(m.to_square) else m.to_square + (-8 if mover.color else 8)
            vic = (b.piece_at(sq).symbol().upper(), "w" if b.piece_at(sq).color else "b", sq)
        castle = None
        if b.is_castling(m):
            k = b.is_kingside_castling(m); r = 0 if mover.color else 56
            castle = (r + (7 if k else 0), r + (5 if k else 3))
        san = b.san(m); before = b.piece_map(); b.push(m)
        if vic:
            hp[0 if vic[1] == "w" else 1] -= VAL[vic[0]]
        ks = b.king(b.turn); chk = [s for s in b.checkers()]
        out.append(dict(n=n, san=san, move=(n + 1) // 2, col="w" if mover.color else "b", p=mover.symbol().upper(), a=m.from_square, b=m.to_square,
                        vic=vic, castle=castle, checkers=chk, king=ks if chk else None, disc=bool(chk) and m.to_square not in chk,
                        mate=b.is_checkmate(), hp=tuple(hp), before=before, after=b.piece_map(), land=LAND[n - 1], t=T(LAND[n - 1])))
    run = 0
    for o in out:                                                          # checks in a row by the same side
        prev = out[o["n"] - 3]["run"] if o["n"] > 2 else 0
        o["run"] = prev + 1 if o["checkers"] else 0
    return out


if __name__ == "__main__":
    assert len(LAND) == 82
    for o in game():
        print(o["n"], o["san"], o["col"], f"b{o['land']} t{o['t']:.2f}", "hp", o["hp"], "run", o["run"], "DISC" if o["disc"] else "", o["vic"] or "")
    print("dur", DUR, NF)
