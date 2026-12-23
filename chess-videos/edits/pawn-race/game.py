"""Game + beat plan for the pawn race. Everything on screen is read from this file.

Song grid (measure.py): 210 BPM four-on-the-floor feel, beat = 60/210 s, phase 0.138 s for the whole file.
(0.381 s / 158 BPM has autocorrelation ~0, so it is not a beat of this song.)  Sections in beats:
160 instrumental, 218 break, 224 return, 256 pre-chorus, 280 riser, 288 chorus.
"""
from pathlib import Path

import chess
import chess.pgn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PGN = ROOT / "edits/games/mcdonnell-labourdonnais-1834.pgn"
SONG = ROOT / "music_in/discord-remix-eurobeat-brony.mp3"
FPS = 30
BEAT, PHASE = 60.0 / 210.0, 0.138
B0, B1 = 112, 320                                     # first / last beat of the song window
SONG_START = PHASE + B0 * BEAT
DUR = (B1 - B0) * BEAT
NF = round(DUR * FPS)


def T(b):
    """song beat -> video seconds"""
    return (b - B0) * BEAT


# landing beat of every ply (1..74)
LAND = {n: 122 + 2 * (n - 1) for n in range(1, 27)}   # 1.e4 .. 13...d4 : one ply per two beats (0.571 s)
LAND |= {n: 176 + 2 * (n - 27) for n in range(27, 40)}  # a breath after the first pawn reaches d4
LAND |= {40: 204, 41: 208, 42: 210, 43: 212, 44: 216, 45: 218}
LAND |= {46: 224, 47: 228, 48: 230, 49: 232, 50: 234, 51: 236, 52: 238, 53: 240, 54: 244, 55: 246, 56: 248, 57: 250,
         58: 252, 59: 254, 60: 256, 61: 258, 62: 260, 63: 262, 64: 264, 65: 266, 66: 268, 67: 270, 68: 272, 69: 274,
         70: 276, 71: 278, 72: 280, 73: 284, 74: 288}

RACERS = {"b7": 0, "e7": 1, "f7": 2}                  # start square -> racer; they finish on d2, e2, f2
BLK = 0.0


class Piece:
    def __init__(self, sym, sq, idx):
        self.sym, self.color, self.kind = sym, sym.isupper(), sym.upper()
        self.key = ("w" if self.color else "b") + self.kind
        self.home = sq
        self.path = [(0.0, sq, 0)]                    # (landing time, square, ply)
        self.dead = None                              # (time, ply, by piece)
        self.idx = idx
        self.racer = RACERS.get(chess.square_name(sq)) if sym == "p" else None


def load():
    g = chess.pgn.read_game(open(PGN))
    b = g.board()
    at, pieces, plies = {}, [], []
    for sq, p in sorted(b.piece_map().items()):
        pc = Piece(p.symbol(), sq, len(pieces))
        pieces.append(pc)
        at[sq] = pc
    n = 0
    for mv in g.mainline_moves():
        n += 1
        assert mv in b.legal_moves
        t = T(LAND[n])
        cap = None
        if b.is_capture(mv):
            assert not b.is_en_passant(mv)
            cap = at.pop(mv.to_square)
        pc = at.pop(mv.from_square)
        if cap:
            cap.dead = (t, n, pc)
        rec = dict(n=n, san=b.san(mv), pc=pc, frm=mv.from_square, to=mv.to_square, cap=cap, t=t, castle=None)
        pc.path.append((t, mv.to_square, n))
        at[mv.to_square] = pc
        if b.is_castling(mv):
            f, to = (mv.to_square + 1, mv.to_square - 1)
            rk = at.pop(f)
            rk.path.append((t, to, n))
            at[to] = rk
            rec["castle"] = rk
        b.push(mv)
        rec["check"] = b.king(b.turn) if b.is_check() else None
        rec["fen"] = b.fen()
        plies.append(rec)
    assert n == 74 and g.headers["Result"] == "0-1"
    for sq, p in b.piece_map().items():
        assert at[sq].sym == p.symbol()
    assert len(at) == len(b.piece_map())
    # total steps made by the three racers after each ply (0..15) -> gear 1..6
    steps, k = [0], 0
    for r in plies:
        if r["pc"].racer is not None:
            k += abs(chess.square_rank(r["to"]) - chess.square_rank(r["frm"]))
        steps.append(k)
    return pieces, plies, steps, b


if __name__ == "__main__":
    P, L, S, b = load()
    for r in L:
        print(r["n"], r["san"], "beat", LAND[r["n"]], "t=%.3f" % r["t"], "steps", S[r["n"]], "gear", 1 + S[r["n"]] // 3,
              "RACER" if r["pc"].racer is not None else "")
    print(DUR, NF, SONG_START, b.fen())
