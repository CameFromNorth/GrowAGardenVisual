"""Every time in the film, in beats of the song (beat k = k * BEAT seconds into the song, phase 0).  The film is beats 76 to 161.5."""
from pathlib import Path

import chess
import chess.pgn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PGN = ROOT / "edits/games/vidmar-euwe-1929.pgn"
SONG = ROOT / "music_in/montagem-signal-ultra-slowed.mp3"      # the owner's song, private
FPS, BEAT, PHASE = 30, .65270, 0.0                      # 91.9 bpm
B_IN, B_END = 76, 161.5                                 # the last hit is on 160, then the song rings out
S_IN = PHASE + B_IN * BEAT                              # the film starts here in the song


def T(b):
    """beat of the song -> second of the film"""
    return (b - B_IN) * BEAT


# landings.  index 65 = 33...Qf4, 72 = 37.Qf8+, 73 and 74 = the two moves that were not played
KICK = 80                                               # 1.d4
LAND = {i: KICK + i / 2 for i in range(34)} | {i: i + 63 for i in range(34, 66)}        # first half: two a beat, then one a beat
LAND |= {66: 134, 67: 135, 68: 136, 69: 137, 70: 138, 71: 139, 72: 141}
FREEZE = LAND[65]                                       # 128: the world stops
EYE = 129.7
LINES = 131.25
PLAY = 133.5                                            # time runs again
TAKE = 141.55                                           # 37...Kxf8
SHOT = 142                                              # he leans back, then into it
BOOT = 142.72
DROP = 144                                              # 38.Rd8 mate: the light is in the net
MATE = 145.5                                            # the board again, on the clap
RESIGN = 150
END = 153                                               # the game runs again from 25.Rdd1: everything moves, he does not
LAST = 156.5                                            # the rook against the floodlights
DUR = T(B_END)
NF = int(round(DUR * FPS))
assert (LAND[34], LAND[48], LAND[61], LAND[63], LAND[65]) == (97, 111, 124, 126, 128)

# words: from, to, lines ({} = blue: White's side; Black's threats stay white), the beats on which the lines land
SUBS = [
    (76, 80, "one touch|from {losing.}", (76, 78)),
    (80.5, 84, "karlsbad, {1929.}", (80.5,)),
    (88, 92, "every move|is a {pass.}", (88, 89)),
    (100, 105, "black: a future|world champion.", (100, 101)),
    (111, 115.4, "one rook {went back}|and waited.", (111, 112.5)),
    (124, 126, "one shot.", (124,)),
    (126, 128, "two.", (126,)),
    (128, 129.65, "mate is next.", (128,)),
    (129.72, 131.25, "time {stopped.}", (129.72,)),
    (131.35, 133.85, "four passes.|{one shot.}", (131.35, 132.35)),
    (134, 135.9, "{one.}", (134,)),
    (136, 137.9, "{two.}", (136,)),
    (138, 140.6, "{three.}", (138,)),
    (141, 142.3, "{four.}", (141,)),
    (146, 149.9, "{mate.}", (146,)),
    (150, 153, "black resigned|{before the shot.}", (150, 151)),
    (153.25, 156.3, "it was not {luck.}", (153.25,)),
    (156.6, 160.7, "he was {waiting}|there.", (156.6, 158)),
]
TAG = (141, 142.95, "what black saw coming")          # small, over the two moves that were not played


class Piece:
    def __init__(s, pt, white, sq):
        s.pt, s.white = pt, white
        s.path = [(-99.0, sq, -1)]
        s.dead = None


def load():
    """the game plus the two moves that were not played (index 73 Kxf8, 74 Rd8 mate)"""
    g = chess.pgn.read_game(open(PGN))
    b = g.board()
    at, pcs, plies = {}, [], []
    for sq, p in sorted(b.piece_map().items()):
        at[sq] = Piece(p.piece_type, p.color, sq)
        pcs.append(at[sq])
    mv = list(g.mainline_moves())
    assert len(mv) == 73 and g.headers["Result"] == "1-0"
    mv += [chess.Move.from_uci("g8f8"), chess.Move.from_uci("d1d8")]
    land = LAND | {73: TAKE, 74: DROP}
    for i, m in enumerate(mv):
        assert m in b.legal_moves and not b.is_en_passant(m) and not m.promotion
        t, cap = T(land[i]), None
        if b.is_capture(m):
            cap = at.pop(m.to_square)
        x = at.pop(m.from_square)
        if cap:
            cap.dead = (t, i, x)
        r = dict(i=i, san=b.san(m), no=i // 2 + 1, white=b.turn, pc=x, frm=m.from_square, to=m.to_square, cap=cap, t=t, rook=None)
        x.path.append((t, m.to_square, i))
        at[m.to_square] = x
        if b.is_castling(m):
            f, to = (m.to_square + 1, m.to_square - 1)
            k = at.pop(f)
            k.path.append((t, to, i))
            at[to] = k
            r["rook"] = k
        b.push(m)
        r.update(check=b.is_check(), mate=b.is_checkmate(), fen=b.fen())
        plies.append(r)
    assert b.is_checkmate()
    rook = at[chess.D8]
    assert rook.path[-2][2] == 48 and plies[48]["san"] == "Rdd1"      # he went back on move 25 and stood there until the last move
    return pcs, plies, b


def clock(t, plies):
    """the match clock: 0:00 at the kick-off, 90:00 on 33...Qf4, then 90+1 .. 90+5"""
    ts = [r["t"] for r in plies]
    n = sum(t >= x for x in ts)                         # plies landed
    if n < 66:
        a, b = (ts[0] - .3, ts[0]) if n == 0 else (ts[n - 1], ts[n])
        f = min(1, max(0, (t - a) / (b - a)))
        m = max(0, (n + f - 1) if n else 0) / 65 * 90
        return f"{int(m):02d}:{int(m * 60 % 60):02d}"
    k = (n - 66 + 1) // 2
    return "90:00" if k == 0 else f"90+{k}"


def men(fen, skip=()):
    """who stands where: (kind, white, x, y) in board squares"""
    n = {1: "pawn", 2: "knight", 3: "bishop", 4: "rook", 5: "queen", 6: "king"}
    return [(n[p.piece_type], p.color, chess.square_file(q) + .5, chess.square_rank(q) + .5) for q, p in chess.Board(fen).piece_map().items() if chess.square_name(q) not in skip]


if __name__ == "__main__":
    _, L, b = load()
    for r in L:
        print(r["i"], f"{r['no']}{'.' if r['white'] else '...'}{r['san']}", "beat %.2f  %.2f s" % (B_IN + r["t"] / BEAT, r["t"]), clock(r["t"] + .01, L), "NOT PLAYED" if r["i"] > 72 else "")
    print("length %.2f s, %d frames, song from %.3f s" % (DUR, NF, S_IN))
    for a, b, tx, on in SUBS:
        ls = tx.split("|")
        assert len(ls) == len(on) and on[0] == a, tx
        short = min(b - o for o in on) * BEAT
        print("%6.2f - %6.2f  %.2f s (last line %.2f s)  %s" % (a, b, (b - a) * BEAT, short, tx))
        assert short >= .8, tx
    assert all(SUBS[i][1] <= SUBS[i + 1][0] for i in range(len(SUBS) - 1))
