"""Every time in the film, in beats of the song (beat k = k * BEAT seconds into the song, phase 0).  The film is beats 76 to 161.5."""
from pathlib import Path

import chess
import chess.pgn

from tempo import B_END, B_IN, BEAT, FPS, PHASE, T      # noqa: F401

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PGN = ROOT / "edits/games/two-guns-composed.pgn"        # our own game, never played
SONG = ROOT / "music_in/montagem-signal-ultra-slowed.mp3"      # the owner's song, private
BUILD = ROOT / "build/edits/two-guns"
S_IN = PHASE + B_IN * BEAT                              # the film starts here in the song

# landings.  32 = 17.Bf6, 33 = 17...Qxb2, 34 = 18.Rxg7+ ... 60 = 31.Rxh7+ (double check), 62 = 32.Rh8 mate
KICK = 80
LAND = {i: KICK + i / 2 for i in range(32)} | {32: 96, 33: 98}
TAKES = {34: 112, 36: 116, 40: 120, 44: 124, 48: 127, 52: 130, 56: 133, 60: 140}                 # the eight men of the seventh rank
MEN = ["a7", "b7", "c7", "d7", "e7", "f7", "g7", "h7"]
KINDS = ["pawn", "bishop", "pawn", "pawn", "knight", "pawn", "pawn", "pawn"]
LAND |= TAKES
LAND |= {35: 113} | {i: 117 + (i - 37) for i in (37, 38, 39)} | {i: 121 + (i - 41) for i in (41, 42, 43)}
for a in (44, 48, 52):
    LAND |= {a + k: LAND[a] + .75 * k for k in (1, 2, 3)}
LAND |= {57: 133.75, 58: 134.5, 59: 135.25, 61: 140.3, 62: 144}
AIM = 96
OPEN = 98                                               # Qxb2: from now on the goal is open when the rook leaves
STOP = 104                                              # time stops
RUN = 111.2
LEFT = 136                                              # one left
DARK = 138.32                                           # everything black, the guns come
GUN1 = 140                                              # left leg, first gun: 31.Rxh7+, double check
GUN2 = 142.5                                            # right leg, second gun: the rook leaves h7
NET = 144                                               # 32.Rh8 mate
BOARD = 147
SMOKE = 150
ABOVE = 155
DUR = T(B_END)
NF = int(round(DUR * FPS))

# words: from, to, lines ({} = blue: White's side), the beats on which the lines land
SUBS = [
    (76, 78, "{one} rook.", (76,)),
    (78, 80, "eight|defenders.", (78, 78.5)),
    (82, 87, "every move|is a {pass.}", (82, 83)),
    (96, 98, "the bishop|{aims.}", (96, 97)),
    (98.6, 103.4, "if the rook leaves,|the goal is open.", (98.6, 100.6)),
    (104, 107.8, "he could|{end it} now.", (104, 105)),
    (108, 111.1, "he wanted|{all eight.}", (108, 109)),
    (147, 150, "{mate.}", (147,)),
    (150, 155, "you can stop|{one gun.}|{not two.}", (150, 151, 152.5)),
    (155.3, 160.7, "eight defenders.|{nobody left.}", (155.3, 157.5)),
]
# the count stands behind the men, as large as the picture allows: from, to, word
COUNT = [(112, 113.35, "one."), (116, 117.35, "two."), (120, 121.35, "three."), (124, 125.3, "four."), (127, 128.2, "five."), (130, 131.3, "six."), (133, 134.3, "seven."), (136, 137.72, "one left.")]


class Piece:
    def __init__(s, pt, white, sq):
        s.pt, s.white = pt, white
        s.path = [(-99.0, sq, -1)]
        s.dead = None


def load():
    g = chess.pgn.read_game(open(PGN))
    b = g.board()
    at, pcs, plies = {}, [], []
    for sq, p in sorted(b.piece_map().items()):
        at[sq] = Piece(p.piece_type, p.color, sq)
        pcs.append(at[sq])
    mv = list(g.mainline_moves())
    assert len(mv) == 63 and g.headers["Result"] == "1-0" and set(LAND) == set(range(63))
    for i, m in enumerate(mv):
        assert m in b.legal_moves and not b.is_en_passant(m) and not m.promotion
        if i > 34 and not b.turn:
            assert b.legal_moves.count() == 1           # Black never has a choice
        t, cap = T(LAND[i]), None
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
        r.update(check=b.is_check(), mate=b.is_checkmate(), fen=b.fen(), checkers=[chess.square_name(q) for q in b.checkers()])
        plies.append(r)
    assert b.is_checkmate() and not any(b.piece_at(chess.square(f, 6)) for f in range(8))                    # the seventh rank is empty
    hero = at[chess.H8]
    assert all(plies[i]["pc"] is hero and plies[i]["cap"] and chess.square_rank(plies[i]["to"]) == 6 for i in TAKES) and len(plies[60]["checkers"]) == 2
    return pcs, plies, b


def beaten(b):
    """who of the eight has been beaten at this beat: {square: beat}"""
    sq = {34: "g7", 36: "f7", 40: "e7", 44: "d7", 48: "c7", 52: "b7", 56: "a7", 60: "h7"}
    return {sq[i]: x for i, x in TAKES.items() if b >= x - 1e-6}


def clock(t, plies):
    """the match clock: 0:00 at the kick-off, 90:00 on 17.Bf6; then one added minute for every man he beats"""
    ts = [r["t"] for r in plies]
    b = B_IN + t / BEAT
    n = sum(t >= x for x in ts)
    if n < 33:
        a, z = (ts[0] - .3, ts[0]) if n == 0 else (ts[n - 1], ts[n])
        f = min(1, max(0, (t - a) / (z - a)))
        m = max(0, (n + f - 1) if n else 0) / 32 * 90
        return f"{int(m):02d}:{int(m * 60 % 60):02d}"
    k = len(beaten(b))
    return "90:00" if k == 0 else f"90+{k}"


if __name__ == "__main__":
    _, L, b = load()
    for r in L[30:]:
        print(r["i"], f"{r['no']}{'.' if r['white'] else '...'}{r['san']}", "beat %.2f  %.2f s" % (B_IN + r["t"] / BEAT, r["t"]), clock(r["t"] + .01, L))
    print("length %.2f s, %d frames, song from %.3f s" % (DUR, NF, S_IN))
    for a, z, tx, on in SUBS:
        ls = tx.split("|")
        assert len(ls) == len(on) and on[0] == a, tx
        short = min(z - o for o in on) * BEAT
        print("%6.2f - %6.2f  %.2f s (last line %.2f s)  %s" % (a, z, (z - a) * BEAT, short, tx))
        assert short >= .8 or a == 96, tx
    assert all(SUBS[i][1] <= SUBS[i + 1][0] for i in range(len(SUBS) - 1))
