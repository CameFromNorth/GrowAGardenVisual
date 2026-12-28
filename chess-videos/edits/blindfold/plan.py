"""Every time in the edit, in song beats.  The video starts with the song's first sample.
beat n = 0.2703 + n * 0.59031 s.  Chorus 0-32, the groove drops in on 32, next verse on 64 (= where we stop and start again)."""
from pathlib import Path

import chess
import chess.pgn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PGN = ROOT / "edits/games/alekhine-feldt-1916.pgn"
SONG = ROOT / "music_in/gotham-ordinary-life-boosted-sped-up.mp3"
FPS, BEAT, PHASE = 30, .59031, .2703
B_END = 64
NF = int((PHASE + B_END * BEAT) * FPS)
DUR = NF / FPS


def T(b):
    return PHASE + b * BEAT


LAND = {i: 4 + i for i in range(29)}                    # one ply per beat; 15.Nf7 on 32
LAND |= {29: 35, 30: 37, 31: 47, 32: 50, 33: 52, 34: 54}
VAR = (42, 44)                                          # not played: 16...Kxe6 lands, 17.Ng5 mate lands

# the poem: from, to, lines ({} = teal), small mark above ("_..." = small line below), beat on which each line flips
SUBS = [
    (-9, 3.2, "he won this game|in the {dark.}", "", None),
    (4.1, 7.75, "1916.|a {war} hospital.", "", None),
    (8.0, 11.6, "his rival|had the {board.}", "", None),
    (12.0, 14.75, "he had only|the {dark.}", "", None),
    (15.0, 17.7, "he heard|the {moves,}", "", None),
    (18.0, 21.6, "and the dark|became a {board.}", "", None),
    (22.0, 26.12, "five boards.|one {mind.}", "", (22, 24)),
    (32.1, 35.8, "first he gave|his {knight,}", "", None),
    (37.1, 40.4, "then he offered|his {queen.}", "", None),
    (40.9, 43.65, "{take} her,", "not played", None),
    (44.0, 46.2, "and it is {over.}", "not played", None),
    (46.75, 49.55, "the king ran|into the {night.}", "", None),
    (50.0, 53.4, "he was|already {there.}", "", None),
    (54.0, 56.7, "{checkmate.}", "", None),
    (57.2, 59.75, "he {never} saw|a single move.", "", None),
    (60.0, 63.5, "11 years later|the world {saw} him.", "_world champion, 1927", None),
]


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
    for i, m in enumerate(g.mainline_moves()):
        assert m in b.legal_moves
        t, cap = T(LAND[i]), None
        if b.is_capture(m):
            assert not b.is_en_passant(m)
            cap = at.pop(m.to_square)
        x = at.pop(m.from_square)
        if cap:
            cap.dead = (t, i, x)
        r = dict(i=i, san=b.san(m), white=b.turn, pc=x, frm=m.from_square, to=m.to_square, cap=cap, t=t, rook=None)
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
    assert len(plies) == 35 and b.is_checkmate() and g.headers["Result"] == "1-0"
    occ = {x.path[-1][1]: (x.pt, x.white) for x in pcs if not x.dead}
    assert occ == {s: (p.piece_type, p.color) for s, p in b.piece_map().items()}
    return pcs, plies, b


if __name__ == "__main__":
    _, L, b = load()
    for r in L:
        print(r["i"], r["san"], "beat", LAND[r["i"]], "t %.2f" % r["t"], "x" if r["cap"] else "", "+" if r["check"] else "", "MATE" if r["mate"] else "")
    print("frames", NF, "=", round(DUR, 3), "s")
    for a, z, t, m, _ in SUBS:
        n = len(t.replace("|", " ").split())
        d = min(T(z), DUR) - max(0, T(a))
        print(f"{max(0, T(a)):6.2f} {d:5.2f} s {d / n:5.2f} s/word", t, m)
