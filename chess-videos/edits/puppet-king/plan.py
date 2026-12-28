"""Every time in the edit.  Times are song beats; the video starts with the song's first sample.

Song grid (measure.py): beat n = 0.138 + n * 60/210 s.  The intro stops dead on beats 2, 10, 18, 26 and 30 and hits on 0, 4, 12, 20, 28;
verse from 32, chorus on 96.  In the chorus the energy dips on 99, 107, 115 ... and hits one beat later: 100, 108, 116, 124, 132, 140, 148.
"""
from pathlib import Path

import chess
import chess.pgn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PGN = ROOT / "edits/games/polugaevsky-nezhmetdinov-1958.pgn"
SONG = ROOT / "music_in/discord-remix-eurobeat-brony.mp3"
FPS, BEAT, PHASE = 30, 60 / 210, .138
B_END = 160
NF = int((PHASE + B_END * BEAT) * FPS)                 # the last frame ends just before the hit on beat 160
DUR = NF / FPS


def T(b):
    return PHASE + b * BEAT


# landing beat of every ply (0..65)
LAND = dict(zip(range(16), (8, 9, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24, 25)))      # time lapse, frozen in the song's silences
LAND |= {i: 32 + 2 * (i - 16) for i in range(16, 47)}                                            # verse: 9.Bd3 on 32 ... 24.Rh1 on 92
LAND |= {47: 96, 48: 104, 49: 108, 50: 112, 51: 116, 52: 120, 53: 124, 54: 126, 55: 128, 56: 130, 57: 132, 58: 134, 59: 136, 60: 138,
         61: 140, 62: 142, 63: 144, 64: 146, 65: 148}

# subtitles: from, to, text ({} = red)
SUBS = [
    (-9, 6.6, "this king thinks he is {free.}"),
    (25.4, 27.9, "sochi, 1958."),
    (28.0, 31.9, "nezhmetdinov holds the {strings.}"),
    (34.0, 39.0, "white does not {see} them."),
    (44.0, 48.6, "the king closes the {door.}"),
    (69.8, 75.2, "but the black queen is already {inside.}"),
    (79.0, 84.6, "so the king {runs.}"),
    (96.8, 102.4, "black lets the {queen} go."),
    (103.8, 107.6, "white {takes} her."),
    (112.4, 115.7, "the strings pull {tighter.}"),
    (116.2, 120.6, "then one {quiet} move."),
    (149.6, 152.45, "white resigns. {curtain.}"),
    (152.5, 159.2, "rashid nezhmetdinov|{never} became a grandmaster."),
]
# tag at the king: check ply -> (from, to); the number is counted from the position, not typed
TAGS = {41: (82.0, 83.9), 49: (108.2, 111.6), 53: (124.2, 125.9), 57: (132.2, 133.7), 59: (136.2, 137.7), 61: (140.2, 141.7), 63: (144.2, 145.7), 65: (148.2, 150.0)}
WALK = ("g1", "f2", "e3", "d4", "c4", "b5", "a5")
WALK_T = (150.3, 153.6)                                 # when the red thread is drawn


class Piece:
    def __init__(s, pt, white, sq, idx):
        s.pt, s.white, s.home, s.idx = pt, white, sq, idx
        s.path = [(-99.0, sq, -1)]                      # (landing time, square, ply)
        s.dead = None                                   # (time, ply, capturing piece)


def load():
    g = chess.pgn.read_game(open(PGN))
    b = g.board()
    at, pcs, plies = {}, [], []
    for sq, p in sorted(b.piece_map().items()):
        x = Piece(p.piece_type, p.color, sq, len(pcs))
        pcs.append(x)
        at[sq] = x
    for i, m in enumerate(g.mainline_moves()):
        assert m in b.legal_moves
        t, cap, capsq = T(LAND[i]), None, None
        if b.is_capture(m):
            capsq = m.to_square + (-8 if b.turn else 8) if b.is_en_passant(m) else m.to_square
            cap = at.pop(capsq)
        x = at.pop(m.from_square)
        if cap:
            cap.dead = (t, i, x)
        r = dict(i=i, san=b.san(m), white=b.turn, pc=x, frm=m.from_square, to=m.to_square, cap=cap, capsq=capsq, t=t, rook=None, ep=b.is_en_passant(m), no=i // 2 + 1)
        x.path.append((t, m.to_square, i))
        at[m.to_square] = x
        if b.is_castling(m):
            f, to = (m.to_square + 1, m.to_square - 1)
            k = at.pop(f)
            k.path.append((t, to, i))
            at[to] = k
            r["rook"] = (k, f, to)
        b.push(m)
        r["check"] = b.is_check()
        r["legal"] = b.legal_moves.count()
        r["fen"] = b.fen()
        r["wk"] = b.king(True)
        plies.append(r)
    assert len(plies) == 66 and g.headers["Result"] == "0-1"
    occ = {x.path[-1][1]: (x.pt, x.white) for x in pcs if not x.dead}
    assert occ == {s: (p.piece_type, p.color) for s, p in b.piece_map().items()}
    return pcs, plies, b


if __name__ == "__main__":
    pcs, plies, b = load()
    for r in plies:
        print(r["i"], f"{r['no']}{'.' if r['white'] else '...'}{r['san']}", "beat", LAND[r["i"]], "t=%.3f" % r["t"], "CHECK legal %d" % r["legal"] if r["check"] else "")
    print("frames", NF, "dur %.3f" % DUR, "end beat %.2f" % ((DUR - PHASE) / BEAT))
