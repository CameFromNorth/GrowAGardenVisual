"""Stress Relief x Ding-Gukesh game 14: every time in the edit, in song beats (k), plus the game data.

Beat k of the song is at 99.910 + k * 0.38842 s (measured, song_analysis.py). Phrases start at multiples of 16; the band stops
at k = 63, returns thin at 81 and in full at 112. One drawing lasts a quarter beat (10.3 drawings per second).
"""
from pathlib import Path

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parents[2]
PGN = ROOT / "edits/games/ding-gukesh-2024-g14.pgn"
SONG = ROOT / "music_in/stress-relief-sped-up.mp3"
FPS, W, H = 30, 1080, 1920
T, K0_SONG = 0.38842, 99.910
START, END = -64, 132                       # song beats of the first and last frame
LEAD = 0.030                                # the cut starts 30 ms before beat START so the attack is whole
DUR = LEAD + (END - START) * T
NF = int(round(DUR * FPS))
SONG_IN = K0_SONG + START * T - LEAD
Q = 4                                       # drawings per beat


def t_of(k):
    return LEAD + (k - START) * T


def k_of(t):
    return START + (t - LEAD) / T


def drawing(i):
    """Index of the drawing shown in video frame i (n = 0 at beat START), rounded so a landing is at most half a frame off."""
    import math
    return math.floor((k_of((i + 0.5) / FPS) - START) * Q + 1e-6)


# ---- landings -------------------------------------------------------------------------------------------------------------
# bars of four beats: 4 = four plies, one per beat; 3 = three plies, 1.5 + 1.5 + 1 beats
BARS = [4, 4, 4, 3, 4, 3, 4, 4, 3, 3, 3, 3, 4, 3, 4, 4, 3, 3, 4, 4, 3, 3, 4, 4, 4, 3, 4, 3, 3]
LAND = []
for _j, _b in enumerate(BARS):
    LAND += [-56 + 4 * _j + o for o in ((0, 1, 2, 3) if _b == 4 else (0, 1.5, 3))]
LAND += [60, 62]                            # 52.Ra4 Rb2: last plies with the band
LAND += [65, 68, 72, 76]                    # Ba8 Kf6 Rf4 Ke5, in the silence
LAND += [81]                                # 55.Rf2
LAND += [91, 94, 98, 102, 104, 107, 110]    # Rxf2 Kxf2 Bd5 Bxd5 Kxd5 Ke3 Ke5
FLOOD = 112

# ---- captions: (from beat, to beat, lines, size) ----------------------------------------------------------------------------
CAPS = [
    (-56, -45.5, ["Ding vs Gukesh", "World Championship 2024"], (92, 54)),
    (-34.5, -29, ["Ding is 30 minutes", "behind on the clock."], (72, 72)),
    (-27, -15.5, ["The match is level.", "So is the board."], (80, 80)),
    (-13, -5, ["Pieces come off."], (96,)),
    (11, 19.25, ["Queens off.", "Dead level."], (92, 92)),
    (20, 29.5, ["Rook and bishop each."], (72,)),
    (31, 37.5, ["Down to 8 minutes.", "Move 40 adds 30."], (76, 76)),
    (47, 56, ["White is a pawn down.", "Still equal."], (68, 88)),
    (84, 95.5, ["One rook move", "decides the title."], (84, 84)),
    (102.5, 109.5, ["The pawn ending", "is lost."], (84, 84)),
    (112, 999, ["18 years old.", "World champion."], (112, 104)),
]


def game():
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), []
    for nd in g.mainline():
        m, p = nd.move, b.piece_at(nd.move.from_square)
        cap = None
        if b.is_en_passant(m):
            cap = chess.square(chess.square_file(m.to_square), chess.square_rank(m.from_square))
        elif b.is_capture(m):
            cap = m.to_square
        rook = None
        if b.is_castling(m):
            r = chess.square_rank(m.from_square)
            rook = (chess.square(7, r), chess.square(5, r)) if chess.square_file(m.to_square) == 6 else (chess.square(0, r), chess.square(3, r))
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san = b.san(m)
        b.push(m)
        out.append(dict(san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=rook, before=before,
                        after={s: q.symbol() for s, q in b.piece_map().items()}, clk=int(nd.clock()), check=b.is_check()))
    return out, b


if __name__ == "__main__":
    g, b = game()
    assert len(g) == len(LAND) == 116
    assert all(x < y for x, y in zip(LAND, LAND[1:]))
    gaps = [y - x for x, y in zip(LAND, LAND[1:])]
    print("dur %.3f s, %d frames, song from %.3f" % (DUR, NF, SONG_IN), {x: gaps.count(x) for x in sorted(set(gaps))})
    for i, (m, k) in enumerate(zip(g, LAND)):
        print(f"{i//2+1}{'.' if i%2==0 else '...'}{m['san']:7s} k{k:6.1f} t{t_of(k):6.2f} clk {m['clk']//3600}:{m['clk']//60%60:02d}:{m['clk']%60:02d}", end="\n" if i % 4 == 3 else " | ")
    for c in CAPS:
        print("%.2f-%.2f" % (t_of(c[0]), t_of(c[1])), c[2])
