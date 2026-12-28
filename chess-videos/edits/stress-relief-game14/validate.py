"""Truth checks: moves, clocks, captions, beats. Run before a render."""
import io
import sys
from pathlib import Path

import chess
import chess.pgn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import page  # noqa: E402
import plan  # noqa: E402
from plan import CAPS, LAND, k_of, t_of  # noqa: E402

g, end = plan.game()
nd = list(chess.pgn.read_game(open(plan.PGN)).mainline())
assert len(g) == len(LAND) == len(nd) == 116 and all(a < b for a, b in zip(LAND, LAND[1:]))
b = chess.Board()
for m, x in zip(g, nd):                                        # what the page shows = python-chess, ply by ply
    assert {s: p.symbol() for s, p in b.piece_map().items()} == m["before"] and b.san(x.move) == m["san"]
    pos = dict(m["before"])
    if m["cap"] is not None:
        pos.pop(m["cap"])
    pos[m["b"]] = pos.pop(m["a"])
    if m["rook"]:
        pos[m["rook"][1]] = pos.pop(m["rook"][0])
    b.push(x.move)
    assert pos == m["after"] == {s: p.symbol() for s, p in b.piece_map().items()}
    assert m["clk"] == int(x.clock())
assert b.fen() == end.fen() and b.board_fen() == "8/8/8/4kp2/6p1/4K1P1/8/8"
print("ok 116 plies legal and in order, clocks = PGN, final position", b.board_fen())
worst = 0
for k in LAND:                                                 # first video frame that shows the landing against the beat
    i = next(i for i in range(int(t_of(k) * 30) - 3, plan.NF) if plan.START + plan.drawing(i) / plan.Q >= k)
    worst = max(worst, abs(i / 30 - t_of(k)))
assert all(k * 2 == int(k * 2) for k in LAND)
print("ok landings on beats or half beats; frame error at most %.1f ms" % (worst * 1000))
gaps = [(y - x) * plan.T for x, y in zip(LAND, LAND[1:])]
print("ply gap min %.3f s, median %.3f s, first 104 plies mean %.3f s" % (min(gaps), sorted(gaps)[57], sum(gaps[:103]) / 103))
span = lambda s: next((a, e) for a, e, L, _ in CAPS if s in L)
seen = lambda s: [i for i in range(116) if LAND[i] < span(s)[1] and (LAND[i + 1] if i < 115 else 1e9) > span(s)[0]]
clk = lambda i: (g[i - (i % 2)]["clk"], g[i - 1 + (i % 2)]["clk"])   # (white, black) after ply i
d = [(clk(i)[1] - clk(i)[0]) / 60 for i in seen("Ding is 30 minutes")]
print("clock gap during the caption, min:", [round(x, 1) for x in d]); assert 27.5 <= min(d) and max(d) <= 32.5
mat = lambda i: "".join(sorted(g[i]["after"].values()))
assert all("q" not in mat(i).lower() for i in seen("Queens off.")[1:]), "queens"
print("queens on during 'Queens off.':", [g[i]["san"] for i in seen("Queens off.") if "q" in mat(i).lower()])
assert all(sorted(p for p in mat(i) if p not in "KkPp") == ["B", "R", "b", "r"] for i in seen("Rook and bishop each."))
i8 = [i for i in seen("Down to 8 minutes.") if g[i]["clk"] // 60 == 8 and i % 2 == 0]
assert i8 and g[78]["clk"] - g[76]["clk"] > 29 * 60
print("8 minutes:", [(g[i]["san"], g[i]["clk"]) for i in i8], "after move 40:", g[78]["clk"])
assert all(mat(i).count("p") - mat(i).count("P") == 1 for i in seen("White is a pawn down.") if g[i]["cap"] is None), "pawn down"
print("pawns during caption:", [(g[i]["san"], mat(i).count("P"), mat(i).count("p")) for i in seen("White is a pawn down.")][:4])
ev = [n.eval() for n in nd]
for s in ("So is the board.", "Dead level.", "Still equal."):
    e = [ev[i].white().score() for i in seen(s)]
    print(s, "eval range (cp, PGN):", min(e), max(e)); assert max(map(abs, e)) <= 40
a = span("One rook move")[0]
assert t_of(a) - t_of(81) >= 1.0 and max(e for _, e, L, _ in CAPS if e < 200 and e <= 81) < 63
print("first caption after 55.Rf2: %.2f s after the landing; none between %.1f s and it" % (t_of(a) - t_of(81), t_of(55)))
for x, y in zip(CAPS, CAPS[1:]):
    assert x[1] <= y[0]
for a, e, L, S in CAPS:
    e = min(e, 121)
    w = max(page.layout(s, z)[1] for s, z in zip(L, S))
    print("  %5.2f-%5.2f s (%.1f s) right edge %4.0f  %s" % (t_of(a), t_of(e), t_of(e) - t_of(a), 84 + w, " / ".join(L))); assert 84 + w < 1000
