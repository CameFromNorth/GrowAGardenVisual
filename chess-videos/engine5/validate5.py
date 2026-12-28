"""Stil 5 truth checks: moves, final position, clocks against the PGN, badges, timing, and the claims in the captions."""
import io
from pathlib import Path

import chess
import chess.pgn

from . import duel

ROOT = Path(__file__).resolve().parent.parent


def check(sc, verbose=True):
    ok = []
    g, L, d = sc["game"], sc["land"], sc["duel"]
    pg = chess.pgn.read_game(open(ROOT / "scripts5" / f"{sc['id']}.pgn"))
    b, cl = chess.Board(), [180.0, 180.0]
    nodes = list(pg.mainline())
    assert len(nodes) == len(g["moves"]) == len(g["classes"]) == len(d["clocks"])
    for i, nd in enumerate(nodes):
        assert b.san(nd.move) == g["moves"][i] == g["classes"][i]["san"], i
        cl[i % 2] = float(nd.clock())
        assert max(abs(cl[0] - d["clocks"][i][0]), abs(cl[1] - d["clocks"][i][1])) < 0.051, i
        b.push(nd.move)
    assert b.fen().split()[0] == pg.headers["CurrentPosition"].split()[0] and b.is_insufficient_material()
    ok.append(f"{len(nodes)} legal plies = PGN, clocks = PGN %clk, final position = CurrentPosition, insufficient material")
    pl = [c["n"] for s in sc["shots"] for c in s["cues"] if c["do"] == "ply"]
    assert pl == list(range(len(nodes))), "every ply once, in order"
    tl = duel.compile5(sc)
    beat = 60 / sc["bpm"]
    off = [abs((t - sc["first_beat"]) / beat * 2 - round((t - sc["first_beat"]) / beat * 2)) * beat / 2 for t in tl.ply_t]
    assert max(off) < 1e-3 and all(abs(tl.ply_t[i] - (sc["first_beat"] + L[i] * beat)) < 1e-6 for i in range(len(L)))
    halves = [i for i in range(1, len(L)) if L[i] - L[i - 1] < 1]
    assert min(halves) >= 88 and len(halves) <= 10
    ok.append(f"landings on the grid (max {max(off) * 1000:.2f} ms), half-beat plies {len(halves)}, all from move 45 on")
    # clocks on screen: value shown right after each landing
    from engine4.timeline4 import readout
    u = duel.DuelUI.__new__(duel.DuelUI)
    u.tl, u.d = tl, d
    for i, t in enumerate(tl.ply_t):
        for j, side in enumerate(("white", "black")):
            v, turn, n = u.clock(side, t + 1e-6)
            assert n == i + 1 and abs(v - d["clocks"][i][j]) < 0.02, (i, side, v)
    # claims
    ev = [readout(g["classes"], i)[1] for i in range(len(nodes))]
    seen = lambda b0, b1: [i for i in range(len(L)) if L[i] <= b1 and (i + 1 == len(L) or L[i + 1] > b0)]
    t0, txt = 0.0, {}
    for s in sc["shots"]:
        for c in s["cues"]:
            if c["do"] == "text":
                txt[c["text"]] = (t0 + c["at"], t0 + c["at"] + c["for"])
        t0 += s["dur"]
    for p in d["pops"]:
        txt[p["text"]] = (p["at"], p["at"] + p["for"])
    e = lambda k: [ev[i] for i in seen(*txt[k])]
    assert max(e("The engine hates it.")) <= -170
    assert min(e("But the gap is closing.")) >= -100 and min(ev[11:27]) <= -250
    assert all(abs(x) <= 35 for x in e("Equal. Against Hikaru."))
    assert min(e("HE'S WINNING")) >= 300 and min(e("Wait…")) >= 150
    i = seen(*txt["Rook vs bishop and knight."])
    bb = chess.Board()
    for k, m in enumerate(g["moves"]):
        bb.push_san(m)
        if k in i:
            c = lambda col: "".join(sorted(p.symbol().upper() for p in bb.piece_map().values() if p.color == col and p.piece_type not in (1, 6)))
            assert c(True) == "R" and c(False) == "BN", (k, c(True), c(False))
    assert all(d["clocks"][k][1] < d["clocks"][k][0] for k in seen(*txt["Hikaru has less time."]))
    assert g["classes"][86]["class"] == "blunder" and abs(ev[86]) <= 30
    ok.append("captions checked against the engine table, the material and the clocks: " + ", ".join(repr(k) for k in txt))
    if verbose:
        for x in ok:
            print("  ok", x)
    return ok
