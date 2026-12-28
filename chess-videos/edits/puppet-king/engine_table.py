"""Stockfish table for the game: white-POV value after every ply + MultiPV 3 before every ply -> evals.json"""
import json
import sys
from pathlib import Path

import chess
import chess.engine
import chess.pgn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
g = chess.pgn.read_game(open(ROOT / "edits/games/polugaevsky-nezhmetdinov-1958.pgn"))
e = chess.engine.SimpleEngine.popen_uci(str(ROOT / "vendor/sf"))
e.configure({"Threads": 1, "Hash": 512})


def sc(s):
    s = s.white()
    return f"M{s.mate()}" if s.is_mate() else s.score()


b = g.board()
rows = []
for i, m in enumerate(g.mainline_moves()):
    d = 26 if i >= 34 else 22
    before = e.analyse(b, chess.engine.Limit(depth=d), multipv=3)
    top = [(b.san(x["pv"][0]), sc(x["score"])) for x in before]
    san = b.san(m)
    b.push(m)
    if b.is_game_over():
        val = sc(before[0]["score"]); dep = 0; pv = []
    else:
        r = e.analyse(b, chess.engine.Limit(depth=d))
        val, dep, pv = sc(r["score"]), r["depth"], b.variation_san(r["pv"][:6])
    rows.append(dict(i=i, san=san, after=val, depth=dep, top3=top, pv=pv, legal=b.legal_moves.count(), fen=b.fen()))
    print(i, san, "after", val, "d", dep, "| before top3", top, "| pv", pv, flush=True)
    json.dump(rows, open(HERE / "evals.json", "w"), indent=1)
e.quit()
