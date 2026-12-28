"""Stockfish depth-24 evaluation after every ply -> evals.json (white's view, centipawns or mate)."""
import json
from pathlib import Path
import chess, chess.engine, chess.pgn
ROOT = Path(__file__).resolve().parents[2]
g = chess.pgn.read_game(open(ROOT / "edits/games/byrne-fischer-1956.pgn"))
e = chess.engine.SimpleEngine.popen_uci(str(ROOT / "vendor/sf")); e.configure({"Threads": 2, "Hash": 1024})
b = g.board(); out = []; mv = [n.move for n in g.mainline()]
def ev(b):
    if b.is_checkmate(): return {"cp": None, "mate": 0, "best": None, "depth": 0}
    i = e.analyse(b, chess.engine.Limit(depth=24)); s = i["score"].white()
    return {"cp": s.score(), "mate": s.mate(), "best": b.san(i["pv"][0]), "pv": b.variation_san(i["pv"][:8]), "depth": i["depth"]}
out.append({"san": None, **ev(b)})
for m in mv:
    s = b.san(m); b.push(m); out.append({"san": s, **ev(b)}); print(len(out) - 1, s, out[-1], flush=True)
e.quit(); json.dump(out, open(ROOT / "edits/fischer-arcade/evals.json", "w"), indent=0)
