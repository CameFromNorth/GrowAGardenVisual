"""Everything the subtitles claim about the moves, checked with python-chess and Stockfish -> facts.json"""
import json
from pathlib import Path

import chess
import chess.engine
import chess.pgn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
g = chess.pgn.read_game(open(ROOT / "edits/games/alekhine-feldt-1916.pgn"))
e = chess.engine.SimpleEngine.popen_uci(str(ROOT / "vendor/sf"))
e.configure({"Threads": 2, "Hash": 512})


def sc(s):
    s = s.white()
    return f"M{s.mate()}" if s.is_mate() else s.score()


b = g.board()
out = dict(plies=[])
for i, m in enumerate(g.mainline_moves()):
    d = 26 if i >= 26 else 20
    top = [(b.san(x["pv"][0]), sc(x["score"])) for x in e.analyse(b, chess.engine.Limit(depth=d), multipv=3)]
    san = b.san(m)
    if i == 31:                                       # 16.Qxe6+: what if the king takes?
        c = b.copy()
        k = c.parse_san("Kxe6")
        c.push(k)
        c.push_san("Ng5")
        out["kxe6_ng5_is_mate"] = c.is_checkmate()
    b.push(m)
    out["plies"].append(dict(i=i, san=san, top3=top, legal=b.legal_moves.count(), check=b.is_check(), mate=b.is_checkmate()))
    print(i, san, top, "legal replies", b.legal_moves.count(), "CHECK" if b.is_check() else "", "MATE" if b.is_checkmate() else "", flush=True)
    if i == 32:                                       # 17.g4: every reply loses to mate in one
        r = {}
        for q in list(b.legal_moves):
            c = b.copy()
            s = c.san(q)
            c.push(q)
            r[s] = [c.san(x) for x in c.legal_moves if (lambda z: (z.push(x), z.is_checkmate())[1])(c.copy())]
        out["g4_replies"] = r
        print("after 17.g4:", r)
out["fen"] = b.fen()
print(b)
json.dump(out, open(HERE / "facts.json", "w"), indent=1)
e.quit()
