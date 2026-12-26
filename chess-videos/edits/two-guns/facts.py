"""Everything the film claims about the finish, checked with python-chess and Stockfish -> facts.json"""
import json
from pathlib import Path

import chess
import chess.engine
import chess.pgn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
g = chess.pgn.read_game(open(ROOT / "edits/games/vidmar-euwe-1929.pgn"))
e = chess.engine.SimpleEngine.popen_uci(str(ROOT / "vendor/sf"))
e.configure({"Threads": 2, "Hash": 512})


def sc(s):
    s = s.white()
    return f"M{s.mate()}" if s.is_mate() else s.score()


b = g.board()
out = dict(plies=[])
for i, m in enumerate(g.mainline_moves()):
    san = b.san(m)
    r = dict(i=i, san=san, no=i // 2 + 1, white=b.turn, cap=b.is_capture(m), castle=b.is_castling(m), ep=b.is_en_passant(m), promo=bool(m.promotion), frm=chess.square_name(m.from_square), to=chess.square_name(m.to_square))
    if i >= 58:
        r["top"] = [(b.san(x["pv"][0]), sc(x["score"])) for x in e.analyse(b, chess.engine.Limit(depth=26), multipv=4)]
    b.push(m)
    r.update(check=b.is_check(), legal=b.legal_moves.count(), mate=b.is_checkmate())
    out["plies"].append(r)
    print(i, f"{r['no']}{'.' if r['white'] else '...'}{san}", r["frm"], r["to"], "x" if r["cap"] else "", "+" if r["check"] else "", "castle" if r["castle"] else "", r.get("top", ""), "legal", r["legal"], flush=True)
print(b)
print(b.fen(), "legal replies:", [b.san(x) for x in b.legal_moves])
out["fen"] = b.fen()
fin = {}
for x in list(b.legal_moves):
    c = b.copy()
    s = c.san(x)
    c.push(x)
    fin[s] = [c.san(y) for y in c.legal_moves if (lambda z: (z.push(y), z.is_checkmate())[1])(c.copy())]
print("after 37.Qf8+:", fin)
out["after_Qf8"] = fin
c = b.copy()
c.push_san("Kxf8")
c.push_san("Rd8")
print(c, c.is_checkmate(), c.fen())
out["mate_fen"] = c.fen()
json.dump(out, open(HERE / "facts.json", "w"), indent=1)
e.quit()
