"""Every move of the composed game with its beat in the song, who gives check, what falls and the engine's view -> moves.json"""
import json
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.engine
import chess.pgn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LATE = {33: 112, 34: 114, 35: 118, 36: 119, 37: 122, 38: 123, 39: 124, 40: 125, 41: 126, 42: 127, 59: 136, 60: 137, 61: 138, 62: 143.4, 63: 148}


def beat(ply):
    if ply in LATE:
        return LATE[ply]
    return 96 + (ply - 1) / 2 if ply <= 32 else 128 + (ply - 43) / 2


def mates(b):
    """the moves that would mate at once"""
    out = []
    for m in list(b.legal_moves):
        s = b.san(m)
        b.push(m)
        if b.is_checkmate():
            out.append(s)
        b.pop()
    return out


def judge(fen):
    e = chess.engine.SimpleEngine.popen_uci(str(ROOT / "vendor/sf"))
    e.configure({"Threads": 1, "Hash": 64})
    b = chess.Board(fen)
    s = None if b.is_game_over() else e.analyse(b, chess.engine.Limit(depth=17, time=2.5))["score"].white()
    e.quit()
    return {"mate": 0} if s is None else {"mate": s.mate()} if s.is_mate() else {"cp": s.score()}


if __name__ == "__main__":
    g = chess.pgn.read_game(open(ROOT / "edits/games/two-guns-composed.pgn"))
    b, rows, fens = g.board(), [], [g.board().fen()]
    for i, m in enumerate(g.mainline_moves(), 1):
        san, got = b.san(m), b.piece_at(m.to_square)
        b.push(m)
        rows.append(dict(ply=i, beat=beat(i), san=san, frm=chess.square_name(m.from_square), to=chess.square_name(m.to_square), takes=chess.piece_name(got.piece_type) if got else None,
                         checkers=[chess.square_name(q) for q in b.checkers()], replies=b.legal_moves.count(), mate_in_one=mates(b), fen=b.fen()))
        fens.append(b.fen())
    with Pool(4) as p:
        ev = p.map(judge, fens, chunksize=1)
    for r, e in zip(rows, ev[1:]):
        r["eval"] = e
    json.dump(rows, open(HERE / "moves.json", "w"), indent=0)
    assert all(rows[i]["beat"] < rows[i + 1]["beat"] for i in range(len(rows) - 1))
    refused = [r["ply"] for r, n in zip(rows, rows[1:]) if r["ply"] % 2 == 0 and r["mate_in_one"] and not n["san"].endswith("#")]
    print("white had mate in one and played on:", len(refused), refused)
    print("every white move from 18 on is a check:", all(r["checkers"] for r in rows[34::2]), len(rows[34::2]))
    for r in rows[31:]:
        print("%2d %6.1f %-6s %-7s check from %-6s replies %2d  %-12s mate in one: %s" % (r["ply"], r["beat"], r["san"], r["takes"] or "", ",".join(r["checkers"]), r["replies"], r["eval"], " ".join(r["mate_in_one"])))
