"""Stockfish on every position of the film -> evals.json {epd: ["cp"|"mate", value from White's side, depth, line]}"""
import json

import chess
import chess.engine

import plan as P

DEPTH = 26


def positions():
    seen = {}
    for _, _, _, b, ms in P.sections():
        b = b.copy()
        seen[b.epd()] = b.copy()
        for _, m, _ in ms:
            b.push(m)
            seen[b.epd()] = b.copy()
    return seen


if __name__ == "__main__":
    out = {}
    with chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf")) as e:
        e.configure(dict(Threads=1, Hash=256))
        for k, b in positions().items():
            if b.is_checkmate():
                out[k] = ["mate", 0, 0, ""]
                continue
            e.configure({"Clear Hash": None})
            i = e.analyse(b, chess.engine.Limit(depth=DEPTH), game=object())
            s = i["score"].white()
            out[k] = ["mate", s.mate(), i["depth"], b.variation_san(i["pv"][:8])] if s.is_mate() else ["cp", s.score(), i["depth"], b.variation_san(i["pv"][:8])]
            print(k, out[k], flush=True)
    json.dump(out, open(P.HERE / "evals.json", "w"), indent=1)
