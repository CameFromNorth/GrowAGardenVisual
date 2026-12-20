"""Engine move classification (chess.com-style colour language, our own rules, real Stockfish).

Model (documented in STYLE4.md):
  * Stockfish, Threads=1, Hash=64 MB, fixed depth, MultiPV -> deterministic; results cached in
    build/style4/cache/classify_<hash>.json.
  * Expected points (EP, 0..1, from the mover's point of view) from the engine score with the public
    lichess win-probability curve  EP = 1 / (1 + exp(-0.00368208 * cp));  mate for the mover = 1, against = 0.
  * loss = EP(best move) - EP(played move), both read from the SAME multi-PV search of the position before
    the move (the played move is searched with `root_moves` at the same depth if it is not in the PV list).
  * Base class by loss (chess.com's published expected-points table):
        Best 0 (or the engine's first choice) | Excellent <= .02 | Good <= .05 | Inaccuracy <= .10 |
        Mistake <= .20 | Blunder > .20
  * Forced     : the only legal move.
  * Book       : every move so far, and this one, reach a position that occurs on a line of the lichess
                 `chess-openings` list (a.tsv..e.tsv; positions compared as EPD, so transpositions count).
  * Brilliant  : base Best/Excellent, a real sacrifice (after the engine's best reply the mover's material
                 is >= 2 points lower than before the move and still >= 2 lower after the mover's next engine
                 move -- so trades and immediate recaptures are not sacrifices -- and the move is not a recapture), the mover is not
                 worse afterwards (EP >= .5), and the mover was not already winning without it (EP of the
                 best non-sacrificing alternative < .97).
  * Great      : base Best, not a capture of a hanging piece / recapture, not mate-in-1, >= 2 legal moves,
                 and every other move is >= .20 EP worse (the only good move in a critical position).
  * Miss       : the opponent's previous move lost >= .10 EP and this move gives >= .10 EP of it back.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import chess
import chess.engine

ROOT = Path(__file__).resolve().parent.parent
SF = ROOT / "vendor" / "sf"
CACHE = ROOT / "build" / "style4" / "cache"
OPENINGS = ROOT / "assets4" / "openings"       # lichess-org/chess-openings a..e.tsv (CC0)
VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
THRESH = [("best", 0.0), ("excellent", 0.02), ("good", 0.05), ("inaccuracy", 0.10), ("mistake", 0.20)]
CLASSES = ["brilliant", "great", "best", "excellent", "good", "book", "inaccuracy", "mistake", "blunder",
           "miss", "forced"]
MODEL_VERSION = "m5"


def ep_from_score(score: chess.engine.PovScore, pov: chess.Color) -> float:
    s = score.pov(pov)
    if s.is_mate():
        m = s.mate()
        return 1.0 if m > 0 else 0.0 if m < 0 else (1.0 if s.relative > chess.engine.Cp(0) else 0.0)
    cp = s.score()
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))


def score_str(score: chess.engine.PovScore) -> str:
    """White-POV display string: +1.3 / -0.4 / M3 / -M2 / #."""
    s = score.white()
    if s.is_mate():
        m = s.mate()
        if m == 0:
            return "#"
        return f"M{m}" if m > 0 else f"-M{-m}"
    return f"{s.score() / 100:+.1f}"


def score_white_cp(score: chess.engine.PovScore) -> float:
    """White-POV centipawns, mates mapped to +/-10000 (for the eval bar)."""
    s = score.white()
    if s.is_mate():
        m = s.mate()
        return 10000.0 if (m > 0 or (m == 0 and s.relative > chess.engine.Cp(0))) else -10000.0
    return float(s.score())


def material(board: chess.Board, color: chess.Color) -> int:
    v = 0
    for pt, val in VALUES.items():
        v += val * (len(board.pieces(pt, color)) - len(board.pieces(pt, not color)))
    return v


def _line_material(b, line, mover):
    """material (mover POV) after the first move of `line` and after the second (stops at the line's end)."""
    b = b.copy()
    vals = []
    for m in line:
        if m not in b.legal_moves:
            break
        b.push(m)
        vals.append(material(b, mover))
    while len(vals) < 2:
        vals.append(vals[-1] if vals else material(b, mover))
    return vals[0], vals[1]


def _book_positions():
    import io
    eps = set()
    for f in sorted(OPENINGS.glob("*.tsv")):
        for line in f.read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            b = chess.Board()
            for tok in parts[2].split():
                if tok.endswith(".") or tok[0].isdigit() and "." in tok:
                    continue
                try:
                    b.push_san(tok)
                except ValueError:
                    break
                eps.add(b.epd())
    return eps


def _key(moves, depth, multipv):
    h = hashlib.sha1(json.dumps([MODEL_VERSION, moves, depth, multipv]).encode()).hexdigest()[:12]
    return CACHE / f"classify_{h}.json"


def analyse_game(fen: str, sans: list[str], depth: int = 20, multipv: int = 4) -> list[dict]:
    """-> one dict per ply with eval before/after (white POV), EP loss, class and reasons. Cached."""
    cp = _key([fen] + sans, depth, multipv)
    if cp.exists():
        return json.loads(cp.read_text())
    if not any(OPENINGS.glob("*.tsv")):
        raise SystemExit(f"opening list missing: put lichess-org/chess-openings a..e.tsv (raw.githubusercontent.com) in {OPENINGS}")
    book = _book_positions()
    eng = chess.engine.SimpleEngine.popen_uci(str(SF))
    eng.configure({"Threads": 1, "Hash": 64})
    board = chess.Board(fen)
    rows = []
    in_book = True
    prev_loss = 0.0
    try:
        for i, san in enumerate(sans):
            mv = board.parse_san(san)
            mover = board.turn
            lim = chess.engine.Limit(depth=depth)
            infos = eng.analyse(board, lim, multipv=multipv)
            pvs = [(inf["pv"][0], inf["score"], inf["pv"]) for inf in infos if inf.get("pv")]
            best_mv, best_sc, best_pv = pvs[0]
            played = next(((m, s, pv) for (m, s, pv) in pvs if m == mv), None)
            if played is None:
                inf = eng.analyse(board, lim, root_moves=[mv])
                played = (mv, inf["score"], inf.get("pv", [mv]))
            ep_best = ep_from_score(best_sc, mover)
            ep_play = ep_from_score(played[1], mover)
            loss = max(0.0, ep_best - ep_play)
            others = [ep_from_score(s, mover) for (m, s, _) in pvs if m != mv]
            if mv == best_mv and len(pvs) < 2 and board.legal_moves.count() > 1:
                others = []
            second = max(others) if others else None
            nlegal = board.legal_moves.count()
            reasons = []
            # sacrifice test along the engine's line for the played move
            mat0 = material(board, mover)
            is_capture = board.is_capture(mv)
            recapture = bool(board.move_stack) and is_capture and board.peek().to_square == mv.to_square
            b2 = board.copy()
            b2.push(mv)
            gives_mate = b2.is_checkmate()
            mat_after_reply, mat_follow = _line_material(b2, played[2][1:3], mover)
            # a sacrifice stays a sacrifice after the mover's next move (an immediate recapture is a trade)
            sac = (mat0 - mat_after_reply) >= 2 and (mat0 - mat_follow) >= 2 and not recapture
            # best alternative that is not itself a sacrifice (for "already winning anyway")
            alt_eps = []
            for (m, s, pv) in pvs:
                if m == mv:
                    continue
                bb = board.copy()
                bb.push(m)
                ma, mf = _line_material(bb, pv[1:3], mover)
                if not (mat0 - ma >= 2 and mat0 - mf >= 2):
                    alt_eps.append(ep_from_score(s, mover))
            alt_best = max(alt_eps) if alt_eps else None
            # ---- classification
            epd_after = b2.epd()
            if in_book and epd_after in book:
                cls = "book"
                reasons.append("position on a lichess opening line")
            else:
                in_book = False
                if nlegal == 1:
                    cls = "forced"
                    reasons.append("only legal move")
                else:
                    cls = "blunder"
                    for name, th in THRESH:
                        if (name == "best" and (mv == best_mv or loss <= 1e-4)) or (name != "best" and loss <= th):
                            cls = name
                            break
                    if prev_loss >= 0.10 and loss >= 0.10:
                        reasons.append(f"opponent's last move lost {prev_loss:.2f}; this gives {loss:.2f} back")
                        cls = "miss"
                    if cls in ("best", "excellent") and sac and ep_play >= 0.5 and (alt_best is None or alt_best < 0.97):
                        reasons.append(f"sacrifice: material {mat0:+d} -> {mat_after_reply:+d} after the best reply; "
                                       f"best non-sacrificing alternative EP {alt_best if alt_best is None else round(alt_best, 3)}")
                        cls = "brilliant"
                    elif cls == "best" and second is not None and ep_play - second >= 0.20 and not gives_mate \
                            and not recapture and not (is_capture and len(board.attackers(not mover, mv.to_square)) == 0):
                        reasons.append(f"only good move: next best EP {second:.3f} vs {ep_play:.3f}")
                        cls = "great"
                    if gives_mate:
                        reasons.append("checkmate")
            b_after_score = None
            rows.append({
                "ply": i, "move_no": board.fullmove_number, "color": "white" if mover else "black",
                "san": san, "uci": mv.uci(), "best_san": board.san(best_mv),
                "eval_before": score_str(best_sc), "eval_after": score_str(played[1]),
                "cp_before": score_white_cp(best_sc), "cp_after": score_white_cp(played[1]),
                "ep_best": round(ep_best, 4), "ep_played": round(ep_play, 4), "loss": round(loss, 4),
                "second_ep": None if second is None else round(second, 4), "legal": nlegal,
                "sacrifice": sac, "class": cls, "reasons": reasons,
                "pv": board.variation_san(played[2][:6]) if played[2] else "",
            })
            prev_loss = loss if cls not in ("book",) else 0.0
            board.push(mv)
            del b_after_score
        # final position eval (for the bar after the last move)
        if board.is_checkmate():
            rows[-1]["eval_after"] = "#"
            rows[-1]["cp_after"] = 10000.0 if board.turn == chess.BLACK else -10000.0
    finally:
        eng.quit()
    CACHE.mkdir(parents=True, exist_ok=True)
    cp.write_text(json.dumps(rows, indent=1))
    return rows


def accuracy(rows, color):
    """lichess-style per-move accuracy, simple mean over the player's moves (book moves count 100)."""
    acc = []
    for r in rows:
        if r["color"] != color:
            continue
        d = 100 * r["loss"]
        acc.append(max(0.0, min(100.0, 103.1668 * math.exp(-0.04354 * d) - 3.1669)))
    return sum(acc) / len(acc) if acc else 100.0


def table(rows, title="") -> str:
    out = [title, f"{'ply':>3} {'move':>9} {'best':>7} {'eval before':>11} {'after':>7} {'EP best':>7} {'EP move':>7}"
                  f" {'loss':>6} {'2nd EP':>6}  class        reasons"]
    for r in rows:
        mvn = f"{r['move_no']}.{'' if r['color'] == 'white' else '..'}{r['san']}"
        out.append(f"{r['ply']:>3} {mvn:>9} {r['best_san']:>7} {r['eval_before']:>11} {r['eval_after']:>7} "
                   f"{r['ep_best']:>7.3f} {r['ep_played']:>7.3f} {r['loss']:>6.3f} "
                   f"{'-' if r['second_ep'] is None else format(r['second_ep'], '.3f'):>6}  {r['class']:<12} "
                   f"{'; '.join(r['reasons'])}")
    for c in ("white", "black"):
        counts = {}
        for r in rows:
            if r["color"] == c:
                counts[r["class"]] = counts.get(r["class"], 0) + 1
        out.append(f"{c}: accuracy (lichess-style mean) {accuracy(rows, c):.1f}  " +
                   ", ".join(f"{k} {v}" for k, v in counts.items()))
    return "\n".join(out) + "\n"
