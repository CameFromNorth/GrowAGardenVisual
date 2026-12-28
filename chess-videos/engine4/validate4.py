"""Stil 4 checks: chess truth (engine2/validate.py), honest classification, eval readouts, text claims.

  * the game's moves are legal from start_fen and (for this style) end in checkmate
  * the classifier rows stored in the script equal a fresh engine4.classify run (cached by moves/depth/model),
    so no badge can be hand-edited
  * every class badge on the board sits on the destination square of the ply that just landed and has that ply's
    engine class; "mate" badges are checked by engine2 (checkmate on that king)
  * every eval readout tied to a ply equals the engine's evaluation of the position after it; explicit eval cues
    must name `of_ply` (the position before that ply) and match the engine
  * text claims: "mate in N" -> Stockfish mate in exactly N for the side to move on screen; "DOUBLE CHECK" -> two
    checkers; "CHECKMATE" -> checkmate; a pop with a class kind -> the last ply landed has that class;
    "sacrificed his QUEEN" -> the game has a queen move the classifier flags as a sacrifice; an impact pop's
    "MATE IN N" with `claim_ply` is checked on the position before that ply (the mate the move starts)
  * text stays inside the safe area (checked on the layout numbers) and is on screen >= 0.3 s per word
"""
from __future__ import annotations

import re

import chess
import chess.engine

from engine2 import validate as V2

from . import classify as C
from . import theme as TH
from .timeline4 import readout

MATE_RE = re.compile(r"mate in (\d+)", re.I)


def check(script, tl, depth=22):
    errors, notes = [], []
    e2, n2 = V2.check(tl, depth=depth)
    errors += e2
    notes += n2
    g = script["game"]
    b = chess.Board(g.get("start_fen", chess.STARTING_FEN))
    for s in g["moves"]:
        b.push_san(s)
    if not b.is_checkmate():
        errors.append("game does not end in checkmate")
    else:
        notes.append(f"game: {len(g['moves'])} plies, legal, ends in checkmate ({b.fen()})")
    fresh = C.analyse_game(g.get("start_fen", chess.STARTING_FEN), g["moves"], depth=20, multipv=4)
    rows = g["classes"]
    for a, f in zip(rows, fresh):
        if (a["san"], a["class"], a["eval_before"], a["eval_after"]) != (f["san"], f["class"], f["eval_before"], f["eval_after"]):
            errors.append(f"ply {a['ply']} {a['san']}: script row ({a['class']}, {a['eval_before']}) != engine "
                          f"({f['class']}, {f['eval_before']})")
    if len(rows) != len(fresh):
        errors.append("classification rows do not cover every move")
    notes.append("classification rows match the engine run: " +
                 " ".join(f"{r['san']}={r['class']}" for r in rows))
    # badges vs the ply that landed
    plies = []           # (t_land, ply n, to-square)
    for (t, kind, desc) in []:
        pass
    for u in tl.ui:
        if u.kind == "eval" and "ply" in u.data:
            n = u.data["ply"]
            plies.append((u.t_on, n))
            ev, _ = readout(rows, n)
            if u.data["label"] != ev:
                errors.append(f"eval after ply {n}: shows {u.data['label']} but engine says {ev}")
        elif u.kind == "eval":
            n = u.data.get("of_ply")
            if n is None or rows[n]["eval_before"] != u.data["label"]:
                errors.append(f"explicit eval {u.data.get('label')} at {u.t_on:.2f}s: needs of_ply matching the engine")
            else:
                notes.append(f"explicit eval {u.data['label']} = engine eval before ply {n}")
    plies.sort()
    for o in tl.overlays:
        if o.kind != "badge" or o.data.get("kind") not in TH.CLS or o.data.get("kind") == "mate":
            continue
        land = [p for p in plies if abs(p[0] - o.t_on) < 0.02 or (p[0] <= o.t_on and o.t_on - p[0] < 1.0)]
        if not land:
            errors.append(f"badge {o.data['kind']} on {o.sq} at {o.t_on:.2f}s: no ply landed just before it")
            continue
        n = land[-1][1]
        if g.get("engine_from") is not None and n >= g["engine_from"]:
            errors.append(f"badge {o.data['kind']} on {o.sq} at {o.t_on:.2f}s: engine-line ply {n} must not get a verdict")
            continue
        bd = chess.Board(g.get("start_fen", chess.STARTING_FEN))
        for s in g["moves"][:n]:
            bd.push_san(s)
        mv = bd.parse_san(g["moves"][n])
        if chess.square_name(mv.to_square) != o.sq or rows[n]["class"] != o.data["kind"]:
            errors.append(f"badge {o.data['kind']} on {o.sq}: ply {n} {g['moves'][n]} is {rows[n]['class']} "
                          f"to {chess.square_name(mv.to_square)}")
        else:
            notes.append(f"badge {o.data['kind']:<10} on {o.sq} = engine class of {g['moves'][n]}")
    # text claims + readability
    eng = chess.engine.SimpleEngine.popen_uci(str(C.SF))
    try:
        for u in tl.ui:
            if u.kind not in ("text", "pop"):
                continue
            txt = " ".join(str(u.data.get(k, "")) for k in ("text", "sub"))
            bd = V2.board_at(tl, u.t_on)
            m = MATE_RE.search(txt)
            if m:
                n = int(m.group(1))
                bm = bd
                if u.data.get("claim_ply") is not None:     # impact pop: "MATE IN N" = the mate that move starts
                    bm = chess.Board(g.get("start_fen", chess.STARTING_FEN))
                    for s in g["moves"][:int(u.data["claim_ply"])]:
                        bm.push_san(s)
                sc = eng.analyse(bm, chess.engine.Limit(depth=depth))["score"].pov(bm.turn).mate()
                if sc != n:
                    errors.append(f"'{txt}' at {u.t_on:.2f}s: engine says mate={sc} for the side to move")
                else:
                    notes.append(f"'{txt.strip()}' verified: mate in {n} for {'white' if bm.turn else 'black'}"
                                 + (f" (before ply {u.data['claim_ply']})" if bm is not bd else ""))
            if "DOUBLE CHECK" in txt.upper():
                if len(bd.checkers()) != 2:
                    errors.append(f"'{txt}' at {u.t_on:.2f}s: {len(bd.checkers())} checker(s)")
                else:
                    notes.append(f"'{txt.strip()}' verified: two checkers")
            if "CHECKMATE" in txt.upper():
                if not bd.is_checkmate():
                    errors.append(f"'{txt}' at {u.t_on:.2f}s: not checkmate on screen")
                else:
                    notes.append("'CHECKMATE' verified")
            if u.kind == "pop" and u.data.get("kind") in TH.CLS and u.data.get("kind") != "mate":
                landed = [p for p in plies if p[0] <= u.t_on + 0.02]
                if not landed or rows[landed[-1][1]]["class"] != u.data["kind"]:
                    errors.append(f"pop {u.data['text']} at {u.t_on:.2f}s does not match the last ply's class")
                else:
                    notes.append(f"pop {u.data['text']} = class of {rows[landed[-1][1]]['san']}")
            if re.search(r"sacrific", txt, re.I) and "QUEEN" in txt.upper():
                ok = False
                bq = chess.Board(g.get("start_fen", chess.STARTING_FEN))
                for r, s in zip(rows, g["moves"]):
                    mv = bq.parse_san(s)
                    if r["sacrifice"] and bq.piece_type_at(mv.from_square) == chess.QUEEN and (
                            r["class"] == "brilliant" or (u.kind == "pop" and u.data.get("kind") == r["class"])):
                        ok = True
                    bq.push(mv)
                (notes if ok else errors).append(f"'{txt.strip()}': queen sacrifice in the game "
                                                 f"{'confirmed by the classifier' if ok else 'NOT found'}")
            if u.kind == "text" and u.t_off < 1e8:
                words = len(u.data["text"].split())
                if u.t_off - u.t_on < 0.3 * words - 1e-6:
                    errors.append(f"text '{u.data['text']}' on screen {u.t_off - u.t_on:.2f}s < 0.3 s/word")
            y = float(u.data.get("y", TH.CAPTION_Y if u.kind == "text" else 470))
            if y - 60 < TH.SAFE_TOP or y + 60 > TH.H - TH.SAFE_BOTTOM:
                errors.append(f"{u.kind} '{txt.strip()}' at y={y} outside the safe area")
        if g.get("engine_from") is not None:
            e2_, n2_ = check_engine_line(script, tl, eng)
            errors += e2_
            notes += n2_
    finally:
        eng.quit()
    return errors, notes


def check_engine_line(script, tl, eng, depth=30):
    """--resigned-mate: the real game stops at engine_from; the rest is Stockfish's forced mate, clearly marked."""
    errors, notes = [], []
    g = script["game"]
    ef = g["engine_from"]
    moves = g["moves"]
    b = chess.Board(g.get("start_fen", chess.STARTING_FEN))
    for s in moves[:ef]:
        b.push_san(s)
    bb = chess.Board(g.get("start_fen", chess.STARTING_FEN))
    for s in moves[:-1]:
        bb.push_san(s)
    winner_white = bb.turn                     # the side that plays the mating move
    m = eng.analyse(b, chess.engine.Limit(depth=depth))["score"].pov(winner_white).mate()
    if m is None or not 0 < m <= 6:
        errors.append(f"engine line: the final real position (after ply {ef}) is not a forced mate in <= 6 (mate={m})")
    else:
        notes.append(f"engine line: final real position {b.fen()} = forced mate in {m} for "
                     f"{'White' if winner_white else 'Black'} (Stockfish depth {depth})")
    prev = m
    for i, s in enumerate(moves[ef:], ef):
        mv = b.parse_san(s)
        if b.turn == winner_white:
            a_ = eng.analyse(b, chess.engine.Limit(depth=depth))["score"].pov(winner_white).mate()
            b.push(mv)
            after = 0 if b.is_checkmate() else eng.analyse(b, chess.engine.Limit(depth=depth))["score"].pov(winner_white).mate()
            if a_ is None or after is None or after != a_ - 1:
                errors.append(f"engine line ply {i} {s}: not a shortest-mate move (mate {a_} -> {after})")
        else:
            b.push(mv)
    if not b.is_checkmate():
        errors.append("engine line does not end in checkmate")
    winner_moves = sum(1 for j in range(ef, len(moves)) if (j % 2 == 0) == (chess.Board(g.get("start_fen",
                       chess.STARTING_FEN)).turn == winner_white))
    if m and winner_moves != m:
        errors.append(f"engine line has {winner_moves} winner moves, the mate is in {m}")
    else:
        notes.append(f"engine line {' '.join(moves[ef:])}: shortest forced mate, ends in checkmate")
    eng_land = [u.t_on for u in tl.ui if u.kind == "ticker" and u.data.get("ply", -1) >= ef]
    for u in tl.ui:
        if u.kind == "ticker" and bool(u.data.get("engine")) != (u.data["ply"] >= ef):
            errors.append(f"ticker for ply {u.data['ply']}: engine-line marking wrong")
    tags = [u for u in tl.ui if u.kind == "tag" and "ENGINE" in u.data.get("text", "").upper()]
    for t in eng_land:
        if not any(u.t_on <= t <= u.t_off for u in tags):
            errors.append(f"engine-line ply at {t:.2f}s without the ENGINE LINE tag on screen")
    res = [u for u in tl.ui if u.kind == "text" and "resigned" in u.data["text"].lower()]
    if not res or (eng_land and res[0].t_on > min(eng_land)):
        errors.append("no 'resigned' caption before the engine line")
    for u in tl.ui:
        if u.kind == "recap" and u.data.get("upto") != ef:
            errors.append(f"review card counts {u.data.get('upto')} plies, the game has {ef} real plies")
    if not errors:
        notes.append(f"engine line clearly marked: resigned caption, tag on all {len(eng_land)} engine plies, "
                     f"dashed tickers, no verdict badges, review card = {ef} real plies")
    return errors, notes
