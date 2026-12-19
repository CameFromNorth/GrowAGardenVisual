"""Chess-truth checks for a compiled Stil 2 timeline.

Every claim the picture makes must be literally true in the position on screen:
  * move legality                              (already enforced by timeline.compile_script)
  * label "M<n>" on square s                   side to move has a forced mate in exactly n (Stockfish),
                                               and a move to s starts such a mate
  * red curve / arrow ending on a king         the piece on the start square really attacks that king
  * badge "mate"                               the position is checkmate and the badge sits on the mated king
  * badge "forced"                             the move that just landed on that square was the only legal move
  * mark (blocked escape)                      square next to the mated king, occupied by its own piece or attacked
"""
from __future__ import annotations

import re
from pathlib import Path

import chess
import chess.engine

ROOT = Path(__file__).resolve().parent.parent
SF = ROOT / "vendor" / "sf"


def board_at(tl, t, eps=0.06):
    fen = tl.boards[0][1]
    for (tb, f) in tl.boards:
        if tb <= t + eps:
            fen = f
    return chess.Board(fen)


def prev_board(tl, t, eps=0.06):
    fen = tl.boards[0][1]
    prev = None
    for (tb, f) in tl.boards:
        if tb <= t + eps:
            prev, fen = fen, f
    return chess.Board(prev) if prev else None, chess.Board(fen)


def check(tl, depth=22, use_engine=True):
    errors, notes = [], []
    eng = None
    if use_engine and SF.exists():
        eng = chess.engine.SimpleEngine.popen_uci(str(SF))
    try:
        for o in tl.overlays:
            b = board_at(tl, o.t_on)
            if o.kind == "label":
                m = re.fullmatch(r"M(\d+)", str(o.data.get("text", "")))
                if not m:
                    continue
                n = int(m.group(1))
                if eng is None:
                    notes.append(f"label {o.data['text']}@{o.sq}: engine missing, unchecked")
                    continue
                info = eng.analyse(b, chess.engine.Limit(depth=depth))
                mate = info["score"].pov(b.turn).mate()
                if mate != n:
                    errors.append(f"label {o.data['text']} on {o.sq} at {o.t_on:.2f}s: engine says mate={mate}")
                    continue
                sq = chess.parse_square(o.sq)
                ok = False
                for mv in b.legal_moves:
                    if mv.to_square != sq:
                        continue
                    b.push(mv)
                    if b.is_checkmate():
                        ok = n == 1
                    else:
                        r = eng.analyse(b, chess.engine.Limit(depth=depth))["score"].pov(not b.turn).mate()
                        ok = r is not None and r == n - 1 if n > 1 else False
                    b.pop()
                    if ok:
                        break
                if not ok:
                    errors.append(f"label {o.data['text']} on {o.sq}: no move to {o.sq} starts a mate in {n}")
                else:
                    notes.append(f"label {o.data['text']} on {o.sq} @ {o.t_on:.2f}s: verified (mate in {n})")
            elif o.kind in ("curve", "arrow") and o.data.get("color", o.data.get("style")) == "red":
                to = chess.parse_square(o.data["to"])
                fr = chess.parse_square(o.data["from"])
                pc = b.piece_at(to)
                if pc and pc.piece_type == chess.KING:
                    if fr not in b.attackers(not pc.color, to):
                        errors.append(f"red {o.kind} {o.data['from']}->{o.data['to']} at {o.t_on:.2f}s: "
                                      f"no attack on the king in {b.fen()}")
                    else:
                        notes.append(f"red {o.kind} {o.data['from']}->{o.data['to']}: attacks king (verified)")
                else:
                    # threat line: the piece must be able to reach / attack that square
                    if fr not in b.attackers(b.color_at(fr), to) if b.color_at(fr) is not None else True:
                        errors.append(f"red {o.kind} {o.data['from']}->{o.data['to']} at {o.t_on:.2f}s: "
                                      f"piece on {o.data['from']} does not attack {o.data['to']}")
                    else:
                        notes.append(f"red {o.kind} {o.data['from']}->{o.data['to']}: attack verified")
            elif o.kind == "badge" and o.data.get("kind") == "mate":
                pc = b.piece_at(chess.parse_square(o.sq))
                if not (b.is_checkmate() and pc and pc.piece_type == chess.KING and pc.color == b.turn):
                    errors.append(f"mate badge on {o.sq} at {o.t_on:.2f}s but position is not mate there")
                else:
                    notes.append(f"mate badge on {o.sq}: checkmate verified")
            elif o.kind == "badge" and o.data.get("kind") == "forced":
                pb, b2 = prev_board(tl, o.t_on)
                if pb is None or pb.legal_moves.count() != 1:
                    errors.append(f"forced badge on {o.sq} at {o.t_on:.2f}s: "
                                  f"{pb.legal_moves.count() if pb else '?'} legal moves before it")
                else:
                    notes.append(f"forced badge on {o.sq}: only legal move (verified)")
            elif o.kind == "mark":
                # blocked escape square of the side to move's king, or of the king named by "of"
                side = b.turn if "of" not in o.data else (o.data["of"] == "white")
                k = b.king(side)
                sq = chess.parse_square(o.sq)
                pc = b.piece_at(sq)
                if k is None or chess.square_distance(k, sq) != 1 or not (
                        (pc and pc.color == side) or b.is_attacked_by(not side, sq)):
                    errors.append(f"blocked-mark on {o.sq} at {o.t_on:.2f}s is not a blocked escape square")
                else:
                    why = "own piece" if pc and pc.color == side else "attacked"
                    notes.append(f"blocked-mark on {o.sq}: {why} (verified)")
    finally:
        if eng:
            eng.quit()
    return errors, notes
