"""Auto-director: position + annotated move list -> a complete Stil 2 shot script.

Input (either a content/plan.json entry or a minimal dict):
  {"fen": ..., "orientation": "white", "moves": [{"uci": "g5f7", "nag": "!"}, ...], "key_ply": 4}
`nag` is optional ("!!", "!", "?", "??"); without it the director infers:
  * the key move ("!!"): `key_ply` / plan `think_moment_ply`, else the first sacrifice (a hero move whose piece
    is captured on the next ply), else the last hero move before mate
  * checks (red flash + red king + red curve from every checker), captures (impact + isolated close-up of
    the piece flying away), forced replies (only legal move -> "forced" badge), mate (lock-off with the
    blocked escape squares marked)
  * an "M<n>" label on the key move's target square when Stockfish confirms a forced mate in n
Hand-tune the result for the best cut; the output is a normal script.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import chess
import chess.engine

ROOT = Path(__file__).resolve().parent.parent
SF = ROOT / "vendor" / "sf"


def _mate_in(board, depth=20):
    if not SF.exists():
        return None
    with chess.engine.SimpleEngine.popen_uci(str(SF)) as eng:
        sc = eng.analyse(board, chess.engine.Limit(depth=depth))["score"].pov(board.turn)
    return sc.mate()


def from_plan(plan_path, slug):
    data = json.loads(Path(plan_path).read_text())
    items = data if isinstance(data, list) else next(v for v in data.values() if isinstance(v, list))
    it = next(x for x in items if x.get("slug") == slug)
    spec = {"id": f"auto-{slug}", "title": it.get("title_tr", slug), "fen": it["start_fen"],
            "orientation": it.get("orientation", "white"),
            "moves": [{"uci": m["uci"]} for m in it["main_line"]],
            "key_ply": it.get("think_moment_ply")}
    return direct(spec)


def direct(spec: dict) -> dict:
    board = chess.Board(spec["fen"])
    hero = board.turn
    moves = [chess.Move.from_uci(m["uci"]) for m in spec["moves"]]
    nags = [m.get("nag") for m in spec["moves"]]
    # ---- analyse the line
    info = []
    b = board.copy()
    for i, mv in enumerate(moves):
        if mv not in b.legal_moves:
            raise ValueError(f"illegal move {mv} at ply {i}")
        d = {"uci": mv.uci(), "from": chess.square_name(mv.from_square), "to": chess.square_name(mv.to_square),
             "piece": b.piece_at(mv.from_square), "capture": b.is_capture(mv), "hero": b.turn == hero,
             "forced": b.legal_moves.count() == 1, "before": b.copy()}
        b.push(mv)
        d.update(check=b.is_check(), mate=b.is_checkmate(), checkers=[chess.square_name(s) for s in b.checkers()],
                 king=chess.square_name(b.king(b.turn)) if b.king(b.turn) is not None else None, after=b.copy())
        info.append(d)
    key = spec.get("key_ply")
    if key is None:
        for i, n in enumerate(nags):
            if n == "!!":
                key = i
        if key is None:
            for i in range(len(info) - 1):
                if info[i]["hero"] and info[i + 1]["capture"] and moves[i + 1].to_square == moves[i].to_square:
                    key = i
                    break
    if key is None:
        key = max(i for i, d in enumerate(info) if d["hero"])
    enemy_king = chess.square_name(board.king(not hero))
    shots = []
    rot = 18
    # ---- hook + establish
    first = info[0]
    shots.append({"name": "hook", "dur": 4, "dim": 0.35, "transition": "red",
                  "cam": {"keys": [{"t": 0, "at": enemy_king, "span": 2.4, "rot": -30},
                                   {"t": 1, "at": [enemy_king, first["from"]], "pad": 0.8, "rot": -16,
                                    "ease": "outCubic"}]},
                  "cues": [{"at": 0, "do": "glow", "sq": enemy_king, "color": "red"},
                           {"at": 1.2, "do": "glow", "sq": first["from"], "color": "blue"},
                           {"at": 1.4, "do": "badge", "sq": first["from"], "kind": "great"}]})
    shots.append({"name": "establish", "dur": 4, "dim": 0.15, "transition": "flash",
                  "cam": {"preset": "wide", "rot": [-14, -6], "span": [10.4, 9.4], "ease": "outCubic"},
                  "cues": [{"at": 0, "do": "clear"}]})
    for i, d in enumerate(info):
        pts = [d["from"], d["to"]] + ([d["king"]] if d["king"] else [])
        rot = -rot * 0.9 if abs(rot) > 30 else -rot * 1.35
        if i == key:
            n = _mate_in(d["before"])
            if n is None or n <= 0 or n > 5:          # only short, forced, hero mates get an "M<n>" label
                n = None
            cues = [{"at": 0, "do": "clear"}, {"at": 0.3, "do": "glow", "sq": d["from"], "color": "blue"},
                    {"at": 1.0, "do": "arrow", "from": d["from"], "to": d["to"], "draw": 1.6,
                     "end": "edge" if n else 0.12},
                    {"at": 2.0, "do": "riser", "dur": 4.6}]
            if n:
                cues.append({"at": 2.6, "do": "label", "sq": d["to"], "text": f"M{n}"})
            shots.append({"name": f"idea {d['uci']}", "dur": 6, "dim": 0.55, "transition": "flash",
                          "cam": {"keys": [{"t": 0, "at": d["from"], "span": 4.2, "rot": rot},
                                           {"t": 1, "at": pts, "pad": 0.5, "rot": rot + 10, "ease": "inOutSine"}]},
                          "cues": cues})
            shots.append({"name": f"key move {d['uci']}!!", "dur": 4, "dim": 0.45, "transition": "cut",
                          "cam": {"keys": [{"t": 0, "at": [d["from"], d["to"]], "pad": 0.6, "rot": rot + 10},
                                           {"t": 1, "at": d["to"], "span": 2.8, "rot": rot + 20, "ease": "inExpo"}],
                                  "follow": d["from"], "follow_w": 0.35},
                          "cues": [{"at": 0, "do": "clear", "what": ["labels", "glows"]},
                                   {"at": 0, "do": "glow", "sq": d["to"], "color": "teal"},
                                   {"at": 0.05, "do": "shatter"},
                                   {"at": 0, "do": "move", "uci": d["uci"], "dur": 3.4, "style": "fly",
                                    "ease": "slowmo", "kick": 1.0},
                                   {"at": 3.4, "do": "flash", "color": "white", "strength": 0.95, "tau": 0.22}]})
            hold = [{"at": 0, "do": "glow", "sq": d["to"], "color": "teal"},
                    {"at": 0.15, "do": "badge", "sq": d["to"], "kind": "brilliant"},
                    {"at": 0.3, "do": "sweep", "angle": 30, "dur": 1.4, "intensity": 0.5}]
            fit = [d["to"]]
            if d["check"]:
                hold.append({"at": 0, "do": "glow", "sq": d["king"], "color": "red"})
                fit.append(d["king"])
            shots.append({"name": "brilliant hold", "dur": 4, "dim": 0.8, "transition": "cut",
                          "cam": {"keys": [{"t": 0, "at": fit, "pad": 0.25, "rot": -10},
                                           {"t": 1, "at": fit, "pad": 0.55, "rot": -4, "ease": "outCubic"}]},
                          "cues": hold})
            continue
        if d["mate"]:
            ksq = d["king"]
            after = d["after"]
            marks = []
            for s in chess.SQUARES:
                if chess.square_distance(s, after.king(after.turn)) == 1:
                    pc = after.piece_at(s)
                    if (pc and pc.color == after.turn) or after.is_attacked_by(not after.turn, s):
                        marks.append(chess.square_name(s))
            shots.append({"name": f"mate {d['uci']}", "dur": 5, "dim": 0.5, "transition": "flash",
                          "cam": {"keys": [{"t": 0, "at": [d["from"], d["to"], ksq], "pad": 0.8, "rot": rot},
                                           {"t": 1, "at": [d["to"], ksq], "pad": 0.45, "rot": rot + 8,
                                            "ease": "inOutSine"}]},
                          "cues": [{"at": 0, "do": "clear"},
                                   {"at": 0.5, "do": "arrow", "from": d["from"], "to": d["to"], "draw": 0.6},
                                   {"at": 1.6, "do": "glow", "sq": d["from"], "color": "blue"},
                                   {"at": 3.5, "do": "clear"}, {"at": 3.5, "do": "shatter"},
                                   {"at": 3.5, "do": "move", "uci": d["uci"], "dur": 1.2, "kick": 1.2}]})
            shots.append({"name": "mate lock-off", "dur": 9, "dim": 0.5, "transition": "flash",
                          "cam": {"keys": [{"t": 0, "at": [d["to"], ksq], "pad": 0.2, "rot": rot + 20},
                                           {"t": 0.35, "at": [d["to"], ksq], "pad": 0.45, "rot": rot + 28,
                                            "ease": "outCubic"},
                                           {"t": 1, "at": [d["to"], ksq] + marks, "pad": 0.6, "rot": rot + 33,
                                            "ease": "inOutSine"}], "drift": {"rot": 0.6, "zoom": 0}},
                          "cues": [{"at": 0, "do": "glow", "sq": ksq, "color": "red", "pulse": 0.15},
                                   {"at": 0, "do": "glow", "sq": d["to"], "color": "green"},
                                   {"at": 0.2, "do": "badge", "sq": ksq, "kind": "mate"},
                                   {"at": 0.4, "do": "badge", "sq": d["to"], "kind": "best"},
                                   {"at": 1.6, "do": "mark", "sq": marks, "stagger": 0.35},
                                   {"at": 3.0, "do": "sweep", "angle": 40, "dur": 1.6, "intensity": 0.45},
                                   {"at": 0, "do": "sfx", "name": "mate"},
                                   {"at": 8.0, "do": "flash", "color": "black", "strength": 1.0, "tau": 0,
                                    "attack": 1.0}]})
            continue
        if d["hero"]:
            cues = [{"at": 0, "do": "clear"}, {"at": 0.2, "do": "glow", "sq": d["from"], "color": "blue"},
                    {"at": 1.4, "do": "clear"},
                    {"at": 1.4, "do": "move", "uci": d["uci"], "dur": 0.8}]
            if d["check"]:
                cues += [{"at": 2.2, "do": "flash", "color": "red", "strength": 0.6},
                         {"at": 2.2, "do": "glow", "sq": d["king"], "color": "red"},
                         {"at": 2.2, "do": "kick", "strength": 0.7}]
                for k, c in enumerate(d["checkers"]):
                    cues.append({"at": 2.2 + k, "do": "curve", "from": c, "to": d["king"], "color": "red",
                                 "bend": 0.3 if k % 2 == 0 else -0.3, "draw": 0.5})
                    if k:
                        cues.append({"at": 2.2 + k, "do": "flash", "color": "red", "strength": 0.5})
                pts = pts + d["checkers"]
            shots.append({"name": f"{d['uci']}", "dur": 5 if d["check"] else 4, "dim": 0.25,
                          "transition": "flash",
                          "cam": {"keys": [{"t": 0, "at": pts, "pad": 1.0, "rot": rot},
                                           {"t": 1, "at": pts, "pad": 0.55, "rot": rot + 8, "ease": "inOutCubic"}]},
                          "cues": cues})
        else:
            cues = [{"at": 0, "do": "clear"}, {"at": 0.4, "do": "move", "uci": d["uci"], "dur": 0.7}]
            if d["forced"]:
                cues.append({"at": 1.1, "do": "badge", "sq": d["to"], "kind": "forced"})
            dur = 3
            if d["capture"]:
                dur = 2.4
                cues = [{"at": 0, "do": "clear"},
                        {"at": 0.9, "do": "move", "uci": d["uci"], "dur": 1.5, "ease": "inCubic",
                         "knock": {"speed": 2.0, "grow": 2.4, "turn": -60, "life": 1.6, "spin": 240, "flip": 0.5}}]
            shots.append({"name": f"reply {d['uci']}", "dur": dur, "dim": 0.25, "transition": "cut",
                          "cam": {"keys": [{"t": 0, "at": [d["from"], d["to"]], "pad": 0.9, "rot": rot},
                                           {"t": 1, "at": [d["from"], d["to"]], "pad": 0.55, "rot": rot - 6,
                                            "ease": "outExpo"}]},
                          "cues": cues})
            if d["capture"]:
                shots.append({"name": "impact close-up", "dur": 3, "dim": 0.0, "transition": "cut",
                              "cam": {"keys": [{"t": 0, "at": d["to"], "span": 2.7, "rot": rot},
                                               {"t": 1, "at": d["to"], "span": 3.6, "rot": rot + 12,
                                                "ease": "outCubic"}]},
                              "cues": [{"at": 0, "do": "isolate", "keep": [d["to"], "captured"], "fade": 0.25,
                                        "for": 2.5, "level": 0.6},
                                       {"at": 0, "do": "kick", "strength": 1.0}]})
    return {"id": spec.get("id", "auto"), "title": spec.get("title", ""), "fen": spec["fen"],
            "orientation": spec.get("orientation", "white"), "bpm": 100, "seed": 7, "shots": shots}
