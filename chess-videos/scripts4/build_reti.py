#!/usr/bin/env python3
"""Build the Stil 4 scripts for Reti vs Tartakower, Vienna 1910 (classification comes from Stockfish).

  .venv/bin/python scripts4/build_reti.py
    -> build/style4/classify_reti-tartakower.txt     engine table (review this)
    -> scripts4/reti-tartakower.json                  edit on our original track (assets4/music/queen-drift_140.wav)
    -> scripts4/reti-tartakower-template.json         private cut for the owner's 19 s song template

All times are in beats. Every badge / eval readout comes from the classifier rows stored in "game".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chess  # noqa: E402

from engine2 import jsonfmt  # noqa: E402
from engine4 import classify as C  # noqa: E402
from engine4 import theme as TH  # noqa: E402

MOVES = "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Nf6 Qd3 e5 dxe5 Qa5+ Bd2 Qxe5 O-O-O Nxe4 Qd8+ Kxd8 Bg5+ Kc7 Bd8#".split()
GAME = {"white": "Richard Réti", "black": "Savielly Tartakower", "white_short": "RÉTI", "black_short": "TARTAKOWER",
        "event": "Vienna 1910", "result": "1-0", "start_fen": chess.STARTING_FEN, "moves": MOVES}

HOME = {"at": [round(TH.HOME_CX, 4), round(TH.HOME_CY, 4)], "span": round(TH.HOME_SPAN, 4),
        "span_v": round(TH.HOME_SPAN, 4)}


def home(t=0.0, rot=0.0, zoom=1.0, dx=0.0, dy=0.0, ease="inOutSine"):
    k = dict(HOME)
    k["t"] = t
    k["at"] = [round(HOME["at"][0] + dx, 3), round(HOME["at"][1] + dy, 3)]
    k["span"] = k["span_v"] = round(HOME["span"] / zoom, 3)
    k["rot"] = rot
    k["ease"] = ease
    return k


def key(t, at, span, rot=0.0, ease="inOutSine"):
    return {"t": t, "at": at, "span": span, "span_v": span, "rot": rot, "ease": ease}


def fen_after(n):
    b = chess.Board()
    for s in MOVES[:n + 1]:
        b.push_san(s)
    return b.fen()


def classify():
    rows = C.analyse_game(chess.STARTING_FEN, MOVES, depth=20, multipv=4)
    txt = C.table(rows, "Reti vs Tartakower, Vienna 1910 -- Stockfish 17, depth 20, MultiPV 4, Threads 1 "
                        "(engine4/classify.py; model in STYLE4.md)")
    out = ROOT / "build" / "style4" / "classify_reti-tartakower.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(txt)
    print(txt)
    return rows


def game_block(rows):
    g = dict(GAME)
    g["classes"] = rows
    return g


# ------------------------------------------------------------------ original-track edit (140 bpm, drop at beat 40)
def script_main(rows):
    start_eval = {"cp": rows[0]["cp_before"], "label": rows[0]["eval_before"]}
    shots = [
        {"name": "hook: flash-forward to the queen sac", "dur": 4, "dim": 0.15, "transition": "flash", "flash": 0.55,
         "cam": {"keys": [key(0, [3.1, 2.7], 7.8, -8), key(1, [3.1, 2.35], 7.0, -3, "outCubic")],
                 "drift": {"rot": 0.4, "zoom": 0}},
         "cues": [
             {"at": 0, "do": "eval", "cp": rows[16]["cp_before"], "label": rows[16]["eval_before"], "of_ply": 16},
             {"at": 0, "do": "kick", "strength": 0.6},
             {"at": 0, "do": "text", "text": "He sacrificed his QUEEN…", "hl": ["QUEEN…"], "hl_color": "brilliant",
              "for": 3.7, "size": 84},
             {"at": 0, "do": "glow", "sq": "d3", "color": list(TH.cls_rgb("brilliant")), "intensity": 0.8, "for": 1.2},
             {"at": 0.6, "do": "ply", "n": 16, "dur": 1.4, "style": "fly", "ease": "inQuart", "kick": 1.1, "pill": True,
              "sync": "beat"},
             {"at": 2, "do": "flash", "color": "white", "strength": 0.55, "tau": 0.14},
             {"at": 2, "do": "punch", "strength": 0.11, "sq": "d8"},
             {"at": 2, "do": "leak", "color": "brilliant", "dur": 2, "strength": 0.5},
         ]},
        {"name": "rewind to move 1", "dur": 2, "dim": 0.0, "transition": "cut",
         "cam": {"keys": [key(0, [3.1, 2.35], 7.0, -3), home(1, 0.0, ease="inOutCubic")], "drift": {"rot": 0, "zoom": 0}},
         "cues": [
             {"at": 0, "do": "clear"},
             {"at": 0, "do": "ticker_hide"},
             {"at": 0.1, "do": "goto", "fen": chess.STARTING_FEN, "dur": 1.5},
             {"at": 0.4, "do": "eval", "cp": start_eval["cp"], "label": start_eval["label"], "of_ply": 0},
             {"at": 0.5, "do": "text", "text": "Réti vs Tartakower", "hl": ["Réti", "Tartakower"], "hl_color": "yellow",
              "for": 4.3, "size": 70, "glow": False},
             {"at": 0.9, "do": "text", "text": "Vienna · 1910", "for": 3.9, "size": 44, "y": 418, "pop": False},
         ]},
        {"name": "book moves", "dur": 10, "dim": 0.0, "transition": "cut",
         "cam": {"keys": [home(0, 0.0), home(1, -2.0, zoom=1.04, dy=0.1)], "drift": {"rot": 0, "zoom": 0}},
         "cues": [{"at": 0.5 + i, "do": "ply", "n": i, "dur": 0.5, "sync": "beat"} for i in range(8)] + [
             {"at": 5, "do": "text", "text": "Caro-Kann. Pure theory.", "hl": ["theory."], "hl_color": "book",
              "for": 4.6, "size": 70},
         ] + [{"at": a_, "do": "punch", "strength": 0.018, "tau": 0.10} for a_ in (2, 6)]},   # kick pulses (bar starts)
        {"name": "the engine judges", "dur": 14, "dim": 0.0, "transition": "cut",
         "cam": {"keys": [home(0, -2.0, zoom=1.04, dy=0.1), home(1, 2.5, zoom=1.12, dx=-0.35, dy=0.35)],
                 "drift": {"rot": 0, "zoom": 0}},
         "cues": [{"at": 2 * i + 0.2, "do": "ply", "n": 8 + i, "dur": 0.8, "sync": "beat",
                   "pill": rows[8 + i]["class"] in ("inaccuracy", "mistake", "blunder", "brilliant", "great")}
                  for i in range(7)] + [
             {"at": 1, "do": "text", "text": "Now every move gets a verdict.", "hl": ["verdict."], "hl_color": "yellow",
              "for": 5.5, "size": 68},
             {"at": 9, "do": "text", "text": "White castles long…", "hl": ["long…"], "hl_color": "best", "for": 4.4,
              "size": 70},
         ] + [{"at": a_, "do": "punch", "strength": 0.018, "tau": 0.10} for a_ in (0, 4, 8, 12)]},
        {"name": "the blunder", "dur": 4, "dim": 0.1, "transition": "cut",
         "cam": {"keys": [home(0, 2.5, zoom=1.12, dx=-0.35, dy=0.35), key(1, [4.2, 4.6], 5.4, 6, "inOutCubic")],
                 "drift": {"rot": 0, "zoom": 0}},
         "cues": [
             {"at": 0, "do": "text", "text": "A free knight?", "hl": ["free"], "hl_color": "yellow",
              "for": 2.25, "size": 76},
             {"at": 1, "do": "ply", "n": 15, "dur": 1, "slam": True, "pill": True, "kick": 0.9, "sync": "downbeat"},
             {"at": 2, "do": "flash", "color": "red", "strength": 0.55, "tau": 0.2},
             {"at": 2, "do": "punch", "strength": 0.07, "sq": "e4"},
             {"at": 2, "do": "pop", "text": "BLUNDER", "kind": "blunder", "for": 1.9, "sub": "MATE IN 3 FOR WHITE"},
         ]},
        {"name": "white to move: mate in 3", "dur": 6, "dim": 0.3, "dim_fade": 1.0, "transition": "cut",
         "cam": {"keys": [key(0, [3.4, 3.3], 8.4, -5), key(1, [3.3, 2.1], 6.6, -2, "inCubic")],
                 "drift": {"rot": 0, "zoom": 0}},
         "cues": [
             {"at": 0, "do": "text", "text": "White to move.", "for": 2.25, "size": 76},
             {"at": 0, "do": "riser", "dur": 6},
             {"at": 0.5, "do": "glow", "sq": ["d1", "d2", "d3"], "color": list(TH.cls_rgb("great")), "intensity": 0.75,
              "stagger": 0.25, "for": 5.3},
             {"at": 2.3, "do": "text", "text": "Mate in 3. Find it.", "hl": ["3."], "hl_color": "brilliant",
              "for": 3.6, "size": 76},
             {"at": 3.2, "do": "arrow", "from": "d3", "to": "d8", "draw": 1.2, "style": list(TH.cls_rgb("brilliant")),
              "halo_color": list(TH.cls_rgb("brilliant")), "for": 1.8},
             {"at": 5.0, "do": "shatter"},
             {"at": 5.0, "do": "ply", "n": 16, "dur": 1.0, "style": "fly", "ease": "inQuart", "kick": 1.4, "pill": True,
              "slam": True, "sync": "drop"},
         ]},
        {"name": "BRILLIANT on the drop", "dur": 2, "dim": 0.15, "transition": "flash", "flash": 0.9,
         "cam": {"preset": "impact", "at": [3.5, 0.45], "span": [5.6, 3.8], "span_v": [5.6, 3.8], "rot": [-6, -2]},
         "cues": [
             {"at": 0, "do": "punch", "strength": 0.14, "sq": "d8"},
             {"at": 0, "do": "leak", "color": "brilliant", "dur": 3, "strength": 0.6},
             {"at": 0, "do": "sweep", "angle": 35, "dur": 1.2, "intensity": 0.5},
             {"at": 0, "do": "pop", "text": "BRILLIANT", "kind": "brilliant", "for": 2.6, "sub": "QUEEN SACRIFICE",
              "sync": "drop"},
             {"at": 1, "do": "ply", "n": 17, "dur": 1, "knock": {"speed": 8, "grow": 1.8}, "sync": "beat"},
         ]},
        {"name": "double check", "dur": 6, "dim": 0.2, "transition": "cut",
         "cam": {"keys": [key(0, [4.5, 1.9], 6.0, 4), key(1, [4.4, 1.6], 5.6, 7, "inOutSine")],
                 "drift": {"rot": 0, "zoom": 0}},
         "cues": [
             {"at": 1, "do": "ply", "n": 18, "dur": 1, "pill": True, "kick": 0.8, "sync": "downbeat"},
             {"at": 2, "do": "curve", "from": "g5", "to": "d8", "color": "red", "bend": 0.18, "draw": 0.5, "for": 1.6},
             {"at": 2, "do": "curve", "from": "d1", "to": "d8", "color": "red", "bend": -0.08, "draw": 0.5, "for": 1.6},
             {"at": 2, "do": "flash", "color": "red", "strength": 0.4, "tau": 0.2},
             {"at": 2, "do": "punch", "strength": 0.06, "sq": "g5"},
             {"at": 2, "do": "text", "text": "DOUBLE CHECK", "hl": ["DOUBLE", "CHECK"], "hl_color": "red", "for": 2,
              "size": 84},
             {"at": 3, "do": "ply", "n": 19, "dur": 1, "sync": "beat"},
             {"at": 5, "do": "ply", "n": 20, "dur": 1, "kick": 1.2, "sync": "downbeat"},
         ]},
        {"name": "checkmate", "dur": 4, "dim": 0.2, "transition": "cut",
         "cam": {"keys": [key(0, [3.0, 1.4], 4.6, 6), key(1, [3.3, 2.0], 6.4, 2, "outCubic")],
                 "drift": {"rot": 0, "zoom": 0}},
         "cues": [
             {"at": 0, "do": "flash", "color": "white", "strength": 0.7, "tau": 0.18},
             {"at": 0, "do": "punch", "strength": 0.10, "sq": "d8"},
             {"at": 0, "do": "pop", "text": "CHECKMATE", "kind": "mate", "for": 3.8, "y": 470, "sync": "downbeat"},
             {"at": 0, "do": "sfx", "name": "mate"},
             {"at": 0, "do": "leak", "color": "best", "dur": 3, "strength": 0.4},
             {"at": 0.6, "do": "mark", "sq": ["d7", "d6"], "stagger": 0.3, "for": 3.4},
         ]},
        {"name": "engine review", "dur": 12, "dim": 0.65, "dim_fade": 0.8, "transition": "cut",
         "cam": {"keys": [key(0, [3.3, 2.0], 6.4, 2), home(1, -1.5, zoom=1.0, ease="inOutSine")],
                 "drift": {"rot": 0, "zoom": 0}},
         "cues": [
             {"at": 0, "do": "ticker_hide"},
             {"at": 0, "do": "clear", "what": ["badges", "glows", "marks"]},
             {"at": 0, "do": "evalbar", "show": False, "fade": 0.3},
             {"at": 0.3, "do": "recap", "for": 11.2, "y": 1000,
              "footer": "Vienna 1910  ·  Stockfish 17  ·  CamefromXegave"},
             {"at": 8, "do": "punch", "strength": 0.045, "tau": 0.14, "sync": "downbeat"},     # the track's end hit
             {"at": 8, "do": "flash", "color": "white", "strength": 0.22, "tau": 0.2},
             {"at": 11.5, "do": "flash", "color": "black", "strength": 1.0, "tau": 0, "attack": 0.5},
         ]},
    ]
    return {
        "id": "reti-tartakower", "title": "Réti vs Tartakower, Vienna 1910 -- the queen sacrifice (Stil 4)",
        "fen": fen_after(15), "orientation": "white", "bpm": 140, "seed": 9, "eval_start": start_eval,
        "music": "assets4/music/queen-drift_140.wav",
        "game": game_block(rows), "shots": shots}


# ------------------------------------------------------------------ owner's song template (19.12 s, hits at beats 11 and 33)
def script_template(rows):
    e14 = {"cp": rows[15]["cp_before"], "label": rows[15]["eval_before"]}
    shots = [
        {"name": "hook", "dur": 4, "dim": 0.0, "transition": "cut",
         "cam": {"keys": [key(0, [4.0, 3.9], 10.6, -14), key(1, [4.0, 3.8], 10.0, -6, "inOutSine")],
                 "drift": {"rot": 0, "zoom": 0}},
         "cues": [
             {"at": 0, "do": "text", "text": "He sacrificed his QUEEN…", "hl": ["QUEEN…"], "hl_color": "brilliant",
              "for": 3.7, "size": 84},
         ]},
        {"name": "fast-forward to move 8", "dur": 3, "dim": 0.0, "transition": "cut",
         "cam": {"keys": [key(0, [4.0, 3.8], 10.0, -6), home(1, 0, ease="inOutCubic")], "drift": {"rot": 0, "zoom": 0}},
         "cues": [
             {"at": 0, "do": "goto", "fen": fen_after(14), "dur": 2},
             {"at": 0, "do": "text", "text": "Réti vs Tartakower", "hl": ["Réti", "Tartakower"], "hl_color": "yellow",
              "for": 2.9, "size": 70, "glow": False},
             {"at": 0.1, "do": "text", "text": "Vienna 1910, move 8", "for": 2.9, "size": 44, "y": 418, "pop": False},
             {"at": 2, "do": "eval", "cp": e14["cp"], "label": e14["label"], "of_ply": 15},
         ]},
        {"name": "the blunder on the first hit", "dur": 6, "dim": 0.0, "transition": "cut",
         "cam": {"keys": [home(0, 0), key(1, [4.2, 4.4], 6.4, 5, "inOutCubic")], "drift": {"rot": 0, "zoom": 0}},
         "cues": [
             {"at": 0, "do": "text", "text": "Black grabs a free knight…", "hl": ["free"], "hl_color": "yellow",
              "for": 3.9, "size": 68},
             {"at": 3, "do": "ply", "n": 15, "dur": 1, "slam": True, "pill": True, "kick": 0.9, "sync": "beat"},
             {"at": 4, "do": "flash", "color": "red", "strength": 0.5, "tau": 0.2},
             {"at": 4, "do": "punch", "strength": 0.07, "sq": "e4"},
             {"at": 4, "do": "pop", "text": "BLUNDER", "kind": "blunder", "for": 2.2, "sub": "MATE IN 3 FOR WHITE"},
         ]},
        {"name": "white to move (calm)", "dur": 10, "dim": 0.25, "dim_fade": 1.5, "transition": "cut",
         "cam": {"keys": [key(0, [3.9, 4.0], 7.8, -4), key(1, [3.6, 3.6], 6.6, -8, "inOutSine")],
                 "drift": {"rot": 0, "zoom": 0}},
         "cues": [
             {"at": 0.8, "do": "text", "text": "But it's White to move.", "for": 3.7, "size": 72},
             {"at": 5, "do": "glow", "sq": ["d1", "d2", "d3"], "color": list(TH.cls_rgb("great")), "intensity": 0.75,
              "stagger": 0.5, "for": 15},
             {"at": 5, "do": "text", "text": "Mate in 3.", "hl": ["3."], "hl_color": "brilliant", "for": 4.6, "size": 84},
         ]},
        {"name": "find it", "dur": 10, "dim": 0.35, "transition": "cut",
         "cam": {"keys": [key(0, [3.5, 3.0], 7.6, -2), key(1, [3.3, 2.1], 6.6, 2, "inCubic")],
                 "drift": {"rot": 0, "zoom": 0}},
         "cues": [
             {"at": 0.5, "do": "text", "text": "Can you find it?", "for": 4.0, "size": 76},
             {"at": 2, "do": "riser", "dur": 8},
             {"at": 5, "do": "arrow", "from": "d3", "to": "d8", "draw": 2, "style": list(TH.cls_rgb("brilliant")),
              "halo_color": list(TH.cls_rgb("brilliant")), "for": 3.5},
             {"at": 8.5, "do": "shatter"},
             {"at": 8.5, "do": "ply", "n": 16, "dur": 1.5, "style": "fly", "ease": "inQuart", "kick": 1.4, "pill": True,
              "slam": True, "sync": "drop"},
         ]},
        {"name": "BRILLIANT on the main hit", "dur": 2, "dim": 0.15, "transition": "flash", "flash": 0.9,
         "cam": {"preset": "impact", "at": [3.5, 0.45], "span": [5.6, 3.8], "span_v": [5.6, 3.8], "rot": [-6, -2]},
         "cues": [
             {"at": 0, "do": "punch", "strength": 0.14, "sq": "d8"},
             {"at": 0, "do": "leak", "color": "brilliant", "dur": 3, "strength": 0.6},
             {"at": 0, "do": "sweep", "angle": 35, "dur": 1.2, "intensity": 0.5},
             {"at": 0, "do": "pop", "text": "BRILLIANT", "kind": "brilliant", "for": 2.6, "sub": "QUEEN SACRIFICE",
              "sync": "drop"},
             {"at": 1, "do": "ply", "n": 17, "dur": 1, "knock": {"speed": 8, "grow": 1.8}, "sync": "beat"},
         ]},
        {"name": "double check", "dur": 6, "dim": 0.2, "transition": "cut",
         "cam": {"keys": [key(0, [4.5, 1.9], 6.0, 4), key(1, [4.4, 1.6], 5.6, 7, "inOutSine")],
                 "drift": {"rot": 0, "zoom": 0}},
         "cues": [
             {"at": 1, "do": "ply", "n": 18, "dur": 1, "pill": True, "kick": 0.8, "sync": "beat"},
             {"at": 2, "do": "curve", "from": "g5", "to": "d8", "color": "red", "bend": 0.18, "draw": 0.5, "for": 1.4},
             {"at": 2, "do": "curve", "from": "d1", "to": "d8", "color": "red", "bend": -0.08, "draw": 0.5, "for": 1.4},
             {"at": 2, "do": "text", "text": "DOUBLE CHECK", "hl": ["DOUBLE", "CHECK"], "hl_color": "red", "for": 1.9,
              "size": 84},
             {"at": 3.4, "do": "ply", "n": 19, "dur": 0.6, "sync": "beat"},
             {"at": 5, "do": "ply", "n": 20, "dur": 1, "kick": 1.2, "sync": "downbeat"},
         ]},
        {"name": "checkmate lock-off", "dur": 3, "dim": 0.2, "transition": "cut",
         "cam": {"keys": [key(0, [3.0, 1.4], 4.6, 6), key(1, [3.2, 1.8], 5.6, 3, "outCubic")],
                 "drift": {"rot": 0, "zoom": 0}},
         "cues": [
             {"at": 0, "do": "flash", "color": "white", "strength": 0.6, "tau": 0.18},
             {"at": 0, "do": "punch", "strength": 0.10, "sq": "d8"},
             {"at": 0, "do": "pop", "text": "CHECKMATE", "kind": "mate", "for": 3, "y": 470, "sync": "downbeat"},
             {"at": 0, "do": "sfx", "name": "mate"},
         ]},
    ]
    return {
        "id": "reti-tartakower-template", "title": "Réti vs Tartakower -- cut to the owner's song template (private)",
        "fen": chess.STARTING_FEN, "orientation": "white", "bpm": 137, "seed": 9,
        "eval_start": {"cp": rows[0]["cp_before"], "label": rows[0]["eval_before"]},
        "music_fit": {"start": 0.0, "drop": 14.56, "to_end": True, "sparse_sfx": True, "as_mastered": True},
        "game": game_block(rows), "shots": shots}


def main():
    rows = classify()
    for sc in (script_main(rows), script_template(rows)):
        p = ROOT / "scripts4" / f"{sc['id']}.json"
        p.write_text(jsonfmt.dumps(sc) if hasattr(jsonfmt, "dumps") else json.dumps(sc, indent=1, ensure_ascii=False))
        print("wrote", p)


if __name__ == "__main__":
    main()
