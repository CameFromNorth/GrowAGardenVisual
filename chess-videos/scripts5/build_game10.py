#!/usr/bin/env python3
"""Builds scripts5/wittyalien-hikaru-game10.json from the PGN (with %clk) and the engine table (engine4/classify.py)."""
import argparse
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import chess  # noqa: E402
import chess.pgn  # noqa: E402

from engine4 import classify as C  # noqa: E402
from engine4.timeline4 import readout  # noqa: E402
from engine5.duel import AMBER, GOLD, LIME, RED, cam_for  # noqa: E402

BEAT, FIRST = 0.51543, 0.028            # measured: 16-beat loop 8.2469 s, first hit 0.028 s
ap = argparse.ArgumentParser()
ap.add_argument("--pgn", default=str(ROOT / "scripts5" / "wittyalien-hikaru-game10.pgn"))
a = ap.parse_args()
pgn = open(a.pgn).read()
G = chess.pgn.read_game(io.StringIO(pgn))
b, sans, clocks, w, bl = G.board(), [], [], 180.0, 180.0
for nd in G.mainline():
    sans.append(b.san(nd.move))
    if b.turn:
        w = float(nd.clock())
    else:
        bl = float(nd.clock())
    clocks.append([round(w, 1), round(bl, 1)])
    b.push(nd.move)
assert len(sans) == 108 and b.is_insufficient_material() and b.fen().startswith("8/8/6Kb/3k4/8/8/8/8")
rows = C.analyse_game(chess.STARTING_FEN, sans)
# 6.Nxf7 is a named book line (the Alien Gambit itself); the edit shows what the engine thinks of it: the class of
# its measured loss by the same table as every other move
assert rows[10]["san"] == "Nxf7" and rows[10]["class"] == "book" and 0.10 < rows[10]["loss"] <= 0.20
rows[10] = {**rows[10], "class": "mistake", "reasons": ["book line (Alien Gambit); class shown = engine loss %.3f" % rows[10]["loss"]]}

# ---- landing beats
land = {}
for i in range(0, 11):
    land[i] = 6 + i
for i in range(11, 86):
    land[i] = 18 + (i - 11)             # the gambit gets one extra beat
land[86], land[87], land[88] = 96, 97, 98  # four beats of "he's winning" before 44.Rxd3 on the loop start
HALF = {91, 92, 93, 94, 96, 97, 100, 101, 103, 104}
for i in range(89, 108):
    land[i] = land[i - 1] + (0.5 if i in HALF else 1)
assert land[10] == 16 and land[85] == 92 and land[107] == 112, land

HOOK, IN = 5.4, (5.3, 6.0)
END = 128


def ply(i, t0):
    gap = land[i] - land.get(i - 1, land[i] - 1)
    dur = 0.36 if gap < 1 else 0.5
    c = {"do": "ply", "n": i, "dur": dur, "ticker": False, "sync": "beat"}
    if gap < 1 or (i + 1 in land and land[i + 1] - land[i] < 1):
        c.pop("sync")
    if i == 10:
        c.update(dur=0.6, kick=1.3, slam=True)
    if i == 86:
        c.update(dur=0.9, kick=1.2, slam=True, ease="inOutCubic")
    if i == 107:
        c.update(dur=0.7, kick=1.0)
    c["at"] = round(land[i] - c["dur"] - t0, 3)
    return c


def shot(name, t0, t1, keys, cues=(), **kw):
    cs = [ply(i, t0) for i in sorted(land) if t0 <= land[i] - 0.95 * ply(i, 0)["dur"] < t1]
    ks = [{"t": t, "ease": e, **k} for (t, e, k) in keys]
    return {"name": name, "dur": round(t1 - t0, 3), "cam": {"keys": ks, "drift": {"rot": 0, "zoom": 0}},
            "cues": cs + [{**c, "at": round(c["at"] - t0, 3)} for c in cues], **kw}


home = cam_for("play")
f7 = (5.5, 1.5)
Z = 5.7
hero = {"at": [5.5 - (560 - 540) * Z / 1080, round(1.5 - (1090 - 960) * Z / 1080, 3)], "span": Z, "span_v": Z, "rot": -2.0}
hero2 = {**hero, "span": Z * 1.05, "span_v": Z * 1.05, "rot": 0.6}
near = cam_for("play", 1.045, focus=(4.0, 5.2), amt=0.30)
race = cam_for("race")
race2 = cam_for("race", 1.10, focus=(5.0, 3.2), amt=0.30)
pulse = [{"at": x, "do": "punch", "strength": 0.014, "tau": 0.12} for x in (24, 32, 40, 48, 56, 64, 72, 80, 88)]
S = [
    shot("opening", 0, 15.4, [(0, "linear", cam_for("play", 0.97)), (0.35, "linear", cam_for("play", 0.97)),
                              (0.44, "outCubic", home), (1, "inOutSine", home)],
         [{"do": "punch", "at": 4.5, "strength": 0.05, "tau": 0.12, "xy": [540, 434]}]),
    shot("alien gambit", 15.4, 18, [(0, "linear", cam_for("play", 1.0)), (0.23, "inCubic", hero), (1, "outCubic", hero2)],
         [{"do": "flash", "at": 16, "color": [0.55, 1.0, 0.45], "strength": 0.32, "tau": 0.16},
          {"do": "punch", "at": 16, "strength": 0.10, "sq": "f7"},
          {"do": "leak", "at": 16, "dur": 3, "color": "excellent", "strength": 0.45}]),
    shot("middlegame", 18, 91.2, [(0, "linear", hero2), (0.012, "inOutCubic", home), (0.5, "inOutSine", cam_for("play", 1.012)),
                                  (1, "inOutSine", home)], pulse),
    shot("he is winning", 91.2, 96, [(0, "linear", home), (0.9, "inOutSine", near), (1, "linear", near)],
         [{"do": "punch", "at": 92, "strength": 0.05, "tau": 0.14}]),
    shot("the win is gone", 96, 98.6, [(0, "linear", near), (1, "inOutCubic", home)],
         [{"do": "flash", "at": 96, "color": "red", "strength": 0.5, "tau": 0.2},
          {"do": "punch", "at": 96, "strength": 0.08, "sq": "d3"}]),
    shot("time scramble", 98.6, 112, [(0, "linear", home), (0.10, "inOutCubic", race), (0.62, "linear", race),
                                      (1, "inOutSine", race2)],
         [{"at": x, "do": "punch", "strength": 0.016, "tau": 0.10} for x in range(101, 112)]),
    shot("draw", 112, END, [(0, "linear", race2), (0.35, "inOutSine", race), (1, "linear", race)],
         [{"do": "flash", "at": 112, "color": "white", "strength": 0.6, "tau": 0.18},
          {"do": "punch", "at": 112, "strength": 0.07, "tau": 0.14},
          {"do": "punch", "at": 120, "strength": 0.05, "tau": 0.12, "xy": [877, 1323]}]),
]


def cap(at, to, text, hl, color="yellow", size=66):
    k = next(i for i in range(len(S)) if sum(s["dur"] for s in S[:i + 1]) > at)
    t0 = sum(s["dur"] for s in S[:k])
    S[k]["cues"].append({"do": "text", "at": round(at - t0, 3), "for": round(to - at, 3), "text": text, "hl": hl,
                         "hl_color": color, "size": size, "y": 288})


BLUE = [0.45, 0.72, 1.0]
cap(6.4, 10.4, "Three minutes each.", ["Three", "minutes"])
cap(11.4, 15.2, "Hikaru plays the Caro-Kann.", ["Caro-Kann"], "book", 56)
cap(18.8, 22.6, "A whole knight for a pawn.", ["knight"], list(LIME), 58)
cap(23.2, 27.4, "The engine hates it.", ["hates"], "blunder")
cap(35.2, 39.4, "But the gap is closing.", ["closing"], list(LIME), 62)
cap(50.3, 55.6, "Equal. Against Hikaru.", ["Equal"], list(LIME))
cap(61.2, 65.6, "Rook vs bishop and knight.", ["Rook"], "yellow", 58)
cap(78.3, 82.8, "Hikaru has less time.", ["less", "time"], list(AMBER))
cap(88.2, 91.6, "Wait…", ["Wait"], "yellow", 84)
for s in S:
    s["cues"].sort(key=lambda c: c["at"])

names = ("HIKARU", "WITTY ALIEN")
loop1 = ["Hikaru beat him", "9 times in a row."]
foot = "CamefromXegave  ·  3 min blitz  ·  Dec 22, 2026"
duel = {
    "start_clock": 180.0, "top": "black",
    "players": {"white": {"name": names[1], "rating": 2503}, "black": {"name": names[0], "rating": 3416, "gold": True}},
    "clocks": clocks,
    "board": {"in": IN, "scramble": [98.7, 100.0], "out": [116.9, 117.9]},
    "gambit": {"ply": 10, "sq": "f7", "leave": 17.75, "hover_y": 655},
    "pops": [
        {"at": 16, "for": 2.2, "text": "ALIEN GAMBIT", "y": 275, "size": 104, "color": list(LIME)},
        {"at": 92, "for": 3.6, "text": "HE'S WINNING", "y": 278, "size": 104, "color": list(LIME)},
        {"at": 96, "for": 2.2, "text": "BLUNDER", "sub": "THE WIN IS GONE", "y": 258, "size": 100, "sub_size": 32,
         "color": [0.95, 0.24, 0.26]},
        {"at": 112, "for": 4.7, "text": "DRAW", "sub": "ONLY THE KINGS AND A BISHOP LEFT", "y": 1075, "x": 484, "size": 190,
         "sub_size": 34, "color": list(LIME)},
    ],
    "score": {
        "hook": {"kind": "hook", "stamps": [i / 2 for i in range(9)], "line1": loop1, "line2": "GAME 10.", "game10": 4.5,
                 "out": [5.0, 5.7], "left": [names[0], "3416"], "right": [names[1], "2503"],
                 "footer": foot},
        "final": {"kind": "final", "in": [117.0, 118.2], "stamp10": 120, "line1": "9 losses. 1 draw.", "line2": "He'll take it.",
                  "line1_at": 120, "line2_at": 122, "reset": [126.7, 127.9], "loop1": loop1, "left": [names[0], "3416"],
                  "right": [names[1], "2503"], "footer": foot},
    },
}
sc = {"id": "wittyalien-hikaru-game10", "title": "Witty_Alien vs Hikaru, game 10 (chess.com blitz, 22 Dec 2026)",
      "fen": chess.STARTING_FEN, "orientation": "white", "bpm": round(60 / BEAT, 6), "first_beat": FIRST, "seed": 10,
      "length_s": round(round((FIRST + END * BEAT) * 30) / 30, 4), "eval_start": {"cp": rows[0]["cp_before"], "label": rows[0]["eval_before"]},
      "song": {"file": "music_in/queen-st-sped-up.mp3", "start": 0.0, "gain_db": 6.0}, "duel": duel,
      "source": re.search(r'\[Link "([^"]+)"', pgn).group(1),
      "game": {"white": "Witty_Alien", "black": "Hikaru", "white_short": "WITTY ALIEN", "black_short": "HIKARU",
               "event": "chess.com 3-minute blitz, 22 Dec 2026", "result": "1/2-1/2", "start_fen": chess.STARTING_FEN,
               "moves": sans, "classes": rows}, "land": [land[i] for i in range(108)], "shots": S}
p = ROOT / "scripts5" / f"{sc['id']}.json"
p.write_text(json.dumps(sc, indent=1, ensure_ascii=False))
print("wrote", p, "length", sc["length_s"])
for i in (10, 28, 37, 43, 53, 71, 80, 81, 85, 86, 87, 107):
    print(i, f"beat {land[i]}", rows[i]["san"], rows[i]["class"], readout(rows, i)[0], clocks[i])
