"""Stil 4 script -> (engine2 Timeline for the board, UI timeline for screen-space graphics).

A Stil 4 script is a Stil 2 shot script (engine2/timeline.py schema) plus:
  * top-level "game": {white, black, event, start_fen, moves: [SAN...], classes: [classifier rows]}
  * cue {"do": "ply", "n": <ply index>, "at", "dur", ...move options}:  plays game move n and adds, all derived
    from the engine data (never typed by hand): the move, the class badge on the destination square
    (optional "pill": label pill), from/to glows in the class colour, a red glow on a checked king,
    the eval-bar update and the move ticker.  Badges/glows last until the next ply starts.
  * screen-space UI cues (timed on the same beat grid): text, pop, eval, evalbar, title, recap, punch, leak,
    ticker_hide.
"""
from __future__ import annotations

import copy
import math

import chess

from engine2 import timeline as T2

from . import theme as TH

UI_CUES = {"text", "pop", "eval", "evalbar", "title", "recap", "punch", "leak", "ticker_hide", "speed", "tag", "invert",
           "rgb", "blackout"}


class UIEvent:
    def __init__(self, kind, t_on, t_off, data):
        self.kind, self.t_on, self.t_off, self.data = kind, t_on, t_off, data

    def __repr__(self):
        return f"UIEvent({self.kind}, {self.t_on:.2f}-{self.t_off:.2f}, {self.data})"


def readout(rows, i):
    """Eval shown after ply i: the engine's evaluation of the position after the move (white POV)."""
    if i + 1 < len(rows):
        return rows[i + 1]["eval_before"], rows[i + 1]["cp_before"]
    return rows[i]["eval_after"], rows[i]["cp_after"]


def _san_label(rows, i):
    r = rows[i]
    return f"{r['move_no']}.{'' if r['color'] == 'white' else '..'} {r['san']}"


def expand(sc: dict) -> tuple[dict, list]:
    """Expand ply cues into engine2 cues; pull UI cues out. Returns (engine2 script, ui cue list with beat pos)."""
    sc = copy.deepcopy(sc)
    game = sc["game"]
    rows = game["classes"]
    sans = game["moves"]
    # board before every ply (for uci + check detection)
    b = chess.Board(game.get("start_fen", chess.STARTING_FEN))
    before = []
    for s in sans:
        before.append(b.copy())
        b.push_san(s)
    # absolute beat position of every ply cue (for "until next ply")
    ply_pos = []
    tb = 0.0
    for shot in sc["shots"]:
        for c in shot.get("cues", []):
            if c["do"] == "ply":
                ply_pos.append(tb + float(c.get("at", 0)))
        tb += float(shot.get("dur", 0))
    ply_pos.sort()
    ui = []
    tb = 0.0
    for si, shot in enumerate(sc["shots"]):
        new = []
        for c in shot.get("cues", []):
            do = c["do"]
            if do in UI_CUES:
                ui.append((tb + float(c.get("at", 0)), si, c))
                continue
            if do != "ply":
                new.append(c)
                continue
            n = int(c["n"])
            r = rows[n]
            bd = before[n]
            mv = bd.parse_san(sans[n])
            if r["san"] != sans[n]:
                raise T2.ScriptError(f"ply {n}: classification row {r['san']} != move {sans[n]}")
            kind = r["class"]
            eng = bool(c.get("engine"))          # --resigned-mate: a move of the engine line, not of the game
            ef = game.get("engine_from")
            if ef is not None and (n >= ef) != eng:
                raise T2.ScriptError(f"ply {n} {sans[n]}: engine-line flag must be set exactly on plies >= {ef}")
            if "kind" in c and c["kind"] != kind:
                raise T2.ScriptError(f"ply {n} {sans[n]}: script asks for badge {c['kind']!r} but the engine says {kind!r}")
            at = float(c.get("at", 0))
            dur = float(c.get("dur", 0.75))
            land = at + dur
            pos = tb + at
            nxt = [p for p in ply_pos if p > pos + 1e-6]
            life = (nxt[0] - (tb + land)) if nxt else None
            if c.get("keep"):
                life = None
            mc = {k: v for k, v in c.items() if k in ("style", "ease", "spin", "kick", "knock", "whoosh", "sync")}
            mc.update({"do": "move", "uci": mv.uci(), "san": sans[n].rstrip("+#"), "at": at, "dur": dur})
            mc["san"] = bd.san(mv)
            new.append(mc)
            col = list(TH.cls_rgb(kind)) if kind != "mate" else list(TH.CLS["blunder"][0])
            if eng:
                col = list(TH.ENGINE_RGB)
            fs, ts = chess.square_name(mv.from_square), chess.square_name(mv.to_square)
            gl_int = float(c.get("glow", 0.40 if eng else (0.55 if TH.CLS[kind][3] else 0.70)))
            if gl_int > 0:
                g = {"do": "glow", "sq": fs, "color": col, "intensity": gl_int * 0.6,
                     "at": at + dur * float(c.get("glow_from", 0.3))}
                g2 = {"do": "glow", "sq": ts, "color": col, "intensity": gl_int, "at": land}
                if life is not None:
                    g["for"] = life + dur * 0.7
                    g2["for"] = life
                new += [g, g2]
            bdg = {"do": "badge", "sq": ts, "kind": kind, "at": land + float(c.get("badge_delay", 0.0)),
                   "pill": bool(c.get("pill", False))}
            for k in ("pill_side", "pill_text", "corner", "size", "pill_scale"):
                if k in c:
                    bdg[k] = c[k]
            if life is not None:
                bdg["for"] = max(0.05, life - float(c.get("badge_delay", 0.0)))
            if not eng:                          # engine moves get no verdict badge (they were never played)
                new.append(bdg)
            after = bd.copy()
            after.push(mv)
            if after.is_check() and c.get("check_glow", True):
                ksq = chess.square_name(after.king(after.turn))
                kg = {"do": "glow", "sq": ksq, "color": "red", "intensity": 0.95, "at": land, "pulse": 0.25}
                if life is not None:
                    kg["for"] = life
                new.append(kg)
            if after.is_checkmate() and c.get("mate_badge", True):
                ksq = chess.square_name(after.king(after.turn))
                new.append({"do": "badge", "sq": ksq, "kind": "mate", "at": land + 0.25, "corner": "tr", "size": 0.56})
            ev, cp = readout(rows, n)
            if c.get("eval", True):
                ui.append((tb + land, si, {"do": "eval", "cp": cp, "label": ev, "slam": bool(c.get("slam", False)),
                                           "ply": n}))
            if c.get("ticker", True):
                ui.append((tb + land, si, {"do": "ticker", "text": _san_label(rows, n), "kind": "engine" if eng else kind,
                                           "ply": n, "engine": eng}))
        shot["cues"] = new
        tb += float(shot.get("dur", 0))
    return sc, ui


def compile4(sc: dict, fps=30, beat_time=None, t_end=None):
    sc2, ui_raw = expand(sc)
    tl = T2.compile_script(sc2, fps, beat_time=beat_time, t_end=t_end)
    bpm = sc.get("bpm")
    beat = 60.0 / bpm

    def B(b):
        return float(beat_time(b)) if beat_time is not None else b * beat

    ui = []
    for (bp, si, c) in sorted(ui_raw, key=lambda x: x[0]):
        t_on = B(bp)
        t_off = B(bp + float(c["for"])) if "for" in c else 1e9
        d = {k: v for k, v in c.items() if k not in ("do", "at", "for")}
        if "dur" in d and c["do"] in ("leak", "punch", "speed"):
            d["dur_s"] = B(bp + float(d["dur"])) - t_on
        ui.append(UIEvent(c["do"], t_on, t_off, d))
        if "sync" in c:
            tl.sync_events.append((t_on, c["sync"], f"{c['do']} {str(c.get('text', ''))[:12]}".strip()))
    tl.sync_events.sort()
    # tickers end when the next one starts
    tick = [u for u in ui if u.kind == "ticker"]
    for a, b in zip(tick, tick[1:]):
        if b.t_on <= a.t_off:
            a.t_off = b.t_on
            a.data["_succ"] = True             # replaced in place, no fade-out overlap
    for u in ui:
        if u.kind == "ticker_hide":
            for tk in tick:
                if tk.t_on <= u.t_on < tk.t_off:
                    tk.t_off = u.t_on
    tl.ui = ui
    tl.game = sc["game"]
    tl.script4 = sc
    return tl
