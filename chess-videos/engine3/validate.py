"""Stil 3 validation: schema, legality (timeline builder), line truth, caption readability,
and Stockfish-backed checks of factual claims in captions/tags.

Rules
* line threat : the piece on `from` attacks `to` (python-chess attacks, blockers respected) and `to` is
                empty or holds an enemy piece.
* line defend : the piece on `from` attacks `to` and `to` holds a piece of the same colour (protection)
                or is empty (the square is guarded).
* line target : `from` and `to` lie on one rank/file/diagonal or a knight jump apart (an idea / open line).
* claims      : a caption/tag/say that says mate ("mat"), check ("şah!", "şah çek"), or wins/forces something
                ("kazan", "bizim", "zorunda", "zorunlu", "tek hamle", "çaresiz", "kaçış yok", "kaybed")
                must be backed by the board (a checkmate / check really happens in that beat) or by a
                `verify` block that Stockfish confirms:
                  {"mate_in": N}               side to move mates in <= N
                  {"threat_mate": N}           if the other side could move again, it would mate in <= N
                  {"best": "Nd4", "unique_margin": 2.0}   SAN is the engine's best move (and the 2nd best is
                                               at least `unique_margin` pawns worse)
                  {"eval_min": 2.0, "for": "black"}       evaluation for that side >= value (pawns)
                position: "at": "start" | "end" (default end) of the beat, or an explicit "fen".
* captions    : fit in 3 lines; on screen >= max(1.6 s, 0.3 s/word) (the builder lengthens beats; checked again).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import chess
import chess.engine

from . import script as S3

ROOT = Path(__file__).resolve().parent.parent
SF = ROOT / "vendor" / "sf"
SF_CACHE = ROOT / "build" / "style3" / "sf_cache.json"

MATE_RE = re.compile(r"\bmat(\b|ı|a|la|tır|t|!)", re.I)
CHECK_RE = re.compile(r"(şah!|şah çek|^ŞAH$)", re.I)
WIN_RE = re.compile(r"(kazan|bizim\b|zorunda|zorunlu|tek hamle|çaresiz|kaçış yok|kaybed|bedava)", re.I)


def _line_truth(o) -> str | None:
    b = chess.Board(o.data["fen"])
    f, t, c = o.data["from"], o.data["to"], o.data["color"]
    pf, pt = b.piece_at(f), b.piece_at(t)
    name = f"{o.data['where']}: line {chess.square_name(f)}->{chess.square_name(t)} ({c})"
    if c == "target":
        df = chess.square_file(t) - chess.square_file(f)
        dr = chess.square_rank(t) - chess.square_rank(f)
        if df == 0 or dr == 0 or abs(df) == abs(dr) or {abs(df), abs(dr)} == {1, 2}:
            return None
        return f"{name}: squares are not on one line/diagonal nor a knight jump apart"
    if pf is None:
        return f"{name}: no piece on {chess.square_name(f)} in {b.fen()}"
    if t not in b.attacks(f):
        return f"{name}: the {chess.piece_name(pf.piece_type)} on {chess.square_name(f)} does not attack " \
               f"{chess.square_name(t)} in {b.fen()}"
    if c == "threat" and pt is not None and pt.color == pf.color:
        return f"{name}: {chess.square_name(t)} holds a piece of the same colour (use color 'defend')"
    if c == "defend" and pt is not None and pt.color != pf.color:
        return f"{name}: 'defend' needs an own piece or an empty (guarded) square on {chess.square_name(t)}"
    return None


class Engine:
    def __init__(self):
        self.eng = None
        self.cache = json.loads(SF_CACHE.read_text()) if SF_CACHE.exists() else {}

    def analyse(self, fen: str, depth: int = 20, multipv: int = 2):
        key = f"{fen}|{depth}|{multipv}"
        if key in self.cache:
            return self.cache[key]
        if self.eng is None:
            self.eng = chess.engine.SimpleEngine.popen_uci(str(SF))
            self.eng.configure({"Threads": 1, "Hash": 64})
        b = chess.Board(fen)
        info = self.eng.analyse(b, chess.engine.Limit(depth=depth), multipv=multipv)
        out = []
        for inf in info:
            sc = inf["score"].pov(b.turn)
            out.append({"san": b.san(inf["pv"][0]), "cp": sc.score(mate_score=100000),
                        "mate": sc.mate()})
        self.cache[key] = out
        SF_CACHE.parent.mkdir(parents=True, exist_ok=True)
        SF_CACHE.write_text(json.dumps(self.cache, ensure_ascii=False, indent=0))
        return out

    def close(self):
        if self.eng:
            self.eng.quit()


def _verify(v: dict, beat, eng: Engine) -> str | None:
    fen = v.get("fen") or (beat.fen_start if v.get("at") == "start" else beat.fen_end)
    b = chess.Board(fen)
    depth = int(v.get("depth", 20))
    if "mate_in" in v:
        r = eng.analyse(fen, depth, 1)[0]
        if not (r["mate"] and 0 < r["mate"] <= v["mate_in"]):
            return f"Stockfish finds no mate in {v['mate_in']} for the side to move in {fen} (got {r})"
    if "threat_mate" in v:
        if b.is_check():
            return "threat_mate: side to move is in check, a null move is impossible"
        b.push(chess.Move.null())
        r = eng.analyse(b.fen(), depth, 1)[0]
        if not (r["mate"] and 0 < r["mate"] <= v["threat_mate"]):
            return f"threat_mate {v['threat_mate']}: no such mate threat in {fen} (got {r})"
    if "best" in v:
        r = eng.analyse(fen, depth, 2)
        if r[0]["san"] != v["best"]:
            return f"Stockfish's best move in {fen} is {r[0]['san']} ({r[0]['cp']} cp), not {v['best']}"
        m = v.get("unique_margin")
        if m is not None and len(r) > 1 and (r[0]["cp"] - r[1]["cp"]) < m * 100:
            return f"{v['best']} is not unique: 2nd best {r[1]['san']} is only {(r[0]['cp'] - r[1]['cp']) / 100:.2f} worse"
    if "eval_min" in v:
        side = v.get("for", "white")
        r = eng.analyse(fen, depth, 1)[0]
        cp = r["cp"] if (b.turn == (side == "white")) else -r["cp"]
        if cp < v["eval_min"] * 100:
            return f"eval for {side} in {fen} is {cp / 100:+.2f}, below {v['eval_min']:+.2f}"
    return None


def beat_positions(tl, beat):
    """All positions reached during a beat (after each event that starts inside it)."""
    evs = [e for e in tl.events if beat.t0 <= e.t0 < beat.t1]
    # the position the beat starts on counts too, unless the beat jumps to another position
    out = [] if any(e.kind == "set" for e in evs) else [chess.Board(beat.fen_start)]
    return out + [e.after for e in evs]


def validate(tl, use_engine: bool = True) -> tuple[list[str], list[str]]:
    errors = list(tl.errors)
    warnings = list(tl.warnings)
    for o in tl.overlays:
        if o.kind == "line":
            m = _line_truth(o)
            if m:
                errors.append(m)
    eng = Engine() if use_engine else None
    try:
        for b in tl.beats:
            texts = " ".join([b.caption, b.tag, b.say] + [c.text for c in tl.cards if c.beat == b.index])
            vs = b.verify if isinstance(b.verify, list) else ([b.verify] if b.verify else [])
            ok_verify = False
            for v in vs:
                if eng is None:
                    continue
                msg = _verify(v, b, eng)
                if msg:
                    errors.append(f"{b.src}: verify failed: {msg}")
                else:
                    ok_verify = True
            pos = beat_positions(tl, b)
            mate = any(p.is_checkmate() for p in pos)
            check = any(p.is_check() for p in pos)
            if MATE_RE.search(texts) and not (mate or ok_verify or eng is None):
                errors.append(f"{b.src}: text claims mate ({MATE_RE.search(texts).group(0)!r}) but no checkmate "
                              f"happens in this beat and no passing 'verify' block backs it")
            shown = [b.caption, b.tag] + [c.text for c in tl.cards if c.beat == b.index]
            chk = next((m for m in (CHECK_RE.search(x) for x in shown) if m), None)
            if chk and not (check or mate or ok_verify):
                errors.append(f"{b.src}: caption/tag claims check ({chk.group(0)!r}) but no check "
                              f"happens in this beat")
            if WIN_RE.search(texts) and not (mate or ok_verify or eng is None):
                errors.append(f"{b.src}: text states a result ({WIN_RE.search(texts).group(0)!r}); add a "
                              f"'verify' block (eval_min / best / mate_in) that Stockfish can confirm")
            if b.caption and b.caption.strip() and b.caption.upper() == b.caption and len(b.caption) > 12:
                warnings.append(f"{b.src}: caption is ALL CAPS - Stil 3 captions are sentence case")
    finally:
        if eng:
            eng.close()
    # caption readability (time each caption run is on screen)
    runs = []
    for b in tl.beats:
        has_card = any(c.beat == b.index for c in tl.cards)
        if b.caption.strip() or has_card or not runs:
            runs.append([b.caption or "(card)", b.t0, b.t1])
        else:
            runs[-1][2] = b.t1
    for text, t0, t1 in runs:
        need = S3.caption_min(text if text != "(card)" else "x")
        if t1 - t0 + 1e-6 < need:
            errors.append(f"caption {text!r} is on screen {t1 - t0:.2f}s < {need:.2f}s")
    total = tl.duration
    if not 20 <= total <= 150:
        warnings.append(f"duration {total:.1f}s is unusual for a Short")
    for k in ("title", "description", "hashtags"):
        if k not in tl.script:
            warnings.append(f"missing metadata {k!r}")
    return errors, warnings
