"""Script loading, validation and timeline construction.

The timeline is a flat, time-stamped description of everything that happens in
the video; the renderer only has to sample it at each frame time.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chess

from .captions import fit_caption

# ---------------------------------------------------------------- constants
MOVE_DUR = 0.30          # piece slide
FADE_IN = 0.15           # arrows / highlights
FADE_OUT = 0.12
BADGE_POP = 0.30
SET_FADE = 0.25          # cross-fade for set_position
LEAD_FIRST = 0.35        # silence before the first beat's speech
LEAD = 0.10              # silence before every other beat's speech
TAIL = 0.38              # pause after speech (natural gap between beats)
EMPTY_HOLD = 1.3         # beats without speech
MOVE_GAP = 0.55          # min spacing between consecutive moves in one beat
MIN_VIS = 0.8            # an arrow/highlight/badge stays visible at least this long in its beat
CHARS_PER_SEC = 15.5     # duration estimate when TTS is not available (dry run)

EXPRESSIONS = ("neutral", "happy", "wink", "surprised", "thinking", "smirk", "wince", "worried")
SOUNDS = ("success", "move", "capture", "tick")
ARROW_COLORS = ("red", "yellow", "orange", "green", "blue")
HL_COLORS = ("red", "green", "yellow", "blue", "check")
BADGE_KINDS = ("great", "brilliant", "best", "good", "mate", "mistake", "inaccuracy", "blunder")

TOP_KEYS = {"id", "title", "description", "hashtags", "orientation", "start_fen", "beats", "voice", "notes",
            "caption_pop"}
BEAT_KEYS = {"caption", "say", "expression", "actions", "hold", "min_duration", "notes"}
ACTION_KEYS = {
    "move": {"type", "uci", "san", "badge", "at", "keep", "force", "sound", "badge_delay"},
    "arrow": {"type", "from", "to", "color", "at"},
    "highlight": {"type", "squares", "color", "at"},
    "badge": {"type", "square", "kind", "at", "badge_delay"},
    "clear": {"type", "what", "at"},
    "set_position": {"type", "fen", "last_move", "at", "fade"},
    "countdown": {"type", "seconds", "at", "tick"},
    "sound": {"type", "name", "at"},
}

# raw notation that a TTS voice would mangle
NOTATION_RE = re.compile(
    r"(\b[KQRBNŞVFAkqrbn]?[a-h]?x?[a-h][1-8]\b|\b[a-h][1-8]\b|O-O|0-0|[+#=]|\bx[a-h]|\d)")


CLEAR_WHAT = {
    "all": {"arrow", "highlight", "badge", "lastmove", "check"},
    "arrows": {"arrow"}, "highlights": {"highlight"}, "badges": {"badge"},
    "lastmove": {"lastmove", "check"}, "check": {"check"},
}


class ScriptError(Exception):
    pass


@dataclass
class Overlay:
    kind: str                      # lastmove | check | highlight | arrow | badge
    data: dict
    t_on: float
    t_off: float = float("inf")
    uid: int = 0
    fade_out: float = FADE_OUT     # 0 = vanish on the frame it is turned off (hard cut)


@dataclass
class BoardEvent:
    kind: str                      # move | set
    t0: float
    t1: float
    before: chess.Board
    after: chess.Board
    move: chess.Move | None = None
    capture: bool = False


@dataclass
class BeatT:
    index: int
    caption: str
    say: str
    expression: str
    t0: float
    t1: float
    speech_t0: float
    speech_dur: float
    wav: str | None
    countdowns: list = field(default_factory=list)   # (t0, seconds)


@dataclass
class Timeline:
    script: dict
    beats: list[BeatT]
    events: list[BoardEvent]
    overlays: list[Overlay]
    sfx: list[tuple[float, str]]
    duration: float
    start_board: chess.Board
    flipped: bool
    warnings: list[str] = field(default_factory=list)

    def board_at(self, t: float) -> chess.Board:
        b = self.start_board
        for e in self.events:
            if e.t0 <= t:
                b = e.after
        return b


def load(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _sq(name: Any, where: str, errors: list) -> int | None:
    try:
        return chess.parse_square(str(name))
    except Exception:
        errors.append(f"{where}: invalid square {name!r}")
        return None


def say_problems(say: str) -> list[str]:
    out = []
    for m in NOTATION_RE.finditer(say):
        tok = m.group(0)
        out.append(tok)
    return out


def check_schema(s: dict) -> list[str]:
    """Structural checks that don't need chess logic."""
    e: list[str] = []
    if not isinstance(s, dict):
        return ["top level must be an object"]
    for k in s:
        if k not in TOP_KEYS:
            e.append(f"unknown top-level key {k!r}")
    for k in ("id", "start_fen", "beats"):
        if k not in s:
            e.append(f"missing top-level key {k!r}")
    if "id" in s and not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", str(s["id"])):
        e.append("id must be lowercase letters/digits/-/_ (used as file name)")
    if "caption_pop" in s and not isinstance(s["caption_pop"], bool):
        e.append("caption_pop must be true or false")
    if s.get("orientation", "white") not in ("white", "black"):
        e.append("orientation must be 'white' or 'black'")
    if "hashtags" in s and not (isinstance(s["hashtags"], list) and all(isinstance(h, str) for h in s["hashtags"])):
        e.append("hashtags must be a list of strings")
    beats = s.get("beats")
    if not isinstance(beats, list) or not beats:
        e.append("beats must be a non-empty list")
        return e
    for i, b in enumerate(beats):
        w = f"beat {i}"
        if not isinstance(b, dict):
            e.append(f"{w}: must be an object")
            continue
        for k in b:
            if k not in BEAT_KEYS:
                e.append(f"{w}: unknown key {k!r}")
        if not isinstance(b.get("caption", ""), str):
            e.append(f"{w}: caption must be a string")
        if not isinstance(b.get("say", ""), str):
            e.append(f"{w}: say must be a string")
        if b.get("expression", "neutral") not in EXPRESSIONS:
            e.append(f"{w}: expression must be one of {EXPRESSIONS}")
        for k in ("hold", "min_duration"):
            if k in b and not (isinstance(b[k], (int, float)) and 0 <= b[k] <= 30):
                e.append(f"{w}: {k} must be a number of seconds (0-30)")
        acts = b.get("actions", [])
        if not isinstance(acts, list):
            e.append(f"{w}: actions must be a list")
            continue
        for j, a in enumerate(acts):
            wa = f"{w} action {j}"
            if not isinstance(a, dict) or a.get("type") not in ACTION_KEYS:
                e.append(f"{wa}: type must be one of {sorted(ACTION_KEYS)}")
                continue
            for k in a:
                if k not in ACTION_KEYS[a["type"]]:
                    e.append(f"{wa} ({a['type']}): unknown key {k!r}")
            if "at" in a and not (isinstance(a["at"], (int, float)) and 0 <= a["at"] <= 1.5):
                e.append(f"{wa}: at must be a fraction of the beat (0..1)")
            t = a["type"]
            if t == "move" and not (a.get("uci") or a.get("san")):
                e.append(f"{wa}: move needs 'uci' (e.g. 'e2e4') or 'san'")
            if t == "move" and a.get("badge") is not None and a["badge"] not in BADGE_KINDS:
                e.append(f"{wa}: badge must be one of {BADGE_KINDS}")
            if t == "arrow":
                if a.get("color", "red") not in ARROW_COLORS:
                    e.append(f"{wa}: arrow color must be one of {ARROW_COLORS}")
                if "from" not in a or "to" not in a:
                    e.append(f"{wa}: arrow needs from/to")
            if t == "highlight":
                if a.get("color", "yellow") not in HL_COLORS:
                    e.append(f"{wa}: highlight color must be one of {HL_COLORS}")
                if not isinstance(a.get("squares"), list) or not a["squares"]:
                    e.append(f"{wa}: highlight needs a non-empty 'squares' list")
            if t == "badge":
                if a.get("kind") not in BADGE_KINDS:
                    e.append(f"{wa}: badge kind must be one of {BADGE_KINDS}")
                if "square" not in a:
                    e.append(f"{wa}: badge needs 'square'")
            if t == "clear" and a.get("what", "all") not in CLEAR_WHAT:
                e.append(f"{wa}: clear.what must be one of {'|'.join(CLEAR_WHAT)}")
            if "badge_delay" in a and not (isinstance(a["badge_delay"], (int, float)) and 0 <= a["badge_delay"] <= 10):
                e.append(f"{wa}: badge_delay must be a number of seconds (0-10)")
            if t == "set_position" and "fen" not in a:
                e.append(f"{wa}: set_position needs 'fen'")
            if t == "sound" and a.get("name") not in SOUNDS:
                e.append(f"{wa}: sound name must be one of {SOUNDS}")
            if t == "countdown":
                n = a.get("seconds", 3)
                if not (isinstance(n, int) and 1 <= n <= 9):
                    e.append(f"{wa}: countdown seconds must be an integer 1..9")
    return e


def build_timeline(s: dict, durations: list[float] | None = None, wavs: list | None = None,
                   strict: bool = True) -> Timeline:
    """Build the timeline. durations[i] = speech length of beat i (seconds)."""
    errors = check_schema(s)
    if errors:
        raise ScriptError("\n".join(errors))
    warnings: list[str] = []
    try:
        board = chess.Board(s["start_fen"])
    except Exception as ex:
        raise ScriptError(f"start_fen invalid: {ex}")
    if board.status() & ~chess.STATUS_VALID and not board.is_valid():
        warnings.append(f"start_fen is not a strictly valid position: {board.status()!r}")
    start_board = board.copy()
    flipped = s.get("orientation", "white") == "black"

    beats_t: list[BeatT] = []
    events: list[BoardEvent] = []
    overlays: list[Overlay] = []
    sfx: list[tuple[float, str]] = []
    errs: list[str] = []
    uid = 0

    def add(kind, data, t_on):
        nonlocal uid
        uid += 1
        o = Overlay(kind, data, t_on, uid=uid)
        overlays.append(o)
        return o

    def turn_off(pred, t, fade=FADE_OUT):
        for o in overlays:
            if o.t_off == float("inf") and o.t_on <= t + 1e-6 and pred(o):
                o.t_off = t
                o.fade_out = fade

    t = 0.0
    broken = False
    for i, b in enumerate(s["beats"]):
        w = f"beat {i}"
        say = b.get("say", "").strip()
        caption = b.get("caption", "")
        if caption:
            size, _ = fit_caption(caption)
            if size is None:
                errs.append(f"{w}: caption does not fit the bubble in 3 lines even at the minimum size: {caption!r}")
        if say:
            bad = say_problems(say)
            if bad:
                errs.append(f"{w}: 'say' contains raw notation/digits/symbols the voice would mangle: {bad} "
                            f"-> spell them out (see README pronunciation guide)")
        sp = durations[i] if durations else (len(say) / CHARS_PER_SEC if say else 0.0)
        lead = LEAD_FIRST if i == 0 else LEAD
        speech_t0 = t + lead
        d_ref = sp if sp > 0 else EMPTY_HOLD
        end_needed = lead + (sp + TAIL if sp > 0 else EMPTY_HOLD)

        acts = b.get("actions", [])
        n_moves = sum(1 for a in acts if a["type"] == "move")
        spacing = max(MOVE_GAP, (d_ref * 0.85) / max(1, n_moves))
        cursor = lead
        next_move = lead
        floor_t = lead          # nothing listed after a move may happen before that move has landed
        last_annot = None       # time of the latest arrow/highlight added in this beat
        countdowns = []
        for j, a in enumerate(acts):
            wa = f"{w} action {j}"
            typ = a["type"]
            if "at" in a:
                cursor = max(lead + float(a["at"]) * d_ref, floor_t)
                next_move = cursor
            if typ == "move":
                st = max(cursor, next_move) if "at" not in a else cursor
                if last_annot is not None and not a.get("keep") and "at" not in a:
                    st = max(st, last_annot + MIN_VIS)      # let the annotation be seen before the move wipes it
                ta = t + st
                mv = None
                try:
                    if a.get("uci"):
                        mv = chess.Move.from_uci(a["uci"])
                    else:
                        mv = board.parse_san(a["san"])
                except Exception as ex:
                    errs.append(f"{wa}: cannot parse move {a.get('uci') or a.get('san')!r}: {ex}")
                    continue
                if a.get("force") and board.piece_at(mv.from_square) and \
                        board.piece_at(mv.from_square).color != board.turn:
                    board.push(chess.Move.null())
                if broken:
                    continue
                if mv not in board.legal_moves:
                    # allow omitted promotion piece -> queen
                    if mv.promotion is None and chess.Move(mv.from_square, mv.to_square, chess.QUEEN) in board.legal_moves:
                        mv = chess.Move(mv.from_square, mv.to_square, chess.QUEEN)
                    else:
                        side = "white" if board.turn else "black"
                        pc = board.piece_at(mv.from_square)
                        hint = ""
                        if pc is None:
                            hint = f" - there is no piece on {chess.square_name(mv.from_square)}"
                        elif pc.color != board.turn:
                            hint = (f" - the piece on {chess.square_name(mv.from_square)} belongs to the side NOT to "
                                    f"move (add \"force\": true to let the same side move twice)")
                        errs.append(f"{wa}: illegal move {a.get('uci') or a.get('san')!r} in position "
                                    f"{board.fen()} ({side} to move){hint}. Legal: "
                                    f"{', '.join(sorted(m.uci() for m in board.legal_moves))[:300]}")
                        errs.append(f"{wa}: (later moves are not checked until this one is fixed)")
                        broken = True
                        continue
                before = board.copy()
                capture = board.is_capture(mv)
                san = board.san(mv)
                board.push(mv)
                after = board.copy()
                events.append(BoardEvent("move", ta, ta + MOVE_DUR, before, after, mv, capture))
                if not a.get("keep"):
                    turn_off(lambda o: o.kind in ("arrow", "highlight"), ta)
                    # badges survive later moves of the same beat; a move in a later beat clears them
                    turn_off(lambda o: o.kind == "badge" and o.data.get("beat") != i, ta)
                # a badge never outlives its piece: moving from / onto its square removes it
                # ...and vanishes at once (no ghost over a piece that is already leaving / arriving)
                turn_off(lambda o: o.kind == "badge" and o.data["square"] in (mv.from_square, mv.to_square), ta, 0.0)
                turn_off(lambda o: o.kind in ("lastmove", "check"), ta, 0.0)
                add("lastmove", {"squares": [mv.from_square, mv.to_square]}, ta)
                land = ta + MOVE_DUR
                if a.get("sound", True):
                    sfx.append((land, "capture" if capture else "move"))
                if after.is_check():
                    k = after.king(after.turn)
                    if k is not None:
                        add("check", {"squares": [k], "color": "check"}, land)
                if a.get("badge"):
                    bt = land + 0.02 + float(a.get("badge_delay", 0))
                    add("badge", {"square": mv.to_square, "kind": a["badge"], "beat": i}, bt)
                    end_needed = max(end_needed, bt - t + MIN_VIS)
                if not a.get("keep"):
                    last_annot = None
                cursor = st + MOVE_DUR + 0.05
                floor_t = cursor
                next_move = st + spacing
                end_needed = max(end_needed, cursor + 0.35)
            elif typ == "arrow":
                f_ = _sq(a.get("from"), wa, errs)
                to = _sq(a.get("to"), wa, errs)
                if f_ is None or to is None:
                    continue
                if f_ == to:
                    errs.append(f"{wa}: arrow from == to")
                    continue
                add("arrow", {"from": f_, "to": to, "color": a.get("color", "red")}, t + cursor)
                last_annot = cursor
                end_needed = max(end_needed, cursor + MIN_VIS)
            elif typ == "highlight":
                sqs = [_sq(x, wa, errs) for x in a.get("squares", [])]
                if any(x is None for x in sqs):
                    continue
                add("highlight", {"squares": sqs, "color": a.get("color", "yellow")}, t + cursor)
                last_annot = cursor
                end_needed = max(end_needed, cursor + MIN_VIS)
            elif typ == "badge":
                q = _sq(a.get("square"), wa, errs)
                if q is None:
                    continue
                bt = cursor + float(a.get("badge_delay", 0))
                add("badge", {"square": q, "kind": a["kind"], "beat": i}, t + bt)
                end_needed = max(end_needed, bt + MIN_VIS)
            elif typ == "clear":
                what = a.get("what", "all")
                kinds = CLEAR_WHAT[what]
                if "at" not in a and last_annot is not None and kinds & {"arrow", "highlight"}:
                    # [arrow, clear, arrow2] without `at`: give the first annotation time to be seen
                    cursor = max(cursor, last_annot + MIN_VIS)
                turn_off(lambda o: o.kind in kinds, t + cursor)
                if kinds & {"arrow", "highlight"}:
                    last_annot = None
            elif typ == "set_position":
                try:
                    nb = chess.Board(a["fen"])
                except Exception as ex:
                    errs.append(f"{wa}: invalid fen: {ex}")
                    continue
                ta = t + cursor
                fade = SET_FADE if a.get("fade") else 0.0
                events.append(BoardEvent("set", ta, ta + fade, board.copy(), nb.copy()))
                # annotations of the old position leave together with it: same frame for a hard cut,
                # or fading with the board when "fade": true
                turn_off(lambda o: True, ta, fade)
                board = nb
                broken = False
                if a.get("last_move"):
                    try:
                        lm = chess.Move.from_uci(a["last_move"])
                        add("lastmove", {"squares": [lm.from_square, lm.to_square]}, ta)
                    except Exception:
                        errs.append(f"{wa}: last_move must be uci like 'e2e4'")
                if nb.is_check():
                    k = nb.king(nb.turn)
                    if k is not None:
                        add("check", {"squares": [k], "color": "check"}, ta)
                cursor += fade + 0.05
                floor_t = cursor
                last_annot = None
                end_needed = max(end_needed, cursor + 0.3)
            elif typ == "sound":
                sfx.append((t + cursor, a["name"]))
            elif typ == "countdown":
                n = int(a.get("seconds", 3))
                st = cursor if "at" in a else max(cursor, lead + sp + 0.15)
                countdowns.append((t + st, n))
                if a.get("tick", True):
                    for k_ in range(n):
                        sfx.append((t + st + k_, "tick"))
                cursor = st + n
                end_needed = max(end_needed, cursor + 0.15)
        if b.get("hold"):
            end_needed += float(b["hold"])
        dur = max(end_needed, float(b.get("min_duration", 0)))
        beats_t.append(BeatT(i, caption, say, b.get("expression", "neutral"), t, t + dur,
                             speech_t0, sp, wavs[i] if wavs else None, countdowns))
        t += dur
    if errs and strict:
        raise ScriptError("\n".join(errs))
    events.sort(key=lambda e: e.t0)   # `at` may schedule out of list order; the renderer needs time order
    tl = Timeline(s, beats_t, events, overlays, sfx, t + 0.4, start_board, flipped, warnings)
    tl.errors = errs
    return tl
