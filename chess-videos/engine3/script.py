"""Stil 3 script schema + timeline builder.

The beat format is a superset of Stil 1 (`engine/script.py`): a Stil 1 script loads after
`tools/convert1to3.py` (arrow/highlight are also accepted as aliases of line/glow).
Board logic is python-chess; script loading, the "say" notation check and the speech pacing
constants are imported from Stil 1.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import chess

from engine.script import LEAD, LEAD_FIRST, TAIL, CHARS_PER_SEC, load, say_problems  # noqa: F401  (reuse)

# ------------------------------------------------------------------ timing
MOVE_DUR = 0.48          # start -> landing (path draws first, piece follows)
PATH_GROW = 0.22
TRAVEL_DELAY = 0.08
TRAIL_FADE = 0.40
MOVE_GAP = 0.70          # min spacing between consecutive moves of one beat
FADE_IN = 0.22
FADE_OUT = 0.18
LINE_GROW = 0.30
MIN_VIS = 0.8
EMPTY_HOLD = 1.3
REWIND_DUR = 0.55        # glitch + board swap
SET_FADE = 0.30
BURST_LIFE = 1.4
RING_LIFE = 0.75
GHOST_LIFE = 1.1
CAPTION_MIN = 1.6        # caption readability: >= 1.6 s or 0.3 s per word
CAPTION_PER_WORD = 0.30
END_CARD_DUR = 3.6

COLORS = ("threat", "defend", "target")
GLOW_COLORS = ("threat", "defend", "target", "check")
ARROW_MAP = {"red": "threat", "green": "defend", "blue": "defend", "yellow": "target", "orange": "target"}
HL_MAP = {"red": "threat", "check": "check", "green": "defend", "blue": "defend", "yellow": "target"}
BADGE_KINDS = ("great", "brilliant", "best", "good", "mate", "mistake", "inaccuracy", "blunder")
SOUNDS = ("move", "capture", "tick", "success", "whoosh", "swish", "rewind", "shimmer", "pop", "bell", "boom")
CLEAR_WHAT = {
    "all": {"line", "glow", "badge", "lastmove", "check", "ghost"},
    "lines": {"line"}, "glows": {"glow"}, "badges": {"badge"}, "ghosts": {"ghost"},
    "lastmove": {"lastmove", "check"}, "check": {"check"},
    # Stil 1 names
    "arrows": {"line"}, "highlights": {"glow"},
}
VERIFY_KEYS = {"mate_in", "threat_mate", "best", "unique_margin", "eval_min", "for", "at", "fen", "depth"}

TOP_KEYS = {"id", "title", "description", "hashtags", "orientation", "start_fen", "beats", "voice", "notes",
            "caption_pop", "header", "hook", "end_card", "style"}
BEAT_KEYS = {"caption", "say", "expression", "actions", "hold", "min_duration", "notes", "tag", "highlight",
             "title", "dim", "verify"}
HOOK_KEYS = {"fen", "last_move", "title", "beats"}
_AT = {"type", "at"}
ACTION_KEYS = {
    "move": _AT | {"uci", "san", "badge", "badge_delay", "keep", "force", "sound", "trail", "ghost", "burst"},
    "line": _AT | {"from", "to", "color", "grow"},
    "glow": _AT | {"square", "squares", "color"},
    "burst": _AT | {"square", "color", "sound"},
    "card": _AT | {"text", "tag"},
    "ghost": _AT | {"square", "piece"},
    "badge": _AT | {"square", "kind", "badge_delay"},
    "clear": _AT | {"what"},
    "set_position": _AT | {"fen", "last_move", "style", "fade"},
    "rewind": _AT | {"fen", "last_move"},
    "countdown": _AT | {"seconds", "tick"},
    "sound": _AT | {"name"},
    # Stil 1 aliases (mapped to line / glow)
    "arrow": _AT | {"from", "to", "color"},
    "highlight": _AT | {"squares", "color"},
}


class ScriptError(Exception):
    pass


@dataclass
class Overlay:
    kind: str                 # lastmove check line glow badge ghost | transient: burst ring flash ghostfade
    data: dict
    t_on: float
    t_off: float = float("inf")
    fade_out: float = FADE_OUT
    uid: int = 0


@dataclass
class BoardEvent:
    kind: str                 # move | set
    t0: float
    t1: float
    before: chess.Board
    after: chess.Board
    move: chess.Move | None = None
    capture: bool = False
    style: str = "cut"        # set: cut | fade | rewind
    trail: bool = True
    path: list = field(default_factory=list)   # waypoints (file, rank); the piece travels along them


@dataclass
class Card:
    t_on: float
    t_off: float
    text: str
    tag: str
    beat: int


@dataclass
class BeatT:
    index: int                # index in the combined list (hook beats first)
    caption: str
    say: str
    tag: str
    highlight: list
    dim: bool
    t0: float
    t1: float
    speech_t0: float
    speech_dur: float
    wav: str | None
    hook: bool
    fen_start: str
    fen_end: str
    verify: Any
    countdowns: list = field(default_factory=list)
    src: str = ""             # "hook beat i" / "beat i" (for messages)
    sans: list = field(default_factory=list)   # SAN of the moves played in the beat


@dataclass
class Timeline:
    script: dict
    beats: list
    events: list
    overlays: list
    cards: list
    titles: list              # (t, text)
    sfx: list                 # (t, name)
    duration: float
    start_board: chess.Board
    flipped: bool
    end_card: tuple | None    # (t0, t1)
    warnings: list = field(default_factory=list)
    errors: list = field(default_factory=list)

    def board_at(self, t: float) -> chess.Board:
        b = self.start_board
        for e in self.events:
            if e.t0 <= t:
                b = e.after
        return b


def words(text: str) -> int:
    return len([w for w in re.split(r"\s+", text.strip()) if w])


def caption_min(text: str) -> float:
    return max(CAPTION_MIN, CAPTION_PER_WORD * words(text)) if text.strip() else 0.0


# ------------------------------------------------------------------ schema
def _check_beat(b, w, e):
    if not isinstance(b, dict):
        e.append(f"{w}: must be an object")
        return
    for k in b:
        if k not in BEAT_KEYS:
            e.append(f"{w}: unknown key {k!r}")
    for k in ("caption", "say", "tag", "title"):
        if k in b and not isinstance(b[k], str):
            e.append(f"{w}: {k} must be a string")
    hl = b.get("highlight", [])
    if not (isinstance(hl, list) and all(isinstance(x, str) for x in hl)):
        e.append(f"{w}: highlight must be a list of strings (words/phrases of the caption)")
    else:
        for h in hl:
            if h not in b.get("caption", ""):
                e.append(f"{w}: highlight {h!r} does not occur in the caption")
    for k in ("hold", "min_duration"):
        if k in b and not (isinstance(b[k], (int, float)) and 0 <= b[k] <= 30):
            e.append(f"{w}: {k} must be a number of seconds (0-30)")
    v = b.get("verify")
    if v is not None:
        for vv in (v if isinstance(v, list) else [v]):
            if not isinstance(vv, dict) or not set(vv) <= VERIFY_KEYS:
                e.append(f"{w}: verify must be an object (or list) with keys from {sorted(VERIFY_KEYS)}")
    acts = b.get("actions", [])
    if not isinstance(acts, list):
        e.append(f"{w}: actions must be a list")
        return
    for j, a in enumerate(acts):
        wa = f"{w} action {j}"
        if not isinstance(a, dict) or a.get("type") not in ACTION_KEYS:
            e.append(f"{wa}: type must be one of {sorted(ACTION_KEYS)}")
            continue
        t = a["type"]
        for k in a:
            if k not in ACTION_KEYS[t]:
                e.append(f"{wa} ({t}): unknown key {k!r}")
        if "at" in a and not (isinstance(a["at"], (int, float)) and 0 <= a["at"] <= 1.5):
            e.append(f"{wa}: at must be a fraction of the speech (0..1)")
        if t == "move" and not (a.get("uci") or a.get("san")):
            e.append(f"{wa}: move needs 'uci' or 'san'")
        bk = a.get("badge") if t == "move" else a.get("kind") if t == "badge" else None
        if bk is not None and bk not in BADGE_KINDS:
            e.append(f"{wa}: badge must be one of {BADGE_KINDS}")
        if t == "move" and "burst" in a and a["burst"] not in (True, False) + GLOW_COLORS:
            e.append(f"{wa}: burst must be true or a colour {GLOW_COLORS}")
        if t == "line":
            if a.get("color") not in COLORS:
                e.append(f"{wa}: line color must be one of {COLORS}")
            if "from" not in a or "to" not in a:
                e.append(f"{wa}: line needs from/to")
        if t in ("glow", "burst") and a.get("color", "target") not in GLOW_COLORS:
            e.append(f"{wa}: {t} color must be one of {GLOW_COLORS}")
        if t == "glow" and "square" not in a and "squares" not in a:
            e.append(f"{wa}: glow needs 'square' or 'squares'")
        if t == "arrow" and a.get("color", "red") not in ARROW_MAP:
            e.append(f"{wa}: arrow color must be one of {sorted(ARROW_MAP)}")
        if t == "highlight" and a.get("color", "yellow") not in HL_MAP:
            e.append(f"{wa}: highlight color must be one of {sorted(HL_MAP)}")
        if t == "burst" and "square" not in a:
            e.append(f"{wa}: burst needs 'square'")
        if t == "card" and not isinstance(a.get("text"), str):
            e.append(f"{wa}: card needs 'text'")
        if t == "ghost" and ("square" not in a or a.get("piece") not in tuple("KQRBNPkqrbnp")):
            e.append(f"{wa}: ghost needs 'square' and 'piece' (python-chess symbol: 'N' white knight, 'n' black)")
        if t == "badge" and ("square" not in a or "kind" not in a):
            e.append(f"{wa}: badge needs 'square' and 'kind'")
        if t == "clear" and a.get("what", "all") not in CLEAR_WHAT:
            e.append(f"{wa}: clear.what must be one of {'|'.join(CLEAR_WHAT)}")
        if t in ("set_position", "rewind") and "fen" not in a:
            e.append(f"{wa}: {t} needs 'fen'")
        if t == "set_position" and a.get("style", "cut") not in ("cut", "fade", "rewind"):
            e.append(f"{wa}: style must be cut|fade|rewind")
        if t == "sound" and a.get("name") not in SOUNDS:
            e.append(f"{wa}: sound name must be one of {SOUNDS}")
        if t == "countdown" and not (isinstance(a.get("seconds", 3), int) and 1 <= a.get("seconds", 3) <= 9):
            e.append(f"{wa}: countdown seconds must be an integer 1..9")


def check_schema(s: dict) -> list[str]:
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
        e.append("id must be lowercase letters/digits/-/_")
    if s.get("orientation", "white") not in ("white", "black"):
        e.append("orientation must be 'white' or 'black'")
    if not isinstance(s.get("beats"), list) or not s.get("beats"):
        e.append("beats must be a non-empty list")
        return e
    for i, b in enumerate(s["beats"]):
        _check_beat(b, f"beat {i}", e)
    h = s.get("hook")
    if h is not None:
        if not isinstance(h, dict) or "fen" not in h or not isinstance(h.get("beats"), list) or not h["beats"]:
            e.append("hook must be an object with 'fen' and a non-empty 'beats' list")
        else:
            for k in h:
                if k not in HOOK_KEYS:
                    e.append(f"hook: unknown key {k!r}")
            for i, b in enumerate(h["beats"]):
                _check_beat(b, f"hook beat {i}", e)
    ec = s.get("end_card", True)
    if not (isinstance(ec, bool) or (isinstance(ec, dict) and set(ec) <= {"duration"})):
        e.append("end_card must be true/false or {\"duration\": seconds}")
    return e


def all_beats(s: dict) -> list[tuple[str, dict]]:
    """(label, beat) for hook beats then main beats: the order of the video."""
    out = []
    if s.get("hook"):
        out += [(f"hook beat {i}", b) for i, b in enumerate(s["hook"]["beats"])]
    out += [(f"beat {i}", b) for i, b in enumerate(s["beats"])]
    return out


def header_title(s: dict) -> str:
    if s.get("header"):
        return s["header"]
    t = s.get("title", "")
    return t.split(":")[0].strip() if t else ""


def _sq(name, where, errs):
    try:
        return chess.parse_square(str(name))
    except Exception:
        errs.append(f"{where}: invalid square {name!r}")
        return None


def move_path(mv: chess.Move, board: chess.Board) -> list[tuple[float, float]]:
    """Waypoints (file, rank) the piece travels: straight for sliders, an L for knights (long leg first)."""
    f0, r0 = chess.square_file(mv.from_square), chess.square_rank(mv.from_square)
    f1, r1 = chess.square_file(mv.to_square), chess.square_rank(mv.to_square)
    p = board.piece_at(mv.from_square)
    if p and p.piece_type == chess.KNIGHT:
        if abs(r1 - r0) == 2:
            return [(f0, r0), (f0, r1), (f1, r1)]
        return [(f0, r0), (f1, r0), (f1, r1)]
    return [(f0, r0), (f1, r1)]


# ------------------------------------------------------------------ timeline
def build_timeline(s: dict, durations: list[float] | None = None, wavs: list | None = None,
                   strict: bool = True) -> Timeline:
    """durations/wavs: per beat of `all_beats(s)` (hook beats first)."""
    from .captions import fits
    errors = check_schema(s)
    if errors:
        raise ScriptError("\n".join(errors))
    errs: list[str] = []
    warnings: list[str] = []
    try:
        chess.Board(s["start_fen"])
    except Exception as ex:
        raise ScriptError(f"start_fen invalid: {ex}")
    hook = s.get("hook")
    try:
        board = chess.Board(hook["fen"]) if hook else chess.Board(s["start_fen"])
    except Exception as ex:
        raise ScriptError(f"hook fen invalid: {ex}")
    start_board = board.copy()
    flipped = s.get("orientation", "white") == "black"
    seq = all_beats(s)
    n_hook = len(hook["beats"]) if hook else 0

    beats_t, events, overlays, cards, sfx = [], [], [], [], []
    titles = [(0.0, (hook.get("title") if hook and hook.get("title") else header_title(s)))]
    uid = 0

    def add(kind, data, t_on, life=None):
        nonlocal uid
        uid += 1
        o = Overlay(kind, dict(data), t_on, uid=uid)
        if life is not None:
            o.t_off = t_on + life
            o.fade_out = 0.0
        overlays.append(o)
        return o

    def turn_off(pred, t_, fade=FADE_OUT):
        for o in overlays:
            if o.t_off == float("inf") and o.t_on <= t_ + 1e-6 and pred(o):
                o.t_off = t_
                o.fade_out = fade

    if hook and hook.get("last_move"):
        lm = chess.Move.from_uci(hook["last_move"])
        add("lastmove", {"squares": [lm.from_square, lm.to_square]}, 0.0)

    t = 0.0
    broken = False
    for i, (label, b) in enumerate(seq):
        is_hook = i < n_hook
        w = label
        say = b.get("say", "").strip()
        caption = b.get("caption", "")
        acts = [dict(a) for a in b.get("actions", [])]
        if i == n_hook and hook:
            # end of the hook: rewind to the real start ("En başından bakalım")
            acts.insert(0, {"type": "rewind", "fen": s["start_fen"], "at": 0.0})
            titles.append((t + LEAD + REWIND_DUR * 0.5, b.get("title") or header_title(s)))
        elif b.get("title"):
            titles.append((t + (LEAD_FIRST if i == 0 else LEAD), b["title"]))
        if caption and not fits(caption, b.get("tag", "")):
            errs.append(f"{w}: caption does not fit in 3 lines even at the minimum size: {caption!r}")
        if say:
            bad = say_problems(say)
            if bad:
                errs.append(f"{w}: 'say' contains raw notation/digits/symbols the voice would mangle: {bad}")
        sp = durations[i] if durations else (len(say) / CHARS_PER_SEC if say else 0.0)
        lead = LEAD_FIRST if i == 0 else LEAD
        speech_t0 = t + lead
        d_ref = sp if sp > 0 else EMPTY_HOLD
        end_needed = lead + (sp + TAIL if sp > 0 else EMPTY_HOLD)
        fen_start = board.fen()
        n_moves = sum(1 for a in acts if a["type"] == "move")
        spacing = max(MOVE_GAP, (d_ref * 0.85) / max(1, n_moves))
        cursor = lead
        next_move = lead
        floor_t = lead
        last_annot = None
        countdowns = []
        card_text = ""
        sans = []
        for j, a in enumerate(acts):
            wa = f"{w} action {j - (1 if (i == n_hook and hook) else 0)}"
            typ = a["type"]
            if typ == "arrow":
                typ = "line"
                a = {**a, "color": ARROW_MAP[a.get("color", "red")]}
            elif typ == "highlight":
                typ = "glow"
                a = {**a, "color": HL_MAP[a.get("color", "yellow")]}
            if "at" in a:
                cursor = max(lead + float(a["at"]) * d_ref, floor_t)
                next_move = cursor
            if typ == "move":
                st = max(cursor, next_move) if "at" not in a else cursor
                if last_annot is not None and not a.get("keep") and "at" not in a:
                    st = max(st, last_annot + MIN_VIS)
                ta = t + st
                if broken:
                    continue
                try:
                    mv = chess.Move.from_uci(a["uci"]) if a.get("uci") else board.parse_san(a["san"])
                except Exception as ex:
                    errs.append(f"{wa}: cannot parse move {a.get('uci') or a.get('san')!r} in {board.fen()}: {ex}")
                    broken = True
                    continue
                if a.get("force") and board.piece_at(mv.from_square) and \
                        board.piece_at(mv.from_square).color != board.turn:
                    board.push(chess.Move.null())
                if mv not in board.legal_moves:
                    if mv.promotion is None and chess.Move(mv.from_square, mv.to_square, chess.QUEEN) in board.legal_moves:
                        mv = chess.Move(mv.from_square, mv.to_square, chess.QUEEN)
                    else:
                        errs.append(f"{wa}: illegal move {a.get('uci') or a.get('san')!r} in {board.fen()} "
                                    f"({'white' if board.turn else 'black'} to move). Legal: "
                                    f"{', '.join(sorted(board.san(m) for m in board.legal_moves))[:300]}")
                        broken = True
                        continue
                before = board.copy()
                capture = board.is_capture(mv)
                piece = board.piece_at(mv.from_square)
                sans.append(board.san(mv))
                path = move_path(mv, board)
                board.push(mv)
                after = board.copy()
                land = ta + MOVE_DUR
                events.append(BoardEvent("move", ta, land, before, after, mv, capture,
                                         trail=a.get("trail", True), path=path))
                if not a.get("keep"):
                    turn_off(lambda o: o.kind in ("line", "glow", "ghost"), ta)
                    turn_off(lambda o: o.kind == "badge" and o.data.get("beat") != i, ta)
                turn_off(lambda o: o.kind == "badge" and o.data["square"] in (mv.from_square, mv.to_square), ta, 0.0)
                turn_off(lambda o: o.kind in ("lastmove", "check"), ta, 0.0)
                add("lastmove", {"squares": [mv.from_square, mv.to_square]}, land)
                if a.get("ghost", True):
                    add("ghostfade", {"square": mv.from_square, "piece": piece.symbol()}, ta + 0.05, GHOST_LIFE)
                if a.get("sound", True):
                    sfx.append((land, "capture" if capture else "move"))
                    sfx.append((ta, "swish"))
                if capture:
                    add("flash", {"square": mv.to_square}, land, RING_LIFE)
                    add("ring", {"square": mv.to_square}, land, RING_LIFE)
                    if a.get("sound", True):
                        sfx.append((land, "boom"))
                if after.is_check():
                    k = after.king(after.turn)
                    if k is not None:
                        add("check", {"squares": [k], "color": "check"}, land)
                if a.get("badge"):
                    bt = land + 0.02 + float(a.get("badge_delay", 0))
                    bsq = mv.to_square
                    if a["badge"] == "mate" and after.is_checkmate() and after.king(after.turn) is not None:
                        bsq = after.king(after.turn)          # "#" sits on the mated king (reference)
                    add("badge", {"square": bsq, "kind": a["badge"], "beat": i}, bt)
                    end_needed = max(end_needed, bt - t + MIN_VIS)
                if a.get("burst"):
                    col = a["burst"] if isinstance(a["burst"], str) else "target"
                    add("burst", {"square": mv.to_square, "color": col}, land, BURST_LIFE)
                    sfx.append((land, "shimmer"))
                if not a.get("keep"):
                    last_annot = None
                cursor = st + MOVE_DUR + 0.05
                floor_t = cursor
                next_move = st + spacing
                end_needed = max(end_needed, cursor + 0.45)
            elif typ == "line":
                f_ = _sq(a.get("from"), wa, errs)
                to = _sq(a.get("to"), wa, errs)
                if f_ is None or to is None:
                    continue
                if f_ == to:
                    errs.append(f"{wa}: line from == to")
                    continue
                add("line", {"from": f_, "to": to, "color": a["color"], "grow": a.get("grow", True),
                             "fen": board.fen(), "where": wa}, t + cursor)
                last_annot = cursor
                end_needed = max(end_needed, cursor + MIN_VIS)
            elif typ == "glow":
                names = a.get("squares") or [a.get("square")]
                sqs = [_sq(x, wa, errs) for x in names]
                if any(x is None for x in sqs):
                    continue
                add("glow", {"squares": sqs, "color": a.get("color", "target"), "fen": board.fen(), "where": wa},
                    t + cursor)
                last_annot = cursor
                end_needed = max(end_needed, cursor + MIN_VIS)
            elif typ == "burst":
                q = _sq(a.get("square"), wa, errs)
                if q is None:
                    continue
                add("burst", {"square": q, "color": a.get("color", "target")}, t + cursor, BURST_LIFE)
                if a.get("sound", True):
                    sfx.append((t + cursor, "shimmer"))
                end_needed = max(end_needed, cursor + MIN_VIS)
            elif typ == "ghost":
                q = _sq(a.get("square"), wa, errs)
                if q is None:
                    continue
                add("ghost", {"square": q, "piece": a["piece"]}, t + cursor)
                end_needed = max(end_needed, cursor + MIN_VIS)
            elif typ == "badge":
                q = _sq(a.get("square"), wa, errs)
                if q is None:
                    continue
                bt = cursor + float(a.get("badge_delay", 0))
                add("badge", {"square": q, "kind": a["kind"], "beat": i}, t + bt)
                end_needed = max(end_needed, bt + MIN_VIS)
            elif typ == "card":
                cards.append(Card(t + cursor, -1.0, a["text"], a.get("tag", ""), i))
                card_text = a["text"]
                sfx.append((t + cursor, "whoosh"))
                end_needed = max(end_needed, cursor + caption_min(a["text"]))
            elif typ == "clear":
                kinds = CLEAR_WHAT[a.get("what", "all")]
                if "at" not in a and last_annot is not None and kinds & {"line", "glow"}:
                    cursor = max(cursor, last_annot + MIN_VIS)
                turn_off(lambda o: o.kind in kinds, t + cursor)
                if kinds & {"line", "glow"}:
                    last_annot = None
            elif typ in ("set_position", "rewind"):
                try:
                    nb = chess.Board(a["fen"])
                except Exception as ex:
                    errs.append(f"{wa}: invalid fen: {ex}")
                    continue
                style = "rewind" if typ == "rewind" else a.get("style", "fade" if a.get("fade") else "cut")
                dur = REWIND_DUR if style == "rewind" else (SET_FADE if style == "fade" else 0.0)
                ta = t + cursor
                events.append(BoardEvent("set", ta, ta + dur, board.copy(), nb.copy(), style=style))
                turn_off(lambda o: o.kind in CLEAR_WHAT["all"], ta + dur * 0.5, dur * 0.5)
                if style == "rewind":
                    sfx.append((ta, "rewind"))
                board = nb
                broken = False
                if a.get("last_move"):
                    try:
                        lm = chess.Move.from_uci(a["last_move"])
                        add("lastmove", {"squares": [lm.from_square, lm.to_square]}, ta + dur)
                    except Exception:
                        errs.append(f"{wa}: last_move must be uci like 'e2e4'")
                if nb.is_check():
                    k = nb.king(nb.turn)
                    if k is not None:
                        add("check", {"squares": [k], "color": "check"}, ta + dur)
                cursor += dur + 0.05
                floor_t = cursor
                last_annot = None
                end_needed = max(end_needed, cursor + 0.4)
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
        dur = max(end_needed, float(b.get("min_duration", 0)), caption_min(caption), caption_min(card_text))
        for c in cards:
            if c.beat == i:
                c.t_off = t + dur
        beats_t.append(BeatT(i, caption, say, b.get("tag", ""), list(b.get("highlight", [])), bool(b.get("dim")),
                             t, t + dur, speech_t0, sp, wavs[i] if wavs else None, is_hook, fen_start, board.fen(),
                             b.get("verify"), countdowns, w, sans))
        t += dur
    ec = s.get("end_card", True)
    end_card = None
    if ec:
        d = ec.get("duration", END_CARD_DUR) if isinstance(ec, dict) else END_CARD_DUR
        end_card = (t, t + d)
        sfx += [(t + 1.15, "pop"), (t + 1.75, "bell")]
        t += d
    events.sort(key=lambda e: e.t0)
    tl = Timeline(s, beats_t, events, overlays, cards, titles, sorted(sfx), t + (0.0 if ec else 0.4),
                  start_board, flipped, end_card, warnings, errs)
    if errs and strict:
        raise ScriptError("\n".join(errs))
    return tl
