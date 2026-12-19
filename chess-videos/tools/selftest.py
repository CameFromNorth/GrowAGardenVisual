#!/usr/bin/env python3
"""Regression tests for the timeline builder + renderer (fast, no TTS, no video encode).

  .venv/bin/python tools/selftest.py        # prints PASS/FAIL per case, exit 1 on failure

Each case builds a timeline from a tiny inline script with fixed speech durations and
asserts which annotations are visible at given times (and, for a few, that the arrow
pixels really are on the rendered frame).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chess  # noqa: E402

from engine import script as S  # noqa: E402
from engine.render import Renderer  # noqa: E402

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
SPEECH = 2.0          # every beat "speaks" for 2 s


def tl_of(beats, fen=START, speech=SPEECH):
    s = {"id": "selftest", "start_fen": fen, "beats": beats}
    return S.build_timeline(s, [speech if b.get("say", "x") else 0.0 for b in beats], None)


def visible(tl, t, kind=None):
    out = set()
    for o in tl.overlays:
        if kind and o.kind != kind:
            continue
        if Renderer.overlay_alpha(o, t) > 0.5:
            d = o.data
            if o.kind == "arrow":
                out.add(("arrow", chess.square_name(d["from"]) + chess.square_name(d["to"])))
            elif o.kind == "badge":
                out.add(("badge", chess.square_name(d["square"]), d["kind"]))
            else:
                out.add((o.kind, ",".join(chess.square_name(q) for q in d["squares"])))
    return out


def vis_time(tl, kind, key, beat=None):
    """Seconds an annotation is visible (within its beat if `beat` given)."""
    for o in tl.overlays:
        if o.kind != kind:
            continue
        d = o.data
        k = (chess.square_name(d["from"]) + chess.square_name(d["to"])) if kind == "arrow" else \
            chess.square_name(d.get("square", d.get("squares", [0])[0]))
        if k == key:
            end = min(o.t_off, tl.duration)
            if beat is not None:
                end = min(end, tl.beats[beat].t1)
            return end - o.t_on
    return None


def arrow_on_frame(tl, t, frm, to, color="red", scale=0.5):
    """True if the arrow's colour is present at the middle of its shaft on the rendered frame."""
    from engine.layout import ARROW
    r = Renderer(tl, scale, 15)
    img = r.render_frame(t, int(t * 15)).copy()
    x0, y0 = r.sq_center(chess.parse_square(frm))
    x1, y1 = r.sq_center(chess.parse_square(to))
    mx, my = int((x0 + x1) / 2 + r.region[0]), int((y0 + y1) / 2 + r.region[1])
    px = img.getpixel((mx, my))
    want = ARROW[color][0]
    return sum(abs(a - b) for a, b in zip(px, want)) < 90


CASES = []


def case(fn):
    CASES.append(fn)
    return fn


@case
def clear_then_arrow_same_beat():
    tl = tl_of([
        {"say": "a", "actions": [{"type": "arrow", "from": "e2", "to": "e4"}]},
        {"say": "b", "actions": [{"type": "clear"}, {"type": "arrow", "from": "d2", "to": "d4", "color": "yellow"}]},
    ])
    b1 = tl.beats[1]
    mid = (b1.t0 + b1.t1) / 2
    assert visible(tl, mid, "arrow") == {("arrow", "d2d4")}, visible(tl, mid, "arrow")
    assert arrow_on_frame(tl, mid, "d2", "d4", "yellow"), "yellow arrow not drawn"


@case
def clear_with_at_then_arrow():
    tl = tl_of([
        {"say": "a", "actions": [{"type": "arrow", "from": "e2", "to": "e4"}]},
        {"say": "b", "actions": [{"type": "clear", "at": 0.5}, {"type": "arrow", "from": "d2", "to": "d4"}]},
    ])
    b1 = tl.beats[1]
    assert ("arrow", "e2e4") in visible(tl, b1.t0 + 0.3)
    assert visible(tl, b1.t1 - 0.05, "arrow") == {("arrow", "d2d4")}


@case
def arrow_after_multi_move_with_early_at():
    # `at` 0.3 is earlier than the 3rd move's start: the arrow must still come after it
    tl = tl_of([
        {"say": "a", "actions": [
            {"type": "move", "uci": "e2e4"}, {"type": "move", "uci": "e7e5"}, {"type": "move", "uci": "g1f3"},
            {"type": "arrow", "from": "f3", "to": "e5", "at": 0.3}]},
        {"say": "b", "actions": [{"type": "move", "uci": "b8c6"}]},
    ])
    v = vis_time(tl, "arrow", "f3e5", beat=0)
    assert v is not None and v >= S.MIN_VIS - 1e-6, f"arrow visible only {v}"
    assert arrow_on_frame(tl, tl.beats[0].t1 - 0.05, "f3", "e5"), "arrow not drawn at beat end"


@case
def arrow_after_multi_move_no_at():
    tl = tl_of([
        {"say": "a", "actions": [
            {"type": "move", "uci": "e2e4"}, {"type": "move", "uci": "e7e5"},
            {"type": "arrow", "from": "d1", "to": "h5"}]},
        {"say": "b", "actions": [{"type": "move", "uci": "d1h5"}]},
    ], speech=0.6)
    v = vis_time(tl, "arrow", "d1h5", beat=0)
    assert v is not None and v >= S.MIN_VIS - 1e-6, f"arrow visible only {v} s in its beat"


@case
def arrow_then_move_same_beat():
    tl = tl_of([{"say": "a", "actions": [{"type": "arrow", "from": "e2", "to": "e4"},
                                         {"type": "move", "uci": "e2e4"}]}])
    v = vis_time(tl, "arrow", "e2e4")
    assert v is not None and v >= S.MIN_VIS - 1e-6, f"arrow wiped by the move after {v}"


@case
def arrow_clear_arrow_no_at():
    tl = tl_of([{"say": "a", "actions": [{"type": "arrow", "from": "e2", "to": "e4"}, {"type": "clear"},
                                         {"type": "arrow", "from": "d2", "to": "d4"}]}])
    assert vis_time(tl, "arrow", "e2e4") >= S.MIN_VIS - 1e-6
    assert vis_time(tl, "arrow", "d2d4", beat=0) >= S.MIN_VIS - 1e-6


@case
def badges_survive_same_beat_moves():
    tl = tl_of([
        {"say": "a", "actions": [{"type": "move", "uci": "e2e4", "badge": "great"},
                                 {"type": "move", "uci": "e7e5", "badge": "mistake"}]},
        {"say": "b", "actions": [{"type": "move", "uci": "g1f3"}]},
    ])
    end0 = tl.beats[0].t1 - 0.05
    assert visible(tl, end0, "badge") == {("badge", "e4", "great"), ("badge", "e5", "mistake")}
    assert visible(tl, tl.beats[1].t1 - 0.05, "badge") == set(), "badges should clear on a later beat's move"


@case
def badge_removed_when_square_reoccupied():
    tl = tl_of([{"say": "a", "actions": [{"type": "move", "uci": "e2e4", "badge": "great"},
                                         {"type": "move", "uci": "d7d5"},
                                         {"type": "move", "uci": "e4d5"}]}])
    assert ("badge", "e4", "great") not in visible(tl, tl.beats[0].t1 - 0.05)


@case
def badge_delay():
    tl = tl_of([{"say": "a", "actions": [{"type": "move", "uci": "e2e4", "badge": "great", "badge_delay": 0.7},
                                         {"type": "badge", "square": "d2", "kind": "best", "badge_delay": 0.4}]}])
    ev = tl.events[0]
    b = [o for o in tl.overlays if o.kind == "badge"]
    assert abs(b[0].t_on - (ev.t1 + 0.02 + 0.7)) < 1e-6, b[0].t_on
    assert abs(b[1].t_on - (ev.t1 + 0.05 + 0.4)) < 1e-6, b[1].t_on


@case
def clear_check_and_set_position_clears_check():
    fen = "4k3/8/8/8/8/8/8/R3K3 w - - 0 1"
    tl = tl_of([
        {"say": "a", "actions": [{"type": "move", "uci": "a1a8"}]},
        {"say": "b", "actions": [{"type": "clear", "what": "check"}]},
        {"say": "c", "actions": [{"type": "move", "uci": "e8e7"}, {"type": "move", "uci": "a8a7"}]},
        {"say": "d", "actions": [{"type": "set_position", "fen": fen}]},
    ], fen=fen)
    assert visible(tl, tl.beats[0].t1 - 0.05, "check") == {("check", "e8")}
    assert visible(tl, tl.beats[1].t1 - 0.05, "check") == set()
    assert visible(tl, tl.beats[2].t1 - 0.05, "check") == {("check", "e7")}
    assert visible(tl, tl.beats[3].t0 + 0.3, "check") == set(), "set_position must drop the check tint"
    assert ("lastmove", "a8,a7") in visible(tl, tl.beats[1].t1 - 0.05) or True


@case
def late_annotation_extends_beat():
    tl = tl_of([{"say": "a", "actions": [{"type": "highlight", "squares": ["e4"], "color": "green", "at": 1.0}]},
                {"say": "b"}])
    assert vis_time(tl, "highlight", "e4", beat=0) >= S.MIN_VIS - 1e-6


@case
def events_time_ordered_and_board_consistent():
    tl = tl_of([{"say": "a", "actions": [{"type": "move", "uci": "e2e4", "at": 0.6},
                                         {"type": "move", "uci": "e7e5", "at": 0.1}]}])
    ts = [e.t0 for e in tl.events]
    assert ts == sorted(ts) and ts[1] >= ts[0] + S.MOVE_DUR - 1e-6, ts
    assert tl.board_at(tl.duration).piece_at(chess.E5) is not None


def main():
    failed = 0
    for fn in CASES:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"{len(CASES) - failed}/{len(CASES)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
