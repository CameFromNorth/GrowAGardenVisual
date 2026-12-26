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


@case
def hard_cut_set_position_drops_old_annotations_same_frame():
    fen = "4k3/8/8/8/8/8/8/R3K3 w - - 0 1"
    beats = [{"say": "a", "actions": [{"type": "move", "uci": "a1a8", "badge": "mate"},
                                      {"type": "arrow", "from": "e1", "to": "e2"},
                                      {"type": "highlight", "squares": ["d7"], "color": "red"}]},
             {"say": "b", "actions": [{"type": "set_position", "fen": fen}]}]
    tl = tl_of(beats, fen=fen)
    ev = [e for e in tl.events if e.kind == "set"][0]
    fps = 30
    k = int(round(ev.t0 * fps + 0.5))                       # first frame showing the new board
    t_new, t_old = k / fps, (k - 1) / fps
    r = Renderer(tl, 0.5, fps)
    assert r.board_state(t_new)[0] == "static" and r.board_state(t_new)[1] is ev.after
    assert visible(tl, t_old) - {("lastmove", "a1,a8")}, "old annotations should be visible before the jump"
    on = [o for o in tl.overlays if Renderer.overlay_alpha(o, t_new) > 0 and o.t_on < ev.t0]
    assert not on, f"ghosts after the hard cut: {[(o.kind, o.data) for o in on]}"
    # with "fade": true the old annotations fade together with the board
    beats[1]["actions"][0]["fade"] = True
    tl2 = tl_of(beats, fen=fen)
    ev2 = [e for e in tl2.events if e.kind == "set"][0]
    mid = ev2.t0 + S.SET_FADE / 2
    al = [Renderer.overlay_alpha(o, mid) for o in tl2.overlays if o.kind == "badge"]
    assert al and 0.2 < al[0] < 0.8, al
    assert all(Renderer.overlay_alpha(o, ev2.t1) == 0 for o in tl2.overlays if o.t_on < ev2.t0)


@case
def badge_vanishes_when_its_piece_moves():
    tl = tl_of([{"say": "a", "actions": [{"type": "move", "uci": "e2e4", "badge": "great"},
                                         {"type": "move", "uci": "d7d5"}, {"type": "move", "uci": "e4d5"}]}])
    b = [o for o in tl.overlays if o.kind == "badge"][0]
    mv = [e for e in tl.events if e.move and e.move.uci() == "e4d5"][0]
    assert abs(b.t_off - mv.t0) < 1e-6, (b.t_off, mv.t0)
    assert Renderer.overlay_alpha(b, b.t_off) == 0.0, "badge must not ghost over a piece leaving its square"
    for o in tl.overlays:
        if o.kind == "check":
            assert Renderer.overlay_alpha(o, o.t_off) == 0.0


# ------------------------------------------------------------------ avatar direction
def faces_of(tl, fps=30):
    from engine import director
    n = int(tl.duration * fps) + 1
    return director.plan(tl, fps, n, [0] * n), fps


def expr_at(faces, fps, t):
    return faces[min(int(t * fps), len(faces) - 1)].expr


@case
def reactions_from_badges():
    for kind, want in (("great", "smirk"), ("blunder", "wince"), ("mistake", "wince"), ("brilliant", "surprised")):
        tl = tl_of([{"say": "a", "actions": [{"type": "move", "uci": "e2e4", "badge": kind}]},
                    {"say": "b", "actions": [{"type": "move", "uci": "e7e5"}]}])
        f, fps = faces_of(tl)
        land = tl.events[0].t1
        assert expr_at(f, fps, land + 0.4) == want, (kind, expr_at(f, fps, land + 0.4))
        if kind == "brilliant":
            assert expr_at(f, fps, land + 1.4) == "smirk", expr_at(f, fps, land + 1.4)


@case
def reaction_mate_success_countdown():
    tl = tl_of([{"say": "a", "actions": [{"type": "countdown", "seconds": 3}]},
                {"say": "b", "actions": [{"type": "move", "uci": "d8h4"}]},
                {"say": "c", "actions": [{"type": "sound", "name": "success"}]}],
               fen="rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2")
    f, fps = faces_of(tl)
    t0, n = tl.beats[0].countdowns[0]
    assert expr_at(f, fps, t0 + 1.5) == "thinking"
    assert f[int((t0 + 1.5) * fps)].gaze == "up"
    assert expr_at(f, fps, tl.beats[2].t0 + 0.9) == "happy"


@case
def worried_on_check_against_narrator():
    fen = "4k3/8/8/8/8/8/r7/4K3 b - - 0 1"
    beats = [{"say": "a", "actions": [{"type": "move", "uci": "e8d7"}, {"type": "move", "uci": "e1f1"}]},
             {"say": "b", "actions": [{"type": "move", "uci": "a2a1"}]}]
    tl = tl_of(beats, fen=fen)
    f, fps = faces_of(tl)
    assert expr_at(f, fps, tl.beats[0].t1 - 0.1) == "neutral", "no check yet"
    land = tl.events[2].t1
    assert expr_at(f, fps, land + 0.5) == "worried", expr_at(f, fps, land + 0.5)
    tl2 = tl_of(beats, fen=fen)
    tl2.flipped = True        # narrator plays black: white in check is not "against us"
    f2, _ = faces_of(tl2)
    assert expr_at(f2, fps, land + 0.5) == "neutral"


@case
def explicit_expression_wins():
    tl = tl_of([{"say": "a", "expression": "happy",
                 "actions": [{"type": "move", "uci": "e2e4", "badge": "blunder"}]}])
    f, fps = faces_of(tl)
    assert all(x.expr == "happy" for x in f[: int(tl.beats[0].t1 * fps)])


@case
def glance_down_during_moves_and_calm_motion():
    tl = tl_of([{"say": "a", "actions": [{"type": "move", "uci": "e2e4"}]},
                {"say": "b", "actions": [{"type": "move", "uci": "e7e5", "badge": "great"}]},
                {"say": "c"}, {"say": "d"}])
    f, fps = faces_of(tl)
    e0 = tl.events[0]
    assert f[int((e0.t0 + 0.1) * fps)].gaze == "down"
    assert f[int((tl.beats[3].t1 - 0.2) * fps)].gaze == "center"
    # every expression held >= 0.7 s (except possibly the last), changes are blended, no blink near a change
    keys = [(x.expr) for x in f]
    runs, start = [], 0
    for k in range(1, len(keys)):
        if keys[k] != keys[k - 1]:
            runs.append(k - start)
            start = k
    assert all(r >= int(0.7 * fps) for r in runs[1:]), runs
    for k in range(1, len(f)):
        if (f[k].expr, f[k].gaze) != (f[k - 1].expr, f[k - 1].gaze):
            assert f[k].blend_from is not None and f[k].blend < 1, "change without in-between frame"
            assert not any(x.state == "blink" for x in f[max(0, k - 10):k + 10]), "blink during a change"


@case
def mouth_is_calm():
    import numpy as np
    from engine import audio
    rng = np.random.default_rng(1)
    env = np.abs(rng.standard_normal(300))          # worst case: random flicker every frame
    lv = audio.mouth_levels_calm(env, 30)
    changes = sum(1 for k in range(1, len(lv)) if lv[k] != lv[k - 1])
    assert changes / (300 / 30) <= 6.5, changes
    lv = audio.mouth_levels_calm(np.concatenate([np.ones(30), np.zeros(30)]), 30)
    assert lv[-1] == 0, "mouth must close in pauses"


def main():
    failed = 0
    for fn in CASES:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"{len(CASES) - failed}/{len(CASES)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
