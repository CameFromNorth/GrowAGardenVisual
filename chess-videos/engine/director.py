"""Avatar direction: decides, for every video frame, which face the presenter makes.

Rules (all automatic; a beat's explicit non-neutral `expression` always wins for that beat):
  * badge "brilliant" (!!)                 -> surprised for ~0.9 s, then smirk
  * badge "great"/"best"/"good"            -> smirk
  * badge "mistake"/"blunder"/"inaccuracy" -> wince
  * badge "mate" or sound "success"        -> happy
  * countdown                              -> thinking (eyes up) for the whole countdown
  * a check against the narrator's side    -> worried   (narrator = the side at the bottom: `orientation`)
  A reaction starts when its trigger appears and lasts until the end of its beat (at least
  REACT_MIN seconds, so it may run into the next beat until something else takes over).
  * gaze: he glances DOWN at the board while a move is played (from just before it starts until
    ~0.45 s after it lands) and after a position jump, then looks back at the viewer.
Calm-motion constraints:
  * an expression is held at least HOLD seconds before the next change (later triggers wait);
  * every expression / gaze change goes through 2 in-between frames (cross-fade ~67 ms);
  * blinks every 3-5 s, never within 0.5 s of an expression or gaze change;
  * the mouth is rate-limited (see audio.mouth_levels_calm): <= ~6 shape changes per second.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import chess

HOLD = 0.7
REACT_MIN = 1.6
GAZE_BEFORE = 0.15
GAZE_AFTER = 0.45
GAZE_MERGE = 1.2          # glances closer than this are merged (no flicking up/down between moves)
GAZE_HOLD = 0.5           # a gaze direction is held at least this long
BLINK_GAP = (3.0, 5.0)
BLINK_FRAMES = 4
BLEND_FRAMES = 2

OPEN_EYED = {"neutral", "surprised", "worried", "smirk", "thinking"}


@dataclass
class Face:
    expr: str
    level: int
    state: str          # open | blink
    gaze: str           # center | down | up
    blend_from: tuple | None = None    # (expr, level, state, gaze) of the previous face
    blend: float = 1.0                 # 1.0 = fully the new face


def _reactions(tl):
    """List of (t_start, t_end, expr, explicit) wanted segments."""
    segs = []
    beats = tl.beats
    narrator = chess.BLACK if tl.flipped else chess.WHITE
    explicit = {}
    for b in beats:
        src = tl.script["beats"][b.index] if b.index < len(tl.script.get("beats", [])) else {}
        e = src.get("expression")
        if e and e != "neutral":
            explicit[b.index] = e
            segs.append((b.t0, b.t1, e, True))

    def beat_of(t):
        for b in beats:
            if b.t0 <= t < b.t1:
                return b
        return beats[-1]

    def react(t, expr, min_len=REACT_MIN):
        b = beat_of(t)
        if b.index in explicit:
            return
        segs.append((t, max(b.t1, t + min_len), expr, False))

    for o in tl.overlays:
        if o.kind == "badge":
            k = o.data["kind"]
            if k == "brilliant":
                react(o.t_on, "surprised", 0.9)
                b = beat_of(o.t_on)
                if b.index not in explicit:
                    segs.append((o.t_on + 0.9, max(b.t1, o.t_on + 0.9 + REACT_MIN), "smirk", False))
            elif k in ("great", "best", "good"):
                react(o.t_on, "smirk")
            elif k in ("mistake", "blunder", "inaccuracy"):
                react(o.t_on, "wince")
            elif k == "mate":
                react(o.t_on, "happy", 2.0)
        elif o.kind == "check":
            sq = o.data["squares"][0]
            pc = tl.board_at(o.t_on + 1e-3).piece_at(sq)
            if pc is not None and pc.color == narrator:
                react(o.t_on, "worried")
    for t, name in tl.sfx:
        if name == "success":
            react(t, "happy", 2.0)
    for b in beats:
        for (t0, n) in b.countdowns:
            if b.index not in explicit:
                segs.append((t0, t0 + n, "thinking", False))
    return segs


def _desired(tl, n, fps):
    segs = _reactions(tl)
    out = []
    for k in range(n):
        t = k / fps
        best = None
        for (a, b, e, ex) in segs:
            if a <= t < b:
                # explicit beats win; otherwise the most recent trigger wins
                key = (1 if ex else 0, a)
                if best is None or key > best[0]:
                    best = (key, e)
        out.append(best[1] if best else "neutral")
    return out


def _gaze_intervals(tl):
    iv = []
    for e in tl.events:
        if e.kind == "move":
            iv.append([e.t0 - GAZE_BEFORE, e.t1 + GAZE_AFTER])
        else:
            iv.append([e.t0, e.t0 + 0.6])
    iv.sort()
    merged = []
    for a, b in iv:
        if merged and a - merged[-1][1] < GAZE_MERGE:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def plan(tl, fps: int, n: int, mouth_levels: list[int], seed: int = 42) -> list[Face]:
    want = _desired(tl, n, fps)
    # 1) expression with minimum hold
    expr = []
    cur, last = want[0] if want else "neutral", -10 ** 9
    hold = int(round(HOLD * fps))
    for k in range(n):
        if want[k] != cur and k - last >= hold:
            cur, last = want[k], k
        expr.append(cur)
    # 2) gaze
    gaze_iv = _gaze_intervals(tl)
    gaze = []
    j = 0
    for k in range(n):
        t = k / fps
        down = any(a <= t < b for a, b in gaze_iv)
        e = expr[k]
        if e == "thinking":
            g = "up"
        elif down and e in OPEN_EYED:
            g = "down"
        else:
            g = "center"
        gaze.append(g)
    # gaze hold: no short flicks (an expression change may still force it, e.g. to "up")
    gh = int(round(GAZE_HOLD * fps))
    last_g = -10 ** 9
    for k in range(1, n):
        if gaze[k] != gaze[k - 1]:
            forced = expr[k] != expr[k - 1] and (gaze[k] == "up" or gaze[k - 1] == "up")
            if k - last_g < gh and not forced:
                gaze[k] = gaze[k - 1]
            else:
                last_g = k
    # 3) blinks away from changes
    changes = [k for k in range(1, n) if expr[k] != expr[k - 1] or gaze[k] != gaze[k - 1]]
    rng = random.Random(seed)
    blink = [False] * n
    k = int(fps * 1.5)
    margin = int(0.5 * fps)
    while k < n - BLINK_FRAMES:
        near = any(abs(c - k) <= margin or abs(c - (k + BLINK_FRAMES)) <= margin for c in changes)
        if not near and expr[k] in OPEN_EYED:
            for i in range(BLINK_FRAMES):
                blink[k + i] = True
            k += int(fps * rng.uniform(*BLINK_GAP))
        else:
            k += int(fps * 0.25)
    # 4) faces + blends
    faces = []
    prev_key = None
    since = 10 ** 9
    from_key = None
    for k in range(n):
        lvl = mouth_levels[k] if k < len(mouth_levels) else 0
        face_key = (expr[k], gaze[k])
        if prev_key is not None and face_key != prev_key:
            from_key = prev_key
            since = 0
        f = Face(expr[k], lvl, "blink" if blink[k] else "open", gaze[k])
        if since < BLEND_FRAMES and from_key is not None:
            f.blend_from = (from_key[0], lvl, "open", from_key[1])
            f.blend = (since + 1) / (BLEND_FRAMES + 1)
        since += 1
        prev_key = face_key
        faces.append(f)
    return faces
