"""Shot script (JSON) -> Timeline: pure functions of time for camera, pieces, overlays, FX.

All chess logic goes through python-chess: every move cue is checked for legality in
the position reached at that moment of the timeline.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import chess

from . import ease as E

# ---------------------------------------------------------------- palette (sRGB 0..1)
COLORS = {
    "red": (0.86, 0.10, 0.14),
    "teal": (0.09, 0.68, 0.65),
    "green": (0.30, 0.86, 0.26),
    "blue": (0.30, 0.36, 0.92),
    "yellow": (0.98, 0.80, 0.18),
    "pink": (0.98, 0.84, 0.85),
    "white": (1.0, 1.0, 1.0),
    "orange": (0.98, 0.50, 0.12),
    "black": (0.0, 0.0, 0.0),
}


def color(c):
    if isinstance(c, (list, tuple)):
        return tuple(float(x) for x in c)
    return COLORS[c]


# ---------------------------------------------------------------- data classes
@dataclass
class Motion:
    t0: float
    t1: float
    p0: tuple
    p1: tuple
    style: str = "slide"
    ease: str = "inOutCubic"
    spin: float = 0.0          # in-plane wobble (deg) for hop


@dataclass
class Knock:
    t: float
    vx: float
    vy: float
    spin: float
    flip: float
    grow: float
    life: float = 1.1


@dataclass
class PieceTrack:
    pid: int
    name: str                  # e.g. 'wN'
    p: tuple                   # initial position (board units, centre)
    motions: list = field(default_factory=list)
    knock: Knock | None = None
    born: float = -1e9
    died: float = 1e9          # fade-out (goto removal)
    renames: list = field(default_factory=list)   # (t, name)

    def name_at(self, t):
        n = self.name
        for tt, nn in self.renames:
            if t >= tt:
                n = nn
        return n


@dataclass
class Overlay:
    kind: str                  # glow / badge / label / arrow / mark / sweep
    t_on: float
    t_off: float = 1e9
    sq: str | None = None
    data: dict = field(default_factory=dict)


@dataclass
class Shot:
    t0: float
    t1: float
    keys: list                 # list of dict(t abs, cx, cy, span, rot, ease)
    drift_rot: float = 0.0
    drift_zoom: float = 0.0
    follow: int | None = None  # piece id
    follow_w: float = 1.0
    dim: float = 0.0
    name: str = ""
    keys_v: list | None = None  # optional vertical-only camera (shot "cam_v")
    follow_w_v: float | None = None


@dataclass
class Timeline:
    fps: int
    duration: float
    flip: bool
    pieces: list
    overlays: list
    shots: list
    flashes: list              # (t, rgb, strength, tau, attack)
    kicks: list                # (t, strength)
    isolates: list             # (t0, t1, keep_pids:set|None, fade)
    sfx: list                  # (t, kind, params)
    dims: list                 # (t, value, fade)
    boards: list               # (t, fen) positions after each move (for QA)
    meta: dict
    seed: int = 7
    beat: float = 0.6

    # ---- coordinates
    def sq_xy(self, sq: str):
        s = chess.parse_square(sq)
        f, r = chess.square_file(s), chess.square_rank(s)
        if self.flip:
            return (7 - f + 0.5, r + 0.5)
        return (f + 0.5, 7 - r + 0.5)


def sq_xy(sq, flip=False):
    s = chess.parse_square(sq)
    f, r = chess.square_file(s), chess.square_rank(s)
    if flip:
        return (7 - f + 0.5, r + 0.5)
    return (f + 0.5, 7 - r + 0.5)


# ---------------------------------------------------------------- camera presets
WIDE_SPAN = 9.4
DIAMOND_SPAN = 12.2


def _resolve_at(at, flip, tl_ctx):
    """'g8' | 'board' | [x,y] | ['g8','h8'] -> (cx, cy, fit_span|None)."""
    if at is None or at == "board":
        return 4.0, 4.0, None
    if isinstance(at, str):
        x, y = sq_xy(at, flip)
        return x, y, None
    if isinstance(at, (list, tuple)) and len(at) == 2 and all(isinstance(v, (int, float)) for v in at):
        return float(at[0]), float(at[1]), None
    pts = [sq_xy(s, flip) for s in at]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    fit = max(max(xs) - min(xs), max(ys) - min(ys)) + 2.2
    return cx, cy, fit


def _pair(v, default):
    if v is None:
        return (default, default)
    if isinstance(v, (list, tuple)):
        return (float(v[0]), float(v[1]))
    return (float(v), float(v))


def expand_camera(cam: dict, flip: bool):
    """Camera spec -> list of keys with fractional t (0..1)."""
    if "keys" in cam:
        keys = []
        for k in cam["keys"]:
            cx, cy, fit = _resolve_at(k.get("at", "board"), flip, None)
            if "offset" in k:
                cx += k["offset"][0]
                cy += k["offset"][1]
            kk = dict(t=float(k.get("t", 0)), cx=cx, cy=cy,
                      span=float(k.get("span", fit or WIDE_SPAN)),
                      span_v=k.get("span_v"),
                      rot=float(k.get("rot", 0)), rot_v=k.get("rot_v"), ease=k.get("ease", "inOutCubic"))
            at = k.get("at", "board")
            if "span" not in k and (isinstance(at, list) and at and isinstance(at[0], str) or isinstance(at, str)):
                sqs = at if isinstance(at, list) else ([at] if at != "board" else ["a1", "h8"])
                kk["fit_pts"] = [sq_xy(q, flip) for q in sqs]
                kk["pad"] = float(k.get("pad", 0.7))
            keys.append(kk)
        return keys
    p = cam.get("preset", "static")
    at = cam.get("at", "board")
    cx, cy, fit = _resolve_at(at, flip, None)
    if "offset" in cam:
        cx += cam["offset"][0]
        cy += cam["offset"][1]
    ez = cam.get("ease")
    if p == "wide":
        s0, s1 = _pair(cam.get("span"), WIDE_SPAN)
        r0, r1 = _pair(cam.get("rot"), -12)
        cx, cy = 4.0, 4.0
        ez = ez or "inOutSine"
    elif p == "diamond":
        s0, s1 = _pair(cam.get("span"), DIAMOND_SPAN)
        r0, r1 = _pair(cam.get("rot"), [40, 48])
        ez = ez or "inOutSine"
    elif p in ("push_in", "pull_out", "impact"):
        dflt = {"push_in": [7.5, 3.2], "pull_out": [3.0, 8.5], "impact": [4.2, 2.4]}[p]
        s0, s1 = _pair(cam.get("span", dflt), 0)
        r0, r1 = _pair(cam.get("rot"), -15)
        ez = ez or {"push_in": "inOutCubic", "pull_out": "outExpo", "impact": "outExpo"}[p]
    elif p == "orbit":
        s0, s1 = _pair(cam.get("span"), fit or 4.5)
        r0, r1 = _pair(cam.get("rot"), [-30, 10])
        ez = ez or "inOutSine"
    else:  # static
        s0, s1 = _pair(cam.get("span"), fit or 5.0)
        r0, r1 = _pair(cam.get("rot"), -15)
        ez = ez or "inOutSine"
    k0 = dict(t=0.0, cx=cx, cy=cy, span=s0, rot=r0, ease=ez, span_v=None)
    k1 = dict(t=1.0, cx=cx, cy=cy, span=s1, rot=r1, ease=ez, span_v=None)
    if "from_at" in cam:
        fx, fy, _ = _resolve_at(cam["from_at"], flip, None)
        k0["cx"], k0["cy"] = fx, fy
    sv = cam.get("span_v")
    if sv is not None:
        k0["span_v"], k1["span_v"] = _pair(sv, 0)
    return [k0, k1]


# ---------------------------------------------------------------- compile
class ScriptError(Exception):
    pass


def load(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def script_sync_points(sc: dict):
    """Beat positions (script beats from the start) of every cue marked "sync": [(beat, kind, desc)].
    For a move the synced instant is its landing (at + dur)."""
    out = []
    tb = 0.0
    for si, shot in enumerate(sc["shots"]):
        for cue in shot.get("cues", []):
            if "sync" in cue:
                b = tb + float(cue.get("at", 0))
                if cue["do"] == "move":
                    b += float(cue.get("dur", 0.75))
                out.append((b, cue["sync"], f"shot {si} {cue['do']} {cue.get('uci', cue.get('sq', ''))}"))
        tb += float(shot.get("dur", 0))
    return out


def script_beats(sc: dict) -> float:
    return sum(float(s.get("dur", 0)) for s in sc["shots"])


def compile_script(sc: dict, fps: int = 30, beat_time=None, t_end=None) -> Timeline:
    """beat_time: optional callable script-beat -> seconds (music sync: maps the script's beat grid
    onto a real track's detected beats). Default: constant bpm."""
    flip = sc.get("orientation", "white") == "black"
    bpm = sc.get("bpm")
    beat = 60.0 / bpm if bpm else 1.0
    unit = beat                         # cue and shot times are in beats when bpm given
    board = chess.Board(sc["fen"])
    rng = random.Random(sc.get("seed", 7))

    pieces: list[PieceTrack] = []
    at_sq: dict[int, int] = {}          # square -> pid
    for s, pc in board.piece_map().items():
        pid = len(pieces)
        name = ("w" if pc.color else "b") + pc.symbol().upper()
        pieces.append(PieceTrack(pid, name, sq_xy(chess.square_name(s), flip)))
        at_sq[s] = pid

    overlays: list[Overlay] = []
    shots: list[Shot] = []
    flashes, kicks, isolates, sfx, dims, boards = [], [], [], [], [], []
    boards.append((0.0, board.fen()))

    def xy(sq):
        return sq_xy(sq, flip)

    def end_overlays(t, kinds=None, sq=None):
        for o in overlays:
            if o.t_off > t and o.t_on <= t:
                if kinds and o.kind not in kinds:
                    continue
                if sq and o.sq not in (sq if isinstance(sq, list) else [sq]):
                    continue
                o.t_off = t

    def B(b):
        if beat_time is not None and bpm:
            return float(beat_time(b))
        return b * unit

    def D(bp, d):
        return B(bp + d) - B(bp)

    sync_events = []
    last_victim = None
    t = 0.0
    tb = 0.0
    events = []   # (abs time, order, shot_idx, cue)
    for si, shot in enumerate(sc["shots"]):
        if "dur" in shot:
            t0, t1 = B(tb), B(tb + shot["dur"])
        else:
            t0, t1 = t, t + shot["sec"]
        dur = t1 - t0
        keys = expand_camera(shot.get("cam", {"preset": "wide"}), flip)
        for k in keys:
            k["t"] = t0 + k["t"] * dur
        dr = shot.get("cam", {}).get("drift", {})
        sh = Shot(t0, t1, keys, drift_rot=float(dr.get("rot", 1.5)), drift_zoom=float(dr.get("zoom", 0.012)),
                  dim=float(shot.get("dim", 0.0)), name=shot.get("name", f"shot{si}"))
        fol = shot.get("cam", {}).get("follow")
        if fol:
            sh.follow = fol            # resolved to pid when the shot starts
            sh.follow_w = float(shot.get("cam", {}).get("follow_w", 1.0))
        if "cam_v" in shot:
            kv = expand_camera(shot["cam_v"], flip)
            for k in kv:
                k["t"] = t0 + k["t"] * dur
            sh.keys_v = kv
            if "follow_w" in shot["cam_v"]:
                sh.follow_w_v = float(shot["cam_v"]["follow_w"])
        shots.append(sh)
        dims.append((t0, sh.dim, D(tb, float(shot.get("dim_fade", 0.25))) if bpm else float(shot.get("dim_fade", 0.25))))
        tr = shot.get("transition", "cut")
        if tr in ("flash", "white"):
            flashes.append((t0, COLORS["white"], float(shot.get("flash", 0.9)), float(shot.get("flash_tau", 0.16)), 0.0))
            sfx.append((t0, "flash", {}))
        elif tr in ("red", "red_flash"):
            flashes.append((t0, COLORS["red"], float(shot.get("flash", 0.85)), 0.20, 0.0))
            sfx.append((t0, "flash", {"red": True}))
        elif tr == "fade_in":
            flashes.append((t0, (0, 0, 0), 1.0, 0.25, 0.0))
        for ci, cue in enumerate(shot.get("cues", [])):
            if "at" in cue:
                bp = tb + float(cue["at"])
                te_ = B(bp) if bpm else t0 + float(cue["at"])
            else:
                bp = None
                te_ = t0 + cue.get("at_s", 0)
            events.append((te_, si, ci, cue, bp if bp is not None else (te_ / unit)))
        t = t1
        tb += float(shot.get("dur", 0))
    # music sync: the first song beat may come after video t=0 -> the first shot starts at 0 anyway;
    # t_end (e.g. the end of an edit-template audio) stretches the last shot to that exact length
    if shots and shots[0].t0 > 0:
        shots[0].t0 = 0.0
        for kk in (shots[0].keys, shots[0].keys_v or []):
            if kk:
                kk[0]["t"] = 0.0
    if t_end is not None and shots:
        shots[-1].t1 = float(t_end)
        t = float(t_end)
    duration = t
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    if not bpm:
        D = lambda bp, d: d  # noqa: E731  (seconds scripts)

    # resolve shot follow squares when each shot starts (needs board state) -> do in order
    shot_starts = sorted(range(len(shots)), key=lambda i: shots[i].t0)
    ev_i = 0
    pending_follow = {i: shots[i].follow for i in shot_starts if shots[i].follow}

    def apply_follow_until(tt):
        for i in list(pending_follow):
            if shots[i].t0 <= tt:
                sq = pending_follow.pop(i)
                if sq == "captured":
                    if last_victim is None:
                        raise ScriptError(f"shot {i}: follow 'captured' but nothing was captured yet")
                    shots[i].follow = last_victim
                    continue
                s = chess.parse_square(sq)
                if s not in at_sq:
                    raise ScriptError(f"shot {i}: follow square {sq} is empty at t={shots[i].t0:.2f}")
                shots[i].follow = at_sq[s]

    for (te, si, ci, cue, bpos) in events:
        apply_follow_until(te + 1e-6)
        do = cue["do"]
        where = f"shot {si} cue {ci} ({do} @ {te:.2f}s)"
        if "sync" in cue:
            t_ev = te + (D(bpos, float(cue.get("dur", 0.75))) if do == "move" else 0.0)
            sync_events.append((t_ev, cue["sync"], f"{do} {cue.get('uci', cue.get('sq', ''))}".strip()))
        if do == "move":
            mv = chess.Move.from_uci(cue["uci"])
            if mv not in board.legal_moves:
                raise ScriptError(f"{where}: illegal move {cue['uci']} in {board.fen()}")
            san = board.san(mv)
            if "san" in cue and cue["san"].rstrip("!?") != san:
                raise ScriptError(f"{where}: san mismatch {cue['san']} vs {san}")
            md = D(bpos, float(cue.get("dur", 0.75)))
            pid = at_sq[mv.from_square]
            pc = board.piece_at(mv.from_square)
            style = cue.get("style", "auto")
            if style == "auto":
                style = "hop" if pc.piece_type == chess.KNIGHT else "slide"
            p0, p1 = xy(chess.square_name(mv.from_square)), xy(chess.square_name(mv.to_square))
            tland = te + md
            victim = None
            if board.is_capture(mv):
                vs = mv.to_square
                if board.is_en_passant(mv):
                    vs = chess.square(chess.square_file(mv.to_square), chess.square_rank(mv.from_square))
                victim = at_sq.pop(vs)
                last_victim = victim
            spin = float(cue.get("spin", 22 if style == "hop" else 0)) * (1 if rng.random() < .5 else -1)
            pieces[pid].motions.append(Motion(te, tland, p0, p1, style, cue.get("ease", "inOutCubic"), spin))
            del at_sq[mv.from_square]
            at_sq[mv.to_square] = pid
            if board.is_castling(mv):
                rf, rt = (chess.H1, chess.F1) if mv.to_square == chess.G1 else (chess.A1, chess.D1) if mv.to_square == chess.C1 else \
                    (chess.H8, chess.F8) if mv.to_square == chess.G8 else (chess.A8, chess.D8)
                rp = at_sq.pop(rf)
                pieces[rp].motions.append(Motion(te + md * 0.15, tland, xy(chess.square_name(rf)), xy(chess.square_name(rt)), "slide"))
                at_sq[rt] = rp
            if mv.promotion:
                pieces[pid].renames.append((tland, ("w" if pc.color else "b") + chess.piece_symbol(mv.promotion).upper()))
            if victim is not None:
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                n = math.hypot(dx, dy) or 1
                kn = cue.get("knock", {})
                ang = math.atan2(dy, dx) + math.radians(rng.uniform(-35, 35) + float(kn.get("turn", 0)))
                spd = float(kn.get("speed", 7.0))
                pieces[victim].knock = Knock(tland, spd * math.cos(ang), spd * math.sin(ang),
                                             spin=float(kn.get("spin", rng.choice([-1, 1]) * rng.uniform(380, 620))),
                                             flip=float(kn.get("flip", rng.uniform(1.2, 2.2))),
                                             grow=float(kn.get("grow", 1.6)), life=float(kn.get("life", 1.1)))
            board.push(mv)
            boards.append((tland, board.fen()))
            kind = "capture" if victim is not None else "move"
            sfx.append((tland, kind, {"check": board.is_check(), "mate": board.is_checkmate()}))
            if cue.get("whoosh", True):
                sfx.append((te, "swish", {"dur": md}))
            if cue.get("kick") or victim is not None and cue.get("kick", True):
                kicks.append((tland, float(cue.get("kick", 1.0)) if not isinstance(cue.get("kick"), bool) else 1.0))
        elif do == "goto":
            nb = chess.Board(cue["fen"])
            md = D(bpos, float(cue.get("dur", 1.0)))
            # match pieces of same name by nearest distance
            new_map = {s: ("w" if p.color else "b") + p.symbol().upper() for s, p in nb.piece_map().items()}
            free = dict(at_sq)
            new_at = {}
            for s, nm in sorted(new_map.items()):
                best, bd = None, 1e9
                for fs, pid in free.items():
                    if pieces[pid].name_at(te) == nm:
                        d = chess.square_distance(fs, s)
                        if d < bd:
                            best, bd = fs, d
                if best is not None:
                    pid = free.pop(best)
                    if best != s:
                        pieces[pid].motions.append(Motion(te, te + md, xy(chess.square_name(best)), xy(chess.square_name(s)),
                                                          cue.get("style", "slide"), cue.get("ease", "inOutCubic")))
                    new_at[s] = pid
                else:
                    pid = len(pieces)
                    pieces.append(PieceTrack(pid, nm, xy(chess.square_name(s)), born=te + md * 0.3))
                    new_at[s] = pid
            for fs, pid in free.items():
                pieces[pid].died = te
            at_sq = new_at
            board = nb
            boards.append((te + md, board.fen()))
            sfx.append((te, "rewind", {"dur": md}))
        elif do in ("glow", "badge", "label", "arrow", "mark", "sweep", "curve"):
            dur_ = cue.get("for")
            t_off = te + D(bpos, dur_) if dur_ is not None else 1e9
            sqs = cue.get("sq")
            if isinstance(sqs, list) and do in ("glow", "mark"):
                lst = sqs
            else:
                lst = [sqs]
            for i_s, s in enumerate(lst):
                data = {k: v for k, v in cue.items() if k not in ("do", "at", "for", "sq")}
                if do in ("arrow", "curve"):
                    data["p0"] = xy(cue["from"])
                    data["p1"] = xy(cue["to"])
                    if "via" in cue:
                        data["pv"] = xy(cue["via"])
                stg = D(bpos, float(cue.get("stagger", 0.0)) * i_s)
                overlays.append(Overlay(do, te + stg, t_off, s, data))
            if do == "badge":
                sfx.append((te, "badge", {"kind": cue.get("kind")}))
            if do in ("arrow", "curve"):
                sfx.append((te, "arrow", {}))
            if do == "label":
                sfx.append((te, "badge", {"kind": "label"}))
        elif do == "clear":
            what = cue.get("what", "all")
            kinds = None if what == "all" else (what if isinstance(what, list) else [what])
            if kinds:
                kinds = [k[:-1] if k.endswith("s") else k for k in kinds]
            end_overlays(te, kinds, cue.get("sq"))
        elif do == "shatter":
            # shatter the arrow(s) currently drawn (optionally only those ending at 'to')
            for o in overlays:
                if o.kind == "arrow" and o.t_on <= te < o.t_off:
                    if "to" in cue and o.data.get("to") != cue["to"]:
                        continue
                    o.t_off = te + 0.8
                    o.data["shatter_t"] = te
            sfx.append((te, "shatter", {}))
        elif do == "flash":
            col = color(cue.get("color", "white"))
            flashes.append((te, col, float(cue.get("strength", 0.85)), float(cue.get("tau", 0.16)),
                            -D(bpos, -float(cue.get("attack", 0.0)))))
            sfx.append((te, "flash", {"red": cue.get("color") == "red"}))
        elif do == "kick":
            kicks.append((te, float(cue.get("strength", 1.0))))
        elif do == "isolate":
            keep = set()
            for s in cue.get("keep", []):
                if s == "captured":
                    if last_victim is not None:
                        keep.add(last_victim)
                    continue
                sp = chess.parse_square(s)
                if sp in at_sq:
                    keep.add(at_sq[sp])
            isolates.append([te, te + (D(bpos, float(cue["for"])) if "for" in cue else 1e6), keep,
                             D(bpos, float(cue.get("fade", 0.3))),
                             float(cue.get("level", 1.0))])
        elif do == "unisolate":
            for iso in isolates:
                if iso[0] <= te < iso[1]:
                    iso[1] = te
        elif do == "dim":
            dims.append((te, float(cue["value"]), D(bpos, float(cue.get("fade", 0.4)))))
        elif do == "sfx":
            sfx.append((te, cue["name"], {k: v for k, v in cue.items() if k not in ("do", "at", "name")}))
        elif do == "riser":
            sfx.append((te, "riser", {"dur": D(bpos, float(cue.get("dur", 4)))}))
        else:
            raise ScriptError(f"{where}: unknown cue {do!r}")
    apply_follow_until(duration)

    # follow shots whose follow wasn't resolved (int already) fine
    for sh in shots:
        if isinstance(sh.follow, str):
            raise ScriptError(f"follow {sh.follow} unresolved")

    tl = Timeline(fps=fps, duration=duration, flip=flip, pieces=pieces, overlays=overlays, shots=shots,
                  flashes=flashes, kicks=kicks, isolates=isolates, sfx=sfx, dims=sorted(dims, key=lambda d: d[0]),
                  boards=boards, meta={k: sc.get(k) for k in ("id", "title")}, seed=sc.get("seed", 7), beat=beat)
    tl.final_board = board
    tl.sync_events = sorted(sync_events)
    return tl


# ---------------------------------------------------------------- evaluation at time t
def piece_state(pc: PieceTrack, t: float):
    """-> dict(x, y, lift, rot, flip, alpha, name) or None if gone."""
    if t < pc.born - 0.25:
        return None
    x, y = pc.p
    lift, rot, flip_ = 0.0, 0.0, 1.0
    alpha = 1.0
    if t < pc.born:
        alpha = (t - (pc.born - 0.25)) / 0.25
    for m in pc.motions:
        if t < m.t0:
            break
        if t >= m.t1:
            x, y = m.p1
            continue
        u = (t - m.t0) / (m.t1 - m.t0)
        e = E.get(m.ease)(u)
        x = m.p0[0] + (m.p1[0] - m.p0[0]) * e
        y = m.p0[1] + (m.p1[1] - m.p0[1]) * e
        dist = math.hypot(m.p1[0] - m.p0[0], m.p1[1] - m.p0[1])
        if m.style == "hop":
            lift = math.sin(math.pi * u) * (0.55 + 0.06 * dist)
            rot = m.spin * math.sin(math.pi * u)
            flip_ = math.cos(2 * math.pi * E.inOutSine(u))
        elif m.style == "slide":
            lift = math.sin(math.pi * u) * min(0.35, 0.05 * dist + 0.12)
            rot = 0.0
        elif m.style == "fly":       # dramatic: big lift + banking wobble, always readable (no card flip)
            lift = math.sin(math.pi * u) * (0.6 + 0.05 * dist)
            rot = m.spin * math.sin(2 * math.pi * u) * 0.8
        break
    if pc.knock and t >= pc.knock.t:
        k = pc.knock
        tau = t - k.t
        if tau > k.life:
            return None
        # decelerating launch (drag), grows toward camera, spins and flips
        dd = (1 - math.exp(-tau * 2.2)) / 2.2
        x += k.vx * dd
        y += k.vy * dd
        lift = 0.2 + k.grow * tau
        rot = k.spin * dd
        flip_ = math.cos(2 * math.pi * k.flip * dd)
        alpha = max(0.0, 1 - max(0.0, tau - k.life * 0.45) / (k.life * 0.55))
    if t >= pc.died:
        a2 = 1 - (t - pc.died) / 0.25
        if a2 <= 0:
            return None
        alpha *= a2
    return dict(x=x, y=y, lift=lift, rot=rot, flip=flip_, alpha=max(0.0, min(1.0, alpha)), name=pc.name_at(t),
                moving=lift > 0.01 or (pc.knock is not None and t >= pc.knock.t))


def _lerp(a, b, u):
    return a + (b - a) * u


def _krot(k, vertical):
    return float(k["rot_v"]) if vertical and k.get("rot_v") is not None else k["rot"]


def _fit_span(k, aspect, vertical=False):
    """Span (squares across the width) so every fit square (+ badge margin) is in frame
    at this key's rotation, for this frame aspect (H/W)."""
    r = math.radians(_krot(k, vertical))
    c, s_ = math.cos(r), math.sin(r)
    xs, ys = [], []
    m = 0.5 + 0.18                     # half square + room for corner badges
    for (x, y) in k["fit_pts"]:
        for ox in (-m, m):
            for oy in (-m, m):
                X, Y = x + ox - k["cx"], y + oy - k["cy"]
                xs.append(c * X - s_ * Y)
                ys.append(s_ * X + c * Y)
    ex = 2 * max(abs(min(xs)), abs(max(xs))) + 2 * k["pad"]
    ey = 2 * max(abs(min(ys)), abs(max(ys))) + 2 * k["pad"]
    return max(ex, ey / aspect)


def _key_span(k, aspect, vertical):
    if k.get("fit_pts"):
        return _fit_span(k, aspect, vertical)
    if vertical:
        return k["span_v"] if k.get("span_v") else k["span"] * VERTICAL_SPAN_SCALE(k["span"])
    return k["span"]


def camera_state(tl: Timeline, t: float, aspect: float, piece_cache=None):
    """-> (cx, cy, span, rot_deg, shot) span = squares across the frame width."""
    sh = tl.shots[-1]
    for s in tl.shots:
        if s.t0 <= t < s.t1:
            sh = s
            break
    vertical = aspect > 1.2
    keys = sh.keys_v if (vertical and sh.keys_v) else sh.keys
    if t >= keys[-1]["t"] or len(keys) == 1:
        k = keys[-1] if t >= keys[-1]["t"] else keys[0]
        cx, cy, rot = k["cx"], k["cy"], _krot(k, vertical)
        span = _key_span(k, aspect, vertical)
    else:
        a, b = keys[0], keys[1]
        for a, b in zip(keys, keys[1:]):
            if a["t"] <= t < b["t"]:
                break
        if t < a["t"]:
            a = b = keys[0]
        u = E.get(b.get("ease"))((t - a["t"]) / max(1e-6, b["t"] - a["t"]))
        cx, cy = _lerp(a["cx"], b["cx"], u), _lerp(a["cy"], b["cy"], u)
        # zoom interpolates in log space (perceptually even)
        span = math.exp(_lerp(math.log(_key_span(a, aspect, vertical)), math.log(_key_span(b, aspect, vertical)), u))
        rot = _lerp(_krot(a, vertical), _krot(b, vertical), u)
    # continuous drift (keeps every hold alive, like the reference)
    tau = t - sh.t0
    rot += sh.drift_rot * tau
    span *= (1 - sh.drift_zoom * tau)
    if sh.follow is None:
        if len(keys) > 1 and t < keys[-1]["t"]:
            pts = (a.get("fit_pts") or []) + (b.get("fit_pts") or [])
        else:
            pts = list(k.get("fit_pts") or [])
        if pts:
            cx, cy = _toward_board(cx, cy, span, rot, aspect, pts)
    if sh.follow is not None:
        ps = piece_state(tl.pieces[sh.follow], t)
        if ps:
            fw = sh.follow_w_v if (vertical and sh.follow_w_v is not None) else sh.follow_w
            cx = _lerp(cx, ps["x"], fw)
            cy = _lerp(cy, ps["y"], fw)
    return cx, cy, span, rot, sh


def _toward_board(cx, cy, span, rot, aspect, pts, strength=0.9):
    """Slide the camera toward the board centre as far as the subject allows (it stays in frame):
    less empty black around corner subjects, especially in the tall 9:16 frame."""
    r = math.radians(rot)
    c, s_ = math.cos(r), math.sin(r)
    m = 0.68
    xs, ys = [], []
    for (x, y) in pts:
        for ox in (-m, m):
            for oy in (-m, m):
                X, Y = x + ox - cx, y + oy - cy
                xs.append(c * X - s_ * Y)
                ys.append(s_ * X + c * Y)
    hw, hh = span / 2, span * aspect / 2
    # allowed shift of the frame centre (screen axes, board units) keeping the subject inside
    lo_x, hi_x = max(xs) - hw, min(xs) + hw
    lo_y, hi_y = max(ys) - hh, min(ys) + hh
    # keep a little air between the subject and the frame edge (more in the tall frame)
    lo_x, hi_x = lo_x + 0.04 * hw, hi_x - 0.04 * hw
    lo_y, hi_y = lo_y + 0.10 * hh, hi_y - 0.10 * hh
    X, Y = 4 - cx, 4 - cy
    vx, vy = c * X - s_ * Y, s_ * X + c * Y
    # each screen axis independently: an axis the subject already overfills is left alone
    dx = min(max(vx, lo_x), hi_x) * strength if lo_x <= hi_x else 0.0
    dy = min(max(vy, lo_y), hi_y) * strength if lo_y <= hi_y else 0.0
    # back to board axes
    return cx + c * dx + s_ * dy, cy - s_ * dx + c * dy


def VERTICAL_SPAN_SCALE(span):
    # wide shots: crop into the board a little so the tall frame isn't half black;
    # close shots: keep the same horizontal framing.
    if span >= 8:
        return 0.80
    if span <= 4:
        return 0.92
    return 0.92 - (span - 4) / 4 * 0.12


def dim_at(tl: Timeline, t):
    v = 0.0
    prev = 0.0
    for (td, val, fade) in tl.dims:
        if t < td:
            break
        u = 1.0 if fade <= 0 else min(1.0, (t - td) / fade)
        v = _lerp(prev, val, E.inOutSine(u))
        prev = v if u < 1 else val
    return v


def shake_at(tl: Timeline, t):
    """-> (dx, dy, drot, chroma, exposure) ; dx,dy in fractions of frame width."""
    dx = dy = dr = ch = ex = 0.0
    for (tk, s) in tl.kicks:
        tau = t - tk
        if tau < 0 or tau > 0.9:
            continue
        env = s * math.exp(-tau / 0.16)
        ph = tk * 13.7
        dx += env * 0.010 * (math.sin(71 * tau + ph) + 0.5 * math.sin(113 * tau + 2 * ph))
        dy += env * 0.010 * (math.cos(67 * tau + 1.3 * ph) + 0.5 * math.sin(97 * tau + ph))
        dr += env * 0.7 * math.sin(53 * tau + ph)
        ch += s * math.exp(-tau / 0.10)
        ex += s * math.exp(-tau / 0.07)
    return dx, dy, dr, ch, ex


def flash_at(tl: Timeline, t):
    """-> list of (rgb, amount)."""
    out = []
    for (tf, rgb, s, tau, attack) in tl.flashes:
        if t < tf - attack:
            continue
        if attack > 0 and t < tf:
            a = s * E.inCubic((t - (tf - attack)) / attack)
        elif tau <= 0:
            a = s                                  # hold (fade-to-colour that stays)
        else:
            hold = 0.07 if sum(rgb) > 2.9 else 0.03   # white flashes sit near-white for ~2 frames
            a = s if t - tf < hold else s * math.exp(-(t - tf - hold) / tau)
        if a > 0.003:
            out.append((rgb, a))
    return out


def isolate_at(tl: Timeline, t):
    """-> (board_alpha, keep set or None, others_alpha)"""
    ba = 1.0
    keep = None
    oa = 1.0
    for (t0, t1, k, fade, level) in tl.isolates:
        if t < t0 or t > t1 + fade:
            continue
        u = min(1.0, (t - t0) / fade) if t < t1 else max(0.0, 1 - (t - t1) / fade)
        u = E.inOutSine(u) * level
        ba = min(ba, 1 - u)
        oa = min(oa, 1 - u)
        keep = (keep or set()) | k
    return ba, keep, oa
