"""story.py + the length of every spoken sentence -> when everything happens (beats, moves, voice clips).  Moves land on a grid of 0.3 s (an eighth at 100 bpm).

The seconds of the marks in story.py and of the second lines in screen.py were set for the Kokoro voice; pace.json holds the length of each of its sentences.
Another voice: build(length, pace=True) moves them with the words they belong to."""
import json
import math
import re

import chess
import chess.pgn

import story as S
import voice as V
from screen import MARKS, SILENT

GRID, MIN = .3, .6
SEEN = .4                                               # a move comes at least this long after a cut
GAP, COMMA = .30, .12                                   # silence after a sentence; after one that ends with a comma
EMPH = ("none", "key", "sac", "check", "mate")
up = lambda t: math.ceil(t / GRID - 1e-6) * GRID
near = lambda t: round(t / GRID) * GRID
PGN = {}
PACE = json.load(open(S.HERE / "pace.json"))
LONGEST = 6.0                                           # a 3D picture


def moves_of(name):
    if name not in PGN:
        g = chess.pgn.read_game(open(S.ROOT / f"edits/games/{name}.pgn"))
        PGN[name] = list(g.mainline_moves())
    return PGN[name]


def where(q, dur):
    """seconds into the sentence of every {..}: by letters, a comma counts as a breath"""
    cost = lambda s: sum(6 if c in ",;" else 0 if c == "." else 1 for c in s)
    full, out = cost(S.clean(q)), []
    for m in re.finditer(r"\{(\d+)(?::(\w+))?\}", q):
        k = min(1, cost(S.clean(q[:m.start()])) / max(1, full))
        out.append((int(m[1]), m[2] or "none", .05 + k * (dur - .1)))
    return out


def bend(old, new):
    """second in a beat with the old voice -> second in the same beat with the new one; both = [0, start and end of every sentence, end of the beat]"""
    def at(s):
        for a, b, c, d in zip(old, old[1:], new, new[1:]):
            if s <= b or b == old[-1]:
                return c + (s - a) * (d - c) / max(b - a, 1e-6) if b > a else c
    return at


def build(length=lambda q: len(V.say(q)) / V.SR, pace=False, knots=None):
    old = []
    if pace:
        build(PACE.__getitem__, knots=old)
    t, last = 0.0, -9.0                                 # the clock; the latest move
    beats, clips, chapters, bends = [], [], [], []
    shown = S.shown(True) if pace else None
    game = ply = None
    np_ = False
    for n, b in enumerate(S.BEATS):
        if not chapters or chapters[-1]["id"] != b.chapter:
            t = math.ceil(t / .6 - 1e-6) * .6
            if pace and beats and beats[-1]["card"] and t - beats[-1]["t0"] > 4:             # a card that would stand too long: no extra pause after its last word
                t = min(t, math.ceil((clips[-1]["t"] + clips[-1]["d"] + .1) / .6 - 1e-6) * .6)
            if chapters:
                chapters[-1]["t1"] = beats[-1]["t1"] = t
            i, title, kick = next(c for c in S.CHAPTERS if c[0] == b.chapter)
            chapters.append(dict(id=i, title=title, kicker=kick, t0=t, t1=None))
        t0, moves, busy = t, [], t                      # busy: until when moves go on under the words

        def play(p, at, emph):
            nonlocal last, ply
            at = round(max(at, last + MIN), 3)
            assert p == ply + 1, (b.line, "ply", p, "after", ply)
            assert emph in EMPH, emph
            q = dict(ply=p, t=at, emph=emph)
            if b.san:
                q["san"] = b.san[p]
            moves.append(q)
            last, ply = at, p
            return at

        if b.pic == "board":
            if b.game:
                game = b.game
            if b.start is not None:
                ply = b.start
            np_ = bool(b.san)
            start = ply
        elif b.pic.startswith("shot") and beats and beats[-1]["picture"] == "board" and beats[-1]["board"]["moves"]:
            t = max(t, last + .5)
        pend = None
        for it in b.items:
            if isinstance(it, (int, float)):
                t += it
            elif isinstance(it, S.Mark):
                pass
            elif isinstance(it, S.With):
                pend = it
            elif isinstance(it, S.Run):
                t = max(t, busy)
                for p in range(it.a, it.b + 1):
                    at = play(p, up(max(t, last + it.dt if p > it.a else t)), it.e.get(p, "none"))
                    t = at + it.dt
            else:
                d = length(S.clean(it))
                w = where(it, d)
                if w and pend:                          # moves that lead up to the first one on a word
                    at = up(t + pend.wait)
                    for p in range(pend.a, pend.b + 1):
                        at = play(p, up(max(at, last + pend.dt if p > pend.a else at)), pend.e.get(p, "none"))
                    pend = None
                if w:                                   # wait until the word with the first move is on the grid and late enough after the last move
                    if busy > t:
                        t = busy
                    first = up(max(t + w[0][2], last + MIN))
                    t = first - w[0][2]
                clips.append(dict(text=S.clean(it), t=round(t, 3), d=round(d, 3), beat=n))
                for p, e, s in w:
                    play(p, near(t + s) if (p, e, s) != w[0] else first, e)
                if pend:
                    at = up(t + pend.wait)
                    for p in range(pend.a, pend.b + 1):
                        at = play(p, up(max(at, last + pend.dt if p > pend.a else at)), pend.e.get(p, "none"))
                        busy = at + pend.dt
                    pend = None
                t += d + (COMMA if S.clean(it).endswith(",") else GAP)
        assert pend is None, (b.line, "With needs a sentence after it")
        t = max(t, busy)
        if moves:
            t = max(t, moves[-1]["t"] + .5)
        if pace:
            if n == len(S.BEATS) - 1:                   # the end card does not stay long
                t = max(clips[-1]["t"] + clips[-1]["d"] + 1.6, min(t, t0 + 4.4))
            line = shown[n][-1]                         # and every last line has its time to be read
            if line[1] and not (n + 1 < len(shown) and shown[n + 1][0][1] == line[1]):
                at = [c["t"] - t0 for c in clips if c["beat"] == n]
                at = at[int(line[0]) - 1] if isinstance(line[0], str) else bend(old[n], [0.0, *(x - t0 for c in clips if c["beat"] == n for x in (c["t"], c["t"] + c["d"])), t - t0])(line[0])
                t = max(t, t0 + at + .97 * max(1.6, .4 * len(line[1].split())))
        mine = [0.0, *(x - t0 for c in clips if c["beat"] == n for x in (c["t"], c["t"] + c["d"])), t - t0]
        if knots is not None:
            knots.append(mine)
        bends.append(bend(old[n], mine) if pace else lambda s: s)
        q = dict(id=f"b{n + 1:03d}", chapter=b.chapter, t0=t0, t1=t, say=" ".join(b.sentences()) or None, line=b.line, accent=b.accent,
                 picture=b.pic.split(":")[0], card=b.card, shot=b.pic.split(":")[1] if ":" in b.pic else None, board=None)
        if b.pic == "board":
            flip, label = S.GAMES[game]
            on = (lambda s: s) if not pace else bends[-1]
            marks = [dict(type="arrow" if m.b else "square", **({"from": m.a, "to": m.b} if m.b else {"from": m.a}),
                          t0=round(t0 + on(m.at), 3), t1=round(min(t, t0 + on(m.to)) if m.to else t, 3)) for m in b.items if isinstance(m, S.Mark)]
            if pace and b.line in MARKS:
                marks.append(dict(type="square", **{"from": MARKS[b.line][1]}, t0=round(t0 + on(MARKS[b.line][0]), 3), t1=round(t, 3)))
            q["board"] = dict(game=game, flip=flip, start_ply=start, label=b.label or label, not_played=np_, moves=moves, marks=marks)
        beats.append(q)
    chapters[-1]["t1"] = beats[-1]["t1"] = round(math.ceil(t * 30) / 30, 4)
    if knots is not None:
        return
    if pace:
        hand_over(beats, clips)
    settle(beats)
    beats = on_screen(beats, clips, bends, pace)
    if pace:
        leave(beats)
    years(beats)
    for q in beats:
        q["t0"], q["t1"] = round(q["t0"], 3), round(q["t1"], 3)
    for c in chapters:
        c["t0"], c["t1"] = round(c["t0"], 3), round(c["t1"], 3)
    return beats, clips, chapters


def settle(beats):
    """no move right after a cut: it (and only what it pushes) comes one step of the grid later; the voice stays where it is"""
    was = ply = None
    for i, b in enumerate(beats):
        q = b["board"]
        cut = q and ((q["game"], q["not_played"]), q["start_ply"]) != (was, ply)
        if cut and q["moves"] and q["moves"][0]["t"] - b["t0"] < SEEN:
            at = round(up(b["t0"] + SEEN - .05), 3)
            t0 = min(b["t0"], at - SEEN)                # the cut itself may come up to 0.05 s earlier
            b["t0"] = beats[i - 1]["t1"] = t0
            for m in (m for c in beats[i:] if c["board"] for m in c["board"]["moves"]):
                if m["t"] >= at - 1e-6:
                    break
                m["t"], at = at, round(at + MIN, 3)
        was, ply = ((q["game"], q["not_played"]), q["moves"][-1]["ply"] if q["moves"] else q["start_ply"]) if q else (None, None)


def hand_over(beats, clips):
    """a slow voice can hold a 3D picture for more than 6 s: the silence after its last word goes to the next picture"""
    t0 = 0.0
    for i, (b, z) in enumerate(zip(beats, beats[1:])):
        if b["picture"] != "shot":
            continue
        t0 = t0 if i and beats[i - 1]["shot"] == b["shot"] else b["t0"]
        if z["shot"] != b["shot"] and b["t1"] - t0 > LONGEST:
            said = max([c["t"] + c["d"] for c in clips if c["beat"] == i], default=b["t0"])
            if t0 + LONGEST - b["t0"] < 1.6:            # its last line would hardly be seen: leave() puts it over the board
                continue
            over = said + .04 - t0 - LONGEST            # a last syllable may fall on the next picture
            b["t1"] = z["t0"] = min(b["t1"], t0 + LONGEST + (over if over > .25 else 0))


def leave(beats):
    """and if it is still too long, its last line stands over the board that comes next, before the first move there"""
    t0 = 0.0
    for i, (b, z) in enumerate(zip(beats, beats[1:])):
        if b["picture"] == "shot":
            t0 = t0 if i and beats[i - 1]["shot"] == b["shot"] else b["t0"]
            if z["shot"] != b["shot"] and b["t1"] - t0 > LONGEST + .001 and b["t0"] > t0 and z["board"]:
                b.update(picture="board", shot=None, board=dict(z["board"], moves=[], marks=[]))


def on_screen(beats, clips, bends, narrated):
    """puts the lines of screen.py on the beats; a second line splits its beat, for the picture it is one and the same board"""
    out, new, cost = [], {}, lambda s: sum(6 if x in ",;" else 0 if x == "." else 1 for x in s)
    for n, (b, parts, name) in enumerate(zip(beats, S.shown(narrated), S.names())):
        new[n] = len(out)
        at = lambda s: [c["t"] for c in clips if c["beat"] == n][int(s) - 1] if isinstance(s, str) else b["t0"] + bends[n](s)
        cuts = [at(p[0]) for p in parts] + [b["t1"]]
        if b["board"]:                                  # a line does not change in the moment after a move lands: it comes with the move
            cuts = cuts[:1] + [next((m["t"] - .02 for m in b["board"]["moves"] if 0 < c - m["t"] < .2), c) for c in cuts[1:-1]] + cuts[-1:]
        said = [""] * len(parts)
        for c in (c for c in clips if c["beat"] == n):  # every word of the narrator goes to the part in which it falls
            for m in re.finditer(r"\S+", c["text"]):
                t = c["t"] + cost(c["text"][:m.start()]) / max(1, cost(c["text"])) * c["d"]
                said[max(k for k in range(len(parts)) if k == 0 or cuts[k] <= t + .12)] += m[0] + " "
        for k, (_, line, accent, card) in enumerate(parts):
            q = dict(b, t0=cuts[k], t1=cuts[k + 1], line=line, accent=accent, card=card, say=said[k].strip() or None, name=name if k == 0 else None)
            if b["board"]:
                my = lambda x: (k == 0 or x >= cuts[k]) and (k == len(parts) - 1 or x < cuts[k + 1])
                a = b["board"]
                before = [m for m in a["moves"] if k and m["t"] < cuts[k]]
                q["board"] = dict(a, start_ply=a["start_ply"] + len(before), moves=[m for m in a["moves"] if my(m["t"])], marks=[dict(m, t1=min(m["t1"], round(cuts[k + 1], 3))) for m in a["marks"] if my(m["t0"])])
            out.append(q)
    for c in clips:
        c["beat"] = new[c["beat"]]
    for i, b in enumerate(out):
        b["id"] = f"b{i + 1:03d}"
    return out


def years(beats):
    """twenty silent years: twenty squares of the untouched board light up"""
    q = [b for b in beats if b["name"] and b["name"][0] in SILENT]
    a, z = q[0]["t0"] + .6, q[-1]["t0"] + .4
    at = [near(a + (z - a) * i / 19) for i in range(20)]
    for b in q:
        b["board"]["marks"] = [dict(type="square", **{"from": s}, t0=round(max(t, b["t0"]), 3), t1=round(b["t1"], 3)) for s, t in zip(S.YEARS, at) if t < b["t1"] - .05]


if __name__ == "__main__":
    be, cl, ch = build()                                # the Kokoro voice, that is the film without a narrator too
    for c in ch:
        w = sum(len(re.findall(r"[\w'-]+", k["text"])) for k in cl if be[k["beat"]]["chapter"] == c["id"])
        print(c["id"], c["title"], c["t0"], c["t1"], round(c["t1"] - c["t0"], 1), "s", w, "words")
    D = be[-1]["t1"]
    for b in be:
        print(b["id"], f"{b['t0']:7.2f} {b['t1'] - b['t0']:5.2f}", b["picture"], b["shot"] or "", "|", b["line"], "|", [(m["ply"], m["t"], m["emph"]) for m in (b["board"] or {}).get("moves", [])][:1] , len((b["board"] or {}).get("moves", [])))
    print("duration", D, "words", S.words(), {p: round(sum(b["t1"] - b["t0"] for b in be if b["picture"] == p) / D * 100, 1) for p in ("board", "card", "shot")}, "voice", round(sum(c["d"] for c in cl), 1))
