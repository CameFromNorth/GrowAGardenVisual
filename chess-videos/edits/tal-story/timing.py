"""story.py + the length of every spoken sentence -> when everything happens (beats, moves, voice clips).  Moves land on a grid of 0.3 s (an eighth at 100 bpm).
From edits/fischer-story/timing.py, without the older voice: a sentence that is not spoken yet gets an estimated length, and lines and marks hang on words.

timing.py        prints the table with what is spoken so far"""
import math
import re

import chess
import chess.pgn

import story as S
import voice as V

GRID, MIN = .3, .6
SEEN = .4                                               # a move comes at least this long after a cut
GAP, COMMA = .34, .14                                   # silence after a sentence; after one that ends with a comma
EMPH = ("none", "key", "sac", "check", "mate")
LONGEST = 6.0                                           # a 3D picture
up = lambda t: math.ceil(t / GRID - 1e-6) * GRID
near = lambda t: round(t / GRID) * GRID
need = lambda line: max(1.6, .4 * len(line.split()))    # seconds a line has to stand
PGN = {}


def moves_of(name):
    if name not in PGN:
        PGN[name] = list(chess.pgn.read_game(open(S.ROOT / f"edits/games/{name}.pgn")).mainline_moves())
    return PGN[name]


cost = lambda s: sum(6 if c in ",;" else 0 if c == "." else 1 for c in s)
guess = lambda q: .44 + .0554 * sum(5 if c in ",;" else 0 if c == "." else 1 for c in q)      # fitted to the 156 sentences of the first film in this voice


def length(q):
    return len(V.say(q)) / V.SR if V.path(q).exists() else guess(q)


def where(q, dur):
    """seconds into the sentence of every {..}: by letters, a comma counts as a breath"""
    full, out = cost(S.clean(q)), []
    for m in re.finditer(r"\{(\d+)(?::(\w+))?\}", q):
        k = min(1, cost(S.clean(q[:m.start()])) / max(1, full))
        out.append((int(m[1]), m[2] or "none", .05 + k * (dur - .1)))
    return out


def moment(at, t0, clips):
    """seconds after t0, or "2" = where the second sentence begins, or "1@word" = that word in the first one"""
    if at is None:
        return t0
    if not isinstance(at, str):
        return t0 + at
    n, _, w = at.partition("@")
    c = clips[int(n) - 1]
    if not w:
        return c["t"]
    i = [m.start() for m in re.finditer(rf"\b{re.escape(w)}\b", c["text"])]
    assert len(i) == 1, (w, c["text"])
    return c["t"] + cost(c["text"][:i[0]]) / max(1, cost(c["text"])) * c["d"]


def build():
    t, last = 0.0, -9.0                                 # the clock; the latest move
    beats, clips, chapters = [], [], []
    game = ply = None
    np_ = False
    for n, b in enumerate(S.BEATS):
        if not chapters or chapters[-1]["id"] != b.chapter:
            t = math.ceil(t / GRID - 1e-6) * GRID
            if chapters:
                chapters[-1]["t1"] = beats[-1]["t1"] = t
            i, title, kick = next(c for c in S.CHAPTERS if c[0] == b.chapter)
            chapters.append(dict(id=i, title=title, kicker=kick, t0=t, t1=None))
        t0, moves, busy, mine = t, [], t, []            # busy: until when moves go on under the words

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

        def go_on(r, t):
            at = up(t + r.wait)
            for p in range(r.a, r.b + 1):
                at = play(p, up(max(at, last + r.dt if p > r.a else at)), r.e.get(p, "none"))
            return at

        if b.pic == "board":
            game = b.game or game
            ply = b.start if b.start is not None else ply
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
                    go_on(pend, t)
                    pend = None
                if w:                                   # wait until the word with the first move is on the grid and late enough after the last move
                    t = max(t, busy)
                    first = up(max(t + w[0][2], last + MIN, t0 + SEEN if not moves else 0))
                    t = first - w[0][2]
                c = dict(text=S.clean(it), t=round(t, 3), d=round(d, 3), beat=n)
                clips.append(c)
                mine.append(c)
                for q in w:
                    play(q[0], near(t + q[2]) if q != w[0] else first, q[1])
                if pend:
                    busy = go_on(pend, t) + pend.dt
                    pend = None
                t += d + (COMMA if S.clean(it).endswith(",") else GAP)
        assert pend is None, (b.line, "With needs a sentence after it")
        t = max(t, busy)
        if moves:
            t = max(t, moves[-1]["t"] + .5)
        said = mine[-1]["t"] + mine[-1]["d"]
        if n == len(S.BEATS) - 1:                       # the end card does not stay long
            t = max(said + 1.8, min(t, t0 + 4.6))
        at = moment(b.parts[-1][0], t0, mine)
        if b.parts[-1][1]:                              # every last line has its time to be read
            t = max(t, at + need(b.parts[-1][1]))
        elif len(b.parts) > 1:
            t = max(t, at + 1.7)
        if b.pic == "card" and n < len(S.BEATS) - 1:
            t = max(t, t0 + 1.9)
        q = dict(id="", chapter=b.chapter, t0=t0, t1=t, say=None, line=None, accent=None, picture=b.pic.split(":")[0], card=None, shot=b.pic.split(":")[1] if ":" in b.pic else None, board=None)
        if b.pic == "board":
            flip, label = S.GAMES[game]
            marks = []
            for m in b.items:
                if isinstance(m, S.Mark):
                    a = min(moment(m.at, t0, mine), t - .6)
                    marks.append(dict(type="arrow" if m.b else "square", **({"from": m.a, "to": m.b} if m.b else {"from": m.a}), t0=round(a, 3), t1=round(min(t, a + m.hold) if m.hold else t, 3)))
            q["board"] = dict(game=game, flip=flip, start_ply=start, label=b.label or label, not_played=np_, moves=moves, marks=marks)
        beats.append(q)
    chapters[-1]["t1"] = beats[-1]["t1"] = round(math.ceil(t * 30) / 30, 4)
    settle(beats)
    beats = on_screen(beats, clips)
    for q in beats + chapters:
        q["t0"], q["t1"] = round(q["t0"], 3), round(q["t1"], 3)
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


def on_screen(beats, clips):
    """puts the lines on the beats; a second line splits its beat, for the picture it is one and the same board"""
    out, new = [], {}
    for n, (b, s, name) in enumerate(zip(beats, S.BEATS, S.names())):
        new[n] = len(out)
        mine = [c for c in clips if c["beat"] == n]
        cuts = [b["t0"]] + [moment(p[0], b["t0"], mine) for p in s.parts[1:]] + [b["t1"]]
        for i in range(1, len(cuts) - 1):               # the line before has its time, too
            if s.parts[i - 1][1]:
                cuts[i] = max(cuts[i], cuts[i - 1] + min(1.6, need(s.parts[i - 1][1])))
        if b["board"]:                                  # a line does not change in the moment after a move lands: it comes with the move
            cuts = cuts[:1] + [next((m["t"] - .02 for m in b["board"]["moves"] if 0 < c - m["t"] < .2), c) for c in cuts[1:-1]] + cuts[-1:]
        said = [""] * len(s.parts)
        for c in mine:                                  # every word of the narrator goes to the part in which it falls
            for m in re.finditer(r"\S+", c["text"]):
                t = c["t"] + cost(c["text"][:m.start()]) / max(1, cost(c["text"])) * c["d"]
                said[max(k for k in range(len(said)) if k == 0 or cuts[k] <= t + .12)] += m[0] + " "
        for k, (_, line, accent, card) in enumerate(s.parts):
            q = dict(b, t0=cuts[k], t1=cuts[k + 1], line=line, accent=accent, card=card, say=said[k].strip() or None, name=name if k == 0 else None)
            if b["board"]:
                my = lambda x: (k == 0 or x >= cuts[k]) and (k == len(s.parts) - 1 or x < cuts[k + 1])
                a = b["board"]
                before = [m for m in a["moves"] if k and m["t"] < cuts[k]]
                # an arrow that comes with one line stays under the next one
                marks = [dict(m, t0=max(m["t0"], round(cuts[k], 3))) for m in a["marks"] if my(m["t0"])]
                q["board"] = dict(a, start_ply=a["start_ply"] + len(before), moves=[m for m in a["moves"] if my(m["t"])], marks=marks)
            out.append(q)
    for c in clips:
        c["beat"] = new[c["beat"]]
    for i, b in enumerate(out):
        b["id"] = f"b{i + 1:03d}"
    return out


if __name__ == "__main__":
    V.use_clone()
    be, cl, ch = build()
    for c in ch:
        w = sum(len(re.findall(r"[\w'-]+", k["text"])) for k in cl if be[k["beat"]]["chapter"] == c["id"])
        print(c["id"], c["title"], c["t0"], c["t1"], round(c["t1"] - c["t0"], 1), "s", w, "words")
    D = be[-1]["t1"]
    for b in be:
        print(b["id"], f"{b['t0']:7.2f} {b['t1'] - b['t0']:5.2f}", b["picture"], b["shot"] or "", "|", b["line"] or b["card"], "|", [(m["ply"], m["t"], m["emph"]) for m in (b["board"] or {}).get("moves", [])][:1], len((b["board"] or {}).get("moves", [])))
    print("duration", D, "words", S.words(), {p: round(sum(b["t1"] - b["t0"] for b in be if b["picture"] == p) / D * 100, 1) for p in ("board", "card", "shot")}, "voice", round(sum(c["d"] for c in cl), 1),
          "not spoken yet:", len({c["text"] for c in cl if not V.path(c["text"]).exists()}))
