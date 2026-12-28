"""Checks a timeline: moves legal and consecutive, times rising, no move under 0.5 s, beats without gaps, length, lines, shares, facts that can be counted on the board.

check_story.py [timeline.json]      exit code 1 if anything is wrong"""
import json
import re
import sys
from pathlib import Path

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parents[2]
SHOTS = {"ward", "visit", "empty", "knight", "boy_king"}


def game(name):
    return list(chess.pgn.read_game(open(ROOT / f"edits/games/{name}.pgn")).mainline_moves())


def check(path):
    tl, bad = json.load(open(path)), []
    say = lambda b, *q: bad.append((b["id"], *q))
    B, D = tl["beats"], tl["duration"]
    if not 480 <= D <= 600:
        bad.append(("duration", D))
    if B[0]["t0"] != 0 or abs(B[-1]["t1"] - D) > .002:
        bad.append(("start or end", B[0]["t0"], B[-1]["t1"]))
    last, shot, share, n, quiet, seen, was = -9, 0, {}, 0, [], 0, None
    for a, b in zip([None] + B, B):
        if a and abs(a["t1"] - b["t0"]) > .0011:
            say(b, "gap", a["t1"], b["t0"])
        d = b["t1"] - b["t0"]
        if d < .5:
            say(b, "too short", d)
        share[b["picture"]] = share.get(b["picture"], 0) + d
        c = next(c for c in tl["chapters"] if c["id"] == b["chapter"])
        if b["t0"] < c["t0"] - .002 or b["t1"] > c["t1"] + .002:
            say(b, "outside its chapter")
        if b["line"] and len(b["line"].split()) > 10:
            say(b, "line too long", b["line"])
        if b["line"] != (a or {}).get("line") or not b["line"]:                 # a line that goes on in the next beat is one line
            up = b["t0"]
        after = B[B.index(b) + 1]["line"] if b is not B[-1] else None
        if b["line"] and after != b["line"]:
            need = max(1.6, .4 * len(b["line"].split()))
            if b["t1"] - up < need * .94:                                       # 6 % grace
                say(b, "not enough time to read", b["line"], round(b["t1"] - up, 2), "of", round(need, 1))
        for w in b["accent"] or []:
            if w not in re.findall(r"[\w'-]+", b["line"] or ""):
                say(b, "accent not in line", w)
        shot = 0 if b["picture"] != "shot" else d + (shot if a and a["shot"] == b["shot"] else 0)
        if shot > 6.001:
            say(b, "3D picture over 6 s", round(shot, 2))
        if b["picture"] == "shot" and b["shot"] not in SHOTS or b["picture"] == "card" and not (b["card"] or b["line"]) or b["picture"] == "board" and not b["board"]:
            say(b, "picture without content")
        q = b["board"]
        events = [b["t0"]]
        if q:
            G, bd = game(q["game"]), chess.Board()
            if q["start_ply"] > len(G):
                say(b, "start_ply")
            for m in G[:q["start_ply"]]:
                bd.push(m)
            ply = q["start_ply"]
            if (q["game"], q["not_played"], ply) != was and q["moves"] and q["moves"][0]["t"] - b["t0"] < .399:
                say(b, "move right after the cut", q["moves"][0]["ply"], round(q["moves"][0]["t"] - b["t0"], 2))
            for m in q["moves"]:
                if m["ply"] != ply + 1:
                    say(b, "ply", m["ply"], "after", ply)
                ply = m["ply"]
                if m["t"] - last < .5:
                    say(b, "move too fast", ply, round(m["t"] - last, 2))
                if not b["t0"] - .001 <= m["t"] <= b["t1"] - .2:
                    say(b, "move outside its beat", ply, m["t"], b["t0"], b["t1"])
                last = m["t"]
                mv = bd.parse_san(m["san"]) if q["not_played"] else G[ply - 1]
                if mv not in bd.legal_moves:
                    say(b, "illegal", ply)
                bd.push(mv)
                n += 1
                if m["emph"] == "mate" and not bd.is_checkmate() or m["emph"] == "check" and not bd.is_check() or m["emph"] not in ("none", "key", "sac", "check", "mate"):
                    say(b, "emph", ply, m["emph"])
                events.append(m["t"])
            for k in q["marks"]:
                if not b["t0"] - .001 <= k["t0"] < min(k["t1"], b["t1"]) - .1:
                    say(b, "mark outside its beat", k)
                events.append(k["t0"])
        was = q and (q["game"], q["not_played"], ply)
        for e in sorted(events):
            if e - seen > 4:
                quiet.append((max((q for q in B if q["t0"] <= seen + .001), key=lambda q: q["t0"])["id"], round(seen, 1), round(e - seen, 1)))
            seen = e
    if share.get("shot", 0) > .12 * D:
        bad.append(("3D share", share["shot"] / D))
    if share["board"] < .74 * D:
        bad.append(("board share", round(share["board"] / D, 3)))
    print(f"{len(B)} beats, {n} moves, {D} s,", {k: f"{v / D:.1%}" for k, v in share.items()})
    print("more than 4 s without a new line, move or mark (camera only):", quiet)
    bad += claims()
    for q in bad:
        print("BAD", *q)
    print("story ok" if not bad else f"{len(bad)} problems")
    return bool(bad)


def claims():
    """what the narrator says about the moves, counted again on the board (a = after that ply)"""
    bad = []

    def at(name, ply):
        b = chess.Board()
        for m in game(name)[:ply]:
            b.push(m)
        return b

    def ok(what, x):
        if not x:
            bad.append(("claim", what))

    def taken(name, a, z, colour):
        """pieces of this colour that disappear between ply a and ply z"""
        p, q = at(name, a), at(name, z)
        return "".join(sorted(chess.piece_symbol(t) * (len(p.pieces(t, colour)) - len(q.pieces(t, colour))) for t in range(1, 6)))

    W, K = chess.WHITE, chess.BLACK
    san = lambda n, p: at(n, p - 1).san(game(n)[p - 1])
    G = {n: game(n) for n in ("tal-kasparov-1992", "tal-smyslov-1959", "botvinnik-tal-1960-g6", "botvinnik-tal-1961-g21", "tal-fischer-1962", "tal-vasiukov-1964", "tal-suetin-1969", "polugaevsky-tal-1979",
                              "tal-akopian-1992", "tal-vaganian-1988")}
    g = "tal-kasparov-1992"
    ok("he gave him a knight: 15.Nd5 exd5, nothing taken for it", san(g, 29) == "Nd5" and taken(g, 28, 30, W) == "n" and taken(g, 28, 30, K) == "" and len(G[g]) == 33)
    g = "tal-smyslov-1959"
    ok("the bishop on c4 is attacked, left there and taken", at(g, 22).is_attacked_by(K, chess.C4) and san(g, 23) == "Bd2" and taken(g, 26, 28, W) == "b" and san(g, 28) == "bxc4")
    ok("18...Nf6 attacks the queen on h5", at(g, 36).piece_at(chess.H5).piece_type == 5 and chess.H5 in at(g, 36).attacks(chess.F6))
    ok("19.Qxf7 gives her away; a check first, then she is taken", at(g, 37).is_attacked_by(K, chess.F7) and at(g, 38).is_check() and taken(g, 39, 40, W) == "q")
    b = at(g, 37)
    for q in ("Rxf7", "Rxd8+", "Ng8", "Nxf7#"):
        b.push_san(q)
    ok("if the rook takes her, mate", b.is_checkmate())
    ok("six moves after 20...Rxf7 the game ends", len(G[g]) == 51)
    g = "botvinnik-tal-1960-g6"
    ok("21...Nf4 in front of the pawn g3", san(g, 42) == "Nf4" and san(g, 43) == "gxf4" and chess.F4 in at(g, 42).attacks(chess.G3))
    ok("a knight for one pawn", taken(g, 41, 44, K) == "n" and taken(g, 41, 44, W) == "p")
    ok("25.Bxf3 was possible, he took the queen instead", chess.Move.from_uci("g2f3") in at(g, 48).legal_moves and san(g, 49) == "Rxb2" and taken(g, 48, 49, K) == "q")
    ok("28...Bf4 and the closed room", san(g, 56) == "Bf4")
    g = "tal-fischer-1962"
    ok("a draw with Fischer", len(G[g]) == 57)
    g = "tal-vasiukov-1964"
    ok("a knight for a pawn on g7", san(g, 37) == "Nxg7" and taken(g, 36, 38, W) == "n" and taken(g, 36, 38, K) == "p" and at(g, 36).piece_at(chess.H5).piece_type == 2)
    g = "tal-suetin-1969"
    ok("20.Qxe5: the queen for a knight, and one pawn move ends it", taken(g, 38, 40, W) == "q" and taken(g, 38, 40, K) == "n" and san(g, 41) == "exf7+" and len(G[g]) == 41)
    b = at(g, 41)
    b.push_san("Kf8")
    b.push_san("Bh6")
    ok("21...Kf8 22.Bh6 mate", b.is_checkmate())
    g = "polugaevsky-tal-1979"
    ok("20...Nxf2 leaves the knight to be taken, 24.Nxf8 takes the rook", san(g, 40) == "Nxf2" and at(g, 40).is_attacked_by(W, chess.F2) and taken(g, 46, 47, K) == "r" and len(G[g]) == 56)
    ok("his age: 20 in February 1957, 23 in May 1960, 42 in September 1979, 51 in February 1988, 55 in June 1992", [y - 1936 - ((m, d) < (11, 9)) for y, m, d in ((1957, 2, 21), (1960, 5, 7), (1979, 9, 30), (1988, 2, 20), (1992, 6, 28))] == [20, 23, 42, 51, 55])
    ok("Botvinnik (17 August 1911) more than twice his age, Fischer (9 March 1943) nineteen in June 1962", 48 >= 2 * 23 and 1962 - 1943 == 19)
    return bad


if __name__ == "__main__":
    sys.exit(check(sys.argv[1] if len(sys.argv) > 1 else ROOT / "build/edits/tal-story/timeline.json"))
