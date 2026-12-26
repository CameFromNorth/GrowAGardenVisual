"""Checks a timeline: moves legal and consecutive, times rising, no move under 0.5 s, beats without gaps, length, lines, shares, facts that can be counted on the board.

check_story.py [timeline.json]      exit code 1 if anything is wrong"""
import json
import re
import sys
from pathlib import Path

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parents[2]
SHOTS = {"boy_king", "lone_king", "queen", "set_board", "sixty_four"}


def game(name):
    return list(chess.pgn.read_game(open(ROOT / f"edits/games/{name}.pgn")).mainline_moves())


def check(path):
    tl, bad = json.load(open(path)), []
    say = lambda b, *q: bad.append((b["id"], *q))
    B, D = tl["beats"], tl["duration"]
    slow = tl["audio"].get("voice") == "clone"          # the owner's voice speaks more slowly than the one the story was measured with
    if not 485 <= D <= (660 if slow else 525):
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
        if b["picture"] == "shot" and b["shot"] not in SHOTS or b["picture"] == "card" and not b["card"] or b["picture"] == "board" and not b["board"]:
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
                if not b["t0"] - .001 <= k["t0"] < k["t1"] <= b["t1"] + .001:
                    say(b, "mark outside its beat", k)
                events.append(k["t0"])
        was = q and (q["game"], q["not_played"], ply)
        for e in sorted(events):
            if e - seen > 4:
                quiet.append((max((q for q in B if q["t0"] <= seen + .001), key=lambda q: q["t0"])["id"], round(seen, 1), round(e - seen, 1)))
            seen = e
    if share.get("shot", 0) > .12 * D:
        bad.append(("3D share", share["shot"] / D))
    if share["board"] < .8 * D:
        bad.append(("board share", round(share["board"] / D, 3)))
    print(f"{len(B)} beats, {n} moves, {D} s,", {k: f"{v / D:.1%}" for k, v in share.items()})
    print("more than 4 s without a new line, move or mark (camera only):", quiet)
    bad += claims()
    for q in bad:
        print("BAD", *q)
    print("story ok" if not bad else f"{len(bad)} problems")
    return bool(bad)


def claims():
    """what the narrator says about the moves, counted again on the board"""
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
    g = "byrne-fischer-1956"
    ok("11...Na4 and 11...Nh5 are both move eleven, on the edge", all(at(x, 22).fullmove_number == 12 and at(x, 21).san(game(x)[21]) == s for x, s in ((g, "Na4"), ("spassky-fischer-1972-g3", "Nh5"))))
    ok("the knight on a4 could be taken", at(g, 22).is_attacked_by(W, chess.A4))
    ok("16.Bc5 attacks the queen, 17...Be6 leaves her", at(g, 31).is_attacked_by(W, at(g, 31).king(K) and next(iter(at(g, 31).pieces(5, K)))) and game(g)[34].to_square == chess.B6)
    ok("five checks", all(at(g, p).is_check() for p in (36, 38, 40, 42, 44)) and not at(g, 46).is_check())
    b = at(g, 50)                                       # the balance on the board, all trades counted
    ok("for the queen: rook, two bishops, pawn", [len(b.pieces(t, K)) - len(b.pieces(t, W)) for t in range(1, 6)] == [1, 0, 2, 1, -1])
    ok("41...Rc2 mate", at(g, 82).is_checkmate())
    g = "letelier-fischer-1960"
    ok("a rook for a bishop, a rook for a rook", taken(g, 41, 43, W) == "b" and taken(g, 41, 43, K) == "r" and taken(g, 43, 45, W) == "r" and taken(g, 43, 45, K) == "r")
    ok("the queen takes a pawn", taken(g, 45, 46, W) == "p" and len(game(g)) == 46)
    ok("the white king never castled", not any(at(g, i).is_castling(m) for i, m in enumerate(game(g)) if i % 2 == 0))
    g = "rbyrne-fischer-1963"
    ok("a knight for a pawn", taken(g, 29, 31, W) == "p" and taken(g, 29, 31, K) == "n")
    ok("fourteen moves, a draw", len(game("keres-petrosian-1962")) == 28)
    p, q = game("spassky-fischer-1972-g1")[57], game("spassky-fischer-1972-g21")[39]
    ok("same bishop, same pawn", (p.from_square, p.to_square) == (q.from_square, q.to_square) == (chess.D6, chess.H2) and all(at(x, y).piece_at(chess.H2).piece_type == 1 for x, y in (("spassky-fischer-1972-g1", 57), ("spassky-fischer-1972-g21", 39))))
    g = "spassky-fischer-1972-g21"
    ok("a bishop for a rook", taken(g, 40, 42, K) == "b" and taken(g, 40, 42, W) == "r")
    g = "fischer-spassky-1972-g6"
    ok("knight for bishop, rook for knight", taken(g, 36, 38, W) == "n" and taken(g, 36, 38, K) == "b" and taken(g, 74, 76, W) == "r" and taken(g, 74, 75, K) == "n")
    g = "fischer-petrosian-1971-g7"
    ok("knight for bishop, rook to the seventh, then the other", taken(g, 42, 44, W) == "n" and taken(g, 42, 44, K) == "b" and game(g)[46].to_square == chess.C7 and game(g)[60].to_square == chess.E7)
    ok("sixty-four years", (2008 - 1943 - ((1, 17) < (3, 9))) == 64)
    return bad


if __name__ == "__main__":
    sys.exit(check(sys.argv[1] if len(sys.argv) > 1 else ROOT / "build/edits/fischer-story/timeline.json"))
