"""Checks on the edit and the finished files: moves, final position, the line after the game, beats, captions, sound, decoding, loop.

check.py            before a render (moves, engine, timing, captions)
check.py final      the files in edits/private and edits/out as well, plus a sheet with one frame after every move"""
import json
import subprocess
import sys
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import board as BD                                      # noqa: E402
import plan as P                                        # noqa: E402
import render as R                                      # noqa: E402

SLUG = P.SLUG
F = {"song": P.ROOT / f"edits/private/{SLUG}.mp4", "silent": P.ROOT / f"edits/out/{SLUG}_silent.mp4", "sfx": P.ROOT / f"edits/out/{SLUG}_sfx.mp4"}


def moves():
    game = chess.pgn.read_game(open(P.PGN))
    b = BD.Board.__new__(BD.Board)
    b.moves, b.final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    bd = game.board()
    for n, mv in enumerate(game.mainline_moves()):
        assert mv in bd.legal_moves
        i = n - P.SKIP
        if i == 0:
            assert b.moves[0]["before"] == {s: p.symbol() for s, p in bd.piece_map().items()}
        bd.push(mv)
        if i < 0:
            continue
        want = {s: p.symbol() for s, p in bd.piece_map().items()}
        pos, k, u = b.state(b.t[i] + .001)              # what the renderer puts on the squares right after the landing
        assert pos == want and k is None, (i, mv)
        if i + 1 < len(b.moves):
            assert b.t[i + 1] - b.dur(i + 1) > b.t[i], (i, "next move starts before this one lands")
    print("moves: %d plies legal, %d shown (from 7.O-O, none left out), shown position = PGN after every ply; result %s, final %s" % (n + 1, len(b.moves), game.headers["Result"], bd.fen()))
    assert bd.fen() == b.final.fen() and n + 1 == 46 and len(b.moves) == 34
    return b, bd


def beats(b):
    """every landing against the drum measured in the song (beats.py)"""
    import beats as BT
    import shots as S
    so, bt, _ = BT.table(73, 134)
    assert np.abs(np.array(bt) - P.BEATS).max() < .0011, "plan.BEATS is not what beats.py measures"
    print("landings (frame = first frame that shows the piece on its square; even beats bass drum, odd beats snare):")
    prev, bad = None, 0
    rows = [(P.label(m), m["land"]) for m in b.moves] + [("24.hxg3 (not played)", P.GHOST[0]), ("24...Ne2# (not played)", P.GHOST[1]), ("white king falls", P.KNOCK), ("first coin", P.COINS[0]), ("the shower of coins", P.COINS[1])]
    for what, k in [(f"{q[0]} steps closer", q[3]) for q in S.Hook.FOES] + rows:
        t = P.t_of(k)
        f = next(i for i in range(P.NF) if P.b_of((i + .5) / P.FPS) >= k)
        song = P.SONG_IN + f / P.FPS
        e, gap = 1000 * (song - P.BEATS[k]), "" if prev is None else "%.2f s" % (t - prev)
        ok = abs(e) <= 33.4 and k == int(k)
        bad += not ok
        print("  %-24s beat %2d %-5s film %6.3f s  frame %4d  measured beat %.3f s  error %+3.0f ms  blow %5.2f  %s%s" % (what, k, "bass" if k % 2 == 0 else "snare", t, f, P.BEATS[k], e, so.blow(P.BEATS[k]), gap, "" if ok else "  <-- CHECK"))
        prev = t
    v = sorted(((so.blow(q), k) for k, q in enumerate(P.BEATS[:59])), reverse=True)
    print("  strongest blows of the stretch (energy the bass drum adds, beat):", [(round(q, 2), k) for q, k in v[:5]])
    assert v[0][1] == P.KEY
    d = np.diff([P.t_of(m["land"]) for m in b.moves])
    print("  between two moves %.3f to %.3f s; flagged: %d" % (d.min(), d.max(), bad))
    assert d.min() >= .5 and d.max() <= .87 and not bad
    end = P.SONG_IN + P.DUR
    print("  song %.3f-%.3f s; the band stops on beat 56, %.3f s, %.2f s before the end; next note of the song at about 100.15 s" % (P.SONG_IN, end, P.BEATS[56], end - P.BEATS[56]))
    print("  dB rms per second:", [round(so.db(P.SONG_IN + k, min(end, P.SONG_IN + k + 1)), 1) for k in range(int(P.DUR) + 1)])
    assert end < 100.12


def engine(bd):
    print("captures from the start of the game:")
    b, took, ev, V = chess.pgn.read_game(open(P.PGN)).board(), {}, {}, dict(p=1, n=3, b=3, r=5, q=9, k=0)
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure({"Threads": 1, "Hash": 128})
    bal = {}
    for n, m in enumerate(chess.pgn.read_game(open(P.PGN)).mainline_moves()):
        name = P.label(dict(ply=n, san=b.san(m)))
        if b.is_capture(m):
            took[name] = chess.piece_name(b.piece_type_at(m.to_square))
        b.push(m)
        bal[name] = sum((1 if q.color else -1) * V[q.symbol().lower()] for q in b.piece_map().values())
    print("  " + "; ".join(f"{k} takes a {v}" for k, v in took.items()))
    print("  material, White minus Black: after 19.Rxd5 %+d, 22...Rxh3 %+d, 23...Qg3 %+d" % (bal["19.Rxd5"], bal["22...Rxh3"], bal["23...Qg3"]))
    assert took["18...Qxc3"] == "pawn" and took["22...Rxh3"] == "bishop" and bal["19.Rxd5"] == 0 and bal["22...Rxh3"] == -3 and "23...Qg3" not in took
    hit = [chess.square_name(q) for q in bd.attackers(chess.WHITE, chess.G3)]
    legal = [bd.san(m) for m in bd.legal_moves if m.to_square == chess.G3]
    print("  the black queen on g3 is attacked from %s; legal captures %s (offered, never taken: White resigned)" % (hit, legal))
    assert sorted(hit) == ["f2", "g5", "h2"] and len(legal) == 3
    rows = sorted(((e.analyse(bd, chess.engine.Limit(depth=18), root_moves=[m])["score"].white(), bd.san(m)) for m in bd.legal_moves), reverse=True)
    print("  Stockfish, every white move after 23...Qg3:", ", ".join(f"{m} {q}" for q, m in rows[:4]), "... all %d lose" % len(rows))
    assert rows[0][0].score(mate_score=100000) < -400
    e.quit()
    for first in ("hxg3", "fxg3"):                      # "if a pawn takes her: mate."
        x = bd.copy()
        x.push_san(first)
        line = [first]
        x.push_san("Ne2")
        line.append("Ne2")
        if first == "fxg3":
            assert x.legal_moves.count() == 1
            x.push_san("Kh1")
            x.push_san("Rxf1")
            line += ["Kh1 (only move)", "Rxf1"]
        assert x.is_checkmate()
        print("  24." + " ".join(line), "is mate")
    x = bd.copy()
    x.push_san("hxg3")
    x.push_san("Ne2")
    k = x.king(chess.WHITE)
    print("mate table,", x.fen())
    print("  is_checkmate %s; the king on %s is checked by the knight on %s, which nothing can take" % (x.is_checkmate(), chess.square_name(k), [chess.square_name(q) for q in x.checkers()]))
    assert x.is_checkmate() and [chess.square_name(q) for q in x.checkers()] == ["e2"] and not x.attackers(chess.WHITE, chess.E2)
    y = x.copy()
    y.remove_piece_at(k)
    crossed = {chess.H1, chess.H2, chess.G2, chess.F2, chess.F1}
    for q in chess.SquareSet(chess.BB_KING_ATTACKS[k]):
        own = x.piece_at(q)
        by = [f"{chess.piece_name(y.piece_type_at(a))} on {chess.square_name(a)}" for a in y.attackers(chess.BLACK, q)]
        why = f"his own {chess.piece_name(own.piece_type)} stands there" if own and own.color else "attacked by the " + ", ".join(by)
        print("  %s closed: %s%s" % (chess.square_name(q), why, "; marked with a cross" if q in crossed else ""))
        assert (own and own.color) or by
        assert q in crossed


def captions():
    """every line: how long it stands perfectly still, its margins, the space between its letters; both squares of every move in the picture"""
    from draw import GAP, font, line, more, width
    still = {}
    for i in range(P.NF):
        b = P.b_of((i + .5) / P.FPS)
        moving = any(cut - before * .55 < b < cut + after * .45 for cut, before, after in R.DIVES)
        for scene, r in (("hook", P.HOOK), ("father", P.FATHER), ("board", (P.FATHER[1], P.DARK[0])), ("dark", P.DARK), ("last", P.LAST)):
            if r[0] <= b < r[1]:
                for s, x, y, size, col, vx, e in R.words(scene, b):
                    tr = -.03 if scene == "last" and size < 60 else -.058
                    x1 = x + width(s, size, 700 if tr == -.03 else 800, tr)
                    covered = any(q[0] <= b < q[3] and q[6][-3:] != "top" for q in R.EVENTS) and scene == "board"
                    if abs(vx) < 2 and abs(x - round(x / 1) * 1) < 2 and e > .9 and not moving and not covered and x >= 60 and x1 <= P.W - 60 and y - .75 * size > 60:
                        still[s] = still.get(s, 0) + 1
    bad = 0
    for sc, b0, b1, _, lines in R.SCRIPT:
        need = 2.0 if len(lines) > 2 else 1.5
        t = min(still.get(q[0], 0) for q in lines) / P.FPS          # all lines together: the last one to arrive counts
        ok = t >= need
        bad += not ok
        print("  %-52s %5.2f-%5.2f s  still %.2f s%s" % (" / ".join(q[0] for q in lines), max(0, P.t_of(max(0, b0))), P.t_of(b1), t, "" if ok else "  <-- TOO SHORT"))
        for q in lines:
            for a, c in zip(q[0], q[0][1:]):
                assert a == " " or c == " " or more(a + c, 800, -.058) >= 0
    assert not bad
    end = [q for q in R.SCRIPT if q[0] == "last"][1]
    n = sum(len(q[0].split()) for q in end[4])
    print("  closing text: %d words; from \"white resigned.\" to the end %.2f s" % (n, P.DUR - P.t_of(P.C1)))
    top = 612 - .30 * P.SQ                              # the highest piece on the first rank (the king) reaches this row
    for q in R.SCRIPT:
        for w, x, y, size, *_ in q[4]:
            if q[0] in ("board", "dark"):
                assert y + (.215 * R.fit(w, size) if set(w) & set("pqgyj") else 0) < top, (w, "touches the pieces")
    assert n <= 10 and P.DUR - P.t_of(P.C1) <= 5
    board = [q for q in R.SCRIPT if q[0] == "board"]
    for q in board:
        n = sum(q[1] <= m["land"] < q[2] for m in P.game()[0])
        assert n >= 2 or q[1] > P.KEY, "more than one caption per two moves"
    sh = R.Show.__new__(R.Show)
    sh.b = BD.Board.__new__(BD.Board)
    sh.b.moves, _ = P.game()
    sh.b.t = [P.t_of(m["land"]) for m in sh.b.moves]
    for m, t in zip(sh.b.moves, sh.b.t):                # both squares, whole, while the piece travels and when it lands
        for q in (t, t - .10):
            c = sh.cam(P.b_of(q))
            for k in (m["a"], m["b"]):
                x, y = BD.X0 + BD.cell(k)[0] * BD.SQ, BD.Y0 + BD.cell(k)[1] * BD.SQ
                z = [c.pt(x + u, y + v) for u in (0, BD.SQ) for v in (0, BD.SQ)]
                assert all(-6 < X < P.W + 6 and 0 < Y < P.H for X, Y in z), (m["san"], chess.square_name(k), z)
    run = best = 0
    for i in range(int(P.f_of(P.FATHER[1])), int(P.f_of(P.DARK[0] - .3))):
        run = run + 1 if sh.cam(P.b_of((i + .5) / P.FPS)).z > 1.13 else 0
        best = max(best, run)
    print("  both squares of all %d moves are inside the picture; longest time without the whole board %.2f s" % (len(sh.b.t), best / P.FPS))
    assert best / P.FPS <= 1.8
    for what, a, z in (("the position in which White resigned", P.HOLD, P.DARK[0] - R.DIVES[2][1]), ("the mate that was not played", P.GHOST[1] + .37, P.C1 - R.DIVES[3][1])):
        c = [sh.cam(P.b_of((i + .5) / P.FPS)).mat() for i in range(int(np.ceil(P.f_of(a))), int(P.f_of(z)))]
        w = max(np.abs((q - c[0]) @ [x, y, 1]).max() for q in c for x in (40, 1016) for y in (612, 1588))
        t = P.t_of(z) - P.t_of(a)
        print("  %s stands on the whole board for %.2f s, the camera moves %.2f px" % (what, t, w))
        assert t >= 2.0 and w < .5


def files():
    import pyloudnorm as pyln
    from engine2 import audio as A
    for n, f in F.items():
        q = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True)
        p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(f)], capture_output=True, text=True).stdout)
        print("%s: %.1f MB, decode errors %d |" % (n, f.stat().st_size / 1e6, len(q.stderr.splitlines())),
              " | ".join(" ".join(str(s.get(k, "")) for k in ("codec_name", "width", "height", "r_frame_rate", "nb_frames", "duration", "color_space")) for s in p["streams"]))
        assert not q.stderr and f.stat().st_size < 60e6
    k = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=pts_time,size", "-of", "csv=p=0", str(F["song"])], capture_output=True, text=True).stdout.split()
    k = np.array([[float(v) for v in x.strip(",").split(",")[:2]] for x in k])
    k = k[np.argsort(k[:, 0]), 1] / 1000
    print("  kB per frame: median %.0f, last ten %s" % (np.median(k), k[-10:].round().astype(int)))
    pcm = lambda f, *a: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", *a, "-i", str(f), "-vn", "-ar", "48000", "-ac", "2", "-f", "f32le", "-"], capture_output=True).stdout, np.float32).reshape(-1, 2).astype(np.float64)
    mix = pcm(F["song"])
    src = pcm(P.SONG)
    for t0 in (0.5, 9, 18, 27, 36, 41.5):
        a = mix[int(t0 * 48000):int((t0 + 2) * 48000)].mean(1)
        c0 = int((P.SONG_IN + t0) * 48000)
        best = max((float(np.dot(a, src[c0 + o:c0 + o + len(a)].mean(1))), o) for o in range(-400, 401))
        s = src[c0 + best[1]:c0 + best[1] + len(a)].mean(1)
        g = np.dot(a, s) / np.dot(s, s)
        print("  song at %4.1f s: offset %+.2f ms, gain %.2f dB, rest %.0f dB" % (t0, best[1] / 48, 20 * np.log10(g), 20 * np.log10(np.std(a - g * s) / np.std(a))))
    print("  song version: %.2f LUFS, true peak %.2f dBTP | sfx version: true peak %.2f dBTP" % (pyln.Meter(48000).integrated_loudness(mix), A._true_peak_db(mix), A._true_peak_db(pcm(F["sfx"]))))
    assert A._true_peak_db(mix) <= -1


def pictures():
    import cv2
    w, h = 270, 480
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(F["song"]), "-vf", f"scale={w}:{h}:flags=area+accurate_rnd+full_chroma_int", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], capture_output=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    assert len(v) == P.NF
    d = lambda a, b: float(np.abs(v[a].astype(np.float32) - v[b].astype(np.float32)).mean())
    print("frames: %d | loop: last against first %.2f grey levels (first against second %.2f)" % (len(v), d(-1, 0), d(0, 1)))
    m = np.array([d(i, i + 1) for i in range(len(v) - 1)])
    print("picture change per frame: median %.2f, still frames (< 0.4): %d" % (np.median(m), int((m < .4).sum())))
    game, _ = P.game()
    cells = []
    for q in game:
        c = v[min(P.NF - 1, int(np.ceil(P.f_of(q["land"]) - .5)) + 1)].copy()
        cv2.putText(c, P.label(q), (8, 470), cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 0, 220), 2, cv2.LINE_AA)
        cells.append(c)
    while len(cells) % 12:
        cells.append(np.zeros_like(cells[0]))
    cv2.imwrite(str(P.BUILD / "stills/check_moves.png"), np.vstack([np.hstack(cells[k:k + 12]) for k in range(0, len(cells), 12)]))
    pick = np.linspace(0, P.NF - 1, 40).astype(int)
    cv2.imwrite(str(P.BUILD / "stills/check_sheet.png"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))


if __name__ == "__main__":
    b_, bd = moves()
    beats(b_)
    engine(bd)
    captions()
    if "final" in sys.argv:
        files()
        pictures()
