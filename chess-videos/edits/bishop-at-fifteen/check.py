"""Checks on the edit and the finished files: moves, final position, the line after the game, beats, captions, sound, decoding, loop.

check.py            before a render (moves, engine, timing, captions)
check.py final      the files in edits/private and edits/out as well, plus a sheet with one frame after every move"""
import json
import math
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
    game = P.pgn()
    b = BD.Board.__new__(BD.Board)
    b.moves, b.final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    bd, all_ = game.board(), list(game.mainline_moves())
    for n, mv in enumerate(all_):
        assert mv in bd.legal_moves
        i = n - P.SKIP
        if i == 0:
            assert b.moves[0]["before"] == {s: p.symbol() for s, p in bd.piece_map().items()}
        bd.push(mv)
        if not 0 <= i < len(b.moves):
            continue
        want = {s: p.symbol() for s, p in bd.piece_map().items()}
        pos, k, u = b.state(b.t[i] + .001)              # what the renderer puts on the squares right after the landing
        assert pos == want and k is None, (i, mv)
        if i + 1 < len(b.moves):
            assert b.t[i + 1] - b.dur(i + 1) > b.t[i], (i, "next move starts before this one lands")
    print("moves: %d plies legal, %d shown (3...cxd4 to 12.Qxd8, none left out), shown position = PGN after every ply; result %s, end %s" % (len(all_), len(b.moves), game.headers["Result"], bd.fen()))
    assert len(all_) == 83 and len(b.moves) == 18 and game.headers["Result"] == "1-0" and bd.turn == chess.BLACK and not bd.is_game_over()
    later = sum(1 for n in range(len(all_)) if n >= P.LASTPLY and n % 2)
    print("moves of Black after 12.Qxd8: %d; the game ends with White's move %d" % (later, len(all_) // 2 + 1))
    assert later == 30 and len(all_) // 2 + 1 == 42
    return b, bd


def beats(b):
    """every landing against the onsets measured in the song"""
    import beats as BT
    A, o, y = BT.onsets()
    print("landings (frame = first frame that shows the piece on its square):")
    prev, bad = None, 0
    L = [(P.label(m), m["land"]) for m in b.moves[:P.TRAP + 1]] + [(P.label(m) + " (not played)", m["land"]) for m in P.ghost()[0]] + [(P.label(m), m["land"]) for m in b.moves[P.TRAP + 1:]]
    for what, k in L + [("the bishop falls", P.DROP), ("the black king falls", P.FALL)]:
        t = P.t_of(k)
        f = next(i for i in range(P.NF) if P.b_of((i + .5) / P.FPS) >= k)
        song = P.SONG_IN + f / P.FPS               # when this frame comes on
        q, st = BT.nearest(A, o, P.SONG_IN + t, .05)
        off = max(BT.nearest(A, o, P.SONG_IN + t + d * P.T, .05)[1] for d in (-1, 1))             # the off-beats: the odd beats, 0.43 s before and after
        e = 1000 * (song - q)
        gap = "" if prev is None or t < prev else "%.2f s" % (t - prev)
        ok = abs(e) <= 33.4 and k % 2 == 0 and st > off
        bad += not ok
        print("  %-24s beat %3d  film %6.3f s  frame %4d  onset %.3f s  error %+3.0f ms  strength %4.1f (off-beats beside it %3.1f)  %s%s" % (what, k, t, f, q, e, st, off, gap, "" if ok else "  <-- CHECK"))
        prev = t
    att = sorted(((float(BT.attack(A, y, P.BEATS[k])[0]), k) for k in range(4, 105, 4)), reverse=True)
    print("  strokes that break in hardest (dB above the 0.09 s before, beat):", [(round(q, 1), k) for q, k in att[:5]])
    assert att[0][1] == P.KEY
    d = [round(P.t_of(v) - P.t_of(u), 3) for (_, u), (_, v) in zip(L, L[1:])]
    print("  shortest time between two moves %.3f s; flagged: %d" % (min(d), bad))
    assert min(d) >= .5 and not bad
    end = P.SONG_IN + P.DUR
    print("  song %.3f-%.3f s; last heavy stroke at %.3f s, last light one %.3f s, section ends %.3f s, film ends %.2f s later" % (P.SONG_IN, end, P.BEATS[104], P.BEATS[106], P.BEATS[108], end - P.BEATS[108]))


def engine(bd):
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure({"Threads": 1, "Hash": 128})
    sc = lambda b, d=20: e.analyse(b, chess.engine.Limit(depth=d))["score"].white()
    g = P.pgn()
    b, bal = g.board(), []
    val = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
    for n, m in enumerate(list(g.mainline_moves())[:P.LASTPLY]):
        name = P.label(dict(ply=n, san=b.san(m)))
        if b.is_capture(m):
            bal.append("%s takes a %s" % (name, chess.piece_name(b.piece_type_at(m.to_square))))
        b.push(m)
        if name == "7.Bc4":
            assert chess.F7 in b.attacks(chess.C4)
        if name == "8...Na5":                           # "a knight attacked it."
            assert b.piece_at(chess.B3).symbol() == "B" and chess.B3 in b.attacks(chess.A5)
        if name == "11.Ne6":
            q = [x for x in b.legal_moves if x.from_square == chess.D8]
            print("after 11.Ne6 the black queen is attacked by", [chess.square_name(s) for s in b.attackers(chess.WHITE, chess.D8)], "and can go to",
                  {chess.square_name(x.to_square): "taken by the %s on %s" % (chess.piece_name(b.piece_type_at(s)), chess.square_name(s)) for x in q for s in b.attackers(chess.WHITE, x.to_square)})
            assert {(x.to_square) for x in q} == {chess.C7, chess.B6} and list(b.attackers(chess.WHITE, chess.C7)) == [chess.E6] and list(b.attackers(chess.WHITE, chess.B6)) == [chess.E3]
            assert [a for a, _ in BD.Board.TRAPPED] == [chess.E6, chess.E6, chess.E3]
            r = e.analyse(b, chess.engine.Limit(depth=18), multipv=6)
            print("  best answers:", [(b.san(x["pv"][0]), str(x["score"].white())) for x in r])
            assert all(x["score"].white().score(mate_score=9999) > 350 for x in r)
    print("captures:", "; ".join(bal))
    assert [q.split()[-1] for q in bal] == ["pawn", "pawn", "pawn", "bishop", "knight", "queen"]
    print("  he gave a bishop and a knight, he took a pawn (f7) and the queen; Stockfish after 12.Qxd8: %s" % sc(b))
    assert sc(b).score() > 350
    x = P.ghost()[1]
    y = x.copy()
    y.pop()
    print("not played: after 11...Kxe6 12.Qd5+ the only legal move is", [y.san(m) for m in y.legal_moves], "; then Stockfish:", sc(x, 26))
    assert y.legal_moves.count() == 1 and y.is_check() and sc(x, 26) == chess.engine.Mate(5)
    e.quit()


def still():
    """longest times the camera, the board and every piece stand still on the whole board (no caption reaches the board)"""
    sh = R.Show.__new__(R.Show)
    sh.b = BD.Board.__new__(BD.Board)
    sh.b.moves, _ = P.game()
    sh.b.t = [P.t_of(m["land"]) for m in sh.b.moves]
    for what, b0, b1 in (("the trapped queen, all marks drawn", P.MARKS[2] + .7, P.DARK[0]), ("not played: the king on f5", P.GHOST[2] + .3, P.DARK[1] - .7), ("after 12.Qxd8", P.LAND[P.TAKE], P.KING[0] - .65)):
        ref, run, best = None, 0, 0
        for i in range(math.ceil(P.f_of(b0)), int(P.f_of(b1))):
            c = sh.cam(P.b_of((i + .5) / P.FPS)).mat()
            pt = np.array([(c @ [x, y, 1])[:2] for x, y in ((P.BX, P.BY), (P.BX + 8 * P.SQ, P.BY + 8 * P.SQ))])
            assert pt.min() > 0 and pt[:, 0].max() < P.W
            run = run + 1 if ref is not None and np.abs(pt - ref).max() < .15 else 0
            ref, best = pt, max(best, run)
        print("  still on the whole board: %-36s %.2f s" % (what, best / P.FPS))
        assert best / P.FPS >= 2.0


def captions():
    """every line: how long it stands perfectly still, its margins, the space between its letters; both squares of every move in the picture"""
    from draw import line, more, width
    st = {}
    for i in range(P.NF):
        b = P.b_of((i + .5) / P.FPS)
        moving = any(cut - before * .55 < b < cut + after * .45 for cut, before, after in R.DIVES)
        for scene, r in (("hook", P.HOOK), ("alone", P.ALONE), ("board", (P.ALONE[1], P.DARK[0])), ("dark", (P.DARK[0] + .5, P.DARK[1] - .5)), ("board", (P.DARK[1], P.KING[0])), ("king", (P.KING[0], P.SUN)), ("last", (P.SUN, P.KING[1]))):
            if r[0] <= b < r[1]:
                for s, x, y, size, col, vx, e in R.words(scene, b):
                    tr = -.03 if scene == "last" and size < 60 else -.058
                    x1 = x + width(s, size, 700 if tr == -.03 else 800, tr)
                    if abs(vx) < 2 and abs(x - round(x)) < 2 and e > .9 and not moving and x >= 60 and x1 <= P.W - 60 and y - .75 * size > 60:
                        st[s] = st.get(s, 0) + 1
    bad = 0
    for sc, b0, b1, _, lines in R.SCRIPT:
        need = 2.0 if len(lines) > 2 else 1.5
        t = min(st.get(q[0], 0) for q in lines) / P.FPS             # all lines together: the last one to arrive counts
        ok = t >= need
        bad += not ok
        print("  %-52s %5.2f-%5.2f s  still %.2f s%s" % (" / ".join(q[0] for q in lines), max(0, P.t_of(max(0, b0))), P.t_of(b1), t, "" if ok else "  <-- TOO SHORT"))
        for q in lines:
            for a, c in zip(q[0], q[0][1:]):
                assert a == " " or c == " " or more(a + c, 800, -.058) >= 0
            if sc in ("board", "dark"):                 # nothing reaches the heads of the pieces on the last rank
                low = q[2] + (.215 * R.fit(q[0], q[3]) if set(q[0]) & set("gpqyj") else .02 * q[3])
                assert low <= P.BY - 26, (q[0], low)
    assert not bad
    end = [q for q in R.SCRIPT if q[0] == "last"][0]
    n = sum(len(q[0].split()) for q in end[4])
    print("  closing text: %d words; from \"black resigned.\" to the end %.2f s" % (n, P.DUR - P.t_of(P.FALL)))
    assert n <= 10 and P.DUR - P.t_of(P.FALL) <= 5
    bs = sorted(q[1] for q in R.SCRIPT if q[0] in ("board", "dark"))
    print("  shortest time from one game caption to the next: %.2f s" % (min(np.diff(bs)) * P.T))
    assert min(np.diff(bs)) * P.T >= 2 * .85            # at most one caption per two moves at the speed of the opening
    sh = R.Show.__new__(R.Show)
    sh.b = BD.Board.__new__(BD.Board)
    sh.b.moves, _ = P.game()
    sh.b.t = [P.t_of(m["land"]) for m in sh.b.moves]
    for m, t in [*zip(sh.b.moves, sh.b.t), *((m, P.t_of(m["land"])) for m in P.ghost()[0])]:               # both squares, whole, while the piece travels and when it lands
        for q in (t, t - .10):
            c = sh.cam(P.b_of(q))
            for k in (m["a"], m["b"]):
                x, y = BD.X0 + BD.cell(k)[0] * BD.SQ, BD.Y0 + BD.cell(k)[1] * BD.SQ
                z = [c.pt(x + u, y + v) for u in (0, BD.SQ) for v in (0, BD.SQ)]
                assert all(-6 < X < P.W + 6 and 0 < Y < P.H for X, Y in z), (m["san"], chess.square_name(k), z)
    run = best = 0
    for i in range(int(P.f_of(P.ALONE[1])), int(P.f_of(P.KING[0]))):
        run = run + 1 if sh.cam(P.b_of((i + .5) / P.FPS)).z > 1.13 else 0
        best = max(best, run)
    print("  both squares of all %d moves are inside the picture; longest time without the whole board %.2f s" % (len(sh.b.t) + 3, best / P.FPS))
    assert best / P.FPS <= 1.8


def dates():
    from datetime import date
    born = date(1943, 3, 9)
    for what, d in (("first day of the tournament", date(1958, 12, 18)), ("last round", date(1959, 1, 4))):
        n = d.year - born.year - ((d.month, d.day) < (born.month, born.day))
        print("Fischer on the %s (%s): %d" % (what, d, n))
        assert n == 15


def files():
    import librosa
    import pyloudnorm as pyln
    from engine2 import audio as A
    for n, f in F.items():
        q = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True)
        p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(f)], capture_output=True, text=True).stdout)
        print("%s: %.1f MB, decode errors %d |" % (n, f.stat().st_size / 1e6, len(q.stderr.splitlines())),
              " | ".join(" ".join(str(s.get(k, "")) for k in ("codec_name", "width", "height", "r_frame_rate", "nb_frames", "duration", "color_space")) for s in p["streams"]))
        assert not q.stderr
    k = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=pts_time,size", "-of", "csv=p=0", str(F["song"])], capture_output=True, text=True).stdout.split()
    k = np.array([[float(v) for v in x.strip(",").split(",")[:2]] for x in k])
    k = k[np.argsort(k[:, 0]), 1] / 1000
    print("  kB per frame: median %.0f, last ten %s" % (np.median(k), k[-10:].round().astype(int)))
    pcm = lambda f, *a: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", *a, "-i", str(f), "-vn", "-ar", "48000", "-ac", "2", "-f", "f32le", "-"], capture_output=True).stdout, np.float32).reshape(-1, 2).astype(np.float64)
    mix = pcm(F["song"])
    src, _ = librosa.load(str(P.SONG), sr=48000, mono=False)
    src = src.T.astype(np.float64)
    for t0 in (0.5, 9, 18, 27, 36, 43):
        a = mix[int(t0 * 48000):int((t0 + 2) * 48000)].mean(1)
        c0 = int((P.SONG_IN + t0) * 48000)
        best = max((float(np.dot(a, src[c0 + o:c0 + o + len(a)].mean(1))), o) for o in range(-400, 401))
        s = src[c0 + best[1]:c0 + best[1] + len(a)].mean(1)
        g = np.dot(a, s) / np.dot(s, s)
        print("  song at %4.1f s: offset %+.2f ms, gain %.2f dB, rest %.0f dB" % (t0, best[1] / 48, 20 * np.log10(g), 20 * np.log10(np.std(a - g * s) / np.std(a))))
    print("  song version: %.2f LUFS, true peak %.2f dBTP | sfx version: true peak %.2f dBTP" % (pyln.Meter(48000).integrated_loudness(mix), A._true_peak_db(mix), A._true_peak_db(pcm(F["sfx"]))))
    assert A._true_peak_db(mix) <= -1 and A._true_peak_db(pcm(F["sfx"])) <= -1 and all(f.stat().st_size < 60e6 for f in F.values())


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
    cells = []
    for q in sorted(P.game()[0] + P.ghost()[0], key=lambda m: m["land"]):
        c = v[min(P.NF - 1, int(np.ceil(P.f_of(q["land"]) - .5)) + 1)].copy()
        cv2.putText(c, P.label(q), (8, 470), cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 0, 220), 2, cv2.LINE_AA)
        cells.append(c)
    while len(cells) % 7:
        cells.append(np.zeros_like(cells[0]))
    cv2.imwrite(str(P.BUILD / "stills/check_moves.png"), np.vstack([np.hstack(cells[k:k + 7]) for k in range(0, len(cells), 7)]))
    pick = np.linspace(0, P.NF - 1, 40).astype(int)
    cv2.imwrite(str(P.BUILD / "stills/check_sheet.png"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))


if __name__ == "__main__":
    b_, bd = moves()
    beats(b_)
    engine(bd)
    dates()
    still()
    captions()
    if "final" in sys.argv:
        files()
        pictures()
