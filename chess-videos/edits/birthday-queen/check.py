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
    print("moves: %d plies legal, %d shown (from 34.Nb5, none left out), shown position = PGN after every ply; result %s, final %s" % (n + 1, len(b.moves), game.headers["Result"], bd.fen()))
    assert bd.fen() == b.final.fen() and n + 1 == 99 and len(b.moves) == 33
    return b, bd


def beats(b):
    """every landing against the onsets measured in the song"""
    import beats as BT
    A, o, _ = BT.onsets()
    print("landings (frame = first frame that shows the piece on its square):")
    prev, bad = None, 0
    for what, k in [(P.label(m), m["land"]) for m in b.moves] + [("50...gxh6 (not played)", P.GHOST[0]), ("51.Rxf7# (not played)", P.GHOST[1]), ("black king falls", P.KNOCK)]:
        t = P.t_of(k)
        f = next(i for i in range(P.NF) if P.b_of((i + .5) / P.FPS) >= k)
        song = P.SONG_IN + f / P.FPS               # when this frame comes on
        q, st = BT.nearest(A, o, P.SONG_IN + t, .05)
        _, half = BT.nearest(A, o, P.SONG_IN + t + P.T / 2, .05)
        e = 1000 * (song - q)
        gap = "" if prev is None or t < prev else "%.2f s" % (t - prev)
        ok = abs(e) <= 33.4 and k == int(k) and st > 3          # a whole beat of the measured grid with a clear onset of its own; the phase of the grid is tested below
        bad += not ok
        print("  %-24s beat %2d  film %6.3f s  frame %4d  onset %.3f s  error %+3.0f ms  strength %4.1f (half beat %3.1f)  %s%s" % (what, k, t, f, q, e, st, half, gap, "" if ok else "  <-- CHECK"))
        prev = t
    on, off = (np.mean([BT.nearest(A, o, q + d * P.T, .05)[1] for q in P.BEATS[:108]]) for d in (0, .5))
    print("  mean strength on the 108 beats %.1f, half-way between them %.1f" % (on, off))
    assert on > 1.6 * off                               # the grid sits on the beats, not on the off-beats
    all_ = sorted(((BT.nearest(A, o, q, .05)[1], k) for k, q in enumerate(P.BEATS[:109])), reverse=True)
    print("  strongest blows of the stretch (strength, beat):", [(round(q, 1), k) for q, k in all_[:5]])
    assert all_[0][1] == P.KEY
    d = np.diff([P.t_of(m["land"]) for m in b.moves])
    print("  shortest time between two moves %.3f s; flagged: %d" % (d.min(), bad))
    assert d.min() >= .5 and not bad
    end = P.SONG_IN + P.DUR
    print("  song %.3f-%.3f s; last blow at %.3f s (first beat of four new bars) = %.2f s before the end of the film" % (P.SONG_IN, end, P.BEATS[108], end - P.BEATS[108]))


def engine(bd):
    old = bd.copy()
    while old.fullmove_number > 34 or old.turn != chess.WHITE:
        old.pop()
    before = bd.copy()
    before.pop()
    # "he gave his queen" / "if black takes her: mate."
    replies = list(bd.legal_moves)
    print("after 50.Qh6+ Black is in check and has %d legal moves:" % len(replies), [bd.san(m) for m in replies])
    assert bd.is_check() and len(replies) == 2 and all(bd.is_capture(m) and m.to_square == chess.H6 and bd.piece_at(chess.H6) == chess.Piece.from_symbol("Q") for m in replies)
    for a, c in (("Kxh6", "Rh8"), ("gxh6", "Rxf7")):
        x = bd.copy()
        x.push_san(a)
        x.push_san(c)
        assert x.is_checkmate()
        print("  given: the queen; back: mate at once, 50...%s 51.%s# is mate: %s   %s" % (a, c, x.is_checkmate(), x.fen()))
    k = x.king(chess.BLACK)                              # the line that is shown: 50...gxh6 51.Rxf7#
    print("  shown: 50...gxh6 51.Rxf7#, king on %s, checked by %s" % (chess.square_name(k), [chess.square_name(s) for s in x.checkers()]))
    y, closed = x.copy(), []
    y.remove_piece_at(k)
    for s in chess.SquareSet(chess.BB_KING_ATTACKS[k]):
        own, by = x.color_at(s) == chess.BLACK, [chess.square_name(q) + " " + chess.piece_name(y.piece_type_at(q)) for q in y.attackers(chess.WHITE, s)]
        print("    %s closed: %s" % (chess.square_name(s), "his own " + chess.piece_name(x.piece_type_at(s)) if own else "covered by " + ", ".join(by)))
        assert own or by
        closed.append(s)
    assert set(closed) == set(BD.FLIGHT)
    # "black gave a rook for a knight and two pawns"
    b, took = old.copy(), []
    for m in P.game()[0][:6]:
        q = b.parse_san(m["san"])
        if b.is_capture(q):
            took.append((m["ply"] % 2, "%s takes a %s" % (P.label(m), chess.piece_name(b.piece_type_at(q.to_square)))))
        b.push(q)
    print("captures 34 to 36:", "; ".join(t[1] for t in took))
    assert sorted(t[1].split()[-1] for t in took if t[0] == 1) == ["knight", "pawn", "pawn"] and [t[1].split()[-1] for t in took if t[0] == 0] == ["rook"]
    # "one more move and he was lost": the threat after 48...Qf2
    t = before.copy()
    t.pop(); t.pop()
    assert t.move_stack[-1].uci()[2:] == "f2"
    t.push(chess.Move.null())
    th = [t.san(m) for m in t.legal_moves if (lambda z: z.is_checkmate())((lambda z: (z.push(m), z)[1])(t.copy()))]
    print("after 48...Qf2, if White passed, Black would have:", th)
    assert th == ["Qg2#"]
    # "a small pawn stepped up": 39.h4-h5; it closes g6 in the mate
    m = P.game()[0][10]
    assert m["san"] == "h5" and m["piece"] == "P" and chess.square_name(m["a"]) == "h4"
    # "a draw was enough for him", "black had to win": 2 draws and a win before this game: 2-1 in a match of four; 40...Ra2 to 42.Rd3 repeats, 42...Ra7 leaves
    seen = [m["after"] for m in P.game()[0]]
    print("position after 42.Rd3 = after 40.Rd3:", seen[16] == seen[12], "| 42...Ra7 leaves it")
    assert seen[16] == seen[12]
    f = [m["after"] for m in P.game()[0]][24]
    print("rooks after 46.Rc1:", sorted(chess.square_name(s) for s, p in f.items() if p == "R"), "- they come to c8 (49.Rc8+) and to f7 (51.Rxf7#)")
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure({"Threads": 1, "Hash": 128})
    print("Stockfish after 50.Qh6+:", e.analyse(bd, chess.engine.Limit(depth=16))["score"].white(), "| before it:", e.analyse(before, chess.engine.Limit(depth=20))["score"].white())
    e.quit()


def captions():
    """every line: how long it stands perfectly still, its margins, the space between its letters; both squares of every move in the picture"""
    from draw import GAP, font, line, more, width
    still = {}
    for i in range(P.NF):
        b = P.b_of((i + .5) / P.FPS)
        moving = any(cut - before * .55 < b < cut + after * .45 for cut, before, after in R.DIVES)
        for scene, r in (("hook", P.HOOK), ("sister", P.SISTER), ("board", (P.SISTER[1], P.DARK[0])), ("dark", P.DARK), ("fallen", P.FALLEN), ("last", P.LAST)):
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
        for q in lines:                                 # ink of every line on its own: white columns or slanted gaps between all letters, measured as separate shapes
            import cv2
            n = R.fit(q[0], q[3])
            if n < 60:
                continue
            m = line(q[0], n)[0]
            g = GAP * n
            parts = cv2.connectedComponents((cv2.dilate(m, np.ones((3, 3))) > .35).astype(np.uint8))[0] - 1
            want = sum(2 if c in "i:" else 0 if c == " " else 1 for c in q[0])
            assert parts == want and g >= 3, (q[0], parts, want, g)
    assert not bad
    end = [q for q in R.SCRIPT if q[0] == "last"][0]
    n = sum(len(q[0].split()) for q in end[4])
    print("  closing text: %d words; from \"black resigned.\" to the end %.2f s" % (n, P.DUR - P.t_of(P.C1)))
    assert n <= 10 and P.DUR - P.t_of(P.C1) <= 5
    board = [q for q in R.SCRIPT if q[0] == "board"]
    for q in board:
        n = sum(q[1] <= m["land"] < q[2] for m in P.game()[0])
        assert n >= 2 or q[1] <= P.KEY < q[2], "more than one caption per two moves"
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
    for i in range(int(P.f_of(P.SISTER[1])), int(P.f_of(P.KEY))):
        run = run + 1 if sh.cam(P.b_of((i + .5) / P.FPS)).z > 1.13 else 0
        best = max(best, run)
    f0, f1 = (next(i for i in range(P.NF) if P.b_of((i + .5) / P.FPS) >= q) for q in (P.GHOST[1] + .40 + .16 * 4 + .15, P.C1 - R.DIVES[3][1] * .55))
    cams = {tuple(np.round(sh.cam(P.b_of((i + .5) / P.FPS)).mat().ravel(), 6)) for i in range(f0, f1)}
    print("  mate picture with every mark drawn: %.2f s, camera positions in it: %d; from the mating move to the cut %.2f s" % ((f1 - f0) / P.FPS, len(cams), P.t_of(P.C1) - P.t_of(P.GHOST[1])))
    assert len(cams) == 1 and f1 - f0 >= 60
    top = min(sh.cam(90).pt(*BD.sq_xy(s))[1] - 1.02 * BD.PX for s in (chess.C8, chess.H7))
    print("  highest piece reaches up to y = %d, the lowest caption line stands on y = 540" % top)
    assert top > 540 - 6
    print("  both squares of all %d moves are inside the picture; longest time without the whole board %.2f s" % (len(sh.b.t), best / P.FPS))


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
    for t0 in (0.5, 9, 18, 27, 36, 41):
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
