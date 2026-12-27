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
    print("moves: %d plies legal, %d shown (from 18.Nb5 to the mate, none left out), shown position = PGN after every ply; result %s, final %s" % (n + 1, len(b.moves), game.headers["Result"], bd.fen()))
    assert bd.fen() == b.final.fen() and n + 1 == 78 and len(b.moves) == 44 and bd.is_checkmate()
    return b, bd


def beats(b):
    """every landing against the onsets measured in the song"""
    import beats as BT
    A, o, _ = BT.onsets()
    print("landings (frame = first frame that shows the piece on its square):")
    prev, bad, on, off = None, 0, [], []
    for what, k in [(P.label(m), m["land"]) for m in b.moves] + [("rook of picture 1 falls", P.FALL), ("cut to the last picture", int(P.C2))]:
        t = P.t_of(k)
        f = next(i for i in range(P.NF) if P.b_of((i + .5) / P.FPS) >= k)
        song = P.SONG_IN + f / P.FPS               # when this frame comes on
        q, st = BT.nearest(A, o, P.SONG_IN + t, .05)
        _, half = BT.nearest(A, o, P.SONG_IN + t + P.T / 2, .05)
        e = 1000 * (song - q)
        gap = "" if prev is None or t < prev else "%.2f s" % (t - prev)
        ok = abs(e) <= 33.4 and k == int(k) and st > 3
        on.append(st)
        off.append(half)
        bad += not ok
        print("  %-24s beat %2d  film %6.3f s  frame %4d  onset %.3f s  error %+3.0f ms  strength %4.1f (half beat %3.1f)  %s%s" % (what, k, t, f, q, e, st, half, gap, "" if ok else "  <-- CHECK"))
        prev = t
    all_ = sorted(((BT.nearest(A, o, q, .05)[1], k) for k, q in enumerate(P.BEATS[:65])), reverse=True)
    print("  strongest blows of the stretch (strength, beat):", [(round(q, 1), k) for q, k in all_[:6]])
    st = dict((k, q) for q, k in all_)
    print("  first rook %.1f, second rook %.1f, mate %.1f; median %.1f" % (st[P.KEY], st[P.GIFT], st[P.MATE], np.median(list(st.values()))))
    assert st[P.KEY] == max(st[m["land"]] for m in b.moves if m["land"] >= 25)            # the first rook falls on the strongest blow from beat 25 to the mate
    print("  on the beat / half a beat later, mean strength: %.1f / %.1f" % (np.mean(on), np.mean(off)))
    assert np.mean(on) > 2 * np.mean(off)
    d = np.diff([P.t_of(m["land"]) for m in b.moves])
    print("  shortest time between two moves %.3f s; flagged: %d" % (d.min(), bad))
    assert d.min() >= .5 and not bad
    end = P.SONG_IN + P.DUR
    print("  song %.3f-%.3f s; last stroke at %.3f s = %.2f s before the end of the film; the file itself ends at 54.75 s" % (P.SONG_IN, end, P.BEATS[64], end - P.BEATS[64]))


def engine(bd):
    """what was given and what came back, the walk of the king, the mate"""
    b, val = chess.pgn.read_game(open(P.PGN)).board(), {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
    bal = lambda q: sum(val[p.piece_type] * (1 if p.color == chess.BLACK else -1) for p in q.piece_map().values())
    lost, walk, start, ev = [], [], None, {}
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure({"Threads": 1, "Hash": 128})
    print("captures and material for Black (pawn 1, knight and bishop 3, rook 5, queen 9):")
    for n, m in enumerate(chess.pgn.read_game(open(P.PGN)).mainline_moves()):
        name, c, legal = P.label(dict(ply=n, san=b.san(m))), b.piece_at(m.to_square), b.legal_moves.count()
        if n == 59:                                     # 30...hxg3 leaves the rook on f1 to be taken; 30...Rxd1 was possible
            assert b.piece_at(chess.F1).symbol() == "r" and b.parse_san("Rxd1") in b.legal_moves
        if b.piece_type_at(m.from_square) == chess.KING and n >= 54:
            walk.append((name, legal, b.is_check()))
        if n == 75:
            assert name == "38...Ne4+"
        if n == 74:
            assert name == "38.Kxf6" and legal == 1     # he must take the rook
        b.push(m)
        if c and n >= P.SKIP:
            print("  %-10s takes a %s %-6s -> %+d" % (name, "white" if c.color else "black", chess.piece_name(c.piece_type), bal(b)))
            if c.color == chess.BLACK and n >= 54:
                lost.append(chess.piece_name(c.piece_type))
        if n in (53, 59, 73):
            ev[name] = str(e.analyse(b, chess.engine.Limit(depth=20))["score"].black())
    e.quit()
    print("  Black pieces taken from 28.Rxd7 on:", lost, "| Stockfish for Black:", ev, "| at the end Black is", bal(b), "behind and has no rook left:", not b.pieces(chess.ROOK, chess.BLACK))
    assert lost == ["bishop", "rook", "rook"] and not b.pieces(chess.ROOK, chess.BLACK) and bal(b) == -9
    assert ev["37...Rf6+"].startswith("#+")
    print("king moves (legal moves he had, in check):", walk)
    assert all(q[2] for q in walk) and [q[0].split(".")[-1].strip("Kx") for q in walk] == ["g2", "h3", "g4", "f5", "g6", "f6", "g6"]
    k = b.king(chess.WHITE)
    print("MATE:", b.is_checkmate(), b.fen(), "| king", chess.square_name(k), "| checkers", [b.piece_at(s).symbol() + chess.square_name(s) for s in b.checkers()])
    x = b.copy()
    x.remove_piece_at(k)
    near = list(chess.SquareSet(chess.BB_KING_ATTACKS[k]))
    for s in near:
        by = [chess.piece_name(x.piece_type_at(q)) + " " + chess.square_name(q) for q in x.attackers(chess.BLACK, s)]
        print("   %s  %-22s closed by %s" % (chess.square_name(s), "empty" if b.piece_at(s) is None else "black " + chess.piece_name(b.piece_type_at(s)), ", ".join(by)))
        assert by
    assert b.is_checkmate() and set(near) == set(BD.FLIGHT)
    from datetime import date
    born, day = date(1987, 12, 9), date(2015, 8, 29)
    print("age in May 1995:", 1995 - 1987 - 1, "| May 1995 to 29 August 2015: 20 years | age on the day of the game:", (day.year - born.year) - ((day.month, day.day) < (born.month, born.day)))


def captions():
    """every line: how long it stands perfectly still, its margins, the space between its letters; both squares of every move in the picture"""
    from draw import GAP, font, line, more, width
    still = {}
    for i in range(P.NF):
        b = P.b_of((i + .5) / P.FPS)
        moving = any(cut - before * .55 < b < cut + after * .45 for cut, before, after in R.DIVES)
        for scene, r in (("hook", P.HOOK), ("team", P.TEAM), ("board", P.BOARD), ("last", P.LAST)):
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
    end = [q for q in R.SCRIPT if q[0] == "last"][0]
    n = 1 + sum(len(q[0].split()) for q in end[4])
    print("  closing text (with \"mate.\"): %d words; from the mate to the end %.2f s" % (n, P.DUR - P.t_of(P.MATE)))
    assert n <= 10 and P.DUR - P.t_of(P.MATE) <= 5
    board = [q for q in R.SCRIPT if q[0] == "board"]
    for q in board[:-1]:
        n = sum(q[1] <= m["land"] < q[2] for m in P.game()[0])
        assert n >= 2, "more than one caption per two moves"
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
    for i in range(int(P.f_of(P.TEAM[1])), int(P.f_of(P.C2))):
        run = run + 1 if sh.cam(P.b_of((i + .5) / P.FPS)).z > 1.13 else 0
        best = max(best, run)
    assert best / P.FPS <= 1.8
    a = [sh.cam(P.b_of((i + .5) / P.FPS)).mat() for i in range(P.NF)]           # the mate: camera, light and crosses at rest
    f0 = next(i for i in range(int(P.f_of(P.MATE)), P.NF) if np.abs(a[i] - a[int(P.f_of(P.C2)) - 1]).max() < .02 and i / P.FPS > P.t_of(P.MATE) + .04 + .025 * len(BD.FLIGHT) + .05)
    f1 = next(i for i in range(f0, P.NF) if P.b_of((i + .5) / P.FPS) >= P.C2)
    c = sh.cam(P.C2 - .1)
    print("  final position: whole board, straight, perfectly still for %.2f s (frames %d-%d), zoom %.3f, edges x %.0f-%.0f, y %.0f-%.0f; word \"mate.\" ends at y 520" % ((f1 - f0) / P.FPS, f0, f1 - 1, c.z, *c.pt(BD.X0, 0)[:1], *c.pt(BD.X0 + 8 * BD.SQ, 0)[:1], c.pt(0, BD.Y0)[1], c.pt(0, BD.Y0 + 8 * BD.SQ)[1]))
    assert (f1 - f0) / P.FPS >= 2.0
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
    for t0 in (0.5, 8, 16, 24, 30, 35):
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
