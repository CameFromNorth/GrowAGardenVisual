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
import words as WD                                      # noqa: E402

SLUG = P.SLUG
F = {"song": P.ROOT / f"edits/private/{SLUG}.mp4", "silent": P.ROOT / f"edits/out/{SLUG}_silent.mp4", "sfx": P.ROOT / f"edits/out/{SLUG}_sfx.mp4"}


def moves():
    game = chess.pgn.read_game(open(P.PGN))
    b = BD.Board.__new__(BD.Board)
    b.moves, b.final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    fens, bd = [], game.board()
    want = []
    for mv in game.mainline_moves():
        assert mv in bd.legal_moves
        bd.push(mv)
        want.append({s: p.symbol() for s, p in bd.piece_map().items()})
    for i, m in enumerate(b.moves):                     # what the renderer puts on the squares right after the landing
        pos, k, u = b.state(b.t[i] + .001)
        assert pos == want[m["ply"]] and k is None, (i, m["san"])
        if i + 1 < len(b.moves):
            assert b.t[i + 1] - b.dur(i + 1) > b.t[i], (i, "next move starts before this one lands")
    assert [m["ply"] for m in b.moves] == [*range(P.FIRST, P.LASTP + 1)]
    print("moves: %d legal in the PGN; shown without a gap %s to %s; position = PGN after every ply; result %s, final %s" % (
        len(want), P.label(b.moves[0]), P.label(b.moves[-1]), game.headers["Result"], bd.fen()))
    left = (len(want) + 1) // 2 - 26
    print("  '23 moves later, black resigned.' (words only): the game ends on move %d, 1-0, no mate on the board" % ((len(want) + 1) // 2))
    assert left == 23 and game.headers["Result"] == "1-0" and not bd.is_checkmate() and bd.turn == chess.BLACK
    return b, bd


def prices(b):
    """what the words say about the pieces"""
    val = dict(p=1, n=3, b=3, r=5, q=9)
    m, X = b.moves, P.IX
    bal = lambda pos: sum((1 if p.isupper() else -1) * val.get(p.lower(), 0) for p in pos.values())
    print("captures:", [(P.label(q), q["before"][q["cap"]]) for q in m if q["cap"] is not None])
    assert bal(m[X["pawn"] - 1]["before"]) == 0 and bal(m[X["pawn"] + 2]["after"]) == -1 and m[X["pawn"]]["before"][m[X["pawn"]]["cap"]] == "P"
    print("  'he gave a pawn.': 13...dxc5 takes it; White is one pawn down after 14...Qxe5")
    assert m[X["castle"]]["san"] == "O-O"
    q = chess.Board(None)
    for sq, p in m[X["exf6"]]["after"].items():
        q.set_piece_at(sq, chess.Piece.from_symbol(p))
    assert q.is_attacked_by(chess.BLACK, chess.A4) and m[X["gone"]]["before"][chess.A4] == "Q"
    print("  'he gave his queen.': attacked by 18...b5, left there by 19.exf6 (which takes a knight), taken by 19...bxa4")
    assert m[X["back"]]["before"][chess.E6] == "q" and m[X["back"]]["san"].startswith("Bx")
    print("  'he took black's queen.': 22.Bxe6; material then %+d" % bal(m[X["back"]]["after"]))
    g = chess.pgn.read_game(open(P.PGN)).board()
    for mv in list(chess.pgn.read_game(open(P.PGN)).mainline_moves())[:47]:
        g.push(mv)
    assert {chess.D6, chess.C4} <= {x.to_square for x in g.legal_moves if g.is_capture(x)}
    print("  'he offered two more pieces.': after 24.Bc4 Black can legally take the knight on d6 or the bishop on c4")


def engine():
    g = chess.pgn.read_game(open(P.PGN))
    ml = list(g.mainline_moves())
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure({"Threads": 1, "Hash": 256})
    x = g.board()
    for mv in ml[:41]:
        x.push(mv)
    x.push_san("Qxf5")
    x.push_san("Nd6+")
    assert x.is_check() and x.is_attacked_by(chess.WHITE, chess.F5) and x.piece_at(chess.F5).symbol() == "q"
    assert not any(q.to_square == chess.D6 for q in x.legal_moves)
    z = e.analyse(x, chess.engine.Limit(depth=22))
    print("fork, not played: 21...Qxf5 22.Nd6+ hits king e8 and queen f5, the knight cannot be taken;", z["score"].white(), x.variation_san(z["pv"][:4]))
    x = g.board()
    for mv in ml[:36]:
        x.push(mv)
    a = e.analyse(x, chess.engine.Limit(depth=24))
    c = e.analyse(x, chess.engine.Limit(depth=24), root_moves=[ml[36]])
    x.push(ml[36])
    x.push(ml[37])
    d = e.analyse(x, chess.engine.Limit(depth=24))
    print("(not said on screen) best move 19 %s; 19.exf6 %s; after 19...bxa4 (queen taken) %s" % (a["score"].white(), c["score"].white(), d["score"].white()))
    assert c["score"].white().score() > -20 and d["score"].white().score() > 50
    x = g.board()
    for mv in ml:
        x.push(mv)
    z = e.analyse(x, chess.engine.Limit(depth=22))
    print("final position, black to move, resigns:", z["score"].white())
    e.quit()


def beats(b):
    """every landing against the drum hits measured in the song (beats.py)"""
    import beats as Q
    r = Q.rises(Q.song())
    clear = []
    for n in range(P.B0, 469):
        s, t, k = Q.attack(r, P.P0 + n * P.T)
        if s > .85 and k == "kick" and n % 2 == 0 and abs(t + .003 - P.P0 - n * P.T) < .02:
            clear.append((n, t + .003))                 # the detector fires 3 ms early on a test hit
    c = np.array(clear)
    print("landing table: %d clear kicks on even beats; they sit %+.1f ms from the grid on average, spread %.1f ms" % (len(c), 1000 * (c[:, 1] - P.P0 - c[:, 0] * P.T).mean(), 1000 * (c[:, 1] - P.P0 - c[:, 0] * P.T).std()))
    import scipy.signal as sg
    y = Q.song()
    lev = lambda a, z: 10 * np.log10(np.mean(y[int(a * Q.SR):int(z * Q.SR)] ** 2))
    jump = {n: lev(P.P0 + n * P.T - .005, P.P0 + n * P.T + .10) - lev(P.P0 + n * P.T - .09, P.P0 + n * P.T - .012) for n in range(P.LAND[0], P.LAND[-1] + 1, 2)}
    pair = {n: jump[n] + jump[n + 2] for n in jump if n + 2 in jump}
    print("strongest hits under the game (jump of level in dB):", ", ".join("%d %.1f" % q for q in sorted(jump.items(), key=lambda q: -q[1])[:6]))
    print("  strongest two hits in a row: beats %s" % ", ".join("%d+%d %.1f" % (n, n + 2, v) for n, v in sorted(pair.items(), key=lambda q: -q[1])[:4]))
    assert max(pair, key=pair.get) == P.KEY and P.TAKEN == P.KEY + 2
    worst = 0
    rows = [(P.label(m), m["land"]) for m in b.moves] + [("(ghost) 21...Qxf5", P.GHOST[0]), ("(ghost) 22.Nd6+", P.GHOST[1])]
    for name, n in rows:
        frame = int(np.floor(P.f_of(n) - .5)) + 1       # first frame that shows the piece on its square (frames show their middle)
        t = P.SONG_IN + frame / P.FPS                      # when that frame comes on
        own = [q for q in clear if q[0] == n]
        near = own[0][1] if own else float(np.interp(n, c[:, 0], c[:, 1]))
        e = 1000 * (t - near)
        worst = max(worst, abs(e))
        print("  %-18s beat %g  %6.2f s  frame %4d  song %.3f  %s %.3f  error %+5.1f ms" % (name, n, P.t_of(n), frame, P.SONG_IN + P.t_of(n), "kick measured at" if own else "no clear kick; between the kicks around it", near, e))
        assert n == int(n) and n % 2 == 0, "off-beat"
    gaps = np.diff([m["land"] for m in b.moves])
    print("  worst error %.1f ms; smallest gap between moves %.3f s" % (worst, gaps.min() * P.T))
    assert worst <= 33 and gaps.min() * P.T >= .5


def captions():
    """type: how long every caption stands completely still, its margins, letters that touch"""
    from draw import line
    import math
    dive = lambda b: any(c - be <= b < c + af and (((b - c + be) / be) ** 2.6 if b < c else (1 - (b - c) / af) ** 3.4) * 2.55 > .004 for c, be, af in R.DIVES)
    slip = lambda b: sum(30 * math.exp(-(b - q) / .16) for q in (P.KEY, P.BACK) if 0 <= b - q < 2)
    ends = dict(hook=(P.B0 - 1, P.C0), throne=(P.C0, P.C2), board=(P.C2, P.C5), dark=(P.C3, P.C4), last=(P.C5, P.C6))
    parts = WD.parts
    for sc, b0, b1, come, lines in WD.CAPS:
        run = best = 0
        for i in range(P.NF):
            b = P.b_of((i + .5) / P.FPS)
            ok = ends[sc][0] <= b < min(b1, ends[sc][1]) and b >= b0 and not dive(b) and slip(b) < .6
            for s, x, y, size, ink, side in lines:
                dx, al = WD.motion(b, b0, b1, come, side)
                ok = ok and abs(dx) < .5 and al > .97
            run = run + 1 if ok else 0
            best = max(best, run)
        x0, x1 = 9e9, 0
        for s, x, y, size, ink, side in WD.place(lines):
            wg, tr = 640 if size < 70 else 800, WD.track(s, size)
            m, ox, oy, w, ss = line(s, size, wg, tr)
            c = np.where(m.max(0) > .1)[0]
            x0, x1 = min(x0, x + (c[0] - ox) / ss), max(x1, x + (c[-1] - ox) / ss)
            alone = sum(parts(line(q, size, wg, tr)[0]) for q in s if q != " ")
            assert parts(m) == alone, (s, "letters touch", parts(m), alone)
        rows = len({q[2] for q in lines})
        need = 2.0 if rows >= 3 else 1.5
        print("  %-62s still %.2f s (needs %.1f)  x %4.0f-%4.0f" % (" / ".join(q[0].strip() for q in lines), best / P.FPS, need, x0, x1))
        assert best / P.FPS >= need and x0 >= 60 and x1 <= P.W - 60
    game = [q for q in WD.CAPS if q[0] == "board"][1:]
    print("  %d captions for %d moves" % (len(game) + 1, len(P.LAND)))
    end = [q for q in WD.CAPS if q[0] == "last"]
    n = sum(len(q[0].split()) for q in end[2][4])
    print("  resignation at %.2f s, film ends %.2f s later; closing text %d words" % (P.t_of(P.RESIGN), P.DUR - P.t_of(P.RESIGN), n))
    assert P.DUR - P.t_of(P.RESIGN) <= 5 and n <= 10
    sh = R.Show.__new__(R.Show)
    sh.b = BD.Board.__new__(BD.Board)
    sh.b.moves, _ = P.game()
    sh.b.t = [P.t_of(m["land"]) for m in sh.b.moves]
    lo, bad = 9e9, set()
    for i, (m, t) in enumerate(zip(sh.b.moves, sh.b.t)):          # both squares, whole, from the start of the move until just after it
        for q in (t - sh.b.dur(i), t - .1, t, t + .12):
            if P.b_of(q) < P.C4 and P.b_of(q) > P.C3 or P.b_of(q) > P.C5 - .95:
                continue
            c = sh.cam(P.b_of(q))
            for sq in (m["a"], m["b"]):
                x, y = BD.cell(sq)
                for u, v in ((0, 0), (1, 0), (0, 1), (1, 1)):
                    X, Y = c.pt(BD.X0 + (x + u) * BD.SQ, BD.Y0 + (y + v) * BD.SQ)
                    lo = min(lo, X, P.W - X, P.H - Y)
                    if min(X, P.W - X, P.H - Y) < 0:
                        bad.add((P.label(m), chess.square_name(sq), round(P.b_of(q), 2), round(X), round(Y)))
    print("  squares outside the picture:", sorted(bad) or "none")
    assert not bad
    top = min(sh.cam(P.b_of((i + .5) / P.FPS)).pt(x, BD.Y0)[1] for i in range(int(P.f_of(P.C2)), int(P.f_of(P.C5))) for x in (100, 540, 980))
    print("  both squares of every move are inside the picture (closest edge %.0f px); the board's top edge never rises above y = %.0f" % (lo, top))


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
    db = [20 * np.log10(np.sqrt(np.mean(src[int((P.SONG_IN + k) * 48000):int((P.SONG_IN + k + 1) * 48000)] ** 2)) + 1e-9) for k in range(42)]
    print("  song, RMS dBFS per second:", " ".join("%.0f" % v for v in db))
    for t0 in (0, 8, 17, 26, 33, 39):
        a = mix[int(t0 * 48000):int((t0 + 2) * 48000)].mean(1)
        c0 = int((P.SONG_IN + t0) * 48000)
        best = max((float(np.dot(a, src[c0 + o:c0 + o + len(a)].mean(1))), o) for o in range(-400, 401))
        s = src[c0 + best[1]:c0 + best[1] + len(a)].mean(1)
        g = np.dot(a, s) / np.dot(s, s)
        print("  song at %2d s: offset %+.2f ms, gain %.2f dB, rest %.0f dB" % (t0, best[1] / 48, 20 * np.log10(g), 20 * np.log10(np.std(a - g * s) / np.std(a))))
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
    lum = v[..., 1].astype(np.float32)
    print("brightest frame: mean %.0f of 255; whitest frame has %.0f %% of its pixels above 250; darkest frame mean %.0f" % (lum.mean((1, 2)).max(), 100 * (lum > 250).mean((1, 2)).max(), lum.mean((1, 2)).min()))
    assert (lum > 250).mean((1, 2)).max() < .55
    game, _ = P.game()
    cells = []
    for q in game:
        c = v[min(P.NF - 1, int(np.ceil(P.f_of(q["land"]) - .5)) + 1)].copy()
        cv2.putText(c, P.label(q), (8, 470), cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 0, 220), 2, cv2.LINE_AA)
        cells.append(c)
    while len(cells) % 12:
        cells.append(np.zeros_like(cells[0]))
    cv2.imwrite(str(P.BUILD / "stills/check_moves.png"), np.vstack([np.hstack(cells[k:k + 12]) for k in range(0, len(cells), 12)]))
    big = []
    for sc, b0, b1, come, lines in WD.CAPS:                       # every caption in the middle of its time, large
        e = dict(hook=P.C0, throne=P.C2, board=P.C5, dark=P.C4, last=P.C6)[sc]
        i = int(P.f_of((max(b0, P.B0) + min(b1, e)) / 2))
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.3f" % ((i + .2) / P.FPS), "-i", str(F["song"]), "-frames:v", "1", "-vf", "scale=405:720", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], capture_output=True).stdout
        big.append(np.frombuffer(raw, np.uint8).reshape(720, 405, 3))
    while len(big) % 5:
        big.append(np.zeros_like(big[0]))
    cv2.imwrite(str(P.BUILD / "stills/check_words.png"), np.vstack([np.hstack(big[k:k + 5]) for k in range(0, len(big), 5)]))
    pick = np.linspace(0, P.NF - 1, 40).astype(int)
    cv2.imwrite(str(P.BUILD / "stills/check_sheet.png"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))


if __name__ == "__main__":
    b, _ = moves()
    prices(b)
    engine()
    beats(b)
    captions()
    if "final" in sys.argv:
        files()
        pictures()
