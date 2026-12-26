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
    assert b.state(P.t_of(P.JUMP) + .01)[0] == want[P.END - 1] and b.state(P.t_of(P.JUMP) - .01)[0] == want[P.LASTP]
    assert [m["ply"] for m in b.moves] == [*range(P.FIRST, P.LASTP + 1), P.END]
    print("moves: %d legal in the PGN; shown %s to %s, then the marked jump of %d moves to %s; position = PGN after every ply; result %s, final %s" % (
        len(want), P.label(b.moves[0]), P.label(b.moves[-2]), P.END // 2 - P.LASTP // 2, P.label(b.moves[-1]), game.headers["Result"], bd.fen()))
    assert P.END // 2 - P.LASTP // 2 == 23 and game.headers["Result"] == "1-0" and not bd.is_checkmate()
    return b, bd


def prices(b):
    """what the words say about the pieces, counted on the board"""
    val = dict(p=1, n=3, b=3, r=5, q=9)
    m, X = b.moves, P.IX
    bal = lambda i: sum((1 if p.isupper() else -1) * val.get(p.lower(), 0) for p in m[i]["after"].values())
    start = sum((1 if p.isupper() else -1) * val.get(p.lower(), 0) for p in m[0]["before"].values())
    taken = [(P.label(q), q["before"][q["cap"]]) for q in m if q["cap"] is not None]
    print("captures:", taken)
    assert start == 0 and bal(3) == -1, "a pawn"
    print("  'he gave away a pawn': material %+d before 13.c5, %+d after 14...Qxe5" % (start, bal(3)))
    q = chess.Board(None)
    for s, p in m[X["exf6"] - 1]["after"].items():
        q.set_piece_at(s, chess.Piece.from_symbol(p))
    assert q.is_attacked_by(chess.BLACK, chess.A4) and m[X["exf6"]]["before"][chess.F6] == "n" and m[X["gone"]]["before"][chess.A4] == "Q"
    print("  'black attacked his queen' (18...b5 hits a4) / 'his queen for a knight': 19.exf6 takes a knight, 19...bxa4 takes the queen")
    assert m[X["nxh4"]]["before"][chess.H4] == "B" and m[X["back"]]["before"][chess.E6] == "q"
    print("  'the black queen for a bishop': 21...Nxh4 takes a bishop, 22.Bxe6 takes the queen; balance then %+d" % bal(X["back"]))
    g = chess.pgn.read_game(open(P.PGN)).board()
    ml = list(chess.pgn.read_game(open(P.PGN)).mainline_moves())
    for i, mv in enumerate(ml[:P.LASTP + 1]):
        g.push(mv)
        if i == 46:
            assert {chess.D6, chess.C4} <= {x.to_square for x in g.legal_moves if g.is_capture(x)}
            print("  'he kept offering': after 24.Bc4 black can legally take the knight on d6 or the bishop on c4")
    assert m[X["bxa6"] - 1]["before"][chess.D6] == "N" and m[X["bxa6"]]["before"][chess.A6] == "b"
    print("  'a knight for a bishop': 25...Kxd6 takes a knight, 26.Bxa6 takes a bishop")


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
    print("'a correct one': best move 19 %s; 19.exf6 %s; after 19...bxa4 (queen taken) %s" % (a["score"].white(), c["score"].white(), d["score"].white()))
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
    """how long every line of type behind the board can be read: nearly still, inside the picture, camera not on its way"""
    from draw import width
    sh = R.Show.__new__(R.Show)
    sh.b = BD.Board.__new__(BD.Board)
    sh.b.moves, _ = P.game()
    sh.b.t = [P.t_of(m["land"]) for m in sh.b.moves]
    for b0, b1, lines, come, still in R.CAPS:
        n = 0
        for i in range(int(P.f_of(b0)), int(P.f_of(b1)) + 1):
            b, ok = P.b_of((i + .5) / P.FPS), True
            if not b0 <= b < b1:
                continue
            c, d = (sh.base(b), sh.base(b + .08)) if sh.on_top(b) else (sh.cam(b), sh.cam(b + .08))
            for s, x, y, size, _, side in lines:
                dx, vx = sh.slide(b, b0, b1, side, come=come)
                p, q, r = c.pt(x + dx, y), c.pt(x + dx + width(s, size), y - .7 * size), d.pt(x + dx, y)
                ok &= abs(vx) < 9 and p[0] > -12 and q[0] < P.W + 4 and q[1] > 0 and abs(r[0] - p[0]) + abs(r[1] - p[1]) < 24
            n += ok
        print("  %-28s %6.2f-%6.2f  readable %.2f s" % (" / ".join(q[0] for q in lines), b0, b1, n / P.FPS))
    for m, t in zip(sh.b.moves, sh.b.t):                # both squares of every move are in the picture when it lands
        c = sh.cam(P.b_of(t))
        for q in (m["a"], m["b"]):
            x, y = c.pt(*BD.sq_xy(q))
            if not (20 < x < P.W - 20 and 40 < y < P.H + 10):
                print("  %s: square %s is outside the picture when it lands" % (m["san"], chess.square_name(q)))
                assert q != m["b"]
    away = [(e[0], e[3]) for e in R.EVENTS]
    lo, hi = int(P.f_of(P.C0 + 1.2)), int(P.f_of(P.C5 - 1))
    run, best = 0, 0
    for i in range(lo, hi):
        run = run + 1 if sh.cam(P.b_of((i + .5) / P.FPS)).z > 1.13 else 0
        best = max(best, run)
    print("  camera events:", away, "| longest time without the whole board %.2f s" % (best / P.FPS))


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
    b, _ = moves()
    prices(b)
    engine()
    beats(b)
    captions()
    if "final" in sys.argv:
        files()
        pictures()
