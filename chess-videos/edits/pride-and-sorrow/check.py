"""Checks on the edit and the finished files: moves, engine, prices, beats, captions, sound, decoding, loop.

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
    for n, mv in enumerate(game.mainline_moves(), 1):
        assert mv in bd.legal_moves
        bd.push(mv)
        i = n - P.P0
        if not 0 <= i < len(b.moves):
            continue
        want = {s: p.symbol() for s, p in bd.piece_map().items()}
        pos, k, u = b.state(b.t[i] + .001)              # what the renderer puts on the squares right after the landing
        assert pos == want and k is None, (i, mv)
        if i + 1 < len(b.moves):
            assert b.t[i + 1] - b.dur(i + 1) > b.t[i], (i, "next move starts before this one lands")
    print("moves: whole game of %d plies legal; plies %d-%d shown, position = PGN after every ply; result %s" % (n, P.P0, P.P1, game.headers["Result"]))
    assert n == 56 and len(b.moves) == P.P1 - P.P0 + 1
    print("landing table (beat = measured kick/snare of the song, every one 0.739 s)")
    worst = 0
    for m in b.moves:
        t = P.t_of(m["land"])
        f = next(i for i in range(P.NF) if (i + .5) / P.FPS >= t)          # the first frame that shows the piece on its square (a frame shows its middle)
        q = f / P.FPS + P.SONG_IN
        k = int(np.abs(P.BEATS - q).argmin())
        e = (q - P.BEATS[k]) * 1000
        worst = max(worst, abs(e))
        assert m["land"] % 2 == 0, "off-beat"
        print("  %2d%s%-6s frame %4d  film %6.3f s  song %7.3f  beat %2d at %7.3f  error %+5.1f ms%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"], f, f / P.FPS, q, k, P.BEATS[k], e, "  bar" if k % 4 == 0 else ""))
    print("  largest error %.1f ms" % worst)
    assert worst <= 33
    gaps = np.diff(b.t)
    print("  gaps between moves on screen: shortest %.3f s" % gaps.min())
    assert gaps.min() >= .5
    return b


def engine():
    g = chess.pgn.read_game(open(P.PGN))
    L = list(g.mainline_moves())
    at = lambda n: b_after(g, L, n)                     # the position after ply n
    print("prices: 17...Qxf3 takes", at(33).piece_at(L[33].to_square), "| 18.gxf3 takes", at(34).piece_at(L[34].to_square), "| 25...Bxf1 takes", at(49).piece_at(L[49].to_square), "| 26.Rxf1 takes", at(50).piece_at(L[50].to_square))
    assert [at(n).piece_at(L[n].to_square).symbol() for n in (33, 34, 49, 50)] == ["B", "q", "Q", "b"]
    x = at(33)
    assert x.is_attacked_by(chess.WHITE, chess.D3) and x.piece_at(chess.D3).symbol() == "q" and x.is_attacked_by(chess.BLACK, chess.A6)
    print("'white wanted to trade queens': after 17.Qa6 the queens on a6 and d3 attack each other: True")
    x = at(35)
    assert not [s for s in chess.SquareSet(chess.BB_FILE_G) if (p := x.piece_at(s)) and p.symbol() == "P"]
    print("'lost his wall / the door was open': no white pawn left on the g-file after 18.gxf3: True; king on", chess.square_name(at(35).king(chess.WHITE)))
    print("'the king ran in circles':", " ".join(chess.square_name(at(n).king(chess.WHITE)) for n in (35, 37, 41, 43, 45, 47)))
    x = at(48)
    x.push(chess.Move.null())
    t = [x.san(m) for m in x.legal_moves if (x.push(m), x.is_checkmate(), x.pop())[1]]
    print("'mate was next': after 24...Bxf2 Black threatens", t)
    assert t == ["Bg2#"]
    ok = [at(48).san(m) for m in at(48).legal_moves if not mated(at(48), m)]
    print("  white moves that stop it:", ok)
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure({"Threads": 1, "Hash": 256})
    for n, s in ((33, "17.Qa6"), (34, "17...Qxf3"), (39, "20.Rd1"), (48, "24...Bxf2"), (52, "26...Re2"), (56, "28...Be3, White resigned")):
        z = e.analyse(at(n), chess.engine.Limit(depth=20))
        print("  after %-26s %s depth %d, best %s" % (s, z["score"].white(), z["depth"], at(n).san(z["pv"][0])))
    e.quit()


def b_after(g, L, n):
    b = g.board()
    for m in L[:n]:
        b.push(m)
    return b


def mated(b, m):
    b.push(m)
    r = any((b.push(q), b.is_checkmate(), b.pop())[1] for q in list(b.legal_moves))
    b.pop()
    return r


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
            c, d = sh.cam(b), sh.cam(b + .08)
            for s, x, y, size, _, side in lines:
                dx, vx = sh.slide(b, b0, b1, side, come=come)
                p, q, r = c.pt(x + dx, y), c.pt(x + dx + width(s, size), y - .7 * size), d.pt(x + dx, y)
                ok &= abs(vx) < 9 and p[0] > -14 and q[0] < P.W + 8 and q[1] > 0 and abs(r[0] - p[0]) + abs(r[1] - p[1]) < 24
            n += ok
        print("  %-34s %6.2f-%6.2f s  readable %.2f s" % (" / ".join(q[0] for q in lines), P.t_of(b0), P.t_of(b1), n / P.FPS))
    for (a0, a1, *_), (b0, b1, *_) in zip(R.CAPS, R.CAPS[1:]):
        assert b0 >= a1 - .2, "two captions at once"
    for m, t in zip(sh.b.moves, sh.b.t):                # both squares of every move are in the picture when it lands
        c = sh.cam(P.b_of(t))
        for q in (m["a"], m["b"]):
            x, y = c.pt(*BD.sq_xy(q))
            if not (30 < x < P.W - 30 and 40 < y < P.H + 10):
                print("  %s: square %s is outside the picture when it lands" % (m["san"], chess.square_name(q)))
                assert q != m["b"]
    run, best = 0, 0
    for i in range(P.NF):
        b = P.b_of((i + .5) / P.FPS)
        run = run + 1 if any(q0 <= b < q1 for q0, q1 in P.BOARDS) and sh.cam(b).z > 1.13 else 0
        best = max(best, run)
    print("  longest time on the board without the whole board: %.2f s" % (best / P.FPS))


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
    for t0 in (1, 9, 18, 27, 32, 41):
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
        cv2.putText(c, f"{(q['ply'] + 1) // 2}{'.' if q['ply'] % 2 else '...'}{q['san']}", (8, 470), cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 0, 220), 2, cv2.LINE_AA)
        cells.append(c)
    while len(cells) % 12:
        cells.append(np.zeros_like(cells[0]))
    cv2.imwrite(str(P.BUILD / "stills/check_moves.png"), np.vstack([np.hstack(cells[k:k + 12]) for k in range(0, len(cells), 12)]))
    pick = np.linspace(0, P.NF - 1, 40).astype(int)
    cv2.imwrite(str(P.BUILD / "stills/check_sheet.png"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))


if __name__ == "__main__":
    moves()
    engine()
    captions()
    if "final" in sys.argv:
        files()
        pictures()
