"""Checks on the edit and the finished files: moves, claims, timing, captions, sound, decoding, loop.

check.py            before a render (moves, claims, timing, captions)
check.py final      the files in edits/private and edits/out as well, plus a sheet with one frame after every move"""
import json
import subprocess
import sys
from pathlib import Path

import chess
import chess.pgn
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import board as BD                                      # noqa: E402
import plan as P                                        # noqa: E402
import render as R                                      # noqa: E402

F = {"song": P.ROOT / f"edits/private/{P.NAME}.mp4", "silent": P.ROOT / f"edits/out/{P.NAME}_silent.mp4", "sfx": P.ROOT / f"edits/out/{P.NAME}_sfx.mp4"}


def moves():
    b = BD.Board.__new__(BD.Board)
    b.moves, b.final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    g = chess.pgn.read_game(open(P.PGN))
    bd = g.board()
    todo = [n.san() for n in g.mainline()] + P.LINE
    k, got = 0, []
    for n, san in enumerate(todo, 1):
        mv = bd.parse_san(san)
        if bd.is_capture(mv):
            got.append((n, san, bd.piece_at(mv.to_square).symbol()))
        bd.push(mv)
        if n in P.LAND:
            pos, q, u = b.state(b.t[k] + .001)          # what the renderer puts on the squares right after the landing
            assert pos == {s: p.symbol() for s, p in bd.piece_map().items()} and q is None, (n, san)
            if k + 1 < len(b.moves):
                assert b.t[k + 1] - b.dur(k + 1) > b.t[k], (n, "next move starts before this one lands")
            k += 1
        if n == 42:
            v = dict(p=1, n=3, b=3, r=5, q=9, k=0)
            w = [sum(v[p.symbol().lower()] for p in bd.piece_map().values() if p.color == c and p.symbol().lower() in "nbrq") for c in (True, False)]
            print("after 21...Qd7: pieces without pawns White %d, Black %d: White is a whole piece ahead" % tuple(w))
            assert w[0] - w[1] == 3
    assert k == len(b.moves) == len(P.LAND) and bd.is_checkmate()
    gaps = np.diff(b.t)
    print("moves: 12...e5 to 21...Qd7 (19 plies, %s, %s, round %s), then 8 plies not played, legal, position right after every one; mate: %s" % (g.headers["Result"], g.headers["Date"], g.headers["Round"], bd.is_checkmate()))
    print("seconds between landings: min %.2f, median %.2f" % (gaps.min(), np.median(gaps)))
    assert gaps.min() >= .5
    print("captures:", got)
    assert (30, "Nxf2", "P") in got and (31, "Kxf2", "n") in got and (47, "Rxe1", "r") in got and (49, "Qxd4", "b") in got
    for s in P.CROSSES + (14,):
        y = bd.copy()
        y.remove_piece_at(P.KING_SQ)
        assert y.is_attacked_by(chess.BLACK, s), chess.square_name(s)
    print("f1, h1, f2 (crossed) and g2 are covered by Black, h2 is taken by a white pawn")
    return b, bd


def captions():
    from draw import width
    for s, x, y, size, c in sum(P.HOOK, []) + sum([c[2] for c in P.CAPS], []) + P.SPOT + P.NEXT + [(q[0], q[2], q[3], q[4], "k") for q in P.STRUCK] + [(*P.MATE_WORD, "r")]:
        assert x >= 48 and x + width(s, size) <= 1034, (s, x + width(s, size))
    join = lambda q: " / ".join(v[0] for v in q)
    say = [(join(P.HOOK[0]), P.B0, P.SAY), (join(P.HOOK[1]), P.SAY, P.SCENES[1][0] - .4)] + [(join(c[2]), c[0] + .5, c[1] - .6) for c in P.CAPS[:3]] + [(join(P.SPOT), P.OUT + .4, P.ON), (join(P.CAPS[3][2]), P.CAPS[3][0] + .6, 8),
           (join(P.NEXT), 8, 15.4), (join(P.CAPS[4][2]), P.CAPS[4][0] + .7, P.CAPS[4][1] - .6), ("a rook. / a bishop.", 28, P.STRUCK_END - .5), ("mate.", 44, P.B1)]
    for name, b0, b1 in say:
        print("  %-62s %5.2f - %5.2f s: %.2f s" % (name, P.t_of(b0), P.t_of(b1), P.t_of(b1) - P.t_of(b0)))
    done, out = P.t_of(P.MARKS + P.STEP * 2 + .15), P.t_of(P.DIVES[3][0] - P.DIVES[3][1])
    print("  mate board with all crosses, camera at rest: %.2f s" % (out - done))
    assert out - done >= 1.3
    ev = sorted([P.t_of(c[0] + .4) for c in P.CAPS] + [P.t_of(x) for x, _ in P.ROOM[1:]] + [P.t_of(m["land"]) for m in P.game()[0] if m["cap"] is not None or m["check"]] + [P.t_of(x) for x, _ in P.SCENES[1:]])
    ev = [e for e in ev if 2.9 < e < 11.5]
    print("  something new between 3 and 11 s at:", [round(e, 1) for e in ev])
    assert max(np.diff(ev)) <= 2.0
    sh = R.Show.__new__(R.Show)
    sh.b = BD.Board.__new__(BD.Board)
    sh.b.moves, _ = P.game()
    sh.b.t = [P.t_of(m["land"]) for m in sh.b.moves]
    bad = []
    for m, t in zip(sh.b.moves, sh.b.t):                # the piece that lands and a checked king are whole in the picture, and stay so
        for d in (.02, .10, .20, .30):
            b = P.b_of(t + d)
            if P.scene(b) != "board" or any(q[0] - q[1] <= b < q[0] + q[2] for q in P.DIVES):
                continue
            c = sh.cam(b)
            for q in [m["b"]] + ([m["king"]] if m["check"] else []):
                x, y = BD.sq_xy(q)
                v = [c.pt(x + e * .40 * BD.SQ, y + h * BD.SQ) for e in (-1, 1) for h in (.12, -1.02)]
                out = max(max(-p[0], p[0] - P.W, -p[1], p[1] - P.H) for p in v)
                if out > 0:
                    bad.append((m["san"], chess.square_name(q), "+%.2f s" % d, "%d px" % out))
    print("  landing piece or checked king cut off:", bad or "never")
    lo = []
    for i in range(P.NF):
        b = P.b_of(i / P.FPS)
        if P.scene(b) != "board" or any(e[0] <= b < e[3] for e in P.EVENTS) or any(q[0] - q[1] <= b < q[0] + q[2] for q in P.DIVES) or min(abs(i / P.FPS - q) for q in sh.b.t) < .22:
            continue
        c = sh.cam(b)
        q = [c.pt(X, Y)[0] for X in (BD.X0, BD.X0 + 8 * BD.SQ) for Y in (BD.Y0, BD.Y0 + 8 * BD.SQ)]
        lo.append((min(q), P.W - max(q)))
    lo = np.array(lo)
    print("  board at rest: left margin %.0f-%.0f px, right margin %.0f-%.0f px" % (lo[:, 0].min(), lo[:, 0].max(), lo[:, 1].min(), lo[:, 1].max()))
    assert lo.min() >= 20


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
    for t0 in (1, 9, 18, 25, 32, int(P.DUR) - 2):
        a = mix[int(t0 * 48000):int((t0 + 2) * 48000)].mean(1)
        c0 = int((P.SONG_IN + t0) * 48000)
        best = max((float(np.dot(a, src[c0 + o:c0 + o + len(a)].mean(1))), o) for o in range(-400, 401))
        s = src[c0 + best[1]:c0 + best[1] + len(a)].mean(1)
        g = np.dot(a, s) / np.dot(s, s)
        print("  song at %2d s: offset %+.2f ms, gain %.2f dB, rest %.0f dB" % (t0, best[1] / 48, 20 * np.log10(g), 20 * np.log10(np.std(a - g * s) / np.std(a))))
    print("  song version: %.2f LUFS, true peak %.2f dBTP | sfx version: true peak %.2f dBTP" % (pyln.Meter(48000).integrated_loudness(mix), A._true_peak_db(mix), A._true_peak_db(pcm(F["sfx"]))))
    print('  song starts at %.3f s' % P.SONG_IN)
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
    cv2.imwrite(str(P.BUILD / "stills/check_moves.jpg"), np.vstack([np.hstack(cells[k:k + 12]) for k in range(0, len(cells), 12)]))
    pick = np.linspace(0, P.NF - 1, 40).astype(int)
    cv2.imwrite(str(P.BUILD / "stills/check_sheet.jpg"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))


if __name__ == "__main__":
    _, bd = moves()
    captions()
    if "final" in sys.argv:
        files()
        pictures()
