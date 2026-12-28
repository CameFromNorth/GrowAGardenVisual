"""check.py: moves, claims, positions of the 3D board, captions, beats.   check.py final: the finished files too, with contact sheets in build/.../stills
Runs in build/edits/one-nil/venv or .venv (files: .venv, it needs librosa)"""
import json
import subprocess
import sys
from pathlib import Path

import chess
import chess.pgn
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import plan as P                                        # noqa: E402

F = dict(song=P.ROOT / f"edits/private/{P.NAME}.mp4", silent=P.ROOT / f"edits/out/{P.NAME}_silent.mp4", sfx=P.ROOT / f"edits/out/{P.NAME}_sfx.mp4")
MOVES = """e4 e5 f4 exf4 Bc4 Qh4+ Kf1 b5 Bxb5 Nf6 Nf3 Qh6 d3 Nh5 Nh4 Qg5 Nf5 c6 g4 Nf6 Rg1 cxb5 h4 Qg6 h5 Qg5 Qf3 Ng8 Bxf4 Qf6 Nc3 Bc5 Nd5 Qxb2 Bd6 Bxg1
e5 Qxa1+ Ke2 Na6 Nxg7+ Kd8 Qf6+ Nxf6 Be7#""".split()   # typed in from the printed score, apart from the PGN file


def moves():
    import board as BD
    g = chess.pgn.read_game(open(P.PGN))
    b = BD.Board.__new__(BD.Board)
    b.moves, final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    bd, got = g.board(), []
    for n, mv in enumerate(g.mainline_moves(), 1):
        assert mv in bd.legal_moves
        if n == min(P.LAND):
            assert b.state(0)[0] == {s: p.symbol() for s, p in bd.piece_map().items()}
        got.append((bd.san(mv), bd.is_capture(mv) and bd.piece_at(mv.to_square).symbol()))
        bd.push(mv)
        if n in P.LAND:                                 # what the flat board shows right after the landing
            pos, q, _ = b.state(b.t[n - min(P.LAND)] + .001)
            assert pos == {s: p.symbol() for s, p in bd.piece_map().items()} and q is None, (n, mv)
    assert [s for s, _ in got] == MOVES and sorted(P.LAND) == list(range(19, 46)) and bd.fen() == final.fen()
    print("moves: PGN = the known score, legal; shown: 27 plies, 10.g4 to 23.Be7#, without a gap")
    assert bd.is_checkmate() and list(bd.checkers()) == [chess.E7] and bd.piece_at(chess.E7).symbol() == "B" and bd.king(False) == chess.D8
    print("'mate.': 23.Be7 is checkmate, given by the bishop alone; the king stands on d8;", bd.fen())
    cap = {n: c for n, (_, c) in enumerate(got, 1) if c}
    print("captures:", ", ".join("%d%s%s takes %s" % ((n + 1) // 2, "." if n % 2 else "...", got[n - 1][0], c) for n, c in cap.items()))
    assert {n: c for n, c in cap.items() if c in "NBRQ"} == {22: "B", 36: "R", 38: "R", 44: "Q"} and set(P.GIVEN) == {22, 36, 38, 44}
    print("'a bishop. a rook. the other rook. ... the queen.': exactly the white pieces taken, in this order (two white pawns fell too)")
    assert not [c for c in cap.values() if c in "nbrq"]
    print("White took no black piece at all, only pawns")
    left = [chess.square_name(s) for s, p in bd.piece_map().items() if p.color]
    print("white pieces left at the mate:", left)
    q = g.board()
    for mv in list(g.mainline_moves())[:42]:
        q.push(mv)
    assert all(q.piece_at(s) is None for s in (chess.F4, chess.F5, chess.F6)) and q.piece_at(chess.F3).symbol() == "Q"
    print("f4, f5, f6 are empty for her three steps from f3")


def scene3d():
    """the pieces of the 3D pictures, square by square"""
    import shots as S
    g = chess.pgn.read_game(open(P.PGN))
    b = g.board()
    at = {0: b.copy()}
    for n, m in enumerate(g.mainline_moves(), 1):
        b.push(m)
        at[n] = b.copy()
    flat = lambda x, y: np.zeros_like(x)
    for ply, what in ((42, "her last steps"), (44, "the bishop on d6"), (45, "the mate and the pull-back")):
        want = {(ord(chess.square_name(s)[0]) - 97 - 3.5, int(chess.square_name(s)[1]) - 4.5): ("w" if p.color else "b") + p.symbol().lower() for s, p in at[ply].piece_map().items()}
        have = {(float(q[1][0]), float(q[1][1])): q[0] for q in S.stand(S.position(ply), flat)}
        assert want == have
        print("3D, %s: %d pieces on their true squares" % (what, len(have)))
    assert np.allclose(S.knight(P.HITB(42))[:2], S.F6) and np.allclose(S.glide(48)[:2], S.E7) and abs(S.queen_y(40) - S.F6[1]) < 1e-9
    print("the knight is on f6 on its beat, the bishop on e7 on 48, the queen on f4, f5, f6 on 38, 39, 40:", [round(S.queen_y(b) + 4.5, 3) for b in (38, 39, 40)])


def beats():
    """every landing against the hit measured in the song (beats.py: kick on even beats, clap on odd ones)"""
    import beats as B
    M = {p: t for p, _, t, _ in B.measure(first=P.HIT, per=P.BEAT)}
    rows = [("walk, step %d" % n, n, P.HITB(n)) for n in range(1, 11)] + [("%d%s%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"]), round(m["land"]), m["land"]) for m in P.game()[0]]
    rows += [("queen on f4", 38, 38), ("queen on f5", 39, 39), ("wave", 50, 50), ("words 'but greatness'", 52, 52), ("cut to the board", 11, 11), ("cut to 3D", 36, 36), ("cut to the bishop", 44, 44), ("cut to the mate", 47, 47)]
    bad = []
    print("  %-22s %4s %-5s %8s %9s %8s %9s" % ("landing", "beat", "", "film s", "beat s", "error ms", "frame ms"))
    for name, n, b in sorted(rows, key=lambda r: r[2]):
        t, h = P.t_of(b), M[n] - P.SONG_IN
        fr = np.ceil(t * P.FPS - .5) / P.FPS            # start of the first picture that shows it there
        e, ef = 1000 * (t - h), 1000 * (fr - h)
        print("  %-22s %4d %-5s %8.3f %9.3f %+8.0f %+9.0f" % (name, n, "clap" if n % 2 else "KICK", t, h, e, ef))
        if abs(e) > 33.4 or abs(ef) > 33.4:
            bad.append(name)
    assert not bad, bad
    g = np.diff([P.t_of(m["land"]) for m in P.game()[0]])
    print("  -> every landing within one frame of a measured main beat; seconds between moves %.2f to %.2f" % (g.min(), g.max()))
    assert g.min() >= .5


def captions():
    from draw import width
    for a, z, q in P.CAPS:
        for s, x, y, size, _ in q:
            assert x >= 40 and x + width(s, size) <= 1030, (s, x + width(s, size))
        print("  %-46s %5.2f - %5.2f s" % (" / ".join(v[0] for v in q), max(0, P.t_of(a)) if a else 0, min(P.DUR, P.t_of(z))))
    print("  %-46s %5.2f - %5.2f s" % (P.SIGN[0], P.t_of(53), P.DUR))


def files():
    import cv2
    import librosa
    import pyloudnorm as pyln
    from engine2 import audio as A
    for n, f in F.items():
        q = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True)
        p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(f)], capture_output=True, text=True).stdout)
        print("%s: %.1f MB, decode errors %d |" % (n, f.stat().st_size / 1e6, len(q.stderr.splitlines())),
              " | ".join(" ".join(str(s.get(k, "")) for k in ("codec_name", "pix_fmt", "width", "height", "r_frame_rate", "nb_frames", "sample_rate", "duration")) for s in p["streams"]))
        assert not q.stderr and f.stat().st_size < 60e6 and int(p["streams"][0]["nb_frames"]) == P.NF
    pcm = lambda f: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vn", "-ar", "48000", "-ac", "2", "-f", "f32le", "-"], capture_output=True).stdout, np.float32).reshape(-1, 2).astype(np.float64)
    mix = pcm(F["song"])
    src = librosa.load(str(P.SONG), sr=48000, mono=False)[0].T.astype(np.float64)
    got = []
    for t0 in range(0, 45, 4):
        a = mix[int(t0 * 48000):int((t0 + 1.8) * 48000)].mean(1)
        c0 = int((P.SONG_IN + t0) * 48000)
        o = max(range(-300, 301), key=lambda o: float(np.dot(a, src[c0 + o:c0 + o + len(a)].mean(1))))
        s = src[c0 + o:c0 + o + len(a)].mean(1)
        k = np.dot(a, s) / np.dot(s, s)
        got.append((o / 48, 20 * np.log10(k)))
        print("  song at %4.1f s: offset %+.2f ms, gain %.2f dB, rest %.0f dB" % (t0, *got[-1], 20 * np.log10(np.std(a - k * s) / np.std(a))))
    got = np.array(got)
    assert np.ptp(got[:, 0]) < .1 and np.ptp(got[:, 1]) < .4
    print("  -> one uncut stretch, one gain")
    print("  loudness per second (dB rms):", " ".join("%.0f" % (10 * np.log10(np.mean(mix[i * 48000:(i + 1) * 48000] ** 2))) for i in range(int(P.DUR))))
    rms = lambda a, b: 10 * np.log10(np.mean(mix[int(a * 48000):int(b * 48000)] ** 2))
    print("  the end: dB rms per 0.25 s over the last 3 s:", " ".join("%.0f" % rms(P.DUR - 3 + k / 4, P.DUR - 2.75 + k / 4) for k in range(12)))
    tp = A._true_peak_db(mix)
    print("  song version %.2f LUFS, true peak %.2f dBTP | sfx version true peak %.2f dBTP" % (pyln.Meter(48000).integrated_loudness(mix), tp, A._true_peak_db(pcm(F["sfx"]))))
    assert tp <= -1
    w, h = 270, 480
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(F["song"]), "-vf", f"scale={w}:{h}:flags=area", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], capture_output=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    m = np.array([np.abs(v[i].astype(np.float32) - v[i + 1]).mean() for i in range(len(v) - 1)])
    print("frames %d, change per frame: median %.2f, still frames (< 0.3): %d" % (len(v), np.median(m), (m < .3).sum()))
    pick = np.linspace(0, P.NF - 1, 40).astype(int)
    cv2.imwrite(str(P.BUILD / "stills/check_sheet.jpg"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))
    cells = [v[min(P.NF - 1, int(np.ceil(P.f_of(q["land"]) - .5)) + 1)] for q in P.game()[0]]
    cv2.imwrite(str(P.BUILD / "stills/check_moves.jpg"), np.vstack([np.hstack(cells[k:k + 9]) for k in range(0, 27, 9)]))


if __name__ == "__main__":
    if "final" not in sys.argv:
        moves()
        scene3d()
        beats()
        captions()
    else:
        files()
