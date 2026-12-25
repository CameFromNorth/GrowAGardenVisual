"""check.py: moves, claims (Stockfish), captions.   check.py final: the finished files too, and two contact sheets in build/.../stills"""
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

F = dict(song=P.ROOT / f"edits/private/{P.NAME}.mp4", silent=P.ROOT / f"edits/out/{P.NAME}_silent.mp4", sfx=P.ROOT / f"edits/out/{P.NAME}_sfx.mp4")


def moves():
    g = chess.pgn.read_game(open(P.PGN))
    b = BD.Board.__new__(BD.Board)
    b.moves, final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    bd, k, at = g.board(), 0, {}
    for n, mv in enumerate(g.mainline_moves(), 1):
        at[n] = bd.copy()                               # the position before ply n
        assert mv in bd.legal_moves
        if n == min(P.LAND):                            # the first frame shows the position before the first ply
            assert b.state(0)[0] == {s: p.symbol() for s, p in bd.piece_map().items()}
        bd.push(mv)
        if n in P.LAND:                                 # what the renderer puts on the squares right after the landing
            pos, q, _ = b.state(b.t[k] + .001)
            assert pos == {s: p.symbol() for s, p in bd.piece_map().items()} and q is None, (n, mv)
            k += 1
    assert k == len(P.LAND) and sorted(P.LAND) == list(range(102, n + 1)) and bd.fen() == final.fen()
    gaps = np.diff(b.t)
    print("moves: 51...Be6 to 58...Ke5, %d plies, legal, position = PGN after every one, last ply = end of the PGN | %s, %s, round %s, %s" % (k, g.headers["Event"], g.headers["Date"], g.headers["Round"], g.headers["Result"]))
    print("seconds between landings: min %.2f, max %.2f; flight times %.2f-%.2f" % (gaps.min(), gaps.max(), min(b.dur(i) for i in range(k)), max(b.dur(i) for i in range(k))))
    assert gaps.min() >= .5 and g.headers["Result"] == "0-1" and g.headers["Round"] == "14"
    count = lambda q: "".join(sorted(p.symbol() for p in q.piece_map().values()))
    assert count(at[105]) == "BKPRbkppr" and count(bd) == "KPkpp", (count(at[105]), count(bd))
    print("material: 'a pawn down' before 53.Ba8 K R B P - k r b p p | 'two pawns against one' at the end K P - k p p")
    x = at[113].copy()                                  # after 56...Bd5, White to move
    for m in [m for m in x.legal_moves if x.piece_at(m.from_square).piece_type == chess.BISHOP]:
        y = x.copy()
        y.push(m)
        assert any(r.to_square == m.to_square for r in y.legal_moves), m
        print("  57.%s can be taken" % x.san(m), end="")
    y = x.copy()
    y.push(chess.Move.null())
    assert chess.Move(chess.D5, chess.A8) in y.legal_moves
    print(" | and it is attacked on a8: 'no escape'")
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=256))
    for q, name in ((at[105], "before 53.Ba8"), (at[109], "before 55.Rf2"), (at[110], "after 55.Rf2"), (at[112], "after 56.Kxf2"), (bd, "final position")):
        r = e.analyse(q, chess.engine.Limit(depth=30, time=60))
        s = r["score"].white()
        print("  Stockfish 17, %-15s depth %d: %s   %s" % (name, r["depth"], s, q.variation_san(r["pv"][:6])))
        assert abs(s.score(mate_score=9999)) < 40 if name.startswith("before") else s.score(mate_score=9999) < -500
    e.quit()


def captions():
    from draw import width
    for lines in [P.HOOK, P.KINGS, [P.WHERE], [P.SCORE], P.LEFT, [P.BLOW], P.RESIGNED, P.END1, P.END2] + [c[2] for c in P.CAPS]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045, (s, r)
    j = lambda q: " / ".join(v[0] for v in q)
    for s, a, z in [(j(P.HOOK), P.B0, P.C1), (j(P.KINGS + [P.WHERE]), P.C1, P.C2), (P.SCORE[0], P.C1 + 2, P.C2)] + [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [
            (j(P.LEFT), P.HUSH[0], 0), (P.BLOW[0], 0, 4.3), (j(P.RESIGNED), P.RESIGN, P.C3), (j(P.END1), P.C3, P.B1), (j(P.END2), P.E2, P.B1)]:
        print("  %-52s %5.2f - %5.2f s" % (s, max(0, P.t_of(a)), min(P.DUR, P.t_of(z))))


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
    for t0 in (0, 3, 6, 11, 14, 17, 20, 22):
        a = mix[int(t0 * 48000):int((t0 + 1.8) * 48000)].mean(1)
        c0 = int((P.SONG_IN + t0) * 48000)
        o = max(range(-300, 301), key=lambda o: float(np.dot(a, src[c0 + o:c0 + o + len(a)].mean(1))))
        s = src[c0 + o:c0 + o + len(a)].mean(1)
        k = np.dot(a, s) / np.dot(s, s)
        got.append((o / 48, 20 * np.log10(k)))
        print("  song at %2d s: offset %+.2f ms, gain %.2f dB, rest %.0f dB" % (t0, *got[-1], 20 * np.log10(np.std(a - k * s) / np.std(a))))
    got = np.array(got)
    assert np.ptp(got[:, 0]) < .1 and np.ptp(got[:, 1]) < .4
    print("  -> one uncut stretch, one gain")
    print("  loudness per second (dB rms):", " ".join("%.0f" % (10 * np.log10(np.mean(mix[i * 48000:(i + 1) * 48000] ** 2))) for i in range(int(P.DUR))))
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
    cells = [v[min(P.NF - 1, int(P.f_of(q["land"]) + 2))] for q in P.game()[0]] + [v[-1], v[0], v[1]]
    cv2.imwrite(str(P.BUILD / "stills/check_moves.jpg"), np.vstack([np.hstack(cells[k:k + 9]) for k in range(0, 18, 9)]))


if __name__ == "__main__":
    moves()
    captions()
    if "final" in sys.argv:
        files()
