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

# the game as given by the lichess masters database, https://explorer.lichess.ovh/masters/pgn/QqTuujMn (downloaded)
LICHESS = ("Nf3 Nf6 c4 e6 g3 d5 Bg2 Be7 O-O O-O b3 a5 Nc3 c6 d4 Nbd7 Qc2 b6 e4 Ba6 Nd2 c5 exd5 cxd4 Nb5 exd5 Nxd4 Rc8 Re1 b5 Bb2 Re8 Qd1 bxc4 bxc4 Qb6 Rb1 dxc4 "
           "Nc6 Rxc6 Bxf6 Qxf2+ Kxf2 Bc5+ Kf3 Rxf6+ Kg4 Ne5+ Kg5 Rg6+ Kh5 f6 Rxe5 Rxe5+ Kh4 Bc8")


def moves():
    g = chess.pgn.read_game(open(P.PGN))
    b = BD.Board.__new__(BD.Board)
    b.moves, final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    bd, sans, at = g.board(), [], {}
    show = lambda x: {s: p.symbol() for s, p in x.piece_map().items()}
    for n, mv in enumerate(g.mainline_moves(), 1):
        assert mv in bd.legal_moves
        if n == min(P.LAND):                            # the first frame shows the position before the first ply
            assert b.state(0)[0] == show(bd)
        sans.append(bd.san(mv))
        bd.push(mv)
        at[n] = bd.copy()                               # the position after ply n
        if n in P.LAND:                                 # what the renderer puts on the squares right after the landing
            pos, q, _ = b.state(P.t_of(P.LAND[n]) + .001)
            assert pos == show(bd) and q is None, (n, mv)
    assert n == 56 and sorted(P.LAND) == list(range(36, 57)) and bd.fen() == final.fen()
    assert " ".join(sans) == LICHESS and g.headers["Result"] == "0-1"
    v = at[P.LINE_AT].copy()                            # the line that was not played
    for san, land in P.LINE:
        v.push_san(san)
        assert b.state(P.t_of(land) + .001)[0] == show(v) and P.VAR[0] < land < P.VAR[1]
    assert v.is_checkmate() and b.state(P.t_of(P.VAR[1]) + .001)[0] == show(at[56]) == b.state(P.t_of(P.RESIGN))[0]
    print("moves: 18...Qb6 to 28...Bc8, %d plies, legal, position = PGN after every one, PGN = lichess masters database; the line 29.h3 ends in mate, tagged from beat %d to %d" % (len(P.LAND), *P.VAR))
    gaps = np.diff(sorted(b.t))
    print("seconds between landings: min %.2f, median %.2f, max %.2f" % (gaps.min(), np.median(gaps), gaps.max()))
    assert gaps.min() >= .5
    ply = lambda k, c: 2 * k - (1 if c == "w" else 0)
    # "first a pawn, then two knights": 19...dxc4, 20...Rxc6, 21.Bxf6
    was = lambda n: at[n - 1].piece_at(g_moves[n - 1].to_square).symbol()
    g_moves = list(g.mainline_moves())
    assert [was(n) for n in (38, 40, 41)] == ["P", "N", "n"] and "x" not in sans[38]
    # "his queen was attacked": after 21.Bxf6 by Rb1; "a queen for one pawn": 21...Qxf2+ takes a pawn, 22.Kxf2 the queen
    assert at[41].piece_at(chess.B6).symbol() == "q" and list(at[41].attackers(chess.WHITE, chess.B6)) == [chess.B1]
    assert was(42) == "P" and was(43) == "q" and not at[43].queens & at[43].occupied_co[chess.BLACK]
    # "one legal move": 24.Kg4
    assert [at[46].san(m) for m in at[46].legal_moves] == ["Kg4"] == [sans[46]]
    # "five checks in a row": 21...Qxf2+ to 25...Rg6+; 26...f6 and 28...Bc8 ("no check this time") are none
    assert [at[n].is_check() for n in (42, 44, 46, 48, 50, 52, 56)] == [True] * 5 + [False] * 2
    # "a pawn shut the door": 26...f6 takes g5, the square he came from
    assert chess.F6 in at[52].attackers(chess.BLACK, chess.G5) and not any(m.to_square == chess.G5 for m in at[52].legal_moves) and sans[51] == "f6"
    # the walk
    walk = [(n, sans[n - 1]) for n in range(43, 56, 2) if sans[n - 1][0] == "K"]
    assert at[42].king(chess.WHITE) == chess.G1 and [k[1] for k in walk] == ["Kxf2", "Kf3", "Kg4", "Kg5", "Kh5", "Kh4"]
    assert [(q, P.LAND[n]) for (q, _), (n, _) in zip(P.STEPS[1:], walk)] == P.STEPS[1:]
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=256))
    for n, name in ((35, "18.bxc4 (first frame)"), (39, "20.Nc6"), (41, "21.Bxf6"), (42, "21...Qxf2+"), (45, "23.Kf3"), (56, "28...Bc8 (end)")):
        r = e.analyse(at[n], chess.engine.Limit(depth=24, time=60))
        v = r["score"].white()
        print("  Stockfish 17 after %-22s depth %d: %s   %s" % (name, r["depth"], v, at[n].variation_san(r["pv"][:7])))
        assert n in (35, 39) or v.score(mate_score=9999) < -400
    assert v.is_mate() and v.mate() == -6               # "whatever he plays, it is mate", "the best defence lasts 6 moves"
    x = at[56].copy()
    x.push_san("h3")
    r = e.analyse(x, chess.engine.Limit(depth=20))
    print("  after 29.h3 (not played): %s   %s" % (r["score"].white(), x.variation_san(r["pv"])))
    e.quit()


def beats():
    """every landing (picture and sound) against the onset measured in the song next to it; no grid is assumed here"""
    import librosa
    from scipy.signal import butter, find_peaks, sosfilt
    sr = 48000
    y = librosa.load(str(P.SONG), sr=sr, mono=True, offset=P.SONG_IN - 1, duration=P.DUR + 2)[0]

    def rise(lo, hi):                                   # rise of the level in dB over 12 ms, one value a ms
        x = sosfilt(butter(2, [lo, hi], "bandpass", fs=sr, output="sos"), y) ** 2
        q = 10 * np.log10(np.convolve(x, np.ones(384) / 384, "full")[:len(x)][::48] + 1e-7)
        return np.maximum(0, q - np.concatenate([np.full(12, q[0]), q[:-12]]))
    low, high = rise(35, 140), rise(1800, 9000)
    ph = [np.mean([low[int(1000 + 1000 * P.t_of(b + d / 4)) + k] for b in range(P.B0, P.RESIGN + 1, 2) for k in range(-5, 25)]) for d in range(8)]
    print("bass drum folded over two beats, in quarters of a beat (dB):", " ".join("%.1f" % v for v in ph))
    assert np.argmax(ph) == 0                           # the bass drum is on the even beats
    bad, last = 0, None
    print("  ply                         on screen       onset in the song           picture  sound   beats since the last")
    for m in sorted(P.game()[0], key=lambda m: m["land"]):
        b, t = m["land"], P.t_of(m["land"])
        name, o = ("bass drum", low) if b % 2 == 0 else ("snare", high)
        i = int(round(1000 * (1 + t)))
        w = o[i - 80:i + 81]
        pk = find_peaks(w, height=max(2.0, .35 * w.max()))[0]
        assert len(pk) and b % 2 == 0, m["san"]
        d = min((k - next((j for j in range(k) if w[k - j] < .5 * w[k]), 0) - 80 for k in map(int, pk)), key=abs)      # the start of the rise
        fr = int(np.ceil(t * P.FPS - .5))               # first frame that shows the piece on its square
        e, off = 1000 * (fr / P.FPS - t) - d, b != int(b)
        bad += abs(e) > 33.4 or abs(d) > 33.4 or off
        print("  %-26s  frame %4d  %6.3f s  %-9s beat %2d  %6.3f s   %+4.0f ms  %+4.0f ms   %s%s" % ("%d%s%s%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"], " (not played)" if m["var"] else ""),
              fr, fr / P.FPS, name, b, t + d / 1000, e, -d, "" if last is None else b - last, "  OFF" if abs(e) > 33.4 or off else ""))
        last = b
    assert not bad, bad
    for b in [P.C1, P.C2, P.C3, P.SC, P.RESIGN, P.E2, P.HUSHES[0][0], P.HUSHES[0][2], P.HUSHES[1][0], P.HUSHES[1][2], *P.VAR] + [q for c in P.CAPS for q in c[:2]] + [q for e in P.EVENTS if e[7][:3] == "cut" for q in (round(e[0], 0), )]:
        assert b == int(b), b
    print("  all landings within 1 frame of a measured onset; cuts and text changes on whole beats")


def captions():
    from draw import width
    for lines in [P.HOOK, P.KINGS, [P.WHERE], [P.SCORE], P.TAG, [q[1:] for q in P.BLOW], P.RESIGNED, P.END1, P.END2, [P.SMALL]] + [h[6] for h in P.HUSHES] + [c[2] for c in P.CAPS]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045, (s, r)
    j = lambda q: " / ".join(v[0] for v in q)
    for s, a, z in [(j(P.HOOK), P.B0, P.C1), (j(P.KINGS + [P.WHERE]), P.C1, P.C2), (P.SCORE[0], P.SC, P.C2)] + [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [
            (j(h[6]), h[0], h[1]) for h in P.HUSHES] + [(j(P.TAG), *P.VAR)] + [(q[1], q[0], q[0] + P.BLOW_OUT) for q in P.BLOW] + [(j(P.RESIGNED), P.RESIGN, P.C3), (j(P.END1), P.C3, P.B1), (j(P.END2 + [P.SMALL, P.SIGN]), P.E2, P.B1)]:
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
    for t0 in (0, 4, 9, 14, 19, 24, 29, 34, 38, 41):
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
    cells = [v[min(P.NF - 1, int(P.f_of(q["land"]) + 2))] for q in P.game()[0]] + [v[-1], v[0], v[1]] + [v[-1] * 0] * 9
    cv2.imwrite(str(P.BUILD / "stills/check_moves.jpg"), np.vstack([np.hstack(cells[k:k + 9]) for k in range(0, 36, 9)]))


if __name__ == "__main__":
    moves()
    beats()
    captions()
    if "final" in sys.argv:
        files()
