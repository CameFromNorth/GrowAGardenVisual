"""Moves, claims (Stockfish), beats, captions.   check.py final: the finished files too, and two contact sheets"""
import json
import subprocess
import sys
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import plan as P                                        # noqa: E402
import board as BD                                      # noqa: E402

F = dict(song=P.ROOT / f"edits/private/{P.NAME}.mp4", silent=P.ROOT / f"edits/out/{P.NAME}_silent.mp4", sfx=P.ROOT / f"edits/out/{P.NAME}_sfx.mp4")

# the game as remembered by the author of the task and typed in from memory before the file was fetched: an independent copy of the score in the PGN
MEMORY = ("e4 c5 Nf3 e6 Nc3 a6 Be2 Nc6 d4 cxd4 Nxd4 Qc7 O-O Nf6 Be3 Be7 f4 d6 Kh1 O-O Qe1 Nxd4 Bxd4 b5 Qg3 Bb7 a3 Rad8 Rae1 Rd7 Bd3 Qd8 Qh3 g6 f5 e5 Be3 Re8 fxg6 hxg6 "
          "Nd5 Nxd5 Rxf7 Kxf7 Qh7+ Ke6 exd5+ Kxd5 Be4+ Kxe4 Qf7 Bf6 Bd2+ Kd4 Be3+ Ke4 Qb3 Kf5 Rf1+ Kg4 Qd3 Bxg2+ Kxg2 Qa8+ Kg1 Bg5 Qe2+ Kh4 Bf2+ Kh3 Be1")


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
        if n == P.JUMP[0]:                              # the cut: before it the last shown position, after it the one before the next shown move
            assert b.state(P.t_of(P.JUMP[1]) - .001)[0] == show(at[60]) and b.state(P.t_of(P.JUMP[1]) + .001)[0] == show(bd)
        sans.append(bd.san(mv))
        bd.push(mv)
        at[n] = bd.copy()                               # the position after ply n
        if n in P.LAND:                                 # what the renderer puts on the squares right after the landing
            pos, q, _ = b.state(P.t_of(P.LAND[n]) + .001)
            assert pos == show(bd) and q is None, (n, mv)
    assert n == 71 and sorted(P.LAND) == [*range(43, 61), *range(67, 72)] and bd.fen() == final.fen()
    assert " ".join(sans) == MEMORY and g.headers["Result"] == "1-0" and g.headers["Date"] == "2015.07.03" and "Danzhou" in g.headers["Site"]
    v = at[P.LINE_AT].copy()                            # the line that was not played
    for san, land in P.LINE:
        v.push_san(san)
        assert b.state(P.t_of(land) + .001)[0] == show(v) and P.VAR[0] < land < P.VAR[1]
    assert v.is_checkmate() and b.state(P.t_of(P.VAR[1]) + .001)[0] == show(at[71]) == b.state(P.DUR)[0]
    print("moves: 22.Rxf7 to 36.Be1, %d of 29 plies shown (31.Qd3 to 33...Bg5 left out at beat %d), legal, position = PGN after every one, PGN = second copy; 36...e4 37.Qg2# is mate, tagged from beat %d to %d"
          % (len(P.LAND), P.JUMP[1], *P.VAR))
    gaps = np.diff(sorted(b.t))
    print("seconds between landings: min %.2f, median %.2f, max %.2f" % (gaps.min(), np.median(gaps), gaps.max()))
    assert gaps.min() >= .6
    g_moves = list(g.mainline_moves())
    K = lambda n: at[n].king(chess.BLACK)
    kings = lambda n: [at[n].san(m) for m in at[n].legal_moves if m.from_square == K(n)]
    # "wei yi, 16": born 2 June 1999, played 3 July 2015
    assert (2015 - 1999) - ((7, 3) < (6, 2)) == 16
    # "he gave a rook": 22.Rxf7 takes a pawn, 22...Kxf7 the rook     "a bishop": 25.Be4+ Kxe4
    was = lambda n: at[n - 1].piece_at(g_moves[n - 1].to_square).symbol()
    assert was(43) == "p" and was(44) == "R" and was(50) == "B" and sans[42] == "Rxf7" and sans[43] == "Kxf7" and sans[49] == "Kxe4"
    # "no check this time": 26.Qf7      "quiet again": 29.Qb3      36.Be1
    assert not any(at[n].is_check() or at[n - 1].is_capture(g_moves[n - 1]) for n in (51, 57, 71)) and all(at[n].is_check() for n in (45, 47, 49, 53, 55))
    # "the checks are back": 26...Bf6 27.Bd2+ Kd4 28.Be3+
    assert [at[n].is_check() for n in (51, 53, 55)] == [False, True, True]
    # "one square left": 28...Ke4 is the only legal move after 28.Be3+
    assert [at[55].san(m) for m in at[55].legal_moves] == ["Ke4"] == [sans[55]]
    # "it threatens mate": if Black passes after 29.Qb3, 30.Qd3 is mate
    x = at[57].copy()
    x.push(chess.Move.null())
    x.push_san("Qd3")
    assert x.is_checkmate()
    # "three moves later": 31, 32 and 33; the king stays on g4 in them     "on the wrong side": White's half of the board
    assert K(60) == K(66) == chess.G4 and 33 - 30 == 3 and chess.square_rank(chess.G4) < 4
    # "eight checks. ten king moves.": counted from 22.Rxf7 to 35...Kh3
    ch, km = [sans[n - 1] for n in range(43, 71, 2) if at[n].is_check()], [sans[n - 1] for n in range(44, 71, 2) if sans[n - 1][0] == "K"]
    print("  checks:", *ch, "| king moves:", *km)
    assert len(ch) == 8 and len(km) == 10
    assert [(chess.square_name(K(n)), P.LAND[n]) for n in range(44, 71, 2) if n in P.LAND and sans[n - 1][0] == "K"] == P.STEPS[1:] and P.STEPS[0][0] == chess.square_name(K(43)) == "g8"
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=256))
    for n, name in ((42, "21...Nxd5 (first frame)"), (43, "22.Rxf7"), (50, "25...Kxe4"), (51, "26.Qf7"), (57, "29.Qb3"), (71, "36.Be1 (end)")):
        r = e.analyse(at[n], chess.engine.Limit(depth=22, time=60))
        v = r["score"].white()
        print("  Stockfish 17 after %-24s depth %d: %s   %s" % (name, r["depth"], v, at[n].variation_san(r["pv"][:7])))
        assert v.score(mate_score=9999) > 350
    assert v.is_mate() and v.mate() == 6                # "the best defence lasts 6 moves"
    bad = 0                                             # "whatever black plays, it is mate": every legal answer
    for m in at[71].legal_moves:
        x = at[71].copy()
        x.push(m)
        s = e.analyse(x, chess.engine.Limit(depth=24, time=20, mate=6))["score"].white()
        bad += not (s.is_mate() and s.mate() > 0)
    print("  after 36.Be1: %d legal answers, without a forced mate: %d" % (at[71].legal_moves.count(), bad))
    assert not bad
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
    bands = [("bass", rise(35, 140)), ("low mid", rise(140, 600)), ("mid", rise(600, 1800)), ("snare/hat", rise(1800, 9000))]
    # folded over one beat: the strokes are on the beat and on its half, not between them; the snare of the drum break tells the beat from the half beat
    win = lambda o, b, d: np.max([o[int(1000 + 1000 * P.t_of(b + d)) + k] for k in range(-25, 25)])
    for name, o in bands:
        print("  %-9s mean rise at 0, 1/4, 1/2, 3/4 of a beat (dB):" % name, " ".join("%.1f" % np.mean([win(o, b, d / 4) for b in range(0, 41)]) for d in range(4)),
              "| drum break, beats 0 to 9:", " ".join("%.1f" % np.mean([win(o, b, d / 4) for b in range(0, 9)]) for d in range(4)))
    h = bands[3][1]
    on, half = np.mean([win(h, b, 0) for b in range(0, 9)]), np.mean([win(h, b, .5) for b in range(0, 9)])
    assert on > half + 3, (on, half)                    # the snare is on our beats, the lighter strokes on the halves
    dev = 1000 * (P.BEATS - np.polyval(np.polyfit(np.arange(len(P.BEATS)), P.BEATS, 1), np.arange(len(P.BEATS))))
    print("  beats against a straight grid: worst %.0f ms" % np.abs(dev).max())
    assert np.abs(dev).max() < 25
    bad, last = 0, None
    print("  ply                         on screen       onset in the song (band, rise)              picture  sound   beats since the last")
    for m in sorted(P.game()[0], key=lambda m: m["land"]) + [dict(ply=0, san="black resigned.", var=False, land=P.END)]:
        b, t = m["land"], P.t_of(m["land"])
        i, c = int(round(1000 * (1 + t))), []
        for name, o in bands:
            w = o[i - 80:i + 81]
            for k in map(int, find_peaks(w, height=max(3.5, .5 * w.max()))[0]):
                s = next((j for j in range(k) if w[k - j] < .5 * w[k]), 0)      # the start of the rise
                c.append((w[k], k - s - 80, name))
        near = [q for q in c if abs(q[1]) <= 33.4]
        assert near, (m["san"], c)
        r, d, name = max(near)                          # the strongest stroke within a frame
        top = max(c)[0]
        fr = int(np.ceil(t * P.FPS - .5))               # first frame that shows the piece on its square
        e, off = 1000 * (fr / P.FPS - t) - d, b != int(b)
        bad += abs(e) > 33.4 or off
        print("  %-26s  frame %4d  %6.3f s  beat %2d  %6.3f s  %-9s %4.1f dB   %+4.0f ms  %+4.0f ms   %s%s" % ("%d%s%s%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"], " (not played)" if m["var"] else "") if m["ply"] else m["san"],
              fr, fr / P.FPS, b, t + d / 1000, name, r, e, -d, "" if last is None else b - last, "  OFF" if abs(e) > 33.4 or off else ""))
        last = b
    assert not bad, bad
    for b in [P.SC, P.HOOK_OUT, P.END, P.SIGN_IN, P.TAG_OUT, P.JUMP[1], *P.VAR, P.HUSHES[0][0], P.HUSHES[0][2]] + [q for c in P.CAPS for q in c[:2]] + [q for e in P.EVENTS if e[7][:3] == "cut" for q in (e[0], e[3])]:
        assert b == int(b), b
    print("  all landings within 1 frame of a measured onset; cuts and text changes on whole beats")


def captions():
    from draw import width
    for lines in [P.HOOK, P.WHY, P.TAG, [P.NAME_TAG], [P.SIGN], [q[1:] for q in P.BLOW], P.RESIGNED, P.HUSHES[0][6]] + [c[2] for c in P.CAPS]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045 and y <= 1600, (s, r, y)       # nothing below y = 1600: the buttons of the apps
    j = lambda q: " / ".join(v[0] for v in q)
    for s, a, z in [(j(P.HOOK), P.B0, P.HOOK_OUT), (P.WHY[0][0], P.SC, P.HOOK_OUT), (P.NAME_TAG[0], P.B0, P.TAG_OUT)] + [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [
            (j(P.HUSHES[0][6]), P.HUSHES[0][0], P.BF)] + [(q[1], q[0], q[0] + P.BLOW_OUT) for q in P.BLOW] + [(j(P.TAG), *P.VAR), (j(P.RESIGNED), P.END, P.B1), (P.SIGN[0], P.SIGN_IN, P.B1)]:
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
    for t0 in (0, 4, 8, 12, 16, 20, 24, 28):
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
    cv2.imwrite(str(P.BUILD / "check_sheet.jpg"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))
    cells = [v[min(P.NF - 1, int(P.f_of(q["land"]) + 2))] for q in P.game()[0]] + [v[-1], v[0], v[1]] 
    cv2.imwrite(str(P.BUILD / "check_moves.jpg"), np.vstack([np.hstack((cells + [v[-1] * 0] * 9)[k:k + 9]) for k in range(0, len(cells), 9)]))


if __name__ == "__main__":
    moves()
    beats()
    captions()
    if "final" in sys.argv:
        files()
