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

# moves 21 to 35 as written in the task for this film, from memory, before the file was fetched: an independent copy of the part that is shown
MEMORY = "Bxg7 Kxg7 Ne5 Rfd8 Qg4+ Kf8 Qf5 f6 Nd7+ Rxd7 Rxd7 Qc5 Qh7 Rc7 Qh8+ Kf7 Rd3 Nc4 Rfd1 Ne5 Qh7+ Ke6 Qg8+ Kf5 g4+ Kf4 Rd4+ Kf3 Qb3+"
VAL = dict(p=1, n=3, b=3, r=5, q=9, k=0)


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
            assert b.state(P.t_of(P.JUMP[1]) - .001)[0] == show(at[51]) and b.state(P.t_of(P.JUMP[1]) + .001)[0] == show(bd)
        sans.append(bd.san(mv))
        bd.push(mv)
        at[n] = bd.copy()
        if n in P.LAND:                                 # what the renderer puts on the squares right after the landing
            pos, q, _ = b.state(P.t_of(P.LAND[n]) + .001)
            assert pos == show(bd) and q is None, (n, mv)
    assert n == 69 and sorted(P.LAND) == [*range(41, 52), *range(60, 70)] and bd.fen() == final.fen() and b.state(P.DUR)[0] == show(bd)
    assert " ".join(sans[40:]) == MEMORY and g.headers["Result"] == "1-0" and g.headers["Date"][:4] == "1983" and "Niksic" in g.headers["Site"]
    print("moves: 21.Bxg7 to 35.Qb3+, %d of 29 plies shown (26...Qc5 to 30.Rfd1, 8 plies, left out at beat %d), legal, position = PGN after every one, moves 21 to 35 = second copy; nothing unplayed is shown" % (len(P.LAND), P.JUMP[1]))
    gaps = np.diff(sorted(b.t))
    print("seconds between landings: min %.2f, median %.2f, max %.2f" % (gaps.min(), np.median(gaps), gaps.max()))
    assert gaps.min() >= .6
    gm = list(g.mainline_moves())
    was = lambda n: at[n - 1].piece_at(gm[n - 1].to_square).symbol()
    # "20": born 13 April 1963; the tournament ran from late August to 12 September 1983
    assert all((1983 - 1963) - (d < (4, 13)) == 20 for d in ((8, 20), (9, 12)))
    # "he gave a bishop for one pawn"     "he gave a knight", "and took a rook"
    assert was(41) == "p" and was(42) == "B" and was(50) == "N" and was(51) == "r"
    # "no check. no capture."
    assert not at[43].is_check() and not at[42].is_capture(gm[42]) and sans[42] == "Ne5"
    # "one threat: mate on f7": if Black passes after 24.Qf5, 25.Qxf7 is mate, and it is the only mate in one
    x = at[47].copy()
    x.push(chess.Move.null())
    mates = [x.san(m) for m in x.legal_moves if (x.push(m), x.is_checkmate(), x.pop())[1]]
    print("  mates in one after 24.Qf5 if Black passes:", mates)
    assert mates == ["Qxf7#"]
    # "four moves later": 26...Qc5 to 30.Rfd1 = eight plies
    assert P.JUMP[0] - 51 - 1 == 8
    # "now every white move is a check": 31 to 35     "even a pawn gives check": 33.g4+
    assert all(at[n].is_check() for n in range(61, 70, 2)) and sans[64] == "g4+" and at[64].piece_at(gm[64].from_square).symbol() == "P" and at[65].checkers() == chess.SquareSet([chess.G4])
    # "into white's camp": f4 and f3 are in White's half     the red squares are the squares of the king
    ks = [(chess.square_name(at[n].king(chess.BLACK)), P.LAND.get(n, P.JUMP[1])) for n in range(42, 70, 2) if sans[n - 1][0] == "K"]
    assert ks == P.STEPS[1:] and P.STEPS[0][0] == chess.square_name(at[41].king(chess.BLACK)) == "g8" and at[69].king(chess.BLACK) == chess.F3
    print("  king:", *[q for q, _ in P.STEPS], "| king moves %d | checks %d" % (len(ks), sum(at[n].is_check() for n in range(41, 70, 2))))
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=128))
    val = {}
    for n, name in ((40, "20...Kg8 (first frame)"), (41, "21.Bxg7"), (43, "22.Ne5"), (47, "24.Qf5"), (59, "30.Rfd1"), (60, "30...Ne5"), (69, "35.Qb3+")):
        r = e.analyse(at[n], chess.engine.Limit(depth=22, time=40), multipv=2)
        v = val[n] = r[0]["score"].white()
        print("  Stockfish after %-24s depth %d: %s (second choice %s)  %s" % (name, r[0]["depth"], v, r[1]["score"].white(), at[n].variation_san(r[0]["pv"][:7])))
    r = e.analyse(at[42], chess.engine.Limit(depth=22, time=40), multipv=2)
    print("  White's choices at move 22:", [(at[42].san(q["pv"][0]), str(q["score"].white())) for q in r])
    assert at[42].san(r[0]["pv"][0]) == "Ne5" and r[0]["score"].white().score() - r[1]["score"].white().score() > 60      # the "!"
    assert val[60].score(mate_score=9999) - val[59].score() > 300                                                       # "a mistake"
    for m in at[69].legal_moves:                        # "every answer leads to mate"
        x = at[69].copy()
        x.push(m)
        s = e.analyse(x, chess.engine.Limit(depth=20, time=20))
        print("  35...%s: %s  %s" % (at[69].san(m), s["score"].white(), x.variation_san(s["pv"])))
        assert s["score"].white().is_mate() and s["score"].white().mate() > 0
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
    win = lambda o, b, d: np.max([o[int(1000 + 1000 * P.t_of(b + d)) + k] for k in range(-25, 25)])
    for name, o in bands:                               # folded over one beat, while the band plays: the bass drum is on the beat, not between
        v = [np.mean([win(o, b, d / 4) for b in range(0, 52)]) for d in range(4)]
        print("  %-9s mean rise at 0, 1/4, 1/2, 3/4 of a beat (dB):" % name, " ".join("%.1f" % q for q in v))
        assert name != "bass" or v[0] > max(v[1:]) + 5
    q = P.BEATS[:55]                                    # to beat 52, the last stroke of the band
    dev = 1000 * (q - np.polyval(np.polyfit(np.arange(len(q)), q, 1), np.arange(len(q))))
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
    for b in [P.SC, P.HOOK_OUT, P.END, P.SIGN_IN, P.TAG_OUT, P.JUMP[1], P.HUSHES[0][0], P.HUSHES[0][2]] + [q for c in P.CAPS for q in c[:2]] + [q for e in P.EVENTS if e[7][:3] == "cut" for q in (e[0], e[3])]:
        assert b == int(b), b
    print("  all landings within 1 frame of a measured onset; cuts and text changes on whole beats")


def captions():
    from draw import width
    for lines in [P.HOOK, P.WHY, [P.NAME_TAG], [P.SIGN], [q[1:] for q in P.BLOW], P.RESIGNED, P.HUSHES[0][6]] + [c[2] for c in P.CAPS]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045 and y <= 1600, (s, r, y)       # nothing below y = 1600: the buttons of the apps
    j = lambda q: " / ".join(v[0] for v in q)
    for s, a, z in [(j(P.HOOK), P.B0, P.HOOK_OUT), (P.WHY[0][0], P.SC, P.HOOK_OUT), (P.NAME_TAG[0], P.B0, P.TAG_OUT)] + [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [
            (j(P.HUSHES[0][6]), P.HUSHES[0][0], P.BF)] + [(q[1], q[0], q[0] + P.BLOW_OUT[q[0]]) for q in P.BLOW] + [(j(P.RESIGNED), P.END, P.B1), (P.SIGN[0], P.SIGN_IN, P.B1)]:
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
