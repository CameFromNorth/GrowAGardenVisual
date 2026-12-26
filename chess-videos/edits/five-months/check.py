"""check.py: moves, claims (Stockfish), beats, captions.   check.py final: the finished files too, and two contact sheets in build/.../stills"""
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
import shots as S                                       # noqa: E402

F = dict(song=P.ROOT / f"edits/private/{P.SLUG}.mp4", silent=P.ROOT / f"edits/out/{P.SLUG}_silent.mp4", sfx=P.ROOT / f"edits/out/{P.SLUG}_sfx.mp4")


def moves():
    g = chess.pgn.read_game(open(P.PGN))
    b = BD.Board.__new__(BD.Board)
    b.moves, final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    bd, k, at, san, cap = g.board(), 0, {0: g.board()}, {}, {}
    fmt = lambda x: {s: p.symbol() for s, p in x.piece_map().items()}
    for n, mv in enumerate(g.mainline_moves(), 1):
        assert mv in bd.legal_moves
        san[n] = bd.san(mv)
        cap[n] = "p" if bd.is_en_passant(mv) else bd.piece_at(mv.to_square).symbol().lower() if bd.is_capture(mv) else None
        if n in P.LAND:                                 # what the renderer shows just before the flight and right after the landing
            assert b.state(b.t[k] - b.dur(k) - .001)[0] == fmt(bd), n
        bd.push(mv)
        at[n] = bd.copy()
        if n in P.LAND:
            pos, q, _ = b.state(b.t[k] + .001)
            assert pos == fmt(bd) and q is None, (n, mv)
            k += 1
    assert n == 84 and k == len(P.LAND) == 39 and bd.fen() == final.fen()
    h = g.headers
    assert (h["Date"], h["Round"], h["Result"], h["White"][:6], h["Black"][:8]) == ("1985.11.09", "24", "0-1", "Karpov", "Kasparov")
    jump = [(a, c) for a, c in zip(P.PLIES, P.PLIES[1:]) if c != a + 1]
    assert jump == [(32, 50)] and (50 + 1) // 2 - (32 + 1) // 2 == 9                # one cut, "nine moves later"
    print("moves: 15.g4-16...Nd7 and 25...f5-42...Nd4+, %d plies, legal, picture = PGN before and after every one; one cut (16...Nd7 | 25...f5)" % k)
    # the prices
    print("captures:", ", ".join("%d%s%s takes %s" % ((n + 1) // 2, "." if n % 2 else "...", san[n], cap[n]) for n in cap if cap[n]))
    val = dict(p=1, n=3, b=3, r=5, q=9, k=0)
    mat = lambda n: sum(val[p.symbol().lower()] * (1 if p.color else -1) for p in at[n].piece_map().values())
    assert mat(54) == 0 and cap[55] == "p" and not any(cap[n] for n in range(56, 63)) and mat(62) == 1               # "he gave a pawn."
    assert cap[63] == "p" and cap[64] is None and mat(64) == 2                                                       # "then he gave one more."
    assert san[66] == "Nxe3" and cap[66] == "b" and san[67] == "Qxe3" and cap[67] == "n"                             # "a knight for a bishop."
    assert cap[71] == cap[73] == "p" and san[74] == "Rxb3" and cap[74] == "n" and cap[75] == "p"                     # "white took two more pawns." "he took a knight."
    assert san[82] == "Bxg2+" and cap[82] == "b" and san[83] == "Kxg2" and cap[83] == "b"                            # "a bishop for a bishop."
    assert [san[n] for n in (53, 59, 61)] == ["Rg3", "Rg4", "Rh4"] and chess.H4 in at[61].attackers(chess.WHITE, chess.H7) and at[61].king(chess.BLACK) == chess.G8      # "a rook came for his king."
    assert san[84] == "Nd4+" and list(bd.checkers()) == [chess.B2]                                                   # the knight steps aside, the rook gives the check
    x = bd.copy()
    for s in P.GHOST_SAN:
        x.push_san(s)
    assert x.is_checkmate()
    print("43.Kg1 Nf3+ 44.Kh1 Qg1 is mate:", x.fen())
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=256))
    ev = {}
    for n, name in ((49, "25.Rd1"), (50, "25...f5"), (55, "28.Bxb6"), (63, "32.fxg5"), (70, "35...Ba8"), (71, "36.Rxd6"), (78, "39...Kh8"), (79, "40.e5"), (84, "42...Nd4+")):
        r = e.analyse(at[n], chess.engine.Limit(depth=24, time=60))
        ev[n] = r["score"].white().score(mate_score=9999)
        print("  Stockfish after %-10s depth %d: %+.2f   %s" % (name, r["depth"], ev[n] / 100, at[n].variation_san(r["pv"][:6])))
    assert abs(ev[78]) < 60 and ev[79] < -400 and ev[84] < -400                     # "one pawn move too many."
    for m in bd.legal_moves:
        r = e.analyse(bd, chess.engine.Limit(depth=20), root_moves=[m])["score"].white()
        print("  42...Nd4+ 43.%-4s %s" % (bd.san(m), r))
        assert r.score(mate_score=9999) < -500
    e.quit()


def beats():
    """the drums as measured in the song (no grid assumed for the time of a drum): every landing against the nearest one"""
    import librosa
    from scipy.signal import butter, find_peaks, sosfilt
    sr = 48000
    y = librosa.load(str(P.SONG), sr=sr, mono=True, offset=P.SONG_IN - 1, duration=P.DUR + 2)[0]
    y = np.pad(y, (0, 3 * sr))                          # the recording ends with the film

    def rise(lo, hi):                                   # rise of the level in dB over 12 ms, one value a ms
        x = sosfilt(butter(2, [lo, hi], "bandpass", fs=sr, output="sos"), y) ** 2
        q = 10 * np.log10(np.convolve(x, np.ones(384) / 384, "full")[:len(x)][::48] + 1e-7)
        return np.maximum(0, q - np.concatenate([np.full(12, q[0]), q[:-12]]))
    low, high = rise(35, 140), rise(1800, 9000)
    ph = [np.mean([high[int(1000 + 1000 * P.t_of(b + d / 8)) + k] for b in range(1, P.B1 - 1, 2) for k in range(0, 12)]) for d in range(16)]
    print("claps folded over two beats, in eighths of a beat (dB):", " ".join("%.1f" % v for v in ph))
    assert np.argmax(ph) == 0                           # the claps are on the odd beats, not between them
    drums = []
    for name, o, ok in (("bass drum", low, lambda b: b % 4 == 0), ("clap", high, lambda b: b % 2 == 1)):
        for b in range(P.B0, P.B1):
            if ok(b):
                i = int(1000 * (1 + P.t_of(b)))
                w = o[i - 70:i + 71]
                pk = find_peaks(w, height=max(3.0, .35 * w.max()))[0]                    # every onset near the beat that counts (a voice can start close to a drum)
                assert len(pk), (name, b)
                k = int(min(pk, key=lambda q: abs(q - 70)))
                on = k - next((j for j in range(k) if w[k - j] < .5 * w[k]), 0)          # the start of the rise
                drums.append((on - 70 + i - 1000 - 0.0, name, b, float(w.max())))
    fold = {n: np.array([d[0] - 1000 * P.t_of(d[2]) for d in drums if d[1] == n]) for n in ("bass drum", "clap")}
    for n, v in fold.items():
        print("%s: %d measured, against the grid median %+.0f ms, 10-90 %% %+.0f to %+.0f ms" % (n, len(v), np.median(v), *np.percentile(v, (10, 90))))
    bad, last = 0, None
    print("  ply            on screen      drum in the song          error   beats since the last")
    for m in P.game()[0] + [dict(san=s + " (not played)", ply=85 + n, land=b) for n, (s, b) in enumerate(zip(P.GHOST_SAN, P.GHOST))]:
        t = P.t_of(m["land"])
        fr = int(np.ceil(t * P.FPS - .5)) / P.FPS       # first frame that shows the piece on its square (its picture is taken half a frame later)
        d = min(drums, key=lambda q: abs(q[0] / 1000 - t))
        e = 1000 * fr - d[0]
        off = m["land"] != int(m["land"]) or d[2] != m["land"]
        bad += abs(e) > 33.4 or abs(1000 * t - d[0]) > 33.4 or off
        print("  %-22s  frame %4d  %6.3f s   %-9s beat %2d %6.3f s  %+4.0f ms (sound %+4.0f)  %s%s" % ("%d%s%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"]), round(fr * P.FPS), fr, d[1], d[2] % 4 + 1, d[0] / 1000, e, 1000 * t - d[0], "" if last is None else m["land"] - last, "  OFF" if off else ""))
        last = m["land"]
    assert not bad, bad
    for b in [P.CH, P.CS, P.CUT, P.CF, P.C1, P.C2, P.C3, S.Fall.HIT]:
        assert b == int(b), b
    g = np.diff(sorted(P.LAND.values())) * P.T
    print("  all landings within 1 frame of a measured drum; seconds between them %.3f to %.3f, mean %.2f; picture cuts on whole beats" % (g.min(), g.max(), g.mean()))
    assert g.min() >= .5


def captions():
    from draw import width
    sh = R.Show.__new__(R.Show)
    sh.b = BD.Board.__new__(BD.Board)
    sh.b.moves, _ = P.game()
    sh.b.t = [P.t_of(m["land"]) for m in sh.b.moves]
    fr = [(i, P.b_of((i + .5) / P.FPS)) for i in range(P.NF)]
    for b0, b1, lines, come in R.CAPS:
        n = 0
        for i, b in fr:
            if not b0 <= b < b1 or b >= P.CF:
                continue
            c, d, ok = *((sh.base(b), sh.base(b + .06)) if sh.on_top(b) else (sh.cam(b), sh.cam(b + .06))), True
            for s, x, y, size, _, side in lines:
                dx, vx = sh.slide(b, b0, b1, side, come=come)
                p, q, r = c.pt(x + dx, y), c.pt(x + dx + width(s, size), y - .7 * size), d.pt(x + dx, y)
                ok &= abs(vx) < 9 and p[0] > -14 and q[0] < P.W + 8 and q[1] > 0 and abs(r[0] - p[0]) + abs(r[1] - p[1]) < 24
            n += ok
        print("  %-52s %5.2f - %5.2f s, readable %.2f s" % (" / ".join(q[0] for q in lines), P.t_of(b0), P.t_of(b1), n / P.FPS))
        assert n >= 27
    pics = [(R.HOOK, 0, P.CH), (R.SCORE, P.CH, P.CS), (R.FALL, P.CF, P.C1)]
    for blocks, s0, s1 in pics:
        for b0, b1, lines in blocks:
            print("  %-52s %5.2f - %5.2f s" % (" / ".join(q[0] for q in lines), P.t_of(max(b0, s0)), P.t_of(min(b1, s1))))
    print("  %-52s %5.2f - %5.2f s" % (R.TAG[0], P.t_of(.9), P.t_of(P.CH)))
    print("  %-52s %5.2f - %5.2f s" % ("if the king / hides on g1:   (not played)", P.t_of(P.C1 + .1), P.t_of(P.GHOST[3] + .5)))
    print("  %-52s %5.2f - %5.2f s" % ("mate.   (not played)", P.t_of(P.GHOST[3] - .35), P.t_of(P.C2)))
    for q in R.LAST:
        print("  %-52s %5.2f - %5.2f s" % (q[0], P.t_of(P.C2 + q[4]), P.t_of(P.C3)))
    away = [i for i, b in fr if P.CS + 1 < b < P.CF - .8 and sh.cam(b).z > 1.13]
    run = np.split(away, np.where(np.diff(away) > 1)[0] + 1)
    print("  camera away from the whole board:", " ".join("%.2f-%.2f s" % (r[0] / P.FPS, r[-1] / P.FPS) for r in run))
    assert max(len(r) for r in run) / P.FPS < 1.8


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
    for t0 in (.1, 4, 9, 14, 19, 24, 29, 34, 39, 43):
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
    lv = [20 * np.log10(np.sqrt(np.mean(mix[i:i + 2400] ** 2)) + 1e-6) for i in range(len(mix) - 28800, len(mix) - 2399, 2400)]
    print("  the last 0.6 s, dB rms every 50 ms:", " ".join("%.0f" % v for v in lv), "| rest of the recording after the film: %.0f dB" % (20 * np.log10(np.abs(src[int((P.SONG_IN + P.DUR) * 48000):]).max() + 1e-6)))
    assert lv[-1] < -60                                 # the song has ended by itself
    tp = A._true_peak_db(mix)
    print("  song version %.2f LUFS, true peak %.2f dBTP | sfx version true peak %.2f dBTP" % (pyln.Meter(48000).integrated_loudness(mix), tp, A._true_peak_db(pcm(F["sfx"]))))
    assert tp <= -1
    x = pcm(F["sfx"]).mean(1)                            # the hit sounds in the finished file against the landings
    q = np.array([np.sqrt(np.mean(x[i * 48:i * 48 + 96] ** 2)) for i in range(len(x) // 48 - 2)])
    err = []
    for m in P.game()[0]:
        i = int(1000 * P.t_of(m["land"]))
        err.append(int(np.diff(q[i - 60:i + 61]).argmax()) - 58 - (1000 * P.t_of(m["land"]) - i))
    print("  hit sounds in the finished file against the landings: %+.0f to %+.0f ms" % (min(err), max(err)))
    assert max(map(abs, err)) < 33
    w, h = 270, 480
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(F["song"]), "-vf", f"scale={w}:{h}:flags=area", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], capture_output=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    m = np.array([np.abs(v[i].astype(np.float32) - v[i + 1]).mean() for i in range(len(v) - 1)])
    print("frames %d, change per frame: median %.2f, still frames (< 0.3): %d" % (len(v), np.median(m), (m < .3).sum()))
    pick = np.linspace(0, P.NF - 1, 40).astype(int)
    cv2.imwrite(str(P.BUILD / "stills/check_sheet.jpg"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))
    cells = [v[min(P.NF - 1, int(P.f_of(q["land"]) + 2))] for q in P.game()[0]] + [v[-1], v[0], v[1]] + [v[-1] * 0] * 3
    cv2.imwrite(str(P.BUILD / "stills/check_moves.jpg"), np.vstack([np.hstack(cells[k:k + 9]) for k in range(0, 45, 9)]))


if __name__ == "__main__":
    if "captions" not in sys.argv:
        moves()
        beats()
    captions()
    if "final" in sys.argv:
        files()
