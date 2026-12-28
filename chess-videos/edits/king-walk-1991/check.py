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

# second copy of the game: a lichess study, https://lichess.org/study/35YXYVLY/rWCrhulf ("34. Kg5 { 1-0 Black resigns. }"); the PGN file is the masters database, game DH1VpdPy
STUDY = ("e4 Nf6 e5 Nd5 d4 d6 Nf3 g6 Bc4 Nb6 Bb3 Bg7 Qe2 Nc6 O-O O-O h3 a5 a4 dxe5 dxe5 Nd4 Nxd4 Qxd4 Re1 e6 Nd2 Nd5 Nf3 Qc5 Qe4 Qb4 Bc4 Nb6 b3 Nxc4 bxc4 Re8 Rd1 Qc5 Qh4 b6 "
         "Be3 Qc6 Bh6 Bh8 Rd8 Bb7 Rad1 Bg7 R8d7 Rf8 Bxg7 Kxg7 R1d4 Rae8 Qf6+ Kg8 h4 h5 Kh2 Rc8 Kg3 Rce8 Kf4 Bc8 Kg5")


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
        at[n] = bd.copy()
        if n in P.LAND:                                 # what the renderer puts on the squares right after the landing
            pos, q, _ = b.state(P.t_of(P.LAND[n]) + .001)
            assert pos == show(bd) and q is None, (n, mv)
    assert n == 67 and sorted(P.LAND) == list(range(61, 68)) and bd.fen() == final.fen()
    assert " ".join(sans) == STUDY and g.headers["Result"] == "1-0"
    for b0, b1, line, small in P.LINES:                     # the lines that were not played
        v = at[67].copy()
        assert b.state(P.t_of(b0) + .001)[0] == show(v)
        for san, land in line:
            v.push_san(san)
            assert b.state(P.t_of(land) + .001)[0] == show(v) and b0 < land < b1
        assert v.is_checkmate() and b.state(P.t_of(b1) + .001)[0] == show(at[67])
        text = " ".join(t[0] for t in small[1:]).split()
        assert [w.split("...")[-1].split(".")[-1] for w in text] == [s for s, _ in line]
    print("moves: 31.Kh2 to 34.Kg5, 7 plies, legal, position = PGN after every one, PGN = lichess masters = lichess study; both unplayed lines are legal and end in mate, always labelled")
    gaps = np.diff(sorted(b.t))
    print("seconds between landings: min %.2f, median %.2f, max %.2f" % (gaps.min(), np.median(gaps), gaps.max()))
    assert gaps.min() >= .6
    end = at[67]
    # the hook: he had castled, and 31.Kh2 is the first king move since
    assert sans[14] == "O-O" and not [s for s in sans[15:60:1][1::2] if s[0] == "K"] and sans[60] == "Kh2"
    walk = [chess.square_name(at[n].king(chess.WHITE)) for n in (60, 61, 63, 65, 67)]
    assert walk == [q for q, _ in P.STEPS] and [P.LAND[n] for n in (61, 63, 65, 67)] == [q for _, q in P.STEPS[1:]]
    assert chess.popcount(at[65].queens) == 2                      # "both queens are still on"
    assert at[66].is_attacked_by(chess.BLACK, chess.D7) and chess.C8 in at[66].attackers(chess.BLACK, chess.D7) and end.piece_at(chess.D7).symbol() == "R"     # "black attacks his rook", "he leaves it there"
    x = end.copy()                                      # "he wants h6, then mate on g7": with a free move for White
    x.push(chess.Move.null())
    x.push_san("Kh6")
    x.push(chess.Move.null())
    x.push_san("Qg7")
    assert x.is_checkmate()
    checks = [end.san(m) for m in end.legal_moves if end.gives_check(m)]
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=256))
    assert end.legal_moves.count() == 18
    out = {}
    for m in list(end.legal_moves):                     # "18 ways to answer Kg5, all of them end in mate"
        s = end.san(m)
        end.push(m)
        r = e.analyse(end, chess.engine.Limit(depth=30, mate=5, time=60))
        out[s] = r["score"].white()
        assert out[s].is_mate() and 0 < out[s].mate() <= 5, (s, out[s])
        end.pop()
    print("  after 34.Kg5: 18 legal moves, checks among them: %s; white mates in:" % (checks or "none"), " ".join("%s %d" % (s, v.mate()) for s, v in out.items()))
    assert out["Bxd7"].mate() == 2 and out["Kh7"].mate() == 5 == max(v.mate() for v in out.values())
    r = e.analyse(at[66], chess.engine.Limit(depth=24, time=60), multipv=2)
    print("  before 34.Kg5: " + " | ".join("%s %s" % (at[66].san(q["pv"][0]), q["score"].white()) for q in r))
    assert at[66].san(r[0]["pv"][0]) == "Kg5" and r[0]["score"].white().is_mate() and not r[1]["score"].white().is_mate()       # the "!" of 34.Kg5!
    for n, name in ((60, "30...h5 (first frame)"), (61, "31.Kh2"), (63, "32.Kg3"), (65, "33.Kf4")):
        r = e.analyse(at[n], chess.engine.Limit(depth=22, time=40))
        print("  Stockfish after %-22s depth %d: %s   %s" % (name, r["depth"], r["score"].white(), at[n].variation_san(r["pv"][:7])))
    e.quit()


def beats():
    """every landing (picture and sound) against the onset measured in the song next to it; the table of the plan is not used to find the onset"""
    from scipy.signal import butter, find_peaks, sosfiltfilt
    y = P.song()[round((P.SONG_IN - 1) * 48000):round((P.SONG_IN + P.DUR + 1) * 48000)].mean(1)
    y = np.r_[y, np.zeros(48000)]

    def rise(lo, hi, ms, d):                            # rise of the level in dB, one value a ms, centred
        x = sosfiltfilt(butter(2, [lo, hi], "bandpass", fs=48000, output="sos"), y) ** 2
        q = 10 * np.log10(np.convolve(x, np.ones(ms * 48) / ms / 48, "same")[::48] + 1e-6)
        r = np.zeros_like(q)
        r[d:-d] = np.maximum(0, q[2 * d:] - q[:-2 * d])
        return r / r.std()
    on = rise(35, 120, 16, 10) + .7 * rise(120, 400, 8, 8) + .6 * rise(500, 2500, 6, 6) + rise(1500, 6000, 5, 6) + .6 * rise(6000, 14000, 4, 6)
    on = np.convolve(on, np.hanning(15) / 7, "same")
    at = lambda b: int(round(1000 * (1 + P.t_of(b))))
    odd, even = ([on[at(b) - 12:at(b) + 13].max() for b in range(s, 122, 2)] for s in (41, 42))
    half = [on[at(b + .5) - 12:at(b + .5) + 13].max() for b in range(41, 121)]
    print("mean onset strength on the odd beats %.1f, on the even beats %.1f, half-way between %.1f; whole stretch median of all ms %.1f" % (np.mean(odd), np.mean(even), np.mean(half), np.median(on)))
    bad, last = 0, None
    print("  ply                         on screen       onset in the song  strength   picture  sound   beats since the last")
    for m in P.game()[0]:
        b, t = m["land"], P.t_of(m["land"])
        i = at(b)
        w = on[i - 70:i + 71]
        pk = find_peaks(w, height=max(3.0, .4 * w.max()))[0]
        d = min((int(k) - 70 for k in pk), key=abs)
        fr = int(np.ceil(t * P.FPS - .5))               # first frame that shows the piece on its square
        e, off = 1000 * (fr / P.FPS - t) - d, b % 2 != 1
        bad += abs(e) > 33.4 or abs(d) > 33.4 or off
        print("  %-26s  frame %4d  %6.3f s  beat %3d  %6.3f s   %4.1f    %+4.0f ms  %+4.0f ms   %s%s" % (P.label(m), fr, fr / P.FPS, b, t + d / 1000, w[70 + d], e, -d, "" if last is None else b - last,
              "  OFF" if abs(e) > 33.4 or abs(d) > 33.4 or off else ""))
        last = b
    assert not bad, bad
    for b in [P.SC, P.HOOK_OUT, P.END, P.RESIGN, P.SIGN_IN, P.TAG_OUT, P.HUSHES[0][0], P.HUSHES[0][2]] + [q for c in P.CAPS for q in c[:2]] + [q for l in P.LINES for q in l[:2]]:
        assert b == int(b), b
    top = sorted(((on[at(b) - 12:at(b) + 13].max(), b) for b in range(57, 122)), reverse=True)[:6]
    print("  strongest onsets from beat 57 on (strength, beat):", " ".join("%.1f/%d" % q for q in top))


def captions():
    from draw import width
    for lines in [P.HOOK, P.WHY, [P.NAME_TAG], [P.SIGN], [q[1:] for q in P.BLOW], P.RESIGNED, P.HUSHES[0][6]] + [c[2] for c in P.CAPS] + [l[3] for l in P.LINES]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045 and y <= 1600 and y - .73 * size >= 120, (s, r, y)      # nothing under the buttons of the apps
    j = lambda q: " / ".join(v[0] for v in q)
    h = P.HUSHES[0]
    for s, a, z in sorted([(j(P.HOOK), P.B0, P.HOOK_OUT), (P.WHY[0][0], P.SC, P.HOOK_OUT), (P.NAME_TAG[0], P.B0, P.TAG_OUT)] + [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [
            (h[6][0][0], h[0], P.BF), (h[6][1][0], h[2], P.BF), (P.BLOW[0][1], P.BF, P.BF + P.BLOW_OUT), (j(P.RESIGNED), P.END, P.B1), (P.SIGN[0], P.SIGN_IN, P.B1)] +
            [(j(l[3]), *l[:2]) for l in P.LINES], key=lambda q: q[1]):
        print("  %-90s %5.2f - %5.2f s" % (s, max(0, P.t_of(a)), min(P.DUR, P.t_of(z))))


def files():
    import cv2
    import pyloudnorm as pyln
    from engine2 import audio as A
    for n, f in F.items():
        q = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True)
        p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(f)], capture_output=True, text=True).stdout)
        print("%s: %.1f MB, decode errors %d |" % (n, f.stat().st_size / 1e6, len(q.stderr.splitlines())),
              " | ".join(" ".join(str(s.get(k, "")) for k in ("codec_name", "pix_fmt", "width", "height", "r_frame_rate", "nb_frames", "sample_rate", "duration")) for s in p["streams"]))
        assert not q.stderr and f.stat().st_size < 60e6 and int(p["streams"][0]["nb_frames"]) == P.NF
    pcm = lambda f: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vn", "-ar", "48000", "-ac", "2", "-f", "f32le", "-"], capture_output=True).stdout, np.float32).reshape(-1, 2).astype(np.float64)
    mix, src = pcm(F["song"]), P.song()
    got = []
    for t0 in (0.6, 4, 8, 12, 16, 20, 24, 26):
        a = mix[int(t0 * 48000):int((t0 + 1.2) * 48000)].mean(1)
        c0 = int((P.SONG_IN + t0) * 48000)
        o = max(range(-300, 301), key=lambda o: float(np.dot(a, src[c0 + o:c0 + o + len(a)].mean(1))))
        s = src[c0 + o:c0 + o + len(a)].mean(1)
        k = np.dot(a, s) / np.dot(s, s)
        got.append((o / 48, 20 * np.log10(k)))
        print("  song at %4.1f s: offset %+.2f ms, gain %.2f dB, rest %.0f dB" % (t0, *got[-1], 20 * np.log10(np.std(a - k * s) / np.std(a))))
    got = np.array(got)
    assert np.ptp(got[:, 0]) < .1 and np.ptp(got[:, 1]) < .4
    print("  -> one uncut stretch, one gain")
    print("  loudness per second (dB rms):", " ".join("%.1f" % (10 * np.log10(np.mean(mix[i * 48000:(i + 1) * 48000] ** 2) + 1e-12)) for i in range(int(P.DUR) + 1)))
    print("  last 2 s in quarters (dB rms):", " ".join("%.0f" % (10 * np.log10(np.mean(mix[int((P.DUR - 2 + i / 4) * 48000):int((P.DUR - 1.75 + i / 4) * 48000)] ** 2) + 1e-12)) for i in range(8)))
    tp = A._true_peak_db(mix)
    print("  song version %.2f LUFS, true peak %.2f dBTP | sfx version true peak %.2f dBTP" % (pyln.Meter(48000).integrated_loudness(mix), tp, A._true_peak_db(pcm(F["sfx"]))))
    assert tp <= -1
    w, h = 270, 480
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(F["song"]), "-vf", f"scale={w}:{h}:flags=area", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], capture_output=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    m = np.array([np.abs(v[i].astype(np.float32) - v[i + 1]).mean() for i in range(len(v) - 1)])
    print("frames %d, change per frame: median %.2f, still frames (< 0.3): %d" % (len(v), np.median(m), (m < .3).sum()))
    pick = np.linspace(0, P.NF - 1, 40).astype(int)
    cv2.imwrite(str(P.BUILD / "stills/check_sheet.jpg"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))
    cells = [v[min(P.NF - 1, int(P.f_of(q["land"]) + 2))] for q in P.game()[0]] + [v[-3], v[-1], v[0], v[1], v[4], v[8]]
    cv2.imwrite(str(P.BUILD / "stills/check_moves.jpg"), np.vstack([np.hstack(cells[k:k + 9]) for k in range(0, 27, 9)]))


if __name__ == "__main__":
    moves()
    beats()
    captions()
    if "final" in sys.argv:
        files()
