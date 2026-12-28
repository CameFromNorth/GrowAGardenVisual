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

# the game as remembered by the author, typed in before the file was fetched: an independent copy of the score in the PGN
MEMORY = ("e4 c6 d3 d5 Nd2 e5 Ngf3 Nd7 d4 dxe4 Nxe4 exd4 Qxd4 Ngf6 Bg5 Be7 O-O-O O-O Nd6 Qa5 Bc4 b5 Bd2 Qa6 Nf5 Bd8 Qh4 bxc4 Qg5 Nh5 Nh6+ Kh8 Qxh5 Qxa2 Bc3 Nf6 "
          "Qxf7 Qa1+ Kd2 Rxf7 Nxf7+ Kg8 Rxa1 Kxf7 Ne5+ Ke6 Nxc6 Ne4+ Ke3 Bb6+ Bd4")


def moves():
    g = chess.pgn.read_game(open(P.PGN))
    b = BD.Board.__new__(BD.Board)
    b.moves, final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    bd, sans, at = g.board(), [], {}
    show = lambda x: {s: p.symbol() for s, p in x.piece_map().items()}
    for n, mv in enumerate(g.mainline_moves(), 1):
        assert mv in bd.legal_moves
        if n == 37:                                     # the first frame shows the position before the queen lands
            assert b.state(0)[0] == show(bd)
        sans.append(bd.san(mv))
        bd.push(mv)
        at[n] = bd.copy()                               # the position after ply n
        if n in P.LAND:                                 # what the renderer puts on the squares right after the landing
            pos, q, _ = b.state(P.t_of(P.LAND[n]) + .001)
            assert pos == show(bd) and q is None, (n, mv)
    assert n == 51 and sorted(P.LAND) == [*range(37, 52)] and bd.fen() == final.fen()
    assert " ".join(sans) == MEMORY and g.headers["Result"] == "1-0" and g.headers["Date"] == "1959.09.18" and g.headers["Round"] == "8"
    v = at[P.LINE_AT].copy()                            # the line that was not played
    for san, land in P.LINE:
        v.push_san(san)
        assert b.state(P.t_of(land) + .001)[0] == show(v) and P.VAR[0] < land < P.VAR[1]
    assert v.is_checkmate() and b.state(P.t_of(P.VAR[1]) + .001)[0] == show(at[37]) and b.state(P.DUR)[0] == show(at[51])
    print("moves: 19.Qxf7 to 26.Bd4, all 15 plies shown, legal, position = PGN after every one, PGN = second copy; 19...Rxf7 20.Rxd8+ Ng8 21.Nxf7# is mate, tagged from beat %d to %d (%.1f s), %d of %d landings"
          % (*P.VAR, P.t_of(P.VAR[1]) - P.t_of(P.VAR[0]), len(P.LINE), len(b.t)))
    gaps = np.diff(sorted(b.t))
    print("seconds between landings: min %.2f, median %.2f, max %.2f" % (gaps.min(), np.median(gaps), gaps.max()))
    assert gaps.min() >= .6
    mv = list(g.mainline_moves())
    # "mikhail tal, 22": born 9 November 1936, played 18 September 1959
    assert (1959 - 1936) - ((9, 18) < (11, 9)) == 22
    # "he offered his queen": the rook can take it on f7, and on ply 40 does
    assert "Rxf7" in [at[37].san(m) for m in at[37].legal_moves] and sans[39] == "Rxf7" and at[39].piece_at(chess.F7).symbol() == "Q"
    # "so smyslov checks first"      "white's king blocks his rook": Kd2 is the only legal move; before it Rd1 attacks d8, after it no longer
    assert at[38].is_check() and [at[38].san(m) for m in at[38].legal_moves] == ["Kd2"]
    assert at[37].is_attacked_by(True, chess.D8) and chess.D1 in at[37].attackers(True, chess.D8) and chess.D1 not in at[39].attackers(True, chess.D8)
    # "a queen for a queen", "a rook for a knight": all captures from 19...Rxf7 on   "and takes a pawn"
    took = lambda n: at[n - 1].piece_at(mv[n - 1].to_square).symbol() if at[n - 1].is_capture(mv[n - 1]) else None
    caps = {n: took(n) for n in range(37, 52) if took(n)}
    print("  captures:", {sans[n - 1]: c for n, c in caps.items()})
    assert caps == {37: "p", 40: "Q", 41: "r", 43: "q", 44: "N", 47: "p"}
    # "the other knight joins in": from f3, the first one fell on f7      "black checks. and checks again."
    assert mv[44].from_square == chess.F3 and at[48].is_check() and at[50].is_check() and not at[49].is_check()
    # "this time he blocks": the king moved out of the two checks before, now a piece stands between; "and strikes back": the bishop attacks b6
    assert [sans[n][0] for n in (38, 48, 50)] == ["K", "K", "B"] and chess.D4 in at[51].attackers(True, chess.B6)
    # "two black pieces attacked": every black piece or king attacked by White in the last position
    hit = [chess.square_name(s) + p.symbol() for s, p in at[51].piece_map().items() if not p.color and p.symbol() != "p" and at[51].attackers(True, s)]
    print("  black pieces attacked at the end:", *hit)
    assert sorted(hit) == ["b6b", "e4n"] and not at[51].is_check()
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=128))
    for n, name in ((36, "18...Nf6 (first frame)"), (37, "19.Qxf7"), (39, "20.Kd2"), (44, "22...Kxf7"), (47, "24.Nxc6"), (51, "26.Bd4 (end)")):
        r = e.analyse(at[n], chess.engine.Limit(depth=18, time=30))
        v = r["score"].white()
        print("  Stockfish after %-23s depth %d: %s   %s" % (name, r["depth"], v, at[n].variation_san(r["pv"][:7])))
        assert v.score(mate_score=9999) > 300
    x = at[37].copy()                                   # "every defence is mate by move 22": all answers to 20.Rxd8+
    x.push_san("Rxf7")
    x.push_san("Rxd8+")
    for m in x.legal_moves:
        y = x.copy()
        y.push(m)
        r = e.analyse(y, chess.engine.Limit(depth=14))
        v = r["score"].white()
        print("  not played, 20...%s: mate in %s, %s" % (x.san(m), v.mate(), y.variation_san(r["pv"])))
        assert v.is_mate() and 0 < v.mate() <= 2
    e.quit()


def beats():
    """every landing (picture and sound) against the stroke measured in the song next to it; the bands are measured anew here"""
    from scipy.signal import butter, find_peaks, sosfilt
    sr = 48000
    a = int((P.SONG_IN - 1) * sr)
    y = P.song(sr)[a:a + int((P.DUR + 2) * sr)].mean(1)

    def rise(lo, hi, ms):                               # rise of the level in dB, one value a ms
        x = sosfilt(butter(4, [lo, hi], "bandpass", fs=sr, output="sos"), y) ** 2
        q = 10 * np.log10(np.convolve(x, np.ones(192) / 192, "full")[:len(x)][::48] + 1e-6)
        return np.maximum(0, q - np.concatenate([np.full(ms, q[0]), q[:-ms]]))
    bands = [("bass", rise(70, 140, 14)), ("snare", rise(140, 400, 10)), ("click", rise(6000, 16000, 6))]
    # folded over two beats: where the strokes are (offset from our grid, in quarters of a beat)
    mean = lambda o, d, odd: np.mean([o[int(1000 + 1000 * P.t_of(b + d)) + k] for b in range(odd, 32, 2) for k in range(-3, 9)])
    for name, o in bands:
        print("  %-6s mean rise at 0, 1/4, 1/2, 3/4 after a drum beat: %s | after a snare beat: %s" % (name, " ".join("%.1f" % mean(o, d / 4, 0) for d in range(4)), " ".join("%.1f" % mean(o, d / 4, 1) for d in range(4))))
    c = bands[2][1]
    assert mean(c, 0, 0) > 1.7 * mean(c, .5, 0) and mean(c, 0, 1) > 1.7 * mean(c, .5, 1)
    dev = []                                            # does the grid drift?  the snare clicks, one by one
    for b in range(1, 32, 2):
        i = int(round(1000 * (1 + P.t_of(b))))
        w = c[i - 12:i + 13]
        if w.max() > 5:
            dev.append(int(w.argmax()) - 12)
    print("  snare clicks against the grid (ms):", *dev)
    assert len(dev) > 8 and np.abs(dev).max() <= 12
    bad, last = 0, None
    print("  ply                         on screen       stroke in the song (band, rise)             picture  sound   beats since the last")
    for m in sorted(P.game()[0], key=lambda m: m["land"]) + [dict(ply=0, san="smyslov resigned.", var=False, land=P.END)]:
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
        fr = int(np.ceil(t * P.FPS - .5))               # first frame that shows the piece on its square
        e, off = 1000 * (fr / P.FPS - t) - d, b != int(b)
        grid = 1000 * (fr / P.FPS - t)
        bad += abs(e) > 33.4 or off
        print("  %-26s  frame %4d  %6.3f s  beat %2d %s  %6.3f s  %-5s %4.1f dB   %+4.0f ms (grid %+3.0f)  %+4.0f ms   %s%s" % ("%d%s%s%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"], " (not played)" if m["var"] else "") if m["ply"] else m["san"],
              fr, fr / P.FPS, b, "drum " if b % 2 == 0 else "snare", t + d / 1000, name, r, e, grid, -d, "" if last is None else b - last, "  OFF" if abs(e) > 33.4 or off else ""))
        last = b
    assert not bad, bad
    for b in [P.SC, P.HOOK_OUT, P.END, P.SIGN_IN, P.TAG_OUT, *P.VAR, *P.TAG2] + [q for h in P.HUSHES for q in (h[0], h[2])] + [q for c in P.CAPS for q in c[:2]] + [q for e in P.EVENTS if e[7][:3] == "cut" for q in (e[0], e[3])]:
        assert b == int(b), b
    print("  all landings within 1 frame of a measured stroke; cuts and text changes on whole beats")


def captions():
    from draw import width
    for lines in [P.HOOK, P.WHY, P.TAG, [P.NAME_TAG], [P.NAME_TAG2], [P.SIGN], [q[1:] for q in P.BLOW], P.RESIGNED] + [h[6] for h in P.HUSHES] + [c[2] for c in P.CAPS]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045 and y <= 1600, (s, r, y)       # nothing below y = 1600: the buttons of the apps
    j = lambda q: " / ".join(v[0] for v in q)
    for s, a, z in [(j(P.HOOK), P.B0, P.HOOK_OUT), (P.WHY[0][0], P.SC, P.HOOK_OUT), (P.NAME_TAG[0], P.B0, P.TAG_OUT), (P.NAME_TAG2[0], *P.TAG2)] + [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [
            (j(h[6]), h[0], h[1] + .02) for h in P.HUSHES] + [(q[1], q[0], q[0] + P.BLOW_OUT) for q in P.BLOW] + [(j(P.TAG), *P.VAR), (j(P.RESIGNED), P.END, P.B1), (P.SIGN[0], P.SIGN_IN, P.B1)]:
        assert z - a <= 5 or s in (j(P.RESIGNED), j(P.TAG)), s
        print("  %-52s %5.2f - %5.2f s" % (s, max(0, P.t_of(a)), min(P.DUR, P.t_of(z))))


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
    mix = pcm(F["song"])
    src = P.song()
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
