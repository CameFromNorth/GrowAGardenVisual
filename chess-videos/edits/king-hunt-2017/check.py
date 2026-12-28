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

# the score typed from memory by the maker of the film before the file was fetched: a second, independent copy
MEMORY = ("d4 Nf6 c4 e6 Nc3 Bb4 Nf3 O-O Bg5 c5 e3 cxd4 Qxd4 Nc6 Qd3 h6 Bh4 d5 Rd1 g5 Bg3 Ne4 Nd2 Nc5 Qc2 d4 Nf3 e5 Nxe5 dxc3 Rxd8 cxb2+ Ke2 Rxd8 Qxb2 Na4 Qc2 Nc3+ Kf3 Rd4 "
          "h3 h5 Bh2 g4+ Kg3 Rd2 Qb3 Ne4+ Kh4 Be7+ Kxh5 Kg7 Bf4 Bf5 Bh6+ Kh7 Qxb7 Rxf2 Bg5 Rh8 Nxf7 Bg6+ Kxg4 Ne5+")


def moves():
    g = chess.pgn.read_game(open(P.PGN))
    b = BD.Board.__new__(BD.Board)
    b.moves, final = P.game()
    b.t = [m["t"] for m in b.moves]
    tt = {m["ply"]: m["t"] for m in b.moves}
    bd, sans, at = g.board(), [], {}
    show = lambda x: {s: p.symbol() for s, p in x.piece_map().items()}
    for n, mv in enumerate(g.mainline_moves(), 1):
        assert mv in bd.legal_moves
        if n == min(P.LAND):                            # the first frame shows the position before the first ply
            assert b.state(0)[0] == show(bd)
        if n == P.JUMP[0]:                              # the cut: before it the last shown position, after it the one before the next shown move
            assert b.state(P.t_of(P.JUMP[1]) - .001)[0] == show(at[52]) and b.state(P.t_of(P.JUMP[1]) + .001)[0] == show(bd)
        sans.append(bd.san(mv))
        bd.push(mv)
        at[n] = bd.copy()                               # the position after ply n
        if n in P.LAND:                                 # what the renderer puts on the squares right after the landing
            pos, q, _ = b.state(tt[n] + .001)
            assert pos == show(bd) and q is None, (n, mv)
    assert n == 64 and sorted(P.LAND) == [*range(31, 53), *range(61, 65)] and bd.fen() == final.fen() and b.state(P.DUR)[0] == show(bd)
    assert " ".join(sans) == MEMORY and g.headers["Result"] == "0-1" and g.headers["Date"] == "2017.11.04" and "China" in g.headers["Site"]
    print("moves: 16.Rxd8 to 32...Ne5+, %d of 34 plies shown (27.Bf4 to 30...Rh8 left out at beat %d), legal, position = PGN after every one, PGN = second copy; nothing on the board that was not played" % (len(P.LAND), P.JUMP[1]))
    gaps = np.diff(sorted(b.t))
    print("seconds between landings: min %.3f, median %.2f, mean %.2f, max %.2f" % (gaps.min(), np.median(gaps), gaps.mean(), gaps.max()))
    assert gaps.min() >= .5999
    g_moves = list(g.mainline_moves())
    K = lambda n: at[n].king(chess.WHITE)
    # "ding liren, 25": born 24 October 1992, played 4 November 2017
    assert (2017 - 1992) - ((11, 4) < (10, 24)) == 25
    # "he let white take his queen": 15...dxc3 opened the d-file, 16.Rxd8 takes the queen
    assert at[30].piece_at(chess.D8).symbol() == "q" and sans[30] == "Rxd8" and not at[28].is_attacked_by(chess.WHITE, chess.D8) and at[30].is_attacked_by(chess.WHITE, chess.D8)
    # "a knight jumps in": 18...Na4 (attacks the queen on b2) and 19...Nc3+
    assert (sans[35], sans[37]) == ("Na4", "Nc3+") and chess.B2 in at[36].attacks(chess.A4) and at[36].piece_at(chess.B2).symbol() == "Q"
    # "no check this time", "another quiet move": 20...Rd4 and 26...Kg7 give no check and take nothing
    assert not any(at[n].is_check() or at[n - 1].is_capture(g_moves[n - 1]) for n in (40, 52)) and all(at[n].is_check() for n in (38, 48, 50))

    def trap(n, take, reply, wins):                     # the rook can be taken; the check that follows wins the queen after every answer
        x = at[n].copy()
        x.push_san(take)
        x.push_san(reply)
        assert x.is_check()
        for m in list(x.legal_moves):
            y = x.copy()
            y.push(m)
            assert any(y.san(k) in wins and y.piece_type_at(k.to_square) == chess.QUEEN for k in y.legal_moves), m
    # "he offers a rook too", "if white takes it, his queen falls": 21.exd4 Nxd4+      "the same trap again": 24.Qxd2 Ne4+
    assert [at[40].san(m) for m in at[40].legal_moves if m.to_square == chess.D4] == ["exd4"]
    trap(40, "exd4", "Nxd4+", ("Nxc2+",))
    trap(46, "Qxd2", "Ne4+", ("Nxd2", "Bxd2"))
    # "the pawns push him on": 21...h5, 22...g4+ 23.Kg3
    assert sans[41:45] == ["h5", "Bh2", "g4+", "Kg3"]
    # "the king can only go forward": after 24...Ne4+ (and 25...Be7+) every legal move is a king move to a higher rank
    assert all(m.from_square == K(n) and chess.square_rank(m.to_square) > chess.square_rank(K(n)) for n in (48, 50) for m in at[n].legal_moves)
    # "one square left": after 25...Be7+
    assert [at[50].san(m) for m in at[50].legal_moves] == ["Kxh5"]
    # "four moves later": 27 to 30; the king stays on h5 in them
    assert all(K(n) == chess.H5 for n in range(51, 62))
    # "six king moves. seven checks.": counted over the whole hunt, skipped moves included
    ch, km = [sans[n - 1] for n in range(32, 65, 2) if at[n].is_check()], [sans[n - 1] for n in range(31, 65, 2) if sans[n - 1][0] == "K"]
    print("  checks:", *ch, "| king moves:", *km)
    assert len(ch) == 7 and len(km) == 6
    assert [("e1", 2)] + [(chess.square_name(K(n)), P.LAND[n]) for n in range(31, 65, 2) if sans[n - 1][0] == "K"] == P.STEPS
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=128))
    for n, name in ((30, "15...dxc3 (first frame)"), (31, "16.Rxd8"), (33, "17.Ke2"), (39, "20.Kf3"), (40, "20...Rd4"), (51, "26.Kxh5"), (52, "26...Kg7"), (64, "32...Ne5+ (end)")):
        r = e.analyse(at[n], chess.engine.Limit(depth=20, time=20))
        v = r["score"].white()
        print("  Stockfish after %-24s depth %d: %s   %s" % (name, r["depth"], v, at[n].variation_san(r["pv"][:7])))
    # "two ways out. both end in mate."
    out = []
    for m in at[64].legal_moves:
        x = at[64].copy()
        x.push(m)
        s = e.analyse(x, chess.engine.Limit(depth=22, time=20))
        assert s["score"].white().mate() < 0
        for q in s["pv"]:
            m2 = q
        print("  33.%s: %s  %s" % (at[64].san(m), s["score"].white(), x.variation_san(s["pv"])))
        out.append(m)
    assert len(out) == 2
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
    # folded over one beat: the strokes are on the beat, and stronger there than on the half beat and between them
    win = lambda o, b, d: np.max([o[int(1000 + 1000 * P.t_of(b + d)) + k] for k in range(-25, 25)])
    tab = {name: [np.mean([win(o, b, d / 4) for b in range(0, 48)]) for d in range(4)] for name, o in bands}
    for name, q in tab.items():
        print("  %-9s mean rise at 0, 1/4, 1/2, 3/4 of a beat (dB):" % name, " ".join("%.1f" % v for v in q))
    q = np.sum(list(tab.values()), 0)
    assert q[0] > q[1:].max() + 4, q
    print("  first beats of bars (2, 6, 10, ...) against beats 0, 3, 1 of the bar, sum of all bands:", " ".join("%.1f" % np.mean([sum(win(o, b, 0) for _, o in bands) for b in range(2 + d, 47, 4)]) for d in range(4)))
    dev = 1000 * (P.BEATS - np.polyval(np.polyfit(np.arange(len(P.BEATS)), P.BEATS, 1), np.arange(len(P.BEATS))))
    print("  beats against a straight grid: worst %.0f ms" % np.abs(dev).max())
    assert np.abs(dev).max() < 25
    bad, last = 0, None
    print("  ply                         on screen       onset in the song (band, rise)              picture  sound   beats since the last")
    for m in sorted(P.game()[0], key=lambda m: m["land"]) + [dict(ply=0, san="white resigned.", var=False, land=P.END, t=P.t_of(P.END))]:
        b, t, tb = m["land"], m["t"], P.t_of(m["land"])
        i, c = int(round(1000 * (1 + tb))), []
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
        on = tb + d / 1000
        e, a, off = 1000 * (fr / P.FPS - on), 1000 * (t - on), b != int(b)
        bad += max(abs(e), abs(a)) > 33.4 or off
        print("  %-26s  frame %4d  %6.3f s  beat %2d  %6.3f s  %-9s %4.1f dB   %+4.0f ms  %+4.0f ms   %s%s" % ("%d%s%s%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"], " (not played)" if m["var"] else "") if m["ply"] else m["san"],
              fr, fr / P.FPS, b, on, name, r, e, a, "" if last is None else b - last, "  OFF" if abs(e) > 33.4 or off else ""))
        last = b
    assert not bad, bad
    for b in [P.SC, P.HOOK_OUT, P.END, P.SIGN_IN, P.TAG_OUT, P.JUMP[1], *[q for h in P.HUSHES for q in (h[0], h[2])]] + [q for c in P.CAPS for q in c[:2]] + [q for e in P.EVENTS if e[7][:3] == "cut" for q in (e[0], e[3])]:
        assert b == int(b), b
    print("  all landings within 1 frame of a measured onset; cuts and text changes on whole beats")


def captions():
    from draw import width
    for lines in [P.HOOK, P.WHY, [P.NAME_TAG], [P.SIGN], [q[1:] for q in P.BLOW], P.RESIGNED] + [h[6] for h in P.HUSHES] + [c[2] for c in P.CAPS]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045 and y <= 1600, (s, r, y)       # nothing below y = 1600: the buttons of the apps
    j = lambda q: " / ".join(v[0] for v in q)
    for s, a, z in [(j(P.HOOK), P.B0, P.HOOK_OUT), (P.WHY[0][0], P.SC, P.HOOK_OUT), (P.NAME_TAG[0], P.B0, P.TAG_OUT)] + [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [
            (j(h[6]), h[2], z) for h, z in zip(P.HUSHES, (P.BF, P.BL))] + [(q[1], q[0], q[0] + P.BLOW_OUT) for q in P.BLOW] + [(j(P.RESIGNED), P.END, P.B1), (P.SIGN[0], P.SIGN_IN, P.B1)]:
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
    for t0 in (0, 4, 8, 12, 16, 20, 24, 27):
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
    cells = [v[min(P.NF - 1, int(q["t"] * P.FPS + 2))] for q in P.game()[0]] + [v[-1], v[0], v[1]] 
    cv2.imwrite(str(P.BUILD / "check_moves.jpg"), np.vstack([np.hstack((cells + [v[-1] * 0] * 9)[k:k + 9]) for k in range(0, len(cells), 9)]))


if __name__ == "__main__":
    moves()
    beats()
    captions()
    if "final" in sys.argv:
        files()
