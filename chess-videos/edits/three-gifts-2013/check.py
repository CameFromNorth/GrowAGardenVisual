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

# the end of the game as it stood in the task, written down from memory before the file was fetched
MEMORY = "Bc5 Be2 Nde5 Bxg4 Bxd4+ Kh1 Nxg4 Nxf8 f5 Ng6 Qf6 h3 Qxg6 Qe2 Qh5 Qd3 Be3"
VAL = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}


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
    assert n == 46 and sorted(P.LAND) == [*range(30, 47)] and bd.fen() == final.fen()
    assert " ".join(sans[29:]) == MEMORY and g.headers["Result"] == "0-1" and g.headers["Date"] == "2013.01.15" and g.headers["Site"] == "Wijk aan Zee" and g.headers["Black"] == "Anand, Viswanathan"
    v = at[P.LINE_AT].copy()                            # the line that was not played
    for san, land in P.LINE:
        v.push_san(san)
        assert b.state(P.t_of(land) + .001)[0] == show(v) and P.VAR[0] < land < P.VAR[1]
    assert v.is_checkmate() and b.state(P.t_of(P.VAR[1]) + .001)[0] == show(at[46]) == b.state(P.DUR)[0]
    print("moves: 15...Bc5 to 23...Be3, all 17 plies shown, legal, position = PGN after every one, PGN = second copy; 24.Bxe3 Qxh3+ 25.Kg1 Qh2# is mate, tagged from step %d to %d; %d of %d landings not played"
          % (*P.VAR, len(P.LINE), len(b.moves)))
    gaps = np.diff(sorted(b.t))
    print("seconds between landings: min %.2f, median %.2f, max %.2f" % (gaps.min(), np.median(gaps), gaps.max()))
    assert gaps.min() >= .6
    sq, nm = chess.parse_square, chess.square_name
    takers = lambda x, s: [x.san(m) for m in x.legal_moves if m.to_square == sq(s)]
    # "where a pawn can take it."
    print("  15...Bc5 can be taken by", takers(at[30], "c5"))
    assert takers(at[30], "c5") == ["dxc5"]
    # "white left it alone."; "so he offered a knight."
    assert sans[30] == "Be2" and at[31].piece_at(chess.C5).symbol() == "b" and takers(at[32], "e5") == ["fxe5"]       # dxe5 is not legal: the pawn is pinned by the bishop
    # "four black pieces can be taken.": every black piece that is not a pawn and that White can legally take after 16...Nde5
    can = {nm(m.to_square): takers(at[32], nm(m.to_square)) for m in at[32].legal_moves if at[32].is_capture(m) and at[32].piece_type_at(m.to_square) != chess.PAWN}
    print("  after 16...Nde5 White can take:", can)
    assert set(can) == {q for q, _ in P.COUNT} and len(can) == 4
    # "white can take one at a time": 17.Bxg4; "black took one back": 18...Nxg4 takes the bishop; "a rook too": 19.Nxf8
    was = lambda n: at[n - 1].piece_at(at[n].peek().to_square)
    assert was(33).symbol() == "n" and was(36).symbol() == "B" and was(37).symbol() == "r"
    # "black did not take back": he could (Kxf8, Qxf8) and played 19...f5; "he let it wait": 20...Qf6; "then he took it": 21...Qxg6 takes that knight
    print("  19.Nxf8 could be taken by", takers(at[37], "f8"))
    assert set(takers(at[37], "f8")) == {"Kxf8", "Qxf8"} and sans[37] == "f5" and sans[39] == "Qf6" and sans[41] == "Qxg6" and was(42).symbol() == "N" and sans[38] == "Ng6"
    # "four black pieces aim at one king.": after 22...Qh5 and 23.Qd3 each of them attacks one of the lit squares next to (or, h3, in front of) the king on h1
    for n in (44, 45):
        assert at[n].king(chess.WHITE) == chess.H1
        for a, q in (("h5", "h3"), ("g4", "h2"), ("d4", "g1"), ("b7", "g2")):
            assert at[n].piece_at(sq(a)).color == chess.BLACK
            seen = at[n].attackers(chess.BLACK, sq(q))
            assert sq(a) in seen, (n, a, q)
    # "he is behind on material.": before 23...Be3
    cnt = lambda c: sum(VAL[p.piece_type] for p in at[45].piece_map().values() if p.color == c)
    print("  before 23...Be3: White %d, Black %d (rook for bishop)" % (cnt(True), cnt(False)))
    assert cnt(True) - cnt(False) == 2
    # "he offers one more."
    print("  23...Be3 can be taken by", takers(at[46], "e3"))
    assert "Bxe3" in takers(at[46], "e3")
    # "the g-pawn is pinned": gxh3 is not legal after 24...Qxh3+
    v = at[46].copy()
    v.push_san("Bxe3"), v.push_san("Qxh3+")
    assert v.is_pinned(chess.WHITE, chess.G2) and [v.san(m) for m in v.legal_moves] == ["Kg1"]
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    import atexit, threading
    threading._register_atexit(e.close)                 # a failed check must not hang on the engine
    e.configure(dict(Threads=1, Hash=128))
    for n, name in ((29, "15.exd4 (first frame)"), (31, "16.Be2"), (32, "16...Nde5"), (45, "23.Qd3"), (46, "23...Be3 (end)")):
        r = e.analyse(at[n], chess.engine.Limit(depth=24 if n == 31 else 20, time=90))
        print("  Stockfish after %-22s depth %d: %s (White)   %s" % (name, r["depth"], r["score"].white(), at[n].variation_san(r["pv"][:6])))
        if n == 31:
            assert at[n].san(r["pv"][0]) == "Nde5"      # the "!!" of 16...Nde5: the first choice (and annotators, see README)
    assert r["score"].white().score(mate_score=9999) < -500      # the "!" of 23...Be3
    worst = {}
    for m in at[46].legal_moves:                        # "every other move loses too"
        x = at[46].copy()
        x.push(m)
        worst[at[46].san(m)] = e.analyse(x, chess.engine.Limit(depth=14))["score"].white()
    top = sorted(worst, key=lambda s: -worst[s].score(mate_score=9999))
    print("  after 23...Be3: %d legal moves, the best three for White: %s; mated by force: %d" % (len(top), ", ".join("%s %s" % (s, worst[s]) for s in top[:3]), sum(v.is_mate() for v in worst.values())))
    assert worst[top[0]].score(mate_score=9999) < -500 and worst["Bxe3"].is_mate()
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
    # folded over one step (two beats of the song): the bass drum is on our steps; the two breaks of the band (4 to 6, 8 to 10) and the last chord are left out
    win = lambda o, b, d: np.max([o[int(1000 + 1000 * P.t_of(b + d)) + k] for k in range(-25, 25)])
    use = [b for b in range(0, 35) if b not in (4, 5, 8, 9)]
    for name, o in bands:
        print("  %-9s mean rise at 0, 1/4, 1/2, 3/4 of a step (dB):" % name, " ".join("%.1f" % np.mean([win(o, b, d / 4) for b in use]) for d in range(4)))
    on, half = np.mean([win(bands[0][1], b, 0) for b in use]), np.mean([win(bands[0][1], b, .5) for b in use])
    assert on > half + 3, (on, half)
    bad, last = 0, None
    print("  ply                         on screen       onset in the song (band, rise)              picture  sound   steps since the last")
    for m in sorted(P.game()[0], key=lambda m: m["land"]) + [dict(ply=0, san="white resigned.", var=False, land=P.END)]:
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
        print("  %-26s  frame %4d  %6.3f s  step %2d  %6.3f s  %-9s %4.1f dB   %+4.0f ms  %+4.0f ms   %s%s" % ("%d%s%s%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"], " (not played)" if m["var"] else "") if m["ply"] else m["san"],
              fr, fr / P.FPS, b, t + d / 1000, name, r, e, -d, "" if last is None else b - last, "  OFF" if abs(e) > 33.4 or off else ""))
        last = b
    assert not bad, bad
    for b in [P.SC, P.HOOK_OUT, P.END, P.SIGN_IN, P.TAG_OUT, *P.VAR, *[h[k] for h in P.HUSHES for k in (0, 2)], *[c[1] for c in P.COUNT]] + [q for c in P.CAPS for q in c[:2]] + [q for e in P.EVENTS if e[7][:3] == "cut" for q in (e[0], e[3])]:
        assert 2 * b == int(2 * b), b                   # half a step is a beat of the song
    print("  all landings within 1 frame of a measured onset; cuts, lit squares and text changes on beats")


def captions():
    from draw import width
    for lines in [P.HOOK, P.WHY, P.TAG, [P.NAME_TAG], [P.SIGN], [q[1:] for q in P.BLOW], P.RESIGNED, *[h[6] for h in P.HUSHES]] + [c[2] for c in P.CAPS]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045 and y <= 1600, (s, r, y)       # nothing below y = 1600: the buttons of the apps
    j = lambda q: " / ".join(v[0] for v in q)
    for s, a, z in [(j(P.HOOK), P.B0, P.HOOK_OUT), (P.WHY[0][0], P.SC, P.HOOK_OUT), (P.NAME_TAG[0], P.B0, P.TAG_OUT)] + [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [
            (j(h[6]), h[0], h[1] + .02) for h in P.HUSHES] + [(q[1], q[0], q[0] + P.BLOW_OUT) for q in P.BLOW] + [(j(P.TAG), *P.VAR), (j(P.RESIGNED), P.END, P.B1), (P.SIGN[0], P.SIGN_IN, P.B1)]:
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
