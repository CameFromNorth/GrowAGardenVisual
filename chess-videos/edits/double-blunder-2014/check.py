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

# the game as given by https://explorer.lichess.ovh/masters/pgn/Gf1tgtQw (lichess masters database)
LICHESS = ("e4 c5 Nf3 e6 d4 cxd4 Nxd4 a6 c4 Nf6 Nc3 Bb4 Qd3 Nc6 Nxc6 dxc6 Qxd8+ Kxd8 e5 Nd7 Bf4 Bxc3+ bxc3 Kc7 h4 b6 h5 h6 O-O-O Bb7 Rd3 c5 Rg3 Rag8 Bd3 Nf8 "
           "Be3 g6 hxg6 Nxg6 Rh5 Bc6 Bc2 Kb7 Rg4 a5 Bd1 Rd8 Bc2 Rdg8 Kd2 a4 Ke2 a3 f3 Rd8 Ke1 Rd7 Bc1 Ra8 Ke2 Ba4 Be4+ Bc6 Bxg6 fxg6 Rxg6 Ba4 Rxe6 Rd1 Bxa3 Ra1 "
           "Ke3 Bc2 Re7+")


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
            assert b.state(P.t_of(P.LAND[n]) + .001)[0] == show(bd), (n, mv)
    assert n == 75 and sorted(P.LAND) == [*range(47, 54), *range(63, 76)] and bd.fen() == final.fen()
    assert " ".join(sans) == LICHESS and g.headers["Result"] == "1-0"
    assert b.state(P.t_of(P.JUMP) - .01)[0] == show(at[53]) and b.state(P.t_of(P.JUMP) + .001)[0] == show(at[62])
    v = at[P.LINE_AT].copy()                            # the line that was not played
    pawns = lambda x: len(x.pieces(chess.PAWN, chess.BLACK)) - len(x.pieces(chess.PAWN, chess.WHITE))
    level = pawns(v)
    for san, land in P.LINE:
        assert v.san(v.parse_san(san)) == san
        v.push_san(san)
        assert b.state(P.t_of(land) + .001)[0] == show(v) and P.VAR[0] < land < P.VAR[1]
        if san == "Nxc4+":
            assert v.is_check()
    pieces = lambda x, c: sorted(p.piece_type for p in x.piece_map().values() if p.color == c and p.piece_type != chess.PAWN)
    assert level == 0 and pawns(v) == 2 and b.state(P.t_of(P.VAR[1]) + .001)[0] == show(at[P.LINE_AT])
    assert [len(pieces(v, c)) for c in (True, False)] == [4, 4], "king, rook and two minor pieces each"
    print("moves: 24.Bd1 to 27.Ke2 and 32.Be4+ to 38.Re7+, %d plies, legal, position = PGN after every one, PGN = lichess masters database; the line of 7 plies after 26.Kd2 is legal, "
          "black ends two pawns up in it, tagged from beat %d to %d" % (len(P.LAND), *P.VAR))
    gaps = np.diff(sorted(b.t))
    print("seconds between landings: min %.2f, median %.2f, max %.2f" % (gaps.min(), np.median(gaps), gaps.max()))
    assert gaps.min() >= .5
    # "five moves later": 27.Ke2 -> 32.Be4+; "twelve moves after his one chance": 26...a4 -> 38
    assert sans[52] == "Ke2" and sans[62] == "Be4+" and sans[51] == "a4" and sans[74] == "Re7+" and 32 - 27 == 5 and 38 - 26 == 12
    # "the knight he never used was taken": the knight that could take on e5 stood on g6 until 33.Bxg6
    assert sans[64] == "Bxg6" and all(at[n].piece_at(chess.G6) == chess.Piece.from_symbol("n") for n in range(50, 65))
    # "then his pawns fell. even the one he pushed.": g6, e6 and the pawn of 26...a4 27...a3
    assert sans[53] == "a3" and all(at[n].piece_at(chess.A3) == chess.Piece.from_symbol("p") for n in range(54, 71))
    caps = [str(at[n - 1].piece_at(chess.parse_square(q))) for n, q in ((67, "g6"), (69, "e6"), (71, "a3"))]
    assert caps == ["p"] * 3 and [sans[n - 1] for n in (67, 69, 71)] == ["Rxg6", "Rxe6", "Bxa3"]
    assert at[75].is_check() and not at[75].is_checkmate()
    # "the chance was gone": after 27.Ke2 a rook taken on g8 no longer leads to a check on c4
    x = at[53].copy()
    x.push_san("Nxe5")
    x.push_san("Rxg8")
    assert "Nxc4+" not in [x.san(m) for m in x.legal_moves] and "Nxc4" in [x.san(m) for m in x.legal_moves]
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=256))
    for n, name, d, lo, hi in ((46, "23...a5 (first frame)", 22, -35, 45), (48, "24...Rd8", 22, -35, 45), (50, "25...Rdg8", 30, 10, 35), (51, "26.Kd2", 30, -240, -195), (52, "26...a4", 30, 25, 60),
                               (53, "27.Ke2", 24, 20, 60), (62, "31...Ba4", 22, 40, 120), (69, "35.Rxe6", 22, 200, 500), (75, "38.Re7+ (end)", 22, 300, 900)):
        r = e.analyse(at[n], chess.engine.Limit(depth=d), game=n)
        v = r["score"].white().score(mate_score=9999)
        print("  Stockfish 17 after %-22s depth %d: %+.2f   %s" % (name, r["depth"], v / 100, at[n].variation_san(r["pv"][:8])))
        assert lo <= v <= hi, (name, v)
        if n == 51:
            assert at[n].san(r["pv"][0]) == "Nxe5"
    x = at[53].copy()
    x.push_san("Nxe5")                                  # one move later the same capture
    r = e.analyse(x, chess.engine.Limit(depth=22))
    print("  the same capture one move later (27.Ke2 Nxe5): %+.2f   %s" % (r["score"].white().score(mate_score=9999) / 100, x.variation_san(r["pv"][:7])))
    assert r["score"].white().score(mate_score=9999) > 100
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
    ph = [np.mean([low[int(1000 + 1000 * P.t_of(b + d / 4)) + k] for b in range(P.B0, 68) for k in range(-5, 25) if b != 19]) for d in range(4)]
    print("bass drum folded over one beat, in quarters of a beat (dB):", " ".join("%.1f" % v for v in ph))
    assert np.argmax(ph) == 0                           # the bass drum is on the beats
    bad, last = 0, None
    print("  ply                         on screen       onset in the song           picture  sound   beats since the last")
    for m in sorted(P.game()[0], key=lambda m: m["land"]):
        b, t = m["land"], P.t_of(m["land"])
        name, o = "bass drum", low
        i = int(round(1000 * (1 + t)))
        w = o[i - 80:i + 81]
        pk = find_peaks(w, height=max(2.0, .35 * w.max()))[0]
        assert len(pk) and b == int(b), m["san"]
        d = min((k - next((j for j in range(k) if w[k - j] < .5 * w[k]), 0) - 80 for k in map(int, pk)), key=abs)      # the start of the rise
        fr = int(np.ceil(t * P.FPS - .5))               # first frame that shows the piece on its square
        e, off = 1000 * (fr / P.FPS - t) - d, b != int(b)
        bad += abs(e) > 33.4 or abs(d) > 33.4 or off
        print("  %-26s  frame %4d  %6.3f s  %-9s beat %2d  %6.3f s   %+4.0f ms  %+4.0f ms   %s%s" % ("%d%s%s%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"], " (not played)" if m["var"] else ""),
              fr, fr / P.FPS, name, b, t + d / 1000, e, -d, "" if last is None else b - last, "  OFF" if abs(e) > 33.4 or off else ""))
        last = b
    assert not bad, bad
    for b in [P.C1, P.C2, P.C3, P.SC, P.RESIGN, P.E2, P.HUSH[0], P.HUSH2, P.JUMP, *P.VAR] + [q for v in P.EVAL for q in v[:2]] + list(P.BLOW_END.values()) + [q for c in P.CAPS for q in c[:2]] + [q for e in P.EVENTS if e[7][:3] == "cut" for q in (round(e[0], 0), )]:
        assert b == int(b), b
    print("  all landings within 1 frame of a measured onset; cuts and text changes on whole beats")


def captions():
    from draw import width
    for lines in [P.HOOK, P.KINGS, [P.WHERE], [P.SCORE], P.LEFT, P.TAG, [q[1:] for q in P.BLOW], P.RESIGNED, P.END1, P.END2, [P.SMALL]] + [[(q[2], *P.EVAL_AT)] for q in P.EVAL] + [c[2] for c in P.CAPS]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045, (s, r)
    j = lambda q: " / ".join(v[0] for v in q)
    for s, a, z in [(j(P.HOOK), P.B0, P.C1), (j(P.KINGS + [P.WHERE]), P.C1, P.C2), (P.SCORE[0], P.SC, P.C2)] + [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [
            (j(P.LEFT), P.HUSH[0], P.KB), (j(P.TAG), *P.VAR)] + [(q[1], q[0], P.BLOW_END[q[0]]) for q in P.BLOW] + [(q[2], q[0], q[1]) for q in P.EVAL] + [(j(P.RESIGNED), P.RESIGN, P.C3), (j(P.END1 + [P.SMALL]), P.C3, P.B1), (j(P.END2 + [P.SIGN]), P.E2, P.B1)]:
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
    for t0 in (0, 4, 9, 14, 19, 24, 29, 34, 40):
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
    lv = lambda x, t0, t1: 10 * np.log10(np.mean(x[int(t0 * 48000):int(t1 * 48000)] ** 2) + 1e-12)
    st = P.t_of(68)                                     # the bar line on which the band stops
    print("  ending: last second before the stop %.0f dB, 0.1-0.5 s after it %.0f dB, last 0.4 s of the film %.0f dB; the stop is at %.2f s, the film ends at %.2f s; file of the song: %.2f s"
          % (lv(mix, st - 1, st), lv(mix, st + .1, st + .5), lv(mix, P.DUR - .5, P.DUR - .1), st, P.DUR, len(src) / 48000))
    rest = src[int((P.SONG_IN + st + .1) * 48000):]
    print("  loudest 0.1 s of everything the song still has after the stop: %.0f dB" % max(lv(rest, k / 10, k / 10 + .1) for k in range(int(len(rest) / 4800) - 1)))
    assert lv(mix, st - 1, st) - lv(mix, st + .1, st + .5) > 20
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
