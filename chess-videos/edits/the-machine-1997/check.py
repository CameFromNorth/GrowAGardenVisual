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

# the game as given by https://lichess.org/api/study/nkXYPOHc/zhyIQI7f.pgn (mainline up to "1-0 Black resigns")
LICHESS = ("e4 c6 d4 d5 Nc3 dxe4 Nxe4 Nd7 Ng5 Ngf6 Bd3 e6 N1f3 h6 Nxe6 Qe7 O-O fxe6 Bg6+ Kd8 Bf4 b5 a4 Bb7 Re1 Nd5 "
           "Bg3 Kc8 axb5 cxb5 Qd3 Bc6 Bf5 exf5 Rxe7 Bxe7 c4")


def moves():
    g = chess.pgn.read_game(open(P.PGN))
    b = BD.Board.__new__(BD.Board)
    b.moves, final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    bd, k, at = g.board(), 0, {}
    sans = []
    for n, mv in enumerate(g.mainline_moves(), 1):
        assert mv in bd.legal_moves
        if n == min(P.LAND):                            # the first frame shows the position before the first ply
            assert b.state(0)[0] == {s: p.symbol() for s, p in bd.piece_map().items()}
        sans.append(bd.san(mv))
        bd.push(mv)
        at[n] = bd.copy()                               # the position after ply n
        if n in P.LAND:                                 # what the renderer puts on the squares right after the landing
            pos, q, _ = b.state(b.t[k] + .001)
            assert pos == {s: p.symbol() for s, p in bd.piece_map().items()} and q is None, (n, mv)
            k += 1
    assert n == 37 and k == len(P.LAND) and sorted(P.LAND) == list(range(9, n + 1)) and bd.fen() == final.fen()
    assert " ".join(sans) == LICHESS and g.headers["Result"] == "1-0" and g.headers["Round"] == "6"
    gaps = np.diff(b.t)
    print("moves: 5.Ng5 to 19.c4, %d plies, legal, position = PGN after every one, PGN = lichess study, last ply = end of the game" % k)
    print("seconds between landings: min %.2f, median %.2f, max %.2f; flight times %.2f-%.2f" % (gaps.min(), np.median(gaps), gaps.max(), min(b.dur(i) for i in range(k)), max(b.dur(i) for i in range(k))))
    assert gaps.min() >= .5
    # "its knight was attacked": h6 attacks g5
    assert chess.H6 in at[14].attackers(chess.BLACK, chess.G5) and at[14].piece_at(chess.G5).symbol() == "N" and sans[14] == "Nxe6"
    # "his king could never castle": he moved it with 10...Kd8, nothing had been castled before
    assert sans[19] == "Kd8" and not at[20].has_castling_rights(chess.BLACK) and not any("O-O" in s for s in sans[1::2])
    # "his bishop could not move": Bf8 has no legal move after any black ply from 8...Qe7 to 17...exf5
    for n in range(16, 35):
        x = at[n].copy()
        x.turn = chess.BLACK
        assert x.piece_at(chess.F8).symbol() == "b" and not any(m.from_square == chess.F8 for m in x.legal_moves), n
    # "a knight up": while the line is on screen Black has one knight more and the rest of the pieces are equal
    val = dict(p=1, n=3, b=3, r=5, q=9, k=0)
    mat = lambda x, c: sum(val[p.symbol().lower()] for p in x.piece_map().values() if p.color == c)
    num = lambda x, c, t: len(x.pieces(t, c))
    for n in range(18, 33):
        x = at[n]
        assert num(x, chess.BLACK, chess.KNIGHT) - num(x, chess.WHITE, chess.KNIGHT) == 1 and all(num(x, 0, t) == num(x, 1, t) for t in (chess.BISHOP, chess.ROOK, chess.QUEEN))
    print("material after 9...fxe6 to 16...Bc6: Black has one knight more, White %d pawn(s) more" % (num(at[32], 1, 1) - num(at[32], 0, 1)))
    # "only one pawn shielded his queen": between Re1 and Qe7 stands e6 alone
    for n in range(28, 33):
        assert [q for q in chess.SquareSet.between(chess.E1, chess.E7) if at[n].piece_at(q)] == [chess.E6] and at[n].piece_at(chess.E1).symbol() == "R" and at[n].piece_at(chess.E7).symbol() == "q"
    assert sans[34] == "Rxe7" and at[34].piece_at(chess.E7).symbol() == "q"       # "his queen fell on move 18."
    off = lambda c: sum(num(bd, c, t) for t in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN))
    print("final position: pieces without king and pawns: Black %d, White %d" % (off(0), off(1)))
    assert off(0) > off(1)
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=256))
    v = {}
    for n, name in ((13, "7.N1f3"), (14, "7...h6"), (15, "8.Nxe6"), (20, "10...Kd8"), (28, "14...Kc8"), (33, "17.Bf5"), (36, "18...Bxe7"), (37, "19.c4 (end)")):
        r = e.analyse(at[n], chess.engine.Limit(depth=24, time=45))
        v[n] = r["score"].white().score(mate_score=9999)
        print("  Stockfish 17 after %-12s depth %d: %+.2f   %s" % (name, r["depth"], v[n] / 100, at[n].variation_san(r["pv"][:6])))
    assert v[15] > 50 and v[28] > 150 and v[37] > 350                             # "it did not help.", "no defence": every reply loses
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
    for m in P.game()[0]:
        t = P.t_of(m["land"])
        fr = int(np.ceil(t * P.FPS - .5)) / P.FPS       # first frame that shows the piece on its square (its picture is taken half a frame later)
        d = min(drums, key=lambda q: abs(q[0] / 1000 - t))
        e = 1000 * fr - d[0]
        off = m["land"] != int(m["land"]) or d[2] != m["land"]
        bad += abs(e) > 33.4 or abs(1000 * t - d[0]) > 33.4 or off
        print("  %-13s  frame %4d  %6.3f s   %-9s beat %2d %6.3f s  %+4.0f ms (sound %+4.0f)  %s%s" % ("%d%s%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"]), round(fr * P.FPS), fr, d[1], d[2] % 4 + 1, d[0] / 1000, e, 1000 * t - d[0], "" if last is None else m["land"] - last, "  OFF" if off else ""))
        last = m["land"]
    assert not bad, bad
    for b in [P.C1, P.C2, P.C3, P.SC, P.RESIGN, P.E2] + [q for c in P.CAPS for q in c[:2]] + [q for e in P.EVENTS if e[7][:3] == "cut" for q in (e[0], e[3])]:
        assert b == int(b), b
    print("  all landings within 1 frame of a measured drum; cuts and text changes on whole beats")


def captions():
    from draw import width
    for lines in [P.HOOK, P.KINGS, [P.WHERE], [P.SCORE], P.LEFT, [q[1:] for q in P.BLOW], P.RESIGNED, P.END1, P.END2, [P.SMALL]] + [c[2] for c in P.CAPS]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045, (s, r)
    j = lambda q: " / ".join(v[0] for v in q)
    for s, a, z in [(j(P.HOOK), P.B0, P.C1), (j(P.KINGS + [P.WHERE]), P.C1, P.C2), (P.SCORE[0], P.SC, P.C2)] + [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [
            (j(P.LEFT), P.HUSH[0], P.KB)] + [(q[1], q[0], q[0] + P.BLOW_OUT) for q in P.BLOW] + [(j(P.RESIGNED), P.RESIGN, P.C3), (j(P.END1), P.C3, P.B1), (j(P.END2 + [P.SMALL]), P.E2, P.B1)]:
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
    for t0 in (0, 4, 9, 14, 19, 24, 29, 34, 39, 43):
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
    cells = [v[min(P.NF - 1, int(P.f_of(q["land"]) + 2))] for q in P.game()[0]] + [v[-1], v[0], v[1]] + [v[-1] * 0] * 4
    cv2.imwrite(str(P.BUILD / "stills/check_moves.jpg"), np.vstack([np.hstack(cells[k:k + 9]) for k in range(0, 36, 9)]))


if __name__ == "__main__":
    moves()
    beats()
    captions()
    if "final" in sys.argv:
        files()
