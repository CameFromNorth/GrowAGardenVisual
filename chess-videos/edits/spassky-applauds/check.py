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


def moves():
    g = chess.pgn.read_game(open(P.PGN))
    b = BD.Board.__new__(BD.Board)
    b.moves, b.final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    bd, k, at = g.board(), 0, {}
    sym = lambda q: {s: p.symbol() for s, p in q.piece_map().items()}

    def shown(q, k):                                    # what the renderer puts on the squares right after the landing
        pos, fly, _ = b.state(b.t[k] + .001)
        assert pos == sym(q) and fly is None, k
    for n, mv in enumerate(g.mainline_moves(), 1):
        assert mv in bd.legal_moves
        at[n - 1] = bd.copy()                           # the position after n - 1 plies
        if n == min(P.LAND):
            assert b.state(0)[0] == sym(bd)
        bd.push(mv)
        if n in P.LAND:
            shown(bd, k)
            k += 1
    at[n] = bd.copy()
    assert n == P.LAST == 81 and k == 29 and sorted(P.LAND) == list(range(53, 88)) and bd.fen() == b.final.fen()
    gh = bd.copy()
    for san in P.GHOST:
        gh.push_san(san)
        shown(gh, k)
        k += 1
    assert gh.is_checkmate() and b.state(P.t_of(P.BACK) + .01)[0] == sym(bd)
    assert P.GHOST_ON <= P.LAND[82] - b.dur(29) / P.T + 1e-6 and P.MATE == P.LAND[87]      # "not played" is up before the first ghost piece moves
    gaps = np.diff(b.t)
    print("moves: 27.Rxf5 to 41.Qf4, 29 plies, legal, position = PGN after every one, last ply = end of the PGN | %s, %s, round %s, %s" % (g.headers["Event"], g.headers["Date"], g.headers["Round"], g.headers["Result"]))
    print("not played: 41...%s is legal and ends in mate; after it the real final position is back" % " ".join(P.GHOST))
    print("seconds between landings: min %.2f, max %.2f; flight times %.2f-%.2f" % (gaps.min(), gaps.max(), min(b.dur(i) for i in range(k)), max(b.dur(i) for i in range(k))))
    assert gaps.min() >= .5 and g.headers["Result"] == "1-0" and g.headers["Round"] == "6"
    of = lambda q, kind, col: {chess.square_name(s) for s in q.pieces(kind, col)}
    assert of(at[61], chess.PAWN, True) >= {"e6"} and all("e6" in of(at[n], chess.PAWN, True) for n in range(61, 82))
    q = [chess.square_name(m["b"])[:2] for m in b.moves if m["piece"] == "q" and 64 <= m["ply"] <= 72]
    assert [s + "." for s in q] == [s for _, s in P.TICK] and [m["land"] for m in b.moves if m["piece"] == "q" and 64 <= m["ply"] <= 72] == [t for t, _ in P.TICK]
    print("his queen, 32nd to 36th move:", q)
    assert not of(at[74], chess.BISHOP, False) and of(at[74], chess.KNIGHT, False) == {"f6"}
    print("'one knight guards his king / the last guard': the knight on f6 is Black's only minor piece")
    assert chess.square_name(at[81].king(False)) == "h8" and [s for s in of(at[81], chess.PAWN, False) if s[0] in "efgh"] == ["h6"]
    print("'has no cover': on e, f, g, h Black has one pawn left, h6")
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=256))
    for n, name in [(62 + 2 * i + 1, "Black's %dth move" % (32 + i)) for i in range(5)] + [(75, "after 38.Rxf6"), (76, "after 38...gxf6"), (81, "final position")]:
        r = e.analyse(at[n], chess.engine.Limit(depth=22, time=40))
        s = r["score"].white()
        print("  Stockfish 17, best play, %-17s depth %d: %s   %s" % (name, r["depth"], s, at[n].variation_san(r["pv"][:6])))
        assert s.score(mate_score=9999) > (900 if n == 81 else 550 if n > 72 else 300)
    r = e.analyse(at[74], chess.engine.Limit(depth=20, time=40), multipv=2)
    print("  before 38.Rxf6, two best moves:", [(at[74].san(q["pv"][0]), str(q["score"].white())) for q in r])
    assert at[74].san(r[0]["pv"][0]) == "Rxf6"
    e.quit()


def captions():
    from draw import width
    for lines in [P.HOOK, P.KINGS, [P.WHERE], [P.SCORE], P.LEFT, [P.BLOW], [P.NOT], [P.MATED], P.RESIGNED, P.END1, P.END2] + [c[2] for c in P.CAPS]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045, (s, r)
    j = lambda q: " / ".join(v[0] for v in q)
    rows = [(j(P.HOOK), P.B0, P.C1), (j(P.KINGS + [P.WHERE]), P.C1, P.C2), (P.SCORE[0], P.C1 + 2, P.C2)] + [(" / ".join(" ".join(q) for q in P.NAMES), P.C1, P.C2)]
    rows += [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [(s, b, P.TICK_END) for b, s in P.TICK]
    rows += [(j(P.LEFT), P.HUSH[0], P.HIT), (P.BLOW[0], P.HIT, P.HIT + 4), (P.NOT[0], P.GHOST_ON, P.BACK), (P.MATED[0], P.MATE, P.BACK), (P.RESIGNED[0][0], P.RESIGN, P.C3), (P.RESIGNED[1][0], P.RESIGN + 1, P.C3),
             (j(P.END1), P.C3, P.B1), (j(P.END2), P.E2, P.B1), (P.SIGN[0], P.E2, P.B1)]
    for s, a, z in sorted(rows, key=lambda q: q[1]):
        print("  %-62s %5.2f - %5.2f s" % (s, max(0, P.t_of(a)), min(P.DUR, P.t_of(z))))


def beats():
    """every landing against the kick drum, measured in the song itself: its strongest attack within 90 ms on either side of every main beat"""
    import librosa
    sr, h = 48000, 48
    song = librosa.load(str(P.SONG), sr=sr, offset=P.SONG_IN, duration=P.DUR)[0]
    end = np.abs(song[int((P.t_of(316)) * sr):])
    print("the song's own end: file ends at %.3f s = film %.3f s of %.3f; peak per 0.2 s from beat 316 (dB): %s" % (P.SONG_IN + len(song) / sr, len(song) / sr, P.DUR, " ".join("%.0f" % (20 * np.log10(end[i:i + sr // 5].max() + 1e-9)) for i in range(0, len(end), sr // 5))))
    s = np.abs(librosa.stft(song, n_fft=768, hop_length=h, center=False))      # 16 ms windows; frame k has seen the song up to k + 16 ms

    fr = librosa.fft_frequencies(sr=sr, n_fft=768)
    low = s[(fr > 30) & (fr <= 200)]
    o = np.maximum(0, low[:, 16:] - low[:, :-16]).sum(0)     # rise over 16 ms in the band of the kick drum; the voice does not reach it

    def attack(t):
        a = int(t * 1000) - 90 - 24
        return (a + int(np.argmax(o[a:a + 181])) + 24) / 1000
    meas = {b: attack(P.t_of(b)) for b in range(P.B0 + 2, P.B1 - 5, 2)}
    d = np.array([1000 * (meas[b] - P.t_of(b)) for b in meas])
    print("kicks measured in the stretch: %d, measured - grid: median %+.0f ms, spread (5-95 %%) %+.0f .. %+.0f ms, first third %+.0f, last third %+.0f" % (
        len(d), np.median(d), *np.percentile(d, [5, 95]), np.median(d[:18]), np.median(d[-18:])))
    lo = s[fr < 160].sum(0)
    kick = {b: lo[int(P.t_of(b) * 1000):int(P.t_of(b) * 1000) + 150].mean() for b in range(P.B0 + 1, P.B1 - 5)}
    even, odd = np.median([kick[b] for b in kick if b % 2 == 0]), np.median([kick[b] for b in kick if b % 2])
    print("low end (< 160 Hz) on even beats / odd beats: x%.1f -> the main beats are the even ones; beat 276 is number %d of %d" % (even / odd, 1 + sum(kick[b] > kick[P.HIT] for b in kick), len(kick)))
    assert even > 1.5 * odd
    print("  move         beat  arrival frame   s      measured beat s  error ms")
    err = []
    rise = {b: o[int(P.t_of(b) * 1000) - 50:int(P.t_of(b) * 1000) + 30].max() for b in meas}
    print("attack of the kick on 276: number %d of %d in the stretch" % (1 + sum(v > rise[P.HIT] for v in rise.values()), len(rise)))
    for m in P.game()[0]:
        assert m["land"] % 2 == 0, m
        f = int(np.ceil(P.t_of(m["land"]) * P.FPS - .5))        # first frame that shows it standing on the square
        near = min(meas, key=lambda b: abs(meas[b] - f / P.FPS))
        err.append(1000 * (f / P.FPS - meas[near]))
        print("  %-11s  %d   %4d         %6.3f     %6.3f        %+4.0f%s" % ("%d%s%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"]), m["land"], f, f / P.FPS, meas[near], err[-1], "   not played" if m["ghost"] else ""))
        assert near == m["land"] and abs(err[-1]) <= 33.4, m
    print("  largest error %.0f ms (limit 33)" % max(map(abs, err)))
    for q in [c[k] for c in P.CAPS for k in (0, 1)] + [P.C1, P.C2, P.C3, P.HIT, P.GHOST_ON, P.MATE, P.BACK, P.RESIGN, P.E1, P.E2, *P.HUSH] + [e[1] for e in P.EVENTS]:
        assert q == int(q), q
    print("all cuts, text changes and camera hits are on whole beats")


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
    for t0 in (0, 5, 10, 15, 20, 25, 30, 35, 39):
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
    cells = [v[min(P.NF - 1, int(P.f_of(q["land"]) + 2))] for q in P.game()[0]] + [v[-3], v[-2], v[-1], v[0], v[1], v[2]]
    cells += [cells[0] * 0] * (-len(cells) % 9)
    cv2.imwrite(str(P.BUILD / "stills/check_moves.jpg"), np.vstack([np.hstack(cells[k:k + 9]) for k in range(0, len(cells), 9)]))


if __name__ == "__main__":
    moves()
    captions()
    beats()
    if "final" in sys.argv:
        files()
