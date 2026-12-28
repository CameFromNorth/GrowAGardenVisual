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
    bd, at = g.board(), {0: g.board()}
    sym = lambda q: {s: p.symbol() for s, p in q.piece_map().items()}
    for n, mv in enumerate(g.mainline_moves(), 1):
        assert mv in bd.legal_moves
        bd.push(mv)
        at[n] = bd.copy()
    assert n == P.LAST == 93 and bd.fen() == b.final.fen() and g.headers["Result"] == "0-1" and g.headers["Round"] == "6"

    def shown(q, t):                                    # what the renderer puts on the squares
        pos, fly, _ = b.state(t)
        assert pos == sym(q) and fly is None, t
    shown(at[30], 0)
    real = [m for m in b.moves if not m["ghost"]]
    assert [m["ply"] for m in real] == [*range(31, 59), 92, 93] and [m["land"] for m in b.moves] == sorted(m["land"] for m in b.moves)
    for m in real:
        shown(at[m["ply"]], P.t_of(m["land"]) + .001)
    gh = at[P.GHOST_AFTER].copy()
    gh.push_san(P.GHOST)
    shown(gh, P.t_of(P.GHOST_LAND) + .001)
    shown(at[48], P.t_of(P.BACK) + .01)
    shown(at[58], P.t_of(P.JUMP) - .01)
    shown(at[91], P.t_of(P.JUMP) + .01)
    k = b.moves.index(next(m for m in b.moves if m["ghost"]))
    assert P.GHOST_ON <= P.GHOST_LAND - b.dur(k) / P.T and b.moves[P.KEY]["san"] == "Nf4"        # "not played" is up before the ghost piece moves
    gaps = np.diff(b.t)
    print("moves: 16.Be3 to 29...Rxc1 (28 plies), then 46...Kd4 47.Rd7+ (plies 59 to 91 are left out at the cut on beat %d); legal, position = PGN after every one | %s, %s, round %s, %s" % (
        P.JUMP, g.headers["Event"], g.headers["Date"], g.headers["Round"], g.headers["Result"]))
    print("not played: 25.%s is legal; after it the real position is back" % P.GHOST)
    print("seconds between landings: min %.2f, max %.2f; flight times %.2f-%.2f" % (gaps.min(), gaps.max(), min(b.dur(i) for i in range(len(b.moves))), max(b.dur(i) for i in range(len(b.moves)))))
    assert gaps.min() >= .5
    val = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    cnt = lambda q, c: {k: len(q.pieces(k, c)) for k in val}
    lost = lambda n, c: {chess.piece_name(k): cnt(at[41], c)[k] - cnt(at[n], c)[k] for k in val if cnt(at[41], c)[k] != cnt(at[n], c)[k]}
    print("'a whole knight for one pawn. two.': since 21.Ra1 Black / White has lost: after 22...exf4 %s / %s, after 23...Qxb2 %s / %s" % (lost(44, False), lost(44, True), lost(46, False), lost(46, True)))
    assert lost(44, False) == lost(46, False) == {"knight": 1} and lost(44, True) == {"pawn": 1} and lost(46, True) == {"pawn": 2}
    assert at[47].is_attacked_by(True, chess.B2) and at[47].piece_at(chess.B2).symbol() == "q" and not at[46].is_attacked_by(True, chess.B2)
    print("'his queen is attacked. he pushes a pawn.': 24.Rab1 attacks b2, 24...f3 leaves the queen there")
    d = {k: cnt(at[50], True)[k] - cnt(at[50], False)[k] for k in val}
    assert d[chess.KNIGHT] == 1 and not any(d[k] for k in (chess.BISHOP, chess.ROOK, chess.QUEEN))
    print("'a piece ahead': after 25...fxe2 White has one knight more, other pieces level, pawns %+d" % d[chess.PAWN])
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=256))

    def look(q, name, n=1):
        r = e.analyse(q, chess.engine.Limit(depth=23, time=50), multipv=n)
        print("  Stockfish 17, %-18s depth %d: %s" % (name, r[0]["depth"], " | ".join("%s %s" % (x["score"].white(), q.variation_san(x["pv"][:4])) for x in r)))
        return [(q.san(x["pv"][0]), x["score"].white().score(mate_score=9999)) for x in r]
    r = look(at[38], "after 19...f5")
    assert r[0][1] > 60
    r = look(at[41], "before 21...Nf4", 3)
    assert r[0][0] == "Nf6" and r[0][1] > 60            # "should step back", "stood better"
    look(at[42], "after 21...Nf4")
    look(at[44], "before 23.Bd2", 2)
    r = look(at[48], "before 25.Rxb2", 3)
    assert r[0][0] == "Bxf3" and r[0][1] > 180 and r[1][1] < -150
    print("  -> 'only one move won': 25.Bxf3 wins for White, every other move loses")
    assert look(gh, "after 25.Bxf3")[0][1] > 180
    for n, name in ((49, "after 25.Rxb2"), (50, "after 25...fxe2"), (58, "after 29...Rxc1"), (93, "final position")):
        assert look(at[n], name)[0][1] < -250
    e.quit()


def captions():
    from draw import width
    for lines in [P.HOOK, P.KINGS, [P.WHERE], [P.SCORE], P.LEFT, [P.BLOW], [P.NOT], P.RESIGNED, P.END1, [P.SCORE2], P.END2, P.END3] + [c[2] for c in P.CAPS]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045, (s, r)
    assert P.TICK_AT[0] + sum(width(s, P.TICK_SIZE) + 14 for _, s in P.TICK) <= 1045
    j = lambda q: " / ".join(v[0] for v in q)
    rows = [(j(P.HOOK), P.B0, P.C1), (j(P.KINGS + [P.WHERE]), P.C1, P.C2), (P.SCORE[0], P.C1 + 3, P.C2)] + [(" / ".join(" ".join(q) for q in P.NAMES), P.C1, P.C2)]
    rows += [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [(s, b, P.TICK_END) for b, s in P.TICK]
    rows += [(q[0], P.LEFT_ON + n, P.HIT) for n, q in enumerate(P.LEFT)] + [(P.BLOW[0], P.HIT, P.HIT + 4), (P.NOT[0], P.GHOST_ON, P.BACK), (P.RESIGNED[0][0], P.RESIGN, P.C3), (P.RESIGNED[1][0], P.RESIGN + 1, P.C3),
             (j(P.END1), P.E1, P.E2), (P.SCORE2[0], P.E1B, P.E2), (j(P.END2), P.E2, P.B1), (j(P.END3), P.E3, P.B1), (P.SIGN[0], P.E3, P.B1)]
    for s, a, z in sorted(rows, key=lambda q: q[1]):
        print("  %-62s %5.2f - %5.2f s" % (s, max(0, P.t_of(a)), min(P.DUR, P.t_of(z))))


def beats():
    """every landing against the drums measured in the song itself: attacks in the band of the kick (30-200 Hz) and of the snare / clap (1.2-5 kHz)"""
    import librosa
    from scipy.signal import find_peaks
    sr, h, pad = 48000, 48, .5
    y = librosa.load(str(P.SONG), sr=sr, offset=P.SONG_IN - pad, duration=P.DUR + 2 * pad)[0]
    song = y[int(pad * sr):]
    print("the song's own end: the file ends at %.3f s, the film at %.3f s; peak per 0.2 s of the film from beat 191 (dB): %s" % (P.SONG_IN + len(song) / sr, P.SONG_IN + P.DUR, " ".join(
        "%.0f" % (20 * np.log10(np.abs(song[i:i + sr // 5]).max() + 1e-9)) for i in range(int(P.t_of(191) * sr), int(P.DUR * sr) - 99, sr // 5))))
    s = np.abs(librosa.stft(y, n_fft=768, hop_length=h, center=False))      # 16 ms windows; frame k has seen the song up to k + 16 ms
    fr = librosa.fft_frequencies(sr=sr, n_fft=768)
    f1 = lambda lo, hi: (lambda q: np.maximum(0, q[:, 16:] - q[:, :-16]).sum(0))(s[(fr > lo) & (fr <= hi)])     # rise over 16 ms
    low, mid = f1(30, 200), f1(1200, 5000)
    low, mid = low / np.percentile(low, 99), mid / np.percentile(mid, 99)
    o = low + mid
    at = lambda t: int(round((t + pad) * 1000)) - 24

    def attack(t, w=90):
        """all attacks of kick or snare within 90 ms that reach 60 % of the strongest one there; the one next to t"""
        a, c = at(t) - w, []
        for q, name in ((low, "kick"), (mid, "snare")):
            v = q[a:a + 2 * w + 1]
            c += [(abs(k - w), k - w, name) for k in find_peaks(np.pad(v, 1), height=.6 * max(low[a:a + 2 * w + 1].max(), mid[a:a + 2 * w + 1].max()))[0] - 1]
        k = min(c)
        return (a + w + k[1] + 24) / 1000 - pad, k[2]
    top = lambda t, w=30: float(o[at(t) - w:at(t) + w + 1].max())
    main = range(P.B0 + 1, 192)
    found = {b: attack(P.t_of(b)) for b in main}
    meas = {b: found[b][0] for b in main}
    d = np.array([1000 * (meas[b] - P.t_of(b)) for b in main])
    n = len(d) // 3
    print("beats measured: %d, measured - grid: median %+.0f ms, middle 80 %% %+.0f .. %+.0f ms; first third %+.0f, last third %+.0f (no drift)" % (len(d), np.median(d), *np.percentile(d, [10, 90]), np.median(d[:n]), np.median(d[-n:])))
    on, off = np.array([top(P.t_of(b)) for b in main]), np.array([top(P.t_of(b + .5)) for b in main])
    print("strength of the attacks: on the beats median %.2f, on the half beats %.2f" % (np.median(on), np.median(off)))
    assert np.median(on) > 1.25 * np.median(off)
    bass = _low(y, sr)
    order = sorted(main, key=lambda b: -top(P.t_of(b)))
    print("strongest attacks of the stretch: beats", order[:5], "| the bass on 125, 126, 127 (rms dB):", " ".join("%.0f" % (20 * np.log10(np.sqrt(np.mean(
        bass[int((P.t_of(b) + pad) * sr):int((P.t_of(b) + pad + .3) * sr)] ** 2)) + 1e-6)) for b in (125, 126, 127)))
    assert P.HIT in order[:2]
    print("  move            beat  arrival frame   s      measured s  error ms  strength  drum")
    err, last = [], None
    for m in P.game()[0]:
        b = m["land"]
        f = int(np.ceil(P.t_of(b) * P.FPS - .5))        # first frame that shows it standing on the square
        near = min(meas, key=lambda q: abs(meas[q] - f / P.FPS))
        err.append(1000 * (f / P.FPS - meas[near]))
        print("  %-14s  %d   %4d         %6.3f     %6.3f     %+4.0f     %.2f     %s%s" % ("%d%s%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"]), b, f, f / P.FPS, meas[near], err[-1], top(P.t_of(b)), found[b][1], "   not played" if m["ghost"] else ""))
        assert b == int(b) and near == b and abs(err[-1]) <= 33.4 and (last is None or b - last >= 2) and top(P.t_of(b)) > np.median(off), m["san"]
        last = b
    print("  largest error %.0f ms (limit 33); all on whole beats, two or more beats apart" % max(map(abs, err)))
    for q in [c[k] for c in P.CAPS for k in (0, 1)] + [P.C1, P.C2, P.C3, P.HIT, P.GHOST_ON, P.BACK, P.JUMP, P.RESIGN, P.E1, P.E1B, P.E2, P.E3, P.LEFT_ON, *P.HUSH] + [e[1] for e in P.EVENTS]:
        assert q == int(q), q
    print("all cuts, text changes and camera hits are on whole beats")


def _low(y, sr):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(3, [35, 130], "bandpass", fs=sr, output="sos"), y)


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
