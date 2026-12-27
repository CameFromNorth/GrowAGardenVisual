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
    assert n == 84 and k == len(P.LAND) == 37 and bd.fen() == final.fen()
    h = g.headers
    assert (h["Date"], h["Round"], h["Result"], h["White"][:6], h["Black"][:8]) == ("1985.11.09", "24", "0-1", "Karpov", "Kasparov")
    assert P.PLIES == list(range(48, 85))               # nothing is left out between the first move shown and the last move of the game
    print("moves: 24...Rce8 to 42...Nd4+, %d plies without a gap, legal, picture = PGN before and after every one" % k)
    # the prices
    print("captures:", ", ".join("%d%s%s takes %s" % ((n + 1) // 2, "." if n % 2 else "...", san[n], cap[n]) for n in cap if cap[n]))
    val = dict(p=1, n=3, b=3, r=5, q=9, k=0)
    mat = lambda n: sum(val[p.symbol().lower()] * (1 if p.color else -1) for p in at[n].piece_map().values())
    assert mat(54) == 0 and cap[55] == "p" and not any(cap[n] for n in range(56, 63)) and mat(62) == 1               # "he gave a pawn."
    assert cap[63] == "p" and cap[64] is None and mat(64) == 2                                                       # "he gave one more."
    assert san[66] == "Nxe3" and cap[66] == "b" and san[67] == "Qxe3" and cap[67] == "n"                             # a knight for a bishop, no caption
    assert cap[71] == cap[73] == "p" and san[74] == "Rxb3" and cap[74] == "n" and cap[75] == "p"                     # "white went for the pawns." "he took a knight."
    assert san[82] == "Bxg2+" and cap[82] == "b" and san[83] == "Kxg2" and cap[83] == "b"                            # a bishop for a bishop, no caption
    assert [san[n] for n in (53, 59, 61)] == ["Rg3", "Rg4", "Rh4"] and chess.H4 in at[61].attackers(chess.WHITE, chess.H7) and at[61].king(chess.BLACK) == chess.G8      # "a rook came for his king."
    assert all(at[n].is_check() for n in (80, 82, 84)) and san[79] == "e5"                                            # "he gave check after check."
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
    assert abs(ev[78]) < 60 and ev[79] < -400 and ev[84] < -400                     # "one pawn move lost the game."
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
    # the hit with the steepest rise (level of the 120 ms after it against the 55 ms before it) carries the decisive move
    y0, lev = int(sr * 1), lambda a, z: 10 * np.log10(np.mean(y[int(a):int(z)] ** 2) + 1e-9)
    rise_ = {b: lev(y0 + P.t_of(b) * sr, y0 + (P.t_of(b) + .12) * sr) - lev(y0 + (P.t_of(b) - .06) * sr, y0 + (P.t_of(b) - .005) * sr) for b in range(1, P.B1)}
    top = sorted(rise_, key=rise_.get)[::-1]
    print("steepest hits of the stretch (beat, dB):", " ".join("%d: %.1f" % (b, rise_[b]) for b in top[:6]), "| 42...Nd4+ on %d: %.1f" % (P.KEY, rise_[P.KEY]))
    assert top[0] == P.LAND[79] == P.MISTAKE            # 40.e5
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
    for b in [P.CH, P.CS, P.CF, P.C1, P.CR, P.C2, P.C3, P.FELL]:
        assert b == int(b), b
    g = np.diff(sorted(P.LAND.values())) * P.T
    print("  all landings within 1 frame of a measured drum; seconds between them %.3f to %.3f, mean %.2f; picture cuts on whole beats" % (g.min(), g.max(), g.mean()))
    assert g.min() >= .5


def shown():
    """every caption: (name, lines, function beat -> None or [(words, size, x, baseline, speed in px a frame)] on screen)"""
    sh = R.Show.__new__(R.Show)
    sh.b = BD.Board.__new__(BD.Board)
    sh.b.moves, _ = P.game()
    sh.b.t = [P.t_of(m["land"]) for m in sh.b.moves]
    out = []

    def board(b0, b1, lines, come, s0, s1, mid=None):
        def f(b):
            if not max(b0, s0) <= b < min(b1, s1):
                return None
            c = sh.calm(b) if sh.on_top(b) else sh.cam(b)
            q = []
            for s, x, y, size, _, side in lines:
                dx, vx = sh.slide(b, b0, b1, side, come=come, **({} if mid is None else dict(mid=mid)))
                q.append((s, size * c.z, *c.pt(x + dx, y), vx))
            return q
        return f
    for b0, b1, lines, come in R.CAPS:
        out.append((" / ".join(q[0] for q in lines), len(lines), board(b0, b1, lines, come, P.CS, P.CF)))
    dk = [(s, x, y, R.fit(s, w), None, d) for s, x, y, w, d in R.DARK_TEXT]
    out.append((" / ".join(q[0] for q in dk) + "  (not played)", 2, board(40, R.DARK_OUT, dk, 1.0, P.C1, P.CR, 72.3)))
    out.append(("mate.  (not played)", 1, board(R.MATE_IN, 199, [("mate.", 100, 536, R.fit("mate.", 850), None, 1)], .7, P.C1, P.CR, 76.0)))

    def wall(b0, b1, mid, lines, s0, s1):
        rows = sorted({q[2] for q in lines})

        def f(b):
            if not max(b0, s0) <= b < min(b1, s1):
                return None
            q = []
            for s, x, y, w, _ in lines:
                a, v = sh.slide(b, b0, b1, (-1) ** rows.index(y), mid=mid, creep=3.0, come=.8 if b0 != 78.55 else .6)
                q.append((s, R.fit(s, w), x + a, y, v))
            return q
        return f
    for blocks, s0, s1 in ((R.HOOK, 0, P.CH), (R.ASIDE, P.CF, P.C1), (R.RESIGN, P.CR, P.C2)):
        for b0, b1, mid, lines in blocks:
            out.append((" / ".join(q[0] for q in lines), len({q[2] for q in lines}), wall(b0, b1, mid, lines, s0, s1)))
    q = R.SCORE[0][3]
    out.append((" / ".join(v[0] for v in q), 2, lambda b, q=q: [(s, R.fit(s, w), x, y, 0) for s, x, y, w, _ in q] if P.CH <= b < P.CS else None))
    q = [v for v in R.LAST if not v[4]]
    out.append((" / ".join(v[0] for v in q), 2, lambda b, q=q: [(s, R.fit(s, w), x, y, 0) for s, x, y, w, _ in q] if P.C2 <= b < P.C3 else None))
    return sh, sorted(out, key=lambda v: next(b for b in np.arange(0, 88, .05) if v[2](b)))


def captions():
    """fully still (slower than 4 px a frame, picture not diving) for 1.5 s, with three lines 2 s; 60 px margin while still; no letters touch"""
    import cv2
    from draw import line, width
    sh, caps = shown()
    fr = [(i, P.b_of((i + .5) / P.FPS)) for i in range(P.NF)]
    mids, bad = [], []
    for name, rows, f in caps:
        on = [(i, b) for i, b in fr if f(b)]
        still, pos = [], {}
        for i, b in on:
            q = f(b)
            pos[i] = q
            away = not sh.on_top(b) and P.CS <= b < P.CF and sh.cam(b).z > 1.13
            p = pos.get(i - 1)
            rest = p is not None and all(max(abs(u[2] - v[2]), abs(u[3] - v[3])) < 5 for u, v in zip(p, q))        # px a frame
            if all(abs(v[4]) < 4 for v in q) and rest and not away and R.dive(b) < 1.03:
                still.append(i)
        run = max(np.split(np.array(still), np.where(np.diff(still) > 1)[0] + 1), key=len)
        L = min(v[2] for i in run for v in pos[i])
        Q = max(v[2] + width(v[0], int(v[1])) for i in run for v in pos[i])
        U = min(v[3] - .74 * v[1] for i in run for v in pos[i])
        print("  %-50s %5.2f-%5.2f s, still %.2f s, margins left %.0f right %.0f top %.0f" % (name, on[0][0] / P.FPS, (on[-1][0] + 1) / P.FPS, len(run) / P.FPS, L, P.W - Q, U))
        if not (len(run) / P.FPS >= (2.0 if rows > 2 else 1.5) and L >= 60 and P.W - Q >= 60 and U >= 60):
            bad.append(name)
        mids.append(int(run[len(run) // 2]))
        for v in f(P.b_of((run[0] + .5) / P.FPS)):       # letters: every glyph is a part of its own, as many parts as in loose type
            n = [cv2.connectedComponents((line(v[0], 200, 800, t)[0] > .35).astype(np.uint8))[0] for t in (-.058, .15)]
            assert n[0] == n[1], (v[0], n)
        q = f(P.b_of((run[0] + .5) / P.FPS))             # lines of one caption keep clear of each other
        for u in q:
            for v in q:
                if u[3] < v[3] - 5:
                    a = np.zeros((1000, 1200), np.uint8)
                    b_ = a.copy()
                    for w, A in ((u, a), (v, b_)):
                        m, ox, oy, _, ss = line(w[0], int(w[1]))
                        m = cv2.resize(m, None, fx=1 / ss, fy=1 / ss, interpolation=cv2.INTER_AREA)
                        x, y = int(w[2] - ox / ss) + 60, int(w[3] - oy / ss) + 100
                        A[y:y + m.shape[0], x:x + m.shape[1]] = (m > .3)[:A.shape[0] - y, :A.shape[1] - x]
                    assert not (cv2.dilate(a, np.ones((17, 17), np.uint8)) & b_).any(), (u[0], v[0])
    assert not bad, bad
    n = sum(len(c[0].split()) for c in [(q[0],) for q in R.LAST if not q[4]])
    print("  closing words: %d; from the king's fall (resignation) to the end %.2f s, from the first letter of 'resigned' %.2f s" % (n, P.DUR - P.t_of(P.FELL), P.DUR - P.t_of(R.RESIGN[0][0])))
    assert n <= 10 and P.DUR - P.t_of(R.RESIGN[0][0]) <= 5.05
    land = [m["land"] for m in sh.b.moves]
    game = [c for c in R.CAPS if c[0] > 20]
    assert all(sum(c[0] <= q < d[0] for q in land) >= 2 for c, d in zip(game, game[1:]))                              # at most one caption for two moves
    for m, t in zip(sh.b.moves, sh.b.t):                # both squares of every move are in the picture when it lands
        c = sh.cam(P.b_of(t))
        for q in (m["a"], m["b"]):
            x, y = c.pt(*BD.sq_xy(q))
            h = .42 * BD.SQ * c.z
            assert x - h > -6 and x + h < P.W + 6 and y - h > 0 and y < P.H - 20, (m["san"], chess.square_name(q), x, y)
    away = [i for i, b in fr if P.CS + 1 < b < P.CF - .8 and sh.cam(b).z > 1.13]
    run = np.split(away, np.where(np.diff(away) > 1)[0] + 1)
    print("  both squares of every move are in the picture; camera away from the whole board:", " ".join("%.2f-%.2f s" % (r[0] / P.FPS, r[-1] / P.FPS) for r in run))
    assert max(len(r) for r in run) / P.FPS < 1.8
    return mids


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
    white = [(x.min(-1) >= 250).mean() for x in v]
    print("pure white: at most %.1f %% of a frame (frame %d)" % (100 * max(white), int(np.argmax(white))))
    assert max(white) < .25
    cells = [v[min(P.NF - 1, int(P.f_of(q["land"]) + 2))] for q in P.game()[0]] + [v[-1], v[0], v[1]] + [v[-1] * 0] * 5
    cv2.imwrite(str(P.BUILD / "stills/check_moves.jpg"), np.vstack([np.hstack(cells[k:k + 9]) for k in range(0, 45, 9)]))
    cells = [v[i] for i in captions()]
    cells += [v[0] * 0] * (-len(cells) % 9)
    cv2.imwrite(str(P.BUILD / "stills/check_captions.jpg"), np.vstack([np.hstack(cells[k:k + 9]) for k in range(0, len(cells), 9)]))


if __name__ == "__main__":
    if "captions" not in sys.argv:
        moves()
        beats()
    captions()
    if "final" in sys.argv:
        files()
