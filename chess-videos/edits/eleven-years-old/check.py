"""Checks on the edit and the finished files: moves, final position, the line after the game, beats, captions, sound, decoding, loop.

check.py            before a render (moves, engine, timing, captions)
check.py final      the files in edits/private and edits/out as well, plus a sheet with one frame after every move"""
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

SLUG = P.SLUG
F = {"song": P.ROOT / f"edits/private/{SLUG}.mp4", "silent": P.ROOT / f"edits/out/{SLUG}_silent.mp4", "sfx": P.ROOT / f"edits/out/{SLUG}_sfx.mp4"}


def moves():
    game = chess.pgn.read_game(open(P.PGN))
    b = BD.Board.__new__(BD.Board)
    b.moves, b.final = P.game()
    b.t = [P.t_land(m["land"]) - .5 / P.FPS for m in b.moves]
    bd = game.board()
    for i, mv in enumerate(game.mainline_moves()):
        assert mv in bd.legal_moves
        bd.push(mv)
        if i < P.START:
            continue
        i -= P.START
        want = {s: p.symbol() for s, p in bd.piece_map().items()}
        pos, k, u = b.state(b.t[i] + .001)              # what the renderer puts on the squares right after the landing
        assert pos == want and k is None, (i, mv)
        if i + 1 < len(b.moves):
            assert b.t[i + 1] - b.dur(i + 1) > b.t[i], (i, "next move starts before this one lands")
    print("moves: %d legal, in order, shown position = PGN after every ply; result %s, final %s" % (len(b.moves), game.headers["Result"], bd.fen()))
    assert bd.fen() == b.final.fen() and len(b.moves) == 38
    onset, step = strokes()
    print("landings: measured beat = the table in plan.py; onset = the stroke = the rise of the song itself in five bands, measured without the table")
    bad = 0
    for q in [dict(name=("%d%s%s" % (m["ply"] // 2 + 1, "." if m["ply"] % 2 == 0 else "...", m["san"])), land=m["land"]) for m in b.moves] + [dict(name=n, land=g) for n, g in zip(("(not played) 29...bxc6", "(not played) 30.Rxb8"), P.GHOST)]:
        f = int(np.ceil(P.t_land(q["land"]) * P.FPS - 1))          # first frame on which the piece stands on its square (render.py: the frame nearest to the beat)
        t = P.t_land(q["land"])
        s = P.SONG_IN + t
        w = np.arange(int((s - .060) / step), int((s + .060) / step) + 1)
        k = w[(onset[w] * np.exp(-((w * step - s) / .055) ** 2)).argmax()]        # the stroke: strongest rise, near ones count more
        err = (f + .5) / P.FPS - (k * step - P.SONG_IN)
        rank = (onset[int(P.SONG_IN / step):int(P.SONG_OUT / step)] < onset[k]).mean()
        print("  %-24s beat %5.1f  film %6.3f s  song %7.3f s  frame %4d  picture - stroke %+3.0f ms | sound - stroke %+3.0f ms | stroke stronger rise than %2.0f %%" % (q["name"], q["land"], t, s, f, 1000 * err, 1000 * (s - k * step), 100 * rank))
        bad += abs(err) > .0334 or q["land"] % 2 != 1
    assert not bad, "a landing is off the beat"
    gaps = np.diff([P.t_land(m["land"]) for m in b.moves])
    print("  spacing: %.3f to %.3f s (once %.2f s, over the second picture)" % (gaps.min(), np.sort(gaps)[-2], gaps.max()))
    assert gaps.min() >= .5
    return b, bd


def strokes():
    """rise of the level in five bands every 5 ms: independent of the beat table"""
    from scipy.signal import butter, sosfiltfilt
    y, o = P.song().mean(1), 0
    for lo, hi, w in ((35, 120, 16), (120, 400, 8), (500, 2500, 6), (1500, 6000, 5), (6000, 14000, 4)):
        x = sosfiltfilt(butter(2, [lo, hi], "bandpass", fs=48000, output="sos"), y) ** 2
        n = w * 48
        l = 10 * np.log10(np.convolve(x, np.ones(n) / n, "same")[::240] + 1e-6)
        r = np.maximum(0, np.concatenate([[0, 0], l[4:] - l[:-4], [0, 0]]))
        o = o + r / r.std()
    return o, .005


def engine(bd):
    x = bd.copy()
    x.push_san("bxc6")
    x.push_san("Rxb8")
    assert x.is_pinned(chess.BLACK, chess.C8) and x.is_attacked_by(chess.WHITE, chess.C8)
    print("30.Rxb8: the queen on c8 is attacked by the rook and pinned to her king;", x.fen())
    y = bd.copy()
    pre = y.pop()
    print("29.Qxc6 takes:", y.piece_at(pre.to_square))
    y.pop()
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure({"Threads": 1, "Hash": 256})
    z = e.analyse(y, chess.engine.Limit(depth=22))
    print("  before 28...Qc8:", z["score"].white(), "best", y.variation_san(z["pv"][:5]))
    z = e.analyse(bd, chess.engine.Limit(depth=22))
    print("  after 29.Qxc6, best defence:", z["score"].white(), bd.variation_san(z["pv"][:8]))
    assert z["score"].white().score() > 350
    z = e.analyse(x, chess.engine.Limit(depth=20))
    print("  after 29...bxc6 30.Rxb8:", z["score"].white(), x.variation_san(z["pv"][:8]))
    e.quit()
    q = x.copy()
    for m in list(q.legal_moves):                       # whatever Black does, the queen is gone or given for the rook
        q.push(m)
        took = q.is_attacked_by(chess.WHITE, m.to_square if m.from_square == chess.C8 else chess.C8)
        assert took, m
        q.pop()
    print("  after every black reply the queen can be taken")


def all_words():
    """every caption: (lines, first beat, last beat, beat from which each line slides (None: stands at once), way out)"""
    out = [(R.Show.quote(), P.HOOK[0], P.HOOK[1], None, False)]
    out += [(it, a, min(b, P.C1), a, b < P.C1) for a, b, it in R.CAPS]
    out += [(R.Show.missed(), P.TALLY[0], P.TALLY[1], 52.6, False), (R.DARK1, P.C1, R.DARK_AT, None, False), (R.DARK2, R.DARK_AT, P.C2, R.DARK_AT, False), (R.RESIGNED, P.C2, P.C3, None, False),
            (R.Show.quote() + R.CLOSE, P.C3, P.B1, P.C3 + .8, False)]
    return sorted(out, key=lambda q: q[1])


def zoomed(b):
    """a dive is under way"""
    return any(c - a + .10 < b < c or c <= b < c + z * .62 for c, a, z in R.DIVES)


def captions():
    """lessons 1, 5, 6, 8, 9"""
    import cv2
    from draw import line
    parts = lambda m: cv2.connectedComponents((m > .35).astype(np.uint8), connectivity=8)[0] - 1
    for items, b0, b1, slide, leaves in all_words():
        n = 0
        for i in range(P.NF):
            b = P.b_of((i + .5) / P.FPS)
            if b0 <= b < b1 and not zoomed(b):
                dx, vx = (0, 0) if slide is None else R.Show.slide(b, slide, b1 if leaves else 999, 1)
                n += abs(dx) < 3 and abs(vx) < 1.5
        name = " / ".join(q[0].strip() for q in items)
        big = [q for q in items if q[3] > 80]
        rows = len({q[2] for q in big})
        A, want = np.zeros((P.H, P.W), np.float32), 0
        for s, x, y, size, _ in items:
            t = np.zeros_like(A)
            u = np.zeros_like(A)
            R.text_on(t, u, s, R.FLAT, x, -y, size, u * 0, (1.0, 1.0), px=int(size), over=1)
            A = np.maximum(A, t)
            want += sum(parts(line(ch, 200)[0]) for ch in s if ch != " ")
        ys, xs = np.nonzero(A > .35)
        got = parts(A)
        need = 2.0 if rows >= 3 else 1.5
        print("  %5.2f-%5.2f s  still %.2f s (needs %.1f)  x %d-%d  y %d-%d  letters apart: %s  | %s" % (P.t_of(b0), P.t_of(b1), n / P.FPS, need, xs.min(), xs.max(), ys.min(), ys.max(), got == want, name))
        assert n / P.FPS >= need - .001 and xs.min() >= 58 and xs.max() <= 1022 and ys.min() >= 60 and got == want, (name, got, want)
    words = " ".join(q[0] for q in R.CLOSE)
    small = " ".join(q[0] for q in R.CREDIT[1:])
    print("  resignation to the end: %.2f s | new words at the end: %s" % (P.DUR - P.t_of(P.C2), words + " + small: " + small))
    assert P.DUR - P.t_of(P.C2) <= 5 and len((words + " " + small).split()) <= 10
    sh = R.Show.__new__(R.Show)
    sh.b = BD.Board.__new__(BD.Board)
    sh.b.moves, _ = P.game()
    sh.b.t = [P.t_land(m["land"]) - .5 / P.FPS for m in sh.b.moves]
    for m, t in zip(sh.b.moves, sh.b.t):                # both squares of every move, whole, from the start of the move to its landing
        dur = sh.b.dur(m["i"])
        room = 9999
        for u in np.linspace(0, 1, 9):
            cam = sh.cam(P.b_of(t - dur * (1 - u) + .5 / P.FPS))
            for q in (m["a"], m["b"]):
                cx, cy = BD.cell(q)
                for ex in (0, 1):
                    for ey in (0, 1):
                        x, y = cam.pt(BD.X0 + (cx + ex) * BD.SQ, BD.Y0 + (cy + ey) * BD.SQ)
                        room = min(room, x, P.W - x, y, P.H - y)
        if cam.z > 1.12:
            print("  punch-in at %s: zoom %.2f, both squares inside by at least %.0f px" % (m["san"], cam.z, room))
        assert room > 0, (m["san"], room)
    away = 0
    best = 0
    for i in range(P.NF):
        b = P.b_of((i + .5) / P.FPS)
        away = away + 1 if P.TALLY[1] + 1.3 < b < P.C3 - .7 and sh.cam(b).z > 1.12 else 0
        best = max(best, away)
    print("  longest time without the whole board %.2f s" % (best / P.FPS))
    assert best / P.FPS <= 1.8
    y = P.song().mean(1)
    from scipy.signal import butter, sosfilt
    lo = sosfilt(butter(4, 120, fs=48000, output="sos"), y)
    lev = lambda s, d: 20 * np.log10(np.std(lo[int(s * 48000):int((s + d) * 48000)]) + 1e-9)
    k = P.SONG_IN + P.t_of(P.KEY)
    print("  drums and bass (below 120 Hz): %.0f dB in the 1.2 s before 29.Qxc6, %.0f dB in the 1.2 s from it on" % (lev(k - 1.25, 1.2), lev(k, 1.2)))
    assert lev(k, 1.2) - lev(k - 1.25, 1.2) > 8


def files():
    import pyloudnorm as pyln
    from engine2 import audio as A
    for n, f in F.items():
        q = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True)
        p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(f)], capture_output=True, text=True).stdout)
        print("%s: %.1f MB, decode errors %d |" % (n, f.stat().st_size / 1e6, len(q.stderr.splitlines())),
              " | ".join(" ".join(str(s.get(k, "")) for k in ("codec_name", "width", "height", "r_frame_rate", "nb_frames", "duration", "color_space")) for s in p["streams"]))
        assert not q.stderr
    k = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=pts_time,size", "-of", "csv=p=0", str(F["song"])], capture_output=True, text=True).stdout.split()
    k = np.array([[float(v) for v in x.strip(",").split(",")[:2]] for x in k])
    k = k[np.argsort(k[:, 0]), 1] / 1000
    print("  kB per frame: median %.0f, last ten %s" % (np.median(k), k[-10:].round().astype(int)))
    pcm = lambda f, *a: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", *a, "-i", str(f), "-vn", "-ar", "48000", "-ac", "2", "-f", "f32le", "-"], capture_output=True).stdout, np.float32).reshape(-1, 2).astype(np.float64)
    mix = pcm(F["song"])
    src = P.song()
    for t0 in (0, 8, 16, 24, 32, 40):
        a = mix[int(t0 * 48000):int((t0 + 2) * 48000)].mean(1)
        c0 = int((P.SONG_IN + t0) * 48000)
        best = max((float(np.dot(a, src[c0 + o:c0 + o + len(a)].mean(1))), o) for o in range(-400, 401))
        s = src[c0 + best[1]:c0 + best[1] + len(a)].mean(1)
        g = np.dot(a, s) / np.dot(s, s)
        print("  song at %2d s: offset %+.2f ms, gain %.2f dB, rest %.0f dB" % (t0, best[1] / 48, 20 * np.log10(g), 20 * np.log10(np.std(a - g * s) / np.std(a))))
    print("  song version: %.2f LUFS, true peak %.2f dBTP | sfx version: true peak %.2f dBTP" % (pyln.Meter(48000).integrated_loudness(mix), A._true_peak_db(mix), A._true_peak_db(pcm(F["sfx"]))))
    assert A._true_peak_db(mix) <= -1
    m = pyln.Meter(48000, block_size=1.0)
    print("  loudness of every second (LUFS):", " ".join("%.0f" % m.integrated_loudness(mix[k * 48000:(k + 1) * 48000]) for k in range(int(P.DUR))))
    print("  last 1.6 s, level per 0.2 s (dB):", " ".join("%.0f" % (20 * np.log10(np.std(mix[-k * 9600 - 1:len(mix) - (k - 1) * 9600]) + 1e-9)) for k in range(8, 0, -1)))


def pictures():
    import cv2
    w, h = 270, 480
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(F["song"]), "-vf", f"scale={w}:{h}:flags=area+accurate_rnd+full_chroma_int", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], capture_output=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    assert len(v) == P.NF
    d = lambda a, b: float(np.abs(v[a].astype(np.float32) - v[b].astype(np.float32)).mean())
    print("frames: %d | loop: last against first %.2f grey levels (first against second %.2f)" % (len(v), d(-1, 0), d(0, 1)))
    for cut_, a, z in R.DIVES:                          # lesson 7
        k = range(int(P.f_of(cut_ - a)), min(P.NF, int(P.f_of(cut_ + z))))
        burnt = max(float((v[i].min(-1) >= 250).mean()) for i in k)
        print("  dive at %.2f s: at most %.1f %% of a frame at 250 or more, brightest mean %.0f" % (P.t_of(cut_), 100 * burnt, max(v[i].mean() for i in k)))
        assert burnt < .12
    m = np.array([d(i, i + 1) for i in range(len(v) - 1)])
    print("picture change per frame: median %.2f, still frames (< 0.4): %d" % (np.median(m), int((m < .4).sum())))
    game, _ = P.game()
    cells = []
    for q in game:
        c = v[min(P.NF - 1, int(np.ceil(P.f_of(q["land"]) - .5)) + 1)].copy()
        cv2.putText(c, f"{q['ply'] // 2 + 1}{'.' if q['ply'] % 2 == 0 else '...'}{q['san']}", (8, 470), cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 0, 220), 2, cv2.LINE_AA)
        cells.append(c)
    while len(cells) % 12:
        cells.append(np.zeros_like(cells[0]))
    cv2.imwrite(str(P.BUILD / "stills/check_moves.png"), np.vstack([np.hstack(cells[k:k + 12]) for k in range(0, len(cells), 12)]))
    pick = np.linspace(0, P.NF - 1, 40).astype(int)
    cv2.imwrite(str(P.BUILD / "stills/check_sheet.png"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))


if __name__ == "__main__":
    _, bd = moves()
    engine(bd)
    captions()
    if "final" in sys.argv:
        files()
        pictures()
