"""CUT=long check.py for the long cut.   check.py: moves, claims (Stockfish), captions.   check.py final: the finished files too, and two contact sheets in build/.../stills, for the cut that CUT names"""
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
    b.tracks, (_, final) = P.tracks(), P.game()
    b.use(0)
    bd, k, at = g.board(), 0, {}
    for n, mv in enumerate(g.mainline_moves(), 1):
        at[n] = bd.copy()                               # the position before ply n
        assert mv in bd.legal_moves
        if n == min(P.LAND):                            # the first frame shows the position before the first ply
            assert b.state(0)[0] == {s: p.symbol() for s, p in bd.piece_map().items()}
        bd.push(mv)
        if n in P.LAND:                                 # what the renderer puts on the squares right after the landing
            pos, q, _ = b.state(b.t[k] + .001)
            assert pos == {s: p.symbol() for s, p in bd.piece_map().items()} and q is None, (n, mv)
            k += 1
    first = P.game()[0][0]
    assert k == len(P.LAND) and sorted(P.LAND) == list(range(min(P.LAND), n + 1)) and bd.fen() == final.fen()
    gaps = np.diff(b.t)
    print("moves: %d%s%s to 58...Ke5, %d plies, legal, position = PGN after every one, last ply = end of the PGN | %s, %s, round %s, %s" % ((first["ply"] + 1) // 2, "." if first["ply"] % 2 else "...", first["san"], k, g.headers["Event"], g.headers["Date"], g.headers["Round"], g.headers["Result"]))
    print("seconds between landings: min %.2f, max %.2f; flight times %.2f-%.2f" % (gaps.min(), gaps.max(), min(b.dur(i) for i in range(k)), max(b.dur(i) for i in range(k))))
    assert gaps.min() >= .5 and g.headers["Result"] == "0-1" and g.headers["Round"] == "14"
    count = lambda q: "".join(sorted(p.symbol() for p in q.piece_map().values()))
    assert count(at[105]) == "BKPRbkppr" and count(bd) == "KPkpp", (count(at[105]), count(bd))
    print("material: 'a pawn down' before 53.Ba8 K R B P - k r b p p | 'two pawns against one' at the end K P - k p p")
    if P.LONG:
        worth = dict(p=1, n=3, b=3, r=5, q=9, k=0)
        bal = lambda q: sum(worth[p.symbol().lower()] * (1 if p.color else -1) for p in q.piece_map().values())
        assert bal(at[57]) == 0 and all(bal(at[n]) == -1 for n in range(65, 110, 2)), [bal(at[n]) for n in range(57, 110, 2)]
        print("  'a pawn down since move 29': White to move, material balance on moves 29-55:", [bal(at[n]) for n in range(57, 110, 2)])
    x = at[113].copy()                                  # after 56...Bd5, White to move
    for m in [m for m in x.legal_moves if x.piece_at(m.from_square).piece_type == chess.BISHOP]:
        y = x.copy()
        y.push(m)
        assert any(r.to_square == m.to_square for r in y.legal_moves), m
        print("  57.%s can be taken" % x.san(m), end="")
    y = x.copy()
    y.push(chess.Move.null())
    assert chess.Move(chess.D5, chess.A8) in y.legal_moves
    print(" | and it is attacked on a8: 'no escape'")
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=256))
    for q, name in ((at[105], "before 53.Ba8"), (at[109], "before 55.Rf2"), (at[110], "after 55.Rf2"), (at[112], "after 56.Kxf2"), (bd, "final position")):
        r = e.analyse(q, chess.engine.Limit(depth=30, time=60))
        s = r["score"].white()
        print("  Stockfish 17, %-15s depth %d: %s   %s" % (name, r["depth"], s, q.variation_san(r["pv"][:6])))
        assert abs(s.score(mate_score=9999)) < 40 if name.startswith("before") else s.score(mate_score=9999) < -500
    if P.LONG:                                          # "still a dead draw": every white move from 30 to 55
        v = [e.analyse(at[n], chess.engine.Limit(depth=20))["score"].white().score() for n in range(59, 110, 2)]
        print("  Stockfish depth 20 before White's moves 30-55: from %d to %d centipawns" % (min(v), max(v)))
        assert max(map(abs, v)) < 50
        for (b0, b1, ply, line), t in zip(P.NOT_PLAYED, P.tracks()[1:]):
            q = at[ply].copy() if ply in at else bd.copy()
            assert t[2][0]["before"] == {s: p.symbol() for s, p in q.piece_map().items()}
            for san, _ in line:
                q.push_san(san)
                r = e.analyse(q, chess.engine.Limit(depth=30, time=60))
                s = r["score"].white()
                print("  not played, after %-6s depth %d: %s" % (san, r["depth"], s))
                if ply == P.KEY_PLY:
                    assert -20 < s.score(mate_score=9999) <= -5
            if ply != P.KEY_PLY:
                assert s.score(mate_score=9999) < -5000
                assert chess.pgn.read_game(open(P.PGN)).end().board().piece_map() and [str(p) for p in q.piece_map().values()].count("p") == 1
            assert any(b0 <= c[0] + .1 and c[1] >= b1 and any(l[0].startswith("not played") for l in c[2]) for c in P.CAPS)
        print("  both variations carry 'not played' for their whole length")
    e.quit()


def captions():
    from draw import width
    for lines in [P.HOOK, P.KINGS, [P.WHERE], *[q[1] for q in P.STRIKES], P.LEFT, [P.BLOW], P.RESIGNED, P.END1, P.END2] + [c[2] for c in P.CAPS]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045, (s, r)
    j = lambda q: " / ".join(v[0] for v in q)
    for s, a, z in sorted([(j(P.HOOK), P.B0, P.C1), (j(P.KINGS + [P.WHERE]), P.C1, P.C2)] + [(j(q[1]), q[0], P.C2) for q in P.STRIKES] + [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [
            (j(P.LEFT), P.HUSH[0], 0), (P.BLOW[0], 0, P.BLOW_END), (j(P.RESIGNED), P.RESIGN, P.C3), (j(P.END1), P.C3, P.B1), (j(P.END2), P.E2, P.B1)], key=lambda q: q[1]):
        print("  %-52s %5.2f - %5.2f s" % (s, max(0, P.t_of(a)), min(P.DUR, P.t_of(z))))


def beats():
    """{beat: (measured time in the film, strength)}: the strongest onset within 60 ms of every beat of the grid, all frequencies"""
    import librosa
    sr, hop = 48000, 96
    y, _ = librosa.load(str(P.SONG), sr=sr, mono=True, offset=P.SONG_IN - .5, duration=P.DUR + 1)
    S = np.log1p(20 * np.abs(librosa.stft(y, n_fft=2048, win_length=1024, hop_length=hop)))[1:512]
    e = np.maximum(0, S[:, 3:] - S[:, :-3]).sum(0)
    t = (np.arange(len(e)) + 1.5) * hop / sr - .5
    out = {}
    for b in np.arange(P.B0, P.B1, .5):
        k = np.where(np.abs(t - P.t_of(b)) < .06)[0]
        i = k[np.argmax(e[k])]
        out[float(b)] = float(t[i]), float(e[i])
    return out


def sync():
    """every landing against the nearest measured beat"""
    m = beats()
    med = lambda q: float(np.median([m[b][1] for b in q]))
    print("strength of the onsets: even beats %.0f | odd beats %.0f | half beats %.0f" % (med([b for b in m if b % 2 == 0]), med([b for b in m if b % 2 == 1]), med([b for b in m if b % 1])))
    rows = [((f"{(q['ply'] + 1) // 2}{'.' if q['ply'] % 2 else '...'}" if q["ply"] else "not played ") + q["san"], q["land"]) for t in P.tracks() for q in t[2]] + [("the white king falls", P.RESIGN)]
    whole = {b: v for b, v in m.items() if b % 1 == 0 and v[1] > 150}
    bad = []
    print("  move                  beat   frame at   beat measured at   picture    sound    onset strength")
    for name, land in sorted(rows, key=lambda q: q[1]):
        frame = int(np.ceil(P.t_of(land) * P.FPS - .5)) / P.FPS                 # the first frame that shows the piece on its square
        b = min(whole, key=lambda b: abs(whole[b][0] - P.t_of(land)))
        t, s = whole[b]
        e0, e1 = 1000 * (frame - t), 1000 * (P.t_of(land) - t)
        print("  %-20s %5s %9.3f s %13.3f s %+10.0f ms %+6.0f ms %10.0f" % (name, land, frame, t, e0, e1, s))
        if max(abs(e0), abs(e1)) > 33 or b != land:
            bad.append(name)
    print("  off the beat (> 33 ms, or no measured beat there):", bad or "none")
    if P.LONG:
        assert not bad
        off = [b for b in [c[k] for c in P.CAPS for k in (0, 1)] + [P.C1, P.C2, P.C3, P.E2, P.RESIGN, P.HUSH[0], P.BLOW_END] + [q[0] for q in P.STRIKES] + [v for q in P.NOT_PLAYED for v in q[:2]]
               + [e[1] for e in P.EVENTS] if b % 1]
        assert not off, off
        print("  cuts, changes of words and camera hits: all on whole beats")


def crops():
    """every piece whole at rest, outside the big zoom and the dives"""
    import render as R
    sh = R.Show.__new__(R.Show)
    sh.b = BD.Board.__new__(BD.Board)
    sh.b.tracks = P.tracks()
    bad = set()
    for i in range(P.NF):
        b = P.b_of((i + .5) / P.FPS)
        if P.C1 - .6 <= b < P.C2 + .7 or b >= P.C3 - .5 or -.6 < b < 4.5 or b < P.B0 + 1.3:
            continue
        c = sh.cam(b)
        for s in sh.b.state(P.t_of(b))[0]:
            x, y = BD.sq_xy(s)
            q = [c.pt(x + e * .36 * BD.SQ, y + h * BD.SQ) for e in (-1, 1) for h in (.1, -1.0)]
            if max(max(-p[0], p[0] - P.W, -p[1], p[1] - P.H) for p in q) > 4:
                bad.add((round(b, 1), chess.square_name(s)))
    print("pieces cut by the edge of the picture (outside the zoom on f2 and the dives):", sorted(bad) or "none")
    assert not bad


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
    for t0 in (0, 3, 6, 11, 14, 17, 21, 22, *range(25, int(P.DUR) - 1, 4)):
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
    if P.LONG:                                          # the song ends by itself: the levels of the source, half a second each, up to the last frame
        lv = lambda x, i: 10 * np.log10(np.mean(x[i * 24000:(i + 1) * 24000] ** 2) + 1e-12)
        q = src[int(P.SONG_IN * 48000):int((P.SONG_IN + P.DUR) * 48000)]
        n = len(q) // 24000
        e = [lv(q, i) for i in range(n - 8, n)]
        print("  the last 4 s in the song file itself, per half second:", " ".join("%.0f" % v for v in e), "| in the film:", " ".join("%.0f" % lv(mix, i) for i in range(n - 8, n)))
        assert e[-1] < e[0] - 15 and all(np.diff(e[-4:]) < 0)
    tp = A._true_peak_db(mix)
    print("  song version %.2f LUFS, true peak %.2f dBTP | sfx version true peak %.2f dBTP" % (pyln.Meter(48000).integrated_loudness(mix), tp, A._true_peak_db(pcm(F["sfx"]))))
    assert tp <= -1
    w, h = 270, 480
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(F["song"]), "-vf", f"scale={w}:{h}:flags=area", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], capture_output=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    m = np.array([np.abs(v[i].astype(np.float32) - v[i + 1]).mean() for i in range(len(v) - 1)])
    print("frames %d, change per frame: median %.2f, still frames (< 0.3): %d" % (len(v), np.median(m), (m < .3).sum()))
    pick = np.linspace(0, P.NF - 1, 40).astype(int)
    cv2.imwrite(str(P.BUILD / f"stills/{P.NAME}_sheet.jpg"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))
    cells = [v[min(P.NF - 1, int(P.f_of(q["land"]) + 2))] for q in P.game()[0]] + [v[-1], v[0], v[1]]
    cells += [np.zeros_like(cells[0])] * (-len(cells) % 9)
    cv2.imwrite(str(P.BUILD / f"stills/{P.NAME}_moves.jpg"), np.vstack([np.hstack(cells[k:k + 9]) for k in range(0, len(cells), 9)]))


if __name__ == "__main__":
    moves()
    captions()
    sync()
    if P.LONG:
        crops()
    if "final" in sys.argv:
        files()
