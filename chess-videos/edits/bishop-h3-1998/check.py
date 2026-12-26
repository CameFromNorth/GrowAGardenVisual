"""check.py: moves, claims (Stockfish), beats, captions.   check.py final: the finished files too, and two contact sheets"""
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

# the game as given by the lichess masters database, https://explorer.lichess.ovh/masters/pgn/jGpqLI0o (downloaded)
LICHESS = ("d4 Nf6 c4 g6 Nc3 d5 cxd5 Nxd5 e4 Nxc3 bxc3 Bg7 Bb5+ c6 Ba4 O-O Ne2 Nd7 O-O e5 f3 Qe7 Be3 Rd8 Qc2 Nb6 Bb3 Be6 Rad1 Nc4 Bc1 b5 f4 exd4 Nxd4 Bg4 Rde1 Qc5 Kh1 a5 "
           "h3 Bd7 a4 bxa4 Ba2 Be8 e5 Nb6 f5 Nd5 Bd2 Nb4 Qxa4 Nxa2 Qxa2 Bxe5 fxg6 hxg6 Bg5 Rd5 Re3 Qd6 Qe2 Bd7 c4 Bxd4 cxd5 Bxe3 Qxe3 Re8 Qc3 Qxd5 Bh6 Re5 Rf3 Qc5 Qa1 Bf5 Re3 f6 "
           "Rxe5 Qxe5 Qa2+ Qd5 Qxd5+ cxd5 Bd2 a4 Bc3 Kf7 h4 Ke6 Kg1 Bh3 gxh3 Kf5 Kf2 Ke4 Bxf6 d4 Be7 Kd3 Bc5 Kc4 Be7 Kb3")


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
    assert n == 106 and sorted(P.LAND) == list(range(94, 107)) and bd.fen() == final.fen()
    assert " ".join(sans) == LICHESS and g.headers["Result"] == "0-1"
    v = at[P.LINE_AT].copy()                            # the line that was not played
    for san, land in P.LINE:
        v.push_san(san)
        assert b.state(P.t_of(land) + .001)[0] == show(v) and P.VAR[0] < land < P.VAR[1]
    assert b.state(P.t_of(P.VAR[1]) + .001)[0] == show(at[106]) == b.state(P.t_of(P.END) + .001)[0]
    print("moves: 47...Bh3 to 53...Kb3, %d plies, legal, position = PGN after every one, PGN = lichess masters database; the line 54.Bc5 ends with a black queen, tagged from beat %d to %d" % (len(P.LAND), *P.VAR))
    gaps = np.diff(sorted(b.t))
    print("seconds between landings: min %.2f, median %.2f, max %.2f" % (gaps.min(), np.median(gaps), gaps.max()))
    assert gaps.min() >= .6
    men = lambda x, c: "".join(sorted(p.symbol().lower() for p in x.piece_map().values() if p.color == c))
    # "he gave away his last piece": king, bishop and pawns before, the bishop is taken on h3 by the pawn
    assert men(at[93], chess.BLACK) == "bkpppp" and men(at[95], chess.BLACK) == "kpppp" and sans[93:95] == ["Bh3", "gxh3"]
    # "no pieces. just pawns." on 51...Kd3; "one bishop, two pawns": the bishop against the a- and the d-pawn (the g-pawn stays home)
    assert men(at[102], chess.BLACK) == "kppp" and men(at[106], chess.WHITE) == "bkpp"
    assert {chess.square_name(s) for s in at[106].pieces(chess.PAWN, chess.BLACK)} == {"a4", "d4", "g6"}
    # the walk; "he stepped aside for his pawn": 52...Kc4 leaves d3, the square in front of the d-pawn
    assert [at[n].king(chess.BLACK) for n in (94, 96, 98, 102, 104, 106)] == [chess.parse_square(q) for q, _ in P.STEPS] and [P.LAND[n] for n in (96, 96, 98, 102, 104, 106)] == [q[1] for q in P.STEPS]
    assert chess.Move.from_uci("d4d3") not in at[103].legal_moves and at[104].piece_at(chess.D3) is None
    # "white's king came too late": 49.Kf2 heads for e3; after 49...Ke4 he can no longer go there
    assert at[98].is_attacked_by(chess.BLACK, chess.E3) and not at[96].is_attacked_by(chess.BLACK, chess.E3)
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=256))
    val = lambda q: q["score"].white().score(mate_score=100000)
    # "taking it cost a move": had White the same position without 48.gxh3 to play (47...Bg4 48.Kf2 Kf5 49.Ke3), he is on e3 in time and not lost
    x = at[93].copy()
    for san in "Bg4 Kf2 Kf5 Ke3".split():
        x.push_san(san)
    r = e.analyse(x, chess.engine.Limit(time=20))
    print("  47...Bg4 48.Kf2 Kf5 49.Ke3 (not in the film): depth %d %s" % (r["depth"], r["score"].white()))
    assert val(r) > -200
    # "any other move throws it away": 48...Kf5, 49...Ke4 and 50...d4 win, nothing else does
    for n in (95, 97, 99):
        rs = e.analyse(at[n], chess.engine.Limit(time=25), multipv=at[n].legal_moves.count())
        print("  before %d...%s: %s" % (n // 2 + 1, sans[n], ", ".join("%s %s" % (at[n].san(q["pv"][0]), q["score"].white()) for q in rs)), "depth", rs[0]["depth"])
        assert at[n].san(rs[0]["pv"][0]) == sans[n] and val(rs[0]) < -500 and min(val(q) for q in rs[1:]) > -100
    for n in (94, 106):
        r = e.analyse(at[n], chess.engine.Limit(time=20))
        print("  after %s: depth %d %s" % (sans[n - 1], r["depth"], r["score"].white()))
        assert val(r) < -500
    # the line: the bishop holds the a-pawn from a3, the d-pawn queens, and the queen is safe
    x = at[106].copy()
    for san, _ in P.LINE:
        x.push_san(san)
        r = e.analyse(x, chess.engine.Limit(time=4))
        assert val(r) < -900, san
    assert not any(m.to_square == chess.D1 for m in x.legal_moves)
    print("  after the line: depth %d %s" % (r["depth"], r["score"].white()))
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
    ph = [np.mean([low[int(1000 + 1000 * P.t_of(b + d / 4)) + k] for b in range(P.KB, P.END + 1, 2) for k in range(-5, 25)]) for d in range(8)]
    print("bass drum folded over two beats, in quarters of a beat (dB):", " ".join("%.1f" % v for v in ph))
    assert np.argmax(ph) == 0                           # the bass drum is on the even beats
    bad, last = 0, None
    print("  ply                         on screen       onset in the song           picture  sound   beats since the last")
    for m in sorted(P.game()[0], key=lambda m: m["land"]):
        b, t = m["land"], P.t_of(m["land"])
        name, o = ("bass drum", low) if b % 2 == 0 else ("snare", high)
        i = int(round(1000 * (1 + t)))
        w = o[i - 80:i + 81]
        pk = find_peaks(w, height=max(2.0, .35 * w.max()))[0]
        assert len(pk) and b % 2 == 0, m["san"]
        d = min((k - next((j for j in range(k) if w[k - j] < .5 * w[k]), 0) - 80 for k in map(int, pk)), key=abs)      # the start of the rise
        fr = int(np.ceil(t * P.FPS - .5))               # first frame that shows the piece on its square
        e, off = 1000 * (fr / P.FPS - t) - d, b != int(b)
        bad += abs(e) > 33.4 or abs(d) > 33.4 or off
        print("  %-26s  frame %4d  %6.3f s  %-9s beat %2d  %6.3f s   %+4.0f ms  %+4.0f ms   %s%s" % ("%d%s%s%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"], " (not played)" if m["var"] else ""),
              fr, fr / P.FPS, name, b, t + d / 1000, e, -d, "" if last is None else b - last, "  OFF" if abs(e) > 33.4 or off else ""))
        last = b
    assert not bad, bad
    for b in [P.SC, P.HOOK_OUT, P.END, P.SIGN_IN, P.RESIGN, P.TAG_OUT, *P.VAR, P.HUSHES[0][0], P.HUSHES[0][2]] + [q for c in P.CAPS for q in c[:2]] + [q for e in P.EVENTS if e[7][:3] == "cut" for q in (e[0], e[3])]:
        assert b == int(b), b
    print("  all landings within 1 frame of a measured onset; cuts and text changes on whole beats")


def captions():
    from draw import width
    for lines in [P.HOOK, P.WHY, P.TAG, [P.NAME_TAG], [P.SIGN], [q[1:] for q in P.BLOW], P.RESIGNED, P.HUSHES[0][6]] + [c[2] for c in P.CAPS]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045 and y <= 1600, (s, r, y)       # nothing below y = 1600: the buttons of the apps
    j = lambda q: " / ".join(v[0] for v in q)
    for s, a, z in [(j(P.HOOK), P.B0, P.HOOK_OUT), (P.WHY[0][0], P.SC, P.HOOK_OUT), (P.NAME_TAG[0], P.B0, P.TAG_OUT)] + [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [
            (j(P.HUSHES[0][6]), P.HUSHES[0][0], P.BF), (P.BLOW[0][1], P.BF, P.BF + P.BLOW_OUT), (j(P.TAG), *P.VAR), (j(P.RESIGNED), P.END, P.B1), (P.SIGN[0], P.SIGN_IN, P.B1)]:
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
    cv2.imwrite(str(P.BUILD / "stills/check_sheet.jpg"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))
    cells = [v[min(P.NF - 1, int(P.f_of(q["land"]) + 2))] for q in P.game()[0]] + [v[-1], v[0], v[1]] + [v[-1] * 0] * 5
    cv2.imwrite(str(P.BUILD / "stills/check_moves.jpg"), np.vstack([np.hstack(cells[k:k + 9]) for k in range(0, 27, 9)]))


if __name__ == "__main__":
    moves()
    beats()
    captions()
    if "final" in sys.argv:
        files()
