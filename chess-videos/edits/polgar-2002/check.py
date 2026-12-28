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

# the game as given by https://lichess.org/api/study/NjLr1hFX.pgn (the study goes on after 42...Kc8 with a line of its author)
LICHESS = ("e4 e5 Nf3 Nc6 Bb5 Nf6 O-O Nxe4 d4 Nd6 Bxc6 dxc6 dxe5 Nf5 Qxd8+ Kxd8 Nc3 h6 Rd1+ Ke8 h3 Be7 Ne2 Nh4 Nxh4 Bxh4 Be3 Bf5 Nd4 Bh7 g4 Be7 Kg2 h5 "
           "Nf5 Bf8 Kf3 Bg6 Rd2 hxg4+ hxg4 Rh3+ Kg2 Rh7 Kg3 f6 Bf4 Bxf5 gxf5 fxe5 Re1 Bd6 Bxe5 Kd7 c4 c5 Bxd6 cxd6 Re6 Rah8 Rexd6+ Kc8 R2d5 Rh3+ Kg2 Rh2+ Kf3 "
           "R2h3+ Ke4 b6 Rc6+ Kb8 Rd7 Rh2 Ke3 Rf8 Rcc7 Rxf5 Rb7+ Kc8 Rdc7+ Kd8 Rxg7 Kc8")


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
    assert n == 84 and sorted(P.LAND) == list(range(59, 85)) and bd.fen() == final.fen()
    assert " ".join(sans) == LICHESS and g.headers["Result"] == "1-0"
    v = at[P.LINE_AT].copy()                            # the line that was not played
    for san, land in P.LINE:
        v.push_san(san)
        assert b.state(P.t_of(land) + .001)[0] == show(v) and P.VAR[0] < land < P.VAR[1]
    assert v.is_checkmate() and b.state(P.t_of(P.VAR[1]) + .001)[0] == show(at[P.LINE_AT])
    print("moves: 30.Re6 to 42...Kc8, %d plies, legal, position = PGN after every one, PGN = lichess study; the line 42...a5 ends in mate, tagged from beat %d to %d" % (len(P.LAND), *P.VAR))
    gaps = np.diff(sorted(b.t))
    print("seconds between landings: min %.2f, median %.2f, max %.2f" % (gaps.min(), np.median(gaps), gaps.max()))
    assert gaps.min() >= .5
    # "the queens were off by move 8"
    assert sans[14] == "Qxd8+" and sans[15] == "Kxd8" and not at[16].queens and all(at[n].queens for n in range(1, 16))
    # "he gave check after check": three checks in his next three moves
    assert [n for n in range(62, 72, 2) if at[n].is_check()] == [64, 66, 68]
    # "her king just walked forward": g3 g2 f3 e4
    assert [sans[n - 1] for n in (65, 67, 69)] == ["Kg2", "Kf3", "Ke4"]
    kings = lambda n: sorted(chess.square_name(m.to_square) for m in (lambda x: (setattr(x, "turn", chess.BLACK), x)[1])(at[n].copy()).legal_moves if m.from_square == at[n].king(chess.BLACK))
    assert all(kings(n) == ["a8"] for n in range(73, 77)), [kings(n) for n in range(73, 77)]      # "one square left"
    assert at[73].piece_at(chess.D7).symbol() == "R" and {chess.square_name(q) for q in at[77].pieces(chess.ROOK, chess.WHITE)} == {"c7", "d7"}
    for n in range(77, 85):                             # both rooks on the 7th to the end; the king never has a square on it
        assert all(chess.square_rank(q) == 6 for q in at[n].pieces(chess.ROOK, chess.WHITE)) and all(q[1] == "8" for q in kings(n)), (n, kings(n))
    # "if he saves his pawn": Rb7 attacks a7 after 42.Rxg7, 42...a5 moves it out of the attack
    assert at[83].is_attacked_by(chess.WHITE, chess.A7) and not chess.Board(at[83].fen()).is_check()
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=256))
    x = at[83].copy()
    x.push_san("a5")
    r = e.analyse(x, chess.engine.Limit(depth=24, time=45))
    print("  after 42...a5 (not played): %s   %s" % (r["score"].white(), x.variation_san(r["pv"][:7])))
    assert r["score"].white().is_mate() and r["score"].white().mate() > 0
    for n, name in ((58, "29...cxd6 (first frame)"), (73, "37.Rd7"), (77, "39.Rcc7"), (83, "42.Rxg7"), (84, "42...Kc8 (end)")):
        r = e.analyse(at[n], chess.engine.Limit(depth=22, time=45))
        v = r["score"].white().score(mate_score=9999)
        print("  Stockfish 17 after %-24s depth %d: %+.2f   %s" % (name, r["depth"], v / 100, at[n].variation_san(r["pv"][:6])))
        assert v > (150 if n == 58 else 300)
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
    ph = [np.mean([low[int(1000 + 1000 * P.t_of(b + d / 4)) + k] for b in range(P.B0, P.RESIGN + 1, 2) for k in range(-5, 25)]) for d in range(8)]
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
    for b in [P.C1, P.C2, P.C3, P.SC, P.RESIGN, P.E2, P.HUSH[0], P.HUSH2, *P.VAR] + [q for c in P.CAPS for q in c[:2]] + [q for e in P.EVENTS if e[7][:3] == "cut" for q in (round(e[0], 0), )]:
        assert b == int(b), b
    print("  all landings within 1 frame of a measured onset; cuts and text changes on whole beats")


def captions():
    from draw import width
    for lines in [P.HOOK, P.KINGS, [P.WHERE], [P.SCORE], P.LEFT, P.TAG, [q[1:] for q in P.BLOW], P.RESIGNED, P.END1, P.END2, [P.SMALL]] + [c[2] for c in P.CAPS]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045, (s, r)
    j = lambda q: " / ".join(v[0] for v in q)
    for s, a, z in [(j(P.HOOK), P.B0, P.C1), (j(P.KINGS + [P.WHERE]), P.C1, P.C2), (P.SCORE[0], P.SC, P.C2)] + [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [
            (j(P.LEFT), P.HUSH[0], P.KB), (j(P.TAG), *P.VAR)] + [(q[1], q[0], q[0] + P.BLOW_OUT) for q in P.BLOW] + [(j(P.RESIGNED), P.RESIGN, P.C3), (j(P.END1), P.C3, P.B1), (j(P.END2 + [P.SMALL, P.SIGN]), P.E2, P.B1)]:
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
    for t0 in (0, 4, 9, 14, 19, 24, 29, 33, 37):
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
    cells = [v[min(P.NF - 1, int(P.f_of(q["land"]) + 2))] for q in P.game()[0]] + [v[-1], v[0], v[1]] + [v[-1] * 0] * 9
    cv2.imwrite(str(P.BUILD / "stills/check_moves.jpg"), np.vstack([np.hstack(cells[k:k + 9]) for k in range(0, 36, 9)]))


if __name__ == "__main__":
    moves()
    beats()
    captions()
    if "final" in sys.argv:
        files()
