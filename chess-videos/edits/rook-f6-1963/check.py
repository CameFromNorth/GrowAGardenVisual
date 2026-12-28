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

# the score as printed by the pages found by the web search (lichess, chess.com, chessgames, seen as search summaries only): from 18.Bxd4 to the end
WEB = "Bxd4 exd4 Rf6 Kg8 e5 h6 Ne2"


def moves():
    P36, P37, P41 = 36, 37, 41
    g = chess.pgn.read_game(open(P.PGN))
    b = BD.Board.__new__(BD.Board)
    b.moves, b.base, final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    show = lambda x: {s: p.symbol() for s, p in x.piece_map().items()}
    at, sans = [g.board()], []
    for mv in g.mainline_moves():
        assert mv in at[-1].legal_moves
        sans.append(at[-1].san(mv))
        at.append(at[-1].copy())
        at[-1].push(mv)
    assert len(sans) == 41 and " ".join(sans[34:]) == WEB and g.headers["Result"] == "1-0"
    # what the renderer puts on the squares: every piece of the story starts from a position of the game and goes on by legal moves
    for n, (cut, start, line, var) in enumerate(P.SEGS):
        x = at[start].copy()
        assert b.state(max(0, P.t_of(cut)) + .0001)[0] == show(x)
        for san, land in line:
            x.push_san(san)
            pos, k, _ = b.state(P.t_of(land) + .001)
            assert pos == show(x) and k is None, (n, san)
        assert var or [q[0] for q in line] == sans[start:start + len(line)]
    real = [(m["ply"], m["san"]) for m in b.moves if not m["var"]]
    assert [q for q in real if q[0] != 37] == [(38, "Kg8"), (39, "e5"), (40, "h6"), (41, "Ne2")] and real[0] == (37, "Rf6") and final.fen() == at[41].fen()
    print("moves: 19.Rf6 (shown twice) to 21.Ne2, legal, position on screen = PGN; the three lines not played are legal and stand under their label")
    gaps = np.diff(sorted(b.t))
    print("seconds between landings: min %.2f, median %.2f, max %.2f" % (gaps.min(), np.median(gaps), gaps.max()))
    assert gaps.min() >= .6
    x = at[P37]
    # "he put his rook where it could be taken": the bishop can take it
    assert [x.san(m) for m in x.legal_moves if m.to_square == chess.F6] == ["Bxf6"]
    # "now that pawn can't move"
    assert not [m for m in x.legal_moves if m.from_square == chess.F7] and [m for m in at[P36 - 1].legal_moves if m.from_square == chess.F7]
    # "a line to h7": after 19.e5 the bishop on d3 looks at h7 and 20.Qxh7 would be mate; 19...f5 closes it
    y = at[P36].copy()
    y.push_san("e5")
    assert chess.D3 in y.attackers(chess.WHITE, chess.H7)
    z = y.copy()
    z.push(chess.Move.null())
    z.push_san("Qxh7#")
    y.push_san("f5")
    assert chess.D3 not in y.attackers(chess.WHITE, chess.H7)
    # "no check. no capture."
    assert not at[P41].is_check() and not at[P41 - 1].is_capture(g.end().move) and not at[P41].is_checkmate()
    # "20 years old": born 9 March 1943, game 30 December 1963 (the whole tournament, 15 December to 2 January, gives the same)
    age = lambda y_, m, d: y_ - 1943 - ((m, d) < (3, 9))
    assert age(1963, 12, 30) == age(1963, 12, 15) == age(1964, 1, 2) == 20
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=2, Hash=256))

    def look(p, name, d=22, n=1):
        r = e.analyse(p, chess.engine.Limit(depth=d, time=60), multipv=n)
        for q in r:
            print("  Stockfish 17, %-26s depth %d: %-7s %s" % (name, q["depth"], q["score"].white(), p.variation_san(q["pv"][:7])))
        return [q["score"].white().score(mate_score=100000) for q in r]
    v = look(at[P36], "before 19.Rf6", 24, 3)
    assert v[0] > 400 and v[1] < 60                     # "!!": the only winning move
    assert abs(look(y, "19.e5 f5 (not played)", 24)[0]) < 50       # "the game is level"
    x = at[P37].copy()
    x.push_san("Bxf6")
    x.push_san("e5")
    for m in list(x.legal_moves):                       # "nothing stops the mate any more": every answer
        z = x.copy()
        z.push(m)
        r = e.analyse(z, chess.engine.Limit(depth=12))["score"].white()
        assert r.is_mate() and 0 < r.mate() <= 3, (m, r)
    print("  19...Bxf6 20.e5 (not played): all %d answers of Black end in mate, in 3 at the latest" % x.legal_moves.count())
    assert look(at[P41], "21.Ne2 (final position)", 22, 3)[0] > 400
    for m in at[P41].legal_moves:                       # "save the knight, lose the king"; "leave it there, and white wins it"
        if m.from_square != chess.D6:
            continue
        z = at[P41].copy()
        s = z.san(m)
        z.push(m)
        r = e.analyse(z, chess.engine.Limit(depth=22, time=60))
        saved = not z.is_attacked_by(chess.WHITE, m.to_square)
        print("  21...%-4s %-7s %s %s" % (s, r["score"].white(), z.variation_san(r["pv"][:3]), "" if saved else "(can be taken there)"))
        assert not saved or r["score"].white().is_mate()
    z = at[P41].copy()
    z.push_san("Nb5")
    z.push_san("Qf5")
    assert all((q := z.copy()).push(m) or "Qh7#" in [q.san(w) for w in q.legal_moves] for m in z.legal_moves)
    print("  21...Nb5 22.Qf5 (not played): Qh7 is mate after every answer")
    assert {chess.F6, chess.E5} <= set(at[P41].attackers(chess.WHITE, chess.D6)) and not at[P41].attackers(chess.BLACK, chess.D6)
    e.quit()


def beats():
    """every landing (picture and sound) against the onset measured in the song next to it; no grid is assumed here"""
    import librosa
    from scipy.signal import butter, find_peaks, sosfilt
    sr = 48000
    y = librosa.load(str(P.SONG), sr=sr, mono=True, offset=P.SONG_IN - 1, duration=P.DUR + 2)[0]

    def rise(lo, hi):                                   # rise of the level in dB over 6 ms, one value a ms
        x = sosfilt(butter(2, [lo, hi], "bandpass", fs=sr, output="sos"), y) ** 2
        q = 10 * np.log10(np.convolve(x, np.ones(144) / 144, "full")[:len(x)][::48] + 1e-9)
        return np.maximum(0, q - np.concatenate([np.full(6, q[0]), q[:-6]]))
    high = rise(7000, 15000)                            # the stick of every drum, above the voice and the keyboards
    at = lambda b: high[int(round(1000 * (1 + P.t_of(b)))) - 25:][:51].max()
    n = np.arange(P.KB, P.FALL + 1)
    body = np.convolve(sosfilt(butter(4, [8000, 15000], "bandpass", fs=sr, output="sos"), y) ** 2, np.ones(3840) / 3840, "full")[3839:][::48]        # mean energy of the next 80 ms
    en = lambda b: 10 * np.log10(body[int(round(1000 * (1 + P.t_of(b)))) - 10] + 1e-12)
    print("energy of the 80 ms after the stroke, dB, mean: snare beats %.1f, bass drum beats %.1f, half beats %.1f" % (
        np.mean([en(b) for b in n if b % 2 == 0]), np.mean([en(b) for b in n if b % 2]), np.mean([en(b + .5) for b in n[:-1]])))
    print("drum strokes above 7 kHz (dB in 6 ms), mean: snare beats %.0f, bass drum beats %.0f, half beats %.0f, quarters %.0f" % (
        np.mean([at(b) for b in n if b % 2 == 0]), np.mean([at(b) for b in n if b % 2]), np.mean([at(b + .5) for b in n[:-1]]), np.mean([at(b + .25) for b in n[:-1]])))
    bad, last = 0, None
    print("  what                       on screen          drum in the song               picture  sound   beats since the last")
    ev = [(m["land"], "%d%s%s%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"], " (not played)" if m["var"] else "")) for m in P.game()[0]]
    for b, name in ev + [(P.END, "card: black resigned."), (P.FALL, "his king falls")]:
        t = P.t_of(b)
        i = int(round(1000 * (1 + t)))
        w = high[i - 60:i + 61]
        pk = find_peaks(w, height=max(3.0, .6 * w.max()))[0]
        assert len(pk) and b == int(b), name
        d = min((k - next((j for j in range(k) if w[k - j] < .3 * w[k]), 0) - 60 for k in map(int, pk)), key=abs)      # the start of the stroke
        fr = int(np.ceil(t * P.FPS - .5))               # first frame that shows the piece on its square
        e = 1000 * (fr / P.FPS - t) - d
        off = en(b) < max(en(b - .5), en(b + .5))       # on a half beat there is only the hi-hat: less energy than next to it
        bad += abs(e) > 33.4 or abs(d) > 33.4 or off
        print("  %-26s  frame %4d  %6.3f s  %-9s beat %2d  %6.3f s   %+4.0f ms  %+4.0f ms   %s%s" % (
              name, fr, fr / P.FPS, "snare" if b % 2 == 0 else "downbeat" if b % 4 == 3 else "bass drum", b, t + d / 1000, e, -d, "" if last is None else b - last, "  OFF" if abs(e) > 33.4 or off else ""))
        last = b
    assert not bad, bad
    for b in [P.SC, P.HOOK_OUT, P.END, P.SIGN_IN, P.TAG_OUT, P.HUSHES[0][0], P.HUSHES[0][2]] + [q for c in P.CAPS for q in c[:2]] + [q[0] for q in P.BLOW] + [s[0] for s in P.SEGS] + [
            q for e in P.EVENTS if e[7][:3] == "cut" for q in (e[0], e[3])]:
        assert b == int(b), b
    news = sorted({q for q in [m["land"] for m in P.game()[0]] + [c[0] for c in P.CAPS] + [q[0] for q in P.BLOW] + [P.SC, 26, 52, 53, P.END, P.SIGN_IN, P.FALL]})
    gap = np.diff([P.t_of(q) for q in news])
    print("  all landings within 1 frame of a measured drum; cuts and text changes on whole beats; something new every %.2f s at the latest" % gap.max())
    # the end: the band stops on beat 71, rings out, and the film is over before the keyboard comes in
    lv = lambda a, z: 10 * np.log10(np.mean(y[int((1 + a) * sr):int((1 + z) * sr)] ** 2))
    print("  end of the song stretch, dB rms: last bar %.1f, first half second after the stop %.1f, last 0.2 s of the film %.1f, 0.2-0.5 s after the film %.1f" % (
        lv(P.t_of(67), P.t_of(71)), lv(P.t_of(71) + .05, P.t_of(71) + .5), lv(P.DUR - .2, P.DUR), lv(P.DUR + .2, P.DUR + .5)))


def captions():
    from draw import width
    for lines in [P.HOOK, P.WHY, [P.NAME_TAG], [P.SIGN], [q[1:6] for q in P.BLOW], P.RESIGNED, P.HUSHES[0][5], *P.TAGS.values()] + [c[2] for c in P.CAPS]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045 and y <= 1600 and y - .73 * size >= 120, (s, r, y)       # y = 120 .. 1600; letters are .73 em high
    j = lambda q: " / ".join(v[0] for v in q)
    rows = [(j(P.HOOK), P.B0, P.HOOK_OUT), (P.WHY[0][0], P.SC, P.HOOK_OUT), (P.NAME_TAG[0], P.B0, P.TAG_OUT)] + [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [
            (j(P.HUSHES[0][5]), P.HUSHES[0][0], P.BLOW[2][0])] + [(q[1], q[0], q[0] + q[6]) for q in P.BLOW] + [
            (j(P.TAGS[s[0]]), s[0], n[0]) for s, n in zip(P.SEGS, P.SEGS[1:]) if s[3]] + [(j(P.RESIGNED), P.END, P.B1), (P.SIGN[0], P.SIGN_IN, P.B1)]
    for s, a, z in sorted(rows, key=lambda q: q[1]):
        print("  %5.2f - %5.2f s  %s" % (max(0, P.t_of(a)), min(P.DUR, P.t_of(z)), s))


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
    for t0 in (0, 4, 8, 12, 16, 20, 24, 26.9):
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
    cells = [v[min(P.NF - 1, int(P.f_of(q["land"]) + 2))] for q in P.game()[0]] + [v[int(P.f_of(P.END) + 3)], v[int(P.f_of(P.FALL) + 3)], v[-1], v[0], v[1], v[2]] + [v[-1] * 0] * 3
    cv2.imwrite(str(P.BUILD / "stills/check_moves.jpg"), np.vstack([np.hstack(cells[k:k + 9]) for k in range(0, 27, 9)]))


if __name__ == "__main__":
    moves()
    beats()
    captions()
    if "final" in sys.argv:
        files()
