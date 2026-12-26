"""Moves, claims (Stockfish), beats, captions.   check.py final: the finished files too, and two contact sheets"""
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

# the last nine moves as given in the task (typed in from memory by its author, "24...g5" there was wrong), and the same moves quoted in the web summaries: compared with the PGN
MEMORY = ["b3", "Qf4", "Nc7", "f6", "g6", "Qh4", "Ne8", "Qh6", "b2", "Rf4", "b1=Q+", "Nf1", "Qe1"]


def moves():
    g = chess.pgn.read_game(open(P.PGN))
    b = BD.Board.__new__(BD.Board)
    b.moves, final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    assert b.t == sorted(b.t)
    bd, sans, at = g.board(), [], {0: g.board()}
    show = lambda x: {s: p.symbol() for s, p in x.piece_map().items()}
    for n, mv in enumerate(g.mainline_moves(), 1):
        assert mv in bd.legal_moves
        if n == min(P.LAND):                            # the first frame shows the position before the first ply
            assert b.state(0)[0] == show(bd)
        sans.append(bd.san(mv))
        bd.push(mv)
        at[n] = bd.copy()
        if n in P.LAND:
            assert b.state(P.t_of(P.LAND[n]) + .001)[0] == show(bd), sans[-1]
    assert sorted(P.LAND) == list(range(40, 57)) and n == 56 and sans[-13:] == MEMORY and g.headers["Result"] == "0-1"
    assert g.headers["Date"] == "2013.11.21" and "Chennai" in g.headers["Site"] and g.headers["Round"] == "9" and g.headers["Black"].startswith("Carlsen")
    v = at[54].copy()                                   # the line that was not played
    for san, land in P.LINE:
        v.push_san(san)
        assert b.state(P.t_of(land) + .001)[0] == show(v) and P.VAR[0] < land < P.VAR[1]
    assert b.state(P.t_of(P.VAR[1]) + .001)[0] == show(at[54]) and b.state(P.DUR)[0] == show(at[56])
    print("moves: 20...axb4 to 28...Qe1, all 17 plies shown, legal, position = PGN after every one; %d of %d landings not played, tagged %.2f s long"
          % (len(P.LINE), len(b.moves), P.t_of(P.VAR[1]) - P.t_of(P.VAR[0])))
    gaps = np.diff(sorted(b.t))
    print("seconds between landings: min %.2f, median %.2f, max %.2f" % (gaps.min(), np.median(gaps), gaps.max()))
    assert gaps.min() >= .6
    # "magnus carlsen, 22": born 30 November 1990, played 21 November 2013
    assert (2013 - 1990) - ((11, 21) < (11, 30)) == 22
    # "three more steps", "two steps left", "one step left": the same pawn on b4, b3, b2, b1; it is the pawn that took on b4
    g_moves = list(g.mainline_moves())
    walk = [chess.square_name(m.to_square) for i, m in enumerate(g_moves, 1) if i >= 40 and at[i].turn and at[i - 1].piece_type_at(m.from_square) == chess.PAWN and chess.square_file(m.to_square) == 1]
    assert walk == ["b4", "b3", "b2", "b1"] == [q for q, _ in P.STEPS] and [P.LAND[n] for n in (40, 44, 52, 54)] == [s for _, s in P.STEPS]
    assert g_moves[53].promotion == chess.QUEEN and at[54].is_check()

    def free(x, *sans):                                 # White plays these moves, Black passes: is it mate?
        x = x.copy()
        for i, s in enumerate(sans):
            if i or not x.turn:
                x.push(chess.Move.null())
            x.push_san(s)
        return x.is_checkmate()
    # "black's king is boxed in": from g8 it can only go to h8, from h8 only back, from 24...g6 to the end
    for n in (48, 49, 50, 51, 52, 53, 54, 55, 56):
        x = at[n].copy()
        x.turn = chess.BLACK
        ks = [m for m in x.pseudo_legal_moves if m.from_square == x.king(chess.BLACK) and not x.is_into_check(m)]
        assert [chess.square_name(m.to_square) for m in ks] == ["h8"], (n, ks)
        x.push(ks[0])
        x.turn = chess.BLACK
        assert {chess.square_name(m.to_square) for m in x.pseudo_legal_moves if m.from_square == x.king(chess.BLACK) and not x.is_into_check(m)} <= {"g8"}
    # "one knight guards g7": the only black piece but the king that covers g7; without it 26.Qh6 threatens Qg7 mate
    x = at[51].copy()
    assert [chess.square_name(s) for s in x.attackers(chess.BLACK, chess.G7) if s != x.king(chess.BLACK)] == ["e8"] and not free(at[51], "Qg7")
    x.remove_piece_at(chess.E8)
    assert free(x, "Qg7")
    # "white: two moves from mate.": after 27.Rf4 Rh4 and Qxh7, not one     "black needs one."
    x = at[53].copy()
    x.push(chess.Move.null())
    assert not any(free(at[53], x.san(m)) for m in x.legal_moves) and free(at[53], "Rh4", "Qxh7#") and at[53].is_legal(chess.Move.from_uci("b2b1q"))
    # "the knight left g3. the line to h4 is open.": e1, f2, g3, h4; after 28.Bf1 the knight would stand on it
    y = at[54].copy()
    y.push_san("Bf1")
    y.push_san("Qe1")
    assert g_moves[54].from_square == chess.G3 and chess.H4 in at[56].attacks(chess.E1) and chess.H4 not in y.attacks(chess.E1) and y.piece_at(chess.G3).symbol() == "N"
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=256))

    def ev(x, name, depth=22, k=1):
        r = e.analyse(x, chess.engine.Limit(depth=depth, time=40), multipv=k)
        for q in r:
            print("  Stockfish 17 %-26s depth %d: %6s   %s" % (name, q["depth"], q["score"].white(), x.variation_san(q["pv"][:9])))
        return {x.san(q["pv"][0]): q["score"].white().score(mate_score=9999) for q in r}
    s = ev(at[54], "after 27...b1=Q+", 24, 4)           # "only 28.Bf1 holds", "28.Nf1??": the four legal moves
    assert set(s) == {"Bf1", "Nf1", "Kf2", "Rf1"} and abs(s["Bf1"]) < 60 and max(v for m, v in s.items() if m != "Bf1") < -150
    v = at[54].copy()
    v.push_san("Bf1")
    v.push_san("Qd1")
    v.push_san("Rh4")
    s = ev(v, "after 28.Bf1 Qd1 29.Rh4", 20, 3)         # "black must give the queen back": everything but 29...Qh5 is mated, there the knight takes the queen
    assert abs(s.pop("Qh5")) < 60 and min(s.values()) > 9900
    v.push_san("Qh5")
    s = ev(v, "after 29...Qh5", 24)                     # "about equal"
    assert abs(list(s.values())[0]) < 60 and v.is_capture(v.parse_san("Nxh5"))
    s = ev(at[56], "after 28...Qe1 (end)", 24, 3)       # "white's mate is gone": no mate for White, 29.Rh4 loses the rook
    assert max(s.values()) < -200
    x = at[56].copy()
    x.push_san("Rh4")
    assert x.is_capture(x.parse_san("Qxh4"))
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
    bands = [("bass", rise(35, 140)), ("low mid", rise(140, 600)), ("mid", rise(600, 1800)), ("snare/hat", rise(1800, 9000))]
    # folded over one step (two beats): the loud strokes of snare and hat are on the steps, not on the beat between two steps
    win = lambda o, b, d: np.max([o[int(1000 + 1000 * P.t_of(b + d)) + k] for k in range(-25, 25)])
    for name, o in bands:
        print("  %-9s mean rise at 0, 1/2, 1, 3/2 beats after a step (dB):" % name, " ".join("%.1f" % np.mean([win(o, b, d / 4) for b in range(0, P.LAST + 1)]) for d in range(4)))
    h = bands[3][1]
    on, half = np.mean([win(h, b, 0) for b in range(0, P.LAST + 1)]), np.mean([win(h, b, .5) for b in range(0, P.LAST)])
    assert on > half + 3, (on, half)                    # the loud strokes are on our steps, the light ones between them
    bad, last = 0, None
    print("  ply                         on screen       onset in the song (band, rise)              picture  sound   single beats since the last")
    for m in sorted(P.game()[0], key=lambda m: m["land"]) + [dict(ply=0, san="white resigned.", var=False, land=P.END), dict(ply=0, san="his king falls", var=False, land=P.RESIGN)]:
        b, t = m["land"], P.t_of(m["land"])
        i, c = int(round(1000 * (1 + t))), []
        for name, o in bands:
            w = o[i - 80:i + 81]
            for k in map(int, find_peaks(w, height=max(3.5, .5 * w.max()))[0]):
                s = next((j for j in range(k) if w[k - j] < .5 * w[k]), 0)      # the start of the rise
                c.append((w[k], k - s - 80, name))
        near = [q for q in c if abs(q[1]) <= 33.4]
        assert near, (m["san"], c)
        r, d, name = max(near)                          # the strongest stroke within a frame
        top = max(c)[0]
        fr = int(np.ceil(t * P.FPS - .5))               # first frame that shows the piece on its square
        e, off = 1000 * (fr / P.FPS - t) - d, b != int(b)
        bad += abs(e) > 33.4 or off
        print("  %-26s  frame %4d  %6.3f s  step %2d  %6.3f s  %-9s %4.1f dB   %+4.0f ms  %+4.0f ms   %s%s" % ("%d%s%s%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"], " (not played)" if m["var"] else "") if m["ply"] else m["san"],
              fr, fr / P.FPS, b, t + d / 1000, name, r, e, -d, "" if last is None else 2 * (b - last), "  OFF" if abs(e) > 33.4 or off else ""))
        last = b
    assert not bad, bad
    for b in [P.SC, P.HOOK_OUT, P.END, P.SIGN_IN, P.TAG_OUT, *P.VAR] + [h[k] for h in P.HUSHES for k in (0, 2)] + [q[0] + P.BLOW_OUT for q in P.BLOW] + [q for c in P.CAPS for q in c[:2]] + [q for e in P.EVENTS if e[7][:3] == "cut" for q in (e[0], e[3])]:
        assert 2 * b == int(2 * b), b
    print("  all landings within 1 frame of a measured onset; cuts and text changes on single beats of the song")


def captions():
    from draw import width
    for lines in [P.HOOK, P.WHY, P.TAG, [P.NAME_TAG], [P.SIGN], [q[1:] for q in P.BLOW], P.RESIGNED] + [h[6] for h in P.HUSHES] + [c[2] for c in P.CAPS]:
        for s, x, y, size, _ in lines:
            r = x + width(s, size)
            assert x >= 40 and r <= 1045 and y <= 1600, (s, r, y)       # nothing below y = 1600: the buttons of the apps
    j = lambda q: " / ".join(v[0] for v in q)
    for s, a, z in [(j(P.HOOK), P.B0, P.HOOK_OUT), (P.WHY[0][0], P.SC, P.HOOK_OUT), (P.NAME_TAG[0], P.B0, P.TAG_OUT)] + [(j(c[2]), c[0], c[1]) for c in P.CAPS] + [
            (j(h[6]), h[0], h[1]) for h in P.HUSHES] + [(q[1], q[0], q[0] + P.BLOW_OUT) for q in P.BLOW] + [(j(P.TAG), *P.VAR), (j(P.RESIGNED), P.END, P.B1), (P.SIGN[0], P.SIGN_IN, P.B1)]:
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
    cv2.imwrite(str(P.BUILD / "check_sheet.jpg"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))
    cells = [v[min(P.NF - 1, int(P.f_of(q["land"]) + 2))] for q in P.game()[0]] + [v[-1], v[0], v[1]] 
    cv2.imwrite(str(P.BUILD / "check_moves.jpg"), np.vstack([np.hstack((cells + [v[-1] * 0] * 9)[k:k + 9]) for k in range(0, len(cells), 9)]))


if __name__ == "__main__":
    moves()
    beats()
    captions()
    if "final" in sys.argv:
        files()
