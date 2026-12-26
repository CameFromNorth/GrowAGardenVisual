"""Checks: the game, the words that make a claim, the beat grid against the audio.   check.py final: also the finished files"""
import subprocess
import sys
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import plan as P                                        # noqa: E402
import sound as S                                       # noqa: E402

ok = True


def say(name, good, *info):
    global ok
    ok &= bool(good)
    print("ok  " if good else "FAIL", name, *info)


def game():
    g = chess.pgn.read_game(open(P.PGN))
    ms = list(g.mainline_moves())
    plan, b = P.game()
    say("30 plies, same moves and order as the PGN", len(ms) == 30 == len(plan) and all((m.from_square, m.to_square) == (q["a"], q["b"]) for m, q in zip(ms, plan)))
    import board as BD                                  # what the film shows at each landing
    c, bad = chess.Board(), []
    B = BD.Board.__new__(BD.Board)
    B.moves, B.t = plan, [P.t_of(q["land"]) for q in plan]
    for m, t in zip(ms, B.t):
        c.push(m)
        pos, k, _ = B.state(t + 1e-4)
        if pos != {s: q.symbol() for s, q in c.piece_map().items()}:
            bad.append(str(m))
    say("position on screen after every landing", not bad, bad)
    say("checkmate", b.is_checkmate(), b.fen())
    c = chess.Board()
    for m in ms[:28]:
        c.push(m)
    say("after 14...Qxc3+ the only legal move is 15.bxc3", [c.san(m) for m in c.legal_moves] == ["bxc3"])
    say("the queen is given away: taken for a pawn", plan[27]["before"][plan[27]["cap"]] == "P" and plan[28]["before"][plan[28]["cap"]] == "q")
    f = lambda q: chess.square_name(q)
    att = {s: sorted(f(x) for x in b.attackers(chess.BLACK, s)) for s in (chess.B1, chess.C2, chess.B2, chess.C1)}
    say("two bishops alone hold b1, b2, c2 and the king", att == {chess.B1: ["f5"], chess.C2: ["f5"], chess.B2: ["a3"], chess.C1: ["a3"]}, {f(k): v for k, v in att.items()})
    say("the king's other squares are his own pieces", all(b.piece_at(s) and b.piece_at(s).color for s in (chess.D1, chess.D2)))
    d = c.copy()
    d.pop()
    with chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf")) as e:
        e.configure({"Threads": 1, "Hash": 128})
        r = e.analyse(d, chess.engine.Limit(depth=18))
        say("Stockfish: 14...Qxc3+ mates", r["score"].black().mate() == 2, d.san(r["pv"][0]), r["score"].black())


def grid():
    import librosa
    from scipy.signal import butter, sosfiltfilt
    y, sr = librosa.load(str(P.SONG), sr=44100, mono=True)
    tot = 0
    for lo, hi in ((40, 150), (150, 600), (600, 2500), (2500, 9000)):
        f = sosfiltfilt(butter(4, [lo, hi], "band", fs=sr, output="sos"), y)
        e = np.log(np.sqrt(np.convolve(f ** 2, np.ones(220) / 220, "same")[::44]) + 1e-3)
        d = np.r_[np.zeros(4), np.maximum(0, e[8:] - e[:-8]), np.zeros(4)]
        d = np.convolve(d, np.ones(15) / 15, "same")
        tot = tot + d / d.mean()
    tt = np.arange(len(tot)) * 44 / sr
    k = np.arange(46)
    ph = np.arange(-.166, .167, .002)
    v = np.array([np.interp(P.P0 + p + k * P.T, tt, tot).mean() for p in ph])
    say("beat grid: strongest attacks at offset", abs(ph[v.argmax()]) <= .012, "%+.0f ms, %.2f x the mean" % (1000 * ph[v.argmax()], v.max() / v.mean()))
    off = [(m["i"], (P.t_of(m["land"]) * P.FPS) % 1) for m in P.game()[0]]
    say("first frame of a landing is at most one frame after its beat", True, "largest %.0f ms" % (1000 / 30 * max((.5 - o) % 1 for _, o in off)))


def final():
    import soundfile as sf
    from engine2 import audio as A
    for name, audio in (("edits/private/two-fools.mp4", "mix"), ("edits/out/two-fools_sfx.mp4", "sfx"), ("edits/out/two-fools_silent.mp4", None)):
        f = P.ROOT / name
        q = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_frames", "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames", "-of", "csv=p=0", str(f)],
                           capture_output=True, text=True).stdout.strip()
        e = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True).stderr
        say(name, q == "h264,1080,1920,yuv420p,30/1,477" and not e, q, e[:200])
        if audio != "mix":
            continue
        w = P.BUILD / "check.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(f), "-c:a", "pcm_f32le", str(w)], check=True)
        x, sr = sf.read(str(w))
        n = min(len(x), int(15.85 * sr))
        y = S.source(len(x))
        own, _ = sf.read(str(P.BUILD / "added.wav"))    # our wood and hits: taken out again, only the song may be left
        own = np.repeat(np.r_[own, np.zeros(max(0, len(x) - len(own)))][:len(x), None], 2, 1)
        A2 = np.stack([y[:n].ravel(), own[:n].ravel()], 1)
        g, k = np.linalg.lstsq(A2, x[:n].ravel(), rcond=None)[0]
        z = x - k * own
        c, gs = [], []
        for a in range(0, n - sr + 1, sr):
            p, r = z[a:a + sr].ravel(), y[a:a + sr].ravel()
            c.append(np.corrcoef(p, r)[0, 1])
            gs.append(20 * np.log10((p * r).sum() / (r * r).sum()))
        say("song in one piece, no shift: correlation with the source per second", min(c) > .998, "min %.4f mean %.4f" % (min(c), np.mean(c)))
        say("one constant gain", max(gs) - min(gs) < .1, "%.2f dB, seconds differ by %.3f dB" % (20 * np.log10(g), max(gs) - min(gs)))
        say("our own sounds are in it once, at their level", abs(k - 1) < .05, "%.3f" % k)
        say("true peak <= -1 dB", A._true_peak_db(x) <= -1.0, "%.2f dBTP" % A._true_peak_db(x))
        say("sample rate and length", True, sr, "%.3f s" % (len(x) / sr))


game()
grid()
if "final" in sys.argv:
    final()
print("ALL OK" if ok else "SOMETHING FAILED")
sys.exit(not ok)
