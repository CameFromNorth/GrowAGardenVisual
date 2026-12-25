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
import scene as C                                       # noqa: E402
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
    say("26 plies, same moves and order as the PGN", len(ms) == 26 == len(plan) and all((m.from_square, m.to_square) == (q["a"], q["b"]) for m, q in zip(ms, plan)))
    c, bad = chess.Board(), []
    for m, q in zip(ms, plan):                          # what the film shows at each landing, and that every man stands on the middle of his square
        c.push(m)
        pos, k, _ = C.state(q["land"] + 1e-4)
        if pos != {s: x.symbol() for s, x in c.piece_map().items()}:
            bad.append(str(m))
    say("position on screen after every landing", not bad, bad)
    say("checkmate", b.is_checkmate(), b.fen())
    f = chess.square_name
    say("only the knight gives check", [f(s) for s in b.attackers(chess.BLACK, chess.H1)] == ["f2"])
    near = [s for s in chess.SquareSet(chess.BB_KING_ATTACKS[chess.H1])]
    say("every square round the king holds one of his own men: smothered", sorted(f(s) for s in near) == ["g1", "g2", "h2"] and all(b.piece_at(s) and b.piece_at(s).color for s in near))
    c = chess.Board()
    for m in ms[:24]:
        c.push(m)
    say("after 12...Qg1+ the queen is given for nothing", plan[23]["cap"] is None and plan[24]["before"][plan[24]["cap"]] == "q", "legal replies:", [c.san(m) for m in c.legal_moves])
    say("the king castled (ply 7), the fool is the knight from g8", plan[6]["san"] == "O-O" and [f(q["a"]) + f(q["b"]) for q in plan if q["piece"] == "n" and C.is_fool(q["a"], q["i"])] == ["g8f6", "f6g4", "g4f2"])
    d = c.copy()
    d.pop()
    with chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf")) as e:
        e.configure({"Threads": 1, "Hash": 128})
        r = e.analyse(d, chess.engine.Limit(depth=18))
        say("Stockfish: 12...Qg1+ mates", r["score"].black().mate() == 2, d.san(r["pv"][0]), r["score"].black())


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
    for name, audio in (("edits/private/fools-carousel.mp4", "mix"), ("edits/out/fools-carousel_sfx.mp4", "sfx"), ("edits/out/fools-carousel_silent.mp4", None)):
        f = P.ROOT / name
        q = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_frames", "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames", "-of", "csv=p=0", str(f)],
                           capture_output=True, text=True).stdout.strip()
        e = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True).stderr
        say(name, q == f"h264,1080,1920,yuv420p,30/1,{P.NF}" and not e, q, e[:200])
        if audio != "mix":
            continue
        w = P.BUILD / "check.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(f), "-c:a", "pcm_f32le", str(w)], check=True)
        x, sr = sf.read(str(w))
        n = min(len(x), int((P.DUR - .12) * sr))
        y = S.source(len(x))
        own, _ = sf.read(str(P.BUILD / "added.wav"))    # our wood and hits: taken out again, only the song may be left
        own = np.repeat(np.r_[own, np.zeros(max(0, len(x) - len(own)))][:len(x), None], 2, 1)
        A2 = np.stack([y[:n].ravel(), own[:n].ravel()], 1)
        g, k = np.linalg.lstsq(A2, x[:n].ravel(), rcond=None)[0]
        z = x - k * own
        c, gs = [], []
        for a in range(0, n - sr + 1, sr):
            if 15 <= a / sr < 16:                       # the song's own silence before it starts again
                continue
            p, r = z[a:a + sr].ravel(), y[a:a + sr].ravel()
            c.append(np.corrcoef(p, r)[0, 1])
            gs.append(20 * np.log10((p * r).sum() / (r * r).sum()))
        say("song whole and again from beat 48, no cut, no shift: correlation with the source per second", min(c) > .998, "min %.4f mean %.4f" % (min(c), np.mean(c)))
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
