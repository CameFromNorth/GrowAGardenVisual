"""check.py          rules and claims of the game (python-chess), landings against the bass of the song, reading times
check.py final    + the three finished files: size, frames, decoding, song offset and gain, loudness, peak"""
import re
import subprocess
import sys
from pathlib import Path

import chess
import chess.pgn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P                                        # noqa: E402

ok = True


def say(c, s):
    global ok
    ok &= bool(c)
    print("ok  " if c else "BAD ", s)


g = chess.pgn.read_game(open(P.PGN))
b, m = g.board(), list(g.mainline_moves())
say(len(m) == 99 and g.headers["Result"] == "1-0", f"PGN: {len(m)} plies, {g.headers['White']} - {g.headers['Black']}, {g.headers['Date']}, {g.headers['Site']}, {g.headers['Result']}")
threat = {}
for i, q in enumerate(m, 1):
    say(q in b.legal_moves, f"ply {i}") if q not in b.legal_moves else None
    b.push(q)
    if i in (96, 98):                                   # with Black to move again: mate in one?
        n = b.copy()
        n.push(chess.Move.null())
        threat[i] = [n.san(x) for x in n.legal_moves if n.gives_check(x) and (n.push(x), n.is_checkmate(), n.pop())[1]]
say(all(any(x.startswith("Qg2") for x in v) for v in threat.values()), f"'mate in one.' after 48...Qf2 and 49...Kh7: {threat}")
rep = [b.san(x) for x in b.legal_moves]
say(sorted(rep) == ["Kxh6", "gxh6"], f"after 50.Qh6+: legal replies {rep} ('two ways to take her.')")
for a, c in (("Kxh6", "Rh8"), ("gxh6", "Rxf7")):
    n = b.copy()
    n.push_san(a)
    n.push_san(c)
    k = n.king(chess.BLACK)
    free = [chess.square_name(s) for s in chess.SquareSet(chess.BB_KING_ATTACKS[k]) if not (n.piece_at(s) and n.piece_at(s).color == chess.BLACK)]
    say(n.is_checkmate(), f"50...{a} 51.{c} is mate; green squares {free}")
gm = P.game()
say(all(gm[i]["b"] == m[i - 1].to_square for i in P.LAND), "moves on the board = moves of the PGN, plies 90-99")
t = [P.t_of(v) for v in P.LAND.values()]
print("     seconds between moves:", np.round(np.diff(t), 2))
say(min(np.diff(t)) > .6, "no move faster than 0.6 s after the one before")

raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(P.SONG), "-t", str(P.DUR + 1), "-ac", "2", "-ar", "48000", "-f", "f32le", "-"], capture_output=True).stdout
y = np.frombuffer(raw, "<f4").reshape(-1, 2).astype(np.float64)
from scipy import signal                                # noqa: E402
lo = signal.sosfiltfilt(signal.butter(4, [30, 130], btype="band", fs=48000, output="sos"), y.mean(1))
e = np.sqrt(np.convolve(lo ** 2, np.ones(480) / 480, "same"))[::48]        # 1 ms
for bt in (1, 3, 4.5, 6, 7.5, 9, 11, 14, 15.5, 19, 27, 36.5, 38, 39.5, 44.5):
    k = int(P.t_of(bt) * 1000)
    seg = 20 * np.log10(e[max(0, k - 120):k + 160] + 1e-5)
    j = int(np.argmax(seg[60:] - seg[:-60])) + 30 - 120
    f = round(P.fr(bt)) / P.FPS
    print(f"     beat {bt:5}: {P.t_of(bt):6.3f} s, picture {f:6.3f} s, strongest rise of the bass {(k + j) / 1000:6.3f} s")

sung = " ".join(w for w, *_ in P.SUNG)
say(sung == "yeah they say magnus keep evolving how you steady with it", f"words before the drop: {sung}")
say(all(abs(P.wf(t) / P.FPS - t) <= 1 / 60 + 1e-6 for _, t, *_ in P.SUNG), "every word fully there within half a frame of the voice: " + ", ".join(f"{w} {t:.2f}/{P.wf(t) / P.FPS:.3f}" for w, t, *_ in P.SUNG))


def finished(name, start, private):
    fs = dict(song=P.ROOT / private / f"{name}.mp4", sfx=P.ROOT / f"edits/out/{name}_sfx.mp4", silent=P.ROOT / f"edits/out/{name}_silent.mp4")
    nf = P.NF - start
    for k, f in fs.items():
        q = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_packets,pix_fmt", "-of", "csv=p=0", str(f)], capture_output=True, text=True).stdout.split()
        er = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True).stderr
        say("h264,1080,1920,yuv420p,30/1,%d" % nf in q[0] and (len(q) == 1) == (k == "silent") and not er, f"{f.relative_to(P.ROOT)}: {q}, {nf / P.FPS:.2f} s, {f.stat().st_size / 1e6:.1f} MB, decode errors: {er.strip() or 0}")
    a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(fs["song"]), "-ac", "2", "-ar", "48000", "-f", "f32le", "-"], capture_output=True).stdout, "<f4").reshape(-1, 2).astype(np.float64)
    y0 = y[int(round(start / P.FPS * 48000)):]
    gs, off = [], []
    for s in range(0, int(nf / P.FPS) - 1, 3):
        u, v = y0[s * 48000:(s + 2) * 48000, 0], a[s * 48000:(s + 2) * 48000, 0]
        n = 1 << 18
        c = np.fft.irfft(np.fft.rfft(v, n) * np.conj(np.fft.rfft(u, n)), n)
        d = int(np.argmax(c))
        d = d - n if d > n // 2 else d
        off.append(d)
        w = np.roll(u, d)
        gs.append(20 * np.log10((w @ v) / (w @ w)))
    say(max(map(abs, off)) <= 2 and np.ptp(gs) < .15, f"song from second {start / P.FPS:.3f}: offset {off} samples, gain {np.round(gs, 2)} dB in all windows")
    r = subprocess.run(["ffmpeg", "-i", str(fs["song"]), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    pk, il = float(re.findall(r"Peak:\s+(-?[\d.]+)", r)[-1]), float(re.findall(r"I:\s+(-?[\d.]+)", r)[-1])
    say(pk <= -1.0, f"true peak {pk} dBTP, loudness {il} LUFS")


if "final" in sys.argv:
    finished("money-carlsen", 0, "edits/private")
    finished("money-carlsen-b", P.B0, "edits/private/short")
    finished("money-carlsen-c", 0, "edits/private/short")
print("ALL GOOD" if ok else "THERE ARE ERRORS")
