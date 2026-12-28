"""Checks on the finished files: moves against the PGN, landings against the kicks of the song, engine claims, sound, decoding.

  check.py [video]      default edits/private/disco-king.mp4"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]

import chess
import chess.engine
import chess.pgn
import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

import render as R
import timeline as T

V = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "edits/private/disco-king.mp4"

# 1. what the renderer shows, read back from its actors after every landing and compared with the PGN
game = chess.pgn.read_game(open(T.PGN))
bd = game.board()
for i, mv in enumerate(game.mainline_moves()):
    assert mv in bd.legal_moves
    bd.push(mv)
    t = T.PLIES[i].t + .02
    nxt = T.PLIES[i + 1].t - T.PLIES[i + 1].dur if i + 1 < len(T.PLIES) else 1e9
    assert nxt >= T.PLIES[i].t - 1e-6, (i, "next move starts before this one lands")
    shown = {}
    for a in R.ACT:
        if a["out"] and t >= a["out"][0]:
            continue
        sq = a["sq"]
        for leg in a["legs"]:
            if t >= leg[1]:
                sq = leg[3]
        if a["name"] == "wK":
            x, y = R.king_xy(t)
            assert (round(x + 3.5), round(y + 3.5)) == (chess.square_file(sq), chess.square_rank(sq))
        assert sq not in shown
        shown[sq] = a["name"]
    want = {s: ("w" if p.color else "b") + p.symbol().upper() for s, p in bd.piece_map().items()}
    assert shown == want, (i, mv)
print("moves:", len(T.PLIES), "legal, in order, position on the floor = PGN after every ply; final", bd.fen(), game.headers["Result"])

# 2. checks on the white king
b2, n = game.board(), 0
for mv in game.mainline_moves():
    b2.push(mv)
    n += b2.is_check() and b2.turn == chess.WHITE
print("checks on the white king:", n, "| counter at the end:", R.survived(T.b(50)))
assert n == 10 == R.survived(T.b(50))

# 3. landings against the kick drum of the finished file (or the song)
y, sr = librosa.load(str(T.SONG), sr=44100, offset=T.SONG_START, duration=T.DUR)
x = sosfiltfilt(butter(4, [40, 110], "band", fs=sr, output="sos"), y)
w = int(.012 * sr)
e = 20 * np.log10(np.sqrt(np.convolve(x ** 2, np.ones(w) / w, "same"))[::44] + 1e-4)
d = e[8:] - e[:-8]
err = []
for p in T.PLIES[5:]:
    k = int((p.t) * sr / 44) - 4
    q = d[k - 50:k + 51]
    err.append((int(q.argmax()) - 50) * 44 / sr * 1000 if q.max() > 6 else None)
ok = [v for v in err if v is not None]
print("kick minus landing, ms:", [None if v is None else round(v) for v in err], "median", round(float(np.median(ok)), 1))

# 4. claims
eng = chess.engine.SimpleEngine.popen_uci(str(ROOT / "vendor/sf")); eng.configure({"Threads": 1, "Hash": 256})
bb = game.board()
for i, mv in enumerate(game.mainline_moves()):
    if i in (26, 32):
        for a in list(bb.legal_moves) if i == 32 else []:
            z = eng.analyse(bb, chess.engine.Limit(depth=26), root_moves=[a])
            print("  ply 32", bb.san(a), z["score"].white(), "depth", z["depth"])
        if i == 26:
            z = eng.analyse(bb, chess.engine.Limit(depth=24), multipv=bb.legal_moves.count())
            rest = [(bb.san(q["pv"][0]), str(q["score"].white())) for q in z]
            print("  before 14.Bc6, all", len(rest), "moves:", rest[:4], "... every other move is mated:", all(s.startswith("#-") for m, s in rest if m != "Bc6"))
    bb.push(mv)
eng.quit()

# 5. the file
if V.exists():
    p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(V)], capture_output=True, text=True).stdout)
    for s in p["streams"]:
        print(" ", s["codec_type"], s["codec_name"], s.get("width", ""), s.get("height", ""), s.get("r_frame_rate", ""), s.get("nb_frames", ""), s["duration"])
    q = subprocess.run(["ffmpeg", "-v", "error", "-i", str(V), "-f", "null", "-"], capture_output=True, text=True)
    print("decode errors:", len(q.stderr.splitlines()))
    q = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(V), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    print(" ".join(z.strip() for z in q[q.rindex("Summary"):].splitlines() if "I:" in z or "Peak:" in z))
    wav = ROOT / "build/edits/disco-king/check.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(V), str(wav)], check=True)
    a, _ = librosa.load(str(wav), sr=22050)
    s, _ = librosa.load(str(T.SONG), sr=22050, offset=T.SONG_START, duration=T.DUR)
    for t0 in (1, 12, 25, 33):
        u, v = a[t0 * 22050:(t0 + 2) * 22050], s[t0 * 22050 - 2000:(t0 + 2) * 22050 + 2000]
        c = np.correlate(v, u, "valid"); k = int(c.argmax())
        g = np.dot(u, v[k:k + len(u)]) / np.dot(v[k:k + len(u)], v[k:k + len(u)])
        r = u - g * v[k:k + len(u)]
        print(f"  song at {t0:2d} s: offset {(k - 2000) / 22.05:+.2f} ms, gain {20 * np.log10(g):+.2f} dB, residual {20 * np.log10(np.std(r) / np.std(u)):.0f} dB")
