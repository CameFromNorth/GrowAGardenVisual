"""Measures the finished files: length, landings seen in the picture, song offset, gain and peak, loop."""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import page  # noqa: E402
import plan  # noqa: E402
from engine2 import audio as A  # noqa: E402

S = "stress-relief-game14"
F = {"song": plan.ROOT / f"edits/private/{S}.mp4", "silent": plan.ROOT / f"edits/out/{S}_silent.mp4", "sfx": plan.ROOT / f"edits/out/{S}_sfx.mp4"}
for n, f in F.items():
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True)
    q = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_frames,duration,bit_rate", "-of", "csv=p=0", str(f)], capture_output=True, text=True)
    print(n, "decode errors:", p.stderr.count("\n"), "|", q.stdout.strip().replace("\n", " | "), "| %.1f MB" % (f.stat().st_size / 1e6))
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(F["song"]), "-vf", "scale=540:960", "-pix_fmt", "gray", "-f", "rawvideo", "-"], capture_output=True).stdout
v = np.frombuffer(raw, np.uint8).reshape(-1, 960, 540).astype(np.float32)
g, _ = plan.game()
err, bad = [], []


def box(i, k, sq):
    """Mean brightness on the outline drawn round a landing square."""
    cx, cy, z = page.camera(max(plan.START, plan.k_of((i + .5) / 30)))
    x, y = page.sq_xy(sq)
    X, Y = (x - (cx - 540 / z)) * z / 2, (y - (cy - 960 / z)) * z / 2
    c = page.CELL * z / 2
    f = v[i]
    col = lambda o: f[int(Y + .2 * c):int(Y + .8 * c), int(round(X + o * c)) - 2:int(round(X + o * c)) + 3].min(1).mean()
    return (col(.045) + col(.958)) / 2


for m, k in zip(g, plan.LAND):
    t = plan.t_of(k)
    i0 = int(round(t * 30))
    b = [box(i, k, m["b"]) for i in range(i0 - 3, i0 + 3)]
    j = int(np.argmin(np.diff(b)))
    f = i0 - 3 + j + 1
    err.append(f / 30 - t)
    if abs(err[-1]) > .034 or np.diff(b)[j] > -12:
        bad.append((m["san"], k, round(err[-1], 3), round(float(np.diff(b)[j]), 1)))
print("landings measured in the picture: %d, max |error| %.1f ms, mean %.1f ms; unclear: %s" % (len(err), 1000 * max(map(abs, err)), 1000 * np.mean(err), bad))
d = lambda a, b: float(np.abs(v[a] - v[b]).mean())
print("loop: last frame against first %.2f grey levels (first against second: %.2f)" % (d(-1, 0), d(0, 1)))
import librosa  # noqa: E402
import pyloudnorm as pyln  # noqa: E402
pcm = lambda f, *a: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", *a, "-i", str(f), "-vn", "-ar", "48000", "-ac", "2", "-f", "f32le", "-"], capture_output=True).stdout, np.float32).reshape(-1, 2).astype(np.float64)
mix, src = pcm(F["song"]), pcm(plan.SONG)
for t0 in (5, 30, 58, 70):
    a = mix[int(t0 * 48000):int((t0 + 4) * 48000)].mean(1)
    c0 = int((plan.SONG_IN + t0) * 48000)
    best = max((float(np.dot(a, src[c0 + o:c0 + o + len(a)].mean(1))), o) for o in range(-600, 601))
    s = src[c0 + best[1]:c0 + best[1] + len(a)].mean(1)
    print("  at %d s: offset %.2f ms, gain %.2f dB, correlation %.4f" % (t0, best[1] / 48, 20 * np.log10(np.dot(a, s) / np.dot(s, s)), np.dot(a, s) / np.sqrt(np.dot(a, a) * np.dot(s, s))))
print("song version: %.2f LUFS, true peak %.2f dBTP" % (pyln.Meter(48000).integrated_loudness(mix), A._true_peak_db(mix)))
x = pcm(F["sfx"])
print("sfx version: true peak %.2f dBTP" % A._true_peak_db(x))
