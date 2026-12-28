"""Measures the strokes of the stretch (STEP0 and T in plan.py): the rise of snare and hat next to every second beat of a 140 bpm grid.  Run from the project root."""
import librosa
import numpy as np
from scipy.signal import butter, sosfilt

SR, A = 48000, 214
y, _ = librosa.load("music_in/after-dark.mp3", sr=SR, offset=A)


def rise(lo, hi):
    """rise of the level in dB over 12 ms, one value a ms"""
    x = sosfilt(butter(2, [lo, hi], "bandpass", fs=SR, output="sos"), y) ** 2
    q = 10 * np.log10(np.convolve(x, np.ones(384) / 384, "full")[:len(x)][::48] + 1e-7)
    return np.maximum(0, q - np.r_[np.full(12, q[0]), q[:-12]])


o, T, got = rise(1800, 9000), 60 / 140, []
for b in range(0, 67):                                  # single beats; beat 0 near 222.89 s
    c = int(1000 * (222.89 + b * T - A))
    w = o[c - 60:c + 61]
    k = int(w.argmax())
    s = k - next((j for j in range(k) if w[k - j] < .5 * w[k]), 0) - 60                # the start of the rise
    if b % 2 == 0 and b <= 62:
        got.append((b / 2, 222.89 + b * T + s / 1000))
    print("beat %2d  step %4.1f  %8.3f s  rise %4.1f dB" % (b, b / 2, 222.89 + b * T + s / 1000, w[k]))
q = np.array(got)
p = np.polyfit(q[:, 0], q[:, 1], 1)
print("steps: first %.3f s, %.4f s apart, worst %.0f ms off the line" % (p[1], p[0], 1000 * np.abs(q[:, 1] - np.polyval(p, q[:, 0])).max()))
