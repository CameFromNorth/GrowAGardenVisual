"""Measures the bass drum of the stretch and fits the grid used in plan.py (.057 + k * .38842 s).  Run from the project root."""
import librosa
import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
y, _ = librosa.load("music_in/stress-relief-sped-up.mp3", sr=SR)


def rise(lo, hi):
    x = sosfilt(butter(2, [lo, hi], "bandpass", fs=SR, output="sos"), y) ** 2
    q = 10 * np.log10(np.convolve(x, np.ones(384) / 384, "full")[:len(x)][::48] + 1e-7)
    return np.maximum(0, q - np.r_[np.full(12, q[0]), q[:-12]])


o, ks, ts = rise(35, 140), [], []
for k in range(392, 469, 2):
    i = round(1000 * (.057 + k * .38842))
    w = o[i - 60:i + 61]
    j = int(w.argmax())
    s = next((q for q in range(j, 0, -1) if w[q] < .5 * w[j]), 0)       # the start of the rise
    print(k, (k - 392) // 2, "%.3f s, %4.1f dB, starts %+d ms from the grid" % (i / 1000, w[j], s - 60))
    if w[j] > 10 and abs(j - 60) < 25:
        ks.append(k)
        ts.append((i + s - 60) / 1000)
p = np.polyfit(ks, ts, 1)
print("straight line through %d clear strokes: %.5f s a beat, beat 392 at %.3f s (plan %.3f), worst distance %.0f ms" % (len(ks), p[0], np.polyval(p, 392), .057 + 392 * .38842, 1000 * np.abs(np.polyval(p, ks) - ts).max()))
