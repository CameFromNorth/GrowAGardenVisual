"""Measures the beats of the stretch (BEATS in plan.py): rises of bass and of snare+hat joined by a beat tracker on half beats; every second one is a beat (the snares sit there).  Run from the project root."""
import librosa
import numpy as np
from scipy.signal import butter, sosfilt

A, Z, SR = 47, 101, 48000
y, _ = librosa.load("music_in/space-song-sped-up.mp3", sr=SR)


def rise(lo, hi):
    x = sosfilt(butter(2, [lo, hi], "bandpass", fs=SR, output="sos"), y) ** 2
    q = 10 * np.log10(np.convolve(x, np.ones(384) / 384, "full")[:len(x)][::48] + 1e-7)
    q = np.maximum(0, q - np.r_[np.full(12, q[0]), q[:-12]])[A * 1000:Z * 1000]
    q = np.convolve(q, np.hanning(25) / 12, "same")
    return q / q.std()


o = rise(35, 140) + rise(1800, 9000)
n, P = len(o), 370.                                     # ms of a half beat
sc, bk = np.zeros(n), -np.ones(n, int)
ks = np.arange(int(P * .88), int(P * 1.12))
pen = -800 * np.log(ks / P) ** 2
for i in range(n):
    c = i - ks
    v = np.where(c >= 0, sc[np.maximum(c, 0)], 0) + pen
    j = v.argmax()
    sc[i], bk[i] = o[i] + v[j], c[j]
i, b = n - 370 + sc[-370:].argmax(), []
while i >= 0:
    b.append(A + i / 1000)
    i = bk[i]
b = np.array(b[::-1])
n = np.round((b - 15.69057) / .36968806).astype(int)      # half beats counted from the grid of the whole song: the even ones are the beats
b = b[(n % 2 == 0) & (b > 51) & (b < 95.9)] - .006      # the start of the rise is 6 ms before its peak
print(len(b), ", ".join("%.3f" % v for v in b))
