"""How the grid of plan.py was measured (ZERO, BEAT) and where the band stops.  Run from the project root."""
import librosa
import numpy as np
from scipy.signal import butter, sosfilt

sr, A = 48000, 140.0
y = librosa.load("music_in/the-perfect-girl.mp3", sr=sr, offset=A, duration=35)[0]
x = sosfilt(butter(2, [7000, 15000], "bandpass", fs=sr, output="sos"), y) ** 2                      # the drum sticks, above voice and keyboards
q = 10 * np.log10(np.convolve(x, np.ones(144) / 144, "full")[:len(x)][::48] + 1e-9)
r = np.maximum(0, q - np.concatenate([np.full(6, q[0]), q[:-6]]))                                   # rise in 6 ms, one value a ms
x8 = np.convolve(x, np.ones(3840) / 3840, "full")[3839:][::48]
best = max((r[np.arange(p, 32500, 60000 / b).astype(int)].sum(), round(b, 2), p) for b in np.arange(127, 131, .02) for p in range(0, 470, 2))
print("best comb: %.2f bpm, first beat %.3f s" % (best[1], A + best[2] / 1000))
for n in range(7, 74):
    c = int(1000 * (n * 60 / 129 + 140.044 - A))
    w = r[c - 40:c + 41]
    print(n, "%.3f" % (A + c / 1000), "rise %.0f dB at %+d ms, energy after it %.0f dB" % (w.max(), w.argmax() - 40, 10 * np.log10(x8[c - 5] + 1e-12)), "snare" if n % 2 == 0 else "")
