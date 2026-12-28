"""Measures the beats of the stretch (BEATS in plan.py): the click of every bass drum and snare, found in the song itself.  Run from the project root.

A tempo search gives 79.45 beats a minute from 149.34 s; around every beat of that grid the steepest rise of the highs (6 to 16 kHz) or of the bass (70 to 140 Hz) is looked up."""
import subprocess

import numpy as np
from scipy.signal import butter, sosfilt

SR, OFF = 48000, 140
y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", "music_in/can-you-feel-my-heart-sped-up.mp3", "-ss", str(OFF), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                                 capture_output=True).stdout, np.float32)


def rise(lo, hi, ms=6):                                 # rise of the level in dB over ms, one value a ms
    x = sosfilt(butter(4, [lo, hi], "bandpass", fs=SR, output="sos"), y) ** 2
    n = 48 * 4
    q = 10 * np.log10(np.convolve(x, np.ones(n) / n, "full")[:len(x)][::48] + 1e-6)
    return np.maximum(0, q - np.r_[np.full(ms, q[0]), q[:-ms]])


B = dict(click=rise(6000, 16000), snare=rise(140, 400, 10), bass=rise(70, 140, 14))
if __name__ == "__main__":
    P, T0 = 60 / 79.45, 149.342
    got = {}
    for n in range(-1, 37):
        t0 = T0 + n * P
        s = ""
        for k, r in B.items():
            i = int((t0 - OFF) * 1000)
            w = r[i - 45:i + 46]
            j = int(w.argmax())
            s += "  %s %5.1f dB %+4d ms" % (k, w[j], j - 45)
            if k == "click" and w[j] > 5:
                got[n] = t0 + (j - 45) / 1000
        print("%3d %s %.3f" % (n, "kick " if n % 2 == 0 else "snare", t0), s)
    a = np.polyfit(list(got), list(got.values()), 1)
    d = np.array([v - np.polyval(a, k) for k, v in got.items()])
    print("fit: beat 0 at %.4f s, %.4f s a beat (%.2f a minute); %d clicks, median deviation %.0f ms, max %.0f ms" % (a[1], a[0], 60 / a[0], len(got), 1000 * np.median(np.abs(d)), 1000 * np.abs(d).max()))
