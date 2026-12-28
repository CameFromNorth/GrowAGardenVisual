"""Measures the main beats of the stretch in the song: kick (30-160 Hz) on the even pulses, clap (2-9 kHz) on the odd ones.   beats.py -> table"""
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import stft

ROOT = Path(__file__).resolve().parents[2]
SR, HOP = 22050, 55


def onsets(t0, t1):
    a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(ROOT / "music_in/snowman-sia.mp3"), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True).stdout, np.float32)
    a = a[int(t0 * SR):int(t1 * SR)]
    f, t, Z = stft(a, SR, nperseg=512, noverlap=512 - HOP, boundary=None)
    S = np.log1p(200 * np.abs(Z))
    k = 6
    d = np.maximum(S[:, k:] - S[:, :-k], 0)
    band = lambda lo, hi: np.r_[np.zeros(k // 2), d[(f >= lo) & (f < hi)].mean(0), np.zeros(k - k // 2)]
    return t + t0, band(30, 180), band(2000, 9000)


def measure(t0=40.0, t1=90.0, first=41.012, per=.858, n=56):
    t, L, H = onsets(t0, t1)
    out = []
    for p in range(n):
        c, x = first + p * per, L if p % 2 == 0 else H
        m = np.abs(t - c) < .075
        i = np.argmax(x[m])
        out.append((p, c, float(t[m][i]), float(x[m][i] / x.std())))
    return out


if __name__ == "__main__":
    M = measure()
    p, g = np.array([m[0] for m in M]), np.array([m[2] for m in M])
    ok = (p < 48)
    b, a = np.polyfit(p[ok], g[ok], 1)
    print("fit: beat 0 at %.3f s, %.5f s a beat" % (a, b))
    for q in M:
        print("%3d grid %.3f measured %.3f  %+4.0f ms  strength %.1f" % (*q[:3], 1000 * (q[2] - q[1]), q[3]))
    t, L, H = onsets(82, 88.6)
    for n, x in (("low", L), ("high", H)):
        i = [k for k in range(20, len(x) - 20) if x[k] == x[k - 20:k + 21].max() and x[k] > 1.5 * x.std()]
        print(n, " ".join("%.2f(%.1f)" % (t[k], x[k] / x.std()) for k in i))
