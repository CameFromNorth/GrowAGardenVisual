"""Measures the song.  Run from chess-videos/.   beats.py table: prints the BEATS of plan.py

The file is AAC in an mp4 box: it is read with ffmpeg.  A comb search over the whole song gives one pulse of 0.7551 s (79.46 a minute), beat n at 0.605 + 0.7551 n s:
bass drum on odd n (rise of 40-120 Hz), snare on even n (rise of 6-16 kHz).  In between the guitars play 3 + 3 + 2."""
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
SR = 48000
SONG = Path(__file__).resolve().parents[2] / "music_in/can-you-feel-my-heart-sped-up.mp3"
P0, P1 = .605, .7551


def load():
    return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(SONG), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True).stdout, np.float32)


def rise(y, lo, hi, ms=6):
    """rise of the level in a band over ms, in dB, one value a millisecond"""
    x = sosfilt(butter(4, [lo, hi], "bandpass", fs=SR, output="sos"), y) ** 2
    q = 10 * np.log10(np.convolve(x, np.ones(192) / 192, "full")[:len(x)][::48] + 1e-6)
    return np.maximum(0, q - np.r_[np.full(ms, q[0]), q[:-ms]])


class Song:
    def __init__(self):
        self.y = y = load()
        self.click, self.bass = rise(y, 6000, 16000), rise(y, 40, 120, 14)
        self.low = sosfiltfilt(butter(3, [35, 130], "band", fs=SR, output="sos"), y)

    def drum(self, n, t, w=.050):
        """onset of the drum that plays on beat n (counted in the whole song) near t -> second, rise in dB"""
        e = self.bass if n % 2 else self.click
        i, k = int(round(t * 1000)), int(w * 1000)
        q = e[i - k:i + k + 1]
        return (i - k + int(q.argmax())) / 1000, float(q.max())

    def blow(self, t, d=.12):
        """energy the bass drum adds: level of 35-130 Hz in the 120 ms after t, linear, minus the 120 ms before"""
        p = lambda a: float((self.low[int(a * SR):int((a + d) * SR)] ** 2).mean())
        return p(t) - p(t - d)

    def db(self, a, b):
        return float(10 * np.log10((self.y[int(a * SR):int(b * SR)] ** 2).mean() + 1e-12))


def table(n0, n1):
    s = Song()
    g = lambda n: P0 + P1 * n
    raw = {n: s.drum(n, g(n)) for n in range(n0, n1)}
    med = [np.median([raw[n][0] - g(n) for n in raw if n % 2 == k]) for k in (0, 1)]       # the snare speaks a little before, the bass drum a little after the pulse
    out = []
    for n in raw:
        q, _ = s.drum(n, g(n) + med[n % 2], .014)       # its own click, if it is close to that; a masked one gets the pulse
        e = s.bass if n % 2 else s.click
        out.append(q if e[int(round(q * 1000))] > 7 else g(n) + med[n % 2])
    return s, out, med


if __name__ == "__main__":
    s, t, med = table(73, 134)
    print("median offsets snare %+.3f, bass drum %+.3f" % tuple(med))
    print(", ".join("%.3f" % q for q in t))
    b = sorted(((s.blow(q), k) for k, q in enumerate(t[:59])), reverse=True)
    print("strongest blows (energy, beat):", [(round(a, 2), k) for a, k in b[:8]])
    print("dB per second:", [round(s.db(a, a + 1), 1) for a in range(55, 101)])
    print("d", np.round(np.diff(t), 3).min(), np.round(np.diff(t), 3).max())
