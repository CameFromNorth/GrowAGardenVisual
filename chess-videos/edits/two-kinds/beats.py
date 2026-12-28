"""Measures where the drum hits of the song really are (no grid assumed): times of the strongest rises of level near every beat."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P                                        # noqa: E402

SR, HOP, WIN = 44100, 64, 512


def rises(y):
    """kick (30-170 Hz) and snare / hat (1.5-10 kHz) : how fast the level rises, one value every 1.45 ms"""
    import scipy.signal as sg
    out = []
    for lo, hi in ((30, 170), (1500, 10000)):
        x = sg.sosfiltfilt(sg.butter(3, [lo, hi], "bandpass", fs=SR, output="sos"), y)
        e = np.convolve(x * x, np.hanning(WIN) / np.hanning(WIN).sum(), "same")[::HOP]
        e = np.log(e + 1e-3 * e.max())
        d = np.maximum(0, np.concatenate([np.zeros(8), e[8:] - e[:-8]]))              # rise over 11.6 ms
        out.append(np.roll(d, -4) / np.percentile(d, 99))
    return out


def song():
    import librosa
    y, _ = librosa.load(str(P.SONG), sr=SR, mono=True)
    return y.astype(np.float64)


def attack(r, t, w=.095):
    """time and strength of the strongest rise within w of t, whichever of the two bands is clearer"""
    a, b = int((t - w) * SR / HOP), int((t + w) * SR / HOP)
    best = max(((r[k][a:b].max(), (a + int(r[k][a:b].argmax())) * HOP / SR, "kick" if k == 0 else "snare") for k in (0, 1)), key=lambda q: q[0])
    return best


if __name__ == "__main__":
    c = np.random.default_rng(0).normal(0, 1e-4, SR * 3)
    n = np.arange(int(.12 * SR)) / SR
    c[SR:SR + len(n)] += np.sin(2 * np.pi * 60 * n) * np.exp(-n / .05) + .4 * np.random.default_rng(1).normal(0, 1, len(n)) * np.exp(-n / .02)
    print("a test hit at 1.000 s is measured at %.4f (%s)" % attack(rises(c), 1.0)[1:])
    r = rises(song())
    d = []
    for b in range(P.B0, 469):
        s, t, k = attack(r, P.P0 + b * P.T)
        h = attack(r, P.P0 + (b + .5) * P.T)[0]
        d.append((b, (t - P.P0 - b * P.T) * 1000, s, h))
        print(b, "%.3f %+5.0f ms  %.2f %s | half beat %.2f" % (t, d[-1][1], s, k, h))
    d = np.array(d)
    print("median offset even %.1f odd %.1f" % (np.median(d[d[:, 0] % 2 == 0, 1]), np.median(d[d[:, 0] % 2 == 1, 1])))
