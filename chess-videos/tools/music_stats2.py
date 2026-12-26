#!/usr/bin/env python3
"""Numeric profile of an audio file (nobody can listen here): LUFS, peak, crest, spectrum bands, stereo,
loudness per 4 s.  music_stats2.py file.wav [file2 ...]"""
import sys
import numpy as np, soundfile as sf, pyloudnorm as pyln
from scipy import signal
for p in sys.argv[1:]:
    x, sr = sf.read(p)
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    m = x.mean(1)
    lufs = pyln.Meter(sr).integrated_loudness(x)
    pk = 20 * np.log10(np.abs(x).max())
    tp = 20 * np.log10(np.abs(signal.resample_poly(x, 4, 1, axis=0)).max())
    rms = 20 * np.log10(np.sqrt((m ** 2).mean()))
    f, P = signal.welch(m, sr, nperseg=8192)
    tot = P[(f >= 20)].sum()
    bands = [(20, 60), (60, 150), (150, 500), (500, 2000), (2000, 6000), (6000, 16000)]
    side = (x[:, 0] - x[:, 1]) / 2
    low_side = signal.sosfilt(signal.butter(4, 150, fs=sr, output="sos"), side)
    print(f"{p}\n  {lufs:.1f} LUFS | peak {pk:.1f} dBFS | true peak {tp:.1f} dBTP | crest (peak-RMS) {pk-rms:.1f} dB"
          f" | clipped samples {(np.abs(x) >= 0.999).sum()}")
    print("  spectrum: " + "  ".join(f"{a}-{b} {100*P[(f>=a)&(f<b)].sum()/tot:.0f}%" for a, b in bands))
    print(f"  stereo: side/mid {20*np.log10(np.std(side)/np.std(m)+1e-9):.1f} dB, side<150Hz {20*np.log10(np.std(low_side)/np.std(m)+1e-9):.1f} dB")
    st = [pyln.Meter(sr, block_size=0.4).integrated_loudness(x[i:i + 4 * sr]) for i in range(0, len(x) - 4 * sr, 4 * sr)]
    print("  loudness per 4 s: " + " ".join(f"{v:.0f}" for v in st))
