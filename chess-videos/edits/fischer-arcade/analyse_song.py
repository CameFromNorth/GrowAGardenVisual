"""Exact beat times of the song (onset peaks refined around a tracked grid) and an energy/spectral profile per bar."""
import json, sys
from pathlib import Path
import numpy as np, librosa, scipy.ndimage as nd
ROOT = Path(__file__).resolve().parents[2]
SONG = ROOT / "music_in/gotham-ordinary-life-boosted-sped-up.mp3"
y, sr = librosa.load(str(SONG), sr=44100, mono=True)
hop = 256
o = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, aggregate=np.median)
t = librosa.times_like(o, sr=sr, hop_length=hop)
S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop)); f = librosa.fft_frequencies(sr=sr, n_fft=2048)
low = np.log1p(S[(f < 130)].sum(0)); lo = np.maximum(0, np.diff(low, prepend=low[0]))
hi = np.log1p(S[f > 5000].sum(0)); ho = np.maximum(0, np.diff(hi, prepend=hi[0]))
def score(o, p, ph, a=0, b=70):
    g = np.arange(a + ph, b, p); return np.interp(g, t, nd.gaussian_filter1d(o, 1.5)).mean()
for name, oo in (("all", o), ("low", lo), ("high", ho)):
    best = max(((score(oo, p, ph), p, ph) for p in np.arange(.5880, .5930, .0001) for ph in np.arange(0, .59, .01)))
    print(name, best)
json.dump({}, sys.stdout); print()
np.savez(ROOT / "build/edits/fischer-arcade/an.npz", o=o, lo=lo, ho=ho, t=t)
p, ph = [float(x) for x in (sys.argv[1:3] or (.5904, .3))]
rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
cent = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
b = 0
while ph + b * p < 80:
    s0, s1 = ph + b * p, ph + (b + 4) * p
    m = (t >= s0) & (t < s1)
    row = []
    for k in range(4):
        c = ph + (b + k) * p; w = (t > c - .08) & (t < c + .08)
        row.append(f"{(t[w][np.argmax(o[w])] - c) * 1000:+4.0f}/{o[w].max():4.1f}/{lo[w].max():.1f}")
    print(f"b{b:3d} {s0:6.2f} rms {20*np.log10(rms[m].mean()):6.1f} low {low[m].mean():.2f} hi {hi[m].mean():.2f} c {cent[m].mean():5.0f} | " + "  ".join(row)); b += 4
