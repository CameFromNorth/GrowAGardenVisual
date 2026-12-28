"""Song measurement for beats 0-64 -> build/edits/blindfold/song.npz"""
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SONG = ROOT / "music_in/gotham-ordinary-life-boosted-sped-up.mp3"
OUT = ROOT / "build/edits/blindfold"
BEAT, PH = .59031, .2703
y, sr = librosa.load(SONG, sr=44100, mono=True)
dur = len(y) / sr
y = y[:int(46 * sr)]
H = 128
S = np.abs(librosa.stft(y, n_fft=1024, hop_length=H)) ** 2
f = librosa.fft_frequencies(sr=sr, n_fft=1024)


def flux(lo, hi):
    m = (f >= lo) & (f < hi)
    L = np.log1p(1e2 * S[m])
    d = np.maximum(0, np.diff(L, axis=1, prepend=L[:, :1])).sum(0)
    return d / d.std()


low, mid, hi, full = flux(20, 160), flux(160, 2000), flux(4000, 16000), flux(20, 16000)
t = np.arange(S.shape[1]) * H / sr
np.savez(OUT / "song.npz", low=low, mid=mid, hi=hi, full=full, t=t)
if __name__ == "__main__":
    print("song length", round(dur, 2))
    rms = lambda a, b: 20 * np.log10(np.sqrt((y[int(a * sr):int(b * sr)] ** 2).mean()) + 1e-9)
    Y = librosa.effects.harmonic(y)
    for n in range(0, 68):
        a = PH + n * BEAT
        m = np.abs(t - a) < .05
        h = np.abs(t - a - BEAT / 2) < .05
        print(f"{n:3d} {a:6.2f} rms {rms(a, a + BEAT):6.1f} | on beat low {low[m].max():5.1f} mid {mid[m].max():5.1f} full {full[m].max():5.1f} | half low {low[h].max():5.1f} full {full[h].max():5.1f}", "#" * int(max(0, 30 + rms(a, a + BEAT)) * 1.5))
