"""Song measurement for beats 0-160: grid, energy and onsets per beat, sections.  Writes build/edits/puppet-king/song.npz for check.py."""
from pathlib import Path

import librosa
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SONG = ROOT / "music_in/discord-remix-eurobeat-brony.mp3"
OUT = ROOT / "build/edits/puppet-king"
OUT.mkdir(parents=True, exist_ok=True)
BEAT, PH = 60 / 210, .138
y, sr = librosa.load(SONG, sr=44100, mono=True)
y = y[:int(52 * sr)]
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
np.savez(OUT / "song.npz", low=low, full=full, mid=mid, hi=hi, t=t)
if __name__ == "__main__":
    for a, b in ((0, 9), (9, 27), (27, 46), (0, 46)):
        m = (t >= a) & (t < b)
        ph = np.angle((full[m] * np.exp(-2j * np.pi * t[m] / BEAT)).sum()) / (2 * np.pi) * -BEAT
        print(f"{a}-{b} s: phase of the {BEAT:.5f} s grid {ph % BEAT:.4f}")
    rms = lambda a, b: 20 * np.log10(np.sqrt((y[int(a * sr):int(b * sr)] ** 2).mean()) + 1e-9)
    print("before beat 0:", round(rms(0, PH), 1), "dB; first sound at", round(float(np.argmax(np.abs(y) > .02) / sr), 3))
    for n in range(0, 164):
        a = PH + n * BEAT
        m = np.abs(t - a) < .04
        print(f"{n:3d} {a:7.3f} {rms(a, a + BEAT):6.1f}  low {low[m].max():5.1f} mid {mid[m].max():5.1f} full {full[m].max():5.1f}", "#" * int(max(0, 34 + rms(a, a + BEAT)) * 1.3))
