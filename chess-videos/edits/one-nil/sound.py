"""stadium, turf and ball sounds made from noise and sine waves (no music), and the mix with the song.

  python sound.py      -> build/edits/one-nil/sfx.wav (effects alone, louder), mix.wav (song at one constant gain + effects far below)
"""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P

SR = 48000
n = int(round(P.N / P.FPS * SR))
r = np.random.default_rng(7)
at = lambda b: int(round((P.fr(b) / P.FPS) * SR))         # sound sits on the picture's frame
T0 = P.T0 + P.BEAT * P.B0                                 # where the film starts in the song


def band(x, lo, hi, o=2):
    return sosfilt(butter(o, [lo, hi], "bandpass", fs=SR, output="sos"), x, axis=0)


def env(m, a, d):
    t = np.arange(m) / SR
    return np.minimum(t / max(a, 1e-4), 1) * np.exp(-np.maximum(t - a, 0) / d)


def add(out, x, i, g=1.0, pan=0.0):
    if x.ndim == 1:
        x = np.c_[x * math.sqrt(.5 * (1 - pan)), x * math.sqrt(.5 * (1 + pan))] * 1.2
    a, z = max(i, 0), min(i + len(x), len(out))
    if z > a:
        out[a:z] += x[a - i:z - i] * g


def thud(f0=95, f1=42, d=.10, m=.35):
    t = np.arange(int(m * SR)) / SR
    f = f1 + (f0 - f1) * np.exp(-t / .035)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(len(t), .002, d)


def hiss(m, lo, hi, a, d):
    k = int(m * SR)
    return band(r.normal(0, 1, k), lo, hi) * env(k, a, d) * 1.5


def crack(m=.5):
    k = int(m * SR)
    x = hiss(m, 1200, 9000, .001, .035)
    for _ in range(26):                                   # falling splinters
        i = int(r.gamma(2, .06) * SR)
        f, d = r.uniform(2200, 7500), r.uniform(.004, .02)
        t = np.arange(int(.08 * SR)) / SR
        q = np.sin(2 * np.pi * f * t) * np.exp(-t / d) * r.uniform(.05, .35) * math.exp(-i / SR * 6)
        if i + len(q) < k:
            x[i:i + len(q)] += q
    return x


def crowd(k, bright=1.0):
    """thousands of voices far away"""
    x = np.zeros((k, 2))
    for c in range(2):
        for lo, hi, g in ((180, 420, .7), (420, 900, 1.0), (900, 1800, .55 * bright), (1800, 3600, .22 * bright)):
            q = band(r.normal(0, 1, k), lo, hi)
            w = np.interp(np.arange(k) / SR, np.arange(0, k / SR + .4, .17), r.uniform(.6, 1.25, len(np.arange(0, k / SR + .4, .17))))
            x[:, c] += q * g * w
    return x / x.std()


def effects():
    out = np.zeros((n, 2))
    b = P.B0 + np.arange(n) / SR / P.BEAT
    lvl = np.interp(b, [10, 12, 41.2, 41.5, 43.3, 43.5, 45.0, 45.15, 46, 47.9, 48.05, 49.2, 52, 58.2, 58.8, 61.4, 62], [.5, .6, .7, .06, .06, .7, .6, .10, .25, .9, 3.4, 3.0, 1.6, 1.3, 2.4, 1.5, .5])
    out += crowd(n) * (.030 * lvl)[:, None]
    for p, l in P.LAND.items():
        if p == 33:
            continue
        x = (P.sq(P.G.plies[p - 1].to_square)[0]) / 5
        i = at(l)
        cap = p in P.G.dead.values()
        add(out, thud(95 if not cap else 120), i, .30 if not cap else .42, x)
        add(out, hiss(.30, 2200, 9000, .004, .05), i, .055, x)
        k = int(P.DUR[p] * P.BEAT * SR)
        add(out, band(r.normal(0, 1, k), 900, 5200) * np.linspace(0, 1, k) ** 2, i - k, .035, x)            # the slide
        if cap:
            add(out, crack(), i - int(.04 * SR), .16, x)
    # time stops: the air is sucked away
    k = int(.55 * SR)
    add(out, band(r.normal(0, 1, k), 300, 3500) * np.linspace(0, 1, k) ** 3, at(41.36) - k, .10)
    t = np.arange(int(1.1 * SR)) / SR
    add(out, np.sin(2 * np.pi * 52 * t) * np.sin(np.pi * t / t[-1]) ** 2, at(41.4), .09)
    # the run
    k = at(48) - at(46)
    u = np.linspace(0, 1, k)
    add(out, band(r.normal(0, 1, k), 60, 260) * u ** 2, at(46), .22)
    add(out, band(r.normal(0, 1, k), 1800, 8000) * u ** 2.4, at(46), .075)
    # the shot, the goal
    add(out, thud(210, 70, .05, .25), at(P.SHOT), .55, -.1)
    add(out, hiss(.12, 900, 4000, .001, .02), at(P.SHOT), .22, -.1)
    add(out, thud(80, 30, .32, 1.2), at(48), .85)
    add(out, hiss(.9, 2500, 11000, .010, .16), at(48), .16, .2)
    add(out, crack(.6), at(48), .10)
    # the king falls, the screen lights up
    add(out, thud(88, 34, .22, .8), at(P.FALL1), .62, .1)
    add(out, hiss(.4, 1800, 8000, .004, .08), at(P.FALL1), .10, .1)
    for q in (58.42, 58.52, 58.65):
        add(out, hiss(.10, 1500, 6000, .001, .018), at(q), .10)
    f = int(.05 * SR)
    out[:f] *= np.linspace(0, 1, f)[:, None]
    out[-f:] *= np.linspace(1, 0, f)[:, None]
    return out


def true_peak(x):
    return max(np.abs(resample_poly(x[:, c], 4, 1)).max() for c in range(2))


def song():
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(P.SONG), "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)
    a = int(round(T0 * SR))
    return x[a:a + n]


def save(path, x):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-c:a", "pcm_f32le", str(path)], input=x.astype(np.float32).tobytes(), check=True)


if __name__ == "__main__":
    s, e = song(), effects()
    rms = lambda x: 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-12)
    want = rms(s) - 15.0                                  # effects 15 dB under the song
    e = e * 10 ** ((want - rms(e)) / 20)
    e = np.tanh(e * 1.0)
    m = s + e
    g = 10 ** (-1.3 / 20) / true_peak(m)                  # one gain for the whole mix
    save(P.OUT / "mix.wav", m * g)
    save(P.OUT / "song_part.wav", s)
    q = e * (10 ** (-1.5 / 20) / true_peak(e))
    save(P.OUT / "sfx.wav", q)
    (P.OUT / "gain.txt").write_text(repr(float(g)))
    print(f"gain of the song {g:.4f} ({20 * math.log10(g):.2f} dB); song {rms(s * g):.1f} dB RMS, effects {rms(e * g):.1f} dB RMS; true peak {20 * math.log10(true_peak(m * g)):.2f} dB")
