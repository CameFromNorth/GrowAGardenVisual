"""Song (one stretch from its first sample, one constant gain) and our own chip sounds, far behind it. Writes song.wav + sfx.wav."""
import json, sys
from pathlib import Path
import librosa, numpy as np, pyloudnorm as pyln, soundfile as sf
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).parent))
from engine2.audio import _true_peak_db as tp
from engine4.audio4 import k_power, short_term
import script as S
SR = 48000
GAIN_DB = -4.8                                    # constant song gain
rng = np.random.default_rng(1956)


def env(n, a=.002, d=.1):
    t = np.arange(n) / SR; return np.minimum(1, t / a) * np.exp(-t / d)


def sq(f0, f1, dur, d, duty=.5):
    n = int(dur * SR); f = np.geomspace(f0, f1, n); return np.where(np.cumsum(f) / SR % 1 < duty, 1., -1.) * env(n, d=d) * .5


def noise(dur, d, hold):
    n = int(dur * SR); return np.repeat(rng.uniform(-1, 1, n // hold + 1), hold)[:n] * env(n, d=d)


def add(b, x, t, g=1.0):
    i = max(0, int(round(t * SR))); x = x[:len(b) - i]; b[i:i + len(x)] += g * x


def effects(n):
    b = np.zeros(n)
    for m in S.game():
        t = m["t"]; lo = 196 if m["col"] == "b" else 262
        add(b, sq(lo, lo * 1.35, .07, .03), t, .5)
        if m["vic"]:
            v = S.VAL[m["vic"][0]]; add(b, noise(.12 + .05 * v, .04 + .02 * v, 6 + v), t, .8); add(b, sq(420, 60, .12 + .04 * v, .05 + .02 * v), t, .7)
        if m["checkers"]:
            f = 392 * 2 ** (min(m["run"], 7) * 2 / 12); add(b, sq(f, f, .06, .05, .25), t + .03, .5); add(b, sq(f * 1.26, f * 1.26, .1, .07, .25), t + .09, .5)
        if m["n"] == 34:
            add(b, sq(90, 700, .5, .4, .25), t + .05, .5)
    add(b, noise(1.1, .35, 14), S.T(S.KO), 1.0); add(b, sq(300, 35, 1.0, .4), S.T(S.KO), .9)
    for i, k in enumerate((0, 5, 9, 14)):
        add(b, sq(294 * 2 ** (k / 12), 294 * 2 ** (k / 12), .16, .1, .25), S.T(S.WIN) + .1 * i, .5)
    return np.tanh(2.2 * b)                       # our own sounds only: a little cabinet-speaker grit


def main():
    n = int(round(S.NF / S.FPS * SR)); out = ROOT / "build/edits/fischer-arcade"
    y, _ = librosa.load(str(S.SONG), sr=SR, mono=False); mus = y.T[:n] * 10 ** (GAIN_DB / 20)
    fx = effects(n); hop = .1
    lead = short_term(k_power(mus, SR, hop)) - short_term(k_power(fx, SR, hop)); g = 10 ** ((lead[9:].min() - 18) / 20)
    mix = mus + g * fx[:, None]; f = int(.35 * SR); mix[-f:] *= np.linspace(1, 0, f)[:, None]
    margin = (lead - 20 * np.log10(g))[9:]
    solo = np.stack([fx, fx], 1); solo *= 10 ** ((-16 - pyln.Meter(SR).integrated_loudness(solo)) / 20); solo *= min(1, 10 ** ((-1.6 - tp(solo)) / 20))
    sf.write(out / "song.wav", mix.astype(np.float32), SR, subtype="FLOAT"); sf.write(out / "sfx.wav", solo.astype(np.float32), SR, subtype="FLOAT")
    r = dict(gain_db=GAIN_DB, lufs=round(pyln.Meter(SR).integrated_loudness(mix), 2), dbtp=round(float(tp(mix)), 2), song_dbtp=round(float(tp(mus)), 2), song_minus_sfx_min_lu=round(float(margin.min()), 1),
             sfx_lufs=round(pyln.Meter(SR).integrated_loudness(solo), 2), sfx_dbtp=round(float(tp(solo)), 2)); print(json.dumps(r)); return r


if __name__ == "__main__":
    main()
