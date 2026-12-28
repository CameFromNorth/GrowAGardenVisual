"""The song: one unbroken stretch from its first sample at one constant gain.  Far behind it: wood on linen, glass ticks in the dark,
air for the dives, a low hit for the three sacrifices.  Everything besides the song is synthesized here."""
import subprocess
import sys

import numpy as np

import plan as P

sys.path.insert(0, str(P.ROOT))
from engine2 import audio as A                          # noqa: E402  (mix helpers only)
from engine4.audio4 import k_power, short_term          # noqa: E402

SR = A.SR
CEIL = -1.6                                             # dBTP before AAC
MARGIN = 17.0                                           # LU the sounds stay behind the song


def tone(d):
    return np.arange(int(d * SR)) / SR


def bp(x, lo, hi):
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)


def wood(r, k=1.0):
    t = tone(.12)
    return k * (.6 * np.sin(2 * np.pi * 240 * t) * np.exp(-t * 55) + .35 * np.sin(2 * np.pi * 612 * t) * np.exp(-t * 90) + .5 * bp(r.normal(size=len(t)), 500, 2400) * np.exp(-t * 140))


def glass(r, f=2100, k=1.0):
    """a spark in the dark"""
    t = tone(.32)
    return k * (.5 * np.sin(2 * np.pi * f * t) * np.exp(-t * 26) + .25 * np.sin(2 * np.pi * f * 1.506 * t) * np.exp(-t * 34) + .25 * bp(r.normal(size=len(t)), 4000, 9000) * np.exp(-t * 120))


def sweep(r):
    t = tone(.30)
    return .8 * bp(r.normal(size=len(t)), 700, 4200) * (np.exp(-t * 34) + .5 * np.exp(-((t - .12) / .06) ** 2)) + np.sin(2 * np.pi * (80 + 60 * np.exp(-t * 30)) * t) * np.exp(-t * 20)


def air(r, d=.7, up=True):
    t = tone(d)
    x = r.normal(size=len(t))
    k = t / d
    a, b = bp(x, 180, 700), bp(x, 700, 2600)
    m = k if up else 1 - k
    return (a * (1 - m) + b * m) * np.sin(np.pi * k) ** 2.2


def hit(k=1.0):
    t = tone(.7)
    return k * 1.2 * np.sin(2 * np.pi * (44 + 70 * np.exp(-t * 22)) * t) * np.exp(-t * 6.5)


def hum(r, d=.5):
    """a neon tube catching"""
    t = tone(d)
    f = (np.sin(2 * np.pi * 100 * t) + .6 * np.sin(2 * np.pi * 200 * t + .4) + .4 * np.sin(2 * np.pi * 300 * t)) * .4
    g = np.where((t * 38).astype(int) % 3 == 1, .25, 1.0) * np.exp(-t * 5)
    return (f + .25 * bp(r.normal(size=len(t)), 3000, 8000)) * g


def events():
    r = np.random.default_rng(16)
    _, plies, _ = P.load()
    T = P.T
    ev = [(T(3.0), air(r, .75, True)), (T(11.1), air(r, .60, True)), (T(17.9), hum(r, .8)), (T(21.4), air(r, .6, False)), (T(23.4), air(r, .42, True)), (T(24), hit(.8)), (T(50), hum(r, .7)), (T(31.35), air(r, .42, True)),
          (T(40.6), hum(r, .4)), (T(P.VAR[0]), glass(r, 1500)), (T(P.VAR[1]), glass(r, 2600, 1.5)), (T(46.2), hum(r, .3)), (T(56.8), air(r, .9, False)), (T(58.4), air(r, .9, False) * .6), (T(60.9), hum(r, .6)), (T(63.3), glass(r, 700, 1.2))]
    for p in plies:
        b = P.LAND[p["i"]]
        dark = 12 <= b < 26
        x = sweep(r) if p["cap"] else glass(r, 1750 if p["white"] else 1180, .9) if dark else wood(r)
        ev.append((p["t"], x))
        if p["i"] in (28, 30, 32, 34):
            ev += [(p["t"], hit({28: 1.3, 30: 1.1, 32: .8, 34: 1.2}[p["i"]])), (p["t"] + .02, hum(r, .5))]
    return sorted(ev, key=lambda e: e[0])


def build(out_song, out_sfx):
    import pyloudnorm as pyln
    import soundfile as sf
    n = int(round(P.NF / P.FPS * SR))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(P.SONG), "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)
    mus = y[:n].copy()
    gain = CEIL - A._true_peak_db(mus)
    mus *= 10 ** (gain / 20)
    f = int(.05 * SR)
    mus[-f:] *= np.linspace(1, 0, f)[:, None]
    ev = events()
    hop, g = .1, np.zeros(len(ev))

    def track(g):
        b = np.zeros(n + 2 * SR)
        for (t, x), gg in zip(ev, g):
            i = max(0, int(t * SR))
            b[i:i + len(x)] += .30 * 10 ** (gg / 20) * x
        return b[:n]
    s_song = short_term(k_power(mus, SR, hop))
    allow = np.minimum(0, s_song - MARGIN - short_term(k_power(track(g), SR, hop)))
    for i, (t, x) in enumerate(ev):
        j = int(max(0, t) / hop)
        g[i] = allow[j:j + 30].min() if j < len(allow) else 0
    fx = track(g)
    k = 1.0
    while A._true_peak_db(mus + k * fx[:, None]) > CEIL + .3 and k > .05:
        k *= .85
    mix = mus + k * fx[:, None]
    sf.write(str(out_song), mix.astype(np.float32), SR, subtype="PCM_24")
    only = track(np.zeros(len(ev)))
    m = pyln.Meter(SR)
    only *= 10 ** ((-18 - m.integrated_loudness(np.stack([only, only], 1))) / 20)
    pk = A._true_peak_db(np.stack([only, only], 1))
    if pk > -1.8:
        only *= 10 ** ((-1.8 - pk) / 20)
    sf.write(str(out_sfx), np.stack([only, only], 1).astype(np.float32), SR, subtype="PCM_24")
    d = s_song - short_term(k_power(k * fx, SR, hop))
    return dict(song_start_s=0.0, gain_db=round(float(gain), 2), sfx_scale=round(k, 2), lufs=round(float(m.integrated_loudness(mix)), 2), true_peak=round(float(A._true_peak_db(mix)), 2),
                song_minus_sfx_min=round(float(np.min(d[30:])), 1), sfx_only_lufs=round(float(m.integrated_loudness(np.stack([only, only], 1))), 1))


if __name__ == "__main__":
    b = P.ROOT / "build/edits/blindfold"
    print(build(b / "song.wav", b / "sfx.wav"))
