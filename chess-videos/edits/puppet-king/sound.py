"""The song: one unbroken stretch from its first sample at one constant gain.  Far behind it: card taps, plucked strings at the checks,
a sweep for captures, air for the dives, pins at the end.  Everything besides the song is synthesized here."""
import subprocess
import sys

import numpy as np

import plan as P

sys.path.insert(0, str(P.ROOT))
from engine2 import audio as A                          # noqa: E402  (mix helpers only)
from engine4.audio4 import k_power, short_term          # noqa: E402

SR = A.SR
CEIL = -1.6                                             # dBTP before AAC
MARGIN = 16.0                                           # LU the sounds stay behind the song


def tone(d):
    return np.arange(int(d * SR)) / SR


def bp(x, lo, hi):
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)


def tap(r, k=1.0):
    """a stiff paper card set down on paper"""
    t = tone(.10)
    return k * (.55 * np.sin(2 * np.pi * 185 * t) * np.exp(-t * 60) + .7 * bp(r.normal(size=len(t)), 700, 3000) * np.exp(-t * 130))


def sweep(r):
    """a piece knocked over and swept off"""
    t = tone(.34)
    e = np.exp(-t * 34) + .55 * np.exp(-((t - .14) / .07) ** 2)
    return .9 * bp(r.normal(size=len(t)), 900, 5200) * e + np.sin(2 * np.pi * (70 + 70 * np.exp(-t * 30)) * t) * np.exp(-t * 18)


def pluck(f, d=.9, bright=.5, seed=0):
    """taut string (Karplus-Strong)"""
    n = int(SR / f)
    r = np.random.default_rng(seed)
    b = r.uniform(-1, 1, n)
    for _ in range(int(3 * (1 - bright)) + 1):
        b = .5 * (b + np.roll(b, 1))
    out = np.empty(int(d * SR))
    k = 0
    for i in range(len(out)):
        out[i] = b[k]
        b[k] = .4985 * (b[k] + b[(k + 1) % n])
        k = (k + 1) % n
    t = np.arange(len(out)) / SR
    return out * np.minimum(1, (d - t) / .08) / (np.abs(out).max() + 1e-9)


def air(r, d=.8, up=True):
    t = tone(d)
    x = r.normal(size=len(t))
    k = t / d
    env = np.sin(np.pi * k) ** 2.2
    a, b = bp(x, 180, 700), bp(x, 700, 2600)
    m = k if up else 1 - k
    return (a * (1 - m) + b * m) * env


def thud():
    t = tone(.45)
    return 1.1 * np.sin(2 * np.pi * (46 + 60 * np.exp(-t * 24)) * t) * np.exp(-t * 9)


def pin(r):
    t = tone(.09)
    return .6 * bp(r.normal(size=len(t)), 2600, 7000) * np.exp(-t * 160) + .3 * np.sin(2 * np.pi * 900 * t) * np.exp(-t * 90)


def events():
    r = np.random.default_rng(7)
    _, plies, _ = P.load()
    T = P.T
    ev = [(max(0, T(0) - .005), pluck(98, 1.0, .5, 1) * .9), (T(4), pluck(131, .9, .6, 2) * .7), (T(1.9), air(r, .75, False)), (T(5.6), air(r, .5, False) * .7), (T(25.6), air(r, .75, True)),
          (T(28), pluck(73, 1.4, .45, 3)), (T(30.2), air(r, .6, False)), (T(157.3), air(r, .75, True) * .8), (T(7), tap(r, 1.4))]
    for p in plies:
        q = p["t"]
        if p["cap"]:
            ev.append((q, sweep(r) * (1.25 if p["i"] in (47, 48) else .9)))
        else:
            ev.append((q, tap(r, .8 if q < T(26) else 1.0)))
        if p["check"] and q >= T(80):
            ev.append((q, pluck((110, 123.5, 98, 146.8)[p["i"] % 4], .8, .7, p["i"]) * 1.1))
    ev.append((T(96), pluck(82.4, 1.3, .8, 99) * 1.2))
    st = (T(P.WALK_T[1]) - T(P.WALK_T[0])) / 6
    ev += [(T(P.WALK_T[0]) + i * st, pin(r)) for i in range(7)]
    ev += [(T(b), air(r, .30, b % 16 == 4) * .35) for b in (12, 20, 36, 44, 52, 60, 68, 76, 84, 100, 108, 116, 124, 132, 140)]       # a page turns
    ev += [(T(b), air(r, .34, True) * .5) for b in (37.1, 43.1, 53.1, 57.1, 61.1, 79.1)]       # the dives of the verse
    ev += [(T(69.0), air(r, .45, True) * .8), (T(70), thud())]                                 # the giant queen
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
    b = P.ROOT / "build/edits/puppet-king"
    print(build(b / "song.wav", b / "sfx.wav"))
