"""Song: one unbroken stretch at one constant gain (15 ms fade-in, short fade-out).  On top, very quiet garage sounds:
tyre squeal + rev blip for the three racers, a tap for other moves, a thud with sparks for captures, lamp beeps."""
import subprocess
import sys

import numpy as np

import game as G

sys.path.insert(0, str(G.ROOT))
from engine2 import audio as A                          # noqa: E402  (mix helpers only)
from engine4.audio4 import k_power, short_term          # noqa: E402

SR = A.SR
CEIL = -1.6                                             # dBTP before AAC
MARGIN = 16.0                                           # LU the move sounds stay behind the song


def tone(n):
    return np.arange(int(n * SR)) / SR


def bp(x, lo, hi):
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)


def tap(r):
    t = tone(.12)
    return (np.sin(2 * np.pi * 210 * t) * np.exp(-t * 55) + .5 * bp(r.normal(size=len(t)), 900, 3800) * np.exp(-t * 120)) * .8


def squeal(r):
    t = tone(.42)
    f = 1500 + 420 * np.exp(-t * 6) + 30 * np.sin(2 * np.pi * 31 * t)
    ph = 2 * np.pi * np.cumsum(f) / SR
    e = np.minimum(1, t / .04) * np.exp(-np.maximum(0, t - .16) * 11)
    sq = (np.sin(ph) + .5 * np.sin(2.02 * ph) + .8 * bp(r.normal(size=len(t)), 1300, 3600)) * e * .35
    fr = 70 + 150 * np.minimum(1, t / .25)
    p2 = 2 * np.pi * np.cumsum(fr) / SR
    rev = np.tanh(3 * (np.sin(p2) + .6 * np.sin(2 * p2 + .4) + .4 * np.sin(3 * p2))) * np.exp(-np.maximum(0, t - .24) * 14) * np.minimum(1, t / .05)
    return sq + .38 * rev


def thud(r):
    t = tone(.34)
    return np.sin(2 * np.pi * (58 + 90 * np.exp(-t * 32)) * t) * np.exp(-t * 15) + .55 * bp(r.normal(size=len(t)), 1800, 7500) * np.exp(-t * 26)


def beep(f, d=.16):
    t = tone(d)
    return .5 * np.sin(2 * np.pi * f * t) * np.minimum(1, t / .004) * np.minimum(1, (d - t) / .03)


def events():
    r = np.random.default_rng(7)
    _, plies, _, _ = G.load()
    ev = [(G.T(b), beep(620)) for b in (114, 116, 118, 220, 221, 222)] + [(G.T(120), beep(1240, .4)), (G.T(224), beep(1240, .4))]
    for p in plies:
        if p["pc"].racer is not None:
            ev.append((p["t"] - .20, squeal(r)))
        elif not p["cap"]:
            ev.append((p["t"], tap(r)))
        if p["cap"]:
            ev.append((p["t"], thud(r)))
    return sorted(ev, key=lambda e: e[0])


def build(out_song, out_sfx):
    import pyloudnorm as pyln
    import soundfile as sf
    n = int(round(G.NF / G.FPS * SR))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(G.SONG), "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)
    a = int(round(G.SONG_START * SR))
    mus = y[a:a + n].copy()
    gain = CEIL - A._true_peak_db(mus)
    mus *= 10 ** (gain / 20)
    k = int(.015 * SR); mus[:k] *= np.linspace(0, 1, k)[:, None]
    f = int(.06 * SR); mus[-f:] *= np.linspace(1, 0, f)[:, None]
    ev = events()
    hop, g = .1, np.zeros(len(ev))

    def track(g):
        b = np.zeros(n + SR)
        for (t, x), gg in zip(ev, g):
            i = max(0, int(t * SR)); b[i:i + len(x)] += .30 * 10 ** (gg / 20) * x
        return b[:n]
    s_song = short_term(k_power(mus, SR, hop))
    allow = np.minimum(0, s_song - MARGIN - short_term(k_power(track(g), SR, hop)))
    for i, (t, x) in enumerate(ev):
        j = int(max(0, t) / hop); g[i] = allow[j:j + 30].min() if j < len(allow) else 0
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
    return dict(song_start_s=round(a / SR, 4), gain_db=round(float(gain), 2), sfx_scale=round(k, 2), lufs=round(float(m.integrated_loudness(mix)), 2),
                true_peak=round(float(A._true_peak_db(mix)), 2), song_minus_sfx_min=round(float(np.min(d[9:])), 1),
                sfx_only_lufs=round(float(m.integrated_loudness(np.stack([only, only], 1))), 1))
