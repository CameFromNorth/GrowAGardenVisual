"""The song: one unbroken stretch (beats 76 to 161.5) at one constant gain.  Far behind it our own stadium: the kick of the ball, tackles in
the grass, a crowd that breathes in and out, the whistle, one heartbeat, the net.  Nothing of ours sounds in the last 0.6 s before the goal.
Everything besides the song is synthesized here."""
import subprocess
import sys

import numpy as np

import plan as P

sys.path.insert(0, str(P.ROOT))
from engine2 import audio as A                          # noqa: E402  (mix helpers only)
from engine4.audio4 import k_power, short_term          # noqa: E402

SR = A.SR
CEIL = -2.5                                             # dBTP before AAC
MARGIN = 16.0                                           # LU the sounds stay behind the song
STILL = P.T(P.DROP) - .60


def tone(d):
    return np.arange(int(d * SR)) / SR


def bp(x, lo, hi):
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)


def kick(r, k=1.0):
    """boot on ball"""
    t = tone(.20)
    return k * (.9 * np.sin(2 * np.pi * (92 + 90 * np.exp(-t * 60)) * t) * np.exp(-t * 32) + .7 * bp(r.normal(size=len(t)), 700, 3200) * np.exp(-t * 170) + .25 * np.sin(2 * np.pi * 420 * t) * np.exp(-t * 80))


def tackle(r):
    """studs through wet grass"""
    t = tone(.34)
    x = bp(r.normal(size=len(t)), 900, 6500)
    return .75 * x * np.exp(-((t - .05) / .05) ** 2) + .35 * x * np.exp(-t * 16)


def crowd(r, d, shape):
    """thousands of voices: noise in the ranges of vowels, slowly wandering"""
    t = tone(d)
    x = r.normal(size=len(t))
    n = sum(g * bp(x, a, b) for a, b, g in ((220, 480, 1.0), (560, 980, .9), (1300, 2100, .45), (2600, 3600, .16)))
    w = np.interp(t, np.linspace(0, d, int(d * 7) + 2), r.uniform(.75, 1.25, int(d * 7) + 2))
    return .9 * n * w * shape(t / d)


def whistle(d=.32):
    t = tone(d)
    f = 2850 + 60 * np.sin(2 * np.pi * 38 * t)
    a = (1 + .55 * np.sin(2 * np.pi * 38 * t)) * np.minimum(1, t / .012) * np.minimum(1, (d - t) / .03)
    p = 2 * np.pi * np.cumsum(f) / SR
    return .42 * a * (np.sin(p) + .35 * np.sin(1.052 * p) + .12 * np.sin(2 * p))


def hit(k=1.0, d=.9):
    t = tone(d)
    return k * 1.2 * np.sin(2 * np.pi * (42 + 80 * np.exp(-t * 20)) * t) * np.exp(-t * 5.5)


def heart():
    t = tone(.5)
    g = lambda x, a: a * np.sin(2 * np.pi * (48 + 26 * np.exp(-np.maximum(0, t - x) * 40)) * (t - x)) * np.exp(-np.maximum(0, t - x) * 24) * (t >= x)
    return 1.3 * (g(0, 1.0) + g(.17, .7))


def air(r, d=.5, up=True):
    t = tone(d)
    x = r.normal(size=len(t))
    k = t / d
    m = k if up else 1 - k
    return (bp(x, 200, 800) * (1 - m) + bp(x, 800, 3800) * m) * np.sin(np.pi * k) ** 2


def suck(r, d=.45):
    """sound runs backwards: time stops"""
    t = tone(d)
    return bp(r.normal(size=len(t)), 500, 5000) * (t / d) ** 4 * .9


def net(r):
    """cord catching a ball: a soft slap, then many small rubs"""
    t = tone(.9)
    x = r.normal(size=len(t))
    y = 1.1 * bp(x, 350, 1500) * np.exp(-t * 26)
    y += .5 * bp(x, 2500, 9000) * np.exp(-((t - .06) / .07) ** 2) + .25 * bp(x, 2500, 9000) * np.exp(-t * 6) * (1 + np.sin(2 * np.pi * 23 * t)) / 2
    return y


def wood(r, k=1.0):
    t = tone(.25)
    return k * (.8 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 34) + .5 * np.sin(2 * np.pi * 505 * t) * np.exp(-t * 60) + .4 * bp(r.normal(size=len(t)), 500, 2400) * np.exp(-t * 110))


def shimmer(r, d=.9):
    t = tone(d)
    return .16 * sum(np.sin(2 * np.pi * f * t + p) for f, p in ((880, 0), (1320, 1), (1767, 2), (2640, 3))) * np.exp(-t * 4.5) * np.minimum(1, t / .02) * np.minimum(1, (d - t) / .05) + .2 * air(r, d, True)


def events():
    r = np.random.default_rng(37)
    _, plies, _ = P.load()
    T = P.T
    up = lambda x: np.sin(np.pi * np.clip(x, 0, 1)) ** 1.2
    swell = lambda x: np.clip(x / .75, 0, 1) ** 2 * np.clip((1 - x) / .25, 0, 1)
    roar = lambda x: np.minimum(1, x / .02) * np.exp(-x * 2.0) * np.clip((1 - x) / .2, 0, 1)
    flat = lambda x: np.minimum(1, x / .04) * np.minimum(1, (1 - x) / .06)
    ev = [(T(76), hit(.8)), (T(78) - .16, air(r, .34)), (T(78), kick(r, .8)), (T(80) - .24, air(r, .42, False)), (T(80) - .02, whistle(.30)),
          (T(80), .30 * crowd(r, (124 - 80) * P.BEAT, flat)), (T(110.4), air(r, .5)), (T(111), hit(.5)),
          (T(122.7), .8 * crowd(r, 1.6, swell)), (T(124), hit(.9)), (T(124), .55 * crowd(r, 1.4, roar)), (T(126), hit(.9)), (T(126), .6 * crowd(r, 1.4, roar)), (T(126.6), .8 * crowd(r, .92, swell)),
          (T(128) - .45, suck(r)), (T(128), hit(1.2)), (T(130), shimmer(r)), (T(P.LINES) - .3, air(r, .5)), (T(133.5) - .3, suck(r, .3)), (T(133.5), hit(.7)),
          (T(133.5), .45 * crowd(r, (141 - 133.5) * P.BEAT, lambda x: (.4 + .6 * x) * flat(x))),
          (T(142.12), heart()), (T(144), net(r)), (T(144), hit(1.3)), (T(144) + .02, 1.5 * crowd(r, 3.6, roar)), (T(P.MATE) - .1, air(r, .3)),
          (T(150) - .27, air(r, .3, False)), (T(150), whistle(.20)), (T(150.5), whistle(.20)), (T(151), whistle(.62)), (T(150.3) + .36, wood(r, 1.2)),
          (T(153), air(r, .3)), (T(156.5) - .1, air(r, .3)), (T(156.5), hit(.8)), (T(156.6), .35 * crowd(r, 3.2, up))]
    ev += [(T(131.4 + .25 * i), shimmer(r, .4) * .7) for i in range(4)] + [(T(132.35), shimmer(r))]
    ev += [(T(b), wood(r, .6)) for b in (146, 146.25, 146.5, 146.75)]
    for p in plies:
        i = p["i"]
        if i == 74:                                     # his shot: the kick when he sets off
            ev.append((T(P.BOOT), kick(r, 1.3)))
            continue
        soft = .55 if i < 34 else .8
        ev.append((p["t"], kick(r, soft * (1.0 if p["white"] else .85))))
        if p["cap"]:
            ev.append((p["t"] - .03, .7 * tackle(r)))
        if i in (65, 66, 68, 70, 72):
            ev.append((p["t"], hit({65: .8, 72: 1.2}.get(i, .8))))
    ev = sorted(ev, key=lambda e: e[0])
    out = []
    for t, x in ev:                                     # 0.6 s of nothing before the goal
        if t < STILL < t + len(x) / SR:
            n = int((STILL - t) * SR)
            x = x[:n].copy()
            f = min(n, int(.06 * SR))
            x[-f:] *= np.linspace(1, 0, f)
        assert not STILL <= t < T(P.DROP) - 1e-6
        out.append((t, x))
    return out


def build(out_song, out_sfx):
    import pyloudnorm as pyln
    import soundfile as sf
    n = int(round(P.NF / P.FPS * SR))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(P.SONG), "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)
    i0 = int(round(P.S_IN * SR))
    mus = y[i0:i0 + n].copy()
    assert len(mus) == n
    gain = CEIL - A._true_peak_db(mus)
    mus *= 10 ** (gain / 20)
    f = int(.05 * SR)
    mus[-f:] *= np.linspace(1, 0, f)[:, None]
    f = int(.0008 * SR)
    mus[:f] *= np.linspace(0, 1, f)[:, None]
    ev = events()
    hop, g = .1, np.zeros(len(ev))

    def track(g):
        b = np.zeros(n + 60 * SR)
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
    while A._true_peak_db(mus + k * fx[:, None]) > CEIL + .7 and k > .05:
        k *= .85
    mix = mus + k * fx[:, None]
    sf.write(str(out_song), mix.astype(np.float32), SR, subtype="PCM_24")
    only = track(np.zeros(len(ev)))
    m = pyln.Meter(SR)
    lim = 10 ** (-2.2 / 20)                             # our own sounds alone: peaks rounded off, about -18 LUFS
    lo, hi = 0.0, 40.0
    for _ in range(18):
        q = (lo + hi) / 2
        x = lim * np.tanh(only * 10 ** (q / 20) / lim)
        lo, hi = (q, hi) if m.integrated_loudness(np.stack([x, x], 1)) < -18 else (lo, q)
    only = lim * np.tanh(only * 10 ** (min(lo, 24) / 20) / lim)
    pk = A._true_peak_db(np.stack([only, only], 1))
    if pk > -1.6:
        only *= 10 ** ((-1.6 - pk) / 20)
    sf.write(str(out_sfx), np.stack([only, only], 1).astype(np.float32), SR, subtype="PCM_24")
    d = s_song - short_term(k_power(k * fx, SR, hop))
    return dict(song_start_s=round(P.S_IN, 3), gain_db=round(float(gain), 2), sfx_scale=round(k, 2), lufs=round(float(m.integrated_loudness(mix)), 2), true_peak=round(float(A._true_peak_db(mix)), 2),
                song_minus_sfx_min=round(float(np.min(d[30:])), 1), sfx_only_lufs=round(float(m.integrated_loudness(np.stack([only, only], 1))), 1))


if __name__ == "__main__":
    b = P.ROOT / "build/edits/stoppage-time"
    print(build(b / "song.wav", b / "sfx.wav"))
