"""Sound: one uncut stretch of the owner's song at one constant gain; snow, the coronet and the fire far behind it. Every version is a window
of the same mix.

sound.py               writes build/.../mix_a|b|short.wav, sfx_*.wav (the version without the song), fx_*.wav (what was added)
sound.py mux preview|final  -> build/.../preview_*.mp4  or  edits/private and edits/out"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import plan as P                                        # noqa: E402
from engine2 import audio as A                          # noqa: E402
from engine4.audio4 import SFX_GAIN, SFX_MARGIN_LU, k_power, short_term  # noqa: E402

SR, SLUG = A.SR, "snow-king"
NAME = dict(a=SLUG, b=SLUG + "-b", short=SLUG + "-short")


def crunch(rng, d=.22, k=1.0):
    """snow under a weight: many small grains giving way"""
    n = int(d * SR)
    x = np.zeros(n)
    for _ in range(int(70 * d / .22)):
        i = int(rng.beta(1.3, 2.2) * (n - 400))
        m = int(rng.uniform(60, 380))
        x[i:i + m] += rng.normal(0, 1, m) * np.exp(-np.arange(m) / (m * .25)) * rng.uniform(.2, 1)
    return (A._bp(x, 700, 5200) * .75 + A._bp(x, 180, 700) * .6) * k * .55


def burst(rng, d=.5, n=0):
    """a snow piece falls apart"""
    a = crunch(rng, d, 1.0)
    return a * np.exp(-np.arange(len(a)) / SR * 4)


def knock(rng, heavy=False):
    """packed snow set down on stone: a soft body and the crunch"""
    n = int(.4 * SR)
    t = np.arange(n) / SR
    f = 82 if heavy else 108
    x = np.sin(2 * np.pi * f * t * (1 - .25 * t)) * A._env(n, .003, .17) * .8
    c = crunch(rng, .20 if heavy else .15, .95)
    x[:len(c)] += c
    return x


def ting(rng, f=2350):
    """the golden coronet on a step"""
    n = int(.7 * SR)
    t = np.arange(n) / SR
    return sum(a * np.sin(2 * np.pi * f * q * t) * np.exp(-t * k) for q, a, k in ((1, .5, 9), (2.32, .3, 13), (3.87, .16, 18), (5.2, .08, 25))) * np.minimum(1, t / .001) * .5


def hiss(rng, d=2.4):
    n = int(d * SR)
    u = np.arange(n) / n
    return A._bp(rng.normal(0, 1, n), 2600, 9000) * np.sin(np.pi * u ** .6) ** 1.5 * .16


def swell(rng, d, peak=.8, lo=70, hi=700):
    """air pushed aside"""
    n = int(d * SR)
    u = np.arange(n) / n
    e = np.where(u < peak, (u / peak) ** 2.2, ((1 - u) / (1 - peak)) ** 1.6)
    return A._bp(rng.normal(0, 1, n), lo, hi) * e * .8


def boom(rng, d=2.6, f0=88, f1=30):
    n = int(d * SR)
    return A._sweep_sine(f0, f1, d)[:n] * A._env(n, .006, d * .62, 3.2) + A._lp(rng.normal(0, 1, n), 420) * A._env(n, .004, .5) * .7


def events():
    import state as S
    rng = np.random.default_rng(1912)
    ev = [(P.LIFT - .02, .6 * swell(rng, 1.7, .6, 200, 1800)), (P.OPEN - .8, .8 * swell(rng, 1.5, .55, 200, 2400))]
    for m in P.game()[0]:
        t, big = m["t"], m["i"] >= 20
        ev.append((t - .8 * S.glide(m), (.40 if big else .18) * swell(rng, S.glide(m), .8, 300, 2600)))
        ev.append((t - .02, (1.0 if big else .8) * knock(rng, m["cap"] or big)))
        if m["cap"]:
            ev.append((t - .22, .8 * burst(rng, .6)))
    t0 = P.LAND[21] - .15
    for k in range(1, 8):                               # the coronet jumps from step to step
        u = (k / (6.5 - S.QREST[1])) ** (1 / 1.05)
        if u < 1:
            ev.append((t0 + 4.6 * u, ting(rng, 2350 * (1 + .03 * rng.normal())) * (.95 - .08 * k)))
    ev += [(P.SAC - .02, boom(rng)), (P.KICK(1), .8 * boom(rng, 2.2)), (P.FALL, .8 * boom(rng, 3.4, 80, 24)), (P.MATE - .02, .9 * boom(rng, 4.0, 62, 26))]
    ev += [(46.9, hiss(rng, 2.6)), (48.0, .7 * burst(rng, .9)), (48.9, .8 * knock(rng, False))]
    return ev


def bed(n):
    """only for the version without the song: wind on the mountain, further down the fire"""
    import state as S
    rng = np.random.default_rng(8)
    t = np.arange(n) / SR
    s = np.interp(t, np.arange(0, P.DUR + 1, .25), [S.light(min(v, P.DUR - .01))["sink"] for v in np.arange(0, P.DUR + 1, .25)])
    x = A._bp(rng.normal(0, 1, n), 160, 900) * (1 - .75 * s) * (.6 + .4 * np.sin(2 * np.pi * t / 6.1) * np.sin(2 * np.pi * t / 2.7)) + A._bp(rng.normal(0, 1, n), 60, 300) * (.2 + .6 * s)
    for _ in range(int(n / SR * 16)):
        i = int(rng.uniform(0, n - SR))
        m = int(rng.uniform(40, 260))
        x[i:i + m] += rng.normal(0, 1, m) * np.exp(-np.arange(m) / (m * .2)) * rng.uniform(.3, 2.2) * (.1 + .9 * s[i])
    return x


def track(ev, g, n):
    x = np.zeros(n + SR * 5)
    for (t, s), gg in zip(ev, g):
        A._place(x, s, max(0, t), 10 ** (gg / 20))
    return SFX_GAIN * x[:n]


def fades(x, a, b):
    """only the cut itself is softened; at the end the picture goes out with the sound"""
    x = x[a:b].copy()
    i, o = int((.015 if a == 0 else .04) * SR), int(.60 * SR)
    x[:i] *= np.linspace(0, 1, i)[:, None]
    x[-o:] *= (np.cos(np.linspace(0, np.pi, o)) / 2 + .5)[:, None]
    return x


def build():
    import librosa
    import pyloudnorm as pyln
    import soundfile as sf
    n = int(round(P.DUR * SR))
    y, _ = librosa.load(str(P.SONG), sr=SR, mono=False)
    y = (np.stack([y, y]) if y.ndim == 1 else y).T.astype(np.float64)
    y = np.pad(y, ((0, max(0, n - len(y))), (0, 0)))[:n]
    gain = min(0.0, A.CEIL_DBTP - 2.0 - A._true_peak_db(y))         # one number for the whole song
    mus = y * 10 ** (gain / 20)
    ev, hop = events(), .1
    g = np.zeros(len(ev))
    song = short_term(k_power(mus, SR, hop))
    for _ in range(3):
        allow = np.minimum(0, song - SFX_MARGIN_LU + 1.5 - short_term(k_power(track(ev, g, n), SR, hop)))
        for i, (t, _) in enumerate(ev):
            k = min(len(allow) - 1, int(max(0, t) / hop))
            g[i] += allow[k:k + 30].min()
    sfx, k = track(ev, g, n), 1.0
    while A._true_peak_db(mus + k * sfx[:, None]) > A.CEIL_DBTP - .35 and k > .05:
        k *= .85
    mix = mus + k * sfx[:, None]
    alone = track(ev, np.zeros(len(ev)), n)
    r = bed(n)
    alone = alone + r / r.std() * np.abs(alone).max() * .040
    alone *= 10 ** ((-3 - A._true_peak_db(np.stack([alone, alone], 1))) / 20)
    st = lambda v: np.stack([v, v], 1)
    for name, (a, b, _, _) in P.VERSIONS.items():
        a, b = int(round(a / P.FPS * SR)), int(round(b / P.FPS * SR))
        sf.write(str(P.BUILD / f"mix_{name}.wav"), fades(mix, a, b).astype(np.float32), SR, subtype="PCM_24")
        sf.write(str(P.BUILD / f"fx_{name}.wav"), fades(st(k * sfx), a, b).astype(np.float32), SR, subtype="FLOAT")
        sf.write(str(P.BUILD / f"sfx_{name}.wav"), fades(st(alone), a, b).astype(np.float32), SR, subtype="PCM_24")
    m = song - short_term(k_power(k * sfx, SR, hop))
    print(dict(seconds=round(P.DUR, 3), song_gain_db=round(float(gain), 2), lufs=round(pyln.Meter(SR).integrated_loudness(mix), 2), true_peak=round(float(A._true_peak_db(mix)), 2), sfx_scale=round(k, 2), song_minus_sfx_lu_min=round(float(m[9:].min()), 1), events=len(ev)))


def mux(v, wav, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / v), "-i", str(P.BUILD / wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", str(out)], check=True)


if __name__ == "__main__":
    if "mux" in sys.argv:
        mode = sys.argv[2]
        for v in sys.argv[3:] or list(P.VERSIONS):
            f = f"{mode}_{v}_v.mp4"
            if mode == "preview":
                mux(f, f"mix_{v}.wav", P.BUILD / f"preview_{v}.mp4")
            else:
                mux(f, f"mix_{v}.wav", P.ROOT / f"edits/private/{NAME[v]}.mp4")
                mux(f, f"sfx_{v}.wav", P.ROOT / f"edits/out/{NAME[v]}_sfx.mp4")
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / f), "-c", "copy", "-an", "-movflags", "+faststart", str(P.ROOT / f"edits/out/{NAME[v]}_silent.mp4")], check=True)
    else:
        build()
