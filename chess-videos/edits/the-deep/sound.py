"""Sound: one uncut stretch of the owner's song at one constant gain; stone on stone, water and bubbles far behind it. Every version is a window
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

SR, SLUG = A.SR, "the-deep"
NAME = dict(a=SLUG, b=SLUG + "-b", short=SLUG + "-short")


def bubble(rng, f=700, d=.09):
    """one bubble: a short tone that rises as it shrinks"""
    t = np.arange(int(d * SR)) / SR
    ph = 2 * np.pi * np.cumsum(f * (1 + .9 * (t / d) ** 1.5)) / SR
    return np.sin(ph) * np.exp(-t * 42) * np.minimum(1, t / .003) * .5


def burst(rng, d=.9, n=30, lo=350, hi=1500):
    x = np.zeros(int((d + .3) * SR))
    for _ in range(n):
        i = int(min(d, rng.exponential(d * .33)) * SR)
        q = bubble(rng, rng.uniform(lo, hi), rng.uniform(.04, .11)) * rng.uniform(.12, .5)
        x[i:i + len(q)] += q
    return x


def knock(rng, heavy=False):
    """stone set down on stone, heard under water: the top is gone, the body stays longer"""
    n = int(.6 * SR)
    t = np.arange(n) / SR
    f = 74 if heavy else 96
    x = np.sin(2 * np.pi * f * t * (1 - .2 * t)) * A._env(n, .003, .30) + .6 * np.sin(2 * np.pi * f * 2.76 * t) * A._env(n, .002, .10)
    return x * .8 + A._lp(rng.normal(0, 1, n), 1100) * A._env(n, .002, .05) * .8


def swell(rng, d, peak=.8, lo=70, hi=700):
    """water pushed aside"""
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
    ev = [(P.LIFT - .02, .8 * swell(rng, 1.9, .55)), (P.LIFT, .7 * burst(rng, 1.7, 60)), (P.OPEN - .8, .8 * swell(rng, 1.5, .55, 200, 2400)), (P.OPEN, .8 * burst(rng, 1.4, 70, 500, 2200))]
    for m in P.game()[0]:
        t, big = m["t"], m["i"] >= 20
        ev.append((t - .8 * S.glide(m), (.5 if big else .22) * swell(rng, S.glide(m), .8)))
        ev.append((t - .02, (1.0 if big else .75) * knock(rng, m["cap"] or big)))
        if m["cap"]:
            ev.append((t - .25, .8 * burst(rng, .7, 26)))
        if big:
            ev.append((t, .35 * burst(rng, .5, 9)))
    ev += [(P.SAC - .02, boom(rng)), (P.SAC, burst(rng, 1.6, 70)), (P.KICK(1), .8 * boom(rng, 2.2)), (P.FALL, .8 * boom(rng, 3.4, 80, 24)), (P.MATE - .02, .9 * boom(rng, 4.0, 62, 26)), (P.MATE + .9, .5 * boom(rng, 2.5, 50, 28))]
    return ev


def bed(n):
    """the sea, only for the version without the song: a low hum that grows heavier with depth, single bubbles near the surface"""
    import state as S
    rng = np.random.default_rng(8)
    t = np.arange(n) / SR
    s = np.interp(t, np.arange(0, P.DUR + 1, .25), [S.light(min(v, P.DUR - .01))["sink"] for v in np.arange(0, P.DUR + 1, .25)])
    x = A._bp(rng.normal(0, 1, n), 40, 180) * (.35 + .65 * s) + A._bp(rng.normal(0, 1, n), 180, 900) * .30 * (1 - .8 * s) * (1 + .4 * np.sin(2 * np.pi * t / 7.3))
    for _ in range(int(n / SR * 5)):
        i = int(rng.uniform(0, n - SR))
        q = bubble(rng, rng.uniform(500, 1900)) * rng.uniform(.05, .35) * (1 - .75 * s[i])
        x[i:i + len(q)] += q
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
