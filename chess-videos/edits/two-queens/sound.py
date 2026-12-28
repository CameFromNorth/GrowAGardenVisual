"""Sound: one unbroken stretch of the owner's song at one constant gain (only 15 ms in and the last .7 s fade); stone, water and rain far behind it.

sound.py              writes build/.../mix.wav and sfx.wav
sound.py mux preview  -> build/.../preview.mp4        sound.py finals  -> edits/private and edits/out"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import plan as P                                        # noqa: E402
from engine2 import audio as A                          # noqa: E402
from engine4.audio4 import SFX_GAIN, SFX_MARGIN_LU, k_power, short_term  # noqa: E402

SR, SLUG = A.SR, "two-queens"
FADE_IN, FADE_OUT = .015, .70


def drop(rng, f=1100, d=.16):
    """a drop into shallow water: a short rising bubble"""
    t = np.arange(int(d * SR)) / SR
    ph = 2 * np.pi * np.cumsum(f * (1 + 1.6 * t / d)) / SR
    return np.sin(ph) * np.exp(-t * 34) * np.minimum(1, t / .002) * .5


def splash(rng, d=.5, k=1.0):
    n = int(d * SR)
    t = np.arange(n) / SR
    x = A._bp(rng.normal(0, 1, n), 700, 5200) * np.exp(-t * 11) * np.minimum(1, t / .006) * .5
    for _ in range(7):
        i = int(rng.uniform(.03, .28) * SR)
        q = drop(rng, rng.uniform(700, 1900)) * rng.uniform(.15, .4)
        m = min(len(q), n - i)
        x[i:i + m] += q[:m]
    return x * k


def glide(rng, d=.3):
    """a foot sliding on wet stone"""
    n = int(d * SR)
    u = np.arange(n) / n
    return A._bp(rng.normal(0, 1, n), 500, 2600) * np.sin(np.pi * u) ** 1.5 * .10


def whoosh(rng, d=.5, peak=.75):
    n = int(d * SR)
    u = np.arange(n) / n
    e = np.where(u < peak, (u / peak) ** 2.6, ((1 - u) / (1 - peak)) ** 1.8)
    x = rng.normal(0, 1, n)
    return (A._bp(x, 120, 800) * .8 + A._bp(x, 900, 3400) * .25 * e) * e * .45


def events():
    rng = np.random.default_rng(45)
    ev = []
    for m in P.game()[0]:
        t = m["t"]
        big = m["piece"] in "Qq" and m["i"] >= 34
        ev.append((t - .30, glide(rng, .32)))
        ev.append((t, (1.0 if big else .8) * A.s_tock(rng, m["cap"])))
        if m["cap"]:
            ev.append((t, .22 * A.s_impact(rng, 1.0)))
        if big or m["cap"]:
            ev.append((t + .01, splash(rng, .4, .45)))
    T = P.t_of
    ev += [(T(P.FALL) - .02, .5 * whoosh(rng, .56, .9)), (T(P.FALL) + .54, 1.0 * A.s_impact(rng, 1.0)), (T(P.FALL) + .54, A.s_tock(rng, True)), (T(P.FALL) + .55, splash(rng, .8, 1.0)), (T(P.FALL) + .80, .35 * A.s_tock(rng))]
    ev += [(T(P.MATE) - .36, .7 * whoosh(rng, .38, .93)), (T(P.MATE), .9 * A.s_impact(rng, 1.0)), (T(P.MATE) + .01, splash(rng, .7, .8))]
    ev += [(T(b), .30 * drop(rng, rng.uniform(800, 1700))) for b in (92.9, 93.7, 94.3, 95.2, 109.2, 110.1)]
    return ev


def bed(n):
    """steady rain, for the version without the song; it thins out where the rain in the picture does"""
    rng = np.random.default_rng(8)
    x = A._bp(rng.normal(0, 1, n), 900, 7000) * .5 + A._bp(rng.normal(0, 1, n), 250, 900) * .25
    b = P.b_of(np.arange(n) / SR)
    s = lambda u: np.clip(u, 0, 1) ** 2 * (3 - 2 * np.clip(u, 0, 1))
    e = (.45 + .55 * s((b - 31) / 1)) * (1 - .8 * s((b - 92.6) / .8) * (1 - s((b - 95.8) / .3)) - .9 * s((b - 100.9) / .35) * (1 - s((b - 119.8) / .3)))
    for _ in range(int(n / SR * 26)):
        i = int(rng.uniform(0, n - SR))
        q = drop(rng, rng.uniform(1500, 4200), .05) * rng.uniform(.05, .3)
        x[i:i + len(q)] += q
    return x * e


def track(ev, g, n):
    x = np.zeros(n + SR * 2)
    for (t, s), gg in zip(ev, g):
        A._place(x, s, max(0, t), 10 ** (gg / 20))
    return SFX_GAIN * x[:n]


def build():
    import librosa
    import pyloudnorm as pyln
    import soundfile as sf
    n = int(round(P.DUR * SR))
    y, _ = librosa.load(str(P.SONG), sr=SR, mono=False)
    y = (np.stack([y, y]) if y.ndim == 1 else y).T.astype(np.float64)
    a = int(round(P.SONG_T0 * SR))
    y = y[a:a + n].copy()
    assert len(y) == n
    gain = min(0.0, A.CEIL_DBTP - 2.2 - A._true_peak_db(y))         # one number for the whole stretch
    mus = y * 10 ** (gain / 20)
    i, o = int(FADE_IN * SR), int(FADE_OUT * SR)
    mus[:i] *= np.linspace(0, 1, i)[:, None]
    mus[-o:] *= (np.cos(np.linspace(0, np.pi, o)) / 2 + .5)[:, None]
    ev, hop = events(), .1
    g = np.zeros(len(ev))
    song = short_term(k_power(mus, SR, hop))
    for _ in range(3):
        allow = np.minimum(0, song - SFX_MARGIN_LU + 1.5 - short_term(k_power(track(ev, g, n), SR, hop)))
        for i, (t, _) in enumerate(ev):
            k = min(len(allow) - 1, int(max(0, t) / hop))
            g[i] += allow[k:k + 30].min()
    sfx = track(ev, g, n)
    k = 1.0
    while A._true_peak_db(mus + k * sfx[:, None]) > A.CEIL_DBTP - .30 and k > .05:
        k *= .85
    mix = mus + k * sfx[:, None]
    sf.write(str(P.BUILD / "mix.wav"), mix.astype(np.float32), SR, subtype="PCM_24")
    sf.write(str(P.BUILD / "sfx_in_mix.wav"), np.stack([k * sfx] * 2, 1).astype(np.float32), SR, subtype="FLOAT")
    alone = track(ev, np.zeros(len(ev)), n)
    r = bed(n)
    alone = alone + r * np.abs(alone).max() * .10 / np.abs(r).std() * .35
    alone[-o:] *= np.cos(np.linspace(0, np.pi, o)) / 2 + .5
    alone *= 10 ** ((-3 - A._true_peak_db(np.stack([alone, alone], 1))) / 20)
    sf.write(str(P.BUILD / "sfx.wav"), np.stack([alone, alone], 1).astype(np.float32), SR, subtype="PCM_24")
    m = song - short_term(k_power(k * sfx, SR, hop))
    print(dict(seconds=round(P.DUR, 3), song_from=round(P.SONG_T0, 3), song_gain_db=round(float(gain), 2), lufs=round(pyln.Meter(SR).integrated_loudness(mix), 2), true_peak=round(float(A._true_peak_db(mix)), 2), sfx_scale=round(k, 2),
               song_minus_sfx_lu_min=round(float(m[9:].min()), 1), events=len(ev)))


def mux(wav, out, v):
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / v), "-i", str(P.BUILD / wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", str(out)], check=True)


if __name__ == "__main__":
    if "mux" in sys.argv:
        mux("mix.wav", P.BUILD / "preview.mp4", "preview_v.mp4")
    elif "finals" in sys.argv:
        mux("mix.wav", P.ROOT / f"edits/private/{SLUG}.mp4", "final_v.mp4")
        mux("sfx.wav", P.ROOT / f"edits/out/{SLUG}_sfx.mp4", "final_v.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / "final_v.mp4"), "-c", "copy", "-an", "-movflags", "+faststart", str(P.ROOT / f"edits/out/{SLUG}_silent.mp4")], check=True)
    else:
        build()
