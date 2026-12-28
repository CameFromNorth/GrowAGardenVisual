"""One uncut stretch of the song at one constant gain; wood, embers and falling board at least 14 LU behind it (method of edits/fischer-13/sound.py).
sound.py            -> build/.../mix.wav, sfx.wav          sound.py finals  -> edits/private and edits/out"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import plan as P                                        # noqa: E402
from engine2 import audio as A                          # noqa: E402
from engine4.audio4 import SFX_GAIN, SFX_MARGIN_LU, k_power, short_term  # noqa: E402

SR = A.SR
FADE_IN, FADE_OUT = .012, .10


def crackle(rng, d, rate0, rate1):
    """embers: more and more small snaps"""
    n = int(d * SR)
    x, t = np.zeros(n + 2000), 0.0
    while t < d:
        k = int(t * SR)
        m = int(rng.uniform(60, 420))
        x[k:k + m] += rng.normal(0, 1, m)[:len(x) - k] * np.exp(-np.arange(m) / (m / 5)) * rng.uniform(.1, .8)
        t += rng.exponential(1 / (rate0 + (rate1 - rate0) * (t / d) ** 2))
    return A._bp(x[:n], 900, 9000) * .8


def crumble(rng, d=1.5):
    """the ring falls: a low roll and planks that knock"""
    n = int(d * SR)
    t = np.arange(n) / SR
    x = A._bp(rng.normal(0, 1, n), 45, 260) * np.exp(-t * 2.2) * 1.3 + A._bp(rng.normal(0, 1, n), 500, 4200) * np.exp(-t * 5) * .30
    for _ in range(16):
        A._place(x, A.s_tock(rng, True), rng.uniform(.03, d * .55) ** 1.2, .28)
    return x[:n]


def events():
    rng = np.random.default_rng(5)
    ev = []
    for m, l in zip(P.GAME, P.LAND):
        t = P.t_of(l)
        ev.append((t, .9 * A.s_tock(rng, bool(m["cap"] or m["check"]))))
        if m["cap"] or m["check"]:
            ev.append((t, (.5 if m["cap"] else .3) * A.s_impact(rng, 1.0)))
    for b in P.BURN:
        t = P.t_of(b)
        ev += [(t - 5 * P.BEAT, crackle(rng, 5 * P.BEAT, 10, 90)), (t, 1.0 * A.s_impact(rng, 1.0)), (t, crumble(rng))]
    t = P.t_of(P.REBUILD)
    ev += [(t + .10 + .055 * k, (.25 + .02 * k) * A.s_tock(rng)) for k in range(15)]
    return [(max(0, t), x) for t, x in ev if t < P.DUR - .02]


def track(ev, g, n):
    x = np.zeros(n + SR * 3)
    for (t, s), gg in zip(ev, g):
        A._place(x, s, t, 10 ** (gg / 20))
    return SFX_GAIN * x[:n]


def build():
    import librosa
    import pyloudnorm as pyln
    import soundfile as sf
    n = int(round(P.DUR * SR))
    y, _ = librosa.load(str(P.SONG), sr=SR, mono=False, offset=P.SONG_IN, duration=P.DUR + .5)
    y = (np.stack([y, y]) if y.ndim == 1 else y).T[:n].astype(np.float64)
    gain = A.CEIL_DBTP - 2.2 - A._true_peak_db(y)       # one number for the whole song
    mus = y * 10 ** (gain / 20)
    a, f = int(FADE_IN * SR), int(FADE_OUT * SR)
    mus[:a] *= np.linspace(0, 1, a)[:, None]
    mus[-f:] *= (np.cos(np.linspace(0, np.pi, f)) * .5 + .5)[:, None]
    ev, hop = events(), .1
    g = np.zeros(len(ev))
    song = short_term(k_power(mus, SR, hop))
    for _ in range(3):
        allow = np.minimum(0, song - SFX_MARGIN_LU - 1.2 - short_term(k_power(track(ev, g, n), SR, hop)))
        for i, (t, _) in enumerate(ev):
            k = min(len(allow) - 1, int(t / hop))
            g[i] += allow[k:k + 30].min()
    sfx, k = track(ev, g, n), 1.0
    while A._true_peak_db(mus + k * sfx[:, None]) > A.CEIL_DBTP - .85 and k > .05:
        k *= .85
    mix = mus + k * sfx[:, None]
    sf.write(str(P.BUILD / "mix.wav"), mix.astype(np.float32), SR, subtype="PCM_24")
    alone = track(ev, np.zeros(len(ev)), n)
    alone *= 10 ** ((-3 - A._true_peak_db(np.stack([alone, alone], 1))) / 20)
    sf.write(str(P.BUILD / "sfx.wav"), np.stack([alone, alone], 1).astype(np.float32), SR, subtype="PCM_24")
    m = song - short_term(k_power(k * sfx, SR, hop))
    print(dict(song_from=round(P.SONG_IN, 3), seconds=round(P.DUR, 3), song_gain_db=round(float(gain), 2), lufs=round(pyln.Meter(SR).integrated_loudness(mix), 2),
               true_peak=round(float(A._true_peak_db(mix)), 2), sfx_scale=round(k, 2), song_minus_sfx_lu_min=round(float(m[9:].min()), 1), events=len(ev)))


def mux(wav, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / "film.mp4"), "-i", str(P.BUILD / wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", str(out)], check=True)


if __name__ == "__main__":
    build()
    if "finals" in sys.argv:
        mux("mix.wav", P.ROOT / f"edits/private/{P.SLUG}.mp4")
        mux("sfx.wav", P.ROOT / f"edits/out/{P.SLUG}_sfx.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / "film.mp4"), "-c", "copy", "-an", "-movflags", "+faststart", str(P.ROOT / f"edits/out/{P.SLUG}_silent.mp4")], check=True)
