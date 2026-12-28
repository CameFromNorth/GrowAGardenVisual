"""Sound: one unbroken stretch of the song at one constant gain; piece sounds and blows at least 14 LU behind it (rules of edits/fischer-13).
Writes build/.../mix.wav and sfx.wav, then the three files."""
import subprocess
import sys

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf

import plan as P

sys.path.append(str(P.ROOT))
from engine2 import audio as A                          # noqa: E402
from engine4.audio4 import SFX_GAIN, SFX_MARGIN_LU, k_power, short_term  # noqa: E402

SR = A.SR


def whoosh(rng, d=.55, peak=.6):
    n = int(d * SR)
    u = np.arange(n) / n
    e = np.where(u < peak, (u / peak) ** 2.6, ((1 - u) / (1 - peak)) ** 1.8)
    x = rng.normal(0, 1, n)
    return (A._bp(x, 140, 900) * .8 + A._bp(x, 900, 3800) * .28 * e) * e * .5


def events():
    rng = np.random.default_rng(11)
    ev = []
    for b0, _, col, bd, ms in P.sections():
        bd = bd.copy()
        for bt, m, _ in ms:
            t, cap = P.t_of(bt), bd.is_capture(m)
            bd.push(m)
            if bt == 0 or bd.is_checkmate():
                ev += [(t, (1.0 if bt == 0 else .8) * A.s_impact(rng, 1.0)), (t, .9 * A.s_tock(rng, True))]
            elif cap or bd.is_check():
                ev += [(t, .4 * A.s_impact(rng, 1.0)), (t, .9 * A.s_tock(rng, True))]
            else:
                ev.append((t, .9 * A.s_tock(rng)))
        if col or b0 == P.END or b0 == P.CUT:
            ev.append((P.t_of(b0) - .55 * .6, whoosh(rng)))
    ev.append((P.t_of(P.END), .6 * A.s_impact(rng, 1.0)))
    return ev


def track(ev, g, n):
    x = np.zeros(n + SR * 2)
    for (t, s), gg in zip(ev, g):
        A._place(x, s, max(0, t), 10 ** (gg / 20))
    return SFX_GAIN * x[:n]


def build():
    n = int(round(P.DUR * SR))
    y, _ = librosa.load(str(P.SONG), sr=SR, mono=False, offset=P.SONG_IN, duration=P.DUR + .5)
    y = (np.stack([y, y]) if y.ndim == 1 else y).T[:n].astype(np.float64)
    gain = A.CEIL_DBTP - 2.2 - A._true_peak_db(y)       # one number for the whole song
    mus = y * 10 ** (gain / 20)
    a, f = int(.015 * SR), int(.12 * SR)
    mus[:a] *= np.linspace(0, 1, a)[:, None]
    mus[-f:] *= (np.cos(np.linspace(0, np.pi, f)) * .5 + .5)[:, None]
    ev, hop = events(), .1
    g = np.zeros(len(ev))
    song = short_term(k_power(mus, SR, hop))
    for _ in range(3):
        allow = np.minimum(0, song - SFX_MARGIN_LU - 1.2 - short_term(k_power(track(ev, g, n), SR, hop)))
        for i, (t, _) in enumerate(ev):
            k = min(len(allow) - 1, int(max(0, t) / hop))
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
    print(dict(song_from=round(P.SONG_IN, 3), song_gain_db=round(float(gain), 2), lufs=round(pyln.Meter(SR).integrated_loudness(mix), 2),
               true_peak=round(float(A._true_peak_db(mix)), 2), sfx_scale=round(k, 2), song_minus_sfx_lu_min=round(float(m[9:].min()), 1), events=len(ev)))


if __name__ == "__main__":
    build()
    (P.ROOT / "edits/private").mkdir(exist_ok=True)
    (P.ROOT / "edits/out").mkdir(exist_ok=True)
    for wav, dst in (("mix.wav", f"edits/private/{P.SLUG}.mp4"), ("sfx.wav", f"edits/out/{P.SLUG}_sfx.mp4")):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / "film.mp4"), "-i", str(P.BUILD / wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-ar", "48000",
                        "-b:a", "320k", "-movflags", "+faststart", str(P.ROOT / dst)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / "film.mp4"), "-c", "copy", "-an", "-movflags", "+faststart", str(P.ROOT / f"edits/out/{P.SLUG}_silent.mp4")], check=True)
