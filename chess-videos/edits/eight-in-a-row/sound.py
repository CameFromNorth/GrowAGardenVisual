"""Sound: one unbroken stretch of the owner's song at one constant gain; piece and air sounds at least 14 LU behind it.

sound.py            writes build/.../mix.wav and sfx.wav
sound.py finals     muxes both with full_v.mp4 -> edits/private and edits/out"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import plan as P                                        # noqa: E402
from engine2 import audio as A                          # noqa: E402
from engine4.audio4 import SFX_GAIN, SFX_MARGIN_LU, k_power, short_term  # noqa: E402

SR = A.SR
FADE_IN, FADE_OUT = .015, .12
SLUG = "eight-in-a-row"
GAIN = -5.55                                            # dB, one number for the whole stretch, as in stoppage-time


def whoosh(rng, d=.62, peak=.55):
    """air of a dive: a low swell that is loudest at the cut"""
    n = int(d * SR)
    u = np.arange(n) / n
    e = np.where(u < peak, (u / peak) ** 2.6, ((1 - u) / (1 - peak)) ** 1.8)
    x = rng.normal(0, 1, n)
    return (A._bp(x, 140, 900) * .8 + A._bp(x, 900, 3800) * .28 * e) * e * .5


def ball(rng, k=1.0):
    """boot on ball"""
    t = np.arange(int(.20 * SR)) / SR
    return k * (.9 * np.sin(2 * np.pi * (92 + 90 * np.exp(-t * 60)) * t) * np.exp(-t * 32) + .6 * A._bp(rng.normal(size=len(t)), 700, 3200) * np.exp(-t * 170))


def net(rng):
    t = np.arange(int(.5 * SR)) / SR
    return .5 * A._bp(rng.normal(size=len(t)), 500, 4200) * np.exp(-((t - .05) / .06) ** 2) + .25 * A._bp(rng.normal(size=len(t)), 300, 1500) * np.exp(-t * 9)


def events():
    rng = np.random.default_rng(11)
    ev = [(P.t_of(P.FALL + .42), .8 * A.s_impact(rng, 1.0))] + [(P.t_of(94.95 + .10 * k), .35 * A.s_tock(rng)) for k in range(5)] + [(P.t_of(95.55), .7 * A.s_tock(rng, True))]
    for m in P.moves():
        t = m["t"]
        if m["ply"] == 63:
            ev += [(t, 1.0 * A.s_impact(rng, 1.0)), (t, 1.0 * A.s_tock(rng, True))]
        elif m["takes"]:
            ev += [(t, .40 * A.s_impact(rng, 1.0)), (t, .8 * A.s_tock(rng, True))]
        else:
            ev.append((t, (.9 if m["ply"] % 2 or m["ply"] < 34 else .55) * A.s_tock(rng)))
        if m["san"] == "O-O":
            ev.append((t + .05, .5 * A.s_tock(rng)))
    ev += [(P.t_of(b) - .34, .7 * whoosh(rng)) for b in (91, 94, 109, 112, 138, 144, 152)]
    f0 = int(np.ceil(P.f_of(P.VOLLEY[0]) - 1e-6)) / P.FPS
    ev += [(f0, ball(rng, .8)), (f0 + 24 / 30, ball(rng)), (f0 + 54 / 30, net(rng))]        # the two strikes and the net of the insert
    return [(t, x) for t, x in ev if 0 <= t < P.DUR - .02]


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
    y, _ = librosa.load(str(P.SONG), sr=SR, mono=False, offset=P.SONG_IN, duration=P.DUR + .5)
    y = (np.stack([y, y]) if y.ndim == 1 else y).T[:n].astype(np.float64)
    gain = GAIN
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
            k = min(len(allow) - 1, int(max(0, t) / hop))
            g[i] += allow[k:k + 30].min()
    k, lim = 1.0, 10 ** ((A.CEIL_DBTP - .22) / 20)
    from scipy.signal import resample_poly
    for _ in range(60):                                 # only the sounds that meet a peak of the song step back
        sfx = track(ev, g, n)
        pk = np.abs(resample_poly(mus + sfx[:, None], 4, 1, axis=0)).max(1)
        bad = np.unique(np.where(pk > lim)[0] // (4 * SR // 20)) / 20
        if not len(bad):
            break
        for i, (t, x) in enumerate(ev):
            if ((bad > t - .06) & (bad < t + len(x) / SR)).any():
                g[i] -= 1.0
    mix = mus + k * sfx[:, None]
    sf.write(str(P.BUILD / "mix.wav"), mix.astype(np.float32), SR, subtype="PCM_24")
    alone = track(ev, np.zeros(len(ev)), n)
    alone *= 10 ** ((-3 - A._true_peak_db(np.stack([alone, alone], 1))) / 20)
    sf.write(str(P.BUILD / "sfx.wav"), np.stack([alone, alone], 1).astype(np.float32), SR, subtype="PCM_24")
    m = song - short_term(k_power(k * sfx, SR, hop))
    print(dict(song_from=round(P.SONG_IN, 3), seconds=round(P.DUR, 3), song_gain_db=round(float(gain), 2), lufs=round(pyln.Meter(SR).integrated_loudness(mix), 2),
               true_peak=round(float(A._true_peak_db(mix)), 2), sfx_scale=round(k, 2), song_minus_sfx_lu_min=round(float(m[9:].min()), 1), events=len(ev)))


def mux(wav, out, v="full_v.mp4"):
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / v), "-i", str(P.BUILD / wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k",
                    "-movflags", "+faststart", str(out)], check=True)


if __name__ == "__main__":
    build()
    if "draft" in sys.argv:
        mux("mix.wav", P.BUILD / "draft.mp4", "draft_v.mp4")
    if "finals" in sys.argv:
        mux("mix.wav", P.ROOT / f"edits/private/{SLUG}.mp4")
        mux("sfx.wav", P.ROOT / f"edits/out/{SLUG}_sfx.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / "full_v.mp4"), "-c", "copy", "-an", "-movflags", "+faststart", str(P.ROOT / f"edits/out/{SLUG}_silent.mp4")], check=True)
