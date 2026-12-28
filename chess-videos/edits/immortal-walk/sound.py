"""Sound: one unbroken stretch of the owner's song at one constant gain; piece and air sounds at least 14 LU behind it.

sound.py            writes build/.../mix.wav, sfx.wav
sound.py draft      with draft_v.mp4        sound.py finals     full_v.mp4 -> edits/private and edits/out"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import plan as P                                        # noqa: E402
from engine2 import audio as A                          # noqa: E402
from engine4.audio4 import SFX_GAIN, SFX_MARGIN_LU, k_power, short_term  # noqa: E402

SR = A.SR
FADE_IN, FADE_OUT = .004, .012                       # only against a click: the song itself has come to rest
SLUG = P.SLUG


def whoosh(rng, d=.62, peak=.55):
    """air of a dive: a low swell that is loudest at the cut"""
    n = int(d * SR)
    u = np.arange(n) / n
    e = np.where(u < peak, (u / peak) ** 2.6, ((1 - u) / (1 - peak)) ** 1.8)
    x = rng.normal(0, 1, n)
    return (A._bp(x, 140, 900) * .8 + A._bp(x, 900, 3800) * .28 * e) * e * .5


def shimmer(rng, d=1.6):
    """splinters and sparks: many tiny high ticks that thin out"""
    x = np.zeros(int(d * SR))
    for t in np.sort(d * rng.random(70) ** 1.8):
        n = int(.05 * SR)
        k = np.arange(n) / SR
        q = np.sin(2 * np.pi * rng.uniform(3200, 7600) * k) * np.exp(-k / rng.uniform(.006, .016)) * rng.uniform(.03, .12)
        i = int(t * SR)
        m = min(n, len(x) - i)
        x[i:i + m] += q[:m]
    return x


def events():
    rng = np.random.default_rng(11)
    ev = []
    hit = lambda t, k: ev.extend([(t, k * A.s_impact(rng, 1.0)), (t, .9 * A.s_tock(rng, True))])
    for n in range(1, 11):                              # her steps in the walk
        ev.append((P.t_of(P.HITB(n)), (.35 + .04 * n) * A.s_tock(rng)))
    ev.append((P.t_of(3.6), .5 * shimmer(rng, 5.0)))    # the shell comes off
    ev.append((P.t_of(11) - .34, whoosh(rng)))
    for m in P.game()[0]:
        t, p = P.t_of(m["land"]), m["ply"]
        if p == 43:
            for k in (38, 39):
                ev.append((P.t_of(k), .5 * A.s_tock(rng)))
            hit(t, .5)
        elif p == 44:
            hit(t, .75)
            ev.append((t, shimmer(rng, 3.0)))
        elif p == 45:
            hit(t, .9)
        elif p in P.GIVEN:
            hit(t, .6)
        elif m["cap"] is not None:
            hit(t, .42)
        else:
            ev.append((t, .95 * A.s_tock(rng)))
    ev.append((P.t_of(50) - .30, .9 * whoosh(rng, .9)))
    ev.append((P.t_of(50), .8 * A.s_impact(rng, 1.0)))  # the wave
    return [(max(0, t), x) for t, x in ev if t < P.DUR - .02]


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
    gain = A.CEIL_DBTP - 2.2 - A._true_peak_db(y)       # one number for the whole song; the rest is room for the blows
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
    sfx = track(ev, g, n)
    k = 1.0
    while A._true_peak_db(mus + k * sfx[:, None]) > A.CEIL_DBTP - .85 and k > .05:
        k *= .85
    mix = mus + k * sfx[:, None]
    up = A.CEIL_DBTP - .25 - A._true_peak_db(mix)       # the whole mix goes up to the ceiling with one more constant gain, no limiter
    mix = mix * 10 ** (min(up, -1.12 - A._true_peak_db(mix)) / 20)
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
        mux("mix.wav", P.ROOT / f"edits/private/{P.NAME}.mp4")
        mux("sfx.wav", P.ROOT / f"edits/out/{P.NAME}_sfx.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / "full_v.mp4"), "-c", "copy", "-an", "-movflags", "+faststart", str(P.ROOT / f"edits/out/{P.NAME}_silent.mp4")], check=True)
