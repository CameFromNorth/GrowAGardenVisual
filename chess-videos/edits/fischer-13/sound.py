"""Sound: one unbroken stretch of the owner's song at one constant gain; piece and air sounds at least 14 LU behind it.

sound.py            writes build/.../mix.wav, sfx.wav (and _b for the other opening)
sound.py draft      with draft_v.mp4        sound.py finals     film.mp4 and film_b.mp4 -> edits/private and edits/out"""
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
SLUG = P.SLUG


def whoosh(rng, d=.62, peak=.55):
    """air of a dive: a low swell that is loudest at the cut"""
    n = int(d * SR)
    u = np.arange(n) / n
    e = np.where(u < peak, (u / peak) ** 2.6, ((1 - u) / (1 - peak)) ** 1.8)
    x = rng.normal(0, 1, n)
    return (A._bp(x, 140, 900) * .8 + A._bp(x, 900, 3800) * .28 * e) * e * .5


def events(alt=False):
    rng = np.random.default_rng(11)
    game, _ = P.game()
    ev = []
    for n, m in enumerate(game):
        t = P.t_of(m["land"])
        if n in (P.TAKEN, P.MATE):
            ev += [(t, .8 * A.s_impact(rng, 1.0)), (t, .9 * A.s_tock(rng, True))]
        elif m["cap"] is not None:
            ev += [(t, (.55 if m["check"] else .4) * A.s_impact(rng, 1.0)), (t, .9 * A.s_tock(rng, True))]
        elif m["check"]:
            ev += [(t, .55 * A.s_impact(rng, 1.0)), (t, .9 * A.s_tock(rng, True))]
        else:
            ev.append((t, .9 * A.s_tock(rng)))
        if m["rook"]:
            ev.append((t + .05, .5 * A.s_tock(rng)))
    import render as R
    for cut, before, after in R.DIVES:
        ev.append((P.t_of(cut) - .55 * .62, whoosh(rng)))
    for e in P.EVENTS:
        if e[6] != "hit":
            continue
        ev.append((P.t_of(e[1]) - .24, .6 * whoosh(rng, .5, .48)))
    if not alt:                                         # the queen hits the floor and bounces
        t = P.t_of(P.CRASH)
        ev += [(t, .7 * A.s_impact(rng, 1.0)), (t, 1.1 * A.s_tock(rng, True)), (t + .20, .45 * A.s_tock(rng)), (t + .34, .2 * A.s_tock(rng))]
    ev.append((P.t_of(P.CARD[0]), .5 * A.s_impact(rng, 1.0)))
    ev += [(P.t_of(129.42 + .08 * n) + .04, .4 * A.s_tock(rng)) for n in range(4)]                       # the crosses
    return [(max(0, t), x) for t, x in ev if t < P.DUR - .02]


def track(ev, g, n):
    x = np.zeros(n + SR * 2)
    for (t, s), gg in zip(ev, g):
        A._place(x, s, max(0, t), 10 ** (gg / 20))
    return SFX_GAIN * x[:n]


def build(alt=False):
    import librosa
    tag = "_b" if alt else ""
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
    ev, hop = events(alt), .1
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
    sf.write(str(P.BUILD / f"mix{tag}.wav"), mix.astype(np.float32), SR, subtype="PCM_24")
    alone = track(ev, np.zeros(len(ev)), n)
    alone *= 10 ** ((-3 - A._true_peak_db(np.stack([alone, alone], 1))) / 20)
    sf.write(str(P.BUILD / f"sfx{tag}.wav"), np.stack([alone, alone], 1).astype(np.float32), SR, subtype="PCM_24")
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
        mux("mix.wav", P.BUILD / f"audition_{P.V}.mp4", f"draft_{P.V}.mp4")
    if "finals" in sys.argv:
        other = "alt" in sys.argv                       # the second opening as well
        jobs = [("mix.wav", f"edits/private/{P.NAME}.mp4", "film.mp4"), ("sfx.wav", f"edits/out/{P.NAME}_sfx.mp4", "film.mp4")]
        if other:
            build(True)
            jobs += [("mix_b.wav", f"edits/private/short/{P.NAME}-b.mp4", "film_b.mp4"), ("sfx_b.wav", f"edits/out/{P.NAME}-b_sfx.mp4", "film_b.mp4")]
        for wav, dst, film in jobs:
            mux(wav, P.ROOT / dst, film)
        for film, name in (("film.mp4", P.NAME), ("film_b.mp4", P.NAME + "-b"))[:1 + other]:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / film), "-c", "copy", "-an", "-movflags", "+faststart", str(P.ROOT / f"edits/out/{name}_silent.mp4")], check=True)
