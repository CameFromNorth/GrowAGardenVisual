"""Sound: one unbroken stretch of the owner's song at one constant gain; wood, breath and fire at least 14 LU behind it.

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
SLUG = "last-pawn"


def whoosh(rng, d=.62, peak=.55):
    """air of a dive: a low swell that is loudest at the cut"""
    n = int(d * SR)
    u = np.arange(n) / n
    e = np.where(u < peak, (u / peak) ** 2.6, ((1 - u) / (1 - peak)) ** 1.8)
    x = rng.normal(0, 1, n)
    return (A._bp(x, 140, 900) * .8 + A._bp(x, 900, 3800) * .28 * e) * e * .5


def hiss(rng, d=.55):
    """a flame goes out on its wick: a short breath, then a fine hiss that dies away"""
    n = int(d * SR)
    t = np.arange(n) / SR
    x = rng.normal(0, 1, n)
    return A._bp(x, 220, 1100) * np.exp(-t / .045) * .55 + A._bp(x, 2600, 8200) * np.minimum(1, t / .012) * np.exp(-t / .15) * .30


def catch(rng, d=.50):
    """a flame catches: a soft low burst and some crackle"""
    n = int(d * SR)
    t = np.arange(n) / SR
    x = A._bp(rng.normal(0, 1, n), 90, 700) * np.minimum(1, t / .03) * np.exp(-t / .13) * .9
    for _ in range(9):
        k = int(rng.uniform(.02, d - .03) * SR)
        m = int(.004 * SR)
        x[k:k + m] += rng.normal(0, 1, m) * np.exp(-np.arange(m) / (m / 4)) * rng.uniform(.05, .22)
    return x * .8


def events():
    rng = np.random.default_rng(11)
    game, _ = P.game()
    fall = {62: "Rook", 64: "Bishop", 68: "Brother"}    # these three are taken in the big pictures
    ev = [(P.t_of(0) - .02, 1.2 * catch(rng, .7))]
    ev += [(P.t_of(b), hiss(rng)) for b in P.LAST] + [(P.t_of(-3.85), .8 * catch(rng))]                # the three go out, he burns up
    ev += [(P.t_of(94.6), .8 * whoosh(rng, .6, .8))] + [(P.t_of(b), .7 * catch(rng, .3)) for b in P.BACK]
    for m in game:
        t = P.t_of(m["land"])
        if m["cap"] is not None:
            ev += [(t, .35 * A.s_impact(rng, 1.0)), (t, .8 * A.s_tock(rng, True))]
            if m["i"] not in fall:
                ev.append((t + .02, .8 * hiss(rng)))
        else:
            ev.append((t, .9 * A.s_tock(rng)))
        if m["rook"]:
            ev.append((t + .05, .5 * A.s_tock(rng)))
        if m["i"] in P.GREAT:
            ev.append((t, .8 * catch(rng)))
        if m["i"] in fall:                              # floor, small bounce, flight, arrival
            ev += [(t + P.T, 1.1 * A.s_tock(rng, True)), (t + P.T, .5 * A.s_impact(rng, 1.0)), (t + P.T + .15, .4 * A.s_tock(rng)),
                   (t + P.T, .8 * whoosh(rng, P.T, .85)), (t + 2 * P.T, 1.2 * catch(rng, .6))]
    import render as R
    for cut, before, after in ((d[0], d[1], d[2]) for d in R.DIVES):
        ev.append((P.t_of(cut) - .55 * .55, .9 * whoosh(rng, .55)))
    for b, _ in P.PHRASES:
        ev.append((P.t_of(b) - .10, .6 * whoosh(rng, .7, .35)))
    t = P.t_of(P.RESIGN)                                # the white king falls, his flame goes out
    ev += [(t, 1.1 * A.s_tock(rng, True)), (t, .5 * A.s_impact(rng, 1.0)), (t + .17, .4 * A.s_tock(rng)), (t + .02, 1.0 * hiss(rng, .8))]
    ev.append((P.t_of(P.CROWN[0]) + .15, 1.3 * catch(rng, 1.1)))
    return [(max(0.0, t), x) for t, x in ev if t < P.DUR - .02]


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
    gain = A.CEIL_DBTP - .35 - A._true_peak_db(y)       # one number for the whole song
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
    while A._true_peak_db(mus + k * sfx[:, None]) > A.CEIL_DBTP - .22 and k > .05:
        k *= .85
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
