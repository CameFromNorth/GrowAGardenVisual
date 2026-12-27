"""Sound: one unbroken stretch of the owner's song at one constant gain; piece, chalk and air sounds at least 14 LU behind it.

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
FADE_IN, FADE_OUT = .010, .06                           # the end lies in the last chord, just before the next note
SLUG = P.SLUG


def whoosh(rng, d=.62, peak=.55):
    """air of a dive: a low swell that is loudest at the cut"""
    n = int(d * SR)
    u = np.arange(n) / n
    e = np.where(u < peak, (u / peak) ** 2.6, ((1 - u) / (1 - peak)) ** 1.8)
    x = rng.normal(0, 1, n)
    return (A._bp(x, 140, 900) * .8 + A._bp(x, 900, 3800) * .28 * e) * e * .5


def scratch(rng, d):
    """chalk on slate"""
    n = int(d * SR)
    t = np.arange(n) / SR
    e = np.minimum(1, t / .006) * np.minimum(1, (d - t) / .02) * (.65 + .35 * np.sin(2 * np.pi * 13 * t))
    return A._bp(rng.normal(0, 1, n), 1500, 6200) * e * .34


def clink(rng):
    """a coin on wood: a few high partials that die quickly"""
    n = int(.22 * SR)
    t = np.arange(n) / SR
    f = rng.uniform(4300, 5600)
    return sum(a * np.sin(2 * np.pi * f * q * t) * np.exp(-t / d) for q, a, d in ((1, .30, .045), (1.49, .22, .030), (2.12, .14, .018))) * np.minimum(1, t / .0008)


def events():
    rng = np.random.default_rng(11)
    game, _ = P.game()
    ev = []
    for m in game:
        t = P.t_of(m["land"])
        if m["i"] == P.KEYI:
            ev += [(t, .75 * A.s_impact(rng, 1.0)), (t, .9 * A.s_tock(rng, True))]
        elif m["cap"] is not None:
            ev += [(t, .35 * A.s_impact(rng, 1.0)), (t, .8 * A.s_tock(rng, True))]
        else:
            ev.append((t, .9 * A.s_tock(rng)))
        if m["rook"]:
            ev.append((t + .05, .5 * A.s_tock(rng)))
    import render as R
    for cut, before, after in R.DIVES[:-1]:                                             # the last cut lies in the echo of the song: silent
        ev.append((P.t_of(cut) - .55 * .62, whoosh(rng)))
    for e in R.EVENTS[1:]:
        ev.append((P.t_of(e[1]) - .24, .7 * whoosh(rng, .5, .48)))
    import shots as S
    t = P.t_of(P.KNOCK)                                 # the white king hits the table and bounces
    ev += [(t, 1.1 * A.s_tock(rng, True)), (t + .22, .45 * A.s_tock(rng)), (t + .37, .2 * A.s_tock(rng))]
    ev += [(P.t_of(q[3]), .8 * A.s_tock(rng)) for q in S.Hook.FOES]                  # the three step closer
    for n in range(len(S.Coins.REST)):
        t = S.Coins.lands(n)
        ev += [(t, .5 * clink(rng)), (t + .157, .22 * clink(rng))]
    ev += [(P.t_of(b), .9 * A.s_tock(rng, True)) for b in P.GHOST]
    ev.append((P.t_of(P.GHOST[1]) + .02, scratch(rng, .12)))                          # the line from the knight to the king
    ev += [(P.t_of(P.GHOST[1]) + .22 + .04 * k, scratch(rng, .04)) for k in range(5)]
    return [(t, x) for t, x in ev if t < P.DUR - .02]


def track(ev, g, n):
    x = np.zeros(n + SR * 2)
    for (t, s), gg in zip(ev, g):
        A._place(x, s, max(0, t), 10 ** (gg / 20))
    return SFX_GAIN * x[:n]


def build():
    import pyloudnorm as pyln
    import soundfile as sf
    n = int(round(P.DUR * SR))
    y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(P.SONG), "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)
    k = int(round(P.SONG_IN * SR))                      # the file is AAC in an mp4 box: read with ffmpeg
    y = y.reshape(-1, 2)[k:k + n].astype(np.float64)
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
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / v), "-i", str(P.BUILD / wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-aac_coder", "fast", "-b:a", "320k",
                    "-movflags", "+faststart", str(out)], check=True)


if __name__ == "__main__":
    build()
    if "draft" in sys.argv:
        mux("mix.wav", P.BUILD / "draft.mp4", "draft_v.mp4")
    if "finals" in sys.argv:
        mux("mix.wav", P.ROOT / f"edits/private/{SLUG}.mp4")
        mux("sfx.wav", P.ROOT / f"edits/out/{SLUG}_sfx.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / "full_v.mp4"), "-c", "copy", "-an", "-movflags", "+faststart", str(P.ROOT / f"edits/out/{SLUG}_silent.mp4")], check=True)
