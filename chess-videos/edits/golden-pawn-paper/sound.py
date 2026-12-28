"""Sound: one unbroken stretch of the owner's song at one constant gain; piece and air sounds at least 14 LU behind it.

sound.py  -> build/.../mix.wav, sfx.wav       sound.py draft: with draft_v.mp4        sound.py finals: film.mp4 -> edits/private and edits/out"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import plan as P                                        # noqa: E402
from engine2 import audio as A                          # noqa: E402
from engine4.audio4 import SFX_GAIN, SFX_MARGIN_LU, k_power, short_term  # noqa: E402

SR = A.SR


def song(t0, d):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(P.SONG), "-vn", "-ar", str(SR), "-ac", "2", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    y = np.frombuffer(r, np.float32).reshape(-1, 2).astype(np.float64)
    return y[int(round(t0 * SR)):int(round(t0 * SR)) + int(round(d * SR))]


def whoosh(rng, d=.62, peak=.55):
    n = int(d * SR)
    u = np.arange(n) / n
    e = np.where(u < peak, (u / peak) ** 2.6, ((1 - u) / (1 - peak)) ** 1.8)
    x = rng.normal(0, 1, n)
    return (A._bp(x, 140, 900) * .8 + A._bp(x, 900, 3800) * .28 * e) * e * .5


def paper(rng, d=.13, bright=1.0):
    """a strip slapped on a page: a dry clap with a little body"""
    n = int(d * SR)
    t = np.arange(n) / SR
    x = rng.normal(0, 1, n)
    return (A._bp(x, 900, 6500) * np.exp(-t / .016) * .9 * bright + A._bp(x, 160, 520) * np.exp(-t / .034) * 1.6) * .55


def tear(rng, d=.42):
    """paper torn: crackle that runs, a rush at the end"""
    n = int(d * SR)
    t = np.arange(n) / SR
    g = np.repeat(rng.uniform(0, 1, n // 160 + 1) ** 3, 160)[:n]
    e = np.minimum(1, t / .03) * np.clip((d - t) / .10, 0, 1)
    return A._bp(rng.normal(0, 1, n), 700, 7800) * (g * 1.6 + .20) * e * .55


def pen(rng, d=.3):
    n = int(d * SR)
    u = np.arange(n) / n
    return A._bp(rng.normal(0, 1, n), 2200, 6200) * np.sin(np.pi * u) ** .7 * (.7 + .3 * np.sin(u * 40)) * .10


def events():
    rng = np.random.default_rng(11)
    ev = []
    for m in P.game()[0]:
        t, big = P.t_of(m["land"]), m["ply"] in (23, 35, 37)
        ev += [(t, 1.0 * paper(rng)), (t, .5 * A.s_tock(rng, m["cap"] is not None))]
        if m["cap"] is not None or m["check"]:
            ev.append((t, (.9 if big else .4) * A.s_impact(rng, 1.0)))
    ev += [(P.t_of(b), .7 * tear(rng, .30)) for b in P.SHEETS]
    ev += [(P.t_of(P.RIP1), 1.2 * tear(rng, .5)), (P.t_of(P.RIP2 + .25), 1.5 * tear(rng, .55)), (P.t_of(P.SHUT) + .22, paper(rng)), (P.t_of(P.CLOSE), .8 * whoosh(rng, .3, .6))]
    ev += [(P.t_of(w[0]), .75 * paper(rng, bright=1.3)) for w in P.WORDS if w[0] > P.B0]
    ev += [(P.t_of(b), pen(rng, d)) for b, d in ((31, .5), (70.4, .3), (71.6, .3), (80.0, .3), (108.0, .3), (108.5, .3), (109.5, .3))]
    return [(max(0, t), x) for t, x in ev if t < P.DUR - .02]


def track(ev, g, n):
    x = np.zeros(n + SR * 2)
    for (t, s), gg in zip(ev, g):
        A._place(x, s, max(0, t), 10 ** (gg / 20))
    return SFX_GAIN * x[:n]


def build():
    import pyloudnorm as pyln
    import soundfile as sf
    n = int(round(P.DUR * SR))
    y = song(P.SONG_IN, P.DUR)
    gain = A.CEIL_DBTP - 2.2 - A._true_peak_db(y)       # one number for the whole song; the rest is room for the blows
    mus = y * 10 ** (gain / 20)
    a, f = int(.015 * SR), int(.12 * SR)
    mus[:a] *= np.linspace(0, 1, a)[:, None]
    mus[-f:] *= (np.cos(np.linspace(0, np.pi, f)) * .5 + .5)[:, None]
    ev, hop = events(), .1
    g = np.zeros(len(ev))
    loud = short_term(k_power(mus, SR, hop))
    for _ in range(3):
        allow = np.minimum(0, loud - SFX_MARGIN_LU - 1.2 - short_term(k_power(track(ev, g, n), SR, hop)))
        for i, (t, _) in enumerate(ev):
            k = min(len(allow) - 1, int(max(0, t) / hop))
            g[i] += allow[k:k + 30].min()
    sfx = track(ev, g, n)
    k = 1.0
    while A._true_peak_db(mus + k * sfx[:, None]) > A.CEIL_DBTP - .35 and k > .05:
        k *= .85
    mix = mus + k * sfx[:, None]
    sf.write(str(P.BUILD / "mix.wav"), mix.astype(np.float32), SR, subtype="PCM_24")
    alone = track(ev, np.zeros(len(ev)), n)
    alone *= 10 ** ((-3 - A._true_peak_db(np.stack([alone, alone], 1))) / 20)
    sf.write(str(P.BUILD / "sfx.wav"), np.stack([alone, alone], 1).astype(np.float32), SR, subtype="PCM_24")
    m = loud - short_term(k_power(k * sfx, SR, hop))
    print(dict(song_from=round(P.SONG_IN, 3), seconds=round(P.DUR, 3), song_gain_db=round(float(gain), 2), lufs=round(pyln.Meter(SR).integrated_loudness(mix), 2),
               true_peak=round(float(A._true_peak_db(mix)), 2), sfx_scale=round(k, 2), song_minus_sfx_lu_min=round(float(m[9:].min()), 1), events=len(ev)))


def mux(wav, out, v="film.mp4"):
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
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / "film.mp4"), "-c", "copy", "-an", "-movflags", "+faststart", str(P.ROOT / f"edits/out/{P.NAME}_silent.mp4")], check=True)
