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


def shimmer(rng, d=1.4):
    """gold: a handful of small bells"""
    n = int(d * SR)
    t = np.arange(n) / SR
    x = np.zeros(n)
    for f in (1318.5, 1760, 2217.5, 2637, 3520):
        o = int(rng.uniform(0, .10) * SR)
        x[o:] += (np.sin(2 * np.pi * f * t) * np.exp(-t / .32))[:n - o] * rng.uniform(.5, 1)
    return x * .07


def events():
    rng = np.random.default_rng(11)
    ev = []
    for n, m in enumerate(P.game()[0]):
        t = P.t_of(m["land"])
        k = P.kind(m, n)
        ev.append((t, .9 * A.s_tock(rng, k != "move")))
        if k != "move":
            ev.append((t, dict(take=.4, check=.55, key=.9, mate=.9)[k] * A.s_impact(rng, 1.0)))
        if m["rook"]:
            ev.append((t + .05, .5 * A.s_tock(rng)))
        if m["him"] is not None and m["b"] == m["him"]:
            ev.append((t, (1.0 if k == "key" else .5) * shimmer(rng)))
    ev += [(P.t_of(103), 1.1 * shimmer(rng)), (P.t_of(109), .7 * shimmer(rng)), (P.t_of(111), .8 * shimmer(rng))]
    ev += [(P.t_of(c) - .34, whoosh(rng)) for c in (P.C1, P.CROWN0, P.CROWN1, P.C4)]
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
