"""Sound: the owner's song from its first second, one stretch, one constant gain; piece sounds and a few deep hits at least 14 LU behind it.

sound.py            writes mix.wav and sfx.wav
sound.py draft      + draft.mp4 (with draft_v.mp4)
sound.py finals     muxes full_v.mp4 -> edits/private and edits/out, full_b.mp4 and full_c.mp4 (other openings) -> edits/private/short and edits/out"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import plan as P                                        # noqa: E402
from engine2 import audio as A                          # noqa: E402
from engine4.audio4 import SFX_GAIN, SFX_MARGIN_LU, k_power, short_term  # noqa: E402

SR = A.SR
FADE_OUT = .035
SLUG = "money-carlsen"


def whoosh(rng, d=.50, peak=.62):
    n = int(d * SR)
    u = np.arange(n) / n
    e = np.where(u < peak, (u / peak) ** 2.6, ((1 - u) / (1 - peak)) ** 1.8)
    x = rng.normal(0, 1, n)
    return (A._bp(x, 140, 900) * .8 + A._bp(x, 900, 3800) * .28 * e) * e * .5


def deep(rng):
    """a deep hit: a falling sine under a wooden knock"""
    n = int(.9 * SR)
    t = np.arange(n) / SR
    f = 38 + 70 * np.exp(-t / .045)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / .22) * .9


def events(variant="a"):
    rng = np.random.default_rng(11)
    f = lambda b: int(round(P.fr(b))) / P.FPS           # with the picture
    ev = []
    for k, b in P.LAND.items():
        t = f(b)
        cap = k == 93
        ev.append((t, (1.0 if cap else .9) * A.s_tock(rng, cap or k in (96, 97))))
        if k in (94, 96):
            ev.append((t, .45 * A.s_impact(rng, 1.0)))
    ev += [(t0 - .31, whoosh(rng)) for t0 in (P.t_of(1), P.t_of(11) - .2, P.t_of(14) - .25, P.t_of(17) - .05, P.t_of(23.5), P.t_of(51))]
    for b, a in ((19, 1.0), (20.5, .7), (22, .7), (28.5, .85), (38, .85)):       # the slams
        ev += [(f(b), a * A.s_impact(rng, 1.0)), (f(b), a * deep(rng)), (f(b), a * A.s_tock(rng, True))]
    ev += [(f(P.KXH6), A.s_tock(rng, True)), (f(P.GXH6), A.s_tock(rng, True)), (f(34.5), .5 * A.s_tock(rng)), (f(35), .5 * A.s_tock(rng))]
    for t1 in (P.t_of(30), P.t_of(39.5)):               # the squares light up
        ev += [(t1 + .02 + .11 * n, .35 * A.s_tock(rng)) for n in range(5)]
    t = f(44.5)                                         # the king falls and rolls out
    ev += [(t, 1.2 * A.s_tock(rng, True)), (t, .4 * deep(rng)), (t + .20, .45 * A.s_tock(rng)), (t + .34, .2 * A.s_tock(rng))]
    ev += [(f(51), .6 * A.s_impact(rng, 1.0))]
    if variant == "b":                                  # ...Qf2 has been played already
        ev = [(t, x) for t, x in ev if t > P.t_of(12)]
    if variant == "c":                                  # the impact that looks ahead
        ev = [(t, x) for t, x in ev if t > .57] + [(0.0, .6 * A.s_impact(rng, 1.0)), (0.0, .5 * deep(rng))]
    return [(max(0, t), x) for t, x in ev if t < P.DUR - .02]


def track(ev, g, n):
    x = np.zeros(n + SR * 2)
    for (t, s), gg in zip(ev, g):
        A._place(x, s, t, 10 ** (gg / 20))
    return SFX_GAIN * x[:n]


def song(n):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(P.SONG), "-t", str(P.DUR + 1), "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, 2)[:n].astype(np.float64)


def build(variant="a"):
    """always the whole stretch from second 0; version b is cut out of it afterwards"""
    import pyloudnorm as pyln
    import soundfile as sf
    n = int(round(P.DUR * SR))
    y = song(n)
    gain = A.CEIL_DBTP - 2.3 - A._true_peak_db(y)       # one number for the whole song
    mus = y * 10 ** (gain / 20)
    f = int(FADE_OUT * SR)
    mus[-f:] *= (np.cos(np.linspace(0, np.pi, f)) * .5 + .5)[:, None]
    ev, hop = events(variant), .1
    g = np.zeros(len(ev))
    st = short_term(k_power(mus, SR, hop))
    for _ in range(3):
        allow = np.minimum(0, st - SFX_MARGIN_LU - 1.0 - short_term(k_power(track(ev, g, n), SR, hop)))
        for i, (t, _) in enumerate(ev):
            k = min(len(allow) - 1, int(t / hop))
            g[i] += allow[k:k + 30].min()
    k, top = 1.0, 10 ** ((A.CEIL_DBTP - .45) / 20)
    for _ in range(400):                                # where the sum gets too high, the sound that is on there steps back, never the song
        sfx = track(ev, g, n)
        a = np.abs(mus + sfx[:, None]).max(1)
        i = int(a.argmax())
        if a[i] <= top:
            break
        on = [j for j, (t, x) in enumerate(ev) if t * SR - 50 <= i <= t * SR + len(x)]
        j = max(on, key=lambda j: np.abs(ev[j][1][max(0, i - int(ev[j][0] * SR)):][:400]).max(initial=0) * 10 ** (g[j] / 20))
        g[j] -= .6
    mix = mus + k * sfx[:, None]
    s0 = int(round(P.B0 / P.FPS * SR)) if variant == "b" else 0
    tag = "" if variant == "a" else "_" + variant
    cut = mix[s0:].copy()
    if s0:
        cut[:int(.012 * SR)] *= np.linspace(0, 1, int(.012 * SR))[:, None]
    sf.write(str(P.BUILD / f"mix{tag}.wav"), cut.astype(np.float32), SR, subtype="PCM_24")
    alone = track(ev, np.zeros(len(ev)), n)
    alone *= 10 ** ((-3 - A._true_peak_db(np.stack([alone, alone], 1))) / 20)
    sf.write(str(P.BUILD / f"sfx{tag}.wav"), np.stack([alone, alone], 1)[s0:].astype(np.float32), SR, subtype="PCM_24")
    m = st - short_term(k_power(k * sfx, SR, hop))
    print(variant, dict(song_from=round(s0 / SR, 3), seconds=round(len(cut) / SR, 3), song_gain_db=round(float(gain), 2), lufs=round(pyln.Meter(SR).integrated_loudness(mix), 2), true_peak=round(float(A._true_peak_db(mix)), 2),
               sfx_scale=round(k, 2), song_minus_sfx_lu_min=round(float(m[9:].min()), 1), events=len(ev)))


def mux(wav, out, v="full_v.mp4"):
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / v), "-i", str(P.BUILD / wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k",
                    "-movflags", "+faststart", str(out)], check=True)


if __name__ == "__main__":
    build()
    if "draft" in sys.argv:
        mux("mix.wav", P.BUILD / "draft.mp4", "draft_v.mp4")
    if "finals" in sys.argv:
        for v in "abc":
            if v != "a":
                build(v)
            tag, name = ("", SLUG) if v == "a" else ("_" + v, f"{SLUG}-{v}")
            pic = "full_v.mp4" if v == "a" else f"full_{v}.mp4"
            mux(f"mix{tag}.wav", P.ROOT / "edits/private" / ("" if v == "a" else "short") / f"{name}.mp4", pic)
            mux(f"sfx{tag}.wav", P.ROOT / f"edits/out/{name}_sfx.mp4", pic)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / pic), "-c", "copy", "-an", "-movflags", "+faststart", str(P.ROOT / f"edits/out/{name}_silent.mp4")], check=True)
