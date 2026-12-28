"""Sound: one stretch of the owner's song, unchanged, at one constant gain (4 ms / 40 ms fades at the two ends against clicks); glass sounds at least 14 LU behind it.

sound.py            writes <film>_mix.wav and <film>_sfx.wav for the four films
sound.py preview    muxes them with the small films       sound.py finals     writes edits/private and edits/out"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import plan as P                                        # noqa: E402
from engine2 import audio as A                          # noqa: E402
from engine4.audio4 import SFX_GAIN, SFX_MARGIN_LU, k_power, short_term  # noqa: E402

SR = A.SR


def clink(rng, f0=1900, d=.5, hard=1.0):
    """glass set on glass: a short knock and a few high partials that do not form a chord"""
    m = int(d * SR)
    t = np.arange(m) / SR
    x = np.zeros(m)
    f0 = f0 * rng.uniform(.94, 1.06)
    for q, a, k in ((1, .8, 17), (2.32, 1, 23), (4.25, .7, 34), (6.63, .45, 48), (8.9, .25, 60)):
        if f0 * q < 18000:
            x += a * np.sin(2 * np.pi * f0 * q * t + rng.uniform(0, 6)) * np.exp(-t * k)
    knock = A._bp(rng.normal(0, 1, m), 700, 3200) * np.exp(-t * 190)
    return (.30 * x + .9 * knock) * hard * np.minimum(1, t / .0008)


def slide(rng, d=.30):
    """glass gliding over glass"""
    m = int(d * SR)
    t = np.arange(m) / SR
    return A._bp(rng.normal(0, 1, m), 2600, 7200) * np.sin(np.pi * t / d) ** 1.6 * .13


def thump(rng, big=1.0):
    """a heart behind glass"""
    m = int(.34 * SR)
    t = np.arange(m) / SR
    f = 46 + 34 * np.exp(-t * 34)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 15) * np.minimum(1, t / .003) * 1.2 * big


def shatter(rng, d=1.6, n=260, bright=1.0):
    """hundreds of small bells of glass, dense at first, then single splinters; under it one hard crack"""
    m = int(d * SR)
    t = np.arange(m) / SR
    x = A._bp(rng.normal(0, 1, m), 1500, 9000) * np.exp(-t * 26) * 1.5 + A._bp(rng.normal(0, 1, m), 180, 900) * np.exp(-t * 40) * 1.3
    for _ in range(n):
        s = min(d - .1, rng.exponential(.23))
        i = int(s * SR)
        f = rng.uniform(2300, 9500) * bright
        g = rng.uniform(.05, .30) * np.exp(-s * 1.2)
        q = t[:m - i]
        x[i:] += g * (np.sin(2 * np.pi * f * q) + .5 * np.sin(2 * np.pi * min(17500, f * 1.71) * q + 1)) * np.exp(-q * rng.uniform(22, 70))
    return x


def crackle(rng, d=.75):
    """a crack that runs"""
    m = int(d * SR)
    t = np.arange(m) / SR
    g = (rng.random(m) < .0022 * (1.2 - t / d)) * rng.uniform(.3, 1, m)
    g = np.convolve(g, np.exp(-np.arange(500) / 60), "same")
    return A._bp(rng.normal(0, 1, m) * g, 1700, 9500) * 2.2


def events(film):
    """sounds of one film, seconds from its own start"""
    rng = np.random.default_rng(31)
    k = P.FILMS[film]
    game, _ = P.game()
    T = P.t_of
    ev = []
    for m in game:
        t = m["t"]
        if m["i"] < 21:
            ev += [(t - .27, slide(rng)), (t, clink(rng, 1750 if m["piece"].islower() else 2250, hard=1.0))]
            if len(m["slides"]) > 1:
                ev.append((t + .05, .8 * clink(rng, 2100)))
        if m["i"] in (14, 15):
            ev.append((t, .55 * shatter(rng, .8, 60, 1.0 if m["i"] == 15 else .7)))
    ev += [(T(26), 1.5 * shatter(rng, 2.6, 420)), (T(26), 1.0 * A.s_impact(rng, 1.0))]
    ev += [(T(30) - .35, slide(rng, .38) * 1.6), (T(30), 1.3 * clink(rng, 1500, .8)), (T(30), .9 * shatter(rng, 1.3, 120, .75)), (T(30), .8 * A.s_impact(rng, 1.0))]
    ev += [(T(b), .8 * thump(rng)) for b in [*P.KICKS, P.LAST]] + [(T(P.LAST) + .155, .5 * thump(rng))]
    ev.append((T(P.CRACK[0]), crackle(rng)))
    ev += [(T(35) - .33, slide(rng, .33)), (T(35), 1.1 * clink(rng, 2250)), (T(35), .35 * shatter(rng, .8, 60, .7))]                    # the mate once more on the flat board
    t0, t1 = T(k["start"]), T(k["start"] + k["first"])
    ev = [(t - t0, x) for t, x in ev if t > t1 - .02]                                  # nothing from moves that this film does not show
    if k["view"] == "why":
        ev.append((0.0, .9 * shatter(rng, 1.8, 200)))
    else:
        ev += [(T(b) - t0 + o, a * thump(rng)) for b in P.beats_of_heart() if k["start"] <= b < k["start"] + k["first"] for o, a in ((0, .55), (.155, .35))]
    return ev


def track(ev, g, n):
    x = np.zeros(n + SR * 3)
    for (t, s), gg in zip(ev, g):
        A._place(x, s, max(0, t), 10 ** (gg / 20))
    return SFX_GAIN * x[:n]


def song(film, n):
    """the mp3 has a long tag in front that libsndfile does not like: ffmpeg reads it, straight to 48 kHz stereo"""
    x = subprocess.run(["ffmpeg", "-v", "error", "-i", str(P.SONG), "-vn", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    y = np.frombuffer(x, np.float32).reshape(-1, 2).astype(np.float64)
    a = int(round(P.song_second(film) * SR))
    return y[a:a + n].copy()


def build(film):
    import pyloudnorm as pyln
    import soundfile as sf
    n = int(round((P.NF - P.frame_of(P.FILMS[film]["start"])) / P.FPS * SR))
    y = song(film, n)
    assert len(y) == n
    i, o = int(.004 * SR), int(.040 * SR)
    y[:i] *= np.linspace(0, 1, i)[:, None]
    y[-o:] *= np.linspace(1, 0, o)[:, None]
    gain = min(0.0, A.CEIL_DBTP - 1.6 - A._true_peak_db(y))         # one number for the whole song
    mus = y * 10 ** (gain / 20)
    ev, hop = events(film), .1
    g = np.zeros(len(ev))
    s = short_term(k_power(mus, SR, hop))
    for _ in range(3):
        allow = np.minimum(0, s - SFX_MARGIN_LU + 1.5 - short_term(k_power(track(ev, g, n), SR, hop)))
        for i, (t, _) in enumerate(ev):
            k = min(len(allow) - 1, int(max(0, t) / hop))
            g[i] += allow[k:k + 30].min()
    sfx = track(ev, g, n)
    k = 1.0
    while A._true_peak_db(mus + k * sfx[:, None]) > A.CEIL_DBTP - .30 and k > .05:
        k *= .85
    mix = mus + k * sfx[:, None]
    sf.write(str(P.BUILD / f"{film}_mix.wav"), mix.astype(np.float32), SR, subtype="PCM_24")
    sf.write(str(P.BUILD / f"{film}_added.wav"), np.stack([k * sfx] * 2, 1).astype(np.float32), SR, subtype="FLOAT")      # exactly what was added (check.py takes it off again)
    alone = track(ev, np.zeros(len(ev)), n)
    alone *= 10 ** ((-3 - A._true_peak_db(np.stack([alone, alone], 1))) / 20)
    sf.write(str(P.BUILD / f"{film}_sfx.wav"), np.stack([alone, alone], 1).astype(np.float32), SR, subtype="PCM_24")
    m = s - short_term(k_power(k * sfx, SR, hop))
    print(film, dict(seconds=round(n / SR, 3), song_from=round(P.song_second(film), 3), song_gain_db=round(float(gain), 2), lufs=round(pyln.Meter(SR).integrated_loudness(mix), 2), true_peak=round(float(A._true_peak_db(mix)), 2), sfx_scale=round(k, 2),
               song_minus_sfx_lu_min=round(float(m[9:].min()), 1), events=len(ev)))


def mux(v, wav, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    snd = ["-i", str(P.BUILD / wav), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "320k"] if wav else ["-an"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(P.BUILD / v), *snd, "-c:v", "copy", "-movflags", "+faststart", str(out)], check=True)


if __name__ == "__main__":
    for f in P.FILMS:
        build(f)
        if "preview" in sys.argv and (P.BUILD / f"{f}_preview_v.mp4").exists():
            mux(f"{f}_preview_v.mp4", f"{f}_mix.wav", P.BUILD / f"{f}_preview.mp4")
        if "finals" in sys.argv and (P.BUILD / f"{f}_final_v.mp4").exists():
            mux(f"{f}_final_v.mp4", f"{f}_mix.wav", P.ROOT / f"edits/private/{f}.mp4")
            if not f.endswith("-b"):
                mux(f"{f}_final_v.mp4", f"{f}_sfx.wav", P.ROOT / f"edits/out/{f}_sfx.mp4")
                mux(f"{f}_final_v.mp4", None, P.ROOT / f"edits/out/{f}_silent.mp4")
