"""Sound: the owner's song from its first second, one stretch, one constant gain (only the last 0.25 s are faded); stone, gold and air at least 14 LU behind it.

sound.py                 writes build/.../mix.wav and sfx.wav
sound.py draft VIDEO     muxes mix.wav with VIDEO      sound.py finals VIDEO     writes edits/private and edits/out"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import plan as P                                        # noqa: E402
from engine2 import audio as A                          # noqa: E402
from engine4.audio4 import SFX_GAIN, SFX_MARGIN_LU, k_power, short_term  # noqa: E402

SR = A.SR
SLUG = "block-money"
FADE = .25


def clink(rng, k=1.0):
    """a block of gold on stone: a short heavy knock with a few high metal partials"""
    m = int(.22 * SR)
    t = np.arange(m) / SR
    f = rng.uniform(1700, 3100)
    x = sum(a * np.sin(2 * np.pi * f * q * t + rng.uniform(0, 6)) * np.exp(-t * d) for q, a, d in ((1, .8, 34), (2.76, .5, 48), (5.4, .22, 70)) if f * q < 18000)
    x += .9 * np.sin(2 * np.pi * rng.uniform(150, 260) * t) * np.exp(-t * 60)
    x += A._bp(rng.normal(0, 1, m), 900, 6000) * np.exp(-t * 160) * .6
    return x * k * np.minimum(1, t / .0008)


def gold(rng, n, t0, spread, delay):
    """n blocks that rain on a heap"""
    m = int((delay + spread + .6) * SR)
    x = np.zeros(m)
    for _ in range(min(n, 70)):
        i = int((delay + abs(rng.normal(0, spread / 2.2))) * SR)
        c = clink(rng, rng.uniform(.25, 1) ** 1.5)
        e = min(m, i + len(c))
        x[i:e] += c[:e - i]
    return t0, x / np.sqrt(min(n, 70)) * 1.25


def whoosh(rng, d=.42, peak=.55):
    n = int(d * SR)
    u = np.arange(n) / n
    e = np.where(u < peak, (u / peak) ** 2.4, ((1 - u) / (1 - peak)) ** 1.8)
    x = rng.normal(0, 1, n)
    return (A._bp(x, 140, 900) * .8 + A._bp(x, 900, 3800) * .28 * e) * e * .45


def rumble(rng, d=1.2):
    n = int(d * SR)
    t = np.arange(n) / SR
    return A._bp(rng.normal(0, 1, n), 45, 240) * np.exp(-t * 3.2) * np.minimum(1, t / .01) * 1.1


def events():
    rng = np.random.default_rng(1851)
    G, _ = P.game()
    ev = []
    for m in G:
        if m["land"] is None:
            continue
        t, p = P.t_of(m["land"]), m["ply"]
        big = p in (22, 36, 38, 41, 43, 44, 45)
        ev += [(t, (.75 if big else .35) * A.s_impact(rng, 1.0)), (t, .95 * A.s_tock(rng, big))]
        if p in (22, 36, 38, 44):
            ev.append(gold(rng, {22: 40, 44: 70}.get(p, 55), t, .75, .62 if p != 22 else .5))
            ev.append((t, .8 * gold(rng, 14, t, .12, .0)[1]))
        if p in (41, 45):
            ev += [(t + rng.uniform(.03, .5), .25 * A.s_tock(rng)) for _ in range(7)]
    ev += [(P.t_of(43), .8 * rumble(rng))]
    ev += [(P.t_of(c) - .20, .55 * whoosh(rng)) for c in P.WHIP]
    ev += [(P.t_of(c) - .16, .40 * whoosh(rng, .30, .55)) for c in P.FLASH]
    return ev


def track(ev, g, n):
    x = np.zeros(n + SR * 3)
    for (t, s), gg in zip(ev, g):
        A._place(x, s, max(0, t), 10 ** (gg / 20))
    return SFX_GAIN * x[:n]


def song(n):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(P.SONG), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)[:n].astype(np.float64)


def build():
    import pyloudnorm as pyln
    import soundfile as sf
    n = int(round(P.N / P.FPS * SR))
    y = song(n)
    fade = np.ones(n)
    fade[-int(FADE * SR):] = np.linspace(1, 0, int(FADE * SR))
    gain = min(0.0, A.CEIL_DBTP - 1.6 - A._true_peak_db(y))        # one number for the whole song
    mus = y * 10 ** (gain / 20) * fade[:, None]
    ev, hop = events(), .1
    g = np.zeros(len(ev))
    st = short_term(k_power(mus, SR, hop))
    for _ in range(3):
        allow = np.minimum(0, st - SFX_MARGIN_LU + 1.5 - short_term(k_power(track(ev, g, n), SR, hop)))
        for i, (t, _) in enumerate(ev):
            k = min(len(allow) - 1, int(max(0, t) / hop))
            g[i] += allow[k:k + 30].min()
    sfx = track(ev, g, n) * fade
    k = 1.0
    while A._true_peak_db(mus + k * sfx[:, None]) > A.CEIL_DBTP - .30 and k > .05:
        k *= .85
    mix = mus + k * sfx[:, None]
    sf.write(str(P.OUT / "mix.wav"), mix.astype(np.float32), SR, subtype="PCM_24")
    sf.write(str(P.OUT / "sfx_in_mix.wav"), np.stack([k * sfx] * 2, 1).astype(np.float32), SR, subtype="FLOAT")
    alone = track(ev, np.zeros(len(ev)), n)
    alone *= 10 ** ((-3 - A._true_peak_db(np.stack([alone, alone], 1))) / 20)
    sf.write(str(P.OUT / "sfx.wav"), np.stack([alone, alone], 1).astype(np.float32), SR, subtype="PCM_24")
    m = st - short_term(k_power(k * sfx, SR, hop))
    print(dict(seconds=round(n / SR, 3), song_gain_db=round(float(gain), 2), lufs=round(pyln.Meter(SR).integrated_loudness(mix), 2), true_peak=round(float(A._true_peak_db(mix)), 2), sfx_scale=round(k, 2),
               song_minus_sfx_lu_min=round(float(m[9:-3].min()), 1), events=len(ev)))


def mux(wav, out, v):
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(v), "-i", str(P.OUT / wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", str(out)], check=True)


if __name__ == "__main__":
    build()
    if "draft" in sys.argv:
        mux("mix.wav", P.OUT / "draft.mp4", sys.argv[2])
    if "finals" in sys.argv:
        v = sys.argv[2]
        mux("mix.wav", P.ROOT / f"edits/private/{SLUG}.mp4", v)
        mux("sfx.wav", P.ROOT / f"edits/out/{SLUG}_sfx.mp4", v)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(v), "-c", "copy", "-an", "-movflags", "+faststart", str(P.ROOT / f"edits/out/{SLUG}_silent.mp4")], check=True)
