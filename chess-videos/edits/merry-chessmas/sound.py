"""Sound: the owner's song whole and unchanged at one constant gain; pieces, paper and small bells at least 14 LU behind it.

sound.py            writes build/.../mix.wav and sfx.wav
sound.py draft      muxes mix.wav with draft_v.mp4        sound.py finals     writes edits/private and edits/out"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import plan as P                                        # noqa: E402
from engine2 import audio as A                          # noqa: E402
from engine4.audio4 import SFX_GAIN, SFX_MARGIN_LU, k_power, short_term  # noqa: E402

SR = A.SR
SLUG = "merry-chessmas"


def jingle(rng, d=.5, n=5, top=1.0):
    """a handful of small sleigh bells: high inharmonic partials, no clear pitch"""
    m = int(d * SR)
    t = np.arange(m) / SR
    x = np.zeros(m)
    for k in range(n):
        s = rng.uniform(0, .045) * k
        i = int(s * SR)
        f = rng.uniform(4300, 7400)
        for q, a in ((1, 1), (1.52, .6), (2.17, .35)):
            if f * q < 17000:
                x[i:] += a * rng.uniform(.6, 1) * np.sin(2 * np.pi * f * q * t[:m - i] + rng.uniform(0, 6)) * np.exp(-t[:m - i] * rng.uniform(16, 26))
    return x / n * top * .55


def rip(rng, d=.42):
    """paper torn open: dense crackle whose band rises"""
    m = int(d * SR)
    t = np.arange(m) / SR
    g = (rng.random(m) < .018) * rng.uniform(.2, 1, m)
    g = np.convolve(g, np.exp(-np.arange(400) / 90), "same")
    x = A._bp(rng.normal(0, 1, m) * g, 1400, 5200) * (1 - t / d) + A._bp(rng.normal(0, 1, m) * g, 3200, 11000) * (t / d + .3)
    return x * np.minimum(1, t / .004) * np.exp(-t * 5) * 1.1


def rustle(rng, d=.45):
    m = int(d * SR)
    t = np.arange(m) / SR
    e = np.sin(np.pi * t / d) ** 1.4 * (.55 + .45 * np.sin(2 * np.pi * 9 * t + 1))
    return A._bp(rng.normal(0, 1, m), 2200, 8800) * e * .22


def whoosh(rng, d=.5, peak=.6):
    n = int(d * SR)
    u = np.arange(n) / n
    e = np.where(u < peak, (u / peak) ** 2.6, ((1 - u) / (1 - peak)) ** 1.8)
    x = rng.normal(0, 1, n)
    return (A._bp(x, 140, 900) * .8 + A._bp(x, 900, 3800) * .28 * e) * e * .45


def events():
    rng = np.random.default_rng(24)
    game, _ = P.game()
    ev = []
    for m in game:
        t = m["t"]
        if m["i"] in (16, 33):
            ev += [(t, .8 * A.s_impact(rng, 1.0)), (t, .9 * A.s_tock(rng, True))]
        elif m["cap"]:
            ev += [(t, .30 * A.s_impact(rng, 1.0)), (t, .8 * A.s_tock(rng, True))]
        else:
            ev.append((t, .9 * A.s_tock(rng)))
        if m["i"] > 16 and m["king"] is not None:
            ev.append((t + .02, .55 * jingle(rng, .4, 3)))
    T = P.t_of
    ev += [(T(16.45), rustle(rng)), (T(16.95), rustle(rng, .35)), (T(17.5), .7 * A.s_tock(rng))]                      # wrapping
    ev += [(T(b), .5 * rustle(rng, .16)) for b in (18, 18.5, 19, 19.5)]                                                    # trembling
    ev += [(T(20.72), whoosh(rng, .16, .9)), (T(21), rip(rng)), (T(21) + .05, .6 * rip(rng, .5)), (T(21) + .06, jingle(rng, .9, 9, 1.2)), (T(21.5), .8 * jingle(rng, .7, 7))]
    ev += [(T(8.6), .6 * whoosh(rng)), (T(11.6), .6 * whoosh(rng)), (T(38), .8 * jingle(rng, .8, 5)), (T(40) + .08, jingle(rng, 1.0, 10, 1.3))]
    ev += [(T(40) + .30 + .055 * i, .35 * A.s_tock(rng)) for i in range(6)]
    ev += [(T(b), .6 * jingle(rng, .7, 6)) for b in (45, 46, 47, 48, 49)]
    return ev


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
    y, _ = librosa.load(str(P.SONG), sr=SR, mono=False)
    y = (np.stack([y, y]) if y.ndim == 1 else y).T.astype(np.float64)
    assert n - SR / 30 <= len(y) <= n, (len(y), n)
    y = np.vstack([y, np.zeros((n - len(y), 2))])
    gain = min(0.0, A.CEIL_DBTP - 2.4 - A._true_peak_db(y))         # one number for the whole song
    mus = y * 10 ** (gain / 20)
    ev, hop = events(), .1
    g = np.zeros(len(ev))
    song = short_term(k_power(mus, SR, hop))
    for _ in range(3):
        allow = np.minimum(0, song - SFX_MARGIN_LU + 1.5 - short_term(k_power(track(ev, g, n), SR, hop)))
        for i, (t, _) in enumerate(ev):
            k = min(len(allow) - 1, int(max(0, t) / hop))
            g[i] += allow[k:k + 30].min()
    sfx = track(ev, g, n)
    k = 1.0
    while A._true_peak_db(mus + k * sfx[:, None]) > A.CEIL_DBTP - .30 and k > .05:
        k *= .85
    mix = mus + k * sfx[:, None]
    sf.write(str(P.BUILD / "mix.wav"), mix.astype(np.float32), SR, subtype="PCM_24")
    sf.write(str(P.BUILD / "sfx_in_mix.wav"), np.stack([k * sfx] * 2, 1).astype(np.float32), SR, subtype="FLOAT")      # exactly what was added (check.py takes it off again)
    alone = track(ev, np.zeros(len(ev)), n)
    alone *= 10 ** ((-3 - A._true_peak_db(np.stack([alone, alone], 1))) / 20)
    sf.write(str(P.BUILD / "sfx.wav"), np.stack([alone, alone], 1).astype(np.float32), SR, subtype="PCM_24")
    m = song - short_term(k_power(k * sfx, SR, hop))
    print(dict(seconds=round(P.DUR, 3), song_gain_db=round(float(gain), 2), lufs=round(pyln.Meter(SR).integrated_loudness(mix), 2), true_peak=round(float(A._true_peak_db(mix)), 2), sfx_scale=round(k, 2),
               song_minus_sfx_lu_min=round(float(m[9:].min()), 1), events=len(ev)))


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
