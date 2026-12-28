"""Sound: the whole song, unchanged, twice, at one constant gain; wood, three deep hits and the ticks of the lamps at least 14 LU behind it.

sound.py            writes build/.../mix.wav and sfx.wav        sound.py draft | finals     also muxes them"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import plan as P                                        # noqa: E402
import scene as C                                       # noqa: E402
from engine2 import audio as A                          # noqa: E402
from engine4.audio4 import SFX_GAIN, SFX_MARGIN_LU, k_power, short_term  # noqa: E402

SR = A.SR
SLUG = "fools-carousel"


def click(rng):
    """the switch of the lamp: two dry clicks 38 ms apart"""
    n = int(.12 * SR)
    t = np.arange(n) / SR
    x = np.zeros(n)
    for t0, a in ((0, 1.0), (.038, .55)):
        q = np.clip(t - t0, 0, None)
        x += (t >= t0) * a * (A._bp(rng.normal(0, 1, n), 1800, 7500) * np.exp(-q / .0035) + .35 * np.sin(2 * np.pi * 420 * q) * np.exp(-q / .009))
    return .6 * x


def events():
    rng = np.random.default_rng(5)
    ev = []
    n = C.NB                                            # the ring of bulbs: a run of dry ticks when it lights up and when it goes out
    for k in range(0, n, 3):
        t = P.t_of(-.75 + (k + .5) * 2.6 / n)
        if t > .01:
            ev.append((t, .16 * click(rng)))
        ev.append((P.t_of(P.DARK + k * 1.35 / n), .20 * click(rng)))
    ev += [(P.t_of(P.AGAIN) - .002, 1.0 * click(rng)), (P.t_of(P.LAND[P.QUEEN]) - .002, .9 * click(rng)), (P.t_of(P.LAND[P.MATE]) - .002, .9 * click(rng))]
    for m in C.GAME:
        t = P.t_of(m["land"])
        if m["i"] in (P.QUEEN, P.SHUT, P.MATE):
            ev += [(t, (.75 if m["i"] == P.SHUT else 1.0) * A.s_impact(rng, 1.0)), (t, .9 * A.s_tock(rng, True))]
        else:
            ev.append((t, (.85 if m["cap"] is not None else .65) * A.s_tock(rng, m["cap"] is not None)))
        if m["rook"]:
            ev.append((t + .05, .4 * A.s_tock(rng)))
    t = P.t_of(P.FALL) + C.T_CAUGHT                     # the king is caught by his own pawn
    ev += [(t, .9 * A.s_tock(rng, True)), (t + .11, .35 * A.s_tock(rng)), (t + .19, .15 * A.s_tock(rng))]
    return sorted(ev, key=lambda q: q[0])


def track(ev, g, n):
    x = np.zeros(n + SR * 2)
    for (t, s), gg in zip(ev, g):
        A._place(x, s, max(0, t), 10 ** (gg / 20))
    return SFX_GAIN * x[:n]


def source(n):
    import librosa
    y, _ = librosa.load(str(P.SONG), sr=SR, mono=False)
    y = (np.stack([y, y]) if y.ndim == 1 else y).T.astype(np.float64)
    o, out = int(round(P.AGAIN * P.T * SR)), np.zeros((n, 2))                                                  # the whole song, and once more from its first beat on beat 48
    out[:len(y)] = y
    out[o:] += np.vstack([y, np.zeros((n, 2))])[:n - o]
    f = int(.10 * SR)                                   # the film ends within the song: a short way out
    out[-f:] *= (np.cos(np.linspace(0, np.pi, f)) * .5 + .5)[:, None]
    return out


def build():
    import pyloudnorm as pyln
    import soundfile as sf
    n = int(round(P.DUR * SR))
    y = source(n)
    gain = A.CEIL_DBTP - 1.7 - A._true_peak_db(y)       # one number for the whole song
    mus = y * 10 ** (gain / 20)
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
    while A._true_peak_db(mus + k * sfx[:, None]) > A.CEIL_DBTP - .30 and k > .05:
        k *= .85
    mix = mus + k * sfx[:, None]
    sf.write(str(P.BUILD / "mix.wav"), mix.astype(np.float32), SR, subtype="PCM_24")
    sf.write(str(P.BUILD / "added.wav"), (k * sfx).astype(np.float32), SR, subtype="FLOAT")                  # for check.py
    alone = track(ev, np.zeros(len(ev)), n)
    alone *= 10 ** ((-3 - A._true_peak_db(np.stack([alone, alone], 1))) / 20)
    sf.write(str(P.BUILD / "sfx.wav"), np.stack([alone, alone], 1).astype(np.float32), SR, subtype="PCM_24")
    m = song - short_term(k_power(k * sfx, SR, hop))
    print(dict(seconds=round(P.DUR, 3), song_gain_db=round(float(gain), 2), lufs=round(pyln.Meter(SR).integrated_loudness(mix), 2), true_peak=round(float(A._true_peak_db(mix)), 2),
               sfx_scale=round(k, 2), song_minus_sfx_lu_min=round(float(m[9:290].min()), 1), events=len(ev)))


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
