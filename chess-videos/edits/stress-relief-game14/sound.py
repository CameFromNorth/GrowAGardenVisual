"""The song (one stretch, one constant gain) and sparse pencil sounds far behind it. Writes song.wav and sfx.wav."""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan  # noqa: E402
from engine2 import audio as A  # noqa: E402
from engine4.audio4 import k_power, short_term  # noqa: E402

SR = A.SR
OUT = plan.ROOT / "build/edits/stress-relief-game14"
CEIL = -1.6                                   # leaves room for the aac encoder below -1 dBTP
TARGET = -13.0


def band(x, lo, hi):
    return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)


def scratch(r, d, lo=1800, hi=7000):
    """A pencil line on paper."""
    n = int(d * SR)
    t = np.arange(n) / SR
    e = np.minimum(1, t / .012) * np.minimum(1, (d - t) / .04) * (.7 + .3 * np.sin(2 * np.pi * (9 + r.uniform(0, 5)) * t + r.uniform(0, 6)))
    return band(r.normal(0, 1, n), lo, hi) * e * .5


def tap(r, heavy=False):
    """Pencil point set down on the page."""
    n = int(.12 * SR)
    t = np.arange(n) / SR
    f = 150 if heavy else 210
    return .9 * np.sin(2 * np.pi * f * t) * np.exp(-t / .022) + band(r.normal(0, 1, n), 900, 4200) * np.exp(-t / .007) * .9


def rub(r, d=.22):
    n = int(d * SR)
    t = np.arange(n) / SR
    return band(r.normal(0, 1, n), 350, 1700) * np.abs(np.sin(2 * np.pi * 8.5 * t)) * np.minimum(1, (d - t) / .05) * .7


def events():
    r = np.random.default_rng(4)
    g, _ = plan.game()
    ev = [(0.0, .8 * scratch(r, 1.3))]
    for m, k in zip(g, plan.LAND):
        t = plan.t_of(k)
        ev.append((t, tap(r, k >= 81)))
        if m["cap"] is not None:
            ev.append((t - .10, .6 * rub(r)))
    for (a, b, L, S) in plan.CAPS:
        ev.append((plan.t_of(a), .55 * scratch(r, (5.0 if a == plan.FLOOD else 3.0 if a == 84 else 2.0) * plan.T)))
    ev += [(plan.t_of(122.75), .8 * rub(r, .3)), (plan.t_of(123.5), .7 * scratch(r, .6)), (plan.t_of(130), 1.1 * scratch(r, .7, 500, 5000))]
    return ev


def main():
    import pyloudnorm as pyln
    n = int(round(plan.NF / plan.FPS * SR))
    y, sr = sf.read(str(OUT / "song.wav"))
    assert sr == SR
    i0 = int(round(plan.SONG_IN * SR))
    mus = y[i0:i0 + n].copy()
    lufs, tp = pyln.Meter(SR).integrated_loudness(mus), A._true_peak_db(mus)
    gain = min(TARGET - lufs, CEIL - .15 - tp)
    mus *= 10 ** (gain / 20)
    f = int(.015 * SR)
    mus[:f] *= np.linspace(0, 1, f)[:, None]
    f = int(.05 * SR)
    mus[-f:] *= np.linspace(1, 0, f)[:, None]
    ev, hop = events(), .1
    g = np.zeros(len(ev))

    def track():
        b = np.zeros(n + SR)
        for (t, x), gg in zip(ev, g):
            a = max(0, int(t * SR))
            m = min(len(x), n - a)
            if m > 0:
                b[a:a + m] += .22 * 10 ** (gg / 20) * x[:m]
        return b[:n]
    song = short_term(k_power(mus, SR, hop))
    for _ in range(3):                         # every event at least 15.5 LU behind the song's own level around it
        d = np.minimum(0, song - 15.5 - short_term(k_power(track(), SR, hop)))
        for i, (t, x) in enumerate(ev):
            a = min(len(d) - 1, int(max(0, t) / hop))
            g[i] += min(0, d[a:a + 30].min())
    sfx = track()
    mix = mus + sfx[:, None]
    k = 1.0
    while A._true_peak_db(mix) > CEIL and k > .05:
        k *= .85
        mix = mus + k * sfx[:, None]
    sfx *= k
    margin = song - short_term(k_power(sfx, SR, hop))
    sf.write(str(OUT / "mix.wav"), mix.astype(np.float32), SR, subtype="PCM_24")
    sg = min(9.0, -3 - A._true_peak_db(np.stack([sfx, sfx], 1)))
    sf.write(str(OUT / "sfx.wav"), np.stack([sfx, sfx], 1) * 10 ** (sg / 20), SR, subtype="PCM_24")
    print(dict(song_in=round(i0 / SR, 4), song_gain_db=round(gain, 2), source_lufs=round(lufs, 2), source_tp=round(tp, 2), mix_lufs=round(pyln.Meter(SR).integrated_loudness(mix), 2),
               mix_tp=round(A._true_peak_db(mix), 2), sfx_margin_min_lu=round(float(margin[9:].min()), 1), sfx_scale=k, sfx_file_extra_db=round(sg, 1)))


if __name__ == "__main__":
    main()
