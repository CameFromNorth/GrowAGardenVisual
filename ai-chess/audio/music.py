"""Original procedural music for the AI-chess short (nothing sampled, no reference material).

Style target (from the reference analysis): dark, melancholic melodic-trap / phonk-edit energy,
101.64 BPM, minor key, heavy gliding 808 that also works as the kick, 8th-note hats with
16th/triplet rolls, claps on 2 and 4, a warm pad, and in the outro a bell/pluck lead + airy
'vox' synth carrying an original melody. The bed runs from t=0 under the dialogue (as in the
reference), with 'stops' (drums + 808 drop out for the last beat) before chosen downbeats, a
break + riser into the drop at the outro downbeat, then the full edit section.

Our harmony: C minor, 4-bar loop  Ab | Fm | Cm | G   (VI - iv - i - V), own melody.

    render_music(grid, duration, opts) -> stereo (2, n) @ 48 kHz, plus a dict of section info.
"""
import numpy as np
from scipy import signal

from synth import SR, adsr, cos_ramp, fade_edges, hp, lp, bp, make_ir, convolve_bus, mtof, pan2, rng, saw_blep, tvec, shaped_noise, logbell, norm_peak
import instruments as ins

CHORDS = [  # (bass root midi, chord tones midi) per bar of the 4-bar loop
    (32, [56, 60, 63, 67]),   # Ab  (Ab C Eb G) maj7 colour
    (29, [53, 56, 60, 63]),   # Fm7 (F Ab C Eb)
    (36, [55, 60, 63, 67]),   # Cm  (G C Eb G)
    (31, [55, 59, 62, 65]),   # G7  (G B D F)
]
# 808 rhythm per bar: (beat offset, length in beats, interval from root, glide-from interval or None)
B808 = [(0.0, 1.5, 0, None), (1.5, 1.0, 0, None), (2.5, 0.5, 12, None), (3.0, 1.0, 7, 12)]
# original lead melody, 4 bars, (beat, midi, beats)
LEAD_A = [(0.0, 75, 1.0), (1.0, 72, 0.5), (1.5, 70, 0.5), (2.0, 72, 1.0), (3.0, 75, 1.0),
          (4.0, 77, 1.5), (5.5, 75, 0.5), (6.0, 72, 1.0), (7.0, 68, 1.0),
          (8.0, 67, 1.0), (9.0, 72, 0.5), (9.5, 75, 0.5), (10.0, 74, 1.5), (11.5, 72, 0.5),
          (12.0, 71, 1.0), (13.0, 74, 1.0), (14.0, 79, 1.5), (15.5, 77, 0.5)]
LEAD_B = [(0.0, 75, 0.5), (0.5, 77, 0.5), (1.0, 79, 1.5), (2.5, 77, 0.5), (3.0, 75, 1.0),
          (4.0, 80, 1.0), (5.0, 79, 0.5), (5.5, 77, 0.5), (6.0, 75, 2.0),
          (8.0, 79, 1.5), (9.5, 75, 0.5), (10.0, 74, 1.0), (11.0, 72, 1.0),
          (12.0, 74, 1.0), (13.0, 71, 1.0), (14.0, 72, 2.0)]


class Bus:
    def __init__(self, n):
        self.x = np.zeros((2, n + 6 * SR))
        self.n = n

    def add(self, t, y, gain=1.0, pan=0.0):
        if y.ndim == 1:
            y = pan2(y, pan) * np.sqrt(2)
        s = int(round(t * SR))
        if s < 0:
            y, s = y[:, -s:], 0
        L = min(y.shape[1], self.x.shape[1] - s)
        if L > 0:
            self.x[:, s:s + L] += gain * y[:, :L]


def k808(f_start, f_end, dur, rg, glide=0.06, drive=2.4, punch=True):
    n = int((dur + 0.25) * SR)
    t = tvec(n)
    f = f_end + (f_start - f_end) * np.exp(-t / glide) if f_start != f_end else np.full(n, f_end)
    if punch:
        f = f * (1 + 1.8 * np.exp(-t / 0.012))
    y = np.sin(2 * np.pi * np.cumsum(f) / SR)
    env = np.where(t < dur, np.exp(-t / 1.6), np.exp(-dur / 1.6) * np.exp(-(t - dur) / 0.05))
    a = int(0.002 * SR)
    env[:a] *= cos_ramp(a)
    y = np.tanh(drive * y * env) / np.tanh(drive)
    return fade_edges(y, 0.0, 0.03)


def kick(rg):
    n = int(0.35 * SR)
    t = tvec(n)
    f = 48 + 160 * np.exp(-t / 0.018)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.12)
    y += hp(rg.standard_normal(n), 3000) * np.exp(-t / 0.002) * 0.3
    return np.tanh(1.8 * y) / np.tanh(1.8)


def clap(rg):
    n = int(0.45 * SR)
    t = tvec(n)
    nz = bp(rg.standard_normal(n), 900, 7000)
    env = np.zeros(n)
    for d in (0.0, 0.010, 0.021, 0.030):
        env += np.where(t >= d, np.exp(-(t - d) / 0.006), 0)
    env += np.where(t >= 0.03, np.exp(-(t - 0.03) / 0.11) * 0.5, 0)
    body = np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.04) * 0.3
    y = nz * env + body
    return np.vstack([y, np.roll(y, 90)])


def hat(rg, open_=False, vel=1.0):
    n = int((0.35 if open_ else 0.06) * SR)
    t = tvec(n)
    # metallic: sum of square-ish partials + noise, high-passed
    y = sum(np.sign(np.sin(2 * np.pi * f * t)) for f in (317, 445, 589, 731, 873, 1057)) * 0.2 + rg.standard_normal(n)
    y = hp(y, 7000, 4)
    y *= np.exp(-t / (0.09 if open_ else 0.012))
    return y * vel


def pad_chord(midis, dur, rg, cutoff=1800):
    out = np.zeros((2, int((dur + 1.6) * SR)))
    for i, m in enumerate(midis):
        y = ins.string_note(m, dur, rg, atk=0.25, rel=1.2, voices=4, spread=9.0, sub=0.15)
        y = y if y.ndim == 1 else y.mean(0)
        y = lp(y, cutoff, 2)
        st = pan2(y, -0.5 + i / max(1, len(midis) - 1))
        out[:, :st.shape[1]] += st[:, :out.shape[1]]
    return out / len(midis)


def lead_note(m, dur, rg, bright=1.0):
    """Bell-pluck + soft detuned saw layer: the outro lead."""
    b = ins.celesta(m, 1.0, rg, decay=0.6)
    p = ins.harp(m - 12, 0.6, rg, damp=0.5, bright=0.85)
    n = int((dur + 0.4) * SR)
    t = tvec(n)
    f = float(mtof(m))
    vib = 1 + 0.004 * np.sin(2 * np.pi * 5.2 * t) * np.clip((t - 0.15) / 0.2, 0, 1)
    s = sum(saw_blep(f * vib * d, n) for d in (0.997, 1.003)) / 2
    s = lp(s, 2200 * bright, 2) * adsr(t, 0.01, 0.25, 0.55, dur, 0.25)
    L = max(len(b), len(p), n)
    y = np.zeros(L)
    y[:len(b)] += 0.9 * b
    y[:len(p)] += 0.5 * p
    y[:n] += 0.35 * s
    return y


def vox_note(m, dur, rg):
    y = ins.choir_note(m, dur, rg, atk=0.08, rel=0.5, voices=4)
    y = y if y.ndim == 1 else y.mean(0)
    return bp(y, 300, 5000)


def render_music(grid, duration, opts=None):
    """grid: timeline grid (bpm, period, first_beat, outro_start). opts: stops (downbeat bar
    indices with a 1-beat stop before them), bed_level_db, outro_level_db."""
    o = {"stops": [2, 4, 8], "bed_db": -7.0, "outro_db": 0.0, "dips": [], **(opts or {})}
    per = grid["period"]
    fb = grid["first_beat"]
    drop = grid["outro_start"]
    bar_len = 4 * per
    drop_bar = int(round((drop - fb) / bar_len))
    n = int(np.ceil(duration * SR))
    D = {k: Bus(n) for k in ("b808", "kick", "clap", "hat", "pad", "lead", "vox", "fx")}
    rg = rng("music")
    nbars = int((duration - fb) / bar_len) + 2
    tb = lambda bar, beat: fb + (bar * 4 + beat) * per
    stops = set(o["stops"])
    for bar in range(-1, nbars):
        outro = bar >= drop_bar
        root, chord = CHORDS[bar % 4]
        t_bar = tb(bar, 0)
        if t_bar > duration + 1:
            break
        is_break = bar == drop_bar - 1  # last bar before the drop: break on its last beat
        stop_beat = 3.0 if (bar + 1) in stops or is_break else 4.0
        if bar >= 0 or True:
            # ---- 808
            for (b, L, iv, gl) in B808:
                if b >= stop_beat:
                    continue
                if not outro and b == 2.5 and bar % 2 == 0:
                    continue
                L2 = min(L, stop_beat - b)
                f1 = float(mtof(root + iv))
                f0 = float(mtof(root + gl)) if gl is not None else f1
                D["b808"].add(tb(bar, b), k808(f0, f1, L2 * per, rg, glide=0.09 if gl else 0.05), 1.0)
                if b in (0.0, 1.5) or outro:
                    D["kick"].add(tb(bar, b), kick(rg), 0.55 if outro else 0.4)
            # ---- clap on 2 & 4
            for b in (1.0, 3.0):
                if b < stop_beat:
                    D["clap"].add(tb(bar, b), clap(rg), 1.0)
            # ---- hats
            dense = outro or bar >= drop_bar - 6
            step = 0.25 if dense else 0.5
            b = 0.0
            while b < stop_beat - 1e-6:
                vel = 1.0 if abs(b - round(b)) < 1e-6 else 0.6
                D["hat"].add(tb(bar, b), hat(rg, vel=vel), 1.0, pan=0.25)
                b += step
            if dense and stop_beat == 4.0:  # triplet roll into the next bar
                for k in range(6):
                    D["hat"].add(tb(bar, 3.5) + k * per / 12, hat(rg, vel=0.45 + 0.08 * k), 1.0, pan=0.25)
            if outro and bar % 2 == 1:
                D["hat"].add(tb(bar, 2.5), hat(rg, open_=True, vel=0.7), 1.0, pan=-0.2)
            # ---- pad
            D["pad"].add(t_bar, pad_chord(chord, min(stop_beat, 4.0) * per, rg, cutoff=2600 if outro else 1500), 1.0)
            # ---- lead (outro) / sparse plucks (ChatGPT part of the bed)
            if outro:
                mel = LEAD_A if ((bar - drop_bar) // 4) % 2 == 0 else LEAD_B
                for (bb, m, L) in mel:
                    if int(bb // 4) == (bar - drop_bar) % 4:
                        D["lead"].add(tb(bar, bb % 4), lead_note(m, L * per, rg), 1.0, pan=0.0)
                for i, m in enumerate(chord[1:]):
                    D["vox"].add(t_bar, vox_note(m + 12, 4 * per * 0.95, rg), 0.5, pan=-0.6 + 0.6 * i)
            elif bar >= drop_bar - 6:  # quiet pluck motif under ChatGPT's rhyme
                for bb, m in ((0.0, chord[2] + 12), (1.5, chord[1] + 12), (2.5, chord[3] + 12)):
                    if bb < stop_beat:
                        D["lead"].add(tb(bar, bb), ins.celesta(m, 0.6, rg, decay=0.5), 0.6, pan=0.3)
    # ---- transition: riser + reverse swell into the drop, rising 808 glide in the break
    from sfxlib import riser, reverse_swell, sub_hit
    r = riser(rng("mus-riser"), dur=bar_len * 2, f0=180)
    D["fx"].add(drop - r.shape[1] / SR, r, 0.35)
    rs = reverse_swell(rng("mus-rev"), dur=1.0)
    D["fx"].add(drop - rs.shape[1] / SR, rs, 0.5)
    D["fx"].add(drop, sub_hit(rng("mus-drop"), 44.0, 1.2), 0.7)
    D["fx"].add(drop, ins.whoosh(rng("mus-crash"), dur=1.6, peak=0.05, f_lo=6000, f_hi=9000, f_end=4000), 0.25)
    # ---- mix buses
    g = {"b808": 0.60, "kick": 0.55, "clap": 0.28, "hat": 0.13, "pad": 0.30, "lead": 0.42, "vox": 0.22, "fx": 0.6}
    # kick-driven pump on pad/vox
    trig = np.abs(D["kick"].x).max(0) + np.abs(D["b808"].x).max(0) * 0.5
    env = signal.lfilter([1 - 0.9993], [1, -0.9993], trig)
    pump = 1 - 0.45 * np.clip(env / (env.max() + 1e-9) * 3, 0, 1)
    rev = make_ir(1.6, 2.4, "music-hall", predelay=0.02, width=1.0)
    mix = np.zeros_like(D["pad"].x)
    for k, bus in D.items():
        x = bus.x * g[k]
        if k in ("pad", "vox"):
            x = x * pump
        if k in ("lead", "vox", "clap", "pad"):
            x = x + convolve_bus(x, rev) * {"lead": 0.22, "vox": 0.35, "clap": 0.12, "pad": 0.2}[k]
        mix += x
    mix = mix[:, :n]
    # section levels: bed under dialogue vs outro; dips (filter + level) for fades to black
    lvl = np.ones(n)
    tt = np.arange(n) / SR
    bed = 10 ** (o["bed_db"] / 20)
    lvl = np.where(tt < drop, bed, 10 ** (o["outro_db"] / 20))
    lvl = signal.lfilter([1 - 0.999], [1, -0.999], lvl, zi=[lvl[0] * 0.999])[0]
    # the bed is darker: low-pass it more before the drop
    dark = lp(mix, 5500, 2)
    w = np.clip((tt - (drop - 0.05)) / 0.05, 0, 1)
    mix = dark * (1 - w) + mix * w
    mix = mix * lvl
    # glue: gentle bus compression + soft clip
    p = (mix ** 2).mean(0)
    p = signal.lfilter([1 - 0.9995], [1, -0.9995], p)
    ldb = 10 * np.log10(p + 1e-12)
    gdb = np.minimum(0, (-18 - ldb) * 0.5)
    mix = mix * 10 ** (gdb / 20)
    mix = np.tanh(1.2 * mix / (np.abs(mix).max() + 1e-9)) / np.tanh(1.2) * 0.9
    for (a, b) in o["dips"]:  # (start, end): muffle + duck toward a fade to black, snap back at `end`
        x = np.clip((tt - a) / max(b - a, 1e-3), 0, 1)
        back = np.clip((tt - b) / 0.03, 0, 1)
        m = np.where(tt < a, 1.0, np.where(tt < b, 1 - 0.8 * np.sin(np.pi / 2 * x) ** 2, 0.2 + 0.8 * back))
        mix = mix * m + lp(mix, 450, 2) * (1 - m) * 0.45
    fi = int(0.005 * SR)
    mix[:, :fi] *= cos_ramp(fi)
    fo = int(0.25 * SR)
    mix[:, -fo:] *= cos_ramp(fo)[::-1]
    info = {"drop": drop, "drop_bar": drop_bar, "bar_len": bar_len, "stops_before_bars": sorted(stops),
            "break": [tb(drop_bar - 1, 3.0), drop]}
    return mix, info
