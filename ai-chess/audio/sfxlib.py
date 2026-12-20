"""Synthesized SFX library (numpy only, nothing sampled). Every generator returns stereo float64
(2, n) at 48 kHz, peak-normalised to 1.0; the cue's gain sets the level.

    from sfxlib import SFX, render_sfx
    SFX["whoosh_cut"](rg, **params)

Names (params in brackets):
  whoosh_cut    short swish for hard cuts / whip pans (dur=0.38, dir=1)
  whoosh_long   long airy pass-by (dur=1.1)
  riser         noise+tone riser ending on its last sample (dur=1.6, f0=220)
  clack         wooden chess piece set down (size=1.0)
  slam          heavy piece slam: clack + body thump + board ring (size=1.0)
  shimmer       soft glow shimmer (dur=1.2, root=84 midi)
  tick          UI tick for the sidebar highlight (pitch=2400)
  error         error buzz / sting for red flashes (dur=0.42)
  sub_hit       sub impact (f0=55, decay=0.9)
  reverse_swell reverse swell into a hit (dur=1.2), ends exactly at its end
  mate_hit      checkmate impact: sub_hit + slam + bright crack + tail
  glitch        glitch burst (dur=0.35)
  bass_drop     pitch-dive bass drop for the transition into the edit (dur=1.6)
  flash         white-flash impact (bright crack + air) for edit flashes
  boom          deep cinematic boom (from instruments.py)
"""
import os
import sys

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth import (SR, bp, cos_ramp, fade_edges, hp, logbell, lp, make_ir, convolve_bus, norm_peak, pan2,  # noqa: E402
                   rng, saw_blep, shaped_noise, sine_f, tvec)
import instruments as ins  # noqa: E402


def _st(y, width=0.0, rg=None):
    """mono -> stereo, optional decorrelated width."""
    if y.ndim == 2:
        return y
    if width <= 0:
        return np.vstack([y, y])
    rg = rg or np.random.default_rng(0)
    d = int(rg.uniform(0.004, 0.011) * SR)
    r = np.concatenate([np.zeros(d), y[:-d]])
    return np.vstack([y, (1 - width) * y + width * r])


def _room(x, amt=0.12, rt=0.5, name="sfx-room"):
    ir = make_ir(rt, rt * 1.5, name, predelay=0.01, width=0.9)
    pad = np.zeros((2, int(rt * 1.5 * SR)))
    xx = np.concatenate([x, pad], axis=1)
    return xx + amt * convolve_bus(xx, ir)


def whoosh_cut(rg, dur=0.38, dir=1):
    def mask(t, f):
        x = np.clip(t / dur, 0, 1)
        c = 400 * (5200 / 400) ** np.sin(np.pi * x * 0.9)
        amp = np.sin(np.pi * x ** 0.55) ** 2.2
        return logbell(f, c, 1.1) * amp
    y = shaped_noise(dur, mask, rg, color="pink")
    y = fade_edges(y, 0.005, 0.03)
    return norm_peak(pan2(y, np.linspace(-0.7 * dir, 0.7 * dir, len(y))))


def whoosh_long(rg, dur=1.1):
    return ins.whoosh(rg, dur=dur, peak=0.62, f_lo=250, f_hi=2600, f_end=600, width=0.8)


def riser(rg, dur=1.6, f0=220.0):
    n = int(dur * SR)
    t = tvec(n)
    x = t / dur

    def mask(tt, f):
        xx = np.clip(tt / dur, 0, 1)
        return logbell(f, 500 + 6500 * xx ** 1.6, 0.9) * xx ** 2.2
    nz = np.vstack([shaped_noise(dur, mask, rg, color="pink") for _ in range(2)])
    f = f0 * 2 ** (2.0 * x ** 1.8)  # two-octave tonal sweep
    tone = sum(saw_blep(f * d, n) for d in (1.0, 1.006, 0.994)) / 3
    tone = lp(tone, 2500) * x ** 2.5
    trem = 1 + 0.35 * np.sin(2 * np.pi * (4 + 14 * x ** 2) * t)
    y = norm_peak(nz) * 0.8 + 0.35 * _st(norm_peak(tone) * trem, 0.6, rg)
    y = fade_edges(y, 0.05, 0.004)
    return norm_peak(y)


def clack(rg, size=1.0):
    """Hardwood piece on a wooden board: sharp click + a few short modal wood resonances."""
    n = int(0.35 * SR)
    t = tvec(n)
    click = hp(rg.standard_normal(n), 2500) * np.exp(-t / 0.0012)
    modes = [(1150, 0.045), (1720, 0.030), (2650, 0.020), (3900, 0.012), (760, 0.060)]
    body = sum(np.sin(2 * np.pi * f / size * t + rg.uniform(0, 6)) * np.exp(-t / d) * a
               for (f, d), a in zip(modes, (1.0, 0.8, 0.6, 0.4, 0.5)))
    knock = bp(rg.standard_normal(n), 500, 2500) * np.exp(-t / 0.010) * 1.2
    y = 0.8 * click + body + knock
    y[: int(0.0005 * SR)] *= cos_ramp(int(0.0005 * SR))
    st = _st(norm_peak(y), 0.3, rg)
    return norm_peak(_room(st, 0.10, 0.35, "clack-room"))


def slam(rg, size=1.0):
    c = clack(rg, size=size * 1.15)
    n = int(0.9 * SR)
    t = tvec(n)
    thump = np.sin(2 * np.pi * np.cumsum(60 + 70 * np.exp(-t / 0.025)) / SR) * np.exp(-t / 0.14)
    ring = sum(np.sin(2 * np.pi * f * t) * np.exp(-t / 0.07) * a for f, a in ((180, 0.4), (265, 0.25), (410, 0.15)))
    low = np.tanh(2.0 * (thump + ring))
    out = np.zeros((2, max(c.shape[1], n)))
    out[:, : c.shape[1]] += c
    out[:, :n] += 0.9 * _st(low)
    return norm_peak(out)


def shimmer(rg, dur=1.2, root=84):
    n = int(dur * SR)
    t = tvec(n)
    out = np.zeros((2, n))
    notes = [root, root + 7, root + 12, root + 16, root + 19, root + 24]
    for i, m in enumerate(notes):
        f = 440 * 2 ** ((m - 69) / 12)
        on = rg.uniform(0.0, 0.35) * dur
        env = np.clip((t - on) / 0.04, 0, 1) * np.exp(-np.maximum(t - on, 0) / (0.35 + 0.1 * rg.random()))
        tw = 1 + 0.5 * np.sin(2 * np.pi * rg.uniform(5, 11) * t)
        y = np.sin(2 * np.pi * f * t + rg.uniform(0, 6)) * env * tw
        out += pan2(y, rg.uniform(-0.8, 0.8)) / (1 + 0.3 * i)

    def mask(tt, ff):
        xx = np.clip(tt / dur, 0, 1)
        return logbell(ff, 9000, 0.5) * np.sin(np.pi * xx) ** 2
    air = shaped_noise(dur, mask, rg)
    out += 0.25 * _st(norm_peak(air), 0.8, rg)
    return norm_peak(_room(fade_edges(out, 0.01, 0.2), 0.3, 0.9, "shimmer-room"))


def tick(rg, pitch=2400.0):
    n = int(0.09 * SR)
    t = tvec(n)
    y = np.sin(2 * np.pi * pitch * t) * np.exp(-t / 0.012) + 0.5 * np.sin(2 * np.pi * pitch * 1.5 * t) * np.exp(-t / 0.006)
    y += 0.3 * hp(rg.standard_normal(n), 4000) * np.exp(-t / 0.0015)
    return norm_peak(_st(fade_edges(y, 0.0005, 0.01)))


def error(rg, dur=0.42):
    """Two-hit 'wrong' buzzer: detuned saws a minor 2nd apart through a nasal band + a low thud."""
    n = int(dur * SR)
    t = tvec(n)
    f = 146.8 * (1 - 0.04 * t / dur)
    y = saw_blep(f, n) + saw_blep(f * 1.0595, n) + 0.6 * saw_blep(f * 0.5, n)
    y = bp(y, 300, 3200, 2)
    y = signal.lfilter(*signal.iirpeak(1100, 2.5, fs=SR), y) * 0.7 + y * 0.5
    gate = np.where((t % 0.21) < 0.17, 1.0, 0.15)
    gate = np.convolve(gate, np.ones(240) / 240, mode="same")
    env = np.exp(-t / 0.5) * gate
    thud = np.sin(2 * np.pi * np.cumsum(55 + 60 * np.exp(-t / 0.02)) / SR) * np.exp(-t / 0.12)
    y = np.tanh(1.8 * norm_peak(y * env)) + 0.8 * thud
    return norm_peak(_room(_st(fade_edges(y, 0.002, 0.04), 0.3, rg), 0.12, 0.4, "err-room"))


def sub_hit(rg, f0=55.0, decay=0.9):
    n = int(min(decay * 4, 2.5) * SR)
    t = tvec(n)
    f = f0 + f0 * 1.6 * np.exp(-t / 0.035)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / decay)
    y = np.tanh(2.2 * y) / np.tanh(2.2)
    click = hp(rg.standard_normal(n), 1500) * np.exp(-t / 0.002) * 0.25
    return norm_peak(_st(fade_edges(y + click, 0.0, 0.2)))


def reverse_swell(rg, dur=1.2):
    return ins.reverse_swell(rg, dur)


def mate_hit(rg):
    a = sub_hit(rg, 48.0, 1.3)
    b = slam(rg, 1.25)
    c = flash(rg)
    n = max(a.shape[1], b.shape[1], c.shape[1])
    out = np.zeros((2, n))
    for s, g in ((a, 1.0), (b, 0.7), (c, 0.45)):
        out[:, : s.shape[1]] += g * s
    return norm_peak(_room(out, 0.25, 1.6, "mate-room"))


def glitch(rg, dur=0.35):
    n = int(dur * SR)
    out = np.zeros(n)
    i = 0
    while i < n:
        L = int(rg.choice([0.012, 0.018, 0.025, 0.04]) * SR)
        kind = rg.choice(4, p=[0.35, 0.3, 0.27, 0.08])
        t = tvec(L)
        if kind == 0:
            seg = np.sign(np.sin(2 * np.pi * rg.uniform(200, 2000) * t))
        elif kind == 1:
            seg = rg.standard_normal(L)
            seg = np.round(seg * 4) / 4
        elif kind == 2:
            seg = saw_blep(rg.uniform(80, 600), L)
        else:
            seg = np.zeros(L)
        rep = rg.integers(1, 4) if kind != 3 else 1
        seg = np.tile(seg, rep)[: n - i]
        out[i:i + len(seg)] = seg * rg.uniform(0.4, 1.0)
        i += len(seg)
    out = np.round(out * 12) / 12  # bit-crush
    out = signal.lfilter([1], [1, -0.2], out)
    st = np.vstack([out, np.roll(out, int(0.003 * SR))])
    return norm_peak(fade_edges(st, 0.001, 0.01))


def bass_drop(rg, dur=1.6):
    n = int(dur * SR)
    t = tvec(n)
    f = 35 + 140 * np.exp(-t / 0.28)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR)
    y += 0.4 * np.sin(2 * np.pi * np.cumsum(2 * f) / SR)
    env = np.exp(-t / (dur * 0.45))
    a = int(0.004 * SR)
    env[:a] *= cos_ramp(a)
    y = np.tanh(2.5 * y * env) / np.tanh(2.5)
    nz = lp(rg.standard_normal(n), 400) * np.exp(-t / 0.08) * 0.5
    return norm_peak(_st(fade_edges(y + nz, 0.0, 0.25)))


def flash(rg):
    n = int(0.8 * SR)
    t = tvec(n)
    crack = hp(rg.standard_normal(n), 3000) * np.exp(-t / 0.025)
    body = bp(rg.standard_normal(n), 400, 4000) * np.exp(-t / 0.06) * 0.6
    st = _st(crack + body, 0.7, rg)
    return norm_peak(_room(fade_edges(st, 0.0005, 0.1), 0.35, 1.0, "flash-room"))


def boom(rg):
    y = ins.boom(rg, f0=70, f1=30, decay=1.2)
    return norm_peak(_st(y))


SFX = {"whoosh_cut": whoosh_cut, "whoosh_long": whoosh_long, "riser": riser, "clack": clack, "slam": slam,
       "shimmer": shimmer, "tick": tick, "error": error, "sub_hit": sub_hit, "reverse_swell": reverse_swell,
       "mate_hit": mate_hit, "glitch": glitch, "bass_drop": bass_drop, "flash": flash, "boom": boom}
# sounds whose END is the sync point (cue time = when they land), so they are placed ending at t
END_ANCHORED = {"riser", "reverse_swell"}


def render_sfx(cues, duration):
    """cues: [{t, name, gain(dB), pan(-1..1), ...params}] -> stereo (2, n)."""
    n = int(np.ceil(duration * SR))
    out = np.zeros((2, n + SR * 4))
    for i, c in enumerate(cues):
        fn = SFX[c["name"]]
        params = {k: v for k, v in c.items() if k not in ("t", "name", "gain", "pan", "shot", "note")}
        y = fn(rng(f"sfx-{c['name']}-{i}-{c['t']:.3f}"), **params)
        p = float(c.get("pan", 0.0))
        if p:
            th = (p + 1) * np.pi / 4
            y = y * np.array([[np.cos(th) * np.sqrt(2)], [np.sin(th) * np.sqrt(2)]])
        g = 10 ** (float(c.get("gain", 0.0)) / 20)
        s = int(round(c["t"] * SR)) - (y.shape[1] if c["name"] in END_ANCHORED else 0)
        if s < 0:
            y, s = y[:, -s:], 0
        out[:, s:s + y.shape[1]] += g * y
    return out[:, :n]
