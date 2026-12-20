"""Instrument voices (music) and sound-effect generators. All return float64 arrays
(mono shape (n,) or stereo shape (2, n)) starting at t=0 of the event."""
import numpy as np
from scipy import signal

from synth import (SR, tvec, adsr, cos_ramp, fade_edges, ctrl_noise, pan2, saw_blep, sine_f,
                   lp, hp, bp, peak_bp, shaped_noise, logbell, norm_peak, mtof)


# ================================================================ MUSIC VOICES
def string_note(midi, off, rg, atk=1.2, rel=1.6, voices=5, spread=13.0, sub=0.35, trem=0.0):
    """Warm ensemble-string / pad voice: detuned PolyBLEP saw stack with slow drift,
    each voice panned differently (stereo width). Filtering happens on the bus."""
    n = int((off + rel) * SR) + 1
    t = tvec(n)
    f0 = float(mtof(midi))
    out = np.zeros((2, n))
    for v in range(voices):
        pos = (v / (voices - 1)) * 2 - 1 if voices > 1 else 0.0
        cents = spread * pos + rg.normal(0, 1.5)
        drift = 3.5 * np.sin(2 * np.pi * rg.uniform(0.13, 0.31) * t + rg.uniform(0, 6.28))
        f = f0 * 2.0 ** ((cents + drift) / 1200.0)
        s = saw_blep(f, n, rg.uniform())
        am = 1.0 + 0.13 * np.sin(2 * np.pi * rg.uniform(0.08, 0.25) * t + rg.uniform(0, 6.28))
        out += pan2(s * am, 0.75 * pos)
    out *= 1.0 / np.sqrt(voices)
    if sub:
        out += sub * np.sin(2 * np.pi * f0 * t + rg.uniform(0, 6.28))[None, :]
    env = adsr(t, atk, 0.8, 0.85, off, rel)
    if trem:
        env = env * (1.0 - trem * (0.5 + 0.5 * np.sin(2 * np.pi * 7.5 * t)))
    return out * env


def choir_note(midi, off, rg, atk=1.4, rel=2.0, voices=4):
    """'Aah' voice source (detuned saws with delayed vibrato); formants applied on the bus."""
    n = int((off + rel) * SR) + 1
    t = tvec(n)
    f0 = float(mtof(midi))
    vib_depth = 14.0 * np.clip((t - 0.6) / 1.2, 0, 1)
    out = np.zeros((2, n))
    for v in range(voices):
        pos = (v / (voices - 1)) * 2 - 1
        cents = 9.0 * pos + rg.normal(0, 2) + vib_depth * np.sin(2 * np.pi * rg.uniform(4.6, 5.6) * t + rg.uniform(0, 6.28))
        s = saw_blep(f0 * 2 ** (cents / 1200.0), n, rg.uniform())
        out += pan2(s, 0.8 * pos)
    return out * adsr(t, atk, 1.0, 0.9, off, rel) / np.sqrt(voices)


def brass_note(midi, off, rg, atk=0.08, rel=1.8, voices=3):
    n = int((off + rel) * SR) + 1
    t = tvec(n)
    f0 = float(mtof(midi))
    out = np.zeros((2, n))
    for v in range(voices):
        pos = (v / (voices - 1)) * 2 - 1
        cents = 6.0 * pos + rg.normal(0, 1)
        out += pan2(saw_blep(f0 * 2 ** (cents / 1200.0), n, rg.uniform()), 0.5 * pos)
    return out * adsr(t, atk, 0.5, 1.0, off, rel) / np.sqrt(voices)


def celesta(midi, vel, rg, decay=1.0):
    """Soft celesta / music-box: mostly fundamental, a few weak inharmonic partials."""
    f = float(mtof(midi))
    tau = float(np.clip(2.2 * (587.0 / f) ** 0.5, 0.7, 4.0)) * decay
    n = int(min(tau * 5.0, 9.0) * SR)
    t = tvec(n)
    y = np.zeros(n)
    for r, a, dk in [(1.0, 1.0, 1.0), (2.0, 0.22, 0.45), (3.0, 0.06, 0.25), (4.17, 0.05, 0.12), (6.3, 0.015, 0.05)]:
        if f * r < 11000:
            y += a * np.exp(-t / (tau * dk)) * np.sin(2 * np.pi * f * r * t + rg.uniform(0, 0.3))
    a = int(0.004 * SR)
    y[:a] *= cos_ramp(a)
    return fade_edges(y * vel, 0.0, 0.08)


def harp(midi, vel, rg, damp=1.0, bright=1.0):
    """Additive plucked string: per-harmonic exponential decay, pluck-position spectrum."""
    f = float(mtof(midi))
    tau1 = float(np.clip(3.2 * (220.0 / f) ** 0.5, 0.5, 6.0)) * damp
    n = int(min(tau1 * 4.0, 8.0) * SR)
    t = tvec(n)
    p = 0.12 + 0.05 * rg.random()
    y = np.zeros(n)
    for k in range(1, 18):
        fk = k * f * np.sqrt(1 + 1.2e-4 * k * k)
        if fk > 9000:
            break
        ak = abs(np.sin(np.pi * k * p)) / k ** 1.15 * bright ** (k - 1)
        tk = tau1 / (1.0 + 0.55 * (k - 1))
        y += ak * np.exp(-t / tk) * np.sin(2 * np.pi * fk * t)
    a = int(0.0025 * SR)
    y[:a] *= cos_ramp(a)
    return fade_edges(y * vel, 0.0, 0.1)


def glass_tone(midi, dur, rg, droop=-45.0):
    """The single 'dying' tone: soft glassy tone, flickering tremolo, sagging pitch, decays to nothing."""
    n = int(dur * SR)
    t = tvec(n)
    x = t / dur
    f = float(mtof(midi)) * 2 ** (droop * x ** 2 / 1200.0)
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.sin(ph) + 0.12 * np.sin(2 * ph) + 0.04 * np.sin(3 * ph)
    flick = 1.0 - 0.35 * x * (0.5 + 0.5 * np.sin(2 * np.pi * (5.0 + 3 * x) * t))
    env = np.exp(-3.2 * x) * (0.5 + 0.5 * np.cos(np.pi * x))
    a = int(0.05 * SR)
    env[:a] *= cos_ramp(a)
    return y * flick * env


def shimmer(midis, dur, rg, atk=1.5, rel=2.0, flicker=0.7):
    """Glassy high cluster of sine partials with random twinkling amplitude (stereo)."""
    n = int((dur + rel) * SR)
    t = tvec(n)
    out = np.zeros((2, n))
    for m in midis:
        f = float(mtof(m)) * 2 ** (rg.normal(0, 3) / 1200.0)
        vib = 1 + 0.0015 * np.sin(2 * np.pi * rg.uniform(3, 6) * t)
        s = sine_f(f * vib, n, rg.uniform())
        amp = 1.0 - flicker * (0.5 + 0.5 * ctrl_noise(n, rg.uniform(3, 7), rg))
        out += pan2(s * amp, rg.uniform(-0.9, 0.9))
    env = adsr(t, atk, 1.0, 1.0, dur, rel)
    return out * env / max(len(midis), 1) ** 0.5


def drone(midis, dur, rg, atk=3.0, rel=3.0, cutoff=380.0, beat=0.18):
    """Low hollow drone: pairs of slightly detuned soft saws + sines, low-passed."""
    n = int((dur + rel) * SR)
    t = tvec(n)
    out = np.zeros((2, n))
    for i, m in enumerate(midis):
        f = float(mtof(m))
        for side in (-1, 1):
            ff = f + side * beat * (1 + 0.3 * i)
            s = 0.55 * saw_blep(ff, n, rg.uniform()) + np.sin(2 * np.pi * ff * t + rg.uniform(0, 6.28))
            out += pan2(s, 0.5 * side)
    out = lp(out, cutoff, 2)
    env = adsr(t, atk, 1.0, 1.0, dur, rel)
    breath = 1.0 + 0.15 * ctrl_noise(n, 0.4, rg)
    return out * env * breath / len(midis)


def low_pulse(f0, rg, vel=1.0, decay=0.45, drive=1.6):
    """Soft sub-bass pulse (with saturation harmonics so it reads on small speakers)."""
    n = int((decay * 6) * SR)
    t = tvec(n)
    f = f0 * (1 + 0.25 * np.exp(-t / 0.03))
    y = np.sin(2 * np.pi * np.cumsum(f) / SR)
    env = np.exp(-t / decay)
    a = int(0.012 * SR)
    env[:a] *= cos_ramp(a)
    y = np.tanh(drive * y * env) / np.tanh(drive)
    return fade_edges(y * vel, 0.0, 0.1)


# ================================================================ SOUND EFFECTS
def boom(rg, f0=70.0, f1=30.0, glide=0.35, decay=1.8, drive=2.2, noise=0.35, dur=None):
    """Deep impact: gliding sine + low noise burst, saturated."""
    dur = dur or decay * 4.5
    n = int(dur * SR)
    t = tvec(n)
    f = f1 + (f0 - f1) * np.exp(-t / glide)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / decay)
    nb = lp(rg.standard_normal(n), 220.0, 2) * np.exp(-t / 0.12) * noise * 3.0
    y = y + nb
    a = int(0.003 * SR)
    y[:a] *= cos_ramp(a)
    y = np.tanh(drive * y) / np.tanh(drive)
    y = hp(y, 22.0, 2)
    return fade_edges(y, 0.0, 0.3)


def drum_hit(rg, f0=95.0, f1=52.0, decay=0.9):
    n = int(decay * 5 * SR)
    t = tvec(n)
    f = f1 + (f0 - f1) * np.exp(-t / 0.06)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / decay)
    skin = bp(rg.standard_normal(n), 120, 900, 2) * np.exp(-t / 0.05) * 0.6
    y = y + skin
    a = int(0.002 * SR)
    y[:a] *= cos_ramp(a)
    return fade_edges(np.tanh(1.5 * y) / np.tanh(1.5), 0.0, 0.2)


def whoosh(rg, dur=1.3, peak=0.75, f_lo=280.0, f_hi=1700.0, f_end=500.0, width=0.9, pan_from=-0.6, pan_to=0.6):
    """Air whoosh: band of noise sweeping up to a peak (at `peak` fraction) and back down."""
    tp = dur * peak

    def mask(t, f):
        up = np.clip(t / tp, 0, 1)
        down = np.clip((t - tp) / (dur - tp), 0, 1)
        c = np.where(t <= tp, f_lo * (f_hi / f_lo) ** up, f_hi * (f_end / f_hi) ** down)
        amp = np.where(t <= tp, up ** 2.5, np.exp(-4.0 * down) * (1 - down))
        return logbell(f, c, width) * amp

    y = shaped_noise(dur, mask, rg, color="pink")
    y = fade_edges(y, 0.02, 0.05)
    n = len(y)
    pan = np.linspace(pan_from, pan_to, n)
    return pan2(norm_peak(y), pan)


def falling_whoosh(rg, dur=2.6):
    def mask(t, f):
        x = np.clip(t / dur, 0, 1)
        c = 3200.0 * (90.0 / 3200.0) ** (x ** 0.7)
        amp = np.clip(t / 0.15, 0, 1) * (1 - x) ** 2.2
        return logbell(f, c, 1.1) * amp

    y = shaped_noise(dur, mask, rg, color="pink")
    y = fade_edges(y, 0.02, 0.2)
    return pan2(norm_peak(y), np.linspace(0.3, -0.3, len(y)))


def wind(rg, dur, gust_rate=0.35, center=550.0, cold=False):
    """Wind bed: wandering band of noise with gusts, faint whistle."""
    k = int(dur * 2) + 4
    gust_pts = rg.uniform(0.25, 1.0, k)
    cen_pts = rg.uniform(-0.6, 0.6, k)

    def mask(t, f):
        tt = t / dur * (k - 1)
        g = np.interp(tt, np.arange(k), gust_pts)
        cc = center * 2 ** np.interp(tt, np.arange(k), cen_pts)
        base = logbell(f, cc, 1.3 if not cold else 0.9) * g
        whistle = logbell(f, cc * 3.1, 0.06) * 0.25 * g ** 2 if cold else 0
        return base + whistle

    out = np.stack([shaped_noise(dur, mask, rg, nper=2048, color="pink") for _ in range(2)])
    out = fade_edges(out, 1.0, 1.5)
    return norm_peak(out)


def thunder(rg, dur=3.8, distance=0.8):
    n_b = 9
    times = np.sort(rg.uniform(0.0, dur * 0.6, n_b))
    amps = rg.uniform(0.3, 1.0, n_b)

    def mask(t, f):
        env = np.zeros_like(t)
        for tb, ab in zip(times, amps):
            env = env + ab * np.where(t >= tb, np.exp(-(t - tb) / 0.45), np.exp((t - tb) / 0.08))
        swell = np.clip(t / 0.4, 0, 1) * np.clip((dur - t) / 1.2, 0, 1)
        fc = 260.0 * (1.2 - distance)
        return (1.0 / (1.0 + (f / fc) ** 3)) * (f > 25) * env * swell

    y = shaped_noise(dur, mask, rg, nper=2048, color="pink")
    out = np.stack([y, shaped_noise(dur, mask, rg, nper=2048, color="pink")])
    return norm_peak(fade_edges(out, 0.05, 0.5))


def rumble(rg, dur=3.0, fc=140.0, tremor=0.0, grit=0.3):
    """Stone / earth rumble: brown-ish low noise + gritty grinding layer (+ tremor AM)."""
    n = int(dur * SR)
    t = tvec(n)
    out = np.zeros((2, n))
    env = np.clip(t / 0.5, 0, 1) ** 1.5 * np.clip((dur - t) / 1.0, 0, 1)
    for ch in range(2):
        x = rg.standard_normal(n)
        low = lp(lp(x, fc, 2), fc * 1.3, 2)
        low /= np.max(np.abs(low)) + 1e-9
        g = bp(rg.standard_normal(n), 180, 900, 2)
        # grinding: random amplitude jitter
        jitter = np.clip(ctrl_noise(n, 22.0, rg, 0, 1), 0, 1) ** 3
        g = g / (np.max(np.abs(g)) + 1e-9) * jitter * grit
        y = low + g
        if tremor:
            y *= 1.0 - tremor * (0.5 + 0.5 * np.sin(2 * np.pi * (6.5 + 1.5 * np.sin(2 * np.pi * 0.3 * t)) * t))
        out[ch] = y * env
    return norm_peak(fade_edges(out, 0.05, 0.3))


def crackle(rg, dur=1.6, density=40.0):
    """Fire embers: sparse tiny filtered grains."""
    n = int(dur * SR)
    y = np.zeros((2, n))
    count = int(dur * density)
    for _ in range(count):
        i = int(rg.uniform(0, n - 600))
        L = int(rg.uniform(0.0015, 0.004) * SR)
        g = rg.standard_normal(L) * np.exp(-np.arange(L) / (L / 4))
        g *= cos_ramp(L)[::-1] ** 0.5
        a = rg.uniform(0.2, 1.0) ** 2
        p = rg.uniform(-0.8, 0.8)
        th = (p + 1) * np.pi / 4
        y[0, i:i + L] += g * a * np.cos(th)
        y[1, i:i + L] += g * a * np.sin(th)
    y = bp(y, 1500, 7000, 2)
    env = np.clip(np.linspace(0, 1, n) * 4, 0, 1) * np.linspace(1, 0, n) ** 1.5
    return norm_peak(y * env)


def modal_ping(rg, f0, dur=0.6, ratios=(1.0, 2.32, 4.25, 6.63), decay=0.25):
    n = int(dur * SR)
    t = tvec(n)
    y = np.zeros(n)
    for i, r in enumerate(ratios):
        f = f0 * r
        if f > 12000:
            continue
        y += (0.8 ** i) * np.exp(-t / (decay / (1 + 0.6 * i))) * np.sin(2 * np.pi * f * t + rg.uniform(0, 6.28))
    a = int(0.0008 * SR)
    y[:a] *= cos_ramp(a)
    return fade_edges(y, 0.0, 0.05)


def ice_chirp(rg, f_start=3200.0, f_end=380.0, dur=0.35):
    """Dispersive 'pew' of lake ice: fast falling sine sweep."""
    n = int(dur * SR)
    t = tvec(n)
    f = f_end + (f_start - f_end) * np.exp(-t / (dur * 0.22))
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (dur * 0.35))
    a = int(0.002 * SR)
    y[:a] *= cos_ramp(a)
    return fade_edges(y, 0.0, 0.03)


def ice_crack(rg, size=1.0):
    """Sharp filtered-noise transient + resonant pings + a dispersive chirp."""
    n = int(1.2 * SR)
    t = tvec(n)
    burst = hp(rg.standard_normal(n), 900, 2) * np.exp(-t / (0.004 + 0.006 * size))
    a = int(0.0006 * SR)
    burst[:a] *= cos_ramp(a)
    y = burst * 0.9
    for _ in range(3):
        p = modal_ping(rg, rg.uniform(900, 2400), 0.7, decay=rg.uniform(0.12, 0.3))
        y[:len(p)] += 0.35 * p
    c = ice_chirp(rg, rg.uniform(2400, 4200), rg.uniform(250, 500), rg.uniform(0.25, 0.45))
    off = int(rg.uniform(0.005, 0.03) * SR)
    y[off:off + len(c)] += 0.45 * c
    # low thump body
    y += lp(rg.standard_normal(n), 160, 2) * np.exp(-t / 0.05) * 1.2 * size
    y = lp(y, 9000, 2)
    return fade_edges(norm_peak(y), 0.0, 0.1)


def shatter(rg, dur=2.2):
    """Big ice shatter: boom + crack + dense decaying cloud of glassy fragments."""
    n = int(dur * SR)
    out = np.zeros((2, n))
    b = boom(rg, 80, 32, 0.25, 0.9, drive=2.5, dur=dur)
    out += 0.9 * b[None, :n] if len(b) >= n else np.pad(b, (0, n - len(b)))[None, :]
    c = ice_crack(rg, 2.0)
    out[:, :len(c)] += 0.8 * c[None, :]
    count = 140
    for k in range(count):
        tt = rg.exponential(0.35)
        if tt > dur - 0.6:
            continue
        i = int(tt * SR)
        p = modal_ping(rg, rg.uniform(1800, 6500), 0.5, ratios=(1.0, 2.76, 5.4), decay=rg.uniform(0.04, 0.16))
        a = rg.uniform(0.1, 0.5) * np.exp(-tt / 0.6)
        pp = pan2(p * a, rg.uniform(-0.95, 0.95))
        L = min(len(p), n - i)
        out[:, i:i + L] += pp[:, :L]
    # noise spray
    t = tvec(n)
    spray = hp(rg.standard_normal((2, n)), 2500, 2) * np.exp(-t / 0.25) * 0.25
    out += spray
    out = lp(out, 10000, 2)
    return norm_peak(fade_edges(out, 0.0, 0.4))


def drip(rg, f0=None):
    """Cavern water drip: short sine 'plip' with fast upward pitch glide."""
    f0 = f0 or rg.uniform(700, 1300)
    dur = 0.12
    n = int(dur * SR)
    t = tvec(n)
    f = f0 * (1 + 0.6 * (1 - np.exp(-t / 0.012)))
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.025)
    a = int(0.0015 * SR)
    y[:a] *= cos_ramp(a)
    return fade_edges(y, 0.0, 0.02)


def chain_groan(rg, dur=2.6, fc=62.0):
    """Metallic chain groan: low inharmonic FM with stick-slip creak modulation."""
    n = int(dur * SR)
    t = tvec(n)
    fcar = fc * (1 + 0.04 * ctrl_noise(n, 1.5, rg))
    idx = 1.8 + 1.6 * (0.5 + 0.5 * ctrl_noise(n, 2.0, rg))
    mod = np.sin(2 * np.pi * np.cumsum(fcar * 1.414) / SR)
    car = np.sin(2 * np.pi * np.cumsum(fcar) / SR + idx * mod)
    car2 = np.sin(2 * np.pi * np.cumsum(fcar * 2.73) / SR + 0.8 * idx * mod)
    y = car + 0.45 * car2
    # stick-slip creak: pulse train with wandering rate
    rate = 14 + 10 * (0.5 + 0.5 * ctrl_noise(n, 1.2, rg))
    ph = np.cumsum(rate) / SR
    creak = (0.5 + 0.5 * np.cos(2 * np.pi * ph)) ** 6
    y = y * (0.55 + 0.45 * creak)
    y = bp(y, 50, 1100, 2)
    env = adsr(t, dur * 0.35, 0.5, 1.0, dur * 0.6, dur * 0.4)
    return norm_peak(fade_edges(y * env, 0.01, 0.1))


def glow_hum(rg, dur, f0=146.83, atk=1.0):
    """Magical glow hum: harmonic tone with slow beating, swelling."""
    n = int(dur * SR)
    t = tvec(n)
    out = np.zeros((2, n))
    for k, a in [(1, 1.0), (2, 0.5), (3, 0.25), (4, 0.12), (6, 0.05)]:
        for side, det in ((-1, -0.35), (1, 0.4)):
            out += pan2(a * np.sin(2 * np.pi * (f0 * k + det * k) * t + rg.uniform(0, 6.28)), 0.5 * side)
    env = np.clip(t / atk, 0, 1) ** 2 * (0.7 + 0.3 * np.clip(t / dur, 0, 1))
    out = out * env * (1 + 0.2 * np.sin(2 * np.pi * 0.7 * t))
    return norm_peak(fade_edges(out, 0.05, 0.25))


def air_swell(rg, dur=2.6, center=3500.0):
    def mask(t, f):
        x = np.clip(t / dur, 0, 1)
        return logbell(f, center * (0.6 + 0.6 * x), 0.8) * np.sin(np.pi * x) ** 2

    out = np.stack([shaped_noise(dur, mask, rg, color="pink") for _ in range(2)])
    return norm_peak(fade_edges(out, 0.05, 0.1))


def reverse_swell(rg, dur=1.4):
    """Rising 'reverse' noise swell ending abruptly (but click-free) into a hit."""
    def mask(t, f):
        x = np.clip(t / dur, 0, 1)
        return logbell(f, 600 + 2400 * x, 1.2) * x ** 3

    out = np.stack([shaped_noise(dur, mask, rg, color="pink") for _ in range(2)])
    return norm_peak(fade_edges(out, 0.05, 0.03))


def flame_puff(rg, dur=0.45, fc=700.0):
    def mask(t, f):
        x = np.clip(t / dur, 0, 1)
        return logbell(f, fc, 1.0) * np.sin(np.pi * x ** 0.6) ** 2

    y = shaped_noise(dur, mask, rg, color="pink")
    return norm_peak(fade_edges(y, 0.01, 0.05))
