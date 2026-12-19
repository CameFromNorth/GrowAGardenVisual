"""DSP / synthesis primitives for the procedural score (pure numpy + scipy).

Everything is deterministic: every random source is created through `rng(name)`.
"""
import math
import zlib

import numpy as np
from scipy import signal

SR = 48000
SEED = 1207


def rng(name):
    return np.random.default_rng((zlib.crc32(name.encode()) ^ SEED) & 0xFFFFFFFF)


# ---------------------------------------------------------------- pitch helpers
_NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def nm(name):
    """'F#4' / 'Bb3' / 'D5' -> MIDI number."""
    s = name.strip()
    pc = _NOTE[s[0].upper()]
    i = 1
    while i < len(s) and s[i] in "#b":
        pc += 1 if s[i] == "#" else -1
        i += 1
    octave = int(s[i:])
    return 12 * (octave + 1) + pc


def mtof(m):
    return 440.0 * 2.0 ** ((np.asarray(m, dtype=np.float64) - 69.0) / 12.0)


# ---------------------------------------------------------------- basic shapes
def tvec(n):
    return np.arange(n, dtype=np.float64) / SR


def cos_ramp(n):
    """0 -> 1 raised-cosine ramp of n samples (zero slope at both ends)."""
    if n <= 1:
        return np.ones(max(n, 0))
    return 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / (n - 1))


def adsr(t, a, d, s, off, r):
    """Smooth envelope: raised-cosine attack, exponential decay to sustain, cosine release at `off`."""
    a = max(a, 1e-3)
    d = max(d, 1e-3)
    r = max(r, 1e-3)

    def pre(tt):
        att = 0.5 - 0.5 * np.cos(np.pi * np.clip(tt / a, 0.0, 1.0))
        dec = s + (1.0 - s) * np.exp(-np.maximum(tt - a, 0.0) / d)
        return np.where(tt < a, att, dec)

    e = pre(t)
    eo = float(pre(np.array([off]))[0])
    rr = np.clip((t - off) / r, 0.0, 1.0)
    return np.where(t < off, e, eo * (0.5 + 0.5 * np.cos(np.pi * rr)))


def fade_edges(y, fin=0.004, fout=0.03):
    n = y.shape[-1]
    a = min(int(fin * SR), n // 2)
    b = min(int(fout * SR), n // 2)
    if a > 1:
        y[..., :a] *= cos_ramp(a)
    if b > 1:
        y[..., n - b:] *= cos_ramp(b)[::-1]
    return y


def ctrl_noise(n, rate, rg, lo=-1.0, hi=1.0):
    """Slow random control signal (smooth-ish), `rate` new values per second."""
    k = max(int(n / SR * rate) + 3, 4)
    pts = rg.uniform(lo, hi, k)
    xs = np.linspace(0, n, k)
    y = np.interp(np.arange(n), xs, pts)
    # light smoothing of the corners
    w = max(int(SR / rate / 2), 1)
    if w > 1 and n > 4 * w:
        ker = np.hanning(2 * w + 1)
        ker /= ker.sum()
        y = np.convolve(np.pad(y, w, mode="edge"), ker, mode="valid")
    return y[:n]


def pan2(x, pan):
    """Equal-power pan of mono x; pan in [-1, 1] (scalar or array)."""
    th = (np.asarray(pan) + 1.0) * np.pi / 4.0
    return np.stack([x * np.cos(th), x * np.sin(th)])


# ---------------------------------------------------------------- oscillators
def saw_blep(freq, n, phase0=0.0):
    """Band-limited (PolyBLEP) sawtooth. freq: scalar or array of length n."""
    dt = np.broadcast_to(np.asarray(freq, dtype=np.float64) / SR, (n,))
    phase = (phase0 + np.cumsum(dt)) % 1.0
    y = 2.0 * phase - 1.0
    m = phase < dt
    x = phase[m] / dt[m]
    y[m] -= x + x - x * x - 1.0
    m = phase > 1.0 - dt
    x = (phase[m] - 1.0) / dt[m]
    y[m] -= x * x + x + x + 1.0
    return y


def sine_f(freq, n, phase0=0.0):
    dt = np.broadcast_to(np.asarray(freq, dtype=np.float64) / SR, (n,))
    return np.sin(2 * np.pi * (phase0 + np.cumsum(dt)))


# ---------------------------------------------------------------- filters
def _sos(kind, fc, order=2):
    if kind == "bp":
        lo, hi = fc
        hi = min(hi, SR * 0.45)
        return signal.butter(order, [lo, hi], btype="band", fs=SR, output="sos")
    fc = min(fc, SR * 0.45)
    return signal.butter(order, fc, btype=kind, fs=SR, output="sos")


def lp(x, fc, order=2):
    return signal.sosfilt(_sos("low", fc, order), x, axis=-1)


def hp(x, fc, order=2):
    return signal.sosfilt(_sos("high", fc, order), x, axis=-1)


def bp(x, lo, hi, order=2):
    return signal.sosfilt(_sos("bp", (lo, hi), order), x, axis=-1)


def peak_bp(x, fc, q):
    b, a = signal.iirpeak(fc, q, fs=SR)
    return signal.lfilter(b, a, x, axis=-1)


# ---------------------------------------------------------------- reverb
def make_ir(rt60, length, name, predelay=0.02, bands=None, er_taps=10, width=1.0):
    """Stereo impulse response: exponentially decaying, decorrelated noise with
    frequency-dependent decay (darker tail) + a few early reflections."""
    rg = rng("ir-" + name)
    n = int(length * SR)
    t = tvec(n)
    if bands is None:
        bands = [(20, 300, 1.15), (300, 1200, 1.0), (1200, 4000, 0.65), (4000, 14000, 0.35)]
    ir = np.zeros((2, n))
    for ch in range(2):
        noise = rg.standard_normal(n)
        acc = np.zeros(n)
        for lo, hi, k in bands:
            band = signal.sosfiltfilt(_sos("bp", (lo, hi), 2), noise)
            acc += band * 10.0 ** (-3.0 * t / (rt60 * k))
        # smooth onset of the diffuse tail
        on = int(0.03 * SR)
        acc[:on] *= cos_ramp(on)
        # early reflections
        for _ in range(er_taps):
            d = int(rg.uniform(0.004, 0.06) * SR)
            acc[d] += rg.uniform(-1, 1) * 4.0 * 10.0 ** (-3.0 * d / SR / rt60)
        ir[ch] = acc
    if width < 1.0:
        mid = ir.mean(axis=0)
        ir = mid + width * (ir - mid)
    pd = int(predelay * SR)
    ir = np.concatenate([np.zeros((2, pd)), ir], axis=1)
    ir /= np.sqrt((ir ** 2).sum(axis=1).mean())
    # end fade
    m = int(0.2 * SR)
    ir[:, -m:] *= cos_ramp(m)[::-1]
    return ir


def convolve_bus(x, ir):
    n = x.shape[1]
    out = np.zeros_like(x)
    for ch in range(2):
        out[ch] = signal.oaconvolve(x[ch], ir[ch])[:n]
    return out


# ---------------------------------------------------------------- noise shaping (STFT domain)
def shaped_noise(dur, mask_fn, rg, nper=1024, color=None):
    """Noise whose time-frequency magnitude follows mask_fn(t[1,T], f[F,1]) -> (F,T)."""
    n = int(dur * SR)
    x = rg.standard_normal(n + nper)
    if color == "pink":
        b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
        a = [1, -2.494956002, 2.017265875, -0.522189400]
        x = signal.lfilter(b, a, x) * 8.0
    hop = nper // 4
    f, tt, Z = signal.stft(x, SR, nperseg=nper, noverlap=nper - hop)
    tt = tt - tt[0]
    M = mask_fn(tt[None, :], f[:, None])
    _, y = signal.istft(Z * M, SR, nperseg=nper, noverlap=nper - hop)
    y = y[:n]
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return y


def logbell(f, center, width_oct):
    lf = np.log2(np.maximum(f, 10.0) / np.maximum(center, 10.0))
    return np.exp(-0.5 * (lf / width_oct) ** 2)


def norm_peak(y, peak=1.0):
    m = np.max(np.abs(y))
    return y * (peak / m) if m > 0 else y


def rms(y):
    return float(np.sqrt(np.mean(np.asarray(y) ** 2) + 1e-20))


def norm_rms(y, db):
    return y * (10 ** (db / 20.0) / rms(y))
