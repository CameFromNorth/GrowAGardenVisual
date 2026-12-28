"""Original synthesized sound design for Stil 2 (no voice, no samples).

Layers (all generated here, deterministic, project-owned / CC0):
  bed      low drone pad + heartbeat sub pulse on the beat grid, tension follows the story
  air      camera whoosh: band-passed noise whose level/brightness follow camera speed
  events   piece landings, captures (impact + sub drop), arrow zips, badge chimes,
           shatter glass, flash air-bursts with a reverse pre-swell, riser into the key
           move, mate accent (boom + low chord + shimmer)
Mixed, reverbed, normalised to -16 LUFS integrated with a true-peak ceiling of -1 dBTP.
"""
from __future__ import annotations

import math

import numpy as np
import soundfile as sf
from scipy import signal

from .timeline import Timeline, camera_state

SR = 48000
TARGET_LUFS = -16.0
CEIL_DBTP = -1.0


def _t(dur):
    return np.arange(int(dur * SR)) / SR


def _env(n, a, d, curve=4.0):
    """attack (s) + exponential decay to ~0 over d seconds."""
    t = np.arange(n) / SR
    att = np.clip(t / max(a, 1e-4), 0, 1)
    dec = np.exp(-curve * np.clip(t - a, 0, None) / max(d, 1e-4))
    return att * dec


def _noise(n, rng):
    return rng.standard_normal(n).astype(np.float64)


def _bp(x, lo, hi, order=2):
    sos = signal.butter(order, [lo, hi], btype="band", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def _lp(x, f, order=2):
    return signal.sosfilt(signal.butter(order, f, btype="low", fs=SR, output="sos"), x)


def _hp(x, f, order=2):
    return signal.sosfilt(signal.butter(order, f, btype="high", fs=SR, output="sos"), x)


def _sweep_sine(f0, f1, dur, exp=True):
    t = _t(dur)
    if exp:
        k = math.log(f1 / f0) / dur
        ph = 2 * math.pi * f0 * (np.exp(k * t) - 1) / k
    else:
        ph = 2 * math.pi * (f0 * t + (f1 - f0) * t * t / (2 * dur))
    return np.sin(ph)


# ----------------------------------------------------------------- one-shots
def s_tock(rng, heavy=False):
    """piece set down: felt-on-wood thud + tiny click."""
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    f = 105 if not heavy else 80
    body = np.sin(2 * math.pi * f * t * (1 - 0.25 * t)) * _env(n, 0.002, 0.18)
    knock = _bp(_noise(n, rng), 600, 2400) * _env(n, 0.0005, 0.03) * 0.5
    return (body * 0.9 + knock) * (0.6 if not heavy else 0.9)


def s_impact(rng, s=1.0):
    """capture / impact: sub drop + noise crack + body."""
    n = int(1.4 * SR)
    sub = _sweep_sine(110, 40, 1.4) * _env(n, 0.003, 0.8, 3.5)
    knock = _sweep_sine(240, 110, 1.4) * _env(n, 0.002, 0.18, 4) * 0.5
    crack = _hp(_noise(n, rng), 900) * _env(n, 0.0005, 0.08, 5) * 0.6
    body = _bp(_noise(n, rng), 150, 1200) * _env(n, 0.002, 0.25, 4) * 1.0
    return (sub * 0.5 + knock + crack + body) * s


def s_air_burst(rng, red=False):
    n = int(0.9 * SR)
    x = _hp(_noise(n, rng), 2500 if not red else 900) * _env(n, 0.004, 0.45, 4)
    return x * 0.35


def s_preswell(rng, dur=0.45):
    n = int(dur * SR)
    x = _bp(_noise(n, rng), 1500, 9000)
    env = (np.arange(n) / n) ** 3
    return x * env * 0.28


def s_zip(rng, dur=0.3):
    n = int(dur * SR)
    x = _noise(n, rng)
    out = np.zeros(n)
    # rising band
    blocks = 16
    for i in range(blocks):
        a, b = i * n // blocks, (i + 1) * n // blocks
        fc = 800 * (6 ** (i / blocks))
        out[a:b] = _bp(x, fc * 0.7, min(fc * 1.4, 20000))[a:b]
    return out * _env(n, dur * 0.6, dur * 0.4, 3) * 0.18


def s_chime(rng, kind):
    n = int(2.2 * SR)
    t = np.arange(n) / SR
    if kind == "brilliant":
        freqs = [880.0, 1318.5, 1760.0, 2637.0]
        amps = [0.5, 0.35, 0.25, 0.12]
        dec = 1.6
    elif kind == "label":
        freqs = [660.0, 990.0]
        amps = [0.25, 0.12]
        dec = 0.8
    elif kind in ("mate",):
        freqs = [293.7, 440.0, 587.3]
        amps = [0.3, 0.2, 0.12]
        dec = 1.8
    else:
        freqs = [1174.7, 1760.0]
        amps = [0.22, 0.10]
        dec = 0.5
    out = np.zeros(n)
    for f, a in zip(freqs, amps):
        out += a * np.sin(2 * math.pi * f * t + rng.uniform(0, 6)) * _env(n, 0.002, dec, 5)
        out += a * 0.3 * np.sin(2 * math.pi * f * 2.76 * t) * _env(n, 0.001, dec * 0.3, 6)   # bell partial
    return out * 0.5


def s_shatter(rng):
    n = int(0.7 * SR)
    out = np.zeros(n)
    k = 40
    for i in range(k):
        p = int((rng.random() ** 2) * n * 0.6)
        m = int(0.02 * SR)
        g = _hp(_noise(m, rng), 3000) * _env(m, 0.0003, 0.012, 5) * (1 - p / n) * rng.uniform(0.3, 1)
        out[p:p + m] += g[:max(0, min(m, n - p))]
    return out * 0.22


def s_riser(rng, dur):
    n = int(dur * SR)
    tt = np.arange(n) / n
    noise = _noise(n, rng)
    out = np.zeros(n)
    blocks = 32
    for i in range(blocks):
        a, b = i * n // blocks, (i + 1) * n // blocks
        fc = 300 * (25 ** (i / blocks))
        out[a:b] = _bp(noise, fc * 0.6, min(fc * 1.6, 20000))[a:b]
    tone = _sweep_sine(110, 880, dur) * 0.25 + _sweep_sine(110.5 * 1.5, 880 * 1.5, dur) * 0.12
    env = tt ** 2.4
    return (out * 0.55 + tone) * env * 0.5


def s_mate(rng):
    n = int(5.5 * SR)
    t = np.arange(n) / SR
    boom = _sweep_sine(70, 28, 5.5) * _env(n, 0.004, 2.5, 3)
    chord = sum(a * np.sin(2 * math.pi * f * t) for f, a in ((73.4, 0.5), (110.0, 0.35), (146.8, 0.3), (174.6, 0.22)))
    chord = chord * _env(n, 0.05, 4.5, 3)
    shimmer = s_chime(rng, "brilliant")
    sh = np.zeros(n)
    sh[:len(shimmer)] = shimmer
    crack = _hp(_noise(n, rng), 1200) * _env(n, 0.0005, 0.12, 5) * 0.4
    return boom * 0.7 + chord * 0.7 + sh * 0.7 + crack


def s_rewind(rng, dur):
    n = int(dur * SR)
    x = _bp(_noise(n, rng), 400, 4000)
    env = np.sin(np.pi * np.arange(n) / n) ** 2
    return x * env * 0.25


# ----------------------------------------------------------------- layers
def _place(buf, x, t, gain=1.0):
    i = int(t * SR)
    if i < 0:
        x = x[-i:]
        i = 0
    n = min(len(x), len(buf) - i)
    if n > 0:
        buf[i:i + n] += x[:n] * gain


def _camera_speed(tl: Timeline, hop=0.02):
    ts = np.arange(0, tl.duration + hop, hop)
    vals = []
    for t in ts:
        cx, cy, span, rot, sh = camera_state(tl, t, 1.0)
        vals.append((cx, cy, math.log(span), rot, sh.t0))
    sp = np.zeros(len(ts))
    for i in range(1, len(ts)):
        a, b = vals[i - 1], vals[i]
        if a[4] != b[4]:            # cut: no whoosh from the jump itself
            sp[i] = sp[i - 1]
            continue
        sp[i] = (math.hypot(b[0] - a[0], b[1] - a[1]) / max(1.0, math.exp(b[2]) / 3) + abs(b[2] - a[2]) * 3
                 + abs(b[3] - a[3]) / 25) / hop
    sp = signal.savgol_filter(sp, 9, 2) if len(sp) > 9 else sp
    return ts, np.clip(sp, 0, None)


def _air_layer(tl, n, rng):
    ts, sp = _camera_speed(tl)
    env = np.interp(np.arange(n) / SR, ts, sp)
    env = np.clip(env / 6.0, 0, 1.4) ** 1.5
    noise = _noise(n, rng)
    lo = _bp(noise, 200, 1200)
    hi = _bp(noise, 1200, 6000)
    bright = np.clip(env, 0, 1)
    return (lo * (1 - 0.5 * bright) + hi * 0.6 * bright) * env * 0.30


def _bed(tl, n, rng, key_t, mate_t):
    t = np.arange(n) / SR
    # drone: D minor-ish, detuned saw-ish via a few harmonics, slowly breathing
    out = np.zeros(n)
    # voiced in the low-mids (73-440 Hz) so it survives phone speakers; only a light sub
    for f, a in ((36.71, 0.15), (73.42, 0.45), (110.0, 0.35), (146.83, 0.28), (174.61, 0.16), (220.0, 0.12)):
        for det in (-0.15, 0.15):
            ph = rng.uniform(0, 6)
            for h in (1, 2, 3, 4):
                out += a / (h * 1.4) * np.sin(2 * math.pi * f * (1 + det / 100) * h * t + ph * h)
    out = _lp(out, 1100) * 0.08
    breathe = 0.75 + 0.25 * np.sin(2 * math.pi * t / 7.3)
    # tension: rises to the key move, drops out under the hold, warm again at the end
    ten = np.interp(t, [0, key_t - 0.2, key_t, key_t + 0.3, mate_t, tl.duration],
                    [0.55, 1.0, 1.1, 0.35, 0.7, 0.0])
    out = out * breathe * ten
    # heartbeat pulse on the beat grid (two soft thumps), only until the key move
    beat = tl.beat
    pulse = np.zeros(n)
    th = np.arange(int(0.25 * SR)) / SR
    thump = (np.sin(2 * math.pi * 62 * th) + 0.45 * np.sin(2 * math.pi * 124 * th + 0.5)
             + 0.2 * np.sin(2 * math.pi * 248 * th)) * np.exp(-th / 0.07)
    k = 0
    while k * beat < key_t - 0.05:
        tb = k * beat
        lvl = 0.10 + 0.22 * (tb / max(key_t, 1))
        if k % 2 == 0:
            _place(pulse, thump * lvl, tb)
            _place(pulse, thump * lvl * 0.55, tb + beat * 0.38)
        k += 1
    # after mate: no pulse; the mate accent carries the ending
    return out + pulse


def build(tl: Timeline, path, mode="full", seed=5):
    rng = np.random.default_rng(seed)
    n = int((tl.duration + 0.05) * SR)
    dry = np.zeros(n)
    wet_send = np.zeros(n)
    key_t = None
    mate_t = None
    for (t, kind, p) in tl.sfx:
        if kind == "riser":
            key_t = t + p["dur"]
    for (t, kind, p) in sorted(tl.sfx, key=lambda e: e[0]):
        if kind == "move":
            x = s_tock(rng, heavy=p.get("check", False))
            _place(dry, x, t, 0.9)
            _place(wet_send, x, t, 0.3)
            if p.get("check"):
                _place(dry, s_impact(rng, 0.45), t)
            if p.get("mate"):
                mate_t = t
        elif kind == "capture":
            x = s_impact(rng, 1.0)
            _place(dry, x, t, 0.9)
            _place(wet_send, x, t, 0.5)
            _place(dry, s_tock(rng, True), t, 0.8)
        elif kind == "swish":
            d = max(0.15, p["dur"])
            m = int(d * SR)
            x = _bp(_noise(m, rng), 500, 3500) * np.sin(np.pi * np.arange(m) / m) ** 2 * 0.10
            _place(dry, x, t)
        elif kind == "flash":
            _place(dry, s_preswell(rng), t - 0.45)
            _place(dry, s_air_burst(rng, p.get("red")), t)
            _place(wet_send, s_air_burst(rng, p.get("red")), t, 0.5)
        elif kind == "badge":
            x = s_chime(rng, p.get("kind") or "")
            _place(dry, x, t, 0.8)
            _place(wet_send, x, t, 0.8)
        elif kind == "arrow":
            _place(dry, s_zip(rng), t)
        elif kind == "shatter":
            x = s_shatter(rng)
            _place(dry, x, t)
            _place(wet_send, x, t, 0.6)
        elif kind == "riser":
            x = s_riser(rng, p["dur"])
            _place(dry, x, t, 0.8)
            _place(wet_send, x, t, 0.4)
        elif kind == "mate":
            x = s_mate(rng)
            _place(dry, x, t, 1.0)
            _place(wet_send, x, t, 0.7)
            mate_t = t
        elif kind == "rewind":
            _place(dry, s_rewind(rng, p["dur"]), t)
    for (t, s) in tl.kicks:
        _place(dry, s_impact(rng, 0.5 * s), t, 0.8)
    dry += _air_layer(tl, n, rng)
    if mode == "full":
        kt = key_t if key_t else tl.duration * 0.6
        mt = mate_t if mate_t else tl.duration * 0.85
        bed = _bed(tl, n, rng, kt, mt)
    else:
        bed = np.zeros(n)
    # reverb: synthetic decaying stereo IR
    ir_n = int(2.2 * SR)
    ir_t = np.arange(ir_n) / SR
    irs = []
    for ch in range(2):
        ir = rng.standard_normal(ir_n) * np.exp(-ir_t / 0.55)
        ir = _lp(ir, 5000)
        ir[: int(0.012 * SR)] = 0
        irs.append(ir / np.sqrt((ir ** 2).sum()))
    wet = [signal.fftconvolve(wet_send, ir)[:n] * 0.6 for ir in irs]
    L = dry + bed + wet[0]
    R = dry + bed + wet[1]
    # subtle stereo width for the air layer happens through reverb; keep low end mono
    st = np.stack([L, R], 1)
    # fade edges
    f = int(0.01 * SR)
    st[:f] *= np.linspace(0, 1, f)[:, None]
    st[-int(0.3 * SR):] *= np.linspace(1, 0, int(0.3 * SR))[:, None]
    import pyloudnorm as pyln
    meter = pyln.Meter(SR)
    for _ in range(4):                      # normalise -> limit, until the limiter stops costing loudness
        lufs = meter.integrated_loudness(st)
        st = st * 10 ** ((TARGET_LUFS - lufs) / 20)
        st = _limit(st, CEIL_DBTP)
        lufs2 = meter.integrated_loudness(st)
        if abs(lufs2 - TARGET_LUFS) < 0.2:
            break
    peak = 20 * np.log10(np.abs(st).max() + 1e-12)
    tp = _true_peak_db(st)
    sf.write(str(path), st.astype(np.float32), SR, subtype="PCM_24")
    return {"lufs": round(float(lufs2), 2), "sample_peak_dbfs": round(float(peak), 2), "true_peak_dbtp": round(float(tp), 2),
            "mode": mode}


def _true_peak_db(x):
    up = signal.resample_poly(x, 4, 1, axis=0)
    return 20 * np.log10(np.abs(up).max() + 1e-12)


def _limit(x, ceil_db):
    """look-ahead peak limiter on 4x-oversampled peaks (true-peak safe)."""
    ceil = 10 ** ((ceil_db - 0.3) / 20)
    up = np.abs(signal.resample_poly(x, 4, 1, axis=0)).max(1)
    pk = up.reshape(-1, 4).max(1)[: len(x)] if len(up) >= 4 * len(x) else np.abs(x).max(1)
    g = np.minimum(1.0, ceil / np.maximum(pk, 1e-9))
    # look-ahead min filter + smoothing (attack 2 ms, release 80 ms)
    la = int(0.002 * SR)
    from scipy.ndimage import minimum_filter1d
    g = minimum_filter1d(g, 2 * la + 1)
    rel = math.exp(-1 / (0.08 * SR))
    out = np.empty_like(g)
    cur = 1.0
    for i in range(len(g)):        # simple release smoothing
        v = g[i]
        cur = v if v < cur else v + (cur - v) * rel
        out[i] = cur
    return x * out[:, None]


# ----------------------------------------------------------------- music edit mode
def build_music(tl: Timeline, path, music_path, t_start, gain_db=0.0, target_lufs=-14.0, seed=5,
                sparse=False, normalize=True):
    """Music is the lead: the song segment from t_start (song time at video t=0), plus only the
    impact SFX (landings, captures, flash swells, shatter, mate), with the music ducked 3 dB under the
    big hits. Ends on the video's last frame (a beat) with a 60 ms fade. -14 LUFS, <= -1 dBTP."""
    import librosa
    import pyloudnorm as pyln
    rng = np.random.default_rng(seed)
    n = int(round(tl.duration * SR))
    y, _ = librosa.load(str(music_path), sr=SR, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    y = y.T
    i0 = int(round(t_start * SR))
    mus = np.zeros((n, 2))
    a = max(0, i0)
    b = min(len(y), i0 + n)
    if b > a:
        mus[a - i0:b - i0] = y[a:b]
    mus *= 10 ** (gain_db / 20)
    if i0 > 0:                                   # cut into the song: very short fade-in, no click
        f = int(0.015 * SR)
        mus[:f] *= np.linspace(0, 1, f)[:, None]
    sfx = np.zeros(n)
    duck_t = []
    for (t, kind, p) in sorted(tl.sfx, key=lambda e: e[0]):
        if kind == "move":
            _place(sfx, s_tock(rng, heavy=p.get("check", False)), t, 0.9)
            if p.get("check"):
                _place(sfx, s_impact(rng, 0.35), t)
        elif kind == "capture":
            _place(sfx, s_impact(rng, 1.0), t, 0.9)
            _place(sfx, s_tock(rng, True), t, 0.8)
            duck_t.append(t)
        elif kind == "flash" and not sparse:
            _place(sfx, s_preswell(rng, 0.3), t - 0.3, 0.6)
            _place(sfx, s_air_burst(rng, p.get("red")), t, 0.9)
        elif kind == "shatter" and not sparse:
            _place(sfx, s_shatter(rng), t, 1.0)
        elif kind == "mate":
            _place(sfx, s_mate(rng), t, 0.8)
            duck_t.append(t)
    for (t, s_) in tl.kicks:
        if sparse and s_ < 1.0:
            continue                                  # template mode: only the big hit(s)
        _place(sfx, s_impact(rng, 0.45 * s_), t, 0.8)
        duck_t.append(t)
    # sidechain-style duck of the music under the big hits (3 dB, 10 ms attack, 250 ms release)
    g = np.ones(n)
    d = 1 - 10 ** (-(2.0 if sparse else 3.0) / 20)
    m = int(0.9 * SR)
    k = np.arange(m) / SR
    shape = 1 - d * np.minimum(1, k / 0.010) * np.exp(-np.maximum(0, k - 0.010) / 0.25)
    for t in duck_t:
        i = int(t * SR)
        e = min(n, i + m)
        if 0 <= i < n:
            g[i:e] = np.minimum(g[i:e], shape[:e - i])
    st = mus * g[:, None] + (0.30 if sparse else 0.55) * sfx[:, None]
    meter = pyln.Meter(SR)
    if not normalize:
        # an already-mastered song/template: keep it as is, no limiter; only lower everything if the
        # added SFX would push the true peak over the ceiling
        # first make room by turning only the SFX down (the song stays exactly as mastered),
        # then, if still needed, the whole mix
        k = 1.0
        tp = _true_peak_db(st)
        while tp > CEIL_DBTP and k > 0.35:
            k *= 0.85
            st = mus * g[:, None] + 0.30 * k * sfx[:, None]
            tp = _true_peak_db(st)
        if tp > CEIL_DBTP:
            st *= 10 ** ((CEIL_DBTP - 0.1 - tp) / 20)
        sf.write(str(path), st.astype(np.float32), SR, subtype="PCM_24")
        return {"lufs": round(float(meter.integrated_loudness(st)), 2), "true_peak_dbtp": round(float(_true_peak_db(st)), 2),
                "mode": "music (as mastered, sparse sfx)", "song_start": round(float(t_start), 3)}
    f = int(0.06 * SR)
    st[-f:] *= np.linspace(1, 0, f)[:, None]
    for _ in range(4):
        lufs = meter.integrated_loudness(st)
        st = st * 10 ** ((target_lufs - lufs) / 20)
        st = _limit(st, CEIL_DBTP)
        lufs2 = meter.integrated_loudness(st)
        if abs(lufs2 - target_lufs) < 0.2:
            break
    sf.write(str(path), st.astype(np.float32), SR, subtype="PCM_24")
    return {"lufs": round(float(lufs2), 2), "true_peak_dbtp": round(float(_true_peak_db(st)), 2),
            "mode": "music", "song_start": round(float(t_start), 3)}
