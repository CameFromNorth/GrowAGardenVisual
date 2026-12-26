"""Original edit-style instrumental generator (drift-phonk flavour), numpy/scipy only.

No samples, no borrowed melody: the riffs below were written for this project. Every sound is
synthesised: kick, clap, swung hats, pitched cowbell lead, distorted gliding 808, dark pad, risers,
crash and impacts. Structure is built for a chess edit: tense intro -> build with filter sweep,
snare roll and riser -> DROP -> break -> second drop with a riff variation -> end hit.

    from engine2 import music
    info = music.generate("assets2/music/tense-drift_130.wav", bpm=130, seed=11)

Style parameters: bpm, root (MIDI note of the 808 root), swing (0..0.5 of a 16th), drive
(808 distortion), seed (velocity / humanisation / noise), structure (bars per section).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

SR = 48000

# riffs: (16th step within 2 bars, semitones above the lead root). Original material.
RIFF_A = [(0, 12), (3, 10), (6, 8), (8, 7), (10, 8), (11, 7), (14, 3),
          (16, 12), (19, 13), (22, 12), (24, 10), (26, 8), (28, 7), (30, 8)]
RIFF_B = [(0, 15), (2, 13), (3, 12), (6, 10), (8, 12), (10, 8), (12, 7), (14, 8),
          (16, 15), (18, 13), (19, 12), (22, 13), (24, 15), (27, 12), (30, 10)]
RIFF_INTRO = [(0, 12), (6, 8), (16, 12), (22, 7), (28, 8)]
# 808 line: (step, semitones, length in 16ths, glide-from-previous)
BASS = [(0, 0, 6, False), (6, 0, 4, False), (10, 3, 6, True), (16, -2, 6, False), (22, 1, 4, True),
        (26, 0, 6, True)]
BASS_B = [(0, 0, 4, False), (4, 3, 4, True), (8, 0, 6, True), (14, -2, 2, False), (16, -4, 6, False),
          (22, -2, 4, True), (26, 0, 6, True)]


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def _bp(x, lo, hi, order=2):
    return signal.sosfilt(signal.butter(order, [lo, min(hi, SR / 2 - 100)], btype="band", fs=SR, output="sos"), x)


def _hp(x, f, order=2):
    return signal.sosfilt(signal.butter(order, f, btype="high", fs=SR, output="sos"), x)


def _lp(x, f, order=2):
    return signal.sosfilt(signal.butter(order, min(f, SR / 2 - 100), btype="low", fs=SR, output="sos"), x)


def _place(buf, x, t, g=1.0):
    i = int(round(t * SR))
    if i >= len(buf):
        return
    if i < 0:
        x, i = x[-i:], 0
    n = min(len(x), len(buf) - i)
    buf[i:i + n] += x[:n] * g


# ------------------------------------------------------------------ instruments
def kick(rng, punch=1.0):
    n = int(0.5 * SR)
    t = np.arange(n) / SR
    f = 46 + 120 * np.exp(-t / 0.032)
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t / 0.30)
    click = _hp(rng.standard_normal(n), 2500) * np.exp(-t / 0.003) * 0.35
    return np.tanh(1.8 * punch * (body + click)) * 0.9


def clap(rng):
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    env = np.zeros(n)
    for d in (0.0, 0.011, 0.023):
        env += np.where(t >= d, np.exp(-(t - d) / 0.006), 0)
    env += np.where(t >= 0.03, np.exp(-(t - 0.03) / 0.11), 0) * 0.55
    return _bp(rng.standard_normal(n), 850, 5200) * env * 0.9


def hat(rng, open_=False):
    n = int((0.25 if open_ else 0.07) * SR)
    t = np.arange(n) / SR
    x = _hp(rng.standard_normal(n), 7500)
    # a little metallic ring from detuned squares
    for f in (3150, 4370, 5680):
        x += 0.15 * np.sign(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)))
    x = _hp(x, 6000)
    return x * np.exp(-t / (0.09 if open_ else 0.018)) * 0.35


def cowbell(freq, length=0.32):
    n = int(length * SR)
    t = np.arange(n) / SR
    x = signal.square(2 * np.pi * freq * t, 0.5) + 0.8 * signal.square(2 * np.pi * freq * 1.48 * t, 0.5)
    env = np.exp(-t / 0.035) * 0.65 + np.exp(-t / 0.16) * 0.35
    x = _bp(x * env, 350, 7000)
    return np.tanh(1.6 * x) * 0.5


def crash(rng, length=2.2):
    n = int(length * SR)
    t = np.arange(n) / SR
    x = _hp(rng.standard_normal(n), 4500) * np.exp(-t / 0.7)
    return x * 0.35


def boom(length=1.6):
    n = int(length * SR)
    t = np.arange(n) / SR
    f = 38 + 70 * np.exp(-t / 0.08)
    return np.tanh(2.0 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.55)) * 0.9


def bass_808(notes, total_n, drive=2.4):
    """notes: list of (t0, t1, freq, glide_from_freq|None). Continuous phase, gliding, distorted."""
    f = np.zeros(total_n)
    amp = np.zeros(total_n)
    for (t0, t1, fr, gf) in notes:
        i0, i1 = int(t0 * SR), min(total_n, int(t1 * SR))
        if i1 <= i0:
            continue
        k = np.arange(i1 - i0) / SR
        fr_t = np.full(i1 - i0, fr)
        if gf:
            g = np.clip(k / 0.07, 0, 1)
            fr_t = gf * (fr / gf) ** g                      # exponential glide over 70 ms
        f[i0:i1] = fr_t
        a = np.exp(-k / 0.9) * (1 - np.exp(-k / 0.004))
        rel = np.clip((i1 - i0 - np.arange(i1 - i0)) / (0.03 * SR), 0, 1)   # 30 ms release
        amp[i0:i1] = np.maximum(amp[i0:i1], a * rel)
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = np.sin(ph) * amp
    y = np.tanh(drive * x) / np.tanh(drive)              # saturation -> audible harmonics on phones
    y = 0.75 * y + 0.25 * x
    return _lp(y, 2400) * 0.8


def pad(chord_midi, n, rng, cutoff=900):
    t = np.arange(n) / SR
    L = np.zeros(n)
    R = np.zeros(n)
    for m in chord_midi:
        for det, side in ((-0.09, 0), (0.08, 1), (0.0, 2)):
            fr = mtof(m) * 2 ** (det / 12)
            w = signal.sawtooth(2 * np.pi * fr * t + rng.uniform(0, 6))
            if side in (0, 2):
                L += w
            if side in (1, 2):
                R += w
    lfo = 0.75 + 0.25 * np.sin(2 * np.pi * t / 3.7)
    return np.stack([_lp(L, cutoff) * lfo, _lp(R, cutoff) * lfo], 1) * 0.035


def sweep_lowpass(x, f0, f1, block=1024):
    """time-varying low-pass (exponential cutoff ramp), block-wise biquad with carried state."""
    n = len(x)
    out = np.zeros_like(x)
    zi = None
    nb = max(1, n // block)
    for b in range(nb + 1):
        a, e = b * block, min(n, (b + 1) * block)
        if a >= n:
            break
        fc = f0 * (f1 / f0) ** (b / max(1, nb))
        sos = signal.butter(2, min(fc, SR / 2 - 200), btype="low", fs=SR, output="sos")
        if zi is None:
            zi = np.zeros((sos.shape[0], 2) + x.shape[1:])
        y, zi = signal.sosfilt(sos, x[a:e], axis=0, zi=zi)
        out[a:e] = y
    return out


def riser(rng, length):
    n = int(length * SR)
    t = np.arange(n) / SR
    nz = rng.standard_normal(n)
    x = sweep_lowpass(_hp(nz, 300), 400, 14000)
    tone = np.sin(2 * np.pi * np.cumsum(220 * 2 ** (2.5 * t / length)) / SR) * 0.2
    return (x * 0.5 + tone) * (t / length) ** 2.2 * 0.6


def _sidechain(n, kick_times, depth_db, release=0.14):
    g = np.ones(n)
    d = 1 - 10 ** (-depth_db / 20)
    m = int(0.45 * SR)
    k = np.arange(m) / SR
    shape = 1 - d * np.minimum(1, k / 0.004) * np.exp(-np.maximum(0, k - 0.004) / release)
    for tk in kick_times:
        i = int(tk * SR)
        e = min(n, i + m)
        if i < n:
            g[i:e] = np.minimum(g[i:e], shape[:e - i])
    return g


def _width(x, ms=11.0, mix=0.5):
    """mono -> stereo with a short Haas delay on one side (for top-end parts only)."""
    d = int(ms / 1000 * SR)
    r = np.concatenate([np.zeros(d), x[:-d]]) if d else x
    return np.stack([x, x * (1 - mix) + r * mix], 1)


def _reverb(x, rng, secs=1.8, decay=0.45):
    n = int(secs * SR)
    t = np.arange(n) / SR
    out = []
    for ch in range(2):
        ir = rng.standard_normal(n) * np.exp(-t / decay)
        ir = _lp(ir, 6000)
        ir[: int(0.015 * SR)] = 0
        ir /= np.sqrt((ir ** 2).sum())
        out.append(signal.fftconvolve(x[:, ch] if x.ndim == 2 else x, ir)[: len(x)])
    return np.stack(out, 1)


# ------------------------------------------------------------------ arrangement
DEFAULT_STRUCTURE = [("intro", 4), ("build", 4), ("dropA", 8), ("break", 2), ("dropB", 4), ("end", 1)]


def generate(path, bpm=130.0, root=29, swing=0.14, drive=2.4, seed=11, structure=None, tail=2.0,
             target_lufs=-14.0):
    rng = np.random.default_rng(seed)
    structure = structure or DEFAULT_STRUCTURE
    beat = 60.0 / bpm
    s16 = beat / 4
    bars = sum(b for _, b in structure)
    total = bars * 4 * beat + tail
    n = int(total * SR)
    tracks = {k: np.zeros(n) for k in ("kick", "clap", "hat", "cow", "bass", "fx", "sub")}
    stereo = {"pad": np.zeros((n, 2))}
    kick_times = []
    bass_notes = []
    sections = []
    lead_root = root + 36          # cowbell lead three octaves above the 808 root

    def T(bar, step=0.0):
        return (bar * 16 + step) * s16

    bar = 0
    prev_f = None
    for name, nb in structure:
        sections.append({"name": name, "bar": bar, "t": T(bar), "bars": nb})
        for b in range(nb):
            bb = bar + b
            pos_in = b
            last_bar = b == nb - 1
            # ---------------- drums
            if name in ("dropA", "dropB"):
                kpat = [0, 8, 11] if name == "dropA" else ([0, 6, 8, 11] if b % 2 else [0, 8, 11, 14])
                for st in kpat:
                    _place(tracks["kick"], kick(rng, 1.0 if st in (0, 8) else 0.8), T(bb, st), 1.0 if st in (0, 8) else 0.7)
                    kick_times.append(T(bb, st))
                for st in (4, 12):
                    _place(tracks["clap"], clap(rng), T(bb, st), rng.uniform(0.85, 1.0))
            elif name == "build":
                for st in (0, 8):
                    _place(tracks["kick"], kick(rng, 0.8), T(bb, st), 0.75)
                    kick_times.append(T(bb, st))
                if pos_in >= nb - 2:                  # snare roll accelerating into the drop
                    div = 4 if pos_in == nb - 2 else 2
                    if last_bar:
                        div = 1 if True else 2
                    steps = range(0, 16, div) if not last_bar else list(range(0, 8, 2)) + list(range(8, 16))
                    for i, st in enumerate(steps):
                        g = 0.35 + 0.6 * ((pos_in - (nb - 2)) * 16 + st) / 32
                        _place(tracks["clap"], clap(rng), T(bb, st), g * 0.8)
                else:
                    for st in (4, 12):
                        _place(tracks["clap"], clap(rng), T(bb, st), 0.6)
            elif name == "intro":
                if pos_in >= 2:
                    _place(tracks["kick"], kick(rng, 0.6), T(bb, 0), 0.55)
                    kick_times.append(T(bb, 0))
            elif name == "end":
                _place(tracks["kick"], kick(rng, 1.2), T(bb, 0), 1.0)
                kick_times.append(T(bb, 0))
                _place(tracks["fx"], boom(2.2), T(bb, 0), 0.9)
                _place(tracks["fx"], crash(rng, 2.6), T(bb, 0), 1.0)
            # hats: 16ths with swing + velocity (not in intro start / end)
            if name in ("dropA", "dropB", "build") or (name == "intro" and pos_in >= 1) or name == "break":
                for st in range(16):
                    if name == "intro" and st % 2:
                        continue
                    if name == "break" and st % 4:
                        continue
                    sw = swing * s16 if st % 2 else 0.0
                    vel = (0.9 if st % 4 == 0 else 0.55 if st % 2 == 0 else 0.4) * rng.uniform(0.75, 1.0)
                    is_open = name.startswith("drop") and st % 8 == 6
                    _place(tracks["hat"], hat(rng, is_open), T(bb, st) + sw + rng.normal(0, 0.002), vel)
                # hat rolls (32nds) at the end of every 4th drop bar
                if name.startswith("drop") and b % 4 == 3:
                    for k in range(6):
                        _place(tracks["hat"], hat(rng), T(bb, 13) + k * s16 / 2, 0.35 + 0.08 * k)
            # ---------------- cowbell lead
            if b % 2 == 0:
                riff = RIFF_A if name in ("dropA", "build") else RIFF_B if name == "dropB" else RIFF_INTRO \
                    if name in ("intro", "break") else []
                if name == "build" and pos_in < 2:
                    riff = RIFF_INTRO
                for st, semi in riff:
                    if bar + b + st // 16 >= bar + nb:
                        continue
                    f = mtof(lead_root + semi)
                    vel = rng.uniform(0.8, 1.0) * (1.0 if st % 4 == 0 else 0.85)
                    _place(tracks["cow"], cowbell(f), T(bb, st) + (swing * s16 if st % 2 else 0), vel)
            # ---------------- 808
            if name in ("dropA", "dropB", "build") and b % 2 == 0:
                line = BASS_B if name == "dropB" else BASS
                if name == "build":
                    line = [(0, 0, 16, False), (16, -2, 14, True)]
                for st, semi, ln, gl in line:
                    if bb + st // 16 >= bar + nb:
                        continue
                    fr = mtof(root + 12 + semi)
                    t0 = T(bb, st)
                    bass_notes.append((t0, t0 + ln * s16, fr, prev_f if gl and prev_f else None))
                    prev_f = fr
            if name == "end":
                fr = mtof(root + 12)
                bass_notes.append((T(bb, 0), T(bb, 0) + 1.6, fr, mtof(root + 24)))
        # ---------------- section fx
        if name == "build":
            _place(tracks["fx"], riser(rng, nb * 4 * beat), T(bar), 0.9)
        if name in ("dropA", "dropB"):
            _place(tracks["fx"], crash(rng), T(bar), 1.0)
            _place(tracks["fx"], boom(), T(bar), 0.85 if name == "dropA" else 0.6)
        if name in ("dropA", "dropB"):
            # dark mid pad under the drop (fills 150-500 Hz, pumps with the sidechain)
            seg = int(nb * 4 * beat * SR)
            chord = [root + 24, root + 27, root + 31, root + 36]
            p = pad(chord, seg, rng, cutoff=1600) * 2.0
            i0 = int(T(bar) * SR)
            stereo["pad"][i0:i0 + seg] += p[: n - i0]
        if name in ("intro", "break"):
            seg = int(nb * 4 * beat * SR)
            chord = [root + 24, root + 27, root + 31] if name == "intro" else [root + 22, root + 25, root + 29]
            p = pad(chord, seg, rng, cutoff=700 if name == "intro" else 1100)
            fade = np.minimum(1, np.arange(seg) / (0.6 * SR))[:, None]
            i0 = int(T(bar) * SR)
            stereo["pad"][i0:i0 + seg] += (p * fade)[: n - i0]
        if name == "break":
            # reverse swell into the second drop
            m = int(1.0 * beat * 4 * SR)
            x = _hp(rng.standard_normal(m), 2000) * (np.arange(m) / m) ** 3 * 0.4
            _place(tracks["fx"], x, T(bar + nb) - m / SR, 1.0)
        bar += nb

    tracks["bass"] = bass_808(bass_notes, n, drive)
    # ---------------- filter sweep on intro+build (lead, hats, pad), opens fully at the drop
    sweep_end = next(s["t"] for s in sections if s["name"] == "dropA")
    ie = int(sweep_end * SR)
    for k in ("cow", "hat"):
        tracks[k][:ie] = sweep_lowpass(tracks[k][:ie], 500, 9000)
    stereo["pad"][:ie] = sweep_lowpass(stereo["pad"][:ie], 400, 4000)
    # ---------------- sidechain pumping from the kick
    sc_strong = _sidechain(n, kick_times, 6.0)
    sc_soft = _sidechain(n, kick_times, 2.5)
    mono_low = tracks["kick"] * 0.8 + tracks["bass"] * sc_soft * 0.42
    top = np.zeros((n, 2))
    top += _width(tracks["hat"] * sc_soft, 9, 0.6) * 1.8
    top += _width(tracks["cow"] * sc_strong, 13, 0.45) * 1.6
    top += stereo["pad"] * sc_strong[:, None] * 3.0
    top += _width(tracks["clap"], 7, 0.3) * 1.1
    fx = _width(tracks["fx"], 17, 0.4) * 0.8
    rev = _reverb((top * 0.5 + fx * 0.3), rng)
    mix = mono_low[:, None] + top + fx + rev * 0.35
    # bus glue + master
    mix = np.tanh(1.15 * mix) / 1.15
    mix[-int(0.05 * SR):] *= np.linspace(1, 0, int(0.05 * SR))[:, None]
    import pyloudnorm as pyln
    meter = pyln.Meter(SR)
    for _ in range(4):
        lufs = meter.integrated_loudness(mix)
        mix = mix * 10 ** ((target_lufs - lufs) / 20)
        mix = _limit(mix, -1.0)
        if abs(meter.integrated_loudness(mix) - target_lufs) < 0.2:
            break
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), mix.astype(np.float32), SR, subtype="PCM_24")
    info = {"file": path.name, "bpm": bpm, "seed": seed, "root_midi": root, "swing": swing, "drive": drive,
            "structure": structure, "sections": sections, "duration": round(total, 3),
            "lufs": round(float(meter.integrated_loudness(mix)), 2),
            "peak_dbfs": round(float(20 * np.log10(np.abs(mix).max())), 2),
            "note": "Original synthesized track (engine2/music.py). Ground-truth beat grid for QA only; "
                    "the sync pipeline analyses the audio itself."}
    path.with_suffix(".json").write_text(json.dumps(info, indent=1))
    return info


def _limit(x, ceil_db):
    from .audio import _limit as lim
    return lim(x, ceil_db)
