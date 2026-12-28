"""Voice track assembly, mouth envelope, sound effects and loudness normalisation."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from . import assets

SR = 48000
TARGET_LUFS = -14.0
SFX_GAIN_DB = -17.0      # relative to the normalised voice: subtle, under the voice


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32)
    n = int(round(len(x) * sr_out / sr_in))
    # band-limited FFT resampling (clips are short); pad to avoid wrap-around ringing
    pad = int(0.05 * sr_in)
    xp = np.concatenate([np.zeros(pad, np.float32), x.astype(np.float32), np.zeros(pad, np.float32)])
    npad = int(round(len(xp) * sr_out / sr_in))
    X = np.fft.rfft(xp)
    Y = np.zeros(npad // 2 + 1, complex)
    m = min(len(X), len(Y))
    Y[:m] = X[:m]
    y = np.fft.irfft(Y, npad) * (npad / len(xp))
    p2 = int(round(pad * sr_out / sr_in))
    return y[p2:p2 + n].astype(np.float32)


def build_voice(tl) -> np.ndarray:
    """Mono voice track at SR covering the whole timeline."""
    out = np.zeros(int((tl.duration + 0.5) * SR), np.float32)
    for b in tl.beats:
        if not b.wav:
            continue
        x, sr = sf.read(str(b.wav), dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        x = _resample(x, sr, SR)
        # short fades avoid clicks at clip edges
        f = min(len(x) // 4, int(0.008 * SR))
        if f > 0:
            x[:f] *= np.linspace(0, 1, f)
            x[-f:] *= np.linspace(1, 0, f)
        i = int(b.speech_t0 * SR)
        out[i:i + len(x)] += x[: max(0, len(out) - i)]
    return out


def build_sfx(tl) -> np.ndarray:
    out = np.zeros(int((tl.duration + 0.5) * SR), np.float32)
    for t, kind in tl.sfx:
        x = assets.sound(kind)
        i = int(t * SR)
        n = min(len(x), len(out) - i)
        if n > 0:
            out[i:i + n] += x[:n]
    return out


def mouth_envelope(voice: np.ndarray, fps: float, n_frames: int) -> np.ndarray:
    """Per-frame mouth openness 0..1 from the voice amplitude, smoothed."""
    hop = SR / fps
    env = np.zeros(n_frames, np.float32)
    win = int(SR * 0.045)
    for k in range(n_frames):
        c = int(k * hop + hop / 2)
        a, b = max(0, c - win // 2), min(len(voice), c + win // 2)
        if b > a:
            env[k] = np.sqrt(np.mean(voice[a:b] ** 2))
    voiced = env[env > 1e-4]
    ref = np.percentile(voiced, 90) if len(voiced) else 1.0
    env = np.clip(env / (ref + 1e-9), 0, 1.2)
    # attack/release smoothing: opens fast, closes a bit slower (no flicker)
    sm = np.zeros_like(env)
    v = 0.0
    for k, x in enumerate(env):
        v = v + (0.75 if x > v else 0.45) * (x - v)
        sm[k] = v
    return sm


def mouth_levels(env: np.ndarray) -> list[int]:
    """Quantise to 0 closed / 1 mid / 2 open with hysteresis + min hold of 2 frames."""
    levels = []
    cur, held = 0, 0
    for x in env:
        target = 0 if x < 0.16 else (1 if x < 0.50 else 2)
        if target != cur:
            # hysteresis: require a clear move past the threshold
            if held >= 2 or abs(target - cur) == 2:
                cur, held = target, 0
        held += 1
        levels.append(cur)
    return levels


def loudnorm_params(path: Path) -> dict:
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af",
           f"loudnorm=I={TARGET_LUFS}:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True, text=True).stderr
    j = err[err.rfind("{"): err.rfind("}") + 1]
    return json.loads(j)


def master(tl, workdir: Path, include_voice: bool = True) -> tuple[Path, np.ndarray]:
    """Write the final normalised stereo WAV; return (path, raw voice for the mouth).

    include_voice=False ("no voice" renders): the voice is computed exactly as usual (it still
    drives the timing and the mouth) but left out of the file; the sound effects keep the very
    same absolute level they have in the voiced mix (they are NOT re-normalised)."""
    workdir.mkdir(parents=True, exist_ok=True)
    voice = build_voice(tl)
    sfx = build_sfx(tl)
    vpath = workdir / "voice.wav"
    sf.write(str(vpath), voice, SR, subtype="FLOAT")
    out = workdir / "mix.wav"
    if np.abs(voice).max() < 1e-4:
        mix = sfx * 10 ** (SFX_GAIN_DB / 20) * 0.5
        sf.write(str(out), np.stack([mix, mix], 1), SR, subtype="PCM_16")
        return out, voice
    m = loudnorm_params(vpath)
    npath = workdir / "voice_norm.wav"
    af = (f"loudnorm=I={TARGET_LUFS}:TP=-1.5:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
          f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:"
          f"linear=true,aresample={SR}")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(vpath), "-af", af, "-ar", str(SR),
                    "-c:a", "pcm_f32le", str(npath)], check=True)
    vn, _ = sf.read(str(npath), dtype="float32")
    n = max(len(vn), len(sfx))
    mix = np.zeros(n, np.float32)
    fx = np.zeros(n, np.float32)
    mix[: len(vn)] += vn
    fx[: len(sfx)] += sfx * 10 ** (SFX_GAIN_DB / 20) * float(np.abs(vn).max() or 1.0)
    mix += fx
    peak = np.abs(mix).max()
    if peak > 0.89:   # keep true peak headroom after adding sfx
        mix *= 0.89 / peak
        fx *= 0.89 / peak
    mix = mix[: int(tl.duration * SR)]
    fx = fx[: int(tl.duration * SR)]
    # final linear trim so the delivered mix (voice + sfx) lands on the target loudness
    tmp = workdir / "mix_pre.wav"
    sf.write(str(tmp), np.stack([mix, mix], 1), SR, subtype="FLOAT")   # measure as delivered (stereo)
    measured = float(loudnorm_params(tmp)["input_i"])
    gain = 10 ** ((TARGET_LUFS - measured) / 20)
    peak = float(np.abs(mix).max()) * gain
    if peak > 0.89:                     # never push peaks above ~ -1 dBFS
        gain *= 0.89 / peak
    mix *= gain
    if not include_voice:
        mix = fx * gain
    sf.write(str(out), np.stack([mix, mix], 1), SR, subtype="PCM_16")
    return out, voice


def mouth_levels_calm(env: np.ndarray, fps: float) -> list[int]:
    """Calmer mouth: 0 closed / 1 half / 2 open, each shape held >= ~0.16 s
    (<= ~6 changes per second), and fully closed in pauses."""
    hold = max(1, int(round(0.16 * fps)))
    quiet_need = max(1, int(round(0.10 * fps)))
    out, cur, held, quiet = [], 0, hold, 0
    for x in env:
        quiet = quiet + 1 if x < 0.12 else 0
        if quiet >= quiet_need:
            target = 0
        elif x < 0.12:
            target = cur
        else:
            target = 1 if x < 0.55 else 2
        if target != cur and held >= hold:
            cur, held = target, 0
        held += 1
        out.append(cur)
    return out
