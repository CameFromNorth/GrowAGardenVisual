"""Stil 3 audio: subtle SFX bed (~ -24 LUFS) and, with --voice, the Stil 1 TTS voice at -14 LUFS."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from engine import audio as A1          # voice track builder + loudness measurement (Stil 1)
from . import assets

SR = A1.SR
SFX_LUFS = -24.0
VOICE_LUFS = -14.0


def build_sfx(tl) -> np.ndarray:
    out = np.zeros(int((tl.duration + 1.5) * SR), np.float32)
    for t, name in tl.sfx:
        x = assets.sound(name)
        i = int(t * SR)
        n = min(len(x), len(out) - i)
        if n > 0 and i >= 0:
            out[i:i + n] += x[:n]
    return out


def lufs(x: np.ndarray, work: Path) -> float:
    p = work / "_meas.wav"
    sf.write(str(p), np.stack([x, x], 1), SR, subtype="FLOAT")
    v = float(A1.loudnorm_params(p)["input_i"])
    p.unlink()
    return v


def loudnorm(x: np.ndarray, work: Path) -> np.ndarray:
    """Two-pass ffmpeg loudnorm to VOICE_LUFS with a -1.5 dBTP ceiling (same recipe as Stil 1)."""
    import subprocess
    src = work / "_voice.wav"
    dst = work / "_voice_norm.wav"
    sf.write(str(src), x, SR, subtype="FLOAT")
    m = A1.loudnorm_params(src)
    af = (f"loudnorm=I={VOICE_LUFS}:TP=-1.5:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
          f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:"
          f"linear=true,aresample={SR}")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-af", af, "-ar", str(SR),
                    "-c:a", "pcm_f32le", str(dst)], check=True)
    y, _ = sf.read(str(dst), dtype="float32")
    src.unlink()
    dst.unlink()
    y = y[: len(x)]
    return np.pad(y, (0, max(0, len(x) - len(y))))


def master(tl, workdir: Path, include_voice: bool = False) -> Path:
    workdir.mkdir(parents=True, exist_ok=True)
    n = int(round(tl.duration * SR))
    fx = build_sfx(tl)[:n]
    fx = np.pad(fx, (0, max(0, n - len(fx))))
    if np.abs(fx).max() > 1e-5:
        fx *= 10 ** ((SFX_LUFS - lufs(fx, workdir)) / 20)
    mix = fx.copy()
    if include_voice:
        v = A1.build_voice(tl)[:n]
        v = np.pad(v, (0, max(0, n - len(v))))
        if np.abs(v).max() > 1e-5:
            v = loudnorm(v, workdir)
        mix = v + fx
    peak = float(np.abs(mix).max())
    if peak > 0.89:
        mix *= 0.89 / peak
    out = workdir / "mix3.wav"
    sf.write(str(out), np.stack([mix, mix], 1), SR, subtype="PCM_16")
    return out
