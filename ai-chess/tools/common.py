"""Shared paths, model downloads and small audio helpers for the audio tools.

Models live OUTSIDE the repo (env AC_SCRATCH, default: the session scratchpad) and are
downloaded on first use:
  Kokoro v1.0 ONNX (+ a patched copy that also outputs the duration predictor = per-phoneme timing)
  wav2vec2-base-960h ONNX (CTC forced alignment, used to verify word timings)
  faster-whisper (intelligibility check, downloaded by the library itself)
"""
import json
import os
import sys
import urllib.request

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")
AUDIO_DIR = os.path.join(ROOT, "audio")
SCRATCH = os.environ.get("AC_SCRATCH", "/tmp/claude-0/s/885931896818/scratchpad/audio")
MODELS = os.path.join(SCRATCH, "models")
CACHE = os.path.join(SCRATCH, "tts_cache")
SR = 48000  # everything we write is 48 kHz

sys.path.insert(0, AUDIO_DIR)

KOKORO_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
W2V2_URL = "https://huggingface.co/Xenova/wav2vec2-base-960h/resolve/main/"


def _get(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"[models] downloading {url}", file=sys.stderr)
    urllib.request.urlretrieve(url, path + ".part")
    os.replace(path + ".part", path)
    return path


def kokoro_paths():
    """(model_with_durations.onnx, voices.bin). The stock export only outputs audio; we add the
    duration predictor's output (/encoder/Clip_output_0, frames of 25 ms) as a 2nd graph output named
    `duration`, which kokoro-onnx >= 0.6 turns into per-phoneme timings."""
    base = _get(KOKORO_URL + "kokoro-v1.0.onnx", os.path.join(MODELS, "kokoro-v1.0.onnx"))
    voices = _get(KOKORO_URL + "voices-v1.0.bin", os.path.join(MODELS, "voices-v1.0.bin"))
    dur = os.path.join(MODELS, "kokoro-v1.0-dur.onnx")
    if not os.path.exists(dur):
        import onnx
        from onnx import helper, TensorProto
        m = onnx.load(base)
        m.graph.node.append(helper.make_node("Identity", ["/encoder/Clip_output_0"], ["duration"], name="dur_out"))
        m.graph.output.append(helper.make_tensor_value_info("duration", TensorProto.FLOAT, None))
        onnx.save(m, dur)
    return dur, voices


def w2v2_paths():
    return (_get(W2V2_URL + "onnx/model.onnx", os.path.join(MODELS, "w2v2.onnx")),
            _get(W2V2_URL + "vocab.json", os.path.join(MODELS, "w2v2_vocab.json")))


# ---------------------------------------------------------------- audio helpers
def resample(x, sr_from, sr_to):
    if sr_from == sr_to:
        return np.asarray(x, dtype=np.float64)
    from math import gcd
    g = gcd(int(sr_from), int(sr_to))
    return resample_poly(np.asarray(x, dtype=np.float64), sr_to // g, sr_from // g, axis=-1)


def read(path, sr=SR, mono=False):
    x, s = sf.read(path, dtype="float64", always_2d=True)
    x = x.T  # (ch, n)
    if mono:
        x = x.mean(axis=0)
    elif x.shape[0] == 1:
        x = np.vstack([x, x])
    return resample(x, s, sr)


def write(path, x, sr=SR, subtype="PCM_24"):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    x = np.asarray(x)
    sf.write(path, (x.T if x.ndim == 2 else x), sr, subtype=subtype)


def lufs(x, sr=SR):
    import pyloudnorm as pyln
    x = np.asarray(x)
    d = x.T if x.ndim == 2 else x
    if len(d) < sr * 0.5:
        d = np.concatenate([d, np.zeros((int(sr * 0.5),) + d.shape[1:])])
    return pyln.Meter(sr).integrated_loudness(d)


def true_peak_db(x, sr=SR):
    y = resample_poly(np.atleast_2d(x), 4, 1, axis=-1)
    return 20 * np.log10(np.abs(y).max() + 1e-12)


def load_json(p):
    with open(p) as f:
        return json.load(f)


def save_json(p, d):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, "w") as f:
        json.dump(d, f, indent=1)
