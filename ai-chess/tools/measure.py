"""Measurement helpers: pitch stats, speaking rate, whisper intelligibility, speaker similarity."""
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SCRATCH, SR, resample  # noqa: E402


def syllables(word):
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1
    c = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and c > 1:
        c -= 1
    return max(1, c)


def pitch_stats(x, sr=SR, floor=60, ceil=500):
    import parselmouth
    p = parselmouth.Sound(np.asarray(x, dtype=np.float64), sr).to_pitch_ac(time_step=0.01, pitch_floor=floor, pitch_ceiling=ceil)
    f = p.selected_array["frequency"]
    f = f[f > 0]
    if len(f) < 5:
        return {"f0_med": None}
    p10, p90 = np.percentile(f, [10, 90])
    return {"f0_med": round(float(np.median(f)), 1), "f0_p10": round(float(p10), 1), "f0_p90": round(float(p90), 1),
            "f0_range_st": round(float(12 * np.log2(p90 / p10)), 1)}


def rate(words):
    span = words[-1]["end"] - words[0]["start"]
    n = len(words)
    s = sum(syllables(w["w"]) for w in words)
    return {"span": round(span, 3), "wps": round(n / span, 2), "sps": round(s / span, 2)}


_W = None


def whisper(x, sr=SR, model="small.en"):
    """Transcript of our own output (proves intelligibility at speed)."""
    global _W
    if _W is None:
        from faster_whisper import WhisperModel
        _W = WhisperModel(model, device="cpu", compute_type="int8")
    a = resample(x, sr, 16000).astype(np.float32)
    a = np.concatenate([np.zeros(4800, np.float32), a, np.zeros(4800, np.float32)])  # 0.3 s pads: whisper drops abrupt first words
    segs, _ = _W.transcribe(a, language="en", beam_size=5, word_timestamps=False, vad_filter=False)
    return " ".join(s.text.strip() for s in segs).strip()


def wer(ref, hyp):
    norm = lambda s: re.sub(r"[^a-z0-9' ]", " ", s.lower().replace("’", "'")).split()
    r, h = norm(ref), norm(hyp)
    d = np.zeros((len(r) + 1, len(h) + 1), int)
    d[:, 0] = range(len(r) + 1)
    d[0, :] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(r), len(h)] / max(1, len(r))


_SPK = None


def speaker_sim(x, sr, ref_key):
    """Cosine similarity of a WeSpeaker embedding to a reference speaker embedding, when the
    analysis embeddings exist in the scratch area (they are derived numbers, not audio)."""
    global _SPK
    p = os.path.join(SCRATCH, "ref_spk_emb.json")
    if not os.path.exists(p) or not os.path.exists(os.path.join(SCRATCH, "spk.py")):
        return None
    import json
    sys.path.insert(0, SCRATCH)
    from spk import emb
    if _SPK is None:
        _SPK = {k: np.array(v) for k, v in json.load(open(p)).items()}
    if ref_key not in _SPK:
        return None
    return round(float(emb(np.asarray(x), sr) @ _SPK[ref_key]), 3)
