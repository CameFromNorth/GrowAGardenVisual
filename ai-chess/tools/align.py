"""CTC forced alignment with wav2vec2-base-960h (ONNX, 20 ms frames) — independent word timer.

Used (a) to verify Kokoro's engine timings (tools/verify_timing.py) and (b) as the fallback
when engine phoneme-words cannot be mapped onto the caption words.

    ctc_align(audio, sr, words) -> [{w,start,end}]
Numbers must be written as words for this aligner (it only knows A-Z and ').
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import resample, w2v2_paths  # noqa: E402

_S = None
_V = None
FRAME = 0.02  # wav2vec2 stride (320 samples @ 16 kHz)


def _sess():
    global _S, _V
    if _S is None:
        import onnxruntime as ort
        m, v = w2v2_paths()
        _S = ort.InferenceSession(m)
        _V = json.load(open(v))
    return _S, _V


NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
       "7": "seven", "8": "eight", "9": "nine"}


def _spell(w):
    w = w.upper().replace("’", "'")
    out = "".join(c if ("A" <= c <= "Z" or c == "'") else (" " + NUM[c].upper() + " " if c in NUM else " ") for c in w)
    return "".join(out.split()) or "A"


def logprobs(audio, sr):
    S, V = _sess()
    x = resample(audio, sr, 16000).astype(np.float32)
    x = (x - x.mean()) / (x.std() + 1e-7)
    lg = S.run(None, {S.get_inputs()[0].name: x[None]})[0][0]  # (T, vocab)
    lg = lg - lg.max(axis=1, keepdims=True)
    return lg - np.log(np.exp(lg).sum(axis=1, keepdims=True))


def ctc_align(audio, sr, words, pad_s=0.0):
    """Viterbi CTC alignment of the transcript `words` (list of str). Returns word spans."""
    S, V = _sess()
    lp = logprobs(audio, sr)
    T = lp.shape[0]
    blank = V["<pad>"]
    toks, owner = [], []
    for wi, w in enumerate(words):
        for c in _spell(w):
            toks.append(V.get(c, V["<unk>"]))
            owner.append(wi)
        if wi < len(words) - 1:
            toks.append(V["|"])
            owner.append(-1)
    # standard CTC trellis over the extended sequence (blank between tokens)
    ext = [blank]
    for t in toks:
        ext += [t, blank]
    L = len(ext)
    NEG = -1e30
    dp = np.full((T, L), NEG)
    bp = np.zeros((T, L), dtype=np.int8)
    dp[0, 0] = lp[0, ext[0]]
    if L > 1:
        dp[0, 1] = lp[0, ext[1]]
    for t in range(1, T):
        prev = dp[t - 1]
        c0 = prev
        c1 = np.concatenate([[NEG], prev[:-1]])
        c2 = np.concatenate([[NEG, NEG], prev[:-2]])
        ext_a = np.array(ext)
        allow2 = np.zeros(L, bool)
        allow2[2:] = (ext_a[2:] != blank) & (ext_a[2:] != ext_a[:-2])
        c2 = np.where(allow2, c2, NEG)
        stack = np.vstack([c0, c1, c2])
        bp[t] = stack.argmax(axis=0)
        dp[t] = stack.max(axis=0) + lp[t, ext_a]
    s = L - 1 if dp[T - 1, L - 1] >= dp[T - 1, L - 2] else L - 2
    path = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= bp[t, s]
    # token index of each frame (odd ext positions are real tokens)
    spans = {}
    for t in range(T):
        e = path[t]
        if e % 2 == 1:
            ti = (e - 1) // 2
            wi = owner[ti]
            if wi >= 0:
                a, b = spans.get(wi, (t, t))
                spans[wi] = (min(a, t), max(b, t))
    out = []
    for wi, w in enumerate(words):
        a, b = spans.get(wi, (0, 0))
        out.append({"w": w, "start": round(a * FRAME + pad_s, 3), "end": round((b + 1) * FRAME + pad_s, 3)})
    return out
