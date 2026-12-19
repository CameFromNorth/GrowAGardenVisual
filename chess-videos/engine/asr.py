"""Whisper (sherpa-onnx) speech recognition used for TTS quality checks."""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ASR_DIR = ROOT / "vendor" / "asr" / "sherpa-onnx-whisper-small"

DIGITS = {"0": "sıfır", "1": "bir", "2": "iki", "3": "üç", "4": "dört", "5": "beş", "6": "altı", "7": "yedi",
          "8": "sekiz", "9": "dokuz"}
LETTERS = {"a": "a", "b": "be", "c": "ce", "d": "de", "e": "e", "f": "fe", "g": "ge", "h": "he"}


def available() -> bool:
    return (ASR_DIR / "small-encoder.int8.onnx").exists()


def norm(s: str) -> list[str]:
    """Turkish-aware lower-casing; spell out digits and chess squares the way `say` writes them,
    so that 'E8' from the recogniser matches 'e sekiz'."""
    s = re.sub(r"\b([a-hA-H])[- ]?([1-8])\b", lambda m: f" {LETTERS[m.group(1).lower()]} {DIGITS[m.group(2)]} ", s)
    s = re.sub(r"[0-9]", lambda m: f" {DIGITS[m.group(0)]} ", s)
    s = s.replace("İ", "i").replace("I", "ı").lower()
    s = re.sub(r"[^\wçğıöşü ]+", " ", s)
    return s.split()


def edit_distance(a, b) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[-1]


def wer(ref: list[str], hyp: list[str]) -> float:
    return edit_distance(ref, hyp) / max(1, len(ref))


def cer(ref: list[str], hyp: list[str]) -> float:
    """Character error rate with spaces removed (robust to 'Kaledebeş' vs 'Kale de beş')."""
    r, h = "".join(ref), "".join(hyp)
    return edit_distance(r, h) / max(1, len(r))


_rec = None


def recognizer():
    global _rec
    if _rec is None:
        import sherpa_onnx
        _rec = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(ASR_DIR / "small-encoder.int8.onnx"),
            decoder=str(ASR_DIR / "small-decoder.int8.onnx"),
            tokens=str(ASR_DIR / "small-tokens.txt"),
            language="tr", task="transcribe",
            num_threads=int(os.environ.get("CHESS_ASR_THREADS", "2")))
    return _rec


def resample16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return x.astype(np.float32)
    n = int(round(len(x) * 16000 / sr))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def transcribe(samples: np.ndarray, sr: int) -> str:
    x = resample16k(np.asarray(samples, np.float32), sr)
    pad = np.zeros(8000, np.float32)                 # 0.5 s of context silence helps Whisper
    x = np.concatenate([pad, x, pad, pad])
    r = recognizer()
    st = r.create_stream()
    st.accept_waveform(16000, x)
    r.decode_stream(st)
    return st.result.text.strip()
