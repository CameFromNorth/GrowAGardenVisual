#!/usr/bin/env python3
"""Objective comparison of the Turkish Piper voices (and pronunciation-guide check).

For every voice: synthesize test sentences, report duration / peak / clipping /
internal silences, transcribe them back with Whisper (sherpa-onnx) and compute a
word error rate. Usage:  .venv/bin/python tools/voice_eval.py [--speed 1.08] [--ref-audio file]
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine import tts  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ASR_DIR = ROOT / "vendor" / "asr" / "sherpa-onnx-whisper-small"

SENTENCES = [
    "Materyalde öndeyiz ama çifte saldırı altındayız.",
    "Önce kaleyi kurtarıyoruz, ama kaçarken saldırarak.",
    "Peki şimdi ne yaparsın? Durup bir düşün.",
    "Kale de beş! Fil yine saldırı altında.",
    "Şah ce üç ile siyahın şahını hapsediyoruz.",
    "Vezir he yedi, şah! Ve bu mat.",
    "At fe üç, piyon e dört alır.",
    "Fil ge beş ya da fil a beş.",
    "Be beş piyonunu file karşı bağlıyoruz.",
    "Siyah zugzwanga düşüyor ve kaybediyor.",
]


DIGITS = {"1": "bir", "2": "iki", "3": "üç", "4": "dört", "5": "beş", "6": "altı", "7": "yedi", "8": "sekiz"}
LETTERS = {"a": "a", "b": "be", "c": "ce", "d": "de", "e": "e", "f": "fe", "g": "ge", "h": "he"}


def norm(s: str) -> list[str]:
    """Lower-case Turkish-aware, spell out digits and chess squares the way we write them in `say`."""
    s = re.sub(r"\b([a-hA-H])[- ]?([1-8])\b", lambda m: f" {LETTERS[m.group(1).lower()]} {DIGITS[m.group(2)]} ", s)
    s = re.sub(r"[1-8]", lambda m: f" {DIGITS[m.group(0)]} ", s)
    s = s.replace("İ", "i").replace("I", "ı").lower()
    s = re.sub(r"[^\wçğıöşü ]+", " ", s)
    return s.split()


def cer(ref: list[str], hyp: list[str]) -> float:
    """Character error rate with spaces removed (robust to 'Kaledebeş' vs 'Kale de beş')."""
    return wer(list("".join(ref)), list("".join(hyp)))


def wer(ref: list[str], hyp: list[str]) -> float:
    d = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=int)
    d[:, 0] = range(len(ref) + 1)
    d[0, :] = range(len(hyp) + 1)
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    return d[-1, -1] / max(1, len(ref))


_rec = None


def recognizer():
    global _rec
    if _rec is None:
        import sherpa_onnx
        _rec = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(ASR_DIR / "small-encoder.int8.onnx"),
            decoder=str(ASR_DIR / "small-decoder.int8.onnx"),
            tokens=str(ASR_DIR / "small-tokens.txt"),
            language="tr", task="transcribe", num_threads=4)
    return _rec


def transcribe(samples: np.ndarray, sr: int) -> str:
    if sr != 16000:
        import math
        n = int(math.ceil(len(samples) * 16000 / sr))
        samples = np.interp(np.linspace(0, len(samples) - 1, n), np.arange(len(samples)), samples)
    pad = np.zeros(8000, np.float32)
    samples = np.concatenate([pad, samples.astype(np.float32), pad, pad])
    r = recognizer()
    st = r.create_stream()
    st.accept_waveform(16000, samples.astype(np.float32))
    r.decode_stream(st)
    return st.result.text.strip()


def silences(x, sr, min_len=0.35):
    win = int(sr * 0.02)
    n = len(x) // win
    rms = np.sqrt((x[: n * win].reshape(n, win) ** 2).mean(1))
    quiet = rms < 0.01
    out, run = [], 0
    for q in quiet:
        if q:
            run += 1
        else:
            if run * 0.02 >= min_len:
                out.append(round(run * 0.02, 2))
            run = 0
    return out


# the shared implementation (same normalisation as tools/asr_check.py)
from engine.asr import cer, norm, transcribe, wer  # noqa: E402,F811


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=tts.DEFAULT_SPEED)
    ap.add_argument("--voices", default="fahrettin,fettah,dfki")
    ap.add_argument("--ref-audio", help="also transcribe this audio file (30 s chunks)")
    a = ap.parse_args()
    summary = {}
    for v in a.voices.split(","):
        be = tts.get_backend({"voice": v, "speed": a.speed})
        tot_err, tot_words, tot_dur, chars = 0.0, 0, 0.0, 0
        tot_cerr, tot_chars = 0.0, 0
        print(f"=== {v} (speed {a.speed}) ===")
        for s in SENTENCES:
            p = be.synthesize(s)
            x, sr = sf.read(str(p))
            dur = len(x) / sr
            peak = float(np.abs(x).max())
            clip = int((np.abs(x) > 0.995).sum())
            hyp = transcribe(x, sr)
            e = wer(norm(s), norm(hyp))
            tot_err += e * len(norm(s))
            tot_words += len(norm(s))
            c = cer(norm(s), norm(hyp))
            nch = len("".join(norm(s)))
            tot_cerr += c * nch
            tot_chars += nch
            tot_dur += dur
            chars += len(s)
            print(f"  {dur:5.2f}s peak={peak:.2f} clip={clip} gaps={silences(x, sr)} WER={e:.2f} CER={c:.2f}\n"
                  f"     ref: {s}\n     asr: {hyp}")
        summary[v] = (tot_err / tot_words, tot_cerr / tot_chars, chars / tot_dur)
    print("\nSUMMARY (WER, CER, chars/sec):")
    for v, (w, c, cps) in summary.items():
        print(f"  {v:10s} WER={w:.3f}  CER={c:.3f}  pace={cps:.1f} chars/s")
    if a.ref_audio:
        import subprocess
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", a.ref_audio, "-ac", "1", "-ar", "16000",
                              "-f", "f32le", "-"], capture_output=True, check=True).stdout
        x = np.frombuffer(raw, np.float32)
        print(f"\nReference audio: {len(x)/16000:.1f}s")
        for i in range(0, len(x), 16000 * 28):
            print(f"[{i/16000:6.1f}s] {transcribe(x[i:i + 16000 * 28], 16000)}")


if __name__ == "__main__":
    main()
