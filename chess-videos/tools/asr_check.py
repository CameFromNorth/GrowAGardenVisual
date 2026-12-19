#!/usr/bin/env python3
"""Pronunciation check: synthesize every `say` line with the script's voice, transcribe it back
with Whisper and compare with what was intended.

  .venv/bin/python tools/asr_check.py scripts/<id>.json [--threshold 0.85] [--beats 0,3,7]

Lines of <= 3 words are judged against --short-threshold (default 0.55) and marked "~~ ...
(short-line, low confidence)" instead of failing, because Whisper is unreliable on them.
Prints, per beat: similarity (1 - character error rate after normalising digits / square names),
the intended text and what Whisper heard. Lines below the threshold are flagged with "<<" -
reword them (e.g. avoid starting a beat with a bare square name; put a word before it; see the
README pronunciation guide) and run again. Whisper itself is imperfect on very short lines, so
treat a single low score on a 2-3 word line as a hint, and a low score on a normal sentence as a
real problem. The voice is stochastic: `--retake N` re-synthesizes flagged lines up to N times and
keeps the best take in build/tts_cache (the exact file the renderer will use). Exit code: 0 always (advisory); 3 if the Whisper model is missing.

Concurrency: uses 2 inference threads by default (CHESS_ASR_THREADS / CHESS_TTS_THREADS env vars)
and ~0.6 GB RAM per process, so several agents can run it at the same time on the shared 4 cores.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import soundfile as sf  # noqa: E402

from engine import asr, tts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--short-threshold", type=float, default=0.55,
                    help="softer threshold for lines of <= 3 words (Whisper is unreliable on them)")
    ap.add_argument("--beats", help="only these beat indexes (comma separated)")
    ap.add_argument("--voice")
    ap.add_argument("--speed", type=float)
    ap.add_argument("--pitch", type=float, help="semitones, e.g. -3 (deep voice)")
    ap.add_argument("--tempo", type=float)
    ap.add_argument("--retake", type=int, default=0, metavar="N",
                    help="for lines below the threshold, synthesize up to N new takes (the voice is "
                         "stochastic) and keep the best one in the TTS cache used by the renderer")
    a = ap.parse_args()
    if not asr.available():
        print("Whisper model missing: run ./setup.sh --asr", file=sys.stderr)
        sys.exit(3)
    s = json.load(open(a.script, encoding="utf-8"))
    spec = s.get("voice")
    if a.voice or a.speed or a.pitch or a.tempo:
        spec = {k: v for k, v in (("voice", a.voice), ("speed", a.speed), ("pitch", a.pitch),
                                   ("tempo", a.tempo)) if v}
    be = tts.get_backend(spec)
    only = {int(x) for x in a.beats.split(",")} if a.beats else None
    flagged, scores = [], []
    for i, b in enumerate(s["beats"]):
        say = b.get("say", "").strip()
        if not say or (only is not None and i not in only):
            continue
        x, sr = sf.read(str(be.synthesize(say)), dtype="float32")
        heard = asr.transcribe(x, sr)
        ref, hyp = asr.norm(say), asr.norm(heard)
        sim = max(0.0, 1.0 - asr.cer(ref, hyp))
        first_ok = bool(hyp) and asr.cer(ref[:1], hyp[:1]) <= 0.34
        if sim < a.threshold and a.retake:
            import os
            import tempfile
            for k in range(a.retake):
                fd, tmp = tempfile.mkstemp(suffix=".wav", dir=str(tts.CACHE))
                os.close(fd)
                be._synth_to(say, Path(tmp))
                y, sr2 = sf.read(tmp, dtype="float32")
                h2 = asr.transcribe(y, sr2)
                s2 = max(0.0, 1.0 - asr.cer(ref, asr.norm(h2)))
                if s2 > sim:
                    be.replace_cached(say, Path(tmp))
                    sim, heard, hyp = s2, h2, asr.norm(h2)
                    first_ok = bool(hyp) and asr.cer(ref[:1], hyp[:1]) <= 0.34
                else:
                    os.unlink(tmp)
                if sim >= a.threshold:
                    break
        scores.append(sim)
        short = len(say.split()) <= 3
        note = "" if first_ok else "  (first word misheard)"
        if short and sim < a.threshold:
            bad = sim < a.short_threshold
            mark = "<<" if bad else "~~"
            note += "  (short-line, low confidence)"
        else:
            bad = sim < a.threshold
            mark = "<<" if bad else "  "
        print(f"{mark} beat {i:2d}  sim {sim:.2f}{note}\n      say : {say}\n      hear: {heard}")
        if bad:
            flagged.append(i)
    if scores:
        print(f"\n{len(scores)} lines, mean similarity {sum(scores) / len(scores):.2f}, "
              f"{len(flagged)} flagged (< {a.threshold}, short lines < {a.short_threshold}): {flagged}")
        if flagged:
            print("Tips: reword flagged lines, add a word before a square name, split very long sentences, "
                  "or spell a tricky word phonetically (e.g. 'zugzwang' -> 'zukzvang'). Re-run to confirm.")


if __name__ == "__main__":
    main()
