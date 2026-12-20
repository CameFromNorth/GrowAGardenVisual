"""Script -> TTS durations (Stil 1 cache) -> Stil 3 timeline."""
from __future__ import annotations

from pathlib import Path

from engine import pipeline as P1
from . import script as S3


def prepare(path: str | Path, voice_spec=None, dry: bool = False, strict: bool = True) -> S3.Timeline:
    s = S3.load(path)
    errs = S3.check_schema(s)
    if errs:
        raise S3.ScriptError("\n".join(errs))
    beats = [b for _, b in S3.all_beats(s)]
    if dry:
        return S3.build_timeline(s, None, None, strict=strict)
    spec = voice_spec or s.get("voice")
    d, w = P1.speech(beats, spec)          # same TTS backend + cache as Stil 1 (timing even when voice is off)
    return S3.build_timeline(s, d, w, strict=strict)
