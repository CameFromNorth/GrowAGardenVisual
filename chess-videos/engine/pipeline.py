"""Script -> TTS -> Timeline glue shared by the CLI tools."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

from . import script as S
from . import tts


def speech(beats: list[dict], voice_spec=None) -> tuple[list[float], list[str | None]]:
    be = tts.get_backend(voice_spec)
    texts = [b.get("say", "").strip() for b in beats]

    def one(text):
        if not text:
            return 0.0, None
        p = be.synthesize(text)
        info = sf.info(str(p))
        return info.frames / info.samplerate, str(p)
    with ThreadPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(one, texts))
    return [r[0] for r in res], [r[1] for r in res]


def prepare(path: str | Path, voice_spec=None, dry: bool = False, strict: bool = True) -> S.Timeline:
    s = S.load(path)
    errs = S.check_schema(s)
    if errs:
        raise S.ScriptError("\n".join(errs))
    spec = voice_spec or s.get("voice")
    if dry:
        return S.build_timeline(s, None, None, strict=strict)
    d, w = speech(s["beats"], spec)
    return S.build_timeline(s, d, w, strict=strict)
