#!/usr/bin/env python3
"""Strict pre-render check of a lesson script.

  .venv/bin/python tools/validate.py scripts/01-foo.json [more.json ...] [--no-tts] [-v]

Checks: JSON + schema (unknown keys, types), every move legal in sequence
(python-chess, from the position at that moment), squares valid, captions fit
the bubble in <= 3 lines at a readable size, `say` has no raw notation /
digits / symbols, caption style, and prints the estimated duration.
Exit code 0 = OK (warnings allowed), 1 = errors.
Synthesizes the TTS (cached, so the later render is faster) unless --no-tts,
in which case durations are estimated from text length.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import pipeline  # noqa: E402
from engine import script as S  # noqa: E402
from engine.captions import fit_caption  # noqa: E402
from engine.layout import Layout  # noqa: E402

NOTATION_TOKEN = re.compile(r"[KVFAŞQRBN]?[a-h]?x?[a-h][1-8]|O-O(-O)?|[a-h]x[a-h][1-8]")


def caption_style(cap: str) -> list[str]:
    w = []
    for tok in re.findall(r"\S+", cap):
        core = re.sub(r"[^\wÇĞİÖŞÜçğıöşü'+#=!?-]", "", tok)
        if not core or core == core.upper():
            continue
        if NOTATION_TOKEN.search(core):
            continue
        w.append(f"lowercase word {tok!r} (captions are UPPERCASE except notation tokens like Kd5, Şb4, a6'daki)")
    if "\u0130" not in cap and re.search(r"[A-Z]*I[A-Z]*", cap) and re.search(r"(?<![A-ZÇĞİÖŞÜ])i", cap):
        pass
    return w


def validate(path: str, use_tts: bool, verbose: bool) -> int:
    errors, warnings = [], []
    try:
        s = S.load(path)
    except json.JSONDecodeError as e:
        print(f"[{path}] ERROR invalid JSON: {e}")
        return 1
    errors += S.check_schema(s)
    if errors:
        for e in errors:
            print(f"[{path}] ERROR {e}")
        return 1
    stem = Path(path).stem
    if s["id"] != stem:
        warnings.append(f"id {s['id']!r} differs from file name {stem!r}")
    for k in ("title", "description", "hashtags"):
        if not s.get(k):
            warnings.append(f"missing {k!r} (used for upload metadata)")
    try:
        if use_tts:
            d, w = pipeline.speech(s["beats"], s.get("voice"))
            tl = S.build_timeline(s, d, w, strict=False)
        else:
            tl = S.build_timeline(s, None, None, strict=False)
    except S.ScriptError as e:
        print(f"[{path}] ERROR {e}")
        return 1
    errors += tl.errors
    warnings += tl.warnings
    lay = Layout()
    for b in tl.beats:
        cap = b.caption
        if cap:
            size, lines = fit_caption(cap)
            if size is not None and size < lay.font_readable:
                warnings.append(f"beat {b.index}: caption needs font {size}px (<{lay.font_readable}); shorten it: {cap!r}")
            low = caption_style(cap)
            if low:
                warnings.append(f"beat {b.index}: lowercase words {[x.split(chr(39))[1] for x in low]} - captions "
                                f"are UPPERCASE except notation tokens (Kd5, Şb4, a6'daki)")
        if not b.say and not b.countdowns and not cap:
            warnings.append(f"beat {b.index}: no caption, no say and no countdown")
        if b.say and len(b.say) > 160:
            warnings.append(f"beat {b.index}: say is long ({len(b.say)} chars) - split into several beats")
    if tl.duration > 175:
        warnings.append(f"video is {tl.duration:.0f}s - Shorts must stay under 3 minutes (aim for 40-120 s)")
    if verbose:
        for b in tl.beats:
            size, lines = fit_caption(b.caption) if b.caption else (None, [])
            print(f"  beat {b.index:2d} {b.t0:6.2f}-{b.t1:6.2f}s speech {b.speech_dur:4.1f}s "
                  f"font {size or '-'} {' | '.join(lines or [])}")
    for w in warnings:
        print(f"[{path}] WARNING {w}")
    for e in errors:
        print(f"[{path}] ERROR {e}")
    est = "" if use_tts else " (estimated from text length)"
    status = "FAILED" if errors else "OK"
    print(f"[{path}] {status}: {len(tl.beats)} beats, {len(tl.events)} board events, "
          f"duration {tl.duration:.1f}s{est}, {len(errors)} errors, {len(warnings)} warnings")
    return 1 if errors else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scripts", nargs="+")
    ap.add_argument("--no-tts", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    rc = 0
    for p in a.scripts:
        rc |= validate(p, not a.no_tts, a.verbose)
    sys.exit(rc)


if __name__ == "__main__":
    main()
