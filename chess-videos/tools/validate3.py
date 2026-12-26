#!/usr/bin/env python3
"""Validate a Stil 3 script (schema, legal moves, line truth, Stockfish-checked claims, caption timing).

  .venv/bin/python tools/validate3.py scripts3/<id>.json [-v] [--dry] [--no-engine]
  --dry        estimate speech durations from text length (no TTS)
  --no-engine  skip Stockfish checks (claims then fail only if unbacked by the board)
Exit code 0 = OK, 1 = errors. tools/render3.py runs the same checks and refuses to render on errors.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine3 import pipeline  # noqa: E402
from engine3.script import ScriptError  # noqa: E402
from engine3.validate import validate  # noqa: E402


def run(path, dry=False, engine=True, verbose=False, voice_spec=None):
    try:
        tl = pipeline.prepare(path, voice_spec, dry=dry, strict=False)
    except ScriptError as e:
        return None, [str(e)], []
    errors, warnings = validate(tl, use_engine=engine)
    if verbose:
        for b in tl.beats:
            print(f"  {b.src:13s} {b.t0:6.2f}-{b.t1:6.2f}  {b.tag[:16]:16s} {b.caption or '(card)'}  {' '.join(b.sans)}")
        if tl.end_card:
            print(f"  end card      {tl.end_card[0]:6.2f}-{tl.end_card[1]:6.2f}")
        print(f"  total {tl.duration:.2f}s")
    return tl, errors, warnings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--no-engine", action="store_true")
    a = ap.parse_args()
    tl, errors, warnings = run(a.script, a.dry, not a.no_engine, a.v)
    for w in warnings:
        print("WARN ", w)
    for e in errors:
        print("ERROR", e)
    print(f"{a.script}: {len(errors)} error(s), {len(warnings)} warning(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
