#!/usr/bin/env python3
"""Stil 4 truth + classification check (no rendering).

  .venv/bin/python tools/validate4.py scripts4/reti-tartakower.json [-v]
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine2 import timeline as T2  # noqa: E402
from engine4 import timeline4 as T4  # noqa: E402
from engine4 import validate4  # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    verbose = "-v" in sys.argv
    bad = 0
    for p in args:
        sc = T2.load(p)
        tl = T4.compile4(sc, 30)
        errs, notes = validate4.check(sc, tl)
        print(f"{p}: {len(errs)} error(s), {len(notes)} verified claim(s)")
        if verbose:
            for n in notes:
                print("  ok ", n)
        for e in errs:
            print("  ERR", e)
        bad += len(errs)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
