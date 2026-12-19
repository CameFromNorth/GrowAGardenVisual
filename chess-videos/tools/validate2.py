#!/usr/bin/env python3
"""Validate a Stil 2 shot script: schema/legality (compile) + chess truth of every claim (Stockfish).
  .venv/bin/python tools/validate2.py scripts2/demo-philidor.json [-v]"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine2 import timeline as T, validate  # noqa: E402

def main():
    path = sys.argv[1]
    tl = T.compile_script(T.load(path))
    errs, notes = validate.check(tl)
    print(f"{path}: {tl.duration:.2f}s, {len(tl.shots)} shots, {sum(1 for p in tl.pieces for m in p.motions)} piece motions")
    print(f"final position: {tl.final_board.fen()}  checkmate={tl.final_board.is_checkmate()}")
    if "-v" in sys.argv:
        for n in notes:
            print("  ok  ", n)
    for e in errs:
        print("  ERR ", e)
    print("VALID" if not errs else f"{len(errs)} ERROR(S)")
    sys.exit(1 if errs else 0)

if __name__ == "__main__":
    main()
