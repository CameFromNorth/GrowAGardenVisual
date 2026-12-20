#!/usr/bin/env python3
"""Verify caption word timing: engine (Kokoro duration predictor) vs an independent CTC forced
aligner (wav2vec2) on the FINAL processed line audio (after PSOLA/EQ/fit), for every character.

    python3 tools/verify_timing.py [--n 6] [--json build/verify_timing.json]

Prints per-character and overall |start| / |end| error stats. Acceptance: p95 |start error| <= 40 ms.
(CTC frames are 20 ms, so ~10-15 ms of the measured error is the judge's own resolution.)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from align import ctc_align  # noqa: E402
from common import BUILD, SR, save_json  # noqa: E402
from voice import characters, fit_line, synth_line  # noqa: E402

SENTENCES = [
    "Your dad just bet the whole house on one game of chess.",
    "One more move and it's gone.",
    "The knight jumps in and the king has nowhere to run.",
    "Take the bishop, it's free.",
    "Wait, that rook was protecting everything.",
    "I would never sacrifice my queen like that.",
    "Seriously? You walked right into a fork.",
    "Push the pawn and open the file.",
    "Checkmate in three, if you don't blink.",
    "Honestly, the horse looks cool, so I pick the horse.",
    "Calculate first, then move.",
    "Too slow. The clock is running out.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6, help="sentences per character")
    ap.add_argument("--json", default=os.path.join(BUILD, "verify_timing.json"))
    a = ap.parse_args()
    allst, allen, rows = [], [], []
    for ci, ch in enumerate(characters()):
        st, en = [], []
        for k in range(a.n):
            s = SENTENCES[(ci * 5 + k) % len(SENTENCES)]
            if k % 3 == 2:  # also check fitted (stretched) lines
                ln, _ = fit_line(s, ch, target=None or 0.0 + len(s.split()) / 5.0)
            else:
                ln = synth_line(s, ch, emphasis=[s.split()[1].strip(",.?!")] if k % 2 else ())
            ref = ctc_align(ln.audio, SR, [w["w"] for w in ln.words])
            ds = [w["start"] - r["start"] for w, r in zip(ln.words, ref)]
            de = [w["end"] - r["end"] for w, r in zip(ln.words[:-1], ref[:-1])]  # last end judged by energy
            st += ds
            en += de
            rows.append({"character": ch, "text": s, "engine": ln.words, "ctc": ref,
                         "start_err_ms": [round(1000 * d) for d in ds]})
        st, en = np.array(st), np.array(en)
        allst += list(st)
        allen += list(en)
        print(f"{ch:9s} words {len(st):3d}  start err: median {1000*np.median(st):+5.0f} ms  "
              f"p95|.| {1000*np.percentile(np.abs(st),95):4.0f}  max {1000*np.abs(st).max():4.0f}   "
              f"end err: median {1000*np.median(en):+5.0f}  p95|.| {1000*np.percentile(np.abs(en),95):4.0f}")
    S, E = np.array(allst), np.array(allen)
    summ = {"words": int(len(S)), "start_median_ms": round(1000 * float(np.median(S)), 1),
            "start_mae_ms": round(1000 * float(np.abs(S).mean()), 1),
            "start_p95_ms": round(1000 * float(np.percentile(np.abs(S), 95)), 1),
            "start_max_ms": round(1000 * float(np.abs(S).max()), 1),
            "end_median_ms": round(1000 * float(np.median(E)), 1),
            "end_p95_ms": round(1000 * float(np.percentile(np.abs(E), 95)), 1),
            "pass_start_p95_le_40ms": bool(np.percentile(np.abs(S), 95) <= 0.040)}
    print("ALL", summ)
    save_json(a.json, {"summary": summ, "rows": rows})


if __name__ == "__main__":
    main()
