#!/usr/bin/env python3
"""Independent sync check against a KNOWN beat grid (our generated tracks: grid = k*60/bpm*stretch).
  sync_truth2.py script.json song.wav bpm [--stretch 1.0]
Re-runs the pipeline (analysis -> segment -> beat map) and measures every sync cue's first visible
frame against the true beat in the song (not against the detector's own beats)."""
import argparse, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from engine2 import timeline as T, musicsync as MS  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("script"); ap.add_argument("song"); ap.add_argument("bpm", type=float)
ap.add_argument("--fps", type=int, default=30)
a = ap.parse_args()
sc = T.load(a.script)
an = MS.analyse(a.song)
bm, info = MS.beat_map(an, sc, None, a.fps)
tl = T.compile_script(sc, a.fps, beat_time=bm)
ibi = 60.0 / a.bpm
grid = np.arange(-8, int(an["duration"] / ibi) + 8) * ibi
offs = []
for (t, kind, desc) in tl.sync_events:
    tf = math.ceil(t * a.fps - 1e-6) / a.fps
    st = tf + bm.song_offset                      # song time audible when that frame appears
    o = (st - grid[np.argmin(np.abs(grid - st))]) * 1000
    offs.append(o)
    print(f"  {t:7.3f}s {kind:9s} {desc:22s} vs TRUE beat {o:+6.1f} ms")
offs = np.abs(offs)
print(f"{Path(a.song).name}: detected tempo {an['tempo']:.3f} (true {a.bpm}), drop {an['drop_time']:.3f}s; "
      f"sync cues vs true grid: median {np.median(offs):.1f} ms, max {offs.max():.1f} ms, "
      f"{'PASS' if offs.max() <= 1000 / a.fps else 'FAIL'} (1 frame = {1000 / a.fps:.1f} ms)")
