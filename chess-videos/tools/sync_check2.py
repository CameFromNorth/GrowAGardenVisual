#!/usr/bin/env python3
"""Music-sync report without rendering: every synced picture event vs the nearest detected beat
(frame-quantised, ms) + all cuts/flashes/landings; exit 1 if a "sync" cue is > 1 frame off.
  sync_check2.py scripts2/demo-philidor-edit.json song.mp3 [--start SEC] [--drop SEC] [--fps 30]"""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from engine2 import timeline as T, musicsync as MS  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("script"); ap.add_argument("song")
ap.add_argument("--start", type=float); ap.add_argument("--drop", type=float); ap.add_argument("--fps", type=int, default=30)
a = ap.parse_args()
sc = T.load(a.script)
an = MS.analyse(a.song)
bm, info = MS.beat_map(an, sc, a.start, a.fps, a.drop)
tl = T.compile_script(sc, a.fps, beat_time=bm)
rows, fails = MS.sync_report(tl, bm, a.fps, an)
print(f"{Path(a.song).name}: tempo {an['tempo']:.2f}, drop {an['drop_time']:.3f}s (beat {an['drop']}), "
      f"song plays from {bm.song_offset:.3f}s, video {tl.duration:.2f}s  [{info['mode']}]")
for (t, kind, desc, off, k, ok) in rows:
    print(f"  {t:7.3f}s  {kind:9s} {desc:22s} beat {k:4d}  {off:+6.1f} ms  {'ok' if ok else 'FAIL'}")
offs = np.abs([o for _, _, o in MS.all_event_offsets(tl, bm, a.fps)])
print(f"  all cuts/flashes/landings vs beat or half-beat: median {np.median(offs):.1f} ms, max {offs.max():.1f} ms")
print("PASS" if not fails else f"FAIL: {len(fails)} sync cue(s) > 1 frame off")
sys.exit(1 if fails else 0)
