#!/usr/bin/env python3
"""Generate + check the Stil 4 original tracks (engine4/music4.py) and write assets4/music/manifest.json.

  .venv/bin/python tools/music4.py                 # all tracks in TRACKS, then the checks
  .venv/bin/python tools/music4.py --only funk-zugzwang_160
  .venv/bin/python tools/music4.py --check-only

Checks (numbers only, nobody listens here): integrated loudness -14 LUFS (+-0.5), true peak <= -1 dBTP,
no clipped samples, engine2/musicsync detects the tempo (+-1 %) and the drop within 1 video frame of the truth.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from engine4 import music4  # noqa: E402

MUSIC = ROOT / "assets4" / "music"
# name, preset, bpm, seed  (2 per genre; bpm from the edit research: phonk 130-160, montagem ~130)
TRACKS = [
    ("midnight-drift_145", "drift", 145, 3),
    ("cowbell-rush_156", "drift", 156, 8),
    ("montagem-gambit_130", "funk", 130, 5),
    ("funk-zugzwang_160", "funk", 160, 14),     # seeds 12/13/15/18 lock to half tempo (checked)
    ("dark-808_140", "trap", 140, 4),
    ("trap-fianchetto_143", "trap", 143, 9),
    ("slowed-sacrifice_140", "slowed", 140, 6),      # even seed -> drift drop
    ("reverb-rush_150", "slowed", 150, 7),           # odd seed  -> funk drop
]


def check(wav: Path, info: dict):
    import pyloudnorm as pyln
    from engine2 import musicsync as MS
    from engine2.audio import _true_peak_db
    y, sr = sf.read(str(wav))
    lufs = pyln.Meter(sr).integrated_loudness(y)
    tp = _true_peak_db(y)
    clip = int((np.abs(y) >= 0.999).sum())
    an = MS.analyse(wav)
    d_err = (an["drop_time"] - info["drop_time"]) * 1000 if an["drop_time"] is not None else None
    t_err = (an["tempo"] / info["bpm"] - 1) * 100
    ok = abs(lufs + 14) <= 0.5 and tp <= -1.0 and clip == 0 and d_err is not None and abs(d_err) <= 34 \
        and abs(t_err) <= 1.0
    row = {"lufs": round(lufs, 2), "true_peak_dbtp": round(tp, 2), "clipped_samples": clip,
           "detected_bpm": round(an["tempo"], 2), "detected_drop": round(an["drop_time"], 3) if an["drop_time"] else None,
           "drop_error_ms": None if d_err is None else round(d_err, 1), "ok": bool(ok)}
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    man_p = MUSIC / "manifest.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else {"tracks": []}
    by = {t["name"]: t for t in man["tracks"]}
    for name, preset, bpm, seed in TRACKS:
        if a.only and name != a.only:
            continue
        wav = MUSIC / f"{name}.wav"
        if not a.check_only:
            info = music4.generate(wav, preset, bpm=bpm, seed=seed, name=name)
        else:
            info = json.loads(wav.with_suffix(".json").read_text())
        chk = check(wav, info)
        entry = {"name": name, "file": f"assets4/music/{name}.wav", "genre": preset, "drop_style": info["drop_style"],
                 "bpm": info["bpm"], "seed": seed, "drop_time": info["drop_time"], "drop_beat": info["drop_beat"],
                 "build_time": info["build_time"], "end_hit_time": info["end_hit_time"], "duration": info["duration"],
                 "scale": info["scale"], "root_midi": info["root_midi"], "check": chk, "used_by": by.get(name, {}).get("used_by", [])}
        by[name] = entry
        print(f"{name:24s} {preset:7s} {info['bpm']:5.0f} bpm  drop {info['drop_time']:7.3f}s  "
              f"{chk['lufs']:6.2f} LUFS  TP {chk['true_peak_dbtp']:5.2f}  clip {chk['clipped_samples']}  "
              f"det {chk['detected_bpm']:6.2f} bpm drop {chk['detected_drop']} ({chk['drop_error_ms']} ms)  "
              f"{'OK' if chk['ok'] else 'FAIL'}", flush=True)
    order = [t[0] for t in TRACKS]
    man["tracks"] = sorted(by.values(), key=lambda t: order.index(t["name"]) if t["name"] in order else 99)
    man["note"] = ("Original synthesized tracks (engine4/music4.py, tools/music4.py). Nobody has listened to them; "
                   "only the numbers in 'check' were measured.")
    man_p.write_text(json.dumps(man, indent=1))
    print("wrote", man_p)


if __name__ == "__main__":
    main()
