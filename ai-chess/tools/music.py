#!/usr/bin/env python3
"""Render build/music.wav from the timeline grid (bed under the dialogue + original outro).

    python3 tools/music.py [--timeline build/timeline.json]

Owner-supplied song: put a file at music_in/outro.(wav|mp3|m4a|flac) (folder is git-ignored).
It replaces OUR outro from grid.outro_start; `music.file_offset` in the script (seconds into the
file that should sit on the outro downbeat, default 0) aligns it, `music.file_gain_db` trims level.
The synthesized bed still plays under the dialogue and its break/riser still lead into the drop.
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BUILD, ROOT, SR, load_json, lufs, read, write  # noqa: E402
from music import render_music  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeline", default=os.path.join(BUILD, "timeline.json"))
    ap.add_argument("--out", default=os.path.join(BUILD, "music.wav"))
    a = ap.parse_args()
    tl = load_json(a.timeline)
    opts = tl.get("music", {}) or {}
    dur = tl["duration"]
    mix, info = render_music(tl["grid"], dur, opts)
    drop = info["drop"]
    files = sorted(glob.glob(os.path.join(ROOT, "music_in", "outro.*")))
    if files and opts.get("mode", "auto") != "synth":
        song = read(files[0])
        off = float(opts.get("file_offset", 0.0))
        s0 = int(round(off * SR))
        n_out = mix.shape[1] - int(drop * SR)
        seg = np.zeros((2, n_out))
        src = song[:, max(0, s0):max(0, s0) + n_out]
        seg[:, :src.shape[1]] = src
        # match our outro loudness, then crossfade 20 ms at the drop
        ours = mix[:, int(drop * SR):]
        g = 10 ** ((lufs(ours) - lufs(seg) + float(opts.get("file_gain_db", 0))) / 20)
        seg *= g
        x = int(0.02 * SR)
        ramp = np.linspace(0, 1, x)
        seg[:, :x] *= ramp
        mix[:, int(drop * SR):int(drop * SR) + x] *= 1 - ramp
        mix[:, int(drop * SR) + x:] = 0
        mix[:, int(drop * SR):] += seg
        print(f"[music] outro replaced by {os.path.basename(files[0])} at offset {off}s")
    write(a.out, mix)
    print(f"[music] {a.out}: bed {lufs(mix[:, :int(drop*SR)]):.1f} LUFS, outro {lufs(mix[:, int(drop*SR):]):.1f} LUFS; drop at {drop:.3f}s (bar {info['drop_bar']}), break {info['break'][0]:.3f}-{info['break'][1]:.3f}")


if __name__ == "__main__":
    main()
