#!/usr/bin/env python3
"""One tile per ply of a rendered Stil 4 full-game cut, plus a machine check of the move order.

  .venv/bin/python tools/plies4.py scripts4/<id>.json out4/private/<id>.mp4 build/style4/sheets/<id>_plies.jpg \\
        --music music_in/<song>
Each tile is the frame 0.3 s after the ply lands (earlier if the next ply lands sooner). The check: after move 1 starts,
the plies land in order 0..n-1, each exactly once, and the last one is checkmate."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import chess  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from engine2 import timeline as T2  # noqa: E402
import render4  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("script")
ap.add_argument("video")
ap.add_argument("out")
ap.add_argument("--music", required=True)
ap.add_argument("--cols", type=int, default=12)
ap.add_argument("--w", type=int, default=180)
a = ap.parse_args()

script = T2.load(Path(a.script))
bm, _, _ = render4.music_setup(script, a.music, 30, script["id"])
moves, rows = script["game"]["moves"], script["game"]["classes"]
lands, beat0 = [], 0.0
for sh in script["shots"]:
    for c in sh["cues"]:
        if c["do"] == "ply":
            lands.append((float(bm(beat0 + c["at"] + c.get("dur", 1.0))), c["n"]))
    beat0 += sh["dur"]
lands.sort()
hook, lands = lands[0], lands[1:]                          # the first one is the hook's flash-forward
order = [n for _, n in lands]
assert order == list(range(len(moves))), f"plies out of order or missing: {order}"
b = chess.Board(script["game"]["start_fen"])
for m in moves:
    b.push_san(m)
assert b.is_checkmate(), "the last ply is not checkmate"
gaps = np.diff([t for t, _ in lands])
key = script["build_info"]["story"]["key"]
print(f"{len(moves)} plies in order, checkmate at the end. Hook shows ply {hook[1]} ({moves[hook[1]]}).")
print(f"  s per ply before the key move: min {gaps[:key].min():.3f} median {np.median(gaps[:key]):.3f} "
      f"max {gaps[:key].max():.3f}; after it: min {gaps[key:].min():.3f} median {np.median(gaps[key:]):.3f}")
print(f"  move 1 at {lands[0][0]:.2f}s, key {moves[key]} at {lands[key][0]:.2f}s, mate {moves[-1]} at {lands[-1][0]:.2f}s")
h = int(a.w * 16 / 9)
rows_n = -(-len(moves) // a.cols)
sheet = Image.new("RGB", (a.cols * a.w, rows_n * (h + 22)), (18, 16, 26))
d = ImageDraw.Draw(sheet)
font = ImageFont.load_default(12)
for i, (t, n) in enumerate(lands):
    nxt = lands[i + 1][0] if i + 1 < len(lands) else t + 1
    ts = t + min(0.3, (nxt - t) * 0.55)
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", f"{ts:.3f}", "-i", a.video, "-frames:v", "1", "-vf",
                                   f"scale={a.w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    im = Image.frombuffer("RGB", (a.w, h), raw)
    x, y = (i % a.cols) * a.w, (i // a.cols) * (h + 22)
    sheet.paste(im, (x, y + 22))
    d.text((x + 3, y + 3), f"{n // 2 + 1}{'.' if n % 2 == 0 else '...'}{moves[n]} {rows[n]['class']} {ts:.1f}s",
           fill=(230, 230, 235), font=font)
sheet.save(a.out, quality=88)
print("  ->", a.out)
