#!/usr/bin/env python3
"""Contact sheets of a Stil 3 render: one frame every N seconds (default 1), labelled with its time.

  .venv/bin/python tools/sheet3.py out3/<id>.mp4 [--every 1] [--cols 8] [--rows 3] [--width 240]
  -> build/style3/sheets/<id>_01.jpg, _02.jpg ...
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--every", type=float, default=1.0)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--width", type=int, default=240)
    a = ap.parse_args()
    v = Path(a.video)
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json",
                                      str(v)], capture_output=True, text=True, check=True).stdout)
    dur = float(info["format"]["duration"])
    w = a.width
    h = int(w * 16 / 9) // 2 * 2
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(v), "-vf",
                          f"fps=1/{a.every}:start_time=0,scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    f = ImageFont.truetype(str(ROOT / "assets3" / "fonts" / "OpenSans-VF.ttf"), 18)
    per = a.cols * a.rows
    out_dir = ROOT / "build" / "style3" / "sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(frames), per):
        sheet = Image.new("RGB", (a.cols * (w + 4), a.rows * (h + 4)), (0, 0, 0))
        d = ImageDraw.Draw(sheet)
        for k, fr in enumerate(frames[s:s + per]):
            x, y = (k % a.cols) * (w + 4), (k // a.cols) * (h + 4)
            sheet.paste(Image.fromarray(fr), (x, y))
            t = (s + k) * a.every
            d.rectangle((x, y, x + 62, y + 24), fill=(0, 0, 0))
            d.text((x + 4, y + 1), f"{int(t // 60)}:{t % 60:04.1f}", fill=(255, 230, 0), font=f)
        p = out_dir / f"{v.stem}_{s // per + 1:02d}.jpg"
        sheet.save(p, quality=88)
        print(p)
    print(f"{len(frames)} frames, video {dur:.2f}s")


if __name__ == "__main__":
    main()
