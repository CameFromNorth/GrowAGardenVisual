#!/usr/bin/env python3
"""Contact sheets for visual QA.

  .venv/bin/python tools/contact_sheet.py out/00-demo.mp4 [--every 3] [--cols 6] [--rows 3]
  -> build/sheets/00-demo_01.jpg, _02.jpg ...  (one frame every N seconds, labelled with its timestamp)
  --at 4.2,4.3,4.4  : sample exact times instead (e.g. to inspect an animation)
"""
import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent


def duration(p):
    j = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(p)],
                       capture_output=True, text=True, check=True).stdout
    return float(json.loads(j)["format"]["duration"])


def grab(p, t, w):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(p), "-frames:v", "1",
                          "-vf", f"scale={w}:-2", "-f", "image2pipe", "-vcodec", "png", "-"],
                         capture_output=True, check=True).stdout
    import io
    return Image.open(io.BytesIO(raw)).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--every", type=float, default=3.0)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--width", type=int, default=340, help="thumbnail width")
    ap.add_argument("--crop-top", action="store_true", help="keep only the top 70%% (skip empty bottom)")
    ap.add_argument("--at", help="comma separated timestamps")
    a = ap.parse_args()
    vid = Path(a.video)
    dur = duration(vid)
    times = [float(x) for x in a.at.split(",")] if a.at else \
        [round(i * a.every + 0.5, 2) for i in range(int((dur - 0.5) // a.every) + 1)]
    times = [t for t in times if t < dur]
    out_dir = ROOT / "build" / "sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    per = a.cols * a.rows
    try:
        fnt = ImageFont.truetype(str(ROOT / "assets/fonts/Poppins-SemiBold.ttf"), 18)
    except Exception:
        fnt = None
    paths = []
    for si in range(0, len(times), per):
        chunk = times[si:si + per]
        thumbs = [grab(vid, t, a.width) for t in chunk]
        if a.crop_top:
            thumbs = [im.crop((0, int(im.height * 0.12), im.width, int(im.height * 0.70))) for im in thumbs]
        tw, th = thumbs[0].size
        rows = (len(thumbs) + a.cols - 1) // a.cols
        sheet = Image.new("RGB", (a.cols * (tw + 6) + 6, rows * (th + 30) + 6), (30, 30, 30))
        d = ImageDraw.Draw(sheet)
        for i, (t, im) in enumerate(zip(chunk, thumbs)):
            x = 6 + (i % a.cols) * (tw + 6)
            y = 6 + (i // a.cols) * (th + 30)
            sheet.paste(im, (x, y + 24))
            d.text((x + 2, y), f"{int(t // 60)}:{t % 60:05.2f}", fill=(255, 220, 120), font=fnt)
        p = out_dir / f"{vid.stem}_{si // per + 1:02d}.jpg"
        sheet.save(p, quality=88)
        paths.append(p)
        print(p)


if __name__ == "__main__":
    main()
