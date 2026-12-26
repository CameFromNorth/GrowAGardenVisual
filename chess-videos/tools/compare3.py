#!/usr/bin/env python3
"""Side-by-side: reference (ref3/ref3.mp4 at a time) vs our frame (PNG or mp4 at a time).

  .venv/bin/python tools/compare3.py NAME REF_T OURS [--ours-t T] [--crop x0,y0,x1,y1] [--width 540]
  -> build/style3/compare_NAME.png   (OURS = a PNG, or an mp4 with --ours-t)
"""
import argparse
import io
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent


def grab(video, t):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                          "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, check=True).stdout
    return Image.open(io.BytesIO(raw)).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("ref_t", type=float)
    ap.add_argument("ours")
    ap.add_argument("--ours-t", type=float)
    ap.add_argument("--crop")
    ap.add_argument("--width", type=int, default=540)
    a = ap.parse_args()
    ref = grab(ROOT / "ref3" / "ref3.mp4", a.ref_t)
    ours = grab(a.ours, a.ours_t) if a.ours_t is not None else Image.open(a.ours).convert("RGB")
    ours = ours.resize(ref.size)
    if a.crop:
        box = tuple(int(v) for v in a.crop.split(","))
        ref, ours = ref.crop(box), ours.crop(box)
    w = a.width
    h = int(ref.height * w / ref.width)
    out = Image.new("RGB", (w * 2 + 12, h + 34), (0, 0, 0))
    out.paste(ref.resize((w, h), Image.LANCZOS), (0, 34))
    out.paste(ours.resize((w, h), Image.LANCZOS), (w + 12, 34))
    d = ImageDraw.Draw(out)
    f = ImageFont.truetype(str(ROOT / "assets3" / "fonts" / "OpenSans-VF.ttf"), 20)
    d.text((8, 6), f"reference {a.ref_t:.2f}s", fill=(255, 255, 0), font=f)
    d.text((w + 20, 6), "ours (Stil 3)", fill=(255, 255, 0), font=f)
    p = ROOT / "build" / "style3" / f"compare_{a.name}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    out.save(p)
    print(p)


if __name__ == "__main__":
    main()
