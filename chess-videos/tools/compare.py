#!/usr/bin/env python3
"""Side-by-side comparison: reference frame (upscaled to 1080x1920) vs our frame.

  .venv/bin/python tools/compare.py ref/f13.png build/frames/00-demo_0014.09.png [-o build/compare.png] [--crop]
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("ours")
    ap.add_argument("-o", default=str(ROOT / "build" / "compare.png"))
    ap.add_argument("--crop", action="store_true", help="only the top part (avatar, bubble, board)")
    a = ap.parse_args()
    r = Image.open(a.ref).convert("RGB").resize((1080, 1920), Image.LANCZOS)
    o = Image.open(a.ours).convert("RGB").resize((1080, 1920), Image.LANCZOS)
    if a.crop:
        box = (100, 230, 980, 1320)
        r, o = r.crop(box), o.crop(box)
    w, h = r.size
    out = Image.new("RGB", (w * 2 + 20, h + 50), (40, 40, 40))
    out.paste(r, (0, 50))
    out.paste(o, (w + 20, 50))
    d = ImageDraw.Draw(out)
    d.text((10, 15), "REFERENCE (upscaled from 720p)", fill="white")
    d.text((w + 30, 15), "OURS (1080p render)", fill="white")
    out.save(a.o)
    print(a.o)


if __name__ == "__main__":
    main()
