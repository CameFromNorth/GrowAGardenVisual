#!/usr/bin/env python3
"""Side-by-side: reference video frame | our frame (rendered as a still at full quality).

  compare2.py scripts2/demo-philidor.json NAME ref_t:our_t[:label] [...]  -> build/style2/compare_NAME.png
Our frames can also come from a rendered video with --video out2/x.mp4.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from PIL import Image, ImageDraw  # noqa: E402

REF = ROOT / "build" / "style2" / "ref" / "ref.mp4"


def grab(video, t, size):
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", f"{t}", "-i", str(video), "-frames:v", "1",
                                   "-vf", f"scale={size}:{size}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return Image.frombytes("RGB", (size, size), raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("name")
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--size", type=int, default=600)
    ap.add_argument("--video")
    a = ap.parse_args()
    S = a.size
    R = None
    if not a.video:
        from engine2 import timeline as T
        from engine2.render import Renderer
        tl = T.compile_script(T.load(a.script), 30)
        R = Renderer(tl, 1080, 1080)
    rows = []
    for p in a.pairs:
        parts = p.split(":")
        rt, ot = float(parts[0]), float(parts[1])
        lab = parts[2] if len(parts) > 2 else ""
        ref = grab(REF, rt, S)
        if R:
            ours = Image.fromarray(R.frame(int(round(ot * 30)))).resize((S, S), Image.LANCZOS)
        else:
            ours = grab(a.video, ot, S)
        row = Image.new("RGB", (2 * S + 10, S + 26), (25, 25, 25))
        row.paste(ref, (0, 26))
        row.paste(ours, (S + 10, 26))
        d = ImageDraw.Draw(row)
        d.text((6, 6), f"REFERENCE t={rt:.2f}s", fill=(255, 220, 0))
        d.text((S + 16, 6), f"OURS t={ot:.2f}s   {lab}", fill=(0, 255, 160))
        rows.append(row)
    out = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height
    pth = ROOT / "build" / "style2" / f"compare_{a.name}.png"
    out.save(pth)
    print(pth)


if __name__ == "__main__":
    main()
