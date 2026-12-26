#!/usr/bin/env python3
"""Contact sheet of a video: sheet2.py video.mp4 out_prefix --every 0.5 --cols 8 --w 240 [--start s --end s]"""
import argparse, subprocess
ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("out")
ap.add_argument("--every", type=float, default=0.5); ap.add_argument("--cols", type=int, default=8)
ap.add_argument("--rows", type=int, default=6); ap.add_argument("--w", type=int, default=240)
ap.add_argument("--start", type=float, default=0); ap.add_argument("--end", type=float, default=None)
ap.add_argument("--frames", action="store_true", help="every frame (ignores --every)")
a = ap.parse_args()
dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", a.video]))
end = a.end or dur
per = a.cols * a.rows
step = (1 / 30) if a.frames else a.every
span = per * step
k, t = 0, a.start
while t < end - 1e-6:
    vf = ("" if a.frames else f"fps=1/{a.every},") + f"scale={a.w}:-2,drawtext=text='%{{pts\\:hms}}':x=3:y=3:fontcolor=yellow:fontsize=13,tile={a.cols}x{a.rows}"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t}", "-t", f"{min(span, end - t)}", "-i", a.video,
                    "-vf", vf.replace("pts\\:hms", "pts\\:hms\\:" + f"{t}") if False else vf, "-frames:v", "1", f"{a.out}_{k:02d}.jpg"], check=True)
    print(f"{a.out}_{k:02d}.jpg  ({t:.2f}s..)")
    k += 1; t += span
