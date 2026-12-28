"""Replace whole groups of pictures (150 frames each) in full_v.mp4 by a newly rendered part, without touching the rest.

render.py --workers 4 --range 1200,1500 --dst part_v.mp4  &&  splice.py 1200 1500"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P                                        # noqa: E402

B = P.BUILD


def run(*a):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, a)], check=True)


def frames(f):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vf", "scale=108:192:flags=area", "-pix_fmt", "gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 192, 108).astype(np.int16)


def main():
    a, b = int(sys.argv[1]), int(sys.argv[2])
    assert a % 150 == 0 and (b % 150 == 0 or b == P.NF)
    old = frames(B / "full_v.mp4")
    assert len(old) == P.NF
    cuts = [q for q in (a, b) if 0 < q < P.NF]
    for f in B.glob("seg_*.mp4"):
        f.unlink()
    run("-i", B / "full_v.mp4", "-c", "copy", "-f", "segment", "-segment_frames", ",".join(map(str, cuts)), "-reset_timestamps", 1, B / "seg_%d.mp4")
    segs = sorted(B.glob("seg_*.mp4"))
    parts = ([segs[0]] if a else []) + [B / "part_v.mp4"] + ([segs[-1]] if b < P.NF else [])
    (B / "list.txt").write_text("".join(f"file '{f.name}'\n" for f in parts))
    run("-f", "concat", "-safe", 0, "-i", B / "list.txt", "-c", "copy", "-movflags", "+faststart", B / "joined_v.mp4")
    new = frames(B / "joined_v.mp4")
    pts = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(B / "joined_v.mp4")], capture_output=True, text=True).stdout.split()
    pts = np.sort([float(x.strip(",")) for x in pts])
    assert len(new) == P.NF and np.allclose(np.diff(pts), 1 / P.FPS, atol=2e-4), (len(new), np.diff(pts).min(), np.diff(pts).max())
    d = np.abs(new - old).mean((1, 2))
    assert d[:a].max(initial=0) == 0 and d[b:].max(initial=0) == 0, "frames outside the part have changed"
    ch = np.where(d > .6)[0]
    print("joined: %d frames, outside %d-%d nothing changed; pictures differ from frame %d to %d (beat %.2f to %.2f)" % (len(new), a, b - 1, ch.min(), ch.max(), P.b_of((ch.min() + .5) / P.FPS), P.b_of((ch.max() + .5) / P.FPS)))
    (B / "joined_v.mp4").replace(B / "full_v.mp4")
    for f in [*segs, B / "list.txt"]:
        f.unlink()


if __name__ == "__main__":
    main()
