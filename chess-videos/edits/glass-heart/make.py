"""make.py final | preview        puts the four films together (plan.FILMS) in pieces of 60 frames; pieces that are there are kept, so it can be stopped at any time.
Pieces after the words of the first picture are the same in all films and are made only once."""
import multiprocessing as mp
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P                                        # noqa: E402

N = 60


def pieces(film):
    """(owner, from, to) in frames of the long film"""
    k = P.FILMS[film]
    a, own = P.frame_of(k["start"]), P.frame_of(k["until"]) + 2
    out = []
    while a < P.NF:
        b = min(P.NF, (a // N + 1) * N)
        out.append((film if a < own else "glass-heart", a, b))
        a = b
    return out


def name(mode, p):
    return P.BUILD / f"seg_{mode}/{p[0]}_{p[1]:03d}.mp4"


def make(job):
    mode, w, (film, a, b) = job
    os.environ["OMP_NUM_THREADS"] = "1"
    import numpy as np

    import comp as C
    dst = name(mode, (film, a, b))
    if dst.exists():
        return
    F = C.Film(w, film=film)
    tmp = dst.with_suffix(".tmp.mp4")
    pr = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{F.w}x{F.h}", "-r", str(P.FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                           "-c:v", "libx264", "-threads", "1", "-preset", "slow" if mode == "final" else "veryfast", "-crf", "17" if mode == "final" else "21", "-x264-params", "open-gop=0:keyint=60",
                           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(tmp)], stdin=subprocess.PIPE)
    for f in range(a, b):
        pr.stdin.write((F.frame(f) * 255 + .5).astype(np.uint8).tobytes())
    pr.stdin.close()
    assert pr.wait() == 0
    tmp.replace(dst)
    print(dst.name, flush=True)


def main(mode, films, workers):
    import comp as C
    w = 1080 if mode == "final" else 540
    miss = C.complete()
    if mode == "final":
        assert not miss, miss
    (P.BUILD / f"seg_{mode}").mkdir(exist_ok=True)
    jobs = list(dict.fromkeys(p for f in films for p in pieces(f)))
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=2) as pool:
        for _ in pool.imap_unordered(make, [(mode, w, j) for j in jobs]):
            pass
    for f in films:
        l = P.BUILD / f"seg_{mode}/{f}.txt"
        l.write_text("".join(f"file '{name(mode, p)}'\n" for p in pieces(f)))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(l), "-c", "copy", str(P.BUILD / f"{f}_{mode}_v.mp4")], check=True)
        print("ready", f, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], [x for x in a[1:] if x in P.FILMS] or list(P.FILMS), int(os.environ.get("GH_THREADS", "3")))
