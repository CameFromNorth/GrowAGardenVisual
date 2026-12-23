"""render.py --stills k,k,.. | --draft | (full)  [--workers N]"""
import argparse
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan  # noqa: E402

OUT = plan.ROOT / "build/edits/stress-relief-game14"
P = None


def init(ss):
    global P
    import cv2
    cv2.setNumThreads(1)
    import page
    P = page.Page(ss)


def still(a):
    import cv2
    k, name = a
    i = max(0, min(plan.NF - 1, round(plan.t_of(k) * 30)))
    f = OUT / "stills" / name
    cv2.imwrite(str(f), P.frame(i)[..., ::-1])
    return str(f)


def chunk(a):
    i0, i1, scale = a
    import cv2
    out = []
    for i in range(i0, i1):
        f = P.frame(i)
        if scale != 1:
            f = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        out.append(f.tobytes())
    return b"".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--range")
    a = ap.parse_args()
    (OUT / "stills").mkdir(parents=True, exist_ok=True)
    if a.stills:
        ks = [float(x) for x in a.stills.split(",")]
        init(1.5)
        for j, k in enumerate(ks):
            print(still((k, f"s{j:02d}_{k:+07.2f}.png")))
        return
    scale, ss = (.5, .75) if a.draft else (1, 1.5)
    dst = OUT / ("draft_v.mp4" if a.draft else "full_v.mp4")
    r0, r1 = (int(x) for x in a.range.split(",")) if a.range else (0, plan.NF)
    # cut the jobs at drawing boundaries so that no drawing is painted twice
    cuts = [r0]
    for i in range(r0 + 1, r1):
        if plan.drawing(i) != plan.drawing(i - 1) and i - cuts[-1] >= 20:
            cuts.append(i)
    cuts.append(r1)
    jobs = [(x, y, scale) for x, y in zip(cuts, cuts[1:])]
    w, h = int(1080 * scale), int(1920 * scale)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", "-",
                           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast" if a.draft else "medium",
                           "-crf", "24" if a.draft else "18", "-maxrate", "16M", "-bufsize", "32M", "-colorspace", "bt709", "-color_primaries", "bt709",
                           "-color_trc", "bt709", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
    t = time.time()
    with mp.Pool(a.workers, init, (ss,)) as pool:
        for j, b in enumerate(pool.imap(chunk, jobs)):
            ff.stdin.write(b)
            if j % 10 == 9:
                print(jobs[j][1], "/", r1, f"{(jobs[j][1] - r0) / (time.time() - t):.1f} fps", flush=True)
    ff.stdin.close()
    assert ff.wait() == 0
    print("done", dst, f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
