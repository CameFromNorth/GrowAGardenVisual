"""The whole film: graded 3D pictures (shots.py film) and the flat board, words on top, straight into ffmpeg.
render.py [--workers N] [--range f0,f1] [--dst name.mp4] [--draft]   |   render.py --stills 0,8,48.2,..  [--name s]"""
import argparse
import math
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grade as GR                                      # noqa: E402
import plan as P                                        # noqa: E402

FLAT = None
KN = P.HITB(42)
FADE = (52.35, 53.2)                                    # the 3D board becomes the flat one
FREEZE = int(math.ceil(P.f_of(48) - .5)) + 1            # as in shots.py

LAST = next(i for i in range(P.NF) if P.b_of((i + .5) / P.FPS) >= 53.25) - 1


def source(i, b):
    if 11 <= b < 36:
        return None
    if b >= 53.25:                                      # the space stays round the flat board
        return LAST
    return FREEZE if i > FREEZE and b < 50 else i


def flat():
    global FLAT
    if FLAT is None:
        import flat as F
        FLAT = F.Flat()
    return FLAT


# blows: beat, zoom, light
HITS = [(P.HITB(n), .013 if n < 4 else .009, .22 if n < 4 else .10) for n in range(1, 11)] + [(38, .010, .10), (39, .012, .12), (40, .028, .30), (KN, .050, .75), (48, .055, .85), (50, .030, .40), (52, .010, .12)]


def frame(i):
    b = P.b_of((i + .5) / P.FPS)
    s = source(i, b)
    if s is None:
        y = flat().frame(b, i)
    else:
        z, ex, dy = 1.0, 1.0 + .22 * GR.smooth((b - 46.9) / .2) * GR.smooth((51 - b) / 1), 0.0
        if b < 4:                                       # the first steps: she comes out of a close picture into the width of the board
            z += .15 * (1 - max(0.0, b) / 4) ** 1.7
        for q, a, l in HITS:
            d = (b - q) * P.BEAT
            if 0 <= d < 1.5:
                z += a * math.exp(-d / .16)
                ex += l * math.exp(-d / .20)
                dy += 260 * a * math.exp(-d / .10) * math.cos(d * 55)
        y = GR.finish(P.BUILD / f"frames/{s:04d}.exr", b, False, ex, z + abs(dy) / 900, dy, seed=i + 1)
        if b > FADE[0]:
            k = GR.smooth((b - FADE[0]) / (FADE[1] - FADE[0]))
            f = flat().final(b, i).astype(np.float32)
            y = y.astype(np.float32) * (1 - .48 * k)
            m = np.zeros((P.H, P.W, 1), np.float32)     # the plate of the flat board, 91..989 by 720..1618
            m[718:1621, 90:991] = k
            top = cv2.morphologyEx((f[660:718].max(-1) > 26).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((31, 25), np.uint8))      # heads that stand out over the plate
            m[660:718, :, 0] = cv2.GaussianBlur(top.astype(np.float32), (0, 0), .8) * k
            y = np.maximum(y * (1 - m) + f * m, f * k)
    return np.clip(GR.write(y, b) + .5, 0, 255).astype(np.uint8)


def one(a):
    i, sc = a
    im = frame(i)
    if sc != 1:
        im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    return im.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--range")
    ap.add_argument("--dst", default="full_v.mp4")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--stills")
    ap.add_argument("--name", default="t")
    a = ap.parse_args()
    if a.stills:
        for q in a.stills.split(","):
            i = max(0, min(P.NF - 1, int(P.f_of(float(q)) + .001)))
            cv2.imwrite(str(P.BUILD / f"stills/{a.name}_{float(q):05.2f}.png"), frame(i)[..., ::-1])
        return
    sc = .5 if a.draft else 1
    r0, r1 = (int(v) for v in a.range.split(",")) if a.range else (0, P.NF)
    dst = P.BUILD / a.dst
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{int(P.W * sc)}x{int(P.H * sc)}", "-r", "30", "-i", "-",
                           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-maxrate", "9.5M", "-bufsize", "19M",
                           "-x264-params", "keyint=150", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
    t = time.time()
    with mp.Pool(a.workers, cv2.setNumThreads, (1,)) as pool:
        for n, q in enumerate(pool.imap(one, [(i, sc) for i in range(r0, r1)], chunksize=4)):
            ff.stdin.write(q)
            if n % 60 == 59:
                print(r0 + n + 1, "/", r1, "%.2f fps" % ((n + 1) / (time.time() - t)), flush=True)
    ff.stdin.close()
    assert ff.wait() == 0
    print("done", dst, "%.0f s" % (time.time() - t))


if __name__ == "__main__":
    main()
