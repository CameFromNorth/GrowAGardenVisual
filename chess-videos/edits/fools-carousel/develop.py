"""Finishes the rendered pictures (comp.py) and makes the film.   develop.py --plates plates --dst full_v.mp4 [--step 1] [--scale 1] [--workers 2] [--range a,b]"""
import argparse
import multiprocessing as mp
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comp as K                                        # noqa: E402
import plan as P                                        # noqa: E402
import scene as C                                       # noqa: E402
import shoot as S                                       # noqa: E402


@lru_cache(3)
def plate(d, name):
    return np.load(P.BUILD / d / f"{name}.npy").astype(np.float32)


def look(v, zoom):
    """the still picture through a longer lens, at film size"""
    h, w = v.shape[:2]
    s = P.W / w * zoom
    M = np.float32([[s, 0, P.W / 2 - s * w / 2], [0, s, P.H / 2 - s * h / 2]])
    f = lambda x, m: cv2.warpAffine(x, M, (P.W, P.H), flags=m, borderMode=cv2.BORDER_REPLICATE)
    return np.dstack([np.maximum(f(v[..., :3], cv2.INTER_CUBIC), 0), f(v[..., 3], cv2.INTER_LINEAR)])


def smear(A, v):
    """mean of the picture along the way v (pixels) the man goes while the shutter is open"""
    n = max(1, int(np.ceil(np.hypot(*v) * 1.5)))
    if n == 1:
        return A
    o = np.zeros_like(A)
    for t in (np.arange(n) + .5) / n - .5:
        o += cv2.warpAffine(A, np.float32([[1, 0, v[0] * t], [0, 1, v[1] * t]]), (A.shape[1], A.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return o / n


def fill(m, d, k, i, R, W, H):
    """motion blur of one moving man.  m is sharp; what is nearer to us than in the picture without him is the man, the rest that differs is his shadow"""
    g, b, dt = C.GAME[k], S.beat(i), .5 / P.FPS / P.T
    after = b > g["land"] - .5 * C.LEAD(k) / P.T        # the taker stands (or nearly): now only the taken man flies
    if after and g["cap"] is None:
        return m
    base = plate(d, f"P{k + 1:02d}")[R[1]:R[1] + R[3], R[0]:R[0] + R[2]] if after else plate(d, f"B{k:02d}")
    pos = []
    for q in (b - dt / 2, b + dt / 2):
        if after:
            p = C.pieces(q)[-1][2] @ [0, 0, .5, 1]
        else:
            (x, y), z = C.travel(g, C.clamp((q - g["land"]) / C.dur(k) + 1))
            p = np.array([x, y, z + .5])
        pos.append(np.array(K.project(C.PLATE, p[:3])[:2]) * W / P.W)
    v = pos[1] - pos[0]
    if np.hypot(*v) < 1.5:
        return m
    # only round the man and his shadow is anything taken for movement; the thin edges of the men that stand still are no part of it
    M = C.pieces(b)[-1][2] if after else next(q[2] for q in C.pieces(b) if np.hypot(*(q[2][:2, 3] - C.travel(g, C.clamp((b - g["land"]) / C.dur(k) + 1))[0])) < .02)
    pts = [(M @ [x, y, z, 1])[:3] for x in (-.5, .5) for y in (-.45, .45) for z in (0, 1.75 if g["piece"] in "qQkK" or after else 1.5)]
    pts2 = pts + [p + (p - S.KEY) * p[2] / (S.KEY[2] - p[2]) for p in pts if p[2] > 0]

    def window(ps, pad):
        q = np.array([K.project(C.PLATE, p)[:2] for p in ps]) * W / P.W - [R[0], R[1]]
        w = np.zeros(m.shape[:2], np.float32)
        x0, y0 = np.maximum(q.min(0) - pad, 0).astype(int)
        x1, y1 = np.maximum(q.max(0) + pad, 0).astype(int)
        w[y0:y1, x0:x1] = 1
        return cv2.GaussianBlur(w, (0, 0), pad / 3)
    a = np.clip((base[..., 3] - m[..., 3] - .035) / .05, 0, 1) * window(pts, 12)
    core = cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    a = np.minimum(a, cv2.dilate(core, np.ones((9, 9), np.uint8)))
    a = cv2.GaussianBlur(cv2.dilate(a, np.ones((3, 3), np.uint8)), (0, 0), .7)[..., None]                    # the soft edge belongs to him
    free = (1 - cv2.dilate(a[..., 0], np.ones((5, 5), np.uint8)))[..., None]
    sh = np.clip(cv2.GaussianBlur(m[..., :3], (0, 0), 1.2) / np.maximum(cv2.GaussianBlur(base[..., :3], (0, 0), 1.2), 1e-3), .02, 3)
    sh = cv2.medianBlur(cv2.medianBlur(sh.astype(np.float32), 5), 5)
    sh = (1 + (sh - 1) * window(pts2, 26)[..., None]) * free
    q = cv2.GaussianBlur(np.dstack([sh, free]), (0, 0), 9)
    sh = sh + (1 - free) * (q[..., :3] + 1e-3) / (q[..., 3:] + 1e-3)                                          # his shadow, carried on beneath him
    A, F, sh = smear(a[..., 0], v)[..., None], smear(m[..., :3] * a, v), smear(sh, v)
    o = np.dstack([base[..., :3] * sh * (1 - A) + F, m[..., 3]]).astype(np.float32)
    w = window(pts2, 34)[..., None]                     # elsewhere the still picture stays as it is
    return o * w + np.dstack([base[..., :3], m[..., 3]]) * (1 - w)


def light(d, i):
    """linear picture and distance of frame i"""
    b = S.beat(i)
    k = S.kind(b)
    if k == "free":
        q = sorted(int(f.stem) for f in (P.BUILD / d).glob("[0-9]*.npy") if f.stem.isdigit())
        v = plate(d, f"{max([x for x in q if x <= i and S.kind(S.beat(x)) == 'free'][-1:] or [min(q)], default=0):04d}")                                                     # in a coarse preview the last one there is
        return look(v, 1.0) if v.shape[0] != P.H else v
    if k == "above":
        v = plate(d, "above").copy()
        v[..., :3] += plate(d, "slide")[..., :3] * C.ease((b - C.CUT_HIGH - .3) / .9)
        return look(v, C.zoom(b))
    n = sum(1 for q in range(23) if S.window(q)[1] <= b)
    if b < 2.4:                                         # the lamps come up, the ring of bulbs lights one after the other
        v = plate(d, "lamps") * (.16 + .84 * C.ease((b + .8) / 2.6))
        v[..., 3] = plate(d, "lamps")[..., 3]
        v = look(v, C.zoom(b))
        v[..., :3] += look(plate(d, "bulbs"), C.zoom(b))[..., :3] * K.lit(b, C.camera(b))
    else:
        v = plate(d, f"P{n:02d}")
    f = next((x for x in (P.BUILD / d / f"m{j:04d}.npy" for j in range(i, i - 4, -1) if n < 23 and S.window(n)[0] <= S.beat(j) and S.beat(i) < S.window(n)[1]) if x.exists()), None)
    if f:
        m, H, W = np.load(f).astype(np.float32), *plate(d, f"P{n:02d}").shape[:2]
        x, y, w, h = S.rect(n, W, H)
        if S.m_two(n):
            c = P.BUILD / d / f"c{i:04d}.npy"
            m = np.load(c).astype(np.float32) if c.exists() else m
        elif (P.BUILD / d / f"s{i:04d}.npy").exists() and (P.BUILD / d / f"B{n:02d}.npy").exists():
            m = fill(np.load(P.BUILD / d / f"s{i:04d}.npy").astype(np.float32), d, n, i, (x, y, w, h), W, H)
        a = S.feather(w, h, .016 * W, W, H, x, y)
        v = plate(d, f"P{n:02d}").copy()
        v[y:y + h, x:x + w] = v[y:y + h, x:x + w] * (1 - a) + m * a
        return look(v, C.zoom(b))
    return v if b < 2.4 else look(v, C.zoom(b))


def one(a):
    d, i, scale = a
    cv2.setNumThreads(1)
    v = light(d, i)
    im = K.finish(v[..., :3], v[..., 3], S.beat(i), i)
    if scale != 1:
        im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return im.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plates", default="plates")
    ap.add_argument("--dst", default="full_v.mp4")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--scale", type=float, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--range", default=f"0,{P.NF}")
    a = ap.parse_args()
    r0, r1 = (int(v) for v in a.range.split(","))
    fr = list(range(r0, r1, a.step))
    w, h = int(P.W * a.scale), int(P.H * a.scale)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{P.FPS}/{a.step}", "-i", "-",
                           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-threads", "2", "-preset", "slow" if a.scale == 1 else "veryfast",
                           "-crf", "17" if a.scale == 1 else "23", "-maxrate", "20M", "-bufsize", "60M", "-x264-params", "keyint=150:scenecut=0:aq-mode=3", "-colorspace", "bt709", "-color_primaries", "bt709",
                           "-color_trc", "bt709", "-movflags", "+faststart", str(P.BUILD / a.dst)], stdin=subprocess.PIPE)
    t = time.time()
    with mp.Pool(a.workers) as pool:
        for n, q in enumerate(pool.imap(one, [(a.plates, i, a.scale) for i in fr], chunksize=2)):
            ff.stdin.write(q)
            if n % 60 == 59:
                print(n + 1, "/", len(fr), f"{(time.time() - t) / (n + 1):.2f} s a picture", flush=True)
    ff.stdin.close()
    assert ff.wait() == 0
    print("done", a.dst, f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
