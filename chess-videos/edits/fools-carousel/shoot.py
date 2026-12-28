"""Renders the film.  Everything that is finished stays on disk, a new call goes on where the last one stopped.

The opening has a fixed 3D camera (the push is a longer lens on a larger picture), so only the first position is rendered whole; every move is a few small
pictures of the region that changes, and what stands there afterwards is set into the still picture of the position.  Everything else is rendered picture by picture.

shoot.py board | above | free   --out plates [--scale 1] [--spp 6] [--limit seconds] [--range a,b] [--step 1]"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P                                        # noqa: E402
import scene as C                                       # noqa: E402

KEY = np.array([-9.4, 2.2, 11.0])


def kind(b):
    if C.CUT_HIGH <= b < C.CUT_BACK:
        return "above"
    return "board" if b < C.DIP[0] or C.DIP[1] <= b < P.DARK else "free"


beat = lambda i: P.b_of((i + .5) / P.FPS)
swings = lambda k: C.GAME[k]["cap"] is not None or (C.GAME[k]["piece"] == "n" and C.is_fool(C.GAME[k]["a"], k))     # a taken piece flies, the bell swings on
window = lambda k: (P.LAND[k] - C.dur(k), P.LAND[k] + (C.FLY if swings(k) else .02) / P.T)                      # beats in which ply k moves something
plate_size = lambda scale: (int(round(P.W * C.BIG * scale)), int(round(P.H * C.BIG * scale)))


def subs(b):
    """pictures within the shutter: several where something flies past the lens, one where only the camera drifts"""
    t = P.t_of(b)
    for m in C.GAME:
        d = t - P.t_of(m["land"])
        slow = m["i"] < P.QUEEN
        if -C.dur(m["i"]) * P.T < d < .01 or (m["cap"] is not None and -C.LEAD(m["i"]) < d < (C.FLY if slow else 1.0)):
            return 6 if slow else 8                     # enough that no single copies are seen
    return 6 if P.FALL + 1 < b < P.FALL + C.T_CAUGHT / P.T + .4 else 1


def rect(k, W, H):
    """the part of the still picture that ply k changes, shadows included: x, y, width, height"""
    key = lambda it: (it[0], it[1], tuple(np.round(it[2], 3).ravel()))
    b0, b1 = window(k)
    A, B = ({key(q) for q in C.pieces(b)} for b in (b0 - 1e-3, b1 + 1e-3))
    c = C.PLATE
    f = (c["t"] - c["o"]) / np.linalg.norm(c["t"] - c["o"])
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u, tv = np.cross(r, f), np.tan(np.radians(c["fov"] / 2))
    pts = []
    for b in np.linspace(b0 - 1e-3, b1 + 1e-3, 26):
        for q in C.pieces(b):
            if key(q) in A & B:
                continue
            h = dict(pawn=.95, knight=1.2, fool=1.5, bishop=1.45, rook=1.12, queen=1.7, king=2.0)[q[0]]
            for x in (-.46, .46):
                for y in (-.46, .46):
                    for z in (0, h):
                        p = (q[2] @ [x, y, z, 1])[:3]
                        pts.append(p)
                        if p[2] > 0:
                            pts.append(p + (p - KEY) * p[2] / (KEY[2] - p[2]))
    d = np.array(pts) - c["o"]
    x, y = W / 2 + (d @ r) / (d @ f) / (tv * W / H) * W / 2, H / 2 - (d @ u) / (d @ f) / tv * H / 2
    m = .024 * W
    x0, x1, y0, y1 = max(0, int(x.min() - m)), min(W, int(x.max() + m)), max(0, int(y.min() - m)), min(H, int(y.max() + m))
    return x0, y0, x1 - x0, y1 - y0


m_two = lambda k: C.GAME[k]["rook"] is not None


def feather(w, h, edge, W, H, x0, y0):
    """1 inside, soft towards the edges that lie within the picture"""
    a = lambda n, lo, hi: np.minimum(np.clip((np.arange(n) + .5) / edge, 0, 1) if lo else np.ones(n), np.clip((n - np.arange(n) - .5) / edge, 0, 1) if hi else np.ones(n))
    v = a(w, x0 > 0, x0 + w < W)[None] * a(h, y0 > 0, y0 + h < H)[:, None]
    return (v * v * (3 - 2 * v)).astype(np.float32)[..., None]


def save(f, v):
    t = str(f)[:-4] + ".tmp.npy"
    np.save(t, np.clip(v, 0, 6e4).astype(np.float16))
    os.replace(t, f)


def claim(f):
    """two processes may work on the same pictures; a claim older than ten minutes belongs to a process that was stopped"""
    if f.exists() and time.time() - f.stat().st_mtime > 600:
        f.unlink(missing_ok=True)
    try:
        os.close(os.open(f, os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--out", default="plates")
    ap.add_argument("--scale", type=float, default=1)
    ap.add_argument("--spp", type=int, default=6)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--range", default=f"0,{P.NF}")
    ap.add_argument("--limit", type=float, default=1e9)
    ap.add_argument("--nosub", action="store_true")
    a = ap.parse_args()
    import photo as F
    o = P.BUILD / a.out
    o.mkdir(parents=True, exist_ok=True)
    t0, n = time.time(), 0
    late = lambda: time.time() - t0 > a.limit
    W, H = plate_size(a.scale)
    pic = lambda *q, **k: np.dstack(F.picture(*q, **k))
    db = .5 / P.FPS / P.T

    if a.what == "board":
        b0 = window(0)[0] - .2
        dark = dict(key=0., rim=0., fill=0., curtain=0., top=0.)
        for name, ch in (("lamps", dict(bulbs=np.zeros(C.NB))), ("bulbs", dark)):
            if not (o / f"{name}.npy").exists():
                save(o / f"{name}.npy", pic(b0, W, H, 3 * a.spp, cam=C.PLATE, change=ch))
                print(name, "%.0f s" % (time.time() - t0), flush=True)
        if not (o / "P00.npy").exists():
            l, q = np.load(o / "lamps.npy").astype(np.float32), np.load(o / "bulbs.npy").astype(np.float32)
            l[..., :3] += q[..., :3]
            save(o / "P00.npy", l)
        for k in range(23):
            if (o / f"P{k + 1:02d}.npy").exists():
                continue
            x, y, w, h = R = rect(k, W, H)
            for i in range(P.NF):
                b = beat(i)
                if not window(k)[0] <= b < window(k)[1] or kind(b) != "board" or i % a.step or (o / f"m{i:04d}.npy").exists():
                    continue
                if late():
                    print("more")
                    return
                s = 1 if a.nosub else 3
                save(o / f"m{i:04d}.npy", pic(b, W, H, max(2, -(-a.spp // s)), s, db, seed=i, cam=C.PLATE, crop=R))
            base = np.load(o / f"P{k:02d}.npy").astype(np.float32)
            q = pic(window(k)[1] + .02, W, H, 2 * a.spp, seed=5000 + k, cam=C.PLATE, crop=R)
            v = feather(w, h, .016 * W, W, H, x, y)
            z = base[y:y + h, x:x + w]
            base[y:y + h, x:x + w] = z * (1 - v) + q * v
            np.save(o / f"R{k:02d}.npy", np.array(R))
            save(o / f"P{k + 1:02d}.npy", base)
            print("ply", k + 1, C.GAME[k]["san"], R, "%.0f s" % (time.time() - t0), flush=True)
    elif a.what == "clean":
        for k in range(23):                             # the region of every move without the man that moves: develop.py draws his blur on it
            f, R = o / f"B{k:02d}.npy", rect(k, W, H)
            if not f.exists():
                m, b = C.GAME[k], window(k)[0] - 1e-3
                gone = [C.xy(m["a"])] + ([C.xy(m["rook"][0])] if m["rook"] else [])
                men = [q for q in C.pieces(b) if min(np.hypot(*(q[2][:2, 3] - g)) for g in gone) > .1]
                save(f, pic(b, W, H, 2 * a.spp, seed=6000 + k, cam=C.PLATE, crop=R, men=men))
                print("clean", k + 1, "%.0f s" % (time.time() - t0), flush=True)
            if m_two(k):                                # castling: two men move against each other, so the blur is rendered in full
                for i in range(P.NF):
                    f = o / f"c{i:04d}.npy"
                    if window(k)[0] <= beat(i) < window(k)[1] and kind(beat(i)) == "board" and not f.exists():
                        save(f, pic(beat(i), W, H, 1, 8, db, seed=i, cam=C.PLATE, crop=R))
            else:                                       # every other move: one sharp picture, develop.py draws the moving man out along his way
                for i in range(P.NF):
                    f = o / f"s{i:04d}.npy"
                    if window(k)[0] <= beat(i) < window(k)[1] and kind(beat(i)) == "board" and not f.exists():
                        save(f, pic(beat(i), W, H, a.spp, seed=i, cam=C.PLATE, crop=R))
    elif a.what == "above":
        for name, ch, s in (("above", dict(slide=0.), 3), ("slide", dict(slide=1., key=0., rim=0., fill=0., curtain=0., top=0., bulbs=np.zeros(C.NB)), 3)):
            if not (o / f"{name}.npy").exists():
                save(o / f"{name}.npy", pic(73.0, W, H, s * a.spp, cam=C.HIGH, change=ch))
                print(name, "%.0f s" % (time.time() - t0), flush=True)
    else:
        r0, r1 = (int(v) for v in a.range.split(","))
        todo = [i for i in range(r0, r1, a.step) if kind(beat(i)) == "free" and not (o / f"{i:04d}.npy").exists()]
        w, h = int(round(P.W * a.scale)), int(round(P.H * a.scale))
        for i in todo:
            if late():
                print("more", len(todo) - n)
                return
            if (o / f"{i:04d}.npy").exists() or not claim(o / f"{i:04d}.lock"):
                continue                                # another process has it
            s = 1 if a.nosub else subs(beat(i))
            save(o / f"{i:04d}.npy", pic(beat(i), w, h, max(1, -(-a.spp // s)), s, db, seed=i))
            (o / f"{i:04d}.lock").unlink(missing_ok=True)
            n += 1
            if n % 5 == 0:
                print(f"{i} ({n}/{len(todo)})  {(time.time() - t0) / n:.1f} s a picture", flush=True)
    print("complete")


if __name__ == "__main__":
    main()
