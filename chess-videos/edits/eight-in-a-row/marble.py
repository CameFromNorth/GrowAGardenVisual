"""The board as a thing: slabs of light and dark marble, every square its own piece, bevelled edges, a thin joint.  marble.py -> build/.../board.npy (2 px per world px), tex/squares.png"""
import cv2
import numpy as np

import plan as P

N = 270                                                 # pixels per square
FILE = P.BUILD / "board.npy"


def field(r, n, octaves, f0=3.0, g=.55):
    """smooth noise, unit variance"""
    a = np.zeros((n, n), np.float32)
    for k in range(octaves):
        m = max(3, int(f0 * 2 ** k)) + 3
        a += g ** k * cv2.resize(r.normal(0, 1, (m, m)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
    return (a - a.mean()) / a.std()


def slab(r, n):
    """(cloud, veins): veins are the thin lines where a warped wave crosses zero"""
    yy, xx = np.mgrid[:n, :n].astype(np.float32) / n
    wx, wy = field(r, n, 6, 2.2), field(r, n, 6, 2.2)
    a = r.uniform(0, np.pi)
    v = np.zeros((n, n), np.float32)
    for f, w, k in ((2.1, .020, 1.0), (3.7, .012, .6), (6.3, .008, .4)):
        q = np.sin(2 * np.pi * (f * (xx * np.cos(a) + yy * np.sin(a)) + .34 * wx + .16 * wy))
        gy, gx = np.gradient(q)
        d = np.abs(q) / (np.hypot(gx, gy) * n + 1e-3)   # distance to the line, in slabs
        v = np.maximum(v, k * np.exp(-(d / w) ** 1.1) * np.clip(.55 + .45 * field(r, n, 3, 2.5), 0, 1))
        a += r.uniform(.3, .9)
    return field(r, n, 6, 2.0), v


def board():
    if FILE.exists():
        return np.load(FILE)
    r = np.random.default_rng(12)
    n = 2048
    big = [slab(r, n) for _ in range(2)]
    out = np.zeros((8 * N, 8 * N), np.float32)
    grit = r.normal(0, 1, out.shape).astype(np.float32)
    e = np.minimum(np.arange(N), N - 1 - np.arange(N)).astype(np.float32)
    ex, ey = np.meshgrid(e, e)
    X, Y = np.meshgrid(np.arange(N), np.arange(N))
    m = np.minimum(ex, ey)
    # bevel, lit from the upper left
    side = np.where(ex < ey, np.where(X < N / 2, 1, -1) * .8, np.where(Y < N / 2, 1, -1) * 1.0)
    bevel = np.exp(-((m - 4.0) / 2.6) ** 2) * side
    joint = np.clip((m - .6) / 1.8, 0, 1)
    for j in range(8):
        for i in range(8):
            dark = (i + j) % 2 == 1
            c, v = big[dark]
            x, y = r.integers(0, n - N, 2)
            q, w = c[y:y + N, x:x + N], v[y:y + N, x:x + N]
            k = r.integers(0, 4)
            q, w = np.rot90(q, k), np.rot90(w, k)
            t = 1 + .055 * r.normal()
            if dark:
                a = .118 * t * (1 + .22 * q) + .23 * w ** 1.4
                a = np.maximum(a, .035) + .070 * bevel
            else:
                a = .72 * t * (1 + .050 * q) - .30 * w ** .9
                a = np.maximum(a, .2) * (1 + .13 * bevel)
            out[j * N:(j + 1) * N, i * N:(i + 1) * N] = np.maximum(a, .02) * (.16 + .84 * joint)
    out *= 1 + .018 * cv2.GaussianBlur(grit, (0, 0), .8) / .35
    np.save(FILE, out.astype(np.float32))
    return out


if __name__ == "__main__":
    FILE.unlink(missing_ok=True)
    a = board()
    t = np.clip(np.tile(a, (2, 2))[::-1] * .46, 0, 1)   # the floor of the 3D pictures, 16 x 16 squares
    (P.BUILD / "tex").mkdir(exist_ok=True)
    for name, q in (("marble", t), ("board8", np.clip(a * .46, 0, 1))):
        cv2.imwrite(str(P.BUILD / f"tex/{name}.png"), (q * 255 + np.random.default_rng(1).uniform(0, 1, q.shape)).astype(np.uint8))
