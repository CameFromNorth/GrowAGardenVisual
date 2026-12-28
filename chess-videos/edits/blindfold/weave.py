"""Gauze: a plain open weave, thread by thread.  tile() for the 3D cloth, macro() for the dive through the holes."""
import cv2
import numpy as np


def vn(h, w, cell, seed, wrap=False):
    """smooth noise -1..1, optionally tileable"""
    r = np.random.default_rng(seed)
    cy, cx = (cell, cell) if np.isscalar(cell) else cell
    gh, gw = max(2, int(round(h / cy))), max(2, int(round(w / cx)))
    g = r.uniform(-1, 1, (gh, gw)).astype(np.float32)
    g = np.pad(g, 2, mode="wrap")
    y = (np.arange(h) / h * gh + 2).astype(np.float32)
    x = (np.arange(w) / w * gw + 2).astype(np.float32)
    return cv2.remap(g, np.broadcast_to(x[None], (h, w)).copy(), np.broadcast_to(y[:, None], (h, w)).copy(), cv2.INTER_CUBIC)


def weave(h, w, nx, ny, fill=.60, seed=0, fibres=0, wobble=.13):
    """nx warp threads (vertical) and ny weft threads (horizontal) on h x w px.
    returns opacity 0..1 and height 0..1 (tileable)"""
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    sx, sy = w / nx, h / ny
    # hand-made irregularity: threads wander and swell
    ux = X / sx + wobble * vn(h, w, (sy * 3.1, sx * 1.0), seed + 1) + .10 * vn(h, w, (sy * 9, sx * 3), seed + 2)
    uy = Y / sy + wobble * vn(h, w, (sy * 1.0, sx * 3.1), seed + 3) + .10 * vn(h, w, (sy * 3, sx * 9), seed + 4)
    ix, iy = np.floor(ux), np.floor(uy)
    dx, dy = np.abs(ux - ix - .5) * 2, np.abs(uy - iy - .5) * 2                       # 0 on the thread's axis .. 1 between threads
    fx = fill * (1 + .22 * vn(h, w, (sy * 6, sx * 1.0), seed + 5))
    fy = fill * (1 + .22 * vn(h, w, (sy * 1.0, sx * 6), seed + 6))
    a = np.clip((fx - dx) * sx * .5 + .5, 0, 1)
    b = np.clip((fy - dy) * sy * .5 + .5, 0, 1)
    ra, rb = np.sqrt(np.clip(1 - (dx / np.maximum(fx, .05)) ** 2, 0, 1)), np.sqrt(np.clip(1 - (dy / np.maximum(fy, .05)) ** 2, 0, 1))
    over = np.cos(np.pi * (uy - .5)) * np.where(ix % 2 == 0, 1, -1)                   # warp goes over and under the weft
    over2 = np.cos(np.pi * (ux - .5)) * np.where(iy % 2 == 0, -1, 1)
    ha, hb = a * (.50 * ra + .30 + .20 * over), b * (.50 * rb + .30 + .20 * over2)
    # yarn: twisted fibres
    tw = .10 * np.sin((uy * 2 * np.pi * 2.2) + dx * 2.0 * np.sign(ux - ix - .5)) * a
    tv = .10 * np.sin((ux * 2 * np.pi * 2.2) + dy * 2.0 * np.sign(uy - iy - .5)) * b
    H = np.maximum(ha + tw * .5, hb + tv * .5)
    op = np.maximum(a, b)
    return op.astype(np.float32), np.clip(H, 0, 1).astype(np.float32)


def macro(w=2160, h=3840, n=11, seed=5):
    """a few threads, very close: shaded yarn with loose fibres.  returns value 0..1 and opacity"""
    s = w / n
    ny = int(round(h / s))
    op, H = weave(h, w, n, ny, fill=.47, seed=seed, wobble=.16)
    H = cv2.GaussianBlur(H, (0, 0), 2.2)
    gx, gy = cv2.Sobel(H, cv2.CV_32F, 1, 0, ksize=5) / 16, cv2.Sobel(H, cv2.CV_32F, 0, 1, ksize=5) / 16
    k = s * .55
    nz = 1 / np.sqrt(1 + (gx * k) ** 2 + (gy * k) ** 2)
    l = np.clip((-gx * k * -.55 + -gy * k * -.62 + .62) * nz, 0, 1.4)
    fib = np.zeros((h, w), np.float32)
    r = np.random.default_rng(seed + 9)
    for i in range(5200):                             # fibres along the yarn and a few that stick out
        vert = r.random() < .5
        L = r.uniform(.6, 2.6) * s
        if vert:
            x = (int(r.integers(0, n)) + .5 + r.normal(0, .20)) * s
            y = r.uniform(0, h)
            a = np.pi / 2 + r.normal(0, .16)
        else:
            y = (int(r.integers(0, ny)) + .5 + r.normal(0, .20)) * s
            x = r.uniform(0, w)
            a = r.normal(0, .16)
        if r.random() < .07:
            a += r.normal(0, .8)
        t = np.linspace(-.5, .5, 9)
        c = r.normal(0, .10) * s
        px = x + np.cos(a) * L * t - np.sin(a) * c * (1 - 4 * t * t)
        py = y + np.sin(a) * L * t + np.cos(a) * c * (1 - 4 * t * t)
        cv2.polylines(fib, [np.round(np.c_[px, py] * 16).astype(np.int32)], False, float(r.uniform(.25, 1)), int(r.integers(1, 4)), cv2.LINE_AA, 4)
    fib = cv2.GaussianBlur(fib, (0, 0), .9)
    v = np.clip(l * (.62 + .20 * H) + .24 * fib * (.4 + .6 * op) - .10 * (vn(h, w, 3.5, seed + 20) * .5 + .5), 0, 1)
    al = np.maximum(op, np.clip(fib * .75, 0, 1))
    return (v * al).astype(np.float32), al.astype(np.float32)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    A = Path(__file__).resolve().parent.parent.parent / "build/edits/blindfold/art"
    A.mkdir(parents=True, exist_ok=True)
    op, H = weave(2048, 2048, 64, 64, fill=.62, seed=2)
    cv2.imwrite(str(A / "gauze_op.png"), (op * 255).astype(np.uint8))
    cv2.imwrite(str(A / "gauze_h.png"), (cv2.GaussianBlur(H, (0, 0), 1.0) * 255).astype(np.uint8))
    v, a = macro()
    cv2.imwrite(str(A / "macro.png"), np.dstack([v * 255, v * 255, v * 255, a * 255]).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 2])
    print("weave ok")
