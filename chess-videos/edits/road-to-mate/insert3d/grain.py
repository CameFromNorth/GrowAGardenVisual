"""Two grey pictures for the lacquered wood of the board: grain (along the files) and wear."""
import cv2
import numpy as np

import plan3d as P

r = np.random.default_rng(12)


def fbm(h, w, fy, fx, n, k=.55):
    out, a = np.zeros((h, w), np.float32), 1.0
    for i in range(n):
        g = r.random((int(fy * 2 ** i) + 3, int(fx * 2 ** i) + 3)).astype(np.float32)
        out += a * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        a *= k
    out -= out.min()
    return out / out.max()


N = 4096
g = np.zeros((N, N), np.float32)
for f in range(9):                                       # every file its own board; the ranks shift the grain
    for q in range(9):
        c = N / 8.8
        y0, y1, x0, x1 = (int(max(0, min(N, v))) for v in ((q + .4 - .0) * c, (q + 1.4) * c, (f + .4) * c, (f + 1.4) * c))
        if y1 <= y0 or x1 <= x0:
            continue
        h, w = y1 - y0, x1 - x0
        a = fbm(h, w, 1.2, 9, 3)
        ring = .5 + .5 * np.sin(a * 26 + r.random() * 6)
        fine = fbm(h, w, 5, 110, 2)
        g[y0:y1, x0:x1] = np.clip(.45 * a + .25 * ring + .45 * fine - .1 + r.uniform(-.12, .12), 0, 1)
(P.BUILD / "tex").mkdir(exist_ok=True)
cv2.imwrite(str(P.BUILD / "tex/grain.png"), (g * 255).astype(np.uint8))
cv2.imwrite(str(P.BUILD / "tex/wear.png"), (fbm(2048, 2048, 9, 9, 7, .62) * 255).astype(np.uint8))
