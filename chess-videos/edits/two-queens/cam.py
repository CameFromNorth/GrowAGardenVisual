"""The one camera of the board film: numbers only, shared by the bake and the compositor."""
import math

import chess
import numpy as np

import plan as P

TOP = dict(p=.94 * .82, n=1.17 * .90, b=1.44 * .80, r=1.12 * .86, q=1.69 * .80, k=2.12 * .78)      # heights, as in world.py
PITCH, DIST, PXS = 58.0, 27.0, 168.0                    # camera: degrees, squares, px a square in the middle of the picture
CW, CH = 1640, 1500
AIM = np.array((4.0, 4.22, 0.0))
_a = math.radians(PITCH)
EYE = AIM + DIST * np.array((0, -math.cos(_a), math.sin(_a)))
FOV = 2 * math.degrees(math.atan(CH / 2 / PXS / DIST))
_f = -np.array((0, -math.cos(_a), math.sin(_a)))
_r, _u = np.array((1.0, 0, 0)), np.array((0, math.sin(_a), math.cos(_a)))


def px(x, y, z=0.0):
    """world -> px in the baked picture"""
    v = np.stack(np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)), -1) - EYE
    k = PXS * DIST / (v @ _f)
    return CW / 2 + (v @ _r) * k, CH / 2 - (v @ _u) * k


def poses():
    g, _ = P.game()
    s = {(p, q) for m in g for pos in (m["before"], m["after"]) for q, p in pos.items()}
    return sorted(s, key=lambda v: (v[0].lower() != "q", v[1], v[0]))


def crop(p, q):
    x, y, h = chess.square_file(q) + .5, chess.square_rank(q) + .5, TOP[p.lower()]
    d = 2.1 if p in "Qq" else 1.05
    X, Y = px([x - d, x + d, x - d, x + d, x], [y - 2.0, y - 2.0, y + d * .9, y + d * .9, y + .42], [0, 0, 0, 0, h + .06])
    x0, x1, y0, y1 = max(0, int(X.min())), min(CW, int(X.max()) + 1), max(0, int(Y.min()) - 6), min(CH, int(Y.max()) + 1)
    return x0, y0, x1, y1


def depth_scale(x, y, z=0.0):
    """px a square at a point"""
    return PXS * DIST / float((np.array((x, y, z), float) - EYE) @ _f)
