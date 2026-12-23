"""The night stadium: one 3D world for every view.  x = files 0..8, y = ranks 0..8, z up, 1 = one board square.
Cam projects it; seats, lamps and the goals are points and lines, the pitch is a texture on z = 0."""
import math
from pathlib import Path

import cv2
import numba as nb
import numpy as np

W, H = 1080, 1920
SQ, UP = 118, 2
RIM = 1.7                                               # run-off around the pitch in the texture (squares)
GX0, GX1, GH, GTOP, GBOT = 2.25, 5.75, 1.30, .78, 1.12  # goal: posts, height, depth above and below


def vn(h, w, cell, seed):
    r = np.random.default_rng(seed)
    cy, cx = (cell, cell) if np.isscalar(cell) else cell
    g = r.uniform(-1, 1, (int(h / cy) + 4, int(w / cx) + 4)).astype(np.float32)
    y, x = (np.arange(h) / cy + 1).astype(np.float32), (np.arange(w) / cx + 1).astype(np.float32)
    return cv2.remap(g, np.broadcast_to(x[None], (h, w)).copy(), np.broadcast_to(y[:, None], (h, w)).copy(), cv2.INTER_CUBIC)


class Cam:
    def __init__(s, eye, tgt=None, fov=50, roll=0.0, centre=(540.0, 960.0), f=None, flat=False):
        s.eye = np.array(eye, float)
        if flat:
            fw, up = np.array([0, 0, -1.0]), np.array([0, 1.0, 0])
        else:
            fw = np.array(tgt, float) - s.eye
            fw /= np.linalg.norm(fw)
            up = np.array([0, 0, 1.0])
        rt = np.cross(fw, up)
        rt /= np.linalg.norm(rt)
        up = np.cross(rt, fw)
        a = math.radians(roll)
        s.rt, s.up, s.fw = rt * math.cos(a) + up * math.sin(a), up * math.cos(a) - rt * math.sin(a), fw
        s.f = f or H / 2 / math.tan(math.radians(fov / 2))
        s.cx, s.cy = centre

    def px(s, P):
        v = np.atleast_2d(np.asarray(P, float)) - s.eye
        d = v @ s.fw
        k = s.f / np.where(np.abs(d) < 1e-6, 1e-6, d)
        return np.stack([s.cx + v @ s.rt * k, s.cy - v @ s.up * k], 1), d

    def hom(s):
        """pitch plane (x, y, 1) -> screen"""
        o = -s.eye
        R = np.stack([s.rt, s.up, s.fw])
        A = np.stack([R[:, 0], R[:, 1], R @ o], 1)
        return np.array([[s.f, 0, s.cx], [0, -s.f, s.cy], [0, 0, 1.0]]) @ A


# ------------------------------------------------------------------ pitch
def pitch():
    """mown in a chequerboard: that is the board.  RGB uint8, origin = (-RIM, 8 + RIM)"""
    q = SQ * UP
    n = int((8 + 2 * RIM) * q)
    m = int(RIM * q)
    X, Y = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32))
    ix, iy = np.floor((X - m) / q).astype(int), np.floor((Y - m) / q).astype(int)
    lightsq = (ix + iy) % 2 == 0
    on = (ix >= 0) & (ix < 8) & (iy >= 0) & (iy < 8)
    e = np.minimum(np.minimum((X - m) % q, q - 1 - (X - m) % q), np.minimum((Y - m) % q, q - 1 - (Y - m) % q)) + 2.2 * vn(n, n, 7, 1) + 1.0 * vn(n, n, 2.5, 2)
    k = np.clip((e + .5) / 3.5, 0, 1)
    bl = .60 * vn(n, n, (9, 1.7), 3) + .40 * vn(n, n, (22, 3.0), 4)                  # blades leaning along the mower's way
    bd = .60 * vn(n, n, (1.7, 9), 5) + .40 * vn(n, n, (3.0, 22), 6)
    big = vn(n, n, 260, 7)
    L = np.where(lightsq, 1.0, 0.0) * k + .5 * (1 - k)
    v = L * (1 + .17 * bl + .05 * big) + (1 - L) * .30 * (1 + .24 * bd + .06 * big)
    v = np.where(on, v, .335 * (1 + .20 * bd + .07 * big))
    v *= 1 + .06 * vn(n, n, 2.0, 8)
    col = np.array([40, 52, 74], np.float32)
    im = v[..., None] * col * np.array([1.0, 1.0, 1.0], np.float32)
    # white lines
    M = np.zeros((n, n), np.uint8)
    P = lambda x, y: (int(round((m + x * q) * 8)), int(round((m + (8 - y) * q) * 8)))
    w = int(round(.030 * q))
    a = dict(lineType=cv2.LINE_AA, shift=3)
    cv2.rectangle(M, P(0, 8), P(8, 0), 255, int(w * 1.5), **a)
    for v_, s_ in ((0, 1), (8, -1)):
        cv2.rectangle(M, P(1.35, v_), P(6.65, v_ + s_ * 1.62), 150, w, **a)
        cv2.rectangle(M, P(2.7, v_), P(5.3, v_ + s_ * .60), 150, w, **a)
        cv2.circle(M, P(4, v_ + s_ * 1.12), int(.035 * q * 8), 150, -1, **a)
        cv2.ellipse(M, P(4, v_ + s_ * 1.12), (int(.92 * q * 8), int(.92 * q * 8)), 0, *((37, 143) if s_ < 0 else (217, 323)), 150, w, **a)
    cv2.line(M, P(0, 4), P(8, 4), 165, w, **a)
    cv2.circle(M, P(4, 4), int(1.12 * q * 8), 165, w, **a)
    for x, y, a0 in ((0, 0, 270), (8, 0, 180), (8, 8, 90), (0, 8, 0)):
        cv2.ellipse(M, P(x, y), (int(.30 * q * 8), int(.30 * q * 8)), 0, a0, a0 + 90, 200, w, **a)
    c = M.astype(np.float32) / 255 * (.80 + .30 * vn(n, n, 3, 9) + .12 * vn(n, n, 40, 10))
    c = np.clip(c, 0, 1)[..., None]
    im = im * (1 - c * .92) + np.array([196, 212, 236], np.float32) * c * .92
    return np.clip(im, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ stands
def loop(d, step, off=0.0):
    """points along a rounded rectangle at distance d around the pitch"""
    a, c = 8.0, 2 * math.pi * d / 4
    L = 4 * (a + c)
    n = int(L / step)
    t = (np.arange(n) + off) / n * L
    s = np.floor(t / (a + c)).astype(int) % 4
    u = t - np.floor(t / (a + c)) * (a + c)
    g = np.clip((u - a) / c, 0, 1) * math.pi / 2
    st = u <= a
    x = np.where(st, u, a + d * np.sin(g))
    y = np.where(st, -d, -d * np.cos(g))                # bottom side, then the corner
    x, y = x - 4, y - 4
    cs, sn = np.array([1, 0, -1, 0])[s], np.array([0, 1, 0, -1])[s]
    return np.stack([x * cs - y * sn + 4, x * sn + y * cs + 4], 1)


def seats():
    """(x, y, z), size, brightness, phase, holds a light"""
    r = np.random.default_rng(11)
    P = []
    for i in range(25):
        q = loop(2.15 + .195 * i, .135, r.random())
        P.append(np.c_[q, np.full(len(q), .34 + .125 * i)])
    for i in range(27):
        q = loop(7.35 + .215 * i, .145, r.random())
        P.append(np.c_[q, np.full(len(q), 4.25 + .185 * i)])
    P = np.vstack(P)
    P += r.normal(0, [.018, .018, .008], P.shape)
    P = P[r.random(len(P)) < .94]
    n = len(P)
    return P, r.uniform(.85, 1.15, n), r.uniform(.55, 1.0, n), r.uniform(0, 1, n), r.random(n)


def ring_board():
    """the strip of light between the two tiers"""
    q = loop(6.95, .25)
    return np.c_[q, np.full(len(q), 3.72)], np.c_[q, np.full(len(q), 3.98)]


def lamps():
    """floodlight banks: position of every lamp, bank number"""
    out, bank = [], []
    B = [((-.55, 22.5, 10.5), (1, 0, 0)), ((8.55, 22.5, 10.5), (1, 0, 0)), ((-.55, -14.5, 10.5), (1, 0, 0)), ((8.55, -14.5, 10.5), (1, 0, 0)),
         ((4.0, 23.2, 11.4), (1, 0, 0)), ((4.0, -15.2, 11.4), (1, 0, 0))]
    for k, (c, ax) in enumerate(B):
        nx, nz, s = (6, 4, .44) if k < 4 else (7, 1, .50)
        for i in range(nx):
            for j in range(nz):
                out.append((c[0] + (i - (nx - 1) / 2) * s, c[1], c[2] + (j - (nz - 1) / 2) * s))
                bank.append(k)
    return np.array(out), np.array(bank)


# ------------------------------------------------------------------ goals
def goal(side, push=0.0, at=(3.5, .85), wob=0.0, n=(26, 7, 11), tall=1.0):
    """posts and net as polylines.  side +1: Black's end (y = 8), -1: White's end.  push: how far the net is hit out at (x, z)"""
    nx, nt, nb_ = n
    y = lambda d: 8 + d if side > 0 else -d
    X = np.linspace(GX0, GX1, nx)
    rows = []
    for i in range(nt + nb_):
        if i < nt:
            f = i / (nt - 1)
            d, z = GTOP * f, GH - .05 * f - .05 * math.sin(math.pi * f)
        else:
            f = (i - nt + 1) / nb_
            d, z = GTOP + (GBOT - GTOP) * f, (GH - .05) * (1 - f)
        s = np.sin(np.pi * (X - GX0) / (GX1 - GX0))
        dd = d + .06 * s * (i >= nt) + push * np.exp(-(((X - at[0]) / .62) ** 2 + ((z - at[1]) / .42) ** 2)) * min(1, d / .5)
        dd = dd + wob * np.sin(X * 5 + i) * .05
        rows.append(np.stack([X, np.array([y(v) for v in dd]), np.full(nx, z)], 1))
    G = np.stack(rows)
    net = [G[i] for i in range(len(G))] + [G[:, j] for j in range(nx)]
    for x in (GX0, GX1):                                # side nets
        for f in np.linspace(.12, .88, 5):
            net.append(np.array([[x, y(GTOP * f), GH - .05], [x, y(GBOT * f), 0]]))
        for z in np.linspace(.14, .92, 6) * GH:
            net.append(np.array([[x, y(0), z], [x, y(GTOP + (GBOT - GTOP) * (1 - z / GH)), z]]))
    for q in net:
        q[:, 2] *= tall
    fr = [np.array([[GX0, y(0), 0], [GX0, y(0), GH]]), np.array([[GX1, y(0), 0], [GX1, y(0), GH]]), np.array([[GX0, y(0), GH], [GX1, y(0), GH]])]
    for q in fr:
        q[:, 2] *= tall
    return fr, net


# ------------------------------------------------------------------ drawing kernels
@nb.njit(cache=True, fastmath=True)
def heads(buf, X, Y, Rr, lx, ly, br, tint):
    """small lit balls (the crowd): over, painted in the given order"""
    H_, W_ = buf.shape[:2]
    for n in range(len(X)):
        r = Rr[n]
        if r < .4:
            continue
        x0, x1 = max(0, int(X[n] - r - 1)), min(W_, int(X[n] + r + 2))
        y0, y1 = max(0, int(Y[n] - r - 1)), min(H_, int(Y[n] + r + 2))
        for y in range(y0, y1):
            dy = (y - Y[n]) / r
            for x in range(x0, x1):
                dx = (x - X[n]) / r
                d2 = dx * dx + dy * dy
                a = (1.0 - math.sqrt(d2)) * r + .5
                if a <= 0:
                    continue
                a = min(1.0, a)
                nz = math.sqrt(max(0.0, 1 - d2))
                l = max(0.0, dx * lx[n] + dy * ly[n]) + .12 + .10 * nz
                v = br[n] * l
                for c in range(3):
                    buf[y, x, c] = buf[y, x, c] * (1 - a) + a * v * tint[c]


@nb.njit(cache=True, fastmath=True)
def discs(buf, X, Y, Rr, V, col, soft):
    """additive discs with soft edge (lamps, phone lights, bokeh); V = strength"""
    H_, W_ = buf.shape[:2]
    for n in range(len(X)):
        r, v = Rr[n], V[n]
        if v <= 0 or r <= 0:
            continue
        x0, x1 = max(0, int(X[n] - r - 1)), min(W_, int(X[n] + r + 2))
        y0, y1 = max(0, int(Y[n] - r - 1)), min(H_, int(Y[n] + r + 2))
        for y in range(y0, y1):
            for x in range(x0, x1):
                d = math.sqrt((x - X[n]) ** 2 + (y - Y[n]) ** 2)
                a = (r - d) / (soft * r + .8) + .3
                if a <= 0:
                    continue
                a = min(1.0, a) * (.82 + .30 * min(1.0, d / r))      # bokeh discs are a little brighter at the rim
                for c in range(3):
                    buf[y, x, c] += a * v * col[n, c]


def lines(shape, cam, polys, wd, val, near=.05, dim=None):
    """3D polylines -> 8 bit coverage map; width falls with distance"""
    M = np.zeros(shape, np.uint8)
    k = shape[1] / W
    for p in polys:
        q, d = cam.px(p)
        ok = d > near
        for i in range(len(q) - 1):
            if ok[i] and ok[i + 1]:
                dd = .5 * (d[i] + d[i + 1])
                w = wd * cam.f / dd * k
                v = val * min(1.0, w / .8) if w < .8 else val
                a, b = q[i] * k, q[i + 1] * k
                if max(abs(a).max(), abs(b).max()) > 9000:
                    continue
                cv2.line(M, (int(a[0] * 16), int(a[1] * 16)), (int(b[0] * 16), int(b[1] * 16)), int(min(255, v)), max(1, int(round(w))), cv2.LINE_AA, 4)
    return M
