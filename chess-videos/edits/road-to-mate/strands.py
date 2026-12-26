"""The strands of light on the board: real lines of the position during the walk, a tree of the three gifts at the end.
They lie on the squares, under the pieces.  Drawn into the red plane; render.frame() turns the excess of that plane into green, the hottest part into gold."""
import math

import chess
import cv2
import numpy as np

import plan as P

W, H = P.W, P.H
clamp = lambda u: min(1.0, max(0.0, u))
ease = lambda u: (lambda v: v * v * (3 - 2 * v))(clamp(u))


def mid(s):
    """middle of a square in board px of the world"""
    s = chess.parse_square(s) if isinstance(s, str) else s
    return np.array([P.BX + (chess.square_file(s) + .5) * P.SQ, P.BY + (7 - chess.square_rank(s) + .55) * P.SQ])


def fibres(p, n, amp, seed, pinch=True, step=9.0):
    """n fine threads along the line p (k x 2): each swings a little to its own sides, all meet at the ends"""
    p = np.asarray(p, float)
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    s = np.linspace(0, d[-1], max(8, int(d[-1] / step)))
    q = np.stack([np.interp(s, d, p[:, k]) for k in (0, 1)], 1)
    g = np.gradient(q, axis=0)
    nrm = np.stack([-g[:, 1], g[:, 0]], 1) / np.maximum(1e-6, np.hypot(*g.T))[:, None]
    r = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        f1, f2, a1, a2 = r.uniform(.0035, .007), r.uniform(.009, .017), r.uniform(0, 6.28), r.uniform(0, 6.28)
        env = np.sin(np.pi * np.clip(s / d[-1], 0, 1)) ** .5 if pinch else np.clip(s / 60, 0, 1)
        out.append((q, nrm, amp * env, s, (f1, f2, a1, a2, r.uniform(-1, 1)), r.uniform(.55, 1.0)))
    return out


def curve(*pts, n=60):
    """smooth line through a few points (Catmull-Rom)"""
    p = np.array([2 * np.array(pts[0]) - pts[1], *pts, 2 * np.array(pts[-1]) - pts[-2]], float)
    out = []
    for i in range(1, len(p) - 2):
        for u in np.linspace(0, 1, n, endpoint=False):
            a, b, c, d = p[i - 1:i + 3]
            out.append(.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u ** 3))
    return np.array(out + [p[-2]])


class Strands:
    def __init__(self):
        self.rays = [(fibres(self._bow([mid(s) for s in q.split()], i), 6, 11.0, 10 + i), b) for i, (q, b) in enumerate(P.RAYS + P.LINES)]
        self.guard = fibres([mid("g5"), mid("d8")], 5, 8.0, 79)
        self.file = fibres([mid("d1"), mid("d8")], 7, 8.0, 78)
        self.road = fibres([mid("b3"), mid("b8")], 6, 8.0, 77)
        m, sq = mid, P.SQ
        r = np.random.default_rng(5)
        # the tree: every branch ends on d8.  (line, first pulse, pulses it needs, threads, swing)
        tree = [(curve(m("b5"), m("b5") + (.55 * sq, -.95 * sq), m("d8") + (-.75 * sq, 1.15 * sq), m("d8")), P.TREE[0], 1.0, 7, 9),
                (curve(m("d7"), m("d7") + (.10 * sq, -.5 * sq), m("d8")), P.TREE[1], .7, 6, 7),
                (curve(m("b3"), m("b5") + (-.10 * sq, 0), m("b7"), m("b8"), m("c8") + (0, .06 * sq), m("d8")), P.TREE[2], 1.1, 8, 8),
                (curve(m("d1") + (0, .4 * sq), m("d3") + (.07 * sq, 0), m("d5") + (-.07 * sq, 0), m("d7"), m("d8")), P.TREE[2] + 1, 1.6, 9, 10),
                (curve(m("g5"), m("f6"), m("e7"), m("d8")), P.TREE[2] + 1.4, 1.2, 5, 7)]
        self.tree = [(fibres(p, n, a, 200 + i), b, d, .92) for i, (p, b, d, n, a) in enumerate(tree)]
        # the crown opens from d8 and hangs down over the board, the roots leave the board at the bottom
        o = m("d8") + (0, .1 * sq)
        for i, v in enumerate(np.linspace(-1, 1, 44)):
            v = v + r.uniform(-.03, .03)
            end = o + (v * 4.35 * sq + (.5 * sq * v), sq * (.6 + 4.0 * abs(v) ** 1.3 + r.uniform(-.7, 1.3)))
            top = o + (v * (1.9 + .8 * r.random()) * sq, -sq * (.95 + .35 * r.random() - .30 * abs(v)))
            self._arc(o, top, end, P.TREE[2] + (2.0 if i % 2 else 4.8) + .7 * r.random(), 1.9, .46 + .26 * r.random(), r)
        o = m("d1") + (0, .3 * sq)
        for v in np.linspace(-1, 1, 15):
            v = v + r.uniform(-.05, .05)
            end = o + (v * 3.7 * sq, sq * (1.32 - .42 * abs(v) + r.uniform(-.15, .25)))
            self._arc(o, o + (v * 1.0 * sq, .42 * sq), end, P.TREE[2] + 1.2 + .6 * r.random(), 1.8, .46 + .24 * r.random(), r)

    @staticmethod
    def _bow(p, i):
        """the straight line with a slight bend, so that the net looks grown and not drawn with a ruler"""
        a, z, u = p[0], p[-1], np.linspace(0, 1, 40)[:, None]
        g = np.array([-(z - a)[1], (z - a)[0]]) / np.hypot(*(z - a))
        return a + (z - a) * u + g * (13 * (-1) ** i * np.sin(np.pi * u) + 5 * np.sin(2 * np.pi * u + i))

    def _arc(self, a, c, e, b, d, lum, r):
        u = np.linspace(0, 1, 50)[:, None]
        p = (1 - u) ** 2 * a + 2 * u * (1 - u) * c + u * u * e
        g = np.gradient(p, axis=0)
        g = np.stack([-g[:, 1], g[:, 0]], 1) / np.maximum(1e-6, np.hypot(*g.T))[:, None]
        p = p + g * (9 * np.sin(u * r.uniform(4, 8) + r.uniform(0, 6)) * u)
        self.tree.append((fibres(p, 3, 5.0, int(r.integers(1 << 30)), pinch=False), b, d, -lum))      # negative: thins out towards its end

    # ---- painting -------------------------------------------------------------------------------------------------------------
    def _thread(self, C, M, f, b, upto, lum, wide=2, front=0.0, from_=0.0):
        """one thread from its source to the share upto of its length; front = extra light at the running end"""
        q, nrm, env, s, (f1, f2, a1, a2, c), own = f
        k1 = int(round(clamp(upto) * (len(q) - 1)))
        k0 = int(from_ * (len(q) - 1))
        if k1 - k0 < 1:
            return
        w = env * (.55 * np.sin(s * f1 * 6 + a1 + b * .55) + .35 * np.sin(s * f2 * 6 + a2 - b * .8) + .35 * c)
        p = (q + nrm * w[:, None])[k0:k1 + 1]
        x = p @ M[:2, :2].T + M[:2, 2]
        pts = np.round(x * 16).astype(np.int32)
        v = int(255 * clamp(lum * own))
        cv2.polylines(C, [pts.reshape(-1, 1, 2)], False, v, wide, cv2.LINE_AA, 4)
        if front > 0 and k1 < len(q) - 1:
            n = max(2, int(len(pts) * .25))
            cv2.polylines(C, [pts[-n:].reshape(-1, 1, 2)], False, int(255 * clamp(front)), wide, cv2.LINE_AA, 4)

    def draw(self, R, G, b, M):
        """M: world -> screen.  Returns nothing; adds light to R (green later) and lays the grey, still unlit threads"""
        if b < P.W0:
            return
        z = math.hypot(M[0, 0], M[1, 0])
        grey, C = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
        if b < 0:                                       # her walk
            v = b - P.W0
            show = ease(v / .5)
            for n, (fs, b0) in enumerate(self.rays):
                on = clamp((v - b0) / .95)
                fade = show * (1 - .62 * ease((v - b0 - 1.1) / 1.6))        # each fan flares up and sinks back to a glimmer
                for f in fs[:2]:
                    if on < 1:
                        self._thread(grey, M, f, b, 1, .40 * show, 1, from_=max(0, on * 1.0))
                if on > 0:
                    for f in fs:
                        self._thread(C, M, f, b, 1 - (1 - on) ** 2, .56 * fade, 1, front=.9 * fade)
            for f in self.road:                         # her road: lit up to where she stands
                self._thread(C, M, f, b, walk(v / P.STEPS), .80 * show, 2)
        if 0 <= b < P.TREE[0] + .8:                     # the rook's road and the bishop that guards its end
            show = 1 - ease((b - P.TREE[0]) / .8)
            for f in self.file:
                self._thread(C, M, f, b, walk((b - P.STEP1 + 1) / P.STEPS_R, P.STEPS_R), .8 * show, 2)
            for f in self.guard:
                self._thread(C, M, f, b, b - P.STEP1 - P.STEPS_R + 1, .6 * show, 1, front=.9 * show)
        if b >= P.TREE[0]:
            pulse = 1 + sum(k * math.exp(-(b - q) / .6) for q, k in ((P.LAST, .25), (P.NAME_AT, .25), (P.NOTE, .35)) if b >= q)
            pulse *= 1 + .05 * math.sin(b * 1.9)        # it breathes
            for fs, b0, d, lum in self.tree:
                u = (b - b0) / d
                if u > 0:
                    taper, lum = lum < 0, abs(lum)
                    if taper:
                        e = 1 - (1 - clamp(u)) ** 2.2
                        for f in fs:
                            for k in range(8):
                                self._thread(C, M, f, b, min(e, (k + 1) / 8), lum * pulse * (1 - (k / 8) ** 1.6 * .92), 1, from_=k / 8)
                        continue
                    for f in fs:
                        self._thread(C, M, f, b, 1 - (1 - clamp(u)) ** 2.2, lum * pulse, 2 if lum > .9 else 1, front=min(1, lum * 1.3))
        if grey.any():
            a = cv2.GaussianBlur(grey, (0, 0), .9).astype(np.float32) * (.75 / 255)
            R += a * (.42 - R)
            G += a * (.42 - G)
        if C.any():
            c = C.astype(np.float32) / 255
            s = cv2.resize(c, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
            near, far = cv2.GaussianBlur(s, (0, 0), 1.6 * z), cv2.GaussianBlur(s, (0, 0), 7.5 * z)
            glow = cv2.resize(near * .50 + far * 1.15, (W, H), interpolation=cv2.INTER_LINEAR)
            R += c * 1.25 + glow


def walk(u, n=P.STEPS):
    """share of a road of n squares at time share u: one square a pulse, a little slower on each square"""
    s = clamp(u) * n
    k = min(n - 1, int(s))
    v = s - k
    return (k + .55 * v + .45 * v * v * (3 - 2 * v)) / n
