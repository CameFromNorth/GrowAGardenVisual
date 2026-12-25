"""The chessboard of the film: two-dimensional, straight from above, always. Icy light and dark blue squares, photographed pieces from the front, the black king with his small
beating heart, whose red light runs over the squares on the beat; his pulse line above the board. The 3D pictures are only inserts (comp.py)."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2                                              # noqa: E402
import numpy as np                                      # noqa: E402

import plan as P                                        # noqa: E402

SQ, X0, Y0 = 129, 24, 578                               # board at zoom 1 in a picture 1080 wide
LINE_Y = 524                                            # the pulse line
FOOT, SIZE = .90, .97                                   # where a piece stands in its square, size of the set
SS = 2                                                  # the squares are drawn twice as large
ICE_SQ, BLUE_SQ = np.array([176, 208, 232], np.float32) / 255, np.array([38, 72, 122], np.float32) / 255
RED = np.array([1.0, .10, .09], np.float32)
clamp = lambda x: min(1.0, max(0.0, x))
sm = lambda x: x * x * (3 - 2 * x)
st = lambda x, a, b: sm(clamp((x - a) / (b - a)))

# framing: beat, zoom, file in the middle (0 = a ... 7 = h). The whole board with even margins; pushes are short accents on the captures and on the queen's step.
KEYS = [(1.4, 1.00, 3.5), (15.55, 1.00, 3.5), (15.95, 1.06, 3.7), (16.5, 1.05, 3.7), (16.95, 1.09, 3.7), (17.45, 1.08, 3.7), (17.8, 1.00, 3.5), (21.6, 1.00, 3.5), (22.0, 1.07, 3.7), (22.5, 1.06, 3.7),
        (23.0, 1.00, 3.5), (23.65, 1.00, 3.5), (24.0, 1.12, 4.2)]
AGAIN = 35                                              # after his last picture the mating move is played once more on the flat board: Bc1xg5 on this beat
FLIGHT = (("d8", "f6"), ("e6", "f7"))                   # covered by Bg5, covered by Bc4


def cell(s):
    return ord(s[0]) - 97, 8 - int(s[1])


def key(b):
    if b <= KEYS[0][0]:
        return KEYS[0][1:]
    for p, q in zip(KEYS, KEYS[1:]):
        if b <= q[0]:
            u = sm((b - p[0]) / (q[0] - p[0]))
            return p[1] + (q[1] - p[1]) * u, p[2] + (q[2] - p[2]) * u
    return KEYS[-1][1:]


class Flat:
    def __init__(s, heart, tile):
        """heart(beat) -> (light, beat 0..1); tile = soft noise for the ground"""
        s.heart, s.tile = heart, tile
        s.game, _ = P.game()
        s.land = [P.frame_of(m["land"]) for m in s.game]
        z = np.load(P.BUILD / "flat/pieces.npz")
        s.sp = {}
        for c in "wb":
            for k in "pnbrqk":
                s.sp[c + k] = s.dress(z[c + k], z[c + k + "_m"], c)
        h = np.load(P.BUILD / "flat/heart.npz")
        e, k, a = (h[n].astype(np.float32) for n in ("heart", "key", "al"))
        s.hs = [np.dstack([cv2.resize(q, (150, 150), interpolation=cv2.INTER_AREA) for q in (e * 1.1 + k * .5, k * .55)]), cv2.resize(a, (150, 150), interpolation=cv2.INTER_AREA)]
        s.tex = s.squares()
        s.lv = {}

    # ---------------------------------------------------------------------------------------- material
    @staticmethod
    def dress(im, m, c):
        """cool bright white; dark black with a light edge. -> premultiplied float RGBA, foot x, foot y, pixels a square"""
        im = im.astype(np.float32) / 255
        pad = 24
        im = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
        rgb, a = im[..., :3], im[..., 3]
        l = rgb.mean(-1)
        if c == "w":
            l = np.clip((l - .10) / .80, 0, 1) ** .72
            rgb = (.30 + .70 * l)[..., None] * np.array([.93, .985, 1.03], np.float32)
            edge, wide = np.array([.05, .10, .19], np.float32), 4.0
        else:
            l = np.clip(l * 1.15, 0, 1) ** .95
            rgb = l[..., None] * np.array([.86, .94, 1.06], np.float32) + np.array([.035, .045, .070], np.float32)
            edge, wide = np.array([.80, .92, 1.0], np.float32), 5.5
        d = cv2.distanceTransform((a < .5).astype(np.uint8), cv2.DIST_L2, 5)
        o = np.maximum(a, np.clip(wide - d + .5, 0, 1))                                  # a line of light (or of night) all round
        out = rgb * a[..., None] + edge * (o - a)[..., None]
        return np.dstack([np.clip(out, 0, 1), o]).astype(np.float32), m[0] + pad, m[1] + pad, m[2]

    def squares(s):
        n = SQ * SS
        q = np.zeros((8 * n, 8 * n, 3), np.float32)
        T = cv2.resize(np.tile(s.tile, (3, 3)), (8 * n, 8 * n), interpolation=cv2.INTER_CUBIC) - .5
        g = np.linspace(-1, 1, n, dtype=np.float32)
        x, y = np.meshgrid(g, g)
        r = np.maximum(abs(x), abs(y))
        for i in range(8):
            for j in range(8):
                c = ICE_SQ if (i + j) % 2 == 0 else BLUE_SQ
                k = 1.03 - .07 * r ** 3 - .035 * y + .10 * np.clip((r - .972) / .02, 0, 1) * (1 if (i + j) % 2 == 0 else 2.2)      # polished: a thin bright edge
                q[j * n:j * n + n, i * n:i * n + n] = c * k[..., None]
        q *= (1 + .045 * T)[..., None]
        yy, xx = np.mgrid[0:1:8j * n, 0:1:8j * n].astype(np.float32)
        return q * (1.05 - .10 * yy - .03 * xx)[..., None]

    # ---------------------------------------------------------------------------------------- time
    def state(s, f):
        g = 11
        if f >= s.land[21]:                              # the end: the position after 11...hxg5, then the mate
            a = P.frame_of(AGAIN)
            return (23, None, 0) if f >= a else (22, 22 if f > a - g else None, (f - a + g) / g)
        n = sum(f >= q for q in s.land[:21])
        mv = n if n < 21 and f > s.land[n] - g else None
        return n, mv, (f - s.land[mv] + g) / g if mv is not None else 0

    def king(s, f):
        n, mv, u = s.state(f)
        pos = s.game[n - 1]["after"] if n else s.game[0]["before"]
        x, y = cell(next(q for q, p in pos.items() if p == "k"))
        if mv is not None and s.game[mv]["piece"] == "k":
            x1, y1 = cell(s.game[mv]["b"])
            e = sm(u)
            return x + (x1 - x) * e, y + (y1 - y) * e
        return x, y

    # ---------------------------------------------------------------------------------------- drawing
    def cam(s, b, t0=None):
        z, fx = key(b) if b < 26 else (1.0 + .05 * math.exp(-max(0, b - AGAIN) / .30) * (b >= AGAIN), 4.4)
        if t0 is not None and b < t0 + 1.2:
            z *= 1 + .06 * max(0, 1 - (b - t0) / .9) ** 2.6                          # comes out of the insert
        if b < 26:
            z *= 1 + (.006 + .005 * st(b, 12, 18)) * math.exp(-((b - .02) % 1) / .22)       # a small push on every beat
        x = 540 - (fx + .5) * SQ * z
        w = 8 * SQ * z
        x = (1080 - w) / 2 + (3.5 - fx) * SQ * (z - 1) * 2 if w > 1080 - 2 * X0 else (1080 - w) / 2
        return z, x, Y0

    def put(s, im, c, x, y, unit, squash=0.0, alpha=1.0):
        """piece with its foot at (x, y)"""
        S, fx, fy, u = s.sp[c]
        k = unit * SIZE / u
        lv = round(math.log2(k) * 8)
        key_ = (c, lv)
        if key_ not in s.lv:
            q = 2 ** (lv / 8) * 1.09
            q = min(1.0, q)
            s.lv[key_] = cv2.resize(S, None, fx=q, fy=q, interpolation=cv2.INTER_AREA), q
        L, q = s.lv[key_]
        kx, ky = k / q * (1 + squash * .5), k / q * (1 - squash)
        h, w = L.shape[:2]
        x0, y0 = int(math.floor(x - fx * q * kx)) - 1, int(math.floor(y - fy * q * ky)) - 1
        x1, y1 = int(math.ceil(x0 + w * kx)) + 3, int(math.ceil(y0 + h * ky)) + 3
        M = np.float32([[kx, 0, x - fx * q * kx - x0], [0, ky, y - fy * q * ky - y0]])
        A = cv2.warpAffine(L, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
        s.over(im, A * alpha, x0, y0)

    @staticmethod
    def over(im, A, x0, y0):
        H, W = im.shape[:2]
        a0, b0, a1, b1 = max(0, x0), max(0, y0), min(W, x0 + A.shape[1]), min(H, y0 + A.shape[0])
        if a1 <= a0 or b1 <= b0:
            return
        q = A[b0 - y0:b1 - y0, a0 - x0:a1 - x0]
        d = im[b0:b1, a0:a1]
        d[:] = d * (1 - q[..., 3:]) + q[..., :3]

    @staticmethod
    def shade(im, x, y, unit, lift=0.0):
        """contact shadow"""
        rx, ry = unit * (.36 + .10 * lift), unit * (.125 + .04 * lift)
        x0, x1, y0, y1 = int(x - 2 * rx), int(x + 2 * rx), int(y - 2.6 * ry), int(y + 2.6 * ry)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(im.shape[1], x1), min(im.shape[0], y1)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d = ((xx - x) / rx) ** 2 + ((yy - y) / ry) ** 2
        im[y0:y1, x0:x1] *= (1 - (.62 - .30 * min(1, lift)) * np.exp(-d * 1.1))[..., None]

    def heart_on(s, im, x, y, unit, v, pu, dead):
        """the small heart in his head"""
        n = unit * .40 * (1 + .16 * pu)
        k = n / 150
        E, a = s.hs
        cx, cy = x, y - unit * .665
        x0, y0 = int(cx - n / 2) - 1, int(cy - n / 2) - 1
        m = int(n) + 3
        M = np.float32([[k, 0, cx - n / 2 - x0], [0, k, cy - n / 2 - y0]])
        e, a = cv2.warpAffine(E, M, (m, m), flags=cv2.INTER_AREA), cv2.warpAffine(a, M, (m, m), flags=cv2.INTER_AREA)
        lit = e[..., :3] * (.55 + .55 * v) + .02
        c = np.clip(lit / (1 + .25 * lit.max(-1, keepdims=True)), 0, 1) ** (1 / 2.2)
        cold = np.clip(e[..., 3:] * 1.6, 0, 1) ** (1 / 2.2) * np.array([1, .35, .35], np.float32) * .75
        c = c * (1 - dead) + cold * dead
        if dead < 1:                                     # glow round it, a little light on his body
            R = int(unit * .62)
            X, Y = int(cx), int(cy)
            a0, b0, a1, b1 = max(0, X - R), max(0, Y - R), min(im.shape[1], X + R), min(im.shape[0], Y + R)
            yy, xx = np.mgrid[b0:b1, a0:a1].astype(np.float32)
            g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (unit * .27) ** 2) * (.22 + .42 * min(1.6, v)) * (1 - dead)
            im[b0:b1, a0:a1] = 1 - (1 - np.clip(im[b0:b1, a0:a1], 0, 1)) * (1 - np.clip(g, 0, 1)[..., None] * RED)
        s.over(im, np.dstack([c * a[..., None], a]).astype(np.float32), x0, y0)

    def shards(s, im, c, x, y, unit, u, side):
        """a taken piece breaks into a few splinters"""
        S, fx, fy, k = s.sp[c]
        k = unit * SIZE / k
        r = np.random.default_rng(ord(c[1]))
        h, w = S.shape[:2]
        n = 15
        P_ = np.c_[r.uniform(.2 * w, .8 * w, n), r.uniform(.12 * h, .95 * h, n)]
        g = cv2.resize(S, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        yy, xx = np.mgrid[:g.shape[0], :g.shape[1]].astype(np.float32) * 2
        who = np.argmin([(xx - a) ** 2 + (yy - b) ** 2 for a, b in P_], 0)
        e = 1 - (1 - u) ** 2.2
        for i in range(n):
            A = g * (who == i)[..., None]
            dx, dy = (P_[i, 0] - fx) * k, (P_[i, 1] - fy) * k
            vx, vy = dx * .9 + side * unit * r.uniform(.15, .6), (dy + unit * .35) * .7 - unit * r.uniform(.0, .35)
            X, Y = x + dx + vx * e, y + dy + vy * e + unit * .55 * u * u
            M = cv2.getRotationMatrix2D((float(P_[i, 0] / 2), float(P_[i, 1] / 2)), float(r.uniform(-70, 70) * e), 2 * k)
            M[:, 2] += [X - P_[i, 0] / 2, Y - P_[i, 1] / 2]
            R = int(unit * .8)
            x0, y0 = int(X) - R, int(Y) - R
            M[:, 2] -= [x0, y0]
            s.over(im, cv2.warpAffine(A, np.float32(M), (2 * R, 2 * R), flags=cv2.INTER_LINEAR) * (1 - u) ** .8, x0, y0)

    def pulse_line(s, im, b, big=0.0):
        """his pulse: one stroke for every move, drawn on, flat at the end"""
        import comp as C
        p = C.trace(b)
        x = 60 + 960 * (p[:, 0] + 3.92) / 7.84
        y = LINE_Y - (p[:, 1] - 4.58) / .40 * (46 + 6 * big)
        h, w = 170, 1080
        y0 = LINE_Y - 120
        a = np.zeros((h * 2, w * 2), np.uint8)
        cv2.polylines(a, [np.int32(np.c_[x * 2, (y - y0) * 2] * 16)], False, 255, 6, cv2.LINE_AA, 4)
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        X = np.arange(w, dtype=np.float32)
        a *= .55 + .45 * np.clip((X - 60) / max(60, x[-1] - 60), 0, 1)
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        d2 = (xx - x[-1]) ** 2 + (yy + y0 - y[-1]) ** 2
        g = .45 * cv2.GaussianBlur(a, (0, 0), 5) + .6 * cv2.GaussianBlur(a, (0, 0), 16) + .9 * np.exp(-d2 / 49) + .30 * np.exp(-d2 / 480)
        d = im[y0:y0 + h]
        d[:] = 1 - (1 - np.clip(d, 0, 1)) * (1 - np.clip(g, 0, 1)[..., None] * RED)
        d[:] = d * (1 - a[..., None]) + a[..., None] * np.array([1, .36, .33], np.float32)

    def ground(s, t, red):
        """deep blue behind the board, slow cold mist"""
        n = s.tile.shape[0]
        yy, xx = np.mgrid[0:240, 0:135].astype(np.float32)
        m = .6 * cv2.remap(s.tile, (xx * 1.7 + 11 * t) % n, (yy * 1.7 + 3 * t) % n, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) + \
            .4 * cv2.remap(s.tile, (xx * 3.6 - 8 * t + 90) % n, (yy * 3.6 + 5 * t) % n, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        m = np.clip((m - .25) * 1.5, 0, 1)
        c = np.array([.020, .036, .070], np.float32) + m[..., None] * np.array([.050, .085, .140], np.float32)
        c *= (1.15 - .5 * np.clip(abs(yy - 95) / 145, 0, 1))[..., None]
        return cv2.resize(c.astype(np.float32), (1080, 1920), interpolation=cv2.INTER_CUBIC)

    def frame(s, f, t0=None):
        """sRGB float picture 1080 x 1920 without words"""
        b = P.b_of(f / P.FPS)
        end = b > 30
        v, pu = s.heart(b)
        n, mv, u = s.state(f)
        z, bx, by = s.cam(b, t0)
        im = s.ground(b * P.BEAT, 0)
        q = SQ * z
        W = 8 * q
        # shadow and frame of the board
        x0, x1 = bx, bx + W
        M = np.float32([[z / SS, 0, bx], [0, z / SS, by]])
        T = cv2.warpAffine(s.tex, M, (1080, 1920), flags=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        yy, xx = np.mgrid[0:1920, 0:1080].astype(np.float32)
        inside = np.minimum(np.minimum(xx + .5 - x0, x1 - xx - .5), np.minimum(yy + .5 - by, by + W - yy - .5))
        fr = np.clip(8 + inside, 0, 1)
        im = im * (1 - .55 * np.exp(-np.maximum(-inside - 8, 0) / 22) * (inside < 0))[..., None]
        im = im * (1 - fr[..., None]) + fr[..., None] * np.array([.055, .095, .160], np.float32)
        im += (np.exp(-((inside + 7.5) / 1.2) ** 2) * .30)[..., None] * np.array([.6, .85, 1], np.float32)
        k = np.clip(inside + .5, 0, 1)[..., None]
        im = im * (1 - k) + T * k
        fx, fy = (xx - bx) / q, (yy - by) / q            # board coordinates

        def light(sq, c, a, soft=.62):
            i, j = cell(sq)
            X, Y = int(bx + i * q), int(by + j * q)
            a0, b0, a1, b1 = max(0, X), max(0, Y), min(1080, int(X + q + 1)), min(1920, int(Y + q + 1))
            if a1 <= a0 or b1 <= b0 or a <= 0:
                return
            uu, vv = fx[b0:b1, a0:a1] - i, fy[b0:b1, a0:a1] - j
            m = ((uu >= 0) & (uu < 1) & (vv >= 0) & (vv < 1)).astype(np.float32)
            r = 1 - (1 - np.abs(2 * uu - 1) ** 4) * (1 - np.abs(2 * vv - 1) ** 4)
            w = (m * a * (soft + (1 - soft) * r))[..., None]
            im[b0:b1, a0:a1] = im[b0:b1, a0:a1] * (1 - w) + np.float32(c) * w
        # the light of his heart runs over the squares
        kx, ky = s.king(f)
        if end:
            kx, ky = cell("e7")
        d = np.hypot(fx - kx - .5, fy - ky - .5)
        out = st(b, P.FLEE - .2, P.FLEE + 1)
        import comp as C
        w = np.zeros_like(d)
        for h in C.HB:
            if -.05 < b - h < 1.5 and not end:
                e = b - h - d / 16
                w = np.maximum(w, np.where(e > 0, np.exp(-np.maximum(e, 0) / .22), 0) * np.clip(e / .05, 0, 1))
        a = (.10 + (.30 + .10 * st(b, 6, 15) + .20 * out) * w) * np.exp(-d / (1.7 + .9 * out)) * (0 if end else 1) * k[..., 0]
        im = im * (1 - a[..., None] * np.array([.05, .72, .66], np.float32)) + a[..., None] * np.array([.42, 0, .02], np.float32)
        # squares of the last move
        TO = (.40, .86, 1.0)
        if not end:
            if n:
                m, e = s.game[n - 1], f - s.land[n - 1]
                o = 1 - (u if mv is not None else 0)
                light(m["a"], (.34, .70, .96), .55 * o)
                light(m["b"], TO, (.72 + .28 * math.exp(-e / 5)) * o)
            if mv is not None:
                light(s.game[mv]["a"], (.34, .70, .96), .55 * min(1, 2 * u))
        else:                                            # the end: the mate, his square, the squares he cannot go to
            im *= 1 - k * np.array([.50, .37, .22], np.float32) * st(b, AGAIN + .2, AGAIN + .8)                     # with his light the board goes darker, it stays blue
            if b < AGAIN + .6:
                o = 1 - st(b, AGAIN + .25, AGAIN + .6)
                light("c1", (.34, .70, .96), .55 * o * (1 if n == 23 else min(1, 2 * u)))
                light("g5", TO, .80 * o * (n == 23))
            light("e7", (.86, .06, .07), .90 * st(b, AGAIN + .1, AGAIN + .5))
            for h, qs in zip((35.75, 36.25), FLIGHT):
                on = st(b, h, h + .16)
                for q_ in qs:
                    light(q_, (.86, .98, 1.0), on, .90)
        # pieces, from the back to the front
        pos = s.game[n - 1]["after"] if n else s.game[0]["before"]
        items = []
        for sq, p in pos.items():
            i, j = cell(sq)
            x, y, l = i, j, 0.0
            if mv is not None:
                m = s.game[mv]
                for a_, b_ in m["slides"]:
                    if sq == a_:
                        i1, j1 = cell(b_)
                        e = sm(u) if a_ == m["a"] else sm(clamp(u * 1.3 - .3))
                        x, y = i + (i1 - i) * e, j + (j1 - j) * e
                        l = 4 * e * (1 - e) * (.45 if p in "nN" else .12)
            items.append((y, x, l, p, sq))
        items.sort(key=lambda t: (t[2] > 0, t[0]))
        since = 99 if not n or (end and n < 23) else f - (P.frame_of(AGAIN) if end else s.land[n - 1])
        for y, x, l, p, sq in items:
            X, Y = bx + (x + .5) * q, by + (y + FOOT) * q
            s.shade(im, X, Y - .02 * q, q, l)
        if n and s.game[n - 1]["cap"] and 0 <= since < 13:
            m = s.game[n - 1]
            i, j = cell(m["b"])
            v_ = m["before"][m["b"]]
            s.shards(im, ("w" if v_.isupper() else "b") + v_.lower(), bx + (i + .5) * q, by + (j + FOOT) * q, q, (since + 1) / 14, 1 if cell(m["b"])[0] >= cell(m["a"])[0] else -1)
        for y, x, l, p, sq in items:
            X, Y = bx + (x + .5) * q, by + (y + FOOT - l) * q
            c = ("w" if p.isupper() else "b") + p.lower()
            sq_ = .07 * math.exp(-since / 2.2) * math.cos(since * .8) if n and sq == s.game[n - 1]["b"] and mv is None else 0
            if l > 0 and u < 1:                          # motion blur
                i, j = cell(sq)
                m = next(t for t in s.game[mv]["slides"] if t[0] == sq)
                i1, j1 = cell(m[1])
                step = math.hypot(i1 - i, j1 - j) * q / 11 * 1.5 * (4 * u * (1 - u)) * .5
                L = im.copy()
                N = max(1, min(7, int(step / 5)))
                acc = 0
                for t in range(N):
                    o = (t / max(1, N - 1) - .5) if N > 1 else 0
                    r = math.hypot(i1 - i, j1 - j)
                    J = L.copy()
                    s.put(J, c, X + o * step * (i1 - i) / r, Y + o * step * (j1 - j) / r, q * (1 + .05 * l))
                    acc = acc + J
                im[:] = acc / N
            else:
                s.put(im, c, X, Y, q, sq_)
            if p == "k":
                s.heart_on(im, X, Y, q, .45 if end else v, 0 if end else pu, st(b, AGAIN + .05, AGAIN + .7) if end else 0.0)
        # at the end the line waits before the mate, strikes once more with it, and runs out flat
        s.pulse_line(im, b if not end else 29.85 if b < AGAIN - .15 else min(P.END, 30 + (b - AGAIN) + max(0, b - AGAIN - .4) * 2.6), 0)
        return im
