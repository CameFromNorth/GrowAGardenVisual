"""The game on the flat board (beats 11-36).   flat.py <out dir> <beat,beat,..>  -> stills"""
import math
import sys
from pathlib import Path

import chess
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board as BD                                      # noqa: E402
import film as FM                                       # noqa: E402
import grade as GR                                      # noqa: E402
import plan as P                                        # noqa: E402
from board import clamp, ease, io                       # noqa: E402
from draw import H, W                                   # noqa: E402


class Flat:
    def __init__(s):
        s.b, s.f = BD.Board(), FM.Film()
        s.R, s.G = (np.zeros((H, W), np.float32) for _ in range(2))
        s.yy, s.xx = np.mgrid[:H, :W].astype(np.float32)
        r = np.random.default_rng(3)
        s.wob = r.normal(0, 1, (8, 5, 3))

    # ---- camera: quiet moves between framings, a small push on every landing
    def cam(s, b):
        t = P.t_of(b)
        fx = fy = z = 0
        for i, (b0, b1, c, q) in enumerate(P.VIEWS):    # weights that add up to 1
            u = 1 if i == 0 else io((b - b0 + .3) / .75, 2.2)
            v = 0 if i == len(P.VIEWS) - 1 else io((b - b1 + .3) / .75, 2.2)
            k = u - v
            q = q * (1 + .012 * (b - b0) * (b0 - .5 <= b <= b1 + .5))
            fx, fy, z = fx + k * c[0], fy + k * c[1], z + k * q
        x, y = BD.X0 + fx * BD.SQ, BD.Y0 + fy * BD.SQ
        jx = jy = rot = 0.0
        for i, m in enumerate(s.b.moves):
            d = t - s.b.t[i]
            if 0 <= d < .8:
                a = 2.2 if m["ply"] in P.GIVEN else 1.5 if m["cap"] is not None or m["ply"] in P.BRILLIANT else .8
                z += .014 * a * math.exp(-d / .14)
                jx += 3 * a * math.exp(-d / .09) * math.sin(d * 71 + i)
                jy += 6 * a * math.exp(-d / .09) * math.cos(d * 58)
                rot += (-1) ** i * .0028 * a * math.exp(-d / .16)
        top = BD.Y0 - 0                                 # the upper edge of the board keeps its height: words live above it
        py = 648 + (y - top) * z
        return BD.Cam(x, y, z, rot + .003 * math.sin(b * .5), 540 + jx, py + jy, x)

    def queen(s, b):
        pos, k, u = s.b.state(P.t_of(b))
        q = next((a for a, p in pos.items() if p == "Q"), None)
        if q is None:
            return None
        x, y = BD.sq_xy(q)
        if k is not None and s.b.moves[k]["a"] == q:
            x, y, _ = s.b.where(s.b.moves[k], u)
        return x, y - .06 * BD.SQ

    def threads(s, R, G, cam, b, what=None, to=None):
        q = to or s.queen(b)
        core, halo = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        for n, (sq, b0) in enumerate(what or P.THREADS):
            if b < b0 or q is None:
                continue
            u = ease(clamp((b - b0) / 1.2))
            ax, ay = BD.sq_xy(chess.parse_square(sq))
            ay -= .06 * BD.SQ
            v = np.linspace(0, u, 120)
            dx, dy = q[0] - ax, q[1] - ay
            L = math.hypot(dx, dy)
            nx, ny = -dy / L, dx / L
            for j in range(5):
                w = s.wob[n, j]
                env = np.sin(np.pi * v) ** .7
                off = (.10 * w[0] * np.sin(v * (5 + w[1]) + b * .7 + j * 1.3) + .035 * np.sin(v * 17 + w[2] * 9 - b * 1.3)) * env * BD.SQ
                X, Y = ax + dx * v + nx * off, ay + dy * v + ny * off
                pts = np.stack([cam.pt(a, c) for a, c in zip(X, Y)])
                cv2.polylines(core, [np.round(pts * 16).astype(np.int32)], False, .95 if j < 2 else .38, 3 if j < 1 else 2, cv2.LINE_AA, 4)
            hx, hy = cam.pt(*((ax + dx * u), (ay + dy * u)))
            if u < 1:
                cv2.circle(core, (int(hx), int(hy)), 6, 2.2, -1, cv2.LINE_AA)
        if core.any():
            q_ = cv2.resize(core, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
            halo = cv2.resize(cv2.GaussianBlur(q_, (0, 0), 3.2) * 1.0 + cv2.GaussianBlur(q_, (0, 0), 11) * 1.3, (W, H))
            R += core * 1.35 + halo * .75
            G += core * .10

    def frame(s, b, i=None):
        cam, R, G = s.cam(b), s.R, s.G
        s.b.draw(R, G, P.t_of(b), cam, white=.36, grey=.050, dark=True, under=lambda r, g, c: s.threads(r, g, c, b))
        # one lamp over the board, it follows the play
        x, y = 540.0, BD.Y0 + 488
        for k, m in enumerate(s.b.moves):
            u = ease(clamp((P.t_of(b) - s.b.t[k] + .25) / .5))
            q = BD.sq_xy(m["b"])
            x, y = x + (q[0] - x) * u * .5, y + (q[1] - y) * u * .5
        px, py = cam.pt(x, y)
        d = np.hypot(s.xx - px, (s.yy - py) * .92) / (BD.SQ * cam.z)
        warm = np.exp(-(d / 3.9) ** 2)
        g = .34 + 1.06 * warm
        R *= g
        G *= g
        m = 1 - .85 * GR.behind(b) * (1 - np.clip((s.yy - 520) / 110, 0, 1))
        R *= m
        G *= m
        r, g = R, G
        e = np.maximum(r - g, 0)
        hot = np.minimum(np.maximum(e - .70, 0), 1.2)
        ex = 1.25 * (1 + .05 * math.exp(-(b % 1) / .2))
        i = int(P.f_of(b)) if i is None else i
        o = s.f.develop(g * (1 + .03 * warm) + .15 * e + 1.10 * hot, g + .70 * np.minimum(e, 1.0) + .50 * hot, g * (1 - .08 * warm) + .27 * e, i, ex=ex, amp=1.8, dirt=False).copy()
        for m in s.b.moves:
            if m["ply"] in P.BRILLIANT:
                s.mark(o, cam, m["b"], b - m["land"])
        return o

    def final(s, b, i=None):
        """the true final position, for the end: the same place on the screen as the 3D board seen from straight above; what was given runs to e7"""
        z = .92
        cam = BD.Cam(540, BD.Y0 + 488, z, 0, 540, 1169, 540)
        R, G = s.R, s.G

        def under(R, G, cam):
            s.threads(R, G, cam, b, [(q, 52.9 + .28 * k) for k, q in enumerate(("b5", "g1", "a1", "f6"))], BD.sq_xy(chess.E7))
        s.b.draw(R, G, P.t_of(60), cam, white=.36, grey=.050, dark=True, under=under)
        px, py = cam.pt(*BD.sq_xy(chess.E6))
        d = np.hypot(s.xx - px, (s.yy - py) * .92) / (BD.SQ * cam.z)
        g = .62 + .75 * np.exp(-(d / 4.2) ** 2)
        R *= g
        G *= g
        i = int(P.f_of(b)) if i is None else i
        e = np.maximum(R - G, 0)
        hot = np.minimum(np.maximum(e - .70, 0), 1.2)
        return s.f.develop(G + .15 * e + 1.10 * hot, G + .70 * np.minimum(e, 1.0) + .50 * hot, G * .97 + .27 * e, i, ex=1.25, amp=1.8, dirt=False, weave=0).copy()

    def mark(s, o, cam, sq, d):
        """our own sign for a brilliant move: a small teal disc with two strokes"""
        if not 0 <= d < 2.0:
            return
        k = (1 + .45 * math.exp(-d / .10) * math.cos(d * 9)) * ease(clamp((2.0 - d) / .2))
        x, y = BD.sq_xy(sq)
        x, y = cam.pt(x + .385 * BD.SQ, y - .70 * BD.SQ)
        r = .17 * BD.SQ * cam.z * k
        S, n = 4, int(r * 1.7 + 6)
        x0, y0 = int(x) - n, int(y) - n
        if r < 3 or x0 < 0 or y0 < 0 or x0 + 2 * n > W or y0 + 2 * n > H:
            return
        c = ((x - x0) * S, (y - y0) * S)
        disc, bang, sh = (np.zeros((2 * n * S, 2 * n * S), np.float32) for _ in range(3))
        cv2.circle(sh, (int(c[0]), int(c[1] + r * S * .12)), int(r * S * 1.04), 1, -1, cv2.LINE_AA)
        cv2.circle(disc, (int(c[0]), int(c[1])), int(r * S), 1, -1, cv2.LINE_AA)
        for q in (-.25, .25):
            X = c[0] + q * r * S
            cv2.fillPoly(bang, [np.int32([[X - .15 * r * S, c[1] - .56 * r * S], [X + .15 * r * S, c[1] - .56 * r * S], [X + .085 * r * S, c[1] + .16 * r * S], [X - .085 * r * S, c[1] + .16 * r * S]])], 1, cv2.LINE_AA)
            cv2.circle(bang, (int(X), int(c[1] + .43 * r * S)), int(.135 * r * S), 1, -1, cv2.LINE_AA)
        down = lambda a: cv2.resize(a, (2 * n, 2 * n), interpolation=cv2.INTER_AREA)[..., None]
        sh, disc, bang = down(cv2.GaussianBlur(sh, (0, 0), 9)), down(disc), down(bang)
        yy = (np.arange(2 * n)[:, None, None] - (y - y0)) / r
        col = np.array([22, 160, 142]) * (1.06 - .16 * yy)
        a = o[y0:y0 + 2 * n, x0:x0 + 2 * n].astype(np.float32)
        a = a * (1 - .6 * sh)
        a = a * (1 - disc) + col * disc
        a = a * (1 - bang) + np.array([250, 252, 248]) * bang
        o[y0:y0 + 2 * n, x0:x0 + 2 * n] = np.clip(a, 0, 255)


if __name__ == "__main__":
    s = Flat()
    for q in sys.argv[2].split(","):
        cv2.imwrite(str(Path(sys.argv[1]) / f"flat_{float(q):05.2f}.png"), np.clip(GR.write(s.frame(float(q)), float(q)), 0, 255).astype(np.uint8)[..., ::-1])
