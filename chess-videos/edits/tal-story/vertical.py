"""The picture of the Shorts: 1080 x 1920, the same board, pieces, type and timing as the film (render.py), laid out for a phone.

Above: game and move, small; under them the big line.  Below: the flat board over the whole width.  The wall with the words stands in front of the board,
as in the film, only that its edge lies level (L.EDGE is a height here).  No word above y 200, below y 1540 or right of x 950.
"""
import math

import cv2
import numpy as np

import board as BD
import draw as DR
import layout as L
import render as R0
import tl as TL
from board import clamp, ease, out3
from draw import H, K, W, jit, text, width
from render import NAME, PAPER, RED_LIGHT, inkof, poster

TOP = 312                                               # the big line: from here ..
LOW = 596                                               # .. to here


@jit
def _join_v(R, G, WR, WG, edge, soft, shade):
    """the wall with the words stands in front of the board, above `edge`, and throws a shadow on it"""
    h, w = R.shape
    for y in range(h):
        d = y + .5 - edge
        if d <= -.5:
            for x in range(w):
                R[y, x], G[y, x] = WR[y, x], WG[y, x]
        elif d < 90 * soft and shade > 0:
            k = min(1.0, d + .5)
            s = 1 - shade * .55 * math.exp(-(max(0.0, d) / (26.0 * soft)) ** 1.2)
            for x in range(w):
                R[y, x] = R[y, x] * s * k + WR[y, x] * (1 - k)
                G[y, x] = G[y, x] * s * k + WG[y, x] * (1 - k)


@jit
def _wall_v(R, G, T, dx, z, lum):
    """the wall of board.py, its light spread over the tall picture"""
    h, w = R.shape
    th, tw = T.shape
    for y in range(h):
        for x in range(w):
            wx, wy = (x + .5) / z + dx, (y + .5) / z
            v = lum * T[int(wy * .5 + 4096) % th, int(wx * .5 + 4096) % tw] * (1.06 - .15 * (wx / 1080.0 - .22) ** 2 - .24 * (wy / 1920.0 - .30) ** 2)
            R[y, x] = v
            G[y, x] = v


class Show(R0.Show):
    CX, CY = L.W0 / 2, L.BY + 4 * L.SQ                  # the camera brings things to the middle of the board, not of the picture
    BXM, BYM = L.BX + 4 * L.SQ, L.BY + 4 * L.SQ
    BOX = (L.COL[0], TOP, L.COL[1], LOW)
    # 3D pictures: size, and where the point (x, 0) of the 16:9 picture goes: the piece in the middle, dark wall above it for the words
    CROP = dict(queen=(1.30, 1335, 520), set_board=(1.50, 1080, 300), lone_king=(1.40, 1215, 408), boy_king=(1.40, 1290, 408), sixty_four=(1.40, 1300, 408))

    def __init__(self, path):
        super().__init__(path)
        first = self.tl.runs[0]
        if first.spans:                                 # the hook stands there from the first frame
            first.spans[0][2] -= 1.0
        assert not any(e[8] for r in self.tl.runs if r.kind == "board" for e in r.ev), "a stretch without words: the board would cover their place"

    # ---- the board -----------------------------------------------------------------------------------------------------------------
    def board(self, run, t):
        self.b.use(run)
        R, G, dark = self.R, self.G, run.dark
        cam, edge = self.cam(run, t)
        _wall_v(self.U, self.V, self.b.wall, 6 * math.sin(t * .4), K, .016 if dark else BD.WALL)
        self.column(self.U, self.V, run, t)
        R[:], G[:] = self.U, self.V
        M, keep = None, cam
        db = .30 / L.FPS                                # shutter
        if any(e[0] - .1 < t < min(e[3], 1e8) + .1 and not e[1] + .3 < t < e[2] - .1 for e in run.ev) or any(-.1 < t - m["t"] < .3 for m in run.moves):
            ends = [self.cam(run, self.within(run, t + q))[0].mat() for q in (-db, db)]
            S8 = 8 * L.SQ
            v = max(np.abs((ends[1] - ends[0]) @ [x, y, 1])[:2].max() for x in (L.BX, L.BX + S8) for y in (L.BY, L.BY + S8))
            if v > 2.5:
                cs = [self.cam(run, self.within(run, t - db + 2 * db * (k + .5) / 48))[0] for k in range(48)]
                cam = min(cs, key=lambda q: q.z)
                M = np.array([cam.mat() @ np.linalg.inv(q.mat()) for q in cs])
        self.b.draw(R, G, t, cam, dark=dark, ghost=run.not_played)
        if M is not None:
            R0._planeblur(G, self.Y, M, 0)
            R0._planeblur(R, self.X, M, 0)
            R[:], G[:] = self.X, self.Y
            cam = keep
        top = cam.pt(L.BX + 4 * L.SQ, L.BY)[1] / K - BD.RIM
        cut = clamp((edge - top + 10) / 60)             # the wall in front counts only when the board comes behind it
        if cut > 0 or M is not None:
            _join_v(R, G, self.U, self.V, K * edge, K, cut)
        self.daylight(R, G, run, t)
        for m in run.moves:                             # mate: the light goes out over everything but the two of them
            if m["mate"] and t > m["t"] + .25:
                p = [BD.sq_xy(m[q], run.flip) for q in ("b", "king")]
                c = cam.pt((p[0][0] + p[1][0]) / 2, (p[0][1] + p[1][1]) / 2 - .33 * L.SQ)
                r = (math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]) / 2 + 1.0 * L.SQ) * cam.z
                n = int(K * edge)                       # the words stay lit
                a, b = R[:n].copy(), G[:n].copy()
                R0._spot(R, G, *c, r, .80 * ease(clamp((t - m["t"] - .25) / .5)))
                R[:n], G[:n] = a, b
        if run.not_played:
            self.tag(R, G, t, run)

    def daylight(self, R, G, run, t, strong=1.0):
        """the light of a window wanders over the wall and the board; larger than in the film, so that it reaches from top to bottom"""
        w, h = W // 4, H // 4
        u = t - run.t0 + 7 * (self.tl.runs.index(run) % 5)
        C = np.diag([K / 4, K / 4, 1.0]) @ np.array([[2.3, 0, -1100 + 34 * u % 2600], [0, 2.3, -420 + 9 * u % 500], [0, 0, 1.0]])
        g = cv2.warpAffine(self._window(), C[:2].astype(np.float32), (w, h), borderValue=0)
        g = np.maximum(g, cv2.warpAffine(self._window(), (C @ [[1, 0, -860], [0, 1, 40], [0, 0, 1]])[:2].astype(np.float32), (w, h), borderValue=0))
        d = np.zeros_like(g)
        for k in range(18):
            r = (2.0 + 3.0 * ((k * .618) % 1)) * K
            x = (k * 137.5 * K + (9 + 7 * math.sin(k)) * 2.2 * K * t + 16 * math.sin(t + k)) % (w + 40) - 20
            y = (k * 211.3 * K - (7 + 5 * math.cos(k * 1.3)) * 2.2 * K * t + 12 * math.cos(t * .9 + k * 2)) % (h + 40) - 20
            cv2.circle(d, (int(x * 16), int(y * 16)), int(r * 16), 1.0, -1, cv2.LINE_AA, 4)
        g = cv2.resize(g + cv2.GaussianBlur(d, (0, 0), 2.2 * K) * .20, (W, H), interpolation=cv2.INTER_LINEAR)
        R0._light(R, G, g, .85 if not run.dark else .86, (.24 if run.dark else .32) * strong, .016 * strong if run.dark else 0.0)

    # ---- the wall above the board ----------------------------------------------------------------------------------------------------
    def column(self, R, G, run, t):
        dark, (x, x1) = run.dark, L.COL
        u = out3((t - run.t0) / .4) if run.into not in ("dive", "open") else 1.0
        lab = next((b["board"].get("label") for b in reversed(run.beats) if b["t0"] <= t and b["board"].get("label")), None) or run.beats[0]["board"].get("label") or ""
        who, _, where = lab.partition(", ")
        who = who.replace(" - ", " \u2013 ")
        room = 520 if run.moves or run.prev_san else x1 - x
        if lab:
            s = int(min(42, room / max(1, width(who, 100, 700, -.03)) * 100))
            text(R, G, who, x, 244, s, inkof("k", dark), u, wght=700, track=-.03, over=dark)
            text(R, G, where, x, 283, 30, inkof("g", dark), u, wght=520, track=-.015, over=dark)
        self.words(R, G, run.spans, t, (x, 372, x1, LOW) if run.not_played else self.BOX, dark, cap=200)
        # the move on the board, small, at the right end of the same row
        k = [m for m in run.moves if m["t"] - .05 <= t]
        a, y, s = t - run.t0, 262, 60
        stay = min([R0.MARK_TIME] + [max(.9, m["t"] - run.t0) for m in run.moves[:1]])
        gone = clamp((a - stay) / .15) if run.jump else 1.0
        if run.jump and gone < 1:
            n = str((run.first + 2) // 2)
            w1, w0 = width(n, s), width("move ", s) + .03 * s
            text(R, G, "move", x1 - w1 - w0, y, s, inkof("k", dark), (1 - gone) * u, over=dark)
            text(R, G, n, x1 - w1, y, s, inkof("r", dark), (1 - gone) * u, over=True)
        elif k or run.prev_san:
            m = k[-1] if k else dict(t=run.t0 - 9, ply=run.first, emph="none", mate=False, san=run.prev_san)
            d = t - m["t"]
            num = TL.number(m["ply"])
            e = 1 + .10 * math.exp(-max(0, d) / .06) * (d > -.05)
            hard = m["emph"] in TL.HARD or m["mate"]
            w1, w0 = width(m["san"], s, 800, -.035), width(num, s, 560, -.035) + 8
            text(R, G, num, x1 - w1 - w0, y, s, inkof("g", dark), gone, wght=560, track=-.035, over=dark)
            text(R, G, m["san"], x1 - w1 * e, y, s, inkof("r" if hard else "k", dark), gone, wght=800, track=-.035, zoom=e, over=dark or hard)

    def tag(self, R, G, t, run):
        a = out3((t - run.t0) / .3)
        s, size, x, y = "not played", 42, L.COL[0], 304
        w = width(s, size, 760, -.03) + 40
        if DR.LOG is None:
            self.bar(R, G, x, x + w * a, y, 56, RED_LIGHT, 1.0)
        text(R, G, s, x + 20, y + 41, size, (.95, .95), clamp((t - run.t0 - .12) / .15), wght=760, track=-.03, over=True)

    # ---- pictures ----------------------------------------------------------------------------------------------------------------------
    def _fit(self, run, t):
        """the 16:9 picture -> this one, 2 x 3, in the world of the layout"""
        z, cx, y = self.CROP[run.shot]
        A = np.array([[z, 0, 540 - z * cx], [0, z, y], [0, 0, 1.0]])
        cut = self.closer(run)
        if cut and t >= cut:
            q = 1.12 + .006 * (t - cut)
            A = A @ np.array([[q, 0, cx * (1 - q)], [0, q, 600 * (1 - q)], [0, 0, 1.0]])
        return A

    def shot(self, run, t):
        sh = R0.S.SHOTS[run.shot]
        occ = None
        if DR.LOG is None:
            A = self._fit(run, t)
            A[:2, 2] *= K
            l, m = (cv2.warpAffine(p, A[:2].astype(np.float32), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for p in self.plate(run.shot, self.u_of(run, t)))
            self.R[:] = np.maximum(l, 0)
            self.G[:] = self.R
            occ = np.ascontiguousarray(np.clip(m, 0, 1), dtype=np.float32)
        self.words(self.R, self.G, run.spans, t, self.BOX, sh.dark, cap=200, creep=-2.5, occ=occ)

    def into(self, run, t):
        if run.kind != "shot":
            return super().into(run, t)
        x, y = R0.S.SHOTS[run.shot].into(R0.S.SHOTS[run.shot].cam(self.u_of(run, t)))
        q = self._fit(run, t) @ [x, y, 1]
        return K * q[0], K * q[1]

    def card(self, run, t):
        """white type on black: the last line with the name under it, or an opening line over a piece in the dark"""
        R, G = self.R, self.G
        if DR.LOG is None:
            _wall_v(R, G, self.b.wall, 8 * math.sin(t * .4), K, .017)
        a, d = t - run.t0, run.t1 - run.t0
        z = 1.0 + .020 * a / max(1, d) * min(d, 4.5) / 4 + .05 * math.exp(-a / .07) * (run.into != "open")
        x0, y0 = L.COL[0], 800
        on = lambda x, y: (x0 + (x - x0) * z, y0 + (y - y0) * z)
        line, accent = run.spans[0][:2]
        if not run.end:
            self.giant(R, G, "king", "black", t + 9, run.t0, run.t1 + 99, 500 - 27, 1700, 900, True)
        box = (x0, 560, L.COL[1] - 30, 1010) if run.end else (x0, 250, L.COL[1] - 30, 700)
        for w, x, y, s, c in poster(line, accent, box, 230):
            text(R, G, w, *on(x, y), s, inkof(c, True), zoom=z, over=True)
        if run.end:
            low = max(y for _, _, y, _, _ in poster(line, accent, box, 230))
            text(R, G, NAME, *on(x0 + 4, low + 150), 54, PAPER, ease(clamp((a - .25) / .5)), wght=640, track=-.03, zoom=z, over=True)
        if DR.LOG is None:
            self.daylight(R, G, run, t, 1.15)

    black = card
