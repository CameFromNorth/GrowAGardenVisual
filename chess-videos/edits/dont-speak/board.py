"""The board: flat, from the front, photographed pieces standing on it, seen from Black's side; big type slides behind it."""
import math

import chess
import cv2
import numba as nb
import numpy as np

import plan
from draw import H, KIND, W, Pieces, _bil, _box, aff, ink, jit

SQ, X0, Y0 = plan.SQ, plan.BX, plan.BY                   # the layout at zoom 1
PX = SQ * 1.10                                          # pixels per unit of the pieces
FOOT = .835                                             # where in its square a piece stands
WHITE_SQ, GREY_SQ, WALL = .572, .256, .80               # light squares about #D8D8D8, dark ones about #8F8F8F on screen

ease = lambda u: u * u * (3 - 2 * u)
clamp = lambda u: min(1.0, max(0.0, u))
out3 = lambda u: 1 - (1 - clamp(u)) ** 3
out5 = lambda u: 1 - (1 - clamp(u)) ** 5
in3 = lambda u: clamp(u) ** 3


def io(u, p=2.6):
    u = clamp(u)
    return u ** p / (u ** p + (1 - u) ** p)


def sq_xy(s):
    """foot point of a square (world px); Black sits at the bottom: h1 is top left"""
    return X0 + (7 - chess.square_file(s) + .5) * SQ, Y0 + (chess.square_rank(s) + FOOT) * SQ


def cell(s):
    return 7 - chess.square_file(s), chess.square_rank(s)


# ---- camera ---------------------------------------------------------------------------------------------------------------
class Cam:
    def __init__(self, x=W / 2, y=H / 2, z=1.0, rot=0.0, px=W / 2, py=H / 2, lx=None):
        self.x, self.y, self.z, self.rot, self.px, self.py = x, y, z, rot, px, py
        self.lx = x if lx is None else lx               # the pieces lean away from this file

    def mat(self):
        """world -> screen, 3 x 3"""
        c, s = math.cos(self.rot) * self.z, math.sin(self.rot) * self.z
        return np.array([[c, -s, self.px - c * self.x + s * self.y], [s, c, self.py - s * self.x - c * self.y], [0, 0, 1.0]])

    def pt(self, x, y):
        c, s = math.cos(self.rot) * self.z, math.sin(self.rot) * self.z
        dx, dy = x - self.x, y - self.y
        return self.px + c * dx - s * dy, self.py + s * dx + c * dy

    def inv(self):
        c, s = math.cos(self.rot) / self.z, math.sin(self.rot) / self.z
        return np.array([c, s, self.x, -s, c, self.y, self.px, self.py], np.float64)


# ---- wall and squares -----------------------------------------------------------------------------------------------------
@jit
def _wall(R, G, T, I, lum):
    h, w = R.shape
    th, tw = T.shape
    for y in range(h):
        for x in range(w):
            dx, dy = x + .5 - I[6], y + .5 - I[7]
            wx, wy = I[0] * dx + I[1] * dy + I[2], I[3] * dx + I[4] * dy + I[5]
            i, j = int(wx * .5 + 4096) % tw, int(wy * .5 + 4096) % th
            v = lum * T[j, i] * (1.06 - .16 * (wx / 1080.0 - .15) ** 2 - .10 * (wy / 1920.0 - .12) ** 2)
            R[y, x] = v
            G[y, x] = v


@jit
def _plate(R, G, T, I, z, white, grey, line_, tone, red, x0, y0, sq):
    """squares with anti-aliased edges, a hairline round them, and the shadow the plate throws on the wall"""
    h, w = R.shape
    th, tw = T.shape
    e = .5 / z
    S = 8 * sq
    for y in range(h):
        for x in range(w):
            dx, dy = x + .5 - I[6], y + .5 - I[7]
            bx, by = I[0] * dx + I[1] * dy + I[2] - x0, I[3] * dx + I[4] * dy + I[5] - y0
            if bx < -60 or by < -60 or bx > S + 60 or by > S + 60:
                continue
            ox, oy = max(-bx, bx - S), max(-by, by - S)
            d = max(ox, oy)
            if d > 3 + e:                               # shadow on the wall
                qx, qy = max(0.0, max(-(bx - 7), bx - 7 - S)), max(0.0, max(-(by - 13), by - 13 - S))
                q = math.sqrt(qx * qx + qy * qy)
                s = 1 - .34 * math.exp(-(q / 17.0) ** 2) - .20 * math.exp(-(q / 5.0) ** 2)
                R[y, x] *= s
                G[y, x] *= s
                continue
            fx, fy = min(max(bx, 0.0), S - 1e-6) / sq, min(max(by, 0.0), S - 1e-6) / sq
            i, j = int(fx), int(fy)
            u, v = (fx - i) * sq, (fy - j) * sq
            a = grey if (i + j) % 2 else white
            b = white if (i + j) % 2 else grey
            m = min(min(u, sq - u), min(v, sq - v))
            c = a * tone[j, i]
            if m < e:                                   # blend with the neighbour across the edge
                c = c * (.5 + .5 * m / e) + b * (.5 - .5 * m / e)
            tx, ty = int(bx * .5 + 5000) % tw, int(by * .5 + 5000) % th
            c *= T[ty, tx] * (1.05 - .085 * bx / S - .055 * by / S)
            r, g = c, c
            k = red[j, i]
            if k > 0:
                r, g = c + k * (.60 - c), c + k * (.012 - c)
            if d > 0:
                k = min(1.0, max(0.0, (3 - d) / (2 * e) + .5))
                k0 = min(1.0, d / (2 * e))
                r, g = r * (1 - k0) + line_ * k0, g * (1 - k0) + line_ * k0
                R[y, x] = R[y, x] * (1 - k) + r * k
                G[y, x] = G[y, x] * (1 - k) + g * k
            else:
                R[y, x], G[y, x] = r, g


@jit
def _accum(PA, AA, P, A, M, wt):
    from_h, from_w = A.shape
    x0, x1, y0, y1 = _box(from_h, from_w, M, PA.shape[0], PA.shape[1])
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    ia, ib, ic, id_ = M[1, 1] / det, -M[0, 1] / det, -M[1, 0] / det, M[0, 0] / det
    for y in range(y0, y1):
        for x in range(x0, x1):
            dx, dy = x + .5 - M[0, 2], y + .5 - M[1, 2]
            sx, sy = ia * dx + ib * dy - .5, ic * dx + id_ * dy - .5
            a = _bil(A, sx, sy)
            if a > .002:
                AA[y, x] += a * wt
                PA[y, x] += _bil(P, sx, sy) * wt
    return x0, x1, y0, y1





@jit
def _flush(R, G, PA, AA, x0, x1, y0, y1, alpha):
    for y in range(y0, y1):
        for x in range(x0, x1):
            a = min(1.0, AA[y, x]) * alpha
            if a > 0:
                R[y, x] = R[y, x] * (1 - a) + PA[y, x] * alpha
                G[y, x] = G[y, x] * (1 - a) + PA[y, x] * alpha
            AA[y, x] = 0
            PA[y, x] = 0


def noise_tile(seed, n=1024):
    r = np.random.default_rng(seed)
    a = np.zeros((n, n), np.float32)
    for s, k in ((.8, .35), (3, .30), (14, .6), (60, 1.0)):
        q = cv2.GaussianBlur(np.tile(r.normal(0, 1, (n, n)).astype(np.float32), (2, 2)), (0, 0), s)[n // 2:n // 2 + n, n // 2:n // 2 + n] if s < 20 else \
            cv2.resize(cv2.GaussianBlur(np.tile(r.normal(0, 1, (n // 8, n // 8)).astype(np.float32), (3, 3)), (0, 0), s / 8)[n // 8:n // 4, n // 8:n // 4], (n, n), interpolation=cv2.INTER_CUBIC)
        a += k * (q - q.mean()) / q.std()
    return a / a.std()


class Board:
    def __init__(self):
        self.moves, self.final = plan.game()
        self.pc = Pieces()
        self.wall = (1 + .007 * noise_tile(3)).astype(np.float32)
        self.paper = (1 + .006 * noise_tile(4)).astype(np.float32)
        self.PA, self.AA = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        self.t = [plan.t_of(m["land"]) for m in self.moves]

    # ---- the position at time t: list of (foot x, foot y, colour, kind, dict)
    def dur(self, i):
        gap = self.t[i] - (self.t[i - 1] if i else -9)
        return min(.40, gap * .80) if i != plan.KEYI else .50

    def lit(self, i):
        """the red square after ply i: the queen he leaves, the rook he offers, the king in check and at the end"""
        m = self.moves[i]
        if m["land"] == plan.RC3:
            return chess.H4
        if m["land"] == plan.RD2:
            return chess.D2
        if m["check"] or i == plan.KEYI:
            return next(q for q, v in m["after"].items() if v == "K")

    def state(self, t):
        """(position before the ply in the air or standing, index of that ply or None, its progress 0..1)"""
        k = 0
        while k < len(self.moves) and self.t[k] <= t:
            k += 1
        pos = self.moves[k - 1]["after"] if k else self.moves[0]["before"]
        if k < len(self.moves) and t > self.t[k] - self.dur(k):
            return pos, k, (t - (self.t[k] - self.dur(k))) / self.dur(k)
        return pos, None, 0.0

    def where(self, m, u):
        """foot of the moving piece and its height above the board"""
        (xa, ya), (xb, yb) = sq_xy(m["a"]), sq_xy(m["b"])
        e = io(u, 2.3)
        far = math.hypot(xb - xa, yb - ya) / SQ
        jump = .50 if m["piece"] in "nN" else .16 + .03 * far
        z = 4 * e * (1 - e) * jump
        return xa + (xb - xa) * e, ya + (yb - ya) * e, z

    def draw(self, R, G, t, cam, back=None, white=WHITE_SQ, grey=GREY_SQ, wall=WALL):
        """back(R, G, cam): what stands on the wall behind the board"""
        I = cam.inv()
        _wall(R, G, self.wall, I, wall)
        if back:
            back(R, G, cam)
        tone, red = np.ones((8, 8)), np.zeros((8, 8))
        pos, k, u = self.state(t)
        last = [i for i in range(len(self.moves)) if self.t[i] <= t]
        if last:                                        # the two squares of the last move, a shade darker
            m = self.moves[last[-1]]
            a = clamp((t - self.t[last[-1]]) / .08 + 1)
            if k is not None:
                a *= 1 - .7 * clamp(u * 2)
            for s, q in ((m["a"], .17), (m["b"], .17)):
                x, y = cell(s)
                tone[y, x] = 1 - q * a
            q = self.lit(last[-1])                      # the one red square: what is offered, or the white king
            if q is not None:
                x, y = cell(q)
                red[y, x] = clamp((t - self.t[last[-1]]) / .05 + .4)
        _plate(R, G, self.paper, I, cam.z, white, grey, .03, tone, red, X0, Y0, SQ)
        items, mv = [], None
        for s, p in pos.items():
            x, y = sq_xy(s)
            if k is not None:
                m = self.moves[k]
                if s == m["a"]:
                    mv = (p, *self.where(m, u))
                    continue
                if m["rook"] and s == m["rook"][0]:
                    xb, yb = sq_xy(m["rook"][1])
                    e = io(clamp(u * 1.25 - .25), 2.3)
                    items.append((y - .1, x + (xb - x) * e, p, 1.0))
                    continue
                if s == m["cap"]:
                    e = clamp((u - .86) / .14)          # the capturing piece arrives: the other one starts to tip
                    items.append((y - .2, x, p, ("tip", e * .10, m)))
                    continue
            items.append((y, x, p, 1.0))
        for i in last:                                  # just captured: pushed over, behind the piece that took it
            if self.moves[i]["cap"] is not None and t - self.t[i] < .34:
                m = self.moves[i]
                x, y = sq_xy(m["cap"])
                items.append((y - .3, x, m["before"][m["cap"]], ("fall", (t - self.t[i]) / .34, m)))
        px = PX * cam.z
        items.sort(key=lambda q: q[0])
        for y, x, p, a in items:
            if a == 1.0 or a[0] == "tip":
                self.pc.shadow(R, G, KIND[p.lower()], *cam.pt(x, y), px)
        if mv:
            p, x, y, z = mv
            self.pc.shadow(R, G, KIND[p.lower()], *cam.pt(x, y), px, lift=z)
        lean = lambda x: .085 * (x - cam.lx) / 540 * min(1.3, cam.z)
        for y, x, p, a in items:
            c = "w" if p.isupper() else "b"
            sx, sy = cam.pt(x, y)
            if a == 1.0:
                self.pc.draw(R, G, c, KIND[p.lower()], sx, sy, px, 1.0, cam.rot, lean(x))
            elif a[0] == "tip":
                self._tip(R, G, a[1], a[2], p, c, sx, sy, px, cam, 1.0)
            else:
                self._tip(R, G, .10 + .90 * a[1], a[2], p, c, sx, sy, px, cam, 1 - in3(a[1]) ** .8)
        if mv:
            p, x, y, z = mv
            c, kind = "w" if p.isupper() else "b", KIND[p.lower()]
            du = 1 / plan.FPS / self.dur(k) * .55       # shutter
            (xa, ya, za), (xb, yb, zb) = self.where(self.moves[k], clamp(u - du / 2)), self.where(self.moves[k], clamp(u + du / 2))
            n = int(min(26, max(7, math.hypot(xb - xa, yb - ya - (zb - za) * SQ) * cam.z / 3.0)))      # one step every 3 px
            x0, x1, y0, y1 = W, 0, H, 0
            lev = self.pc.s[c, kind]
            q = 0
            while q < 3 and lev[q + 1][4] >= px * .95:
                q += 1
            P, A, fx, fy, U = lev[q]
            for j in range(n):
                xx, yy, zz = self.where(self.moves[k], clamp(u + du * (j / (n - 1) - .5)))
                sx, sy = cam.pt(xx, yy - zz * SQ)
                s = px / U * (1 + .07 * zz)
                b = _accum(self.PA, self.AA, P, A, aff(s, s, sx, sy, cam.rot, lean(xx), ox=fx, oy=fy), 1 / n)
                x0, x1, y0, y1 = min(x0, b[0]), max(x1, b[1]), min(y0, b[2]), max(y1, b[3])
            _flush(R, G, self.PA, self.AA, x0, x1, y0, y1, 1.0)

    def _tip(self, R, G, v, m, p, c, sx, sy, px, cam, alpha):
        """a captured piece is pushed over, away from the piece that takes it"""
        (xa, _), (xb, _) = sq_xy(m["a"]), sq_xy(m["b"])
        s = 1 if xb > xa or (xb == xa and chess.square_file(m["b"]) < 4) else -1
        e = v * v * .6 + v * .4
        if c == "b" and alpha < 1:
            c = "r"                                     # without the keyline, which would stay visible while the piece fades
        self.pc.draw(R, G, c, KIND[p.lower()], sx + s * e * .62 * SQ * cam.z, sy + (.30 * e * e - .05 * e) * SQ * cam.z, px, alpha,
                     cam.rot + s * 1.45 * e, pivot=(s * .30, 0.0))

    # ---- the line that was not played, on the blackboard ----------------------------------------------------------------------------
    def _chalk_marks(self):
        """x marks, an arrow and the words, as (mask, world x, world y of its top left corner, px per world px)"""
        import chalk
        import skia
        k = 2.0

        def mask(w, h, fn):
            m = np.zeros((int(h * k), int(w * k)), np.float32)
            fn(m)
            return np.clip(cv2.GaussianBlur(m, (0, 0), .7) * chalk.grain(m.shape, 31, .45, 1.0) * 1.2, 0, 1)

        def strokes(m, lines, wd):
            sf = skia.Surface.MakeRasterN32Premul(m.shape[1], m.shape[0])
            q = skia.Paint(AntiAlias=True, Color=skia.ColorWHITE, StrokeWidth=wd * k, Style=skia.Paint.kStroke_Style, StrokeCap=skia.Paint.kRound_Cap)
            for j, p in enumerate(lines):
                p = np.array(p, float) * k
                t = np.linspace(0, 1, 14)[:, None]
                p = np.vstack([p[a] + (p[a + 1] - p[a]) * t for a in range(len(p) - 1)])
                sf.getCanvas().drawPath(chalk.hand.path_of(chalk.hand.wobble(p, 1.6, 90 + j, 40)), q)
            np.maximum(m, sf.makeImageSnapshot().toarray()[..., 3].astype(np.float32) / 255, out=m)
        self.xmark = mask(90, 90, lambda m: strokes(m, [[(18, 20), (72, 70)], [(70, 16), (20, 74)]], 9))
        n = 34                                          # the queen's line to the king: a red arrow, drawn over both pieces' squares
        a = np.zeros((int(60 * k), int(122 * k)), np.float32)
        cv2.fillPoly(a, [np.int32(np.array([(4, 21), (78, 21), (78, 6), (118, 30), (78, 54), (78, 39), (4, 39)]) * k)], 1.0, cv2.LINE_AA)
        self.arrow = a
        self.words = mask(420, 80, lambda m: chalk.write(m, "not played", 14 * k, 58 * k, 46 * k, 6.4 * k))
        for kind in KIND.values():
            P, A, fx, fy, U = self.pc.s["r", kind][1]
            m = int(.10 * U)
            a = cv2.copyMakeBorder(A, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
            d = cv2.distanceTransform((a < .5).astype(np.uint8), cv2.DIST_L2, 5)
            o = np.clip(1.6 - np.abs(d - .030 * U) / (.013 * U), 0, 1) * chalk.grain(a.shape, 33, .5, 1.0)
            self.halo[kind] = (o.astype(np.float32), fx + m, fy + m, U)

    def closed(self):
        """[(square next to the mated king, a piece stands on it)]"""
        if not hasattr(self, "_closed"):
            x = self.final.copy()
            for u in ("g2e4", "h3h2"):
                x.push(chess.Move.from_uci(u))
            assert x.is_checkmate()
            self._closed = [(s, x.piece_at(s) is not None) for s in chess.SquareSet(chess.BB_KING_ATTACKS[chess.H1])]
        return self._closed

    def ghost(self, R, G, b, cam, back, look):
        if not hasattr(self, "halo"):
            import chalk
            self.halo = {}
            self._chalk_marks()
            self.slate = (1 + .085 * noise_tile(8)).astype(np.float32)
            self.dust = (cv2.GaussianBlur(chalk.grain((1024, 1024), 41, .55, 1.0), (0, 0), 1.1) / .80).astype(np.float32)
        I = cam.inv()
        _wall(R, G, self.slate, I, look["wall"])
        back(R, G, cam)
        pos = dict(self.moves[plan.KEYI]["after"])
        red = np.zeros((8, 8))
        g0, g1 = plan.GHOST
        L = plan.T
        u0, u1 = clamp((b - g0) * L / .50 + 1), clamp((b - g1) * L / .42 + 1)
        for sq, v in ((chess.H1, .72), (chess.H2, .10)):          # mate: the king's square and the rook's
            x, y = cell(sq)
            red[y, x] = v * clamp((b - g1) / .13)
        _plate(R, G, self.dust, I, cam.z, look["white"], look["grey"], .30, np.ones((8, 8)), red, X0, Y0, SQ)
        px = PX * cam.z
        lean = lambda x: .085 * (x - cam.lx) / 540 * min(1.3, cam.z)

        def put(p, x, y, alpha=1.0, z=0.0, rot=0.0, side=0.0):
            c, k = "w" if p.isupper() else "r", KIND[p.lower()]
            sx, sy = cam.pt(x, y - z * SQ)
            m, fx, fy, U = self.halo[k]
            if c == "r":
                s = px / U
                ink(R, G, m, aff(s, s, sx, sy, cam.rot + rot, lean(x), ox=fx, oy=fy), .50 * alpha, .62, .62, H, 1)
            self.pc.draw(R, G, c, k, sx, sy, px * (1 + .07 * z), alpha, cam.rot + rot, lean(x), .92 if c == "w" else 1.25)
        items = []
        for s, p in pos.items():
            if s == chess.E4 and u0 > .9:               # the bishop is taken
                continue
            x, y = sq_xy(s)
            items.append((y, x, s, p))
        if u1 > .9:                                     # so is the pawn on h2
            items = [q for q in items if q[2] != chess.H2]
        every = []
        for y, x, s, p in items:
            for a, z, u in ((chess.G2, chess.E4, u0), (chess.H3, chess.H2, u1)):
                if s == a and u > 0:                    # it has left: a faint picture stays where it was
                    (xa, ya), (xb, yb) = sq_xy(a), sq_xy(z)
                    e = io(u, 2.3)
                    every += [(y, x, p, .16 * (1 - clamp((b - g1 + 1.2) / .5)), 0), (ya + (yb - ya) * e, xa + (xb - xa) * e, p, 1.0, 4 * e * (1 - e) * .2)]
                    break
            else:
                every.append((y, x, p, 1.0, 0))
        for y, x, p, alpha, z in sorted(every, key=lambda q: q[0]):
            put(p, x, y, alpha, z)
        a = clamp((b - g1 - .08) / .12)
        if a > 0:                                       # the rook's line to the king
            sx, sy = cam.pt(sq_xy(chess.H2)[0] - .395 * SQ, sq_xy(chess.H2)[1] - .02 * SQ)
            ink(R, G, self.arrow, aff(cam.z / 2 * 1.12, cam.z / 2 * .66, sx, sy, cam.rot - math.pi / 2, ox=0, oy=60), a, .78, .015, H, 1)
        for n, (s, small) in enumerate(self.closed()):  # every square next to the king is closed
            a = clamp((b - g1 - .04 - .07 * n) / .05)
            if a > 0:
                x, y = cell(s)
                k = .52 if small else 1.0               # a piece stands there: the mark goes into the corner
                sx, sy = cam.pt(X0 + (x + (.83 if small else .5)) * SQ, Y0 + (y + (.17 if small else .5)) * SQ)
                m = self.xmark
                ink(R, G, m, aff(cam.z / 2 * k, cam.z / 2 * k, sx, sy, cam.rot, ox=m.shape[1] / 2, oy=m.shape[0] / 2), a, .85, .85, H, 1)
        a = clamp((b - plan.DARK[0] - .30) / .3)
        if a > 0:
            m = self.words
            sx, sy = cam.pt(*look["note"])
            ink(R, G, m, aff(cam.z / 2 * 1.4, cam.z / 2 * 1.4, sx, sy, cam.rot - .03), a, .80, .80, H, 1)
