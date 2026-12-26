"""The board at night: flat, from White's side, photographed pieces on it, a follow-spot on the hero, lines of blue light for the checks."""
import math

import chess
import cv2
import numpy as np

import marble
import plan
from draw import H, KIND, W, Pieces, _bil, _box, aff, beam, jit, shine

SQ, X0, Y0 = plan.SQ, plan.BX, plan.BY
PX = SQ * 1.13                                          # pixels per unit of the pieces
FOOT = .835
NIGHT = .0022

ease = lambda u: u * u * (3 - 2 * u)
clamp = lambda u: min(1.0, max(0.0, u))
out3 = lambda u: 1 - (1 - clamp(u)) ** 3
in3 = lambda u: clamp(u) ** 3


def io(u, p=2.6):
    u = clamp(u)
    return u ** p / (u ** p + (1 - u) ** p)


def sq_xy(s):
    """foot of a piece on square s, world px; a1 is at the bottom left"""
    s = chess.parse_square(s) if isinstance(s, str) else s
    return X0 + (chess.square_file(s) + .5) * SQ, Y0 + (7 - chess.square_rank(s) + FOOT) * SQ


def mid(s):
    """middle of the square"""
    x, y = sq_xy(s)
    return x, y - (FOOT - .5) * SQ


def cell(s):
    s = chess.parse_square(s) if isinstance(s, str) else s
    return chess.square_file(s), 7 - chess.square_rank(s)


class Cam:
    """world point (x, y) stands at (px, py) on the screen, magnified z times, turned by rot"""

    def __init__(self, x=W / 2, y=960.0, z=1.0, rot=0.0, px=W / 2, py=960.0):
        self.x, self.y, self.z, self.rot, self.px, self.py = x, y, z, rot, px, py

    def pt(self, x, y):
        c, s = math.cos(self.rot) * self.z, math.sin(self.rot) * self.z
        dx, dy = x - self.x, y - self.y
        return self.px + c * dx - s * dy, self.py + s * dx + c * dy

    def inv(self):
        c, s = math.cos(self.rot) / self.z, math.sin(self.rot) / self.z
        return np.array([c, s, self.x, -s, c, self.y, self.px, self.py])


@jit
def _plate(L, E, T, I, z, night, tone, blue, x0, y0, sq, S, G, amt):
    """night, and on it the squares with their light.  S: middle x, y, radius of the spot, light outside and inside of it"""
    h, w = L.shape
    th, tw = T.shape
    e = .5 / z
    B = 8 * sq
    for y in range(h):
        for x in range(w):
            dx, dy = x + .5 - I[6], y + .5 - I[7]
            wx, wy = I[0] * dx + I[1] * dy + I[2], I[3] * dx + I[4] * dy + I[5]
            bx, by = wx - x0, wy - y0
            q = ((wx - S[0]) ** 2 + (wy - S[1]) ** 2) / (S[2] * S[2])
            f = S[3] + (S[4] - S[3]) * math.exp(-q)
            d = max(max(-bx, bx - B), max(-by, by - B))
            L[y, x] = night * (1 + 3.0 * math.exp(-max(0.0, d) / 90.0) * f)
            E[y, x] = 0.0
            if d > 13 + e:
                continue
            fx, fy = min(max(bx, 0.0), B - 1e-6) / sq, min(max(by, 0.0), B - 1e-6) / sq
            i, j = int(fx), int(fy)
            c = _bil(T, min(max(bx, .3), B - .8) * 2 - .5, min(max(by, .3), B - .8) * 2 - .5) * tone[j, i] * f
            # polish: a soft lamp is mirrored in the stone; it stays where the eye wants it, not on the board
            g = G[2] * math.exp(-((x - G[0]) / 520.0) ** 2 - ((y - G[1]) / 330.0) ** 2)
            c += g * (.55 + .45 * f)
            if d > 0:                                   # the edge of the plate
                k = min(1.0, max(0.0, (13 - d) / (2 * e) + .5))
                L[y, x] += ((.055 if d < 4 else .022 + .060 * math.exp(-((d - 11) / 1.3) ** 2)) * f - L[y, x]) * k * amt
            else:
                L[y, x] += (c - L[y, x]) * amt
                E[y, x] = blue[j, i] * amt


@jit
def _accum(PA, AA, P, A, M, wt):
    x0, x1, y0, y1 = _box(A.shape[0], A.shape[1], M, PA.shape[0], PA.shape[1])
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
def _flush(L, E, PA, AA, x0, x1, y0, y1, gain):
    for y in range(y0, y1):
        for x in range(x0, x1):
            a = min(1.0, AA[y, x])
            if a > 0:
                L[y, x] = L[y, x] * (1 - a) + PA[y, x] * gain
                E[y, x] *= 1 - a
            AA[y, x] = 0
            PA[y, x] = 0


class Board:
    def __init__(self):
        self.moves = plan.moves()
        self.t = [m["t"] for m in self.moves]
        b = chess.Board()
        look = lambda: {s: q.symbol() for s, q in b.piece_map().items()}
        hero, bishop = chess.H1, chess.C1
        self.start = look()
        for m in self.moves:
            mv = b.parse_san(m["san"])
            assert chess.square_name(mv.from_square) == m["frm"] and chess.square_name(mv.to_square) == m["to"]
            m.update(a=mv.from_square, b=mv.to_square, piece=b.piece_at(mv.from_square).symbol(), before=look(), hero0=hero, bishop0=bishop, cap=mv.to_square if b.is_capture(mv) else None, rook=None)
            if b.is_castling(mv):
                r = chess.square_rank(mv.from_square)
                m["rook"] = (chess.square(7, r), chess.square(5, r))
            king = b.king(not b.turn)
            b.push(mv)
            assert b.fen() == m["fen"], m["san"]
            if hero == m["a"]:
                hero = m["b"]
            elif m["rook"] and hero == m["rook"][0]:
                hero = m["rook"][1]
            if bishop == m["a"]:
                bishop = m["b"]
            m.update(after=look(), hero=hero, bishop=bishop, king=king)
        self.end = b
        self.pc = Pieces()
        self.stone = marble.board()
        self.PA, self.AA = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)

    # ---- where everything is at time t
    def dur(self, i):
        gap = self.t[i] - (self.t[i - 1] if i else -9)
        return .46 if i == 62 else min(.36 if i < 34 else .30, gap * .80)

    def state(self, t):
        """(position, index of the ply in the air or None, its progress)"""
        k = 0
        while k < len(self.moves) and self.t[k] <= t:
            k += 1
        pos = self.moves[k - 1]["after"] if k else self.start
        if k < len(self.moves) and t > self.t[k] - self.dur(k):
            return pos, k, (t - (self.t[k] - self.dur(k))) / self.dur(k)
        return pos, None, 0.0

    def where(self, m, u):
        (xa, ya), (xb, yb) = sq_xy(m["a"]), sq_xy(m["b"])
        slam = m["i"] == 62
        e = io(u, 2.3) if not slam else io(clamp(u * 1.18), 2.6)
        far = math.hypot(xb - xa, yb - ya) / SQ
        jump = .50 if m["piece"] in "nN" else .95 if slam else .14 + .02 * far
        return xa + (xb - xa) * e, ya + (yb - ya) * e, (4 * e * (1 - e) if not slam else math.sin(math.pi * u ** 1.7)) * jump

    def hero_at(self, t):
        """world place of the hero's foot, and how fast he is (squares per second)"""
        def at(t):
            _, k, u = self.state(t)
            i = sum(x <= t for x in self.t) - 1
            s = self.moves[i]["hero"] if i >= 0 else chess.H1
            if k is not None:
                m = self.moves[k]
                if m["a"] == s:
                    x, y, z = self.where(m, u)
                    return x, y - z * SQ
                if m["rook"] and m["rook"][0] == s:
                    (xa, ya), (xb, yb) = sq_xy(s), sq_xy(m["rook"][1])
                    e = io(clamp(u * 1.25 - .25), 2.3)
                    return xa + (xb - xa) * e, ya
            return sq_xy(s)
        (x0, y0), (x1, y1) = at(t - .012), at(t + .012)
        return *at(t), math.hypot(x1 - x0, y1 - y0) / .024 / SQ

    # ---- the picture
    def draw(self, L, E, t, cam, spot, look=None):
        """spot: (x, y, radius, light outside, light inside), world px.  look: amt (plate fades in), drop (function square, piece -> height, alpha), marks (list of functions under the pieces)"""
        look = look or {}
        b = plan.b_of(t)
        I = cam.inv()
        tone, blue = np.ones((8, 8)), np.zeros((8, 8))
        pos, k, u = self.state(t)
        last = [i for i in range(len(self.moves)) if self.t[i] <= t]
        i = last[-1] if last else -1
        if last:
            m = self.moves[i]
            a = clamp((t - self.t[i]) / .06 + 1) * (1 - .8 * clamp(u * 2) if k is not None else 1)
            for s in (m["a"], m["b"]):
                x, y = cell(s)
                tone[y, x] = 1 + (.45 if (x + y) % 2 else -.22) * a
        hx, hy, sp = self.hero_at(t)
        for f in look.get("tone", ()):
            f(tone, blue)
        _plate(L, E, self.stone, I, cam.z, NIGHT, tone, blue, X0, Y0, SQ, np.array(spot, float), np.array([330.0 - .30 * (cam.x - 540) * cam.z, 760.0 - .30 * (cam.y - 945) * cam.z, .085]), look.get("amt", 1.0))
        lum = lambda x, y: spot[3] + (spot[4] - spot[3]) * math.exp(-((x - spot[0]) ** 2 + (y - spot[1]) ** 2) / spot[2] ** 2)
        gain = lambda x, y: .30 + .70 * lum(x, y)
        # light on the squares round the hero
        glow = look.get("hero", 1.0)
        sx, sy = cam.pt(hx, hy)
        from draw import spot as pool
        pool(E, sx, sy, .72 * SQ * cam.z, .20 * glow)
        # where he slid: a trail of light
        for j in last[-3:] + ([k] if k is not None else []):
            m = self.moves[j]
            if m["a"] == m["hero0"] and j >= 34:
                v = 1.0 if j == k else math.exp(-(t - self.t[j]) / .16)
                (xa, ya), (xb, yb) = mid(m["a"]), mid(m["b"])
                if j == k:
                    e = io(u, 2.3)
                    xb, yb = xa + (xb - xa) * e, ya + (yb - ya) * e
                if v > .03:
                    beam(E, *cam.pt(xa, ya), *cam.pt(xb, yb), .035 * SQ * cam.z, .16 * SQ * cam.z, .50 * v, .34 * v)
        for f in look.get("under", ()):
            f(L, E, cam)
        items, mv = [], None
        for s, p in pos.items():
            x, y = sq_xy(s)
            if k is not None:
                m = self.moves[k]
                if s == m["a"]:
                    mv = (s, p, *self.where(m, u))
                    continue
                if m["rook"] and s == m["rook"][0]:
                    xb, yb = sq_xy(m["rook"][1])
                    e = io(clamp(u * 1.25 - .25), 2.3)
                    items.append((y - .1, x + (xb - x) * e, s, p, None))
                    continue
                if s == m["cap"]:
                    items.append((y - .2, x, s, p, ("tip", clamp((u - .86) / .14) * .10, m)))
                    continue
            items.append((y, x, s, p, None))
        for j in last:                                  # just taken: pushed over, behind the piece that took it
            m = self.moves[j]
            if m["cap"] is not None and t - self.t[j] < .34:
                x, y = sq_xy(m["cap"])
                items.append((y - .3, x, m["cap"], m["before"][m["cap"]], ("fall", (t - self.t[j]) / .34, m)))
        px = PX * cam.z
        items.sort(key=lambda q: q[0])
        drop = look.get("drop")
        place = {}
        for n, (y, x, s, p, a) in enumerate(items):
            z, al = drop(s, p) if drop else (0.0, 1.0)
            place[n] = z, al
            if al > 0 and (a is None or a[0] == "tip"):
                self.pc.shadow(L, E, KIND[p.lower()], *cam.pt(x, y), px, lift=z, alpha=al)
        if mv:
            s, p, x, y, z = mv
            self.pc.shadow(L, E, KIND[p.lower()], *cam.pt(x, y), px, lift=z)
        hs = self.moves[i]["hero"] if i >= 0 else chess.H1
        bs = self.moves[i]["bishop"] if i >= 32 else None
        lean = lambda x: .055 * (x - cam.x) / 540 * min(1.3, cam.z)
        pulse = 1 + .5 * clamp(sp / 14)

        end = int(min(H, max(0, cam.pt(X0, Y0 + 8 * SQ)[1])))
        for n, (y, x, s, p, a) in enumerate(items):
            z, al = place[n]
            if a is None and al > 0:
                self.pc.mirror(L, E, "w" if p.isupper() else "b", KIND[p.lower()], *cam.pt(x, y + z * SQ), px, .30 * al, cam.rot, gain(x, y), end)
        if mv:
            s, p, x, y, z = mv
            self.pc.mirror(L, E, "w" if p.isupper() else "b", KIND[p.lower()], *cam.pt(x, y + z * SQ), px, .22, cam.rot, gain(x, y), end)

        def one(s, p, x, y, z, rot=0.0, al=1.0):
            c, kd = "w" if p.isupper() else "b", KIND[p.lower()]
            q = px * (1 + .07 * z)
            a, d = cam.pt(x, y - z * SQ)
            lit = glow * pulse if s == hs else look.get("bishop", 1.0) if s == bs else 0.0
            if lit:
                self.pc.light(E, kd, a, d, q, lit * al, cam.rot + rot, lean(x))
            self.pc.draw(L, E, c, kd, a, d, q, al, cam.rot + rot, lean(x), gain(x, y))
            if lit:
                self.pc.light(E, kd, a, d, q, lit * al, cam.rot + rot, lean(x), True)
        for n, (y, x, s, p, a) in enumerate(items):
            z, al = place[n]
            if a is None:
                if al > 0:
                    one(s, p, x, y, z, 0.0, al)
            else:
                v = a[1] if a[0] == "tip" else .10 + .90 * a[1]
                self._tip(L, E, v, a[2], p, *cam.pt(x, y), px, cam, 1.0 if a[0] == "tip" else 1 - in3(a[1]) ** .8, gain(x, y))
        if mv:
            s, p, x, y, z = mv
            m, c, kd = self.moves[k], "w" if p.isupper() else "b", KIND[p.lower()]
            du = 1 / plan.FPS / self.dur(k) * .55       # shutter
            (xa, ya, za), (xb, yb, zb) = self.where(m, clamp(u - du / 2)), self.where(m, clamp(u + du / 2))
            n = int(min(26, max(1, math.hypot(xb - xa, yb - ya - (zb - za) * SQ) * cam.z / 3.0)))
            lit = glow * pulse if s == hs else look.get("bishop", 1.0) if s == bs else 0.0
            if n < 3:
                one(s, p, x, y, z)
            else:
                lev = self.pc.s[c, kd]
                q = 0
                while q < 3 and lev[q + 1][4] >= px * .95:
                    q += 1
                P, A, fx, fy, U = lev[q]
                x0, x1, y0, y1 = W, 0, H, 0
                steps = [self.where(m, clamp(u + du * (j / (n - 1) - .5))) for j in range(n)]
                if lit:
                    for xx, yy, zz in steps[::max(1, n // 8)]:
                        self.pc.light(E, kd, *cam.pt(xx, yy - zz * SQ), px * (1 + .07 * zz), lit / len(steps[::max(1, n // 8)]), cam.rot, lean(xx))
                for xx, yy, zz in steps:
                    a, d = cam.pt(xx, yy - zz * SQ)
                    w = px / U * (1 + .07 * zz)
                    r = _accum(self.PA, self.AA, P, A, aff(w, w, a, d, cam.rot, lean(xx), ox=fx, oy=fy), 1 / n)
                    x0, x1, y0, y1 = min(x0, r[0]), max(x1, r[1]), min(y0, r[2]), max(y1, r[3])
                _flush(L, E, self.PA, self.AA, x0, x1, y0, y1, gain(x, y))
        for f in look.get("over", ()):
            f(L, E, cam)

    def _tip(self, L, E, v, m, p, sx, sy, px, cam, alpha, gain):
        """a taken piece is pushed over, away from the piece that takes it"""
        (xa, _), (xb, _) = sq_xy(m["a"]), sq_xy(m["b"])
        s = 1 if xb > xa or (xb == xa and chess.square_file(m["b"]) < 4) else -1
        e = v * v * .6 + v * .4
        c = "w" if p.isupper() else "b"
        if c == "b" and alpha < 1:
            c = "r"                                     # without the bright line, which would stay visible while the piece fades
        self.pc.draw(L, E, c, KIND[p.lower()], sx + s * e * .62 * SQ * cam.z, sy + (.30 * e * e - .05 * e) * SQ * cam.z, px, alpha, cam.rot + s * 1.45 * e, 0.0, gain, pivot=(s * .30, 0.0))

    # ---- lines of light -------------------------------------------------------------------------------------------------------------------------
    def ray(self, P, cam, a, b, grow=1.0, k=1.0, core=.030, glow=.13, kg=.55, end=.0):
        """from the middle of square a to square b; end: squares left free before b"""
        (xa, ya), (xb, yb) = mid(a), mid(b)
        n = math.hypot(xb - xa, yb - ya)
        f = max(0.0, 1 - end * SQ / n) * grow
        if f > 0 and k > .01:
            beam(P, *cam.pt(xa, ya), *cam.pt(xa + (xb - xa) * f, ya + (yb - ya) * f), core * SQ * cam.z, glow * SQ * cam.z, k, k * kg)

    def cross(self, P, cam, s, k, grow=1.0, r=.27, core=.050):
        x, y = mid(s)
        for j, (dx, dy) in enumerate(((1, 1), (1, -1))):
            g = clamp(grow * 2 - j)
            if g > 0:
                beam(P, *cam.pt(x - r * SQ * dx, y - r * SQ * dy), *cam.pt(x - r * SQ * dx + 2 * r * SQ * dx * g, y - r * SQ * dy + 2 * r * SQ * dy * g), core * SQ * cam.z, .11 * SQ * cam.z, k, .40 * k)

    def ghost(self, L, E, cam, kind, s, k):
        """a piece that is not there"""
        x, y = sq_xy(s)
        a, d = cam.pt(x, y)
        q = PX * cam.z
        self.pc.light(E, kind, a, d, q, .85 * k)
        self.pc.draw(L, E, "w", kind, a, d, q, .42 * k, 0.0, 0.0, .55)
        self.pc.light(E, kind, a, d, q, 1.2 * k, inner=True)
