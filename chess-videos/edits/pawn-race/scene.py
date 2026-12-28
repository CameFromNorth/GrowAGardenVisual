"""Frame renderer: camera, mountain road, board, pieces, effects.  Pure functions of video time (safe to run in parallel)."""
import math

import chess
import cv2
import numpy as np
import skia

import art
import game as G
import hud
from art import SMP, c4

W, H = 1080, 1920
T = G.T
B = lambda t: G.B0 + t / G.BEAT                        # video seconds -> song beat
GO1, BREAK, GO2, TUN0, FIN = 120, 218, 224, 256, 288
CARD, LOOP = hud.CARD, hud.LOOP


def cl(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def ss(x):
    x = cl(x)
    return x * x * (3 - 2 * x)


def lerp(a, b, u):
    return a + (b - a) * u


def out3(x):
    return 1 - (1 - cl(x)) ** 3


def pulse(b, at, dec):
    """1 at beat `at`, exponential decay (dec in beats)"""
    d = b - at
    return math.exp(-d / dec) if d >= 0 else 0.0


# ------------------------------------------------------------------ road speed (units/s) and its integral
def speed(b):
    if b < GO1:
        return 0.0
    if b < BREAK:
        return 9.0 * out3((b - GO1) / 8)
    if b < GO2:
        return 9.0 * (1 - ss((b - BREAK) / 2.5))
    if b < FIN:
        return 20 + 14 * cl((b - GO2) / 60) + 14 * pulse(b, GO2, 5)
    if b < G.B1:
        return 1.2 * cl((LOOP - 1 - b) / 4)
    return 0.0


_tb = np.arange(0, G.DUR + .02, .005)
_dist = np.cumsum([speed(B(x)) for x in _tb]) * .005


def dist(t):
    return float(np.interp(t, _tb, _dist))


def bend(b):
    """-1..1, how far the road curves left/right behind the board"""
    a = .55 * math.sin((b - 112) / 13.0) + .45 * math.sin((b - 112) / 7.3 + 1)
    return a * (1.0 if b >= GO2 else .85) * (1 - ss((b - FIN + 3) / 3)) * ss((b - GO1 + 4) / 6)


# ------------------------------------------------------------------ camera
class Cam:
    """looks at board point (ax, ay) which lands on screen (cx, cy) at S px per square; pitch th; d0 = distance in squares"""

    def __init__(self, ax=4., ay=4., cx=540., cy=932., S=104., th=60., d0=13.5, roll=0.):
        self.v = (ax, ay, cx, cy, S, th, d0, roll)

    def mix(self, o, u):
        return Cam(*[lerp(a, b, u) for a, b in zip(self.v, o.v)])

    def ready(self, curve):
        self.ax, self.ay, self.cx, self.cy, self.S, th, self.d0, self.roll = self.v
        self.ct, self.st = math.cos(math.radians(th)), math.sin(math.radians(th))
        self.f = self.S * self.d0
        self.fx, self.fy, self.fs = self.proj(4, 8, 0)
        real = self.cy - self.f * math.tan(math.radians(90 - 90)) if th <= 0 else self.cy - self.f * self.ct / max(1e-3, self.st) if th > 0 else 0
        real = self.cy - self.f * self.st / max(.05, self.ct) if th < 45 else -1e9
        self.hy = max(real, self.fy - 250)              # horizon (faked upwards when the camera looks down)
        self.L = max(.6, (self.fy - self.hy) / (self.fs * self.st))
        self.curve = curve * 430
        return self

    def proj(self, x, y, z=0.):
        dy = y - self.ay
        dep = max(.8, self.d0 + dy * self.ct - z * self.st)
        k = self.f / dep
        return self.cx + (x - self.ax) * k, self.cy - (dy * self.st + z * self.ct) * k, k

    def road(self, x, y, z=0.):
        """like proj, but past the board the road runs up to the horizon and bends"""
        if y <= 8:
            return self.proj(x, y, z)
        s = 1 / (1 + (y - 8) / self.L)
        return (self.fx + (x - 4) * self.fs * s + self.curve * (1 - s) ** 2,
                self.hy + (self.fy - self.hy) * s - z * self.fs * s, self.fs * s)

    def matrix(self):
        """board plane (x, y) -> screen homography"""
        f, c, s = self.f, self.ct, self.st
        w = (0., c, self.d0 - self.ay * c)
        X = (f, 0., -f * self.ax)
        Y = (0., -f * s, f * s * self.ay)
        return skia.Matrix.MakeAll(X[0] + self.cx * w[0], X[1] + self.cx * w[1], X[2] + self.cx * w[2],
                                   Y[0] + self.cy * w[0], Y[1] + self.cy * w[1], Y[2] + self.cy * w[2], w[0], w[1], w[2])


BASE = Cam()
LOW = Cam(ax=4.5, ay=1.55, cx=540, cy=1330, S=250, th=27, d0=7.0)
PHOTO = Cam(ax=4.5, ay=1.7, cx=540, cy=1200, S=212, th=37, d0=8.0)


def camera(t):
    b = B(t)
    if b < GO1:
        c = LOW.mix(Cam(4.5, 1.7, 540, 1330, 262, 26, 6.8), ss((b - 112) / 8))
        return c
    if b >= LOOP:
        return LOW
    if b < GO1 + 2.4:
        u = out3((b - GO1) / 2.2)
        return LOW.mix(BASE, u)
    c = BASE
    roll = -bend(b) * (1.5 if b >= GO2 else .8)
    S = 104 + .8 * math.sin(b / 9)
    ay, ax, th, cy = 4.0, 4.0, 60 - (3.5 * ss((b - GO2) / 6) if b >= GO2 else 0), 932.
    # soft bounce on the kicks (beat 0 and 4 of the bar)
    k = pulse(b, math.floor(b / 4) * 4, .55)
    S *= 1 + (.012 if b >= GO2 else .006) * k * (0 if BREAK <= b < GO2 else 1)
    if BREAK - .5 <= b < GO2:                           # quiet: slow push towards the road blocks
        S *= 1 + .05 * ss((b - BREAK) / 6)
    S *= 1 + .05 * pulse(b, GO2, 1.6)
    for at, am in ((244, .035), (256, .03), (268, .035), (276, .03), (280, .05), (FIN, .07)):
        S *= 1 + am * pulse(b, at, 1.3)
    c = Cam(ax, ay, 540, cy, S, th, 13.5, roll)
    if b >= FIN + 1.4:
        c = c.mix(PHOTO, ss((b - FIN - 1.4) / 2.0))
    if b >= LOOP - 2.8:
        c = c.mix(LOW, ss((b - LOOP + 2.8) / 2.6))
    return c


def shake(b, t):
    a = 0.
    for at, am in ((GO2, 16), (230, 7), (244, 9), (268, 9), (280, 15), (284, 8), (FIN, 18)):
        a += am * pulse(b, at, .8)
    return a * math.sin(t * 71), a * math.cos(t * 83)


# ------------------------------------------------------------------ scene
class Scene:
    def __init__(self, R=1.0):
        self.R = R
        self.w, self.h = int(W * R), int(H * R)
        self.buf = np.zeros((self.h, self.w, 4), np.uint8)
        self.surf = skia.Surface.MakeRasterDirect(skia.ImageInfo.Make(self.w, self.h, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType), self.buf)
        self.pieces, self.plies, self.steps, self.final = G.load()
        self.spr = {k: art.cel(k) for k in {p.key for p in self.pieces}}
        self.rac = [art.racer(i) for i in range(3)]
        self.tex, self.sky = art.board_tex(), art.sky()
        self.g_warm, self.g_red = art.glow((255, 226, 160)), art.glow((255, 40, 40))
        self.g_lamp, self.g_col = art.glow((255, 150, 60)), [art.glow(c) for c in art.COL]
        self.g_amb = art.glow((255, 160, 30))
        r = np.random.default_rng(2)
        self.rnd = r.random((4000,))
        self.hud = hud.Hud(self)
        for p in self.pieces:                           # when the engine of a racer comes on
            p.on = p.path[1][0] - .42 if p.racer is not None else 1e9
        m = [.30, .59, .11]
        self.gray = skia.ColorFilters.Matrix([v * 1.12 for v in m] + [0, .02] + [v * 1.12 for v in m] + [0, .02] + [v * 1.12 for v in m] + [0, .05] + [0, 0, 0, 1, 0])

    def rn(self, *k):
        h = 0
        for v in k:
            h = (h * 131 + int(v) + 17) % 3989
        return self.rnd[h]

    # ---------------------------------------------------------------- piece state
    def pos(self, p, t):
        """(x, y, travel 0..1 or None, ply of the running move, direction)"""
        i = 0
        while i + 1 < len(p.path) and p.path[i + 1][0] <= t:
            i += 1
        x0, y0 = chess.square_file(p.path[i][1]) + .5, chess.square_rank(p.path[i][1]) + .5
        if i + 1 < len(p.path):
            t1, sq, n = p.path[i + 1]
            td = self.travel(n, p)
            if t > t1 - td:
                u = (t - t1 + td) / td
                e = u ** 2.1 / (u ** 2.1 + (1 - u) ** 1.35) if p.racer is not None else ss(u)
                x1, y1 = chess.square_file(sq) + .5, chess.square_rank(sq) + .5
                return lerp(x0, x1, e), lerp(y0, y1, e), u, n, (x1 - x0, y1 - y0), None
            return x0, y0, None, p.path[i][2], None, p.path[i][0]
        return x0, y0, None, p.path[i][2], None, p.path[i][0]

    def travel(self, n, p):
        gap = self.plies[n - 1]["t"] - (self.plies[n - 2]["t"] if n > 1 else -1)
        base = .36 if p.racer is not None else .30
        if n in (46, 72, 74):
            return .52
        return min(base, gap * .62)

    # ---------------------------------------------------------------- frame
    def frame(self, i):
        t = i / G.FPS
        b = B(t)
        c = self.surf.getCanvas()
        c.save()
        c.scale(self.R, self.R)
        c.clear(c4((8, 8, 22)))
        self.t, self.b, self.D = t, b, dist(t) if b < LOOP else 0.0   # the last second is the first shot again
        hook = b < GO1 or b >= LOOP
        self.cam = cam = camera(t).ready(bend(b))
        photo = FIN + 1.1 <= b < LOOP
        self.filt = self.gray if photo else None
        c.save()
        sx, sy = shake(b, t)
        c.translate(sx, sy)
        c.rotate(cam.roll, 540, 900)
        c.saveLayer(None, skia.Paint(ColorFilter=self.gray)) if photo else c.save()
        self.world(c, cam, hook)
        self.board(c, cam, hook)
        c.restore()
        self.actors(c, cam, hook, photo)
        c.restore()
        self.overlay(c, cam, hook, photo)
        c.restore()
        self.surf.flushAndSubmit() if hasattr(self.surf, "flushAndSubmit") else None
        rgb = self.bloom(self.buf[..., :3], photo)
        self.buf[..., :3] = rgb
        c.save(); c.scale(self.R, self.R)
        self.hud.draw(c, t, b)
        c.restore()
        return self.buf[..., :3].copy()

    def bloom(self, rgb, photo):
        s = cv2.resize(rgb, (self.w // 4, self.h // 4), interpolation=cv2.INTER_AREA)
        s = cv2.subtract(s, (168, 168, 168, 0))
        s = cv2.addWeighted(cv2.GaussianBlur(s, (0, 0), 7 * self.R), 1.0, cv2.GaussianBlur(s, (0, 0), 22 * self.R), 1.1, 0)
        s = cv2.resize(s, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        return cv2.add(rgb, s)

    # ---------------------------------------------------------------- mountain road
    def quad(self, c, pts, paint):
        p = skia.Path()
        p.moveTo(*pts[0])
        for q in pts[1:]:
            p.lineTo(*q)
        p.close()
        c.drawPath(p, paint)

    def strip(self, c, cam, x0, x1, paint, z=0., y0=-6., y1=60.):
        ys = [y0, -3, 0, 3, 5.5, 8, 9, 10.5, 12.5, 15, 19, 26, 40, y1]
        l = [cam.road(x0, y, z)[:2] for y in ys if y >= y0]
        r = [cam.road(x1, y, z)[:2] for y in ys if y >= y0]
        self.quad(c, l + r[::-1], paint)

    def world(self, c, cam, hook):
        b, t, D = self.b, self.t, self.D
        A = skia.Paint(AntiAlias=True)
        k = 1.0 + (cam.fs / 90 - 1) * .12
        hx = cam.fx + cam.curve
        pan = 750 + 170 * bend(b) + 25 * math.sin((b - G.B0) / (G.B1 - G.B0) * 2 * math.pi)
        c.save()
        c.translate(540, cam.hy + 8)
        c.scale(k, k)
        c.drawImageRect(self.sky, skia.Rect.MakeXYWH(-pan, -760, 1500, 760), SMP)
        c.restore()
        # ground: dark hillside, shoulder, asphalt
        c.drawRect(skia.Rect.MakeLTRB(-200, cam.hy + 4, 1300, 2200), skia.Paint(Color=c4((17, 18, 44))))
        self.strip(c, cam, -30, -1.2, skia.Paint(Color=c4((20, 24, 52)), AntiAlias=True))
        sh = skia.GradientShader.MakeLinear([skia.Point(0, cam.hy), skia.Point(0, cam.fy + 120)], [c4((120, 70, 120)), c4((40, 44, 82))])
        self.strip(c, cam, -1.25, 9.25, skia.Paint(Shader=sh, AntiAlias=True))
        # streaming streaks in the asphalt outside the board
        v = speed(b)
        if v > 0.5:
            for j in range(26):
                x = [-.9, -.62, 8.62, 8.9, 2, 4, 6, 3, 5, 1, 7][j % 11] + .25 * self.rn(j, 5)
                y = (self.rn(j, 1) * 40 + D * 1.0) % 40 - 5
                if 0 <= x <= 8 and -.6 < y < 8:
                    continue
                ln = .4 + v * .06
                p0, p1 = cam.road(x, y), cam.road(x, y + ln)
                c.drawLine(p0[0], p0[1], p1[0], p1[1], skia.Paint(Color=c4((170, 180, 230), .30), StrokeWidth=max(1, .035 * p0[2]), AntiAlias=True))
        # centre dashes on the road behind and in front of the board
        for j in range(-3, 12):
            y = j * 4 + D % 4
            for yy0, yy1 in ((y, y + 1.6),):
                if yy1 < -.6 or yy0 > 8:
                    q = [cam.road(3.93, max(yy0, -8))[:2], cam.road(4.07, max(yy0, -8))[:2], cam.road(4.07, yy1)[:2], cam.road(3.93, yy1)[:2]]
                    self.quad(c, q, skia.Paint(Color=c4((235, 235, 245), .85), AntiAlias=True))
        # rumble strips: red / white, moving
        y = -6 + (D % 1.6) - 1.6
        ys = []
        while y < 34:
            ys.append(y); y += .8 if y < 14 else 1.6 if y < 20 else 3.2
        j0 = int(D // 1.6) * 2
        for x0, x1 in ((-.48, -.08), (8.08, 8.48)):
            for j, y in enumerate(ys[:-1]):
                q = [cam.road(x0, y)[:2], cam.road(x1, y)[:2], cam.road(x1, ys[j + 1])[:2], cam.road(x0, ys[j + 1])[:2]]
                self.quad(c, q, skia.Paint(Color=c4((226, 44, 70)) if j % 2 else c4((240, 240, 248)), AntiAlias=True))
        # roadside: trees, lamp posts, rails -- far to near
        items = []
        for side in (-1, 1):
            for j in range(12):
                y = (j * 4.5 + (1.7 if side > 0 else 0) + D) % 54 - 8
                items.append((y, 0, side, int((j * 4.5 + D) // 54) * 13 + j))
            for j in range(5):
                y = (j * 11 + (5.5 if side > 0 else 0) + D) % 55 - 8
                items.append((y, 1, side, j))
            for j in range(27):
                y = (j * 2 + D) % 54 - 8
                items.append((y, 2, side, j))
        if 160 <= b < BREAK + 3 or GO2 <= b < TUN0:     # overhead gantries with chevrons on the faster stretches
            d0 = D - (dist(T(160)) if b < GO2 else dist(T(GO2)))
            for j in range(12):
                y = d0 - 8 - j * 19
                if 8 <= y < 44:
                    items.append((y, 3, 1, j))
        items.sort(key=lambda q: -q[0])
        inside = self.tunnel_y(b)
        for side in (-1, 1):                            # rail bands
            x = -1.35 if side < 0 else 9.35
            for z0, z1, cc in ((.30, .62, (164, 172, 204)), (.30, .40, (98, 106, 150))):
                ys_ = [-6, -2, 2, 5, 8, 9, 10.5, 13, 17, 24, 40]
                a = [cam.road(x, q, z0)[:2] for q in ys_] + [cam.road(x, q, z1)[:2] for q in ys_[::-1]]
                self.quad(c, a, skia.Paint(Color=c4(cc), AntiAlias=True))
        for y, kind, side, sd in items:
            x = -1.35 if side < 0 else 9.35
            if kind == 0 and (inside > 1e8 or y > inside):
                X, Y, s = cam.road(x + side * (1.0 + 1.6 * self.rn(sd, 3)), y)
                hgt = s * (2.4 + 1.6 * self.rn(sd, 9))
                for q, cc in ((1.0, (24, 44, 78)), (.55, (44, 88, 112))):
                    for m in range(3):
                        yb = Y - hgt * (.12 + .26 * m)
                        wd = hgt * (.30 - .07 * m) * q
                        self.quad(c, [(X - wd * (1 if q == 1 else 1.7), yb), (X + (wd if q == 1 else -wd * .1), yb), (X - (0 if q == 1 else wd * .25), yb - hgt * .42)], skia.Paint(Color=c4(cc), AntiAlias=True))
            elif kind == 1 and (inside > 1e8 or y > inside):
                X, Y, s = cam.road(x + side * .25, y)
                tx, ty, _ = cam.road(x - side * .7, y, 4.2)
                ptop = cam.road(x + side * .25, y, 4.2)
                pt = skia.Paint(Color=c4((30, 28, 60)), StrokeWidth=max(1.5, .1 * s), AntiAlias=True, StrokeCap=skia.Paint.kRound_Cap)
                c.drawLine(X, Y, ptop[0], ptop[1], pt); c.drawLine(ptop[0], ptop[1], tx, ty, pt)
                self.light(c, self.g_lamp, tx, ty, s * 1.5, .9)
            elif kind == 3:
                zt = 4.4 + 4.5 * math.exp(-(y - 8) / 1.6)         # it swoops in from above the lens
                p0, p1, q1, q0 = cam.road(-1.7, y), cam.road(-1.7, y, zt), cam.road(9.7, y, zt), cam.road(9.7, y)
                w_ = max(2, .20 * p0[2])
                pt = skia.Paint(Color=c4((58, 58, 108)), StrokeWidth=w_, AntiAlias=True)
                for u_, v_ in ((p0, p1), (p1, q1), (q1, q0)):
                    c.drawLine(u_[0], u_[1], v_[0], v_[1], pt)
                hh = .95 * p0[2]
                x_, wd_ = p1[0] + .12 * (q1[0] - p1[0]), .76 * (q1[0] - p1[0])
                c.drawRect(skia.Rect.MakeXYWH(x_, p1[1] - hh / 2, wd_, hh), skia.Paint(Color=c4((14, 16, 40)), AntiAlias=True))
                n_ = 9
                dr = 1 if sd % 2 else -1
                for m in range(n_):
                    cx_, h_, s_ = x_ + wd_ * (m + .5) / n_, hh * .34, wd_ / n_ * .30
                    lit = (m * dr - int(b * 2)) % 3 == 0
                    q_ = skia.Path(); q_.moveTo(cx_ - s_ * dr, p1[1] - h_); q_.lineTo(cx_ + s_ * .6 * dr, p1[1]); q_.lineTo(cx_ - s_ * dr, p1[1] + h_)
                    c.drawPath(q_, skia.Paint(Color=c4((255, 196, 50) if lit else (150, 96, 40)), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.2, s_ * .7), AntiAlias=True))
            elif kind == 2:
                p0, p1 = cam.road(x, y), cam.road(x, y, .68)
                c.drawLine(p0[0], p0[1], p1[0], p1[1], skia.Paint(Color=c4((52, 54, 96)), StrokeWidth=max(1, .09 * p0[2]), AntiAlias=True))
                if sd % 2 == 0:
                    self.light(c, self.g_amb, p1[0], p1[1] + .16 * p0[2], .24 * p0[2], 1)
        if inside < 1e8:
            self.tunnel(c, cam, inside)

    def tunnel_y(self, b):
        """how far behind us the tunnel mouth is (road units); everything nearer is inside"""
        if TUN0 - 2 <= b < FIN:
            return -9 + (dist(T(b)) - dist(T(TUN0 - 1.2)))
        return 1e9

    def tunnel(self, c, cam, ym):
        """walls + lamps, with the outside world still visible through the mouth"""
        ym = min(ym, 60)

        def arch(y, h=5.4):
            pts = []
            for a in np.linspace(math.pi, 0, 15):
                pts.append(cam.road(4 + 6.4 * math.cos(a), y, h * math.sin(a) ** .8)[:2])
            return pts
        m = arch(ym)
        p = skia.Path(); p.setFillType(skia.PathFillType.kEvenOdd)
        p.addRect(skia.Rect.MakeLTRB(-300, -300, 1400, m[0][1] + 1))
        p.moveTo(*m[0])
        for q in m[1:]:
            p.lineTo(*q)
        p.close()
        c.save()
        o = skia.Path(); o.addRect(skia.Rect.MakeLTRB(-300, -300, 1400, 2300))      # keep the road itself free
        r = [cam.road(-1.35, y)[:2] for y in (-6, 0, 4, 8, 9.5, 12, 16, 24, 40, 60)] + [cam.road(9.35, y)[:2] for y in (60, 40, 24, 16, 12, 9.5, 8, 4, 0, -6)]
        rd = skia.Path(); rd.moveTo(*r[0])
        for q in r[1:]:
            rd.lineTo(*q)
        rd.close()
        c.clipPath(rd, skia.ClipOp.kDifference, True)
        g = skia.GradientShader.MakeRadial(skia.Point(cam.fx + cam.curve, cam.hy), 900, [c4((120, 54, 40)), c4((66, 32, 52)), c4((26, 18, 44))], [0, .4, 1])
        c.drawPath(p, skia.Paint(Shader=g, AntiAlias=True))
        c.drawRect(skia.Rect.MakeLTRB(-300, m[0][1], 1400, 2300), skia.Paint(Shader=g))
        D = self.D
        for j in range(22, -1, -1):                     # ribs and lamps
            y = (j * 2.6 + D) % 57.2 - 6
            if y > ym - .5:
                continue
            a = arch(y)
            pp = skia.Path(); pp.moveTo(*a[0])
            for q in a[1:]:
                pp.lineTo(*q)
            s = cam.road(4, y)[2]
            c.drawPath(pp, skia.Paint(Color=c4((150, 74, 48), .8), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.5, .16 * s), AntiAlias=True))
            for q0, q1 in ((4, 5), (9, 10)):
                c.drawLine(a[q0][0], a[q0][1], a[q1][0], a[q1][1], skia.Paint(Color=c4((255, 214, 140)), StrokeWidth=max(2, .17 * s), AntiAlias=True, StrokeCap=skia.Paint.kRound_Cap))
                self.light(c, self.g_lamp, (a[q0][0] + a[q1][0]) / 2, (a[q0][1] + a[q1][1]) / 2, .9 * s, .8)
        c.restore()

    def light(self, c, img, x, y, r, a=1.0):
        if r < 1 or a <= .01:
            return
        c.drawImageRect(img, skia.Rect.MakeXYWH(x - r, y - r, 2 * r, 2 * r), SMP,
                        skia.Paint(BlendMode=skia.BlendMode.kPlus, Alphaf=min(1, a)))

    # ---------------------------------------------------------------- board plane
    def board(self, c, cam, hook):
        t, b, D = self.t, self.b, self.D
        c.save()
        c.concat(cam.matrix())
        # texture is drawn in board units; its y runs down, ours up
        c.save(); c.translate(0, 8); c.scale(1 / 128, -1 / 128)
        c.drawImage(self.tex, 0, 0, SMP)
        c.restore()
        add = skia.Paint(BlendMode=skia.BlendMode.kPlus, AntiAlias=True)
        # tyre marks stay to the end
        if not hook:
            for r in self.plies:
                if r["pc"].racer is None or t < r["t"] - .3:
                    continue
                x0, y0 = chess.square_file(r["frm"]) + .5, chess.square_rank(r["frm"]) + .5
                x1, y1 = chess.square_file(r["to"]) + .5, chess.square_rank(r["to"]) + .5
                if t < r["t"]:
                    x1, y1 = self.pos(r["pc"], t)[:2]
                for o in (-.24, .24):
                    p = skia.Path(); p.moveTo(x0 + o, y0 - .30)
                    if x0 != x1:
                        p.cubicTo(x0 + o, lerp(y0, y1, .55) - .3, x1 + o, lerp(y0, y1, .45) - .3, x1 + o, y1 - .3)
                    else:
                        p.lineTo(x1 + o, y1 - .3)
                    c.drawPath(p, skia.Paint(Color=c4((12, 12, 28), .55), Style=skia.Paint.kStroke_Style, StrokeWidth=.10, AntiAlias=True))
            # last move squares
            last = None
            for r in self.plies:
                if r["t"] - .02 <= t:
                    last = r
            if last and b < FIN + 1.1:
                col = art.COL[last["pc"].racer] if last["pc"].racer is not None else (255, 210, 120)
                a = .26 + .4 * math.exp(-(t - last["t"]) / .18)
                for sq, k in ((last["frm"], .55), (last["to"], 1)):
                    x, y = chess.square_file(sq), chess.square_rank(sq)
                    c.drawRect(skia.Rect.MakeXYWH(x, y, 1, 1), skia.Paint(Color=c4(col, a * k)))
                if last["check"] is not None:
                    x, y = chess.square_file(last["check"]) + .5, chess.square_rank(last["check"]) + .5
                    a = .85 * (0.55 + .45 * math.cos((t - last["t"]) * 22))
                    sh = skia.GradientShader.MakeRadial(skia.Point(x, y), .95, [c4((255, 30, 50), a), c4((255, 30, 50), 0)])
                    c.drawCircle(x, y, .95, skia.Paint(Shader=sh, AntiAlias=True))
        # asphalt speed streaks across the board, very light
        v = speed(b)
        if v > 1:
            for j in range(34):
                x = self.rn(j, 2) * 8
                y = (self.rn(j, 7) * 12 + D) % 12 - 2
                ln = .25 + v * .03
                a = min(.17, .012 * v) * min(1, max(0, 8 - y))
                y2 = min(y + ln, 8)
                if y < 8:
                    c.drawLine(x, max(y, -.5), x, y2, skia.Paint(Color=c4((230, 236, 255), a), StrokeWidth=.03, AntiAlias=True))
            # light of every passing lamp post sweeps over the road
            amp = .17 if TUN0 <= b < FIN else .12
            stp = 2.6 if TUN0 <= b < FIN else 5.5
            for j in range(-1, 5):
                y = j * stp + D % stp
                if -3 < y < 10:
                    sh = skia.GradientShader.MakeLinear([skia.Point(0, y - 1.1), skia.Point(0, y + 1.1)],
                                                        [c4((255, 150, 60), 0), c4((255, 150, 60), amp), c4((255, 150, 60), 0)])
                    c.save(); c.clipRect(skia.Rect.MakeLTRB(-1.3, max(y - 1.1, -.62), 9.3, min(8, y + 1.1)))
                    c.drawPaint(skia.Paint(Shader=sh, BlendMode=skia.BlendMode.kPlus)); c.restore()
        # headlight cones and tail-light trails of the racers
        for i, (x, y, p, on, st) in enumerate(self.racers(hook)):
            col = art.COL[i]
            if on > .01:
                f = on * (.92 + .08 * math.sin(t * 60 + i * 2))
                far = 3.0 if hook or b >= GO2 else 2.1
                for o in (-.24, .24):
                    sh = skia.GradientShader.MakeRadial(skia.Point(x + o, y - .4), far, [c4((255, 232, 170), (.40 if hook else .24) * f), c4((255, 220, 150), (.15 if hook else .09) * f), c4((255, 210, 140), 0)], [0, .4, 1])
                    q = skia.Path(); q.moveTo(x + o - .08, y - .38); q.lineTo(x + o + .08, y - .38)
                    q.lineTo(x + o + .13 * far * 1.5 + .05, y - .4 - far); q.lineTo(x + o - .13 * far * 1.5 - .05, y - .4 - far); q.close()
                    c.save(); c.clipRect(skia.Rect.MakeLTRB(-1.2, -3, 9.2, 8))
                    c.drawPath(q, skia.Paint(Shader=sh, BlendMode=skia.BlendMode.kPlus, AntiAlias=True)); c.restore()
                # idle tail light ribbon behind the car, longer when the road is fast
                ln = .35 + .045 * v
                self.ribbon(c, x, y - .1, x, min(8, y - .1 + ln), col, .55 * on)
            if not hook:
                for r in self.plies:                    # the path just driven glows
                    if r["pc"] is not p:
                        continue
                    age = t - r["t"]
                    td = self.travel(r["n"], p)
                    if -td < age < 1.7:
                        x0, y0 = chess.square_file(r["frm"]) + .5, chess.square_rank(r["frm"]) + .5
                        xx, yy = (x, y) if age < 0 else (chess.square_file(r["to"]) + .5, chess.square_rank(r["to"]) + .5)
                        self.ribbon(c, xx, yy - .1, x0, y0 - .1, col, 1.0 * (1 - cl(age / 1.7)) ** 1.5, True)
        c.restore()

    def ribbon(self, c, x0, y0, x1, y1, col, a, wide=False):
        """two parallel light trails from the car (x0, y0) back to (x1, y1)"""
        if abs(x0 - x1) + abs(y0 - y1) < .03:
            return
        for o in (-.27, .27):
            for w, k, cc in ((.26, .30, col), (.10, .85, col), (.035, .8, (255, 255, 255))):
                sh = skia.GradientShader.MakeLinear([skia.Point(x0 + o, y0), skia.Point(x1 + o, y1)], [c4(cc, a * k), c4(cc, a * k * (.25 if wide else 0))])
                c.drawLine(x0 + o, y0, x1 + o, y1, skia.Paint(Shader=sh, StrokeWidth=w, AntiAlias=True, StrokeCap=skia.Paint.kRound_Cap if wide else skia.Paint.kButt_Cap, BlendMode=skia.BlendMode.kPlus))

    def racers(self, hook):
        """[(x, y, piece, engine 0..1, state)] for the d-, e- and f-racer"""
        out = []
        t, b = self.t, self.b
        for i in range(3):
            p = next(q for q in self.pieces if q.racer == i)
            if hook:
                if b >= LOOP:
                    on = 0.
                else:                                   # lamps on from the first frame, a stutter like a starter motor
                    on = 1.0
                x, y = 3.5 + i, 1.5
                out.append((x, y, p, on, None))
                continue
            s = self.pos(p, t)
            on = ss((t - p.on) / .12)
            if BREAK <= b < GO2 - .5:
                on *= .45 + .25 * math.sin(t * 9)
            if b >= LOOP - 2.4:
                on *= 1 - ss((b - LOOP + 2.4) / 1.6)
            out.append((s[0], s[1], p, on, s))
        return out

    # ---------------------------------------------------------------- pieces
    def actors(self, c, cam, hook, photo):
        t, b = self.t, self.b
        lst = []
        rc = self.racers(hook)
        if hook:
            for (x, y, p, on, st) in rc:
                lst.append((y, x, y, p, None, on, st))
            lst.append((3.2, 4.5 + .03 * math.sin(t * 2), 3.2, "wQ", None, 0, None))
        else:
            for p in self.pieces:
                if p.dead and t >= p.dead[0] + 1.0:
                    continue
                if p.dead and t >= p.dead[0] - .03:
                    x, y = self.pos(p, p.dead[0] - 1e-4)[:2]
                    lst.append((-50, x, y, p, t - p.dead[0] + .03, 0, None))
                    continue
                if p.racer is not None and p.dead is None:
                    x, y, _, on, st = rc[p.racer]
                    lst.append((y, x, y, p, None, on, st))
                else:
                    s = self.pos(p, t)
                    y = s[1] + (.02 if s[2] is not None else 0)
                    lst.append((s[1] - (.3 if s[2] is not None else 0), s[0], s[1], p, None, 0, s))
        lst.sort(key=lambda q: -q[0])
        c.save()
        c.concat(cam.matrix())
        for q in lst:                                    # soft contact shadows on the road
            if q[4] is None:
                sh = skia.GradientShader.MakeRadial(skia.Point(q[1] + .03, q[2] - .30), .46, [c4((4, 4, 18), .62), c4((4, 4, 18), .45), c4((4, 4, 18), 0)], [0, .55, 1])
                c.drawCircle(q[1] + .03, q[2] - .30, .46, skia.Paint(Shader=sh, AntiAlias=True))
        c.restore()
        intro = cl((b - GO1) / 1.6) if not hook else 1
        if photo and b < CARD + .6:                     # photo-finish line across the three bumpers
            q0, q1 = cam.proj(-1.2, 1.04), cam.proj(9.2, 1.04)
            u = out3((b - FIN - 1.3) / 2.2)
            xe = lerp(q0[0], q1[0], u)
            for w_, a_ in ((16, .35), (5, 1.)):
                c.drawLine(q0[0], q0[1], xe, q0[1], skia.Paint(Color=c4((255, 40, 60), a_ * (1 - ss((b - CARD) / .6))), StrokeWidth=w_, AntiAlias=True))
        for key, x, y, p, dead, on, st in lst:
            if dead is None:
                for r in ([] if hook else self.plies[:]):
                    if r["pc"] is p and p.racer is not None and -.45 < t - r["t"] < .9:
                        self.smoke(c, cam, r, t)
            self.piece(c, cam, x, y, p, dead, on, st, hook, photo, intro)
        if not hook:
            for r in self.plies:
                if r["cap"] and -.02 < t - r["t"] < .75:
                    self.sparks(c, cam, r, t - r["t"])
                if r["castle"] is None and r["pc"].racer is not None and 0 <= t - r["t"] < .4:
                    x, y = chess.square_file(r["to"]) + .5, chess.square_rank(r["to"]) + .5
                    X, Y, s = cam.proj(x, y)
                    u = (t - r["t"]) / .4
                    c.drawOval(skia.Rect.MakeLTRB(X - s * (.5 + u * .9), Y - s * (.42 + u * .75), X + s * (.5 + u * .9), Y + s * (.42 + u * .75)),
                               skia.Paint(Color=c4(art.COL[p_i(r)], .9 * (1 - u) ** 2), Style=skia.Paint.kStroke_Style, StrokeWidth=9 * (1 - u) + 1, AntiAlias=True, BlendMode=skia.BlendMode.kPlus))

    def piece(self, c, cam, x, y, p, dead, on, st, hook, photo, intro=1):
        t, b = self.t, self.b
        i = None if isinstance(p, str) else p.racer
        rac = i is not None
        img = self.rac[i] if rac else self.spr[p if isinstance(p, str) else p.key]
        z, rot, sc, sqx = 0., 0., 1.12, 1.
        if rac:
            sc = 1.14
        if p == "wQ":
            sc = 1.9
        X, Y, s = cam.proj(x, y - .40, 0)
        alpha = 1.
        if intro < 1 and not rac:                       # traffic drives on while the camera lifts
            alpha = ss(intro * 1.6 - .1 * (abs(x - 4)))
        if dead is not None:                            # shoved off the road, over the rail
            sd = 1 if (x > 4 or (x == 4 and p.idx % 2)) else -1
            quiet = p.dead[1] == 45
            u = dead
            X += sd * u * (560 if not quiet else 430) + 0
            Y += -760 * u + 1500 * u * u
            rot = sd * 540 * u
            sc *= 1 + .35 * u
            alpha = 1 - ss((u - .55) / .45)
        elif st is not None:
            if st[2] is not None:                       # moving
                u, d = st[2], st[4]
                bell = math.sin(math.pi * u)
                if rac:
                    rot = -d[0] * 22 * math.sin(math.pi * u ** .7) * 1.0
                    sqx = 1 + .05 * bell
                    if u < .25 and d[0] == 0:
                        rot += 2.5 * math.sin(t * 90)
                else:
                    ln = min(1.6, math.hypot(*d) * .25)
                    rot = cl(d[0], -2, 2) * 4.5 * math.sin(2 * math.pi * u)
                    Y -= s * .10 * bell * ln
                    sc *= 1 + .05 * bell
            elif st[5]:
                a = t - st[5]
                if a < .5 and st[3]:                    # suspension settles
                    q = math.exp(-a / .09)
                    if rac:
                        d = self.plies[st[3] - 1]
                        dx = chess.square_file(d["to"]) - chess.square_file(d["frm"])
                        rot = dx * 13 * math.exp(-a / .13) * math.cos(a * 26)
                        sqx = 1 + .10 * q
                        sc *= 1 + .16 * q
                    else:
                        sqx = 1 + .05 * q
        if rac and on > 0 and not photo:                # engine shake
            Y += on * (1.6 if b < GO2 else 2.4) * math.sin(t * 97 + i * 2)
            X += on * .8 * math.sin(t * 121 + i)
        if not rac and not isinstance(p, str) and dead is None:
            for r in self.plies:                        # a checked king flinches
                if r["check"] is not None and 0 < t - r["t"] < .5 and p.kind == "K" and self.pos(p, t)[3] != r["n"] and p.color != r["pc"].color:
                    X += 7 * math.sin(t * 95) * (1 - (t - r["t"]) / .5)
        w = s * sc
        c.save()
        c.translate(X, Y)
        if rot:
            c.translate(0, -.42 * w); c.rotate(rot); c.translate(0, .42 * w)
        c.scale(sqx, 2 - sqx)
        paint = skia.Paint(Alphaf=alpha, AntiAlias=True)
        if photo and not rac:
            paint.setColorFilter(self.gray)
        base = .985 if rac else .93
        c.drawImageRect(img, skia.Rect.MakeXYWH(-w / 2, -w * base, w, w), SMP, paint)
        if rac and on > .02:
            for (lx, ly) in art.LAMPS:
                gx, gy = (lx - .5) * w, (ly - base) * w
                k = (1.35 if hook else 1.0) * (1 + .5 * (math.exp(-max(0, t - p.on) / .15) if t > p.on and not hook else 0))
                self.light(c, self.g_warm, gx, gy, w * .27 * k, on)
        if not rac and dead is None and (p == "wQ" or (not isinstance(p, str) and p.key in ("wQ", "wR"))) and not photo:
            f = .9 if math.floor(b) % 2 == 0 else .12   # hazard lights
            for lx in (.30, .70):
                self.light(c, self.g_amb, (lx - .5) * w, (.83 - base) * w, w * .12, f)
        c.restore()

    def smoke(self, c, cam, r, t):
        """flat cel puffs behind the tyres"""
        n, p = r["n"], r["pc"]
        td = self.travel(n, p)
        big = 1.35 if n in (46, 54, 66, 72, 74) else 1.0
        P = []
        for j in range(12):
            tb = r["t"] - td + td * (j / 12) * .9
            a = t - tb
            if a < 0 or a > .62:
                continue
            x, y = self.pos(p, tb)[:2]
            sd = -1 if j % 2 else 1
            x += sd * (.30 + .5 * a) + .12 * (self.rn(n, j) - .5)
            y += .05 + .5 * a * self.rn(n, j, 2)
            X, Y, s = cam.proj(x, y - .30, .12 + .5 * a)
            rad = s * (.09 + .20 * out3(a / .5)) * big * (.7 + .6 * self.rn(n, j, 4))
            P.append((X, Y, rad, 1 - ss((a - .25) / .37)))
        for X, Y, q, a in P:
            c.drawCircle(X + q * .10, Y + q * .14, q, skia.Paint(Color=c4((92, 96, 150), .85 * a), AntiAlias=True))
        for X, Y, q, a in P:
            c.drawCircle(X, Y, q * .84, skia.Paint(Color=c4((176, 184, 222), .92 * a), AntiAlias=True))

    def sparks(self, c, cam, r, a):
        n = r["n"]
        x, y = chess.square_file(r["to"]) + .5, chess.square_rank(r["to"]) + .5
        X, Y, s = cam.proj(x, y, .25)
        a = max(0, a)
        k = 1.5 if r["pc"].racer is not None or n in (72, 73) else 1.0
        for j in range(int(18 * k)):
            an = 2 * math.pi * self.rn(n, j, 1)
            v = s * (2.2 + 4.2 * self.rn(n, j, 2)) * k
            life = .25 + .4 * self.rn(n, j, 3)
            if a > life:
                continue
            f = lambda q: (X + math.cos(an) * v * q * (1 - .5 * q), Y + math.sin(an) * v * q * (1 - .5 * q) * .8 - s * 1.2 * q + 5.5 * s * q * q)
            p1, p0 = f(a), f(max(0, a - .045))
            u = 1 - a / life
            c.drawLine(p0[0], p0[1], p1[0], p1[1], skia.Paint(Color=c4((255, 150 + 90 * u, 60 + 150 * u), min(1, 2 * u)), StrokeWidth=2 + 5 * u, StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True, BlendMode=skia.BlendMode.kPlus))
        if a < .2:
            self.light(c, self.g_lamp, X, Y, s * (1.0 - 2.5 * a) * k, .8 * (1 - a / .2))

    # ---------------------------------------------------------------- screen effects under the HUD
    def overlay(self, c, cam, hook, photo):
        t, b = self.t, self.b
        if BREAK <= b < GO2:                            # engine cut: everything goes dark and blue
            a = .42 * ss((b - BREAK - .3) / 1.2)
            c.drawRect(skia.Rect.MakeWH(W, H), skia.Paint(Color=c4((8, 8, 40), a)))
        # anime speed lines from the edges
        amt = .0
        for at, am, d in ((GO1, 1., 2.2), (GO2, 1., 5), (230, .5, 1.5), (244, .8, 2), (248, .45, 1.5), (256, .7, 2), (268, .8, 2), (276, .7, 2), (280, .8, 2.5), (FIN, 1, 1.2)):
            amt = max(amt, am * pulse(b, at, d))
        if GO2 <= b < FIN:
            amt = max(amt, .16)
        if amt > .03 and not photo:
            cx, cy = cam.fx + cam.curve * .4, cam.hy + 160
            sd = int(t * 15)
            pa = skia.Path()
            for j in range(int(60 * min(1, amt + .25))):
                an = 2 * math.pi * self.rn(sd, j)
                wd = .006 + .016 * self.rn(sd, j, 1)
                r0 = 760 + 420 * self.rn(sd, j, 2) + 260 * (1 - amt)
                x0, y0 = cx + math.cos(an) * r0, cy + math.sin(an) * r0 * 1.35
                xa, ya = cx + math.cos(an - wd) * 2400, cy + math.sin(an - wd) * 2400 * 1.35
                xb, yb = cx + math.cos(an + wd) * 2400, cy + math.sin(an + wd) * 2400 * 1.35
                pa.moveTo(x0, y0); pa.lineTo(xa, ya); pa.lineTo(xb, yb); pa.close()
            c.drawPath(pa, skia.Paint(Color=c4((255, 255, 255), (.10 + .42 * amt)), AntiAlias=True))
        # vignette bottom for the dash
        if not hook and b < LOOP - 2.4:
            g = skia.GradientShader.MakeLinear([skia.Point(0, 1380), skia.Point(0, 1560)], [c4((6, 6, 20), 0), c4((6, 6, 20), .86)])
            c.drawRect(skia.Rect.MakeLTRB(0, 1380, W, H), skia.Paint(Shader=g))
        g = skia.GradientShader.MakeLinear([skia.Point(0, 0), skia.Point(0, 420)], [c4((6, 6, 26), .45), c4((6, 6, 26), 0)])
        c.drawRect(skia.Rect.MakeLTRB(0, 0, W, 420), skia.Paint(Shader=g))
        fl = 0.
        for at, am in ((GO1, .48), (GO2, .26), (244, .10), (268, .10), (280, .16), (FIN, .36)):
            fl = max(fl, am * pulse(b, at, .36))
        if fl > .02:
            c.drawRect(skia.Rect.MakeWH(W, H), skia.Paint(Color=c4((255 * min(1, fl * 1.1), 240 * min(1, fl), 225 * min(1, fl)), 1), BlendMode=skia.BlendMode.kPlus))


def p_i(r):
    return r["pc"].racer
