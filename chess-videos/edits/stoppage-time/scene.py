"""stoppage-time: the match.  Flat view = straight down on the pitch (the board), low views in low.py.  Everything is one 3D stadium."""
import math
import sys
from pathlib import Path

import chess
import cv2
import numpy as np
import skia

import fast as F
import look as K
import plan as P
import stadium as S
from fast import Layer, finish, put, surface
from letters import Type
from look import BLUE, COLD, ICE
from plan import T
from stadium import H, SQ, UP, W, Cam

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from photo_set import cutout, sticker                   # noqa: E402

cv2.setNumThreads(1)
ART = P.ROOT / "build/edits/stoppage-time/art"
BX, BY, HC = 540.0, 1066.0, 11.0                        # the board's middle on screen, height of the flat camera (squares)
PSC = 1.09
CMP = dict(compact=True, view=1.25, aim=.52, pitch=14, lens=160)
KIND = {1: "pawn", 2: "knight", 3: "bishop", 4: "rook", 5: "queen", 6: "king"}


def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def lerp(a, b, k):
    return a + (b - a) * k


def whip(p, a=.34, m=.5):
    p = clamp(p)
    if p < a:
        return m * (p / a) ** 3
    k = 3 * m / (a * (1 - m))
    r = (1 - m) * math.exp(-k * (1 - a))
    return 1 - ((1 - m) * math.exp(-k * (p - a)) - r * (p - a) / (1 - a))


def noise1(t, seed=0):
    i = math.floor(t)
    f = t - i
    f = f * f * (3 - 2 * f)

    def h(n):
        x = math.sin((n + seed * 57.31) * 127.1) * 43758.5453
        return (x - math.floor(x)) * 2 - 1
    return h(i) * (1 - f) + h(i + 1) * f


def pulse(t, t0, tau):
    return math.exp(-(t - t0) / tau) if t >= t0 else 0.0


S_ = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kNearest)


def img(a):
    return skia.Image.fromarray(F.premul(a).copy(order="C"), alphaType=skia.kPremul_AlphaType).withDefaultMipmaps()


class Sprite:
    def __init__(s, a, anchor, unit):
        s.a, s.im, s.ax, s.ay, s.unit = a, img(a), anchor[0], anchor[1], unit

    def draw(s, c, x, y, unit, rot=0.0, paint=None, pivot=0.0, sx=1.0):
        k = unit / s.unit
        c.save()
        c.translate(x, y - pivot * unit)
        if rot:
            c.rotate(rot)
        c.translate(0, pivot * unit)
        c.scale(k * sx, k)
        c.drawImage(s.im, -s.ax, -s.ay, S_, paint)
        c.restore()


def night(kind, white):
    """a piece under floodlights: white with an electric blue rim, black with a cold white one, four shadows like in every night match"""
    kw = dict(size=520, yaw=18 if kind == "knight" else 0, spp=96, contrast=.65, meta=True, **CMP)
    im, m = cutout(kind, "white" if white else "black", light="studio", gain=1.62 if white else 1.15, **kw)
    v = im[..., 0].astype(np.float32)
    al = im[..., 3].astype(np.float32) / 255
    d = cv2.distanceTransform((al > .5).astype(np.uint8), cv2.DIST_L2, 5)
    u = m["unit"]
    g = u / SQ
    Y = np.linspace(-1, 1, im.shape[0], dtype=np.float32)[:, None]
    if white:
        e = np.exp(-(d / (4.6 * g)) ** 2) * .95                                       # light that eats into the edge
        rgb = v[..., None] * np.array([.95, .98, 1.02], np.float32)
        rgb = rgb * (1 - e[..., None]) + np.array([48, 128, 255], np.float32) * e[..., None] * 1.05
        wd, col = 2.4, (34, 110, 255)
    else:
        r = cutout(kind, "black", light="rim", gain=1.0, **{k: x for k, x in kw.items() if k != "meta"})[..., 0].astype(np.float32)
        w = np.clip(np.maximum(v * .80, r * 1.0) + 5, 0, 255)
        rgb = w[..., None] * np.array([.90, .96, 1.06], np.float32)
        wd, col = 2.5, (206, 220, 240)
    o = sticker(np.dstack([np.clip(rgb, 0, 255), al * 255]).astype(np.uint8), wd * g, col, soft=1.5)
    q = math.ceil(wd * g) + 3
    s = Sprite(o, (m["base"][0] + q, m["base"][1] + q + .045 * u), u)
    # shadows and rim glow
    a = o[..., 3].astype(np.float32)
    b = int(.8 * u)
    a = cv2.copyMakeBorder(a, b, b, b, b, cv2.BORDER_CONSTANT)
    h, w_ = a.shape
    by, bx = s.ay + b, s.ax + b
    sh = np.zeros((h, w_), np.float32)
    for sx, sy, k in ((.62, .34, .50), (-.62, .34, .50), (.55, -.30, .34), (-.55, -.30, .34)):
        M = np.float32([[1, -sx, sx * by], [0, -sy, by * (1 + sy)]]) if sy > 0 else np.float32([[1, -sx, sx * by], [0, -sy, by * (1 + sy)]])
        sh = 1 - (1 - sh) * (1 - k * cv2.GaussianBlur(cv2.warpAffine(a, M, (w_, h)), (0, 0), .030 * u) / 255)
    foot = np.zeros((h, w_), np.float32)
    cv2.ellipse(foot, (int(bx), int(by - .05 * u)), (int(.40 * u), int(.13 * u)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    sh = np.maximum(sh, .75 * cv2.GaussianBlur(foot, (0, 0), .035 * u))
    z = np.zeros((h, w_, 4), np.uint8)
    z[..., 3] = np.clip(sh, 0, 1) * 255
    s.shadow = Sprite(z, (bx, by), u)
    gl = np.clip(cv2.GaussianBlur(a, (0, 0), .055 * u) * 1.25 - a * .2, 0, 255) / 255 * .5 + cv2.GaussianBlur(a, (0, 0), .15 * u) / 255 * .5
    c = np.array([30, 104, 255] if white else [120, 140, 170], np.float32) * (1.0 if white else .32)
    s.glow = Layer(np.dstack([np.clip(gl[..., None] * c, 0, 255), np.full((h, w_), 255)]).astype(np.uint8), True, 4)
    s.gax, s.gay = bx, by
    return s


class Stage:
    def __init__(s, R=1.0):
        s.R = R
        s.pcs, s.plies, s.final = P.load()
        s.type = Type()
        s.sp = {(k, w): night(n, w) for k, n in KIND.items() for w in (True, False)}
        p = S.pitch()
        s.grass = Layer(np.dstack([p, np.full(p.shape[:2], 255, np.uint8)]), True, 5)
        s.seats = S.seats()
        s.ring = S.ring_board()
        s.lamps = S.lamps()
        s.surf, s.layers = {}, {}
        s.film()
        import low
        s.low = low.Low(s)

    # ------------------------------------------------------------ flat camera
    # beats: start, there, leave, back; zoom, focus file, rank, screen x, y, turn
    DIVES = [
        (110.35, 111, 113.0, 113.8, 1.62, 3.6, 1.2, 540, 1190, 2.2),       # 25.Rdd1
        (123.45, 124, 124.7, 125.3, 1.66, 6.2, 1.8, 540, 1185, -2.0),      # 31...Bxg2+
        (125.45, 126, 126.6, 127.2, 1.60, 4.3, 1.5, 540, 1180, 2.2),       # 32...Rc2+
        (127.45, 128, 128.9, 129.5, 1.34, 5.2, 1.8, 540, 1165, -2.6),      # 33...Qf4
        (115.3, 116, 116.8, 117.5, 1.42, 4.9, 2.6, 540, 1090, 2.0),        # 28...Qd4+
        (133.35, 133.9, 134.5, 135.0, 1.22, 4.4, 6.3, 540, 960, 1.6),      # 34.Re8+
        (135.5, 135.95, 136.4, 136.9, 1.30, 5.2, 6.9, 540, 930, -1.8),     # 35.Rxf8+
        (137.45, 137.95, 138.7, 139.5, 1.16, 3.9, 4.6, 540, 1080, 1.8),    # 36.Nf5+
        (140.4, 140.95, 142.6, 143.0, 1.85, 5.9, 7.1, 540, 1010, -2.4),    # 37.Qf8+
        (149.75, 150.2, 152.8, 153.05, 1.90, 6.1, 6.9, 540, 1150, 1.5),    # the king of g8 falls
        (152.9, 153.3, 156.5, 156.6, 1.10, 3.95, 3.0, 540, 1150, -1.2),    # he stands there
    ]

    def cam(s, t):
        lz, fx, fy, ax, ay, turn = 0.0, 4.0, 4.0, BX, BY, 0.0
        b = P.B_IN + t / P.BEAT
        if b < 82:                                      # kick-off: from high above the stadium down to the pitch
            k = 1 - whip((b - 79.6) / 2.4, .30, .5)
            lz, ay, turn = lerp(0, math.log(.60), k), lerp(BY, 1040, k), 9 * k
        if 145.5 <= b < 149.6:                          # the stands jump, the picture with them
            e = (b - 145.5) % 1 if b < 146 else (b - 146) % 1
            ay += 7 * math.exp(-e * P.BEAT / .07) * math.cos(e * 26)
            lz += .030 * smooth((b - 146) / 3.6)
        if 145.5 <= b < 148:                            # after the goal: the picture settles
            k = 1 - whip((b - 145.4) / 1.6, .1, .3)
            lz = -.10 * k
        k = smooth((b - 82) / 1.5) * (1 - smooth((b - 127) / 1)) + .8 * smooth((b - 134) / .5) * (1 - smooth((b - 140) / 1))
        if k > 0:                                       # like the camera of a broadcast: it leans after the light
            q = [s.ball(t - .09 * i) for i in range(6)]
            fx += k * .085 * (sum(e[0] for e in q) / 6 / SQ - 4)
            fy += k * .050 * (4 - sum(e[1] for e in q) / 6 / SQ)
        for a, b_, c, d, zz, f, r, x, y, tn in s.DIVES:
            a, b_, c, d = T(a), T(b_), T(c), T(d)
            if a <= t <= d:
                k = whip((t - a) / (b_ - a), .5, .5) if t < b_ else 1 - whip((t - c) / (d - c), .36, .5) if t > c else 1.0
                z2 = zz * (1 + .06 * clamp((t - a) / (c - a)))
                fx, fy, ax, ay = lerp(fx, f, k), lerp(fy, r, k), lerp(ax, x, k), lerp(ay, y, k)
                lz, turn = lerp(lz, math.log(z2), k), lerp(turn, tn, k)
        z = math.exp(lz) * (1 + .010 * noise1(t * .5, 1))
        ax += 8 * noise1(t * .55, 2)
        ay += 7 * noise1(t * .5, 6)
        rot = turn + .6 * noise1(t * .45, 7)
        if 82 <= b < 110.4:                             # the picture leans into the bar and swings back
            q = math.floor((b - 80) / 4)
            e = (b - 80) / 4 - q
            rot += (1.5 if q % 2 else -1.5) * math.exp(-e * 4.5)
            z *= 1 + .022 * math.exp(-e * 6)
        for r in s.plies:
            d = t - r["t"]
            if 0 <= d < .6 and t < T(P.RESIGN - .5):
                a = 3.0 if r["i"] in (65, 72, 74) else 1.8 if r["check"] or r["cap"] else .8
                ay += 8 * a * math.exp(-d / .055) * math.cos(d * 62)
                rot += .3 * a * math.exp(-d / .08) * math.sin(d * 50) * (1 if r["i"] % 2 else -1)
                z *= 1 + .014 * a * math.exp(-d / .10)
        for x, a in ((150, 1.6), (150.85, 1.9), (152, 1.0)):                        # the whistle, the king on the ground, the bass
            d = t - T(x)
            if 0 <= d < .5:
                ay += 8 * a * math.exp(-d / .055) * math.cos(d * 62)
                z *= 1 + .014 * a * math.exp(-d / .10)
        return z, fx, fy, ax, ay, rot

    # ------------------------------------------------------------ time
    def game(s, t):
        """film time -> time on the board.  He resigned after 37.Qf8+: before "black resigned" the two moves that were not played run back"""
        a, b, w = T(P.RESIGN - .42), T(P.RESIGN - .02), T(P.LAND[72]) + math.pi / 64       # the queen has just come to rest, nobody has taken her
        if t < a:
            return t
        if T(P.END) <= t < T(P.LAST) + .2:              # once more from 25.Rdd1 to 37.Qf8+, about ten moves a second
            q = clamp((t - T(P.END + .15)) / (T(P.LAST - .35) - T(P.END + .15)))
            i = 48 + 24.6 * q
            j = int(i)
            return lerp(s.plies[j]["t"], s.plies[min(j + 1, 73)]["t"], i - j) - (.02 if j < 72 else -.12) if j < 72 else w
        return lerp(T(144.05), w, smooth((t - a) / (b - a))) if t < b else w

    @staticmethod
    def frozen(t):
        return T(P.FREEZE) + .034 <= t < T(P.PLAY)

    def hush(s, t):
        """1 = the stadium holds its breath"""
        return smooth((t - T(141) - .03) / .16) * (1 - smooth((t - T(P.DROP)) / .03)) * (t < T(P.DROP) + .05)

    def flat(s, t):
        z, fx, fy, ax, ay, rot = s.cam(t)
        c = Cam((fx, fy, HC / z), flat=True, f=SQ * HC, centre=(ax, ay), roll=-rot)
        m = skia.Matrix()                               # board px (118 per square, origin a8 corner) -> screen
        m.postTranslate(-fx * SQ, -(8 - fy) * SQ)
        m.postScale(z, z)
        m.postRotate(rot)
        m.postTranslate(ax, ay)
        return c, m, z, rot

    @staticmethod
    def foot(sq):
        return (chess.square_file(sq) + .5) * SQ, (8 - chess.square_rank(sq)) * SQ - .135 * SQ

    # ------------------------------------------------------------ pieces and the ball of light
    def move_time(s, r):
        return {61: .24, 63: .26, 65: .28, 66: .30, 68: .20, 70: .46, 72: .34, 73: .24, 74: 1.0}.get(r["i"], .24 if r["pc"].pt == 2 else .20)

    def piece_at(s, p, t):
        """board px, lift, turn, scale"""
        if p.dead and t >= p.dead[0] - .012:
            return None
        x, y = s.foot(p.path[0][1])
        lift = rot = 0.0
        sc = 1.0
        for (ta, sa, _), (tb, sb, i) in zip(p.path[:-1], p.path[1:]):
            if t >= tb:
                x, y = s.foot(sb)
                d = t - tb
                if d < .7:
                    dx = chess.square_file(sb) - chess.square_file(sa)
                    rot = -6.0 * (1 if dx >= 0 else -1) * math.exp(-d / .12) * math.cos(d * 32)
                continue
            r = s.plies[i]
            D = s.move_time(r)
            if t > tb - D:
                k = (t - (tb - D)) / D
                e = clamp(k) ** 1.8
                (x0, y0), (x1, y1) = s.foot(sa), s.foot(sb)
                x, y = lerp(x0, x1, e), lerp(y0, y1, e)
                h = math.sin(math.pi * clamp(e))
                kn = p.pt == 2
                lift = h * (1.8 if kn else .5)
                y -= h * SQ * (.60 if kn else .04)
                if i == 70:                             # the jump that opens two lanes
                    y -= .5 * h * SQ
                    sc = 1 + .8 * h
                rot = clamp((x1 - x0) / SQ, -2.5, 2.5) * 6 * math.sin(math.pi * clamp(k) ** .8)
            break
        return x, y, lift, rot, sc

    def ball(s, t):
        """board px, height, strength.  A pass flies to the piece that moves next and goes with it"""
        prev = None
        for r in s.plies:
            if t < r["t"]:
                D = s.move_time(r)
                ts = r["t"] - D
                bx, by = s.foot(r["frm"])
                if t >= ts:
                    a = s.piece_at(r["pc"], t)
                    x1, y1 = s.foot(r["to"])
                    q = math.hypot(x1 - bx, y1 - by) or 1
                    return a[0] + (x1 - bx) / q * 30, a[1] - 14 * a[2] + (y1 - by) / q * 22 - 4, a[2] * 14, 1.0
                if prev is None:
                    return 4 * SQ, 4 * SQ, 0, 1.0
                x0, y0 = s.foot(prev["to"])
                x0, y0 = x0 + 30, y0 - 2
                F_ = min(.24, max(.08, ts - prev["t"] - .03))
                k = clamp((t - (ts - F_)) / F_)
                e = 1 - (1 - k) ** 1.6
                L = math.hypot(bx - x0, by - y0)
                h = math.sin(math.pi * e) * min(120, L * .22)
                return lerp(x0, bx + 20, e), lerp(y0, by - 4, e), h, 1.0
            prev = r
        x, y = s.foot(prev["to"])
        return x + 30, y - 2, 0, 1.0

    # ------------------------------------------------------------ drawing: flat view
    def bg_flat(s, buf, cam, t, on=1.0):
        """stands, seen from high above the pitch"""
        k = buf.shape[1] / W
        Pp, sz, br, ph, li = s.seats
        q, d = cam.px(Pp)
        r = sz * .066 * cam.f / np.maximum(d, .1)
        ok = (d > .5) & (q[:, 0] > -40) & (q[:, 0] < W + 40) & (q[:, 1] > -40) & (q[:, 1] < H + 40)
        q, r2, b2, p2, l2, P2 = q[ok], r[ok], br[ok], ph[ok], li[ok], Pp[ok]
        c0, _ = cam.px([[4, 4, 0]])
        v = c0 - q
        v = v / np.maximum(1, np.linalg.norm(v, axis=1, keepdims=True))
        o = np.argsort(P2[:, 2])
        jump = np.zeros(len(q))
        ex = s.excite(t)
        if ex > 0:
            jump = ex * np.abs(np.sin(t * 9 + p2 * 6.3)) * r2 * .8
        a = np.zeros(buf.shape[:2] + (3,), np.float32)
        a[:] = (3, 5, 10)
        fall = .55 + .45 * np.clip(1.6 - P2[:, 2] * .28, 0, 1)
        S.heads(a, (q[o, 0] - v[o, 0] * r2[o] * .55) * k, (q[o, 1] - v[o, 1] * r2[o] * .55 - jump[o]) * k, r2[o] * 1.5 * k, v[o, 0], v[o, 1], (b2 * fall)[o] * 52 * (.25 + .75 * on), np.array([.60, .78, 1.08]))      # shoulders
        S.heads(a, q[o, 0] * k, (q[o, 1] - jump[o]) * k, r2[o] * k, v[o, 0], v[o, 1], (b2 * fall)[o] * 150 * (.25 + .75 * on), np.array([.66, .80, 1.02]))
        E = np.zeros((buf.shape[0] // 4, buf.shape[1] // 4, 3), np.float32)
        lit = l2 < .085 + .40 * ex
        tw = .35 + .65 * np.abs(np.sin(t * (1.2 + 3 * p2) + p2 * 40)) ** 2
        blue = (p2 * 7.7) % 1 < .26
        col = np.where(blue[:, None], np.array([[.20, .48, 1.0]]), np.array([[.88, .94, 1.0]]))
        S.discs(E, q[lit, 0] * k / 4, q[lit, 1] * k / 4, np.maximum(.42, r2[lit] * .17) * k / 4 * 1.15, (tw[lit] * (4.2 + 7 * ex) * on), col[lit], .6)
        np.clip(a, 0, 255, out=a)
        buf[..., :3] = a.astype(np.uint8)
        buf[..., 3] = 255
        return E

    def excite(s, t):
        """how wild the stands are"""
        return 1.0 * smooth((t - T(P.DROP)) / .10) * (1 - .25 * smooth((t - T(148)) / 1.5)) * (1 - smooth((t - T(149.6)) / .4)) + .30 * sum(pulse(t, r["t"], .35) for r in s.plies[:73] if r["i"] in (61, 63, 65, 66, 68, 70))

    def nets(s, buf, cam, t, bulge=0.0):
        """both goals"""
        for side in (1, -1):
            fr, net = S.goal(side, bulge if side > 0 else 0.0, (3.5, .9), .3 * noise1(t * .7, side + 9), (30, 7, 12), 1.45)
            M = S.lines(buf.shape[:2], cam, net, .013, 235)
            G = S.lines(buf.shape[:2], cam, fr, .070, 255)
            a = buf[..., :3].astype(np.float32)
            dk = cv2.GaussianBlur(cv2.dilate(G, np.ones((5, 5), np.uint8)), (0, 0), 6)[..., None] / 255
            a = a * (1 - .5 * dk)
            m = M[..., None].astype(np.float32) / 255
            a = a * (1 - .72 * m) + np.array([186, 204, 234], np.float32) * .72 * m
            g = G[..., None].astype(np.float32) / 255
            a = a * (1 - g) + np.array([240, 246, 255], np.float32) * g
            buf[..., :3] = np.clip(a, 0, 255).astype(np.uint8)

    def ledboards(s, cam, t, on=1.0):
        """the band of light around the pitch"""
        a = s.buf[..., :3].astype(np.float32)
        k = a.shape[1] / W
        pl = S.loop(1.50, .25)
        hit = 1 + .9 * sum(pulse(t, r["t"], .13) * (1.0 if r["cap"] or r["check"] else .45) for r in s.plies[:73] if 0 <= t - r["t"] < .7) + (.8 * s.excite(t) if t > T(P.DROP) else 0)
        for z0, w_, v_ in ((.12, .17, 105), (.24, .030, 255), (.02, .030, 150)):
            q = np.c_[pl, np.full(len(pl), z0)]
            M = S.lines(a.shape[:2], cam, [np.vstack([q, q[:1]])], w_, v_).astype(np.float32) / 255
            x = np.arange(a.shape[1])[None] / k
            y = np.arange(a.shape[0])[:, None] / k
            dash = (.42 + .58 * (((x + y * .35 + t * 260) % 190) < 118)) * hit
            a = a * (1 - M[..., None]) + (M * dash)[..., None] * np.array([112, 150, 214], np.float32) * (.12 + .93 * on)
        s.buf[..., :3] = np.clip(a, 0, 255).astype(np.uint8)

    def floods(s, E, t, on=1.0):
        """two banks of floodlights look into the picture from above, their beams cross over the pitch"""
        h, w = E.shape[:2]
        k = w / W
        for cx, sg in ((58, 1), (1022, -1)):
            for i in range(4):
                for j in range(3):
                    x, y = cx + sg * (i * 47 - 56) + j * 7 * sg, 34 + j * 50 - i * 8
                    K.orb(E, x, y, 10.5, 4.6 * on, (.93, .97, 1.0))

    def beams(s, a, t, v=1.0):
        h, w = a.shape[:2]
        M = np.zeros((h // 8, w // 8), np.float32)
        k = w / 8 / W
        for x0, y0, x1, y1, wd, g in ((60, 60, 830, 1700, 330, .8), (1020, 60, 250, 1700, 330, .8), (60, 60, 420, 1900, 200, .5), (1020, 60, 660, 1900, 200, .5)):
            q = np.zeros_like(M)
            d = 16 * noise1(t * .3, int(x0 + wd))
            cv2.fillPoly(q, [np.array([[x0 - 26, y0], [x0 + 26, y0], [x1 + wd + d, y1], [x1 - wd + d, y1]]).astype(np.float32).__mul__(k).astype(np.int32)], 1.0)
            M += g * cv2.GaussianBlur(q, (0, 0), 5)
        fall = np.linspace(1.0, .12, h // 8, dtype=np.float32)[:, None] ** 1.3
        M = cv2.resize(M * fall, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
        return K.screen(a, M * np.array([92, 124, 178], np.float32) * .30 * v)

    def layer(s, key):
        if key in s.layers:
            return s.layers[key]
        while len(s.layers) > 16:
            s.layers.pop(next(iter(s.layers)))
        x0, y0 = -.9 * SQ, -.95 * SQ
        n = int(10 * SQ * UP)
        a, sf = surface(n, n)
        g = sf.getCanvas()
        g.clear(skia.ColorTRANSPARENT)
        g.scale(UP, UP)
        g.translate(-x0, -y0)
        for pt, w, x, y in key:
            s.sp[pt, w].shadow.draw(g, x, y, SQ * PSC, 0, skia.Paint(Alphaf=.85))
        for pt, w, x, y in key:
            s.sp[pt, w].draw(g, x, y, SQ * PSC)
        b = np.zeros((n // 2, n // 2, 4), np.uint8)
        for pt, w, x, y in key:
            s.glowput(b, (x - x0) * UP / 2, (y - y0) * UP / 2, s.sp[pt, w], SQ * PSC * UP / 2, 0, 1.0)
        s.layers[key] = (Layer(a, True, 4), Layer(b, True, 3), x0, y0)
        return s.layers[key]

    @staticmethod
    def glowput(buf, x, y, sp, unit, rot, gain, base=None):
        m = skia.Matrix()
        k = unit / sp.unit
        m.postTranslate(-sp.gax, -sp.gay)
        m.postScale(k, k)
        if rot:
            m.postRotate(rot)
        m.postTranslate(x, y)
        if base is not None:
            m.postConcat(base)
        F.glow(buf, m, sp.glow, gain)

    def men(s, t, film=0.0):
        rest, mov = [], []
        r = s.last(t)
        hot = r["pc"] if r else None
        for p in s.pcs:
            a = s.piece_at(p, t)
            if a is None:
                continue
            if p.pt == 6 and not p.white and T(P.RESIGN + .30) < film < T(P.END):        # he lays his king down
                d = film - T(P.RESIGN + .30)
                q = clamp(d / .36) ** 2.6
                if d > .36:
                    q = 1 - .07 * abs(math.sin((d - .36) * 17)) * math.exp(-(d - .36) / .10)
                mov.append((p, (a[0] + 34 * q, a[1] - 6 * q, 0.0, 88 * q, 1.0)))
                continue
            if not a[2] and abs(a[3]) < .03 and a[4] == 1.0 and p is not hot:
                rest.append((p.pt, p.white, a[0], a[1]))
            else:
                mov.append((p, a))
        rest.sort(key=lambda e: e[3])
        mov.sort(key=lambda e: e[1][1])
        return tuple(rest), mov

    def put_(s, c, L, light=1.0, alpha=1.0):
        put(s.buf, c.getTotalMatrix(), L, light, alpha)

    def last(s, t):
        r = None
        for x in s.plies:
            if t >= x["t"] - .02:
                r = x
        return r

    PASS = {66: 134, 68: 136, 70: 138, 72: 141}

    def aura(s, t, p, x, y, sc, m, z, grow, strength=1.0):
        """blue fire around a white piece on the flat board (x, y: its foot in board px)"""
        if grow <= .02 or p.pt not in (2, 4, 5):
            return
        Tm = s.low.fire("piece", round(t * 30), {2: "knight", 4: "rook", 5: "queen"}[p.pt])
        k = s.buf.shape[1] / W
        q = m.mapXY(x, y)
        u = SQ * sc * z * k / 90                        # 90 cells = one square
        h_, w_ = s.buf.shape[:2]
        r = int(150 * u)
        cx, cy = int(q.x() * k), int(q.y() * k)
        x0, x1, y0, y1 = max(0, cx - r), min(w_, cx + r), max(0, cy - int(200 * u)), min(h_, cy + int(60 * u))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        M = np.float32([[u, 0, q.x() * k - x0 - 108 * u], [0, u, q.y() * k - y0 - 186 * u]])
        rgb, al, gl = K.flame(Tm, x1 - x0, y1 - y0, M, .55 + .45 * grow)
        a = s.buf[y0:y1, x0:x1, :3].astype(np.float32)
        al = al[..., None] * grow * strength
        ed = np.clip(np.minimum(np.minimum(np.arange(x1 - x0), np.arange(x1 - x0)[::-1])[None], np.minimum(np.arange(y1 - y0), np.arange(y1 - y0)[::-1])[:, None]) / (24 * k), 0, 1).astype(np.float32)[..., None]
        a = K.screen(a, gl * grow * strength * ed)
        a = a * (1 - al) + rgb * grow * strength
        s.buf[y0:y1, x0:x1, :3] = np.clip(a, 0, 255).astype(np.uint8)

    def board(s, c, t, g, cam, m, z, rot, on=1.0):
        """grass, marks, pieces.  Light comes later.  t: film, g: time on the board"""
        n = (S.RIM * SQ)
        c.save()
        c.concat(m)
        c.save()
        c.translate(-n, -n)
        c.scale(1 / UP, 1 / UP)
        s.put_(c, s.grass)
        c.restore()
        c.restore()
        s.ledboards(cam, t, on)
        s.nets(s.buf, cam, t, s.bulge(t))
        c.save()
        c.concat(m)
        r = s.last(g)
        if r and not T(P.MATE) - .1 < t < T(P.RESIGN - .4):
            for sq, al in ((r["frm"], .45), (r["to"], 1.0)):
                x, y = chess.square_file(sq) * SQ, (7 - chess.square_rank(sq)) * SQ
                col = (70, 146, 255) if r["white"] else (226, 236, 250)
                c.drawRect(skia.Rect(x + 4, y + 4, x + SQ - 4, y + SQ - 4), skia.Paint(Color=skia.Color(*col, int(34 * al))))
                p = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=4.5, Color=skia.Color(*col, int(225 * al)))
                s.corners(c, x, y, p)
        s.marks(c, t)
        rest, mov = s.men(g, t)
        L, G, x0, y0 = s.layer(rest)
        c.save()
        c.translate(x0, y0)
        c.save()
        c.scale(2 / UP, 2 / UP)
        F.glow(s.buf, c.getTotalMatrix(), G, .55)
        c.restore()
        for p, x, y, gr in s.burning(t, g):             # fire stands behind the pieces
            if not any(q is p for q, _ in mov):
                s.aura(t, p, x, y, 1.0, m, z, gr)
        c.scale(1 / UP, 1 / UP)
        b = P.B_IN + t / P.BEAT
        dim = 1 - .34 * smooth((b - 80.2) / .6) * (1 - smooth((b - 96.5) / 2.0)) - .10 * smooth((b - 97) / 2) * (1 - smooth((b - 123) / 1))
        s.put_(c, L, dim)
        c.restore()
        hot = {id(p): gr for p, _, _, gr in s.burning(t, g)}
        for p, (x, y, lift, r_, sc) in mov:
            sp = s.sp[p.pt, p.white]
            sp.shadow.draw(c, x + 8 * lift, y + 30 * lift, SQ * PSC, r_, skia.Paint(Alphaf=.8 / (1 + .5 * lift)))
            s.glowput(s.buf, x, y - 12 * lift, sp, SQ * PSC * sc, r_, 1.3, c.getTotalMatrix())
            if id(p) in hot:
                s.aura(t, p, x, y - 12 * lift, sc, m, z, hot[id(p)])
            s.swept(c, t, g, p, sp, (x, y, lift, r_, sc))
            if not lift:                                # who stands in front of him stays in front
                q = float(dim)
                pt_ = skia.Paint(ColorFilter=skia.ColorFilters.Matrix([q, 0, 0, 0, 0, 0, q, 0, 0, 0, 0, 0, q, 0, 0, 0, 0, 0, 1, 0]))
                for pt, w, ex, ey in rest:
                    if 4 < ey - y < 1.3 * SQ and abs(ex - x) < .85 * SQ:
                        s.sp[pt, w].draw(c, ex, ey, SQ * PSC, 0, pt_)
        s.tackles(c, g)
        c.restore()

    def swept(s, c, t, g, p, sp, now):
        """a moving piece, blurred along its way: the mean of many moments"""
        dg = (s.game(t + .5 / P.FPS) - s.game(t - .5 / P.FPS)) * .62
        a, b = (s.piece_at(p, g + e * dg) for e in (-.5, .5))
        pos = lambda q: (q[0], q[1] - 12 * q[2])
        if a is None or b is None or p.pt == 6 and now[3] > 5:
            a = b = now
        L = math.hypot(pos(a)[0] - pos(b)[0], pos(a)[1] - pos(b)[1])
        n = int(min(14, max(1, L / 5)))
        if n == 1:
            return sp.draw(c, now[0], now[1] - 12 * now[2], SQ * PSC * now[4] * (1 + .04 * now[2]), now[3])
        c.saveLayer(None, None)
        q = skia.Paint(Alphaf=1 / n, BlendMode=skia.BlendMode.kPlus)
        for i in range(n):
            e = s.piece_at(p, g + ((i + .5) / n - .5) * dg) or now
            sp.draw(c, e[0], e[1] - 12 * e[2], SQ * PSC * e[4] * (1 + .04 * e[2]), e[3], q)
        c.restore()

    @staticmethod
    def corners(c, x, y, p, q=24, e=6):
        """four corners, like a camera's focus frame"""
        for a, b, dx, dy in ((x + e, y + e, 1, 1), (x + SQ - e, y + e, -1, 1), (x + e, y + SQ - e, 1, -1), (x + SQ - e, y + SQ - e, -1, -1)):
            h = skia.Path()
            h.moveTo(a + dx * q, b)
            h.lineTo(a, b)
            h.lineTo(a, b + dy * q)
            c.drawPath(h, p)

    def burning(s, t, g):
        """(piece, foot, strength): who is on fire"""
        out = []
        for i, b in s.PASS.items():
            r = s.plies[i]
            e = {66: 135.7, 68: 137.5, 70: 140.7, 72: 141.5}[i]
            k = smooth((t - r["t"] + s.move_time(r)) / .16) * (1 - smooth((t - T(e)) / .16))
            if k > 0:
                a = s.piece_at(r["pc"], g)
                if a:
                    out.append((r["pc"], a[0], a[1], k))
        rk = s.plies[48]["pc"]                          # the rook that went back, and the same rook at the end
        k = smooth((t - T(110.8)) / .2) * (1 - smooth((t - T(114.6)) / .5)) * .85 + smooth((t - T(P.MATE) + .1) / .05) * (1 - smooth((t - T(P.RESIGN - .5)) / .15)) + (T(P.END) <= t < T(P.LAST) + .1)
        if k > 0:
            a = s.piece_at(rk, g)
            out.append((rk, a[0], a[1], k))
        return out

    # who covers the squares round the king of f8: found with python-chess in facts.py
    NET_ = [(146.0, "e8", "d8"), (146.25, "g8", "d8"), (146.5, "e7", "f5"), (146.75, "g7", "f5")]

    def marks(s, c, t):
        """38.Rd8 mate: the squares he cannot reach, one after the other"""
        o = 1 - smooth((t - T(P.RESIGN - .5)) / .1)
        if not T(P.MATE) - .2 < t or o <= 0:
            return
        for b, q, _ in s.NET_:
            d = t - T(b)
            if d < 0:
                continue
            sq = chess.parse_square(q)
            x, y = chess.square_file(sq) * SQ, (7 - chess.square_rank(sq)) * SQ
            k = o * min(1, d / .05)
            c.drawRect(skia.Rect(x + 3, y + 3, x + SQ - 3, y + SQ - 3), skia.Paint(Color=skia.Color(26, 100, 255, int((118 + 110 * math.exp(-d / .12)) * k)), AntiAlias=True))
            p = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=7, Color=skia.Color(214, 232, 255, int(255 * k)))
            for (x0, y0), (x1, y1) in (((.33, .33), (.67, .67)), ((.67, .33), (.33, .67))):
                c.drawLine(x + x0 * SQ, y + y0 * SQ, x + x1 * SQ, y + y1 * SQ, p)
        k_ = chess.F8
        x, y = chess.square_file(k_) * SQ, (7 - chess.square_rank(k_)) * SQ
        s.corners(c, x, y, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=7, Color=skia.Color(247, 250, 255, int(255 * o))), 30, 2)

    def tackles(s, c, t):
        for r in s.plies:
            p = r["cap"]
            d = t - (r["t"] - .012)
            if not p or not 0 <= d < 1.0:
                continue
            x0, y0 = s.foot(r["to"])
            xa, ya = s.foot(r["frm"])
            L = math.hypot(x0 - xa, y0 - ya) or 1
            vx, vy = (x0 - xa) / L * 1500, (y0 - ya) / L * 900 - 520
            if abs(vx) < 380:
                vx = 640 if r["i"] % 4 < 2 else -640
            x, y = x0 + vx * d, y0 + vy * d + 1500 * d * d
            sp = s.sp[p.pt, p.white]
            rot = (1 if vx > 0 else -1) * 640 * d
            sp.shadow.draw(c, x + 10, y + 40, SQ * PSC, rot, skia.Paint(Alphaf=.4), pivot=.4)
            sp.draw(c, x, y, SQ * PSC * (1 + .3 * d), rot, pivot=.4)

    def bulge(s, t):
        d = t - T(P.DROP)
        return .85 * (1 - math.exp(-d / .06)) * math.exp(-d / 1.6) if d > 0 else 0.0

    def lightmap(s, t, m, z, g=None, on=1.0):
        """floodlights from four corners, the ball of light, hits"""
        X, Y = s.lx, s.ly
        L = np.full((240, 135), .93, np.float32)
        for x, y in ((0, 480), (8 * SQ, 480), (0, 0), (8 * SQ, 0), (0, 8 * SQ), (8 * SQ, 8 * SQ)):
            q = m.mapXY(x, y)
            L += .16 * np.exp(-(((X - q.x()) / (430 * z)) ** 2 + ((Y - q.y()) / (430 * z)) ** 2))
        L = np.repeat(L[..., None], 3, -1) * (.42 + .58 * on)
        bx, by, bh, bv = s.ball(t if g is None else g)
        q = m.mapXY(bx, by)
        d2 = ((X - q.x()) ** 2 + (Y - q.y()) ** 2) / (118 * z) ** 2
        L += (bv * (.85 * np.exp(-d2 / .55) + .30 * np.exp(-d2 / 5)))[..., None] * np.array([.62, .82, 1.15], np.float32)
        top = np.clip(((690 if T(P.RESIGN) - .1 < t < T(P.END) else 560) - Y) / 170, 0, 1)[..., None]
        L *= 1 - top * s.wordy(t) * lerp(.55, .84, clamp((z - 1.08) / .15))
        for r in s.plies:
            d = t - r["t"]
            if 0 <= d < .5 and (r["check"] or r["i"] in (60, 65)):
                L *= 1 + .55 * math.exp(-d / .07) * (t < T(P.RESIGN - .5))
        return L.astype(np.float32)

    def wordy(s, t):
        k = 0.0
        for a, b, *_ in P.SUBS:
            k = max(k, smooth((t - T(a) + .3) / .25) * smooth((T(b) - t) / .2))
        return k

    def flatshot(s, t, R=1.0, print_=False):
        """the board as a float picture.  print_: frozen, black and white"""
        c = s.ready(R)
        c.resetMatrix()
        c.scale(R, R)
        fz = s.frozen(t)
        g = T(P.FREEZE) + .30 if fz else s.game(t)
        tw = T(P.FREEZE) if fz else t                   # the stands
        on = 1 - .86 * s.hush(t)
        cam, m, z, rot = s.flat(t)
        E = s.bg_flat(s.buf, cam, tw, on)
        s.board(c, t if not fz else tw, g, cam, m, z, rot, on)
        F.shine(s.buf, s.lightmap(t, m, z, g, on))
        a = s.buf[..., :3].astype(np.float32)
        a = s.beams(a, tw, on)
        a = K.screen(a, s.up(E + K.bloom(E, big=.5, haze=.25)) * 165)
        if not fz:
            a = s.trace(a, t, m, z)
        if not fz and t < T(P.MATE):
            a = s.comet(a, g, m, z, R)
        E2 = np.zeros_like(E)
        s.floods(E2, tw, on)
        s.trail(E2, g, m, z)
        a = K.screen(a, s.up(E2 + K.bloom(E2, star=.55, haze=1.2)) * 62)
        if T(P.END) <= t < T(P.LAST):                   # only he keeps his colour
            col = a
            a = K.manga(a, R, 3, bright=1.02)
            q = m.mapXY(3.5 * SQ, 7.25 * SQ)
            h, w = a.shape[:2]
            e = np.sqrt(((np.arange(w)[None] / R - q.x()) / (SQ * z * .60)) ** 2 + ((np.arange(h)[:, None] / R - q.y()) / (SQ * z * .86)) ** 2)
            e = np.clip((1.12 - e) / .30, 0, 1).astype(np.float32)[..., None]
            a = a * (1 - e) + col * e
        if print_ or fz:
            q = m.mapXY(5.5 * SQ, 4.4 * SQ)
            a = K.manga(a, R, 3, (q.x(), q.y()) if t < T(P.EYE) else (540, 1066), .9 if t < T(P.EYE) else 0.0, bright=1.02)
        if fz or T(P.END) <= t < T(P.LAST):             # calm ground under the words in print, too
            h = a.shape[0]
            yy = np.arange(h, dtype=np.float32) / R
            top = (np.clip((560 - yy) / 170, 0, 1) * np.clip((yy - 130) / 90, 0, 1))[:, None, None]
            a = a * (1 - .66 * top * s.wordy(t))
        return s.lanes(a, t, m, z)

    def trace(s, a, t, m, z):
        """every pass draws a short line of light on the pitch: blue for White, white for Black"""
        for w_ in (True, False):
            A = None
            for r in s.plies:
                if r["white"] != w_ or T(P.RESIGN - .5) < t:
                    continue
                D = s.move_time(r)
                d = t - (r["t"] - D)
                if not 0 <= d < D + .42 or r["i"] == 74:
                    continue
                if A is None:
                    A = np.zeros((a.shape[0] // 2, a.shape[1] // 2), np.uint8)
                x0, y0 = chess.square_file(r["frm"]) + .5, chess.square_rank(r["frm"]) + .32
                x1, y1 = chess.square_file(r["to"]) + .5, chess.square_rank(r["to"]) + .32
                e = clamp(d / D) ** 1.8
                n = 10
                fade = 1 - smooth((d - D) / .42)
                for i in range(n):
                    f0, f1 = i / n * e, (i + 1) / n * e
                    s.ray(A, m, [(lerp(x0, x1, f0), lerp(y0, y1, f0)), (lerp(x0, x1, f1), lerp(y0, y1, f1))], (3 + 9 * (i + 1) / n) * z, 235 * fade * (.15 + .85 * (i + 1) / n))
            if A is not None:
                a = s.addray(a, A, (56, 130, 255) if w_ else (196, 208, 228), .75, .95, 7)
        return a

    LINE = [(131.4, (4.5, .5), (4.5, 7.5)), (131.65, (4.5, 7.5), (5.5, 7.5)), (131.9, (3.5, 5.5), (5.5, 4.5)), (132.15, (.5, 2.5), (5.5, 7.5)), (132.35, (3.5, .5), (3.5, 7.9))]

    def lanes(s, a, t, m, z):
        """lines of light: what he sees in the frozen world, the two lanes the knight opens, the lines of the mate"""
        L = []
        if T(P.EYE) <= t < T(P.PLAY) + .12:
            o = 1 - smooth((t - T(P.PLAY)) / .12)
            for i, (b, p, q) in enumerate(s.LINE):
                d = t - T(b)
                if d > 0:
                    L.append((p, q, 1 - (1 - clamp(d / .17)) ** 2, o * (1 + .8 * math.exp(-d / .10)), 20 if i == 4 else 11))
        d = t - (T(P.LAND[70]) - .30)
        if d > 0 and t < T(141):
            o = 1 - smooth((t - T(140.55)) / .2)
            e = 1 - (1 - clamp(d / .34)) ** 2
            for p, q in (((3.5, .5), (3.5, 7.9)), ((.5, 2.5), (5.5, 7.5))):
                L.append((p, q, e, o * (.80 + .20 * math.cos(d * 9.6)), 13))
        if T(P.MATE) < t < T(P.RESIGN - .4):
            for (b, q, frm) in s.NET_:
                d = t - T(b)
                if d > 0:
                    f = lambda n: (chess.square_file(chess.parse_square(n)) + .5, chess.square_rank(chess.parse_square(n)) + .5)
                    L.append((f(frm), f(q), 1 - (1 - clamp(d / .14)) ** 2, .75, 9))
        if not L:
            return a
        A = np.zeros((a.shape[0] // 2, a.shape[1] // 2), np.uint8)
        for p, q, e, v, wd in L:
            B = np.zeros_like(A)
            s.ray(B, m, [p, (lerp(p[0], q[0], e), lerp(p[1], q[1], e))], wd * z, 255 * min(1, v))
            A = np.maximum(A, B)
        return s.addray(a, A, (34, 112, 255), 1.0, 1.55, 11)

    # ------------------------------------------------------------ light on top
    def trail(s, E, t, m, z, D=.17):
        """the ball"""
        x, y, h, v = s.ball(t)
        q = m.mapXY(x, y - h)
        K.orb(E, q.x(), q.y(), 13 * z ** .5, 5.2 * v, (1.0, 1.0, 1.0))
        K.orb(E, q.x(), q.y(), 34 * z ** .5, .75 * v, (.45, .70, 1.2))

    def comet(s, a, t, m, z, R):
        """the way of the light, one unbroken tail: it leads the eye from piece to piece"""
        b = P.B_IN + t / P.BEAT
        D = .30 if b < 97.5 else .20
        n = 34
        A = np.zeros((a.shape[0] // 2, a.shape[1] // 2), np.uint8)
        k = A.shape[1] / W
        prev, L = None, 0.0
        for i in range(n + 1):
            f = i / n
            x, y, h, v = s.ball(t - D * f)
            q = m.mapXY(x, y - h)
            p = (q.x() * k, q.y() * k)
            if prev is not None:
                cv2.line(A, (int(prev[0] * 16), int(prev[1] * 16)), (int(p[0] * 16), int(p[1] * 16)), int(245 * (1 - f) ** 1.2 * v), max(1, int(round((15 * (1 - f) + 2) * z ** .5 * k))), cv2.LINE_AA, 4)
                L += math.hypot(p[0] - prev[0], p[1] - prev[1])
            prev = p
        if L < 4:
            return a
        r = next((x for x in s.plies if t < x["t"] + .10), s.plies[-1])
        return s.addray(a, A, (56, 130, 255) if r["white"] else (190, 204, 228), .85, 1.15, 8)

    def ray(s, A, m, pts, wd, v):
        """a line of light on the pitch (8 bit map, half size)"""
        k = A.shape[1] / W
        q = [m.mapXY(x * SQ, (8 - y) * SQ) for x, y in pts]
        cv2.polylines(A, [np.array([(int(p.x() * k * 16), int(p.y() * k * 16)) for p in q], np.int32)], False, int(v), max(1, int(round(wd * k))), cv2.LINE_AA, 4)

    def addray(s, a, A, col, kc=1.0, ks=1.5, sig=9):
        """map -> glowing line on a float picture"""
        h, w = a.shape[:2]
        b = cv2.GaussianBlur(cv2.resize(A, (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), sig * w / W / 4)
        b2 = cv2.GaussianBlur(b, (0, 0), 3.2 * sig * w / W / 4)
        c = cv2.resize(A, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255
        g = cv2.resize(b * 1.0 + b2 * 1.6, (w, h), interpolation=cv2.INTER_LINEAR)[..., None] / 255
        col = np.array(col, np.float32)
        a = a * (1 - .85 * np.clip(c * kc, 0, 1)) + (col * .45 + 255 * .55) * np.clip(c * kc, 0, 1)
        return K.screen(a, g * col * ks)

    def film(s):
        w, h = int(W * s.R), int(H * s.R)
        r = np.random.default_rng(3)
        g = cv2.GaussianBlur(r.normal(0, 1, (h + 256, w + 256)).astype(np.float32), (0, 0), .7 * max(s.R, .5))
        s.grain = (g / g.std() * .62).astype(np.float32)
        Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.hypot((X / w - .5) * 1.0, (Y / h - .5) * .95)
        s.vig = (1 - .34 * np.clip((d - .36) / .42, 0, 1) ** 1.6).astype(np.float32)
        s.ly, s.lx = np.mgrid[0:240, 0:135].astype(np.float32)
        s.lx, s.ly = s.lx * W / 134, s.ly * H / 239

    def ready(s, R):
        w, h = int(W * R), int(H * R)
        if (w, h) not in s.surf:
            s.surf[w, h] = surface(h, w)
        s.buf, sf = s.surf[w, h]
        return sf.getCanvas()

    def up(s, E):
        return cv2.resize(E, (s.buf.shape[1], s.buf.shape[0]), interpolation=cv2.INTER_LINEAR)

    def close(s, a, over=None, gain=1.0, seed=0):
        """float picture + overlay (function that draws on a canvas) -> uint8 frame"""
        h, w = a.shape[:2]
        if "ov" not in s.surf:
            s.surf["ov"] = surface(h, w)
        o, sf = s.surf["ov"]
        c = sf.getCanvas()
        c.clear(skia.ColorTRANSPARENT)
        if over:
            c.save()
            c.scale(w / W, w / W)
            over(c)
            c.restore()
        r = np.random.default_rng(seed)
        gy, gx = int(r.integers(0, 256)), int(r.integers(0, 256))
        return finish(np.clip(a, 0, 255).astype(np.float32), s.vig, np.float32(gain), o, s.grain[gy:gy + h, gx:gx + w])

    # ------------------------------------------------------------ the film
    WHIPS = [(78, -1), (80, 1), (142, -1), (145.5, 1), (156.5, 1)]              # cuts in which the picture is thrown

    def seen(s, R):
        """what stands in the knight's pupil: the frozen pitch with the five lines"""
        if R not in s.surf.setdefault("seen", {}):
            a = s.flatshot(T(P.PLAY) - .02, R)
            k = R
            x0, y0 = int((BX - 4.1 * SQ) * k), int((BY - 4.1 * SQ) * k)
            n = int(8.2 * SQ * k)
            s.surf["seen"][R] = cv2.resize(a[y0:y0 + n, x0:x0 + n], (520, 520), interpolation=cv2.INTER_AREA)
        return s.surf["seen"][R]

    def picture(s, t, R=1.0):
        """one moment, without words"""
        b = P.B_IN + t / P.BEAT
        L, w, h = s.low, int(W * R), int(H * R)
        if b < 78:
            return L.portrait(t, w, h, burn=1.0, on=1 + .30 * sum(pulse(t, T(x), .10) for x in (77, 77.5)), push=smooth(t / T(78)) * .9 + .14 * sum(pulse(t, T(x), .12) for x in (77, 77.5)), ex=.10)
        if b < 80:
            return L.duel(t, w, h, push=(b - 78) / 2)
        if b < 128.75:
            return s.flatshot(t, R)
        if b < P.EYE:
            return K.manga(L.duel(t, w, h, push=(b - 128.75) * 1.3, tw=T(P.FREEZE)), R, 5, (600, 860), .85)
        if b < P.LINES:
            d = t - T(130.0)
            a = L.eye(t, d, w, h, beams=s.seen(R) if d > 0 else None)
            e = clamp((b - 130.62) / (P.LINES - 130.62))
            z = (1 + .10 * smooth((b - P.EYE) / 1.2)) * math.exp(2.35 * e ** 2.2)          # into his pupil
            cx, cy = L.pupil(R)
            tx, ty = lerp(cx, w / 2, e), lerp(cy, h * .555, e)
            a = cv2.warpAffine(a, np.float32([[z, 0, tx - z * cx], [0, z, ty - z * cy]]), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            return K.zoomblur(a, tx, ty, .10 * e ** 2, 4) if e > .1 else a
        if b < P.SHOT:
            return s.flatshot(t, R)
        if b < P.DROP:
            i0 = math.ceil(T(P.SHOT) * P.FPS - 1e-6)
            return L.shot((b - P.SHOT) / (P.DROP - P.SHOT), w, h, tw=T(P.SHOT), i=int(round(t * P.FPS)) - i0)
        if b < P.MATE:
            f = 10 + (t - T(P.DROP)) * 30
            fr = int(round(t * P.FPS)) - math.ceil(T(P.DROP) * P.FPS - 1e-6)
            a = L.net(t, int(round(f)), w, h, flash=math.exp(-(t - T(P.DROP)) / .10) if fr else -.35, ex=1.25)
            if fr:
                d = t - T(P.DROP)
                a = s.confetti(a, t + .35, R, .85, 1.7)
                z = 1.045 + .075 * smooth(d / 1.0) + .10 * math.exp(-d / .06)
                dx, dy = 26 * math.exp(-d / .22) * math.sin(d * 58), 34 * math.exp(-d / .22) * math.cos(d * 47)
                rot = 1.6 * math.exp(-d / .25) * math.sin(d * 41)
                M = cv2.getRotationMatrix2D((w * .62, h * .47), rot, z)
                M[:, 2] += (dx * R, dy * R)
                a = cv2.warpAffine(a, M.astype(np.float32), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            return a
        if b < P.LAST:
            return s.flatshot(t, R)
        tp = t - P.DUR                                  # runs into 0: the last picture is the first
        dim = smooth((b - 160.1) / .5) * (1 - smooth((b - 160.95) / .5))
        return L.portrait(tp, w, h, burn=1.0 + .25 * pulse(t, T(P.LAST), .5) + .22 * pulse(t, T(158), .35) + .16 * pulse(t, T(160), .2), on=1 - .72 * dim + .30 * sum(pulse(t, T(x), .10) for x in (157, 158, 159, 160)), ex=.35 * (1 - smooth((b - 157.5) / 2.5)) + .10, push=1.15 * (1 - smooth((b - 156) / 5.4)) + .16 * sum(pulse(t, T(x), .13) for x in (157, 158, 159, 160)))

    def raw(s, t, R=1.0):
        b = P.B_IN + t / P.BEAT
        k = R
        fr = t * P.FPS
        a = s.picture(t, R)
        if 80 <= b < 128 or P.PLAY <= b < P.SHOT or P.MATE <= b < P.LAST:
            a = s.sweep(a, t, R)
        # thrown cuts
        for c, sg in s.WHIPS:
            d = (t - T(c)) * P.FPS
            if -3.01 <= d < 0:
                e = (d + 3) / 3
                a = K.slide(a, -sg * h_(a) * .55 * e ** 2.2, (30 + 430 * e ** 1.5) * k)
            elif 0 <= d < 5:
                e = 1 - (d + .5) / 5
                a = K.slide(a, sg * h_(a) * .62 * max(0, e) ** 3, (460 * max(0, e) ** 2) * k)
        # impact frames: pure black and white
        for c, j, inv, cen in ((124, 0, True, (700, 1100)), (126, 0, True, (420, 1130)), (128, 0, True, (640, 1130)), (128, 1, False, (640, 1130)), (128.75, 0, True, (560, 900)), (134, 0, False, (590, 700)),
                               (136, 0, False, (650, 660)), (138, 0, True, (700, 1000)), (141, 0, True, (540, 900)), (141, 1, False, (540, 900)), (144, 0, True, (640, 900))):
            f0 = math.ceil(T(c) * P.FPS - 1e-6)
            if int(round(fr)) == f0 + j:
                a = K.impact(a, k, int(c * 4) + j, cen, inv)
        # tackles tear the air
        if 80 <= b < 142:
            for r in s.plies[:73]:
                d = int(round(fr)) - math.ceil(r["t"] * P.FPS - 1e-6)
                if r["cap"] and 0 <= d < 4 and r["i"] != 72:
                    g = (.34 if r["i"] < 34 else .62) * (1 - d / 4)
                    q = s.flat(t)[1].mapXY((chess.square_file(r["to"]) + .5) * SQ, (7.5 - chess.square_rank(r["to"])) * SQ)
                    if d < 2:
                        a = K.zoomblur(a, q.x() * k, q.y() * k, .035 * g, 3)
                    m = K.rush(a.shape[0], a.shape[1], q.x() * k, q.y() * k, 250 * k, 130, r["i"] * 7 + d // 2, (1.5 * k, 11 * k), aspect=1.2)
                    a = K.screen(a, m[..., None] * (np.array([90, 160, 255], np.float32) if r["white"] else np.array([215, 226, 245], np.float32)) * g)
        if P.MATE <= b < P.RESIGN:
            a = s.confetti(a, t, k)
        # white light
        fl = .95 * (int(round(fr)) == math.ceil(T(P.DROP) * P.FPS - 1e-6) + 1) + .75 * pulse(t, T(P.DROP) + .05, .10) + .55 * pulse(t, T(P.PLAY), .07)
        if fl > .01:
            a = a * (1 - min(1, fl)) + 255 * min(1, fl)
        return a

    def confetti(s, a, t, k, dens=.72, big=1.0):
        """bits of light over the pitch after the goal"""
        r = np.random.default_rng(19)
        o = 1 - smooth((t - T(P.RESIGN - .6)) / .15)
        if o <= 0:
            return a
        M = np.zeros(a.shape[:2] + (3,), np.uint8)
        for i in range(150):
            x0, y0, v, ph, sz, sw = r.uniform(-40, W + 40), r.uniform(-2100, 0), r.uniform(420, 900), r.uniform(0, 6.3), r.uniform(7, 15) * big, r.uniform(10, 60)
            d = t - T(P.DROP)
            y = y0 + 400 + v * d
            y = (y + 100) % 2120 - 100 if y > -100 else y
            x = x0 + sw * math.sin(d * 3 + ph)
            f = abs(math.cos(d * 9 + ph * 3))
            an = d * 4 + ph
            c, sn = math.cos(an), math.sin(an)
            P_ = [(x + (c * u * sz - sn * w_ * sz * .55 * f), y + (sn * u * sz + c * w_ * sz * .55 * f)) for u, w_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            col = (60, 138, 255) if i % 3 == 0 else (232, 240, 255)
            cv2.fillPoly(M, [np.round(np.array(P_) * k * 16).astype(np.int32)], tuple(int(e * (.45 + .55 * f)) for e in col), cv2.LINE_AA, 4)
        m = M.astype(np.float32)
        al = (m.max(-1, keepdims=True) / 255) * dens * o
        return a * (1 - al) + m * dens * o

    def sweep(s, a, t, R):
        """blur of the flat camera: the picture averaged over its own movement"""
        m0 = s.flat(t)[1]
        inv = skia.Matrix()
        m0.invert(inv)
        dt = .60 / P.FPS
        p, q = s.flat(t - dt / 2)[1], s.flat(t + dt / 2)[1]
        v = max(math.hypot(p.mapXY(x, y).x() - q.mapXY(x, y).x(), p.mapXY(x, y).y() - q.mapXY(x, y).y()) for x, y in ((0, 0), (944, 0), (0, 944), (944, 944)))
        n = int(min(16, v / 3.2))
        if n < 2:
            return a
        h, w = a.shape[:2]
        out = np.zeros_like(a)
        for i in range(n):
            m = s.flat(t + ((i + .5) / n - .5) * dt)[1]
            m.preConcat(inv)
            M = np.float32([[m[0], m[1], m[2] * R], [m[3], m[4], m[5] * R]])
            out += cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return out / n

    def clock(s, t):
        b = P.B_IN + t / P.BEAT
        if b < 80 or b >= 161.0:
            return "90:00", 1.0
        if b >= P.LAST or P.EYE <= b < P.LINES or P.DROP <= b < P.MATE:
            return None, 0
        if b >= P.END:
            return P.clock(s.game(t), s.plies), 1.0
        if b >= P.RESIGN - .1:
            return "90+4", 1.0
        return P.clock(t, s.plies), 1.0

    def frame(s, i, R=1.0):
        t = i / P.FPS
        b = P.B_IN + t / P.BEAT
        a = s.raw(t, R)

        def over(c):
            tx, k = s.clock(t)
            if tx:
                hot = max([math.exp(-(t - T(x)) / .10) for x in (128, 134, 136, 138, 141) if t >= T(x)] + [0])
                s.type.clock(c, t, tx, k=1.0 + .10 * hot, hot=hot if hot > .5 else 0)
            s.type.words(c, t)
            if b > 160.85:                              # the first line comes back for the loop
                s.type.block(c, "one touch|from {losing.}", 250, 590, [t - T(161.0), -9], big=250)
            k = smooth((b - 157.4) / .6) * (1 - smooth((b - 160.7) / .4))
            if k > 0:
                f = s.type.font(35)                     # on his chest, like the name on a shirt
                for tx, y in (("vidmar - euwe", 1190), ("karlsbad 1929", 1230), ("CamefromXegave", 1296)):
                    w = f.measureText(tx)
                    c.drawString(tx, 540 - w / 2, y, f, skia.Paint(Color=skia.Color(12, 30, 74, int(235 * k)), AntiAlias=True))
        return s.close(a, over, seed=i)


def h_(a):
    return a.shape[0]


if __name__ == "__main__":                              # python scene.py [-r scale] <beats ...>  ->  build/edits/stoppage-time/still_<beat>.png
    a = sys.argv[1:]
    R = 1.0
    if a and a[0] == "-r":
        R, a = float(a[1]), a[2:]
    s = Stage(R)
    out = P.ROOT / "build/edits/stoppage-time"
    ims = []
    for x in a:
        f = s.frame(int(round(T(float(x)) * P.FPS)), R)
        cv2.imwrite(str(out / f"still_{float(x):06.2f}.png"), f[..., ::-1])
        ims.append(cv2.resize(f, (405, 720), interpolation=cv2.INTER_AREA))
    n = 6
    rows = [np.hstack(ims[i:i + n] + [np.zeros_like(ims[0])] * (n - len(ims[i:i + n]))) for i in range(0, len(ims), n)]
    cv2.imwrite(str(out / "sheet.png"), np.vstack(rows)[..., ::-1])
