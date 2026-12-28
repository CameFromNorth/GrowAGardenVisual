"""The puppet king: one tall 2.5D stage.  High up in the dark hangs a wooden control with five red strings, far below lies the board.
draw(canvas, t) paints the world at one instant; frame(i) averages many instants (real motion blur) and adds the film look."""
import json
import math
import sys
from pathlib import Path

import chess
import cv2
import numpy as np
import skia

import plan as P
from fast import Layer, accum, finish, put, surface
from plan import T

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import collage as C                                     # noqa: E402
from photo_set import cutout, sticker                   # noqa: E402

cv2.setNumThreads(1)                                    # one thread per worker is faster than sharing
W, H = 1080, 1920
SQ = C.SQ
BX, BY = 530.0, 984.0                                   # screen centre of the board at rest
LOFT, HANG = 6000.0, 2700.0                             # altitudes of the control and of the hanging king
RED, RED_D, RED_L = skia.Color(212, 18, 28), skia.Color(104, 4, 10), skia.Color(255, 104, 96)
S_ = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kNearest)
ART = C.ART


# ------------------------------------------------------------------ easing and tracks
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def whip(p, a=.34, m=.5):
    """a dive: hard acceleration, then a long soft settle that never quite stops"""
    p = clamp(p)
    if p < a:
        return m * (p / a) ** 3
    k = 3 * m / (a * (1 - m))
    r = (1 - m) * math.exp(-k * (1 - a))
    return 1 - ((1 - m) * math.exp(-k * (p - a)) - r * (p - a) / (1 - a))


def inout(p, k=3.0):
    p = clamp(p)
    return .5 * (2 * p) ** k if p < .5 else 1 - .5 * (2 - 2 * p) ** k


def lerp(a, b, k):
    return a + (b - a) * k


def noise1(t, seed=0):
    """smooth noise in -1..1"""
    i = math.floor(t)
    f = t - i
    f = f * f * (3 - 2 * f)
    h = lambda n: math.modf(math.sin((n + seed * 57.31) * 127.1) * 43758.5453)[0] * 2 - (1 if math.sin((n + seed * 57.31) * 127.1) > 0 else -1)
    return h(i) * (1 - f) + h(i + 1) * f


def pulse(t, t0, tau):
    return math.exp(-(t - t0) / tau) if t >= t0 else 0.0


# ------------------------------------------------------------------ images
def premul(a):
    a = a.astype(np.float32)
    k = a[..., 3:] / 255
    return np.dstack([a[..., :3] * k, a[..., 3:]]).round().astype(np.uint8)


def img(a):
    return skia.Image.fromarray(premul(a).copy(order="C"), alphaType=skia.kPremul_AlphaType).withDefaultMipmaps()


def load(name):
    a = cv2.imread(str(ART / f"{name}.png"), cv2.IMREAD_UNCHANGED)
    return a[..., [2, 1, 0, 3]]


def dim(k):
    """colour filter: multiply the brightness"""
    return skia.ColorFilters.Matrix([k, 0, 0, 0, 0, 0, k, 0, 0, 0, 0, 0, k, 0, 0, 0, 0, 0, 1, 0])


class Sprite:
    def __init__(s, a, anchor, unit):
        s.im, s.ax, s.ay, s.unit, s.w, s.h = img(a), anchor[0], anchor[1], unit, a.shape[1], a.shape[0]

    def draw(s, c, x, y, unit, rot=0.0, paint=None, sx=1.0, pivot=0.0):
        """anchor at (x, y); unit = px per board square; pivot: height above the anchor (squares) about which it turns"""
        k = unit / s.unit
        c.save()
        c.translate(x, y - pivot * unit)
        if rot:
            c.rotate(rot)
        c.translate(0, pivot * unit)
        c.scale(k * sx, k)
        c.drawImage(s.im, -s.ax, -s.ay, S_, paint)
        c.restore()


PSC = 1.075                                             # board pieces: a little larger than their nominal size
CMP = dict(compact=True, view=1.25, aim=.52, pitch=14, lens=160)


def piece_sprite(kind, white):
    yaw = 18 if kind == "knight" else 0
    im, m = cutout(kind, "white" if white else "black", light="flat", size=450, yaw=yaw, spp=96, gain=.93 if white else .72, contrast=.75, meta=True, **CMP)
    u = m["unit"]
    if white:
        o = sticker(im, 2.7 * u / SQ, (24, 24, 26), soft=1.6)
        g = math.ceil(2.7 * u / SQ) + 3
    else:
        o = sticker(im, 4.6 * u / SQ, (250, 250, 248), soft=1.6)
        g = math.ceil(4.6 * u / SQ) + 3
    bx, by = m["base"]
    s = Sprite(o, (bx + g, by + g + .045 * u), u)
    a = o[..., 3].astype(np.float32)
    b = int(.30 * u)
    a = cv2.copyMakeBorder(a, b, b, b, b, cv2.BORDER_CONSTANT)
    a = cv2.GaussianBlur(a, (0, 0), .055 * u)
    sh = np.zeros(a.shape + (4,), np.uint8)
    sh[..., 3] = a
    s.shadow = Sprite(sh, (s.ax + b, s.ay + b), u)
    return s


KIND = {1: "pawn", 2: "knight", 3: "bishop", 4: "rook", 5: "queen", 6: "king"}
ATT = [(-.29, .735), (-.105, .915), (0.0, 1.01), (.105, .915), (.29, .735)]     # where the strings hold the white king (squares, from his foot)


def grain_wood(a):
    """hand-planed look on the rendered control: fibres along each beam"""
    h, w = a.shape[:2]
    g = json.load(open(ART / "giant.json"))
    y0, bh = g["bar_mid"][1], g["bar_half"]
    v = a[..., 0].astype(np.float32)
    n1 = C.I.vnoise(h, w, (3.5, 210), 1) * .55 + C.I.vnoise(h, w, (9, 420), 2) * .6 + C.I.vnoise(h, w, (1.8, 70), 3) * .35
    n2 = C.I.vnoise(h, w, (210, 3.5), 4) * .55 + C.I.vnoise(h, w, (420, 9), 5) * .6 + C.I.vnoise(h, w, (70, 1.8), 6) * .35
    Y = np.abs(np.arange(h, dtype=np.float32)[:, None] - y0)
    k = np.clip((bh * 1.18 - Y) / 6 + .5, 0, 1)
    n = n1 * k + n2 * (1 - k)
    v = v * (1 + .42 * n) - 16 * np.clip(n - .35, 0, 1) * (v > 20)
    a = a.copy()
    a[..., :3] = np.clip(v, 0, 255)[..., None]
    return a


class Stage:
    def __init__(s, R=1.0):
        s.R = R
        s.pcs, s.plies, s.final = P.load()
        C.build()
        s.sp = {(k, w): piece_sprite(n, w) for k, n in KIND.items() for w in (True, False)}
        # the puppet in close-up: same shape, theatre light
        s.hero = {}
        im, m = cutout("king", "white", size=1500, spp=128, contrast=.85, gain=1.02, light="studio", meta=True, compact=True, view=1.25, aim=.52, pitch=7, lens=70)
        u = m["unit"]
        for nm, wd, col in (("dark", .030, (250, 250, 248)), ("paper", .017, (24, 24, 26))):
            o = sticker(im, wd * u, col, soft=2.5)
            g_ = math.ceil(wd * u) + 3
            s.hero[nm] = Sprite(o, (m["base"][0] + g_, m["base"][1] + g_ + .02 * u), u)
        im, m = cutout("queen", "black", size=2000, aspect=.62, spp=96, light="studio", gain=1.25, contrast=.9, pitch=-7, lens=36, meta=True)
        o = sticker(im, 24, (250, 250, 248), soft=2)
        s.queen, s.qa, s.qu = Layer(o), (m["base"][0] + 27, m["base"][1] + 27), m["unit"]
        a = cv2.GaussianBlur(cv2.copyMakeBorder(o[..., 3], 120, 120, 120, 120, cv2.BORDER_CONSTANT), (0, 0), 40)
        sh = np.zeros(a.shape + (4,), np.uint8)
        sh[..., 3] = a
        s.queensh = Layer(cv2.resize(sh, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA))
        # puppeteer
        g = s.g = json.load(open(ART / "giant.json"))
        s.gbar, s.gbody = Layer(grain_wood(load("giant_bar"))), Layer(load("giant_body"))
        s.gk = 900 / (g["holes"][4][0] - g["holes"][0][0]) * .94
        b, pad = load("board"), 16 * C.UP
        s.board, s.bpad = Layer(b), pad
        a = cv2.GaussianBlur(cv2.copyMakeBorder(b[..., 3], 160, 160, 160, 160, cv2.BORDER_CONSTANT), (0, 0), 46)
        sh = np.zeros(a.shape + (4,), np.uint8)
        sh[..., 3] = a
        s.bshadow = Layer(cv2.resize(sh, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA))
        s.im = {n: Layer(load(n)) for n in ("page0", "page1", "page2", "page3", "page4", "bigdia", "g_knight", "g_queen", "g_rook", "g_bishop", "g_pawn", "g_knight2", "strip0", "strip1", "strip2")}
        s.f = {k: skia.Font(v, 40) for k, v in C.F.items()}
        for f in s.f.values():
            f.setSubpixel(True)
            f.setEdging(skia.Font.Edging.kAntiAlias)
        s.f["px"].setEdging(skia.Font.Edging.kAntiAlias)
        s.checks = [r for r in s.plies if r["check"]]
        s.captions = []
        s.film_assets()
        s.surf, s.layers, s.speed_cam = {}, {}, 0.0

    # ---------------------------------------------------------------- where the camera is
    def alt(s, t):
        """camera altitude: LOFT = the control in the dark, 0 = the board"""
        if t < T(5.45):
            k = whip((t - T(1.75)) / (T(5.2) - T(1.75)), .40, .5)
            return lerp(LOFT, HANG, k) + 40 * math.sin(min(1, max(0, t) / 1.2) * 1.2) * 0
        if t < T(16):
            return HANG * (1 - whip((t - T(5.45)) / (T(8.6) - T(5.45)), .36, .5))
        if t < T(29.9):
            return LOFT * whip((t - T(25.3)) / (T(28.6) - T(25.3)), .40, .5)
        if t < T(100):
            return LOFT * (1 - whip((t - T(29.9)) / (T(33.2) - T(29.9)), .38, .5))
        return LOFT * whip((t - T(157.0)) / (T(159.85) - T(157.0)), .44, .5)

    @staticmethod
    def closing(t):
        """0 .. 1 over the last beats: everything drifts to where it is in the first frame"""
        return smooth((t - T(157.6)) / (T(159.8) - T(157.6))) if t > T(157.6) else 0.0

    def giant(s, t):
        """(x, y of the crossbar's middle, scale, tilt, body light, bar light)"""
        k = s.closing(t)
        if k:
            return tuple(lerp(a, b, k) for a, b in zip(s._giant(t), s._giant(0.0)))
        return s._giant(t)

    def _giant(s, t):
        q = s.alt(t)
        loft = (540.0, 520.0, 1.0)
        loom = (536.0, 190.0, .80)
        if t < T(29.9):
            y = loft[1] + (q - LOFT)
            body = 0.0 if t < T(28) else 1.0
            x, k = loft[0], loft[2]
            k *= 1 + .035 * smooth((t - T(27.0)) / 1.2) + .018 * max(0.0, min(1.0, t / .8)) * (t < T(8))
            y += 10 * noise1(t * .5, 3)
            if t >= T(28):
                body = .90 + .9 * pulse(t, T(28), .10)
        else:
            e = 1 - q / LOFT
            e = clamp(e)
            x, y, k = (lerp(a, b, e) for a, b in zip(loft, loom))
            k *= lerp(1.035, 1, smooth((t - T(29.9)) / .8)) if t < T(40) else 1
            body = lerp(.92, .52, smooth((t - T(29.9)) / 1.2))
            y += 6 * noise1(t * .4, 3)
            x += 9 * noise1(t * .33, 4)
        if t >= T(29.9):                                # when the camera dives into the board he leaves through the top
            z, fx, fy, ax, ay, _ = s.cam(t)
            top = ay - (fy + 57) * z
            e = clamp(1 - q / LOFT)
            y += (top - (BY - 4 * SQ - 57)) * (1.0 + .25 * (z - 1)) * e
            x += (ax - BX - (fx - 4 * SQ) * z) * .55 * e
            k *= 1 + (z - 1) * .55 * e
        rot = .8 * noise1(t * .45, 5)
        # he pulls at every check
        for r in s.checks:
            if r["t"] >= T(80):
                a = 1.0 if r["i"] >= 47 else .5
                d = t - r["t"]
                if 0 <= d < 1.5:
                    y -= 30 * a * (math.exp(-d / .30) * min(1, d / .04))
                    rot += (3.6 if r["i"] % 4 == 1 else -3.6) * a * math.exp(-d / .35) * min(1, d / .04)
                    body += .55 * a * math.exp(-d / .30)
        for i, a in s.STRONG.items():
            d = t - s.plies[i]["t"]
            if 0 <= d < 1.5:
                y -= 46 * a * math.exp(-d / .26) * min(1, d / .04)
                rot += (5.5 if i % 4 == 3 else -5.5) * a * math.exp(-d / .30) * min(1, d / .04)
                body += 1.0 * a * math.exp(-d / .30)
        d = t - T(96)
        if 0 <= d < 2:
            y -= 40 * math.exp(-d / .35) * min(1, d / .04)
            body += .9 * math.exp(-d / .35)
        for b_ in (0, 1, 4) if t < T(6) else (28, 29):
            d = t - T(b_)
            if 0 <= d < 1:
                a = 2.6 if t < T(2) else 1.0
                rot += (1.6 if b_ % 2 else -1.6) * a * math.exp(-d / .17) * math.cos(d * 24)
                y -= 11 * a * math.exp(-d / .12) * min(1, d / .03)
        if T(32) <= t < T(80):                          # in the verse he only twitches a finger on the song's hits
            d = (t - T(36)) % (8 * P.BEAT)
            rot += 1.5 * math.exp(-d / .22) * min(1, d / .04)
            y -= 7 * math.exp(-d / .20) * min(1, d / .04)
        bar = 1.0
        if t >= T(29.9):
            bar = lerp(1.0, .78, smooth((t - T(29.9)) / 1.0))
        if t >= T(156):
            e = smooth((t - T(157.3)) / (T(159.4) - T(157.3)))
            body *= 1 - e
            bar = lerp(bar, 1.0, e)
        return x, y, k, rot, body, bar

    def cam(s, t):
        """board camera: zoom, focus (board px), anchor (screen), turn"""
        lz, fx, fy, ax, ay, turn = 0.0, 4 * SQ, 4 * SQ, BX, BY, 0.0
        for (t0, t1, t2, t3, zz, sqx, sqy, a_, soft, tn) in s.DIVES:
            if t0 <= t <= t3:
                if soft:
                    k = smooth((t - t0) / (t1 - t0)) if t < t1 else 1 - smooth((t - t2) / (t3 - t2)) if t > t2 else 1.0
                else:
                    k = whip((t - t0) / (t1 - t0), .52, .5) if t < t1 else 1 - whip((t - t2) / (t3 - t2), .36, .5) if t > t2 else 1.0
                z2 = zz * (1 + (.012 if soft else .035) * clamp((t - t0) / max(.01, t2 - t0)))
                fx, fy = lerp(fx, sqx * SQ, k), lerp(fy, (8 - sqy) * SQ, k)
                ax, ay = lerp(ax, a_[0], k), lerp(ay, a_[1], k)
                lz, turn = lerp(lz, math.log(z2), k), lerp(turn, tn, k)
        for b_, zz, sqx, sqy in s.PUSH:                 # the checks of the hunt: in on the hit, a slow way out
            d = t - T(b_)
            if -.25 < d < 1.35:
                k = clamp((d + .25) / .25) ** 3 if d < 0 else (1 - smooth((d - .10) / 1.05)) if d < 1.15 else 0.0
                fx, fy = lerp(fx, sqx * SQ, k), lerp(fy, (8 - sqy) * SQ, k)
                ax, ay = lerp(ax, 536, k), lerp(ay, 975, k)
                lz = lerp(lz, math.log(zz), k)
        z = math.exp(lz)
        tilt = 0.0
        if T(8) <= t < T(31):                           # time lapse: dead still in the song's silences, a jolt on its hits
            for b_, r_, z_ in ((8, -.8, 1.0), (12, 1.8, 1.030), (20, -1.9, 1.055), (26, 0.0, 1.0)):
                if t >= T(b_):
                    e = whip((t - T(b_)) / .55, .26, .5)
                    tilt, lz = lerp(tilt, r_, e), lerp(lz, math.log(z_), e)
            z = math.exp(lz)
        for n, b_ in enumerate((36, 44, 52, 60, 68, 76, 84, 92)):
            if t >= T(b_):
                tilt = lerp(tilt, (.55, -.60, .70, -.50, .60, -.65, .45, 0.0)[n], whip((t - T(b_)) / .6, .30, .5))
        ax += 7 * tilt
        z *= 1.004 + .009 * noise1(t * .20, 1)
        ax += 5 * noise1(t * .24, 2)
        ay += 4.5 * noise1(t * .22, 6)
        rot = .28 * noise1(t * .20, 7) + tilt + turn
        for r in s.plies:                               # the board feels the hits
            d = t - r["t"]
            if 0 <= d < .6:
                a = 2.2 if r["i"] in (47, 49, 65) else 1.3 if r["check"] else .8 if r["cap"] else .25
                if r["t"] < T(26):                      # time lapse: a pump on every move
                    a = 1.35 if r["cap"] else .95
                elif r["t"] < T(96):
                    a = 1.0 if r["i"] in s.STRONG or r["check"] else .8 if r["cap"] else .45
                ay += 7 * a * math.exp(-d / .06) * math.cos(d * 60)
                rot += .28 * a * math.exp(-d / .09) * math.sin(d * 48) * (1 if r["i"] % 2 else -1)
                z *= 1 + (.017 if r["t"] < T(96) else .010) * a * math.exp(-d / .10)
        # last pictures: a little higher, room for two lines
        k = smooth((t - T(150.0)) / .9)
        ay -= 46 * k
        return z, fx, fy, ax, ay, rot

    # t0 start, t1 there, t2 leave, t3 back, zoom, focus file/rank (0..8), anchor on screen, soft, turn.  Every dive arrives with a landing move
    DIVES = [
        (T(36.8), T(38.0), T(40.9), T(43.0), 1.62, 5.50, 2.60, (540, 968), False, 1.2),     # 10...Qh4: the king's side
        (T(42.8), T(44.0), T(46.7), T(48.8), 1.90, 5.62, 2.35, (540, 955), False, -1.6),   # 12.O-O: the king behind his pawns
        (T(52.8), T(54.0), T(57.2), T(58.2), 1.36, 5.05, 5.0, (540, 1060), False, .9),     # 14...f4: down with the pawns, step by step
        (T(56.9), T(58.0), T(61.2), T(62.2), 1.54, 5.40, 4.5, (540, 1000), False, -1.0),   # 15...g5
        (T(60.9), T(62.0), T(63.7), T(65.8), 1.78, 5.85, 3.7, (540, 960), False, 1.3),     # 16...g4
        (T(68.8), T(70.0), T(72.7), T(75.0), .765, 4.0, 4.0, (388, 1030), False, -3.4),     # 18...Qh3: the sheet makes room for the giant queen
        (T(78.9), T(80.0), T(84.8), T(87.0), 1.62, 5.55, 2.65, (540, 960), False, 1.0),    # the king steps out, 21...Qh2+
        (T(94.75), T(96.0), T(98.7), T(101.4), 1.66, 5.92, 3.35, (540, 975), False, 0),    # 24...Rxf4!!  rook, king and the whole queen
        (T(102.7), T(104.0), T(105.6), T(107.1), 1.50, 5.80, 2.75, (540, 965), False, 0),  # 25.Rxh2
        (T(107.0), T(108.0), T(110.6), T(113.4), 1.80, 4.55, 2.9, (540, 990), False, 0),   # 25...Rf3+!!
        (T(113.6), T(116.6), T(118.8), T(122.2), 1.115, 4.04, 4.2, (540, 925), True, 0),   # 26...Bg7
        (T(146.9), T(148.0), T(149.6), T(152.6), 1.72, 1.6, 5.1, (520, 960), False, 0),    # 33...Nc6+
    ]
    PUSH = [(124, 1.20, 3.7, 4.6), (132, 1.22, 3.5, 4.0), (136, 1.23, 3.4, 4.4), (140, 1.24, 3.35, 4.6), (144, 1.23, 3.3, 5.0)]      # beat, zoom, focus

    def bmat(s, t):
        z, fx, fy, ax, ay, rot = s.cam(t)
        m = skia.Matrix()
        m.postTranslate(-fx, -fy)
        m.postScale(z, z)
        m.postRotate(rot)
        m.postTranslate(ax, ay + s.alt(t))
        return m, z, rot

    @staticmethod
    def foot(sq, dy=0.0):
        """board px of a piece's foot on its square"""
        return (chess.square_file(sq) + .5) * SQ, (8 - chess.square_rank(sq)) * SQ - .135 * SQ + dy

    # ---------------------------------------------------------------- pieces in motion
    def piece_at(s, p, t):
        """board px, lift (0..1), turn, or None"""
        if p.dead and t >= p.dead[0] - .012:
            return None
        x, y = s.foot(p.path[0][1])
        lift = rot = 0.0
        for (ta, sa, _), (tb, sb, ply) in zip(p.path[:-1], p.path[1:]):
            r = s.plies[ply]
            if t >= tb:
                x, y = s.foot(sb)
                d = t - tb
                if d < .7:                              # an upright card wobbles after it lands
                    amp = (7.0 if r["check"] else 4.5) if tb >= T(26) else 2.4
                    dirx = chess.square_file(sb) - chess.square_file(sa)
                    rot = -amp * (1 if dirx >= 0 else -1) * math.exp(-d / .13) * math.cos(d * 30)
                continue
            D = s.move_time(r)
            if t > tb - D:
                k = (t - (tb - D)) / D
                e = s.move_ease(r, k)
                x0, y0 = s.foot(sa)
                x1, y1 = s.foot(sb)
                x, y = lerp(x0, x1, e), lerp(y0, y1, e)
                lift = math.sin(math.pi * clamp(k) ** .8) * (.5 if D < .2 else 1.0)
                dirx = x1 - x0
                rot = clamp(dirx / SQ, -2.5, 2.5) * 4.0 * math.sin(math.pi * k)
                if r["pc"] is p and s.pulled(r):        # the strings move him, not his own feet
                    lift = 0
                    h = 1.05 * SQ * math.sin(math.pi * clamp(k) ** .75)
                    e = smooth(k)
                    x, y = lerp(x0, x1, e), lerp(y0, y1, e) - h
                    rot = -20 * math.sin(2 * math.pi * clamp(k)) * (1 if dirx >= 0 else -1) - 7 * math.sin(math.pi * k)
                elif D < .2 and k > 0:
                    rot *= .6
            break
        return x, y, lift, rot

    def pulled(s, r):
        """White's answers to a check: there the strings do the moving"""
        i = r["i"]
        return r["white"] and i > 0 and s.plies[i - 1]["check"] and i >= 42

    def move_time(s, r):
        if s.pulled(r):
            return .40
        if r["t"] < T(26):
            return .17
        return {47: .30, 48: .26, 49: .24, 51: .55, 65: .24}.get(r["i"], .24 if r["t"] < T(96) else .21)

    def move_ease(s, r, k):
        if r["i"] in (47, 49, 65):
            return clamp(k) ** 3.2                      # falls onto the beat
        if r["i"] == 51:
            return smooth(k)
        return inout(k, 2.6) if r["t"] < T(26) else (clamp(k) ** 2.2 if r["check"] or r["cap"] else inout(k, 2.4))

    # ---------------------------------------------------------------- the king and his strings
    def tension(s, t):
        """0 slack .. 1 taut, and time since the last snap"""
        v, d0 = (.75, 9.0) if t < T(7) else (.10, 9.0)
        if T(7) <= t < T(9):
            v = lerp(.75, .10, smooth((t - T(7)) / .5))
        if t >= T(80):
            v = .22
        for i, a in s.STRONG.items():                   # a twitch: thicker for a moment, still behind the pieces
            d = t - s.plies[i]["t"]
            if 0 <= d < 1.2:
                v = max(v, .46 * a / 1.25 * math.exp(-max(0, d - .10) / .28) * min(1, d / .04) + .10)
                d0 = min(d0, d)
        if T(43.6) <= t < T(48.2):                      # 12.O-O: he hides, the strings stay tight above him
            v = max(v, .85 * smooth((t - T(43.6)) / .12) * (1 - smooth((t - T(46.6)) / .45)))
            d0 = min(d0, max(0, t - T(44)))
        ev = [(r["t"], T(P.LAND[r["i"] + 1]) if r["i"] < 65 else T(151)) for r in s.checks if r["t"] >= T(80)] + [(T(96), T(99.5))]
        for a, b in ev:
            if t >= a:
                k = 1.0 if t < b else math.exp(-(t - b) / .22)
                k *= min(1.0, (t - a) / .05)
                v = max(v, k * (1.0 if a >= T(96) else .8))
                d0 = min(d0, t - a) if t < b + .1 else d0
        if t >= T(151):
            v = lerp(lerp(1.0, .55, smooth((t - T(151)) / 1.2)), .75, s.closing(t))
        return v, d0

    def puppet(s, t):
        """screen position of the white king's foot, unit (px per square), turn, which picture (0 board card .. 1 close-up)"""
        k = s.closing(t)
        if k:
            return tuple(lerp(a, b, k) for a, b in zip(s._puppet(t), s._puppet(0.0)))
        return s._puppet(t)

    def _puppet(s, t):
        if t < T(7.0):
            a = s.alt(t)
            hx = 540 + 16 * math.sin(t * 2.1)
            hy = 1130 + (a - HANG) * 1.0
            hu = 430 * (1 + .10 * smooth((t - T(3.4)) / 1.6))
            hr = 5.0 * math.sin(t * 2.6 + .6) + 9 * pulse(t, T(4), .35) * math.sin((t - T(4)) * 11)
            k = whip((t - T(5.45)) / (T(7.0) - T(5.45)), .55, .55) if t > T(5.45) else 0
            if t > T(5.45):
                a0 = 0
                m, z, _ = s.bmat(t)
                bx, by = s.foot(chess.E1)
                q = m.mapXY(bx, by)
                p = clamp((t - T(5.45)) / (T(7.0) - T(5.45)))
                e = p ** 2.4
                hy = 1130 + 30 * math.sin(math.pi * p)
                return lerp(hx, q.x(), e), lerp(hy, q.y(), e ** 1.0), math.exp(lerp(math.log(hu), math.log(SQ * PSC * z), smooth(p) ** .9)), hr * (1 - p), 1 - smooth((p - .55) / .4)
            return hx, hy, hu, hr, 1.0
        if t >= T(151.0):                               # lifted off a5, he hangs in front of the empty squares
            m, z, _ = s.bmat(t)
            q = m.mapXY(*s.foot(chess.A5))
            k = inout((t - T(151.0)) / .80, 2.4)
            hx, hy = 590 + 9 * math.sin(t * 1.7), 818 + s.alt(t)
            rot = 17 * k + 5 * math.sin(t * 1.9) * k - 16 * math.sin(math.pi * k)
            return lerp(q.x(), hx, k), lerp(q.y(), hy, k) - 60 * math.sin(math.pi * k), math.exp(lerp(math.log(SQ * PSC * z), math.log(215), k)), rot, smooth(k * 1.4)
        p = s.wk
        m, z, brot = s.bmat(t)
        x, y, lift, rot = s.piece_at(p, t)
        d = t - T(7.0)
        if d < .6:
            rot += 5 * math.exp(-d / .12) * math.cos(d * 32)
        q = m.mapXY(x, y)
        # at a check the strings lift him a finger's breadth and hold him there
        for r in s.checks:
            a = r["t"]
            if a >= T(80) and r["i"] < 65:
                b = T(P.LAND[r["i"] + 1])
                if a <= t < b:
                    nxt = s.plies[r["i"] + 1]
                    up = .10 * min(1, (t - a) / .05) * (1 if nxt["pc"] is p else .8)
                    q = skia.Point(q.x(), q.y() - up * SQ * z)
                    rot += 6 * math.exp(-(t - a) / .22) * math.sin((t - a) * 24)
            elif a >= T(80) and a <= t < T(151):
                q = skia.Point(q.x(), q.y() - .10 * min(1, (t - a) / .05) * SQ * z)
                rot += 6 * math.exp(-(t - a) / .22) * math.sin((t - a) * 24)
        d = t - T(96)
        if 0 <= d < T(99.5) - T(96):
            e = min(1, d / .05) * (1 - smooth((d - .7) / .3))
            q = skia.Point(q.x(), q.y() - .12 * SQ * z * e)
            rot += 9 * math.exp(-d / .25) * math.sin(d * 23)
        return q.x(), q.y(), SQ * PSC * z, rot + brot, 0.0

    @property
    def wk(s):
        return next(p for p in s.pcs if p.pt == 6 and p.white)

    def holes(s, t):
        gx, gy, k, rot, _, _ = s.giant(t)
        k *= s.gk
        mx, my = s.g["bar_mid"]
        c, sn = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        out = []
        for hx, hy in s.g["holes"]:
            dx, dy = (hx - mx) * k, (hy - my) * k
            out.append((gx + dx * c - dy * sn, gy + dx * sn + dy * c))
        return out

    def grips(s, t, st=None):
        x, y, u, rot, _ = st or s.puppet(t)
        c, sn = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        out = []
        piv = .5
        for ax, ay in ATT:
            dx, dy = ax * u, -(ay - piv) * u
            out.append((x + dx * c - dy * sn, y - piv * u + dx * sn + dy * c))
        return out

    def string_path(s, a, b, i, t, slack, vib):
        """polyline from the control to the puppet: bows when slack, hums when plucked"""
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy) + 1e-6
        nx, ny = -dy / L, dx / L
        bow = (34, -46, 20, 40, -30)[i % 5] * slack * (1 + .35 * lerp(math.sin(t * (1.1 + .17 * i) + i), math.sin(i), s.closing(t)))
        bow = bow * min(1.0, 1500 / L + .35)
        p = skia.Path()
        # only the part on the screen needs points
        u0, u1 = 0.0, 1.0
        if abs(dy) > 1:
            k0, k1 = sorted(((-80 - a[1]) / dy, (H + 80 - a[1]) / dy))
            u0, u1 = max(u0, k0), min(u1, k1)
        if u1 <= u0:
            return None
        n = 34
        for j in range(n + 1):
            u = lerp(u0, u1, j / n)
            o = bow * math.sin(math.pi * u) + vib * math.sin(math.pi * u * (3 + i % 3)) * math.cos(t * 2 * math.pi * (11 + 1.7 * i))
            x, y = a[0] + dx * u + nx * o, a[1] + dy * u + ny * o
            p.moveTo(x, y) if j == 0 else p.lineTo(x, y)
        return p

    def stroke(s, col, w, alpha=255, blur=0.0, eff=None):
        p = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=w, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
        p.setColor(col)
        p.setAlpha(int(alpha))
        if blur:
            p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
        if eff:
            p.setPathEffect(eff)
        return p

    def thread(s, c, path, w, light=1.0, shadow=0.0, twist=True):
        """one red string with body, edge, sheen and twist"""
        if path is None:
            return
        if shadow:
            c.save()
            c.translate(.9 * w + 5, 1.4 * w + 8)
            c.drawPath(path, s.stroke(skia.ColorBLACK, w * 2.6 + 4, 26 * shadow))
            c.drawPath(path, s.stroke(skia.ColorBLACK, w * 1.7 + 2, 34 * shadow))
            c.drawPath(path, s.stroke(skia.ColorBLACK, w * .9, 40 * shadow))
            c.restore()
        f = lambda col: skia.Color(*(int(clamp(v * light, 0, 255)) for v in (skia.ColorGetR(col), skia.ColorGetG(col), skia.ColorGetB(col))))
        c.drawPath(path, s.stroke(f(RED_D), w * 1.38))
        c.drawPath(path, s.stroke(f(RED), w))
        if twist and w >= 7:
            q = skia.Path()
            q.addPoly([skia.Point(-.10 * w, -.5 * w), skia.Point(.12 * w, -.5 * w), skia.Point(.52 * w, .5 * w), skia.Point(.30 * w, .5 * w)], True)
            c.drawPath(path, s.stroke(f(RED_D), w, 165, 0, skia.Path1DPathEffect.Make(q, w * .82, 0, skia.Path1DPathEffect.kRotate_Style)))
        c.save()
        c.translate(-.22 * w, 0)
        c.drawPath(path, s.stroke(f(RED_L), max(.8, w * .16), 150))
        c.restore()

    def coil(s, c, t, light=1.0):
        """string wound around the control's grooves"""
        gx, gy, k, rot, _, _ = s.giant(t)
        k *= s.gk
        if gy < -300:
            return
        hh = s.g["bar_half"] * k * 1.02
        for (hx, hy), i in zip(s.holes(t), range(5)):
            n = 5 if i != 2 else 4
            w = 13 * k / s.gk
            c.save()
            c.translate(hx, hy)
            c.rotate(rot)
            for j in range(n):
                x = (j - (n - 1) / 2) * w * .92
                p = skia.Path()
                p.moveTo(x - w * .30, -hh * .97)
                p.quadTo(x + w * .15, 0, x + w * .30, hh * .99)
                s.thread(c, p, w * .86, light * (.82 + .10 * ((j * 7 + i * 3) % 3)), twist=False)
            c.restore()

    # ---------------------------------------------------------------- the world
    FLY = [  # picture, altitude, x, scale, turn, parallax, light: things that hang in the dark between the control and the board
        ("page3", 5350, 250, .95, -9, .62, .13), ("g_queen", 5000, 880, 1.05, 8, .70, .16), ("bigdia", 4450, 700, .72, 7, .80, .16), ("page1", 3900, 200, .85, 12, .86, .15),
        ("strip1", 4150, 800, .9, -14, 1.25, .30), ("g_knight", 3300, 150, .95, -6, .84, .17), ("page0", 2700, 760, 1.0, -8, .55, .12), ("g_rook", 2350, 930, .95, 5, .72, .15),
        ("strip0", 3350, 420, .9, 9, 1.3, .32), ("strip2", 1900, 700, .95, -8, 1.3, .32), ("page4", 1500, 300, .95, 6, .85, .16), ("g_bishop", 1250, 820, .95, -7, .88, .17), ("page2", 2100, 330, .9, -13, .8, .14),
    ]

    def picture(s, c, name, x, y, k, rot, light, alpha=1.0):
        im = s.im[name]
        r = .5 * math.hypot(im.width(), im.height()) * k
        if y + r < -20 or y - r > H + 20 or x + r < -20 or x - r > W + 20 or light <= .004:
            return
        c.save()
        c.translate(x, y)
        c.rotate(rot)
        c.scale(k, k)
        c.translate(-im.width() / 2, -im.height() / 2)
        put(s.buf, c.getTotalMatrix(), im, light, alpha)
        c.restore()

    def back(s, c, t):
        """the collage"""
        q = s.alt(t)
        z, fx, fy, ax, ay, rot = s.cam(t)
        px, py = ax - BX - (fx - 4 * SQ) * .10 * z, ay - BY - (fy - 4 * SQ) * .10 * z
        k = 1 + (z - 1) * .22
        amb = 1.0
        if T(80) <= t:
            amb = 1.12
        if T(96) <= t < T(151):
            amb = 1.22 + 1.9 * pulse(t, T(96), .22)
            for r in s.checks:
                if r["t"] > T(96):
                    amb += .75 * pulse(t, r["t"], .20)
        if T(114) < t < T(123):
            amb *= lerp(1, .55, smooth((t - T(114)) / .6) * (1 - smooth((t - T(121.5)) / .3)))
        # near the board: pages behind, giants at the sides, strips below.  The set changes with the music
        if q < 2600:
            u = t * 1.0
            sets = s.scenery(t)
            for (name, x, y, sc, r, par, li), al in sets:
                yy = y + q * par + py * (1.6 - par) + 10 * math.sin(u * .35 + x)
                xx = x + px * (1.6 - par) - (u * 5.0 * (1.15 - par)) % 60 * 0 + 14 * math.sin(u * .27 + y * .01)
                xx, yy = 540 + (xx - 540) * k, 960 + (yy - 960) * k
                s.picture(c, name, xx, yy, sc * k, r + 1.2 * math.sin(u * .21 + x), li * amb * al * s.LIFT)
        if q > 60 or t < T(8):
            for name, a, x, sc, r, par, li in s.FLY:
                y = 960 + (q - a) * par
                if t > T(27.5) and t < T(30.0):
                    li = li * (1 + 1.0 * pulse(t, T(28), .5))
                k = s.closing(t)
                s.picture(c, name, x + 10 * lerp(math.sin(t * .5 + a), math.sin(a), k), y, sc, r + 1.5 * lerp(math.sin(t * .3 + a), math.sin(a), k), li)

    # the collage: from which beat, and which pictures (name, x, y, scale, turn, parallax, light).  A new page on every hit of the song
    LIFT = 1.5                                          # collage behind the board, so that it reads on a phone

    @staticmethod
    def _sets():
        first = [("page0", 260, 300, .92, -7, .55, .15), ("page3", 860, 330, .95, 6, .60, .13), ("g_knight", 120, 330, .62, -6, .75, .20), ("g_queen", 985, 300, .66, 7, .75, .19),
                 ("page1", 300, 1640, .85, 5, .7, .14), ("g_pawn", 905, 1700, .52, 9, .85, .17), ("strip0", 380, 1800, .85, -4, 1.05, .20)]
        out = [(-9, first)]
        L = [("page4", 200, 330, .98, -9), ("page1", 170, 320, .95, 8), ("bigdia", 150, 330, .68, -10), ("page2", 190, 300, .95, 9), ("page0", 180, 330, .95, -7), ("page3", 200, 310, .95, 10)]
        Rr = [("bigdia", 890, 310, .66, 9), ("page3", 930, 320, .95, -7), ("page0", 930, 300, .95, 10), ("page4", 910, 330, .95, -9), ("page1", 900, 320, .95, 7), ("page2", 930, 310, .95, -8)]
        G = ["g_knight2", "g_rook", "g_queen", "g_bishop", "g_pawn", "g_knight"]
        Q = ["page2", "page0", "page4", "page1", "page3"]
        for n, b in enumerate((12, 20, 30, 36, 44, 52, 60, 68, 76, 84, 96, 100, 108, 116, 124, 132, 140, 150)):
            l, r = L[n % 6], Rr[(n * 5) % 6]
            if l[0] == r[0]:
                r = Rr[(n * 5 + 1) % 6]
            q = next(x for x in Q[n % 5:] + Q[:n % 5] if x not in (l[0], r[0]))
            side = n % 2
            up = G[(n + 3) % 6]
            pics = [(l[0], l[1], l[2], l[3], l[4], .55, .135), (r[0], r[1], r[2], r[3], r[4], .60, .13),
                    (up, 95 if side else 985, 320, .56, -8 if side else 8, .75, .20),
                    (q, 850 if side else 260, 1655, .85, -6 if side else 6, .7, .14), (G[n % 6], 165 if side else 925, 1700, .52, -10 if side else 9, .85, .19),
                    (f"strip{n % 3}", 640 if side else 430, 1815, .88, 5 if side else -4, 1.05, .21)]
            out.append((b, pics))
        return out

    SETS = _sets.__func__()

    def scenery(s, t):
        """the current set of pictures; a new one slides in over half a second"""
        n = max(i for i, (b, _) in enumerate(s.SETS) if t >= T(b))
        out, D = [], .42
        t0 = T(s.SETS[n][0])
        k = whip((t - t0) / D, .34, .5) if n and s.SETS[n][0] not in (30, 150) else 1.0
        for pics, e in ((s.SETS[n - 1][1] if k < 1 else [], k), (s.SETS[n][1], k - 1)):       # e: 0 in place, +-1 gone
            for (name, x, y, sc, r, par, li) in pics:
                d = -1 if x < 540 else 1
                if y < 900:
                    out.append(((name, x + d * 620 * abs(e), y - 60 * abs(e), sc, r + d * 16 * abs(e), par, li), 1.0))
                else:
                    out.append(((name, x + d * 160 * abs(e), y + 560 * abs(e), sc, r + d * 12 * abs(e), par, li), 1.0))
        return out

    def turning(s, t):
        """true while a new page slides in"""
        return any(b not in (-9, 30, 150) and T(b) - .02 < t < T(b) + .26 for b, _ in s.SETS)

    def puppeteer(s, c, t):
        gx, gy, k, rot, body, bar = s.giant(t)
        k *= s.gk
        mx, my = s.g["bar_mid"]
        if gy < -700 or gy > H + 300:
            return
        c.save()
        c.translate(gx, gy)
        c.rotate(rot)
        c.scale(k, k)
        c.translate(-mx, -my)
        put(s.buf, c.getTotalMatrix(), s.gbar, bar)
        if body > .003:
            put(s.buf, c.getTotalMatrix(), s.gbody, min(1.8, body), clamp(body / .22))
        c.restore()

    def queenpos(s, t):
        """18...Qh3: she comes in from the right on the beat and leaves again"""
        a, b = T(68.95), T(72.75)
        if not a < t < b + .75:
            return None
        k = whip((t - a) / (T(70.6) - a), .60, .55)
        o = whip((t - b) / .75, .45, .5) if t > b else 0.0
        d = t - T(70)
        x = lerp(1700, 838, k) - 16 * max(0, d) + 940 * o
        r = lerp(16, 3.0, k) + (3.2 * math.exp(-d / .16) * math.sin(d * 24) if d > 0 else 0) + 12 * o
        return x, 1800.0, 860.0, r

    def bigqueen(s, c, t):
        p = s.queenpos(t)
        if not p:
            return
        x, y, u, r = p
        k = u / s.qu
        for lay, f, ox, oy, al in ((s.queensh, 4.0, 26, 34, .75), (s.queen, 1.0, 0, 0, 1.0)):
            c.save()
            c.translate(x + ox, y + oy)
            c.rotate(r)
            c.scale(k * f, k * f)
            c.translate(-(s.qa[0] + (120 if f > 1 else 0)) / f, -(s.qa[1] + (120 if f > 1 else 0)) / f)
            put(s.buf, c.getTotalMatrix(), lay, 1.0, al)
            c.restore()

    def marks(s, c, t):
        """from and to square of the last move: a printed frame"""
        r = None
        for x in s.plies:
            if t >= x["t"] - .02:
                r = x
        if r is None or t < T(8) - .02:
            return
        d = t - r["t"]
        a = clamp(d / .05) if d < .05 else 1.0
        for sq, al, w in ((r["frm"], 105, 3.5), (r["to"], 205, 5.0)):
            x, y = chess.square_file(sq) * SQ, (7 - chess.square_rank(sq)) * SQ
            i = 4.5
            p = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=w, Color=skia.Color(22, 22, 24, int(al * a)))
            c.drawRect(skia.Rect(x + i, y + i, x + SQ - i, y + SQ - i), p)
            c.drawRect(skia.Rect(x, y, x + SQ, y + SQ), skia.Paint(Color=skia.Color(0, 0, 0, int((26 if sq == r["frm"] else 20) * a))))

    def header(s, c, t):
        """imprint at the foot of the sheet"""
        g = s.f["ital"]
        g.setSize(27)
        c.drawString("CamefromXegave", SQ * 8 - 2 - g.measureText("CamefromXegave"), SQ * 8 + 29, g, skia.Paint(Color=skia.Color(88, 88, 92), AntiAlias=True))

    def label(s, c, t):
        """last move on a paper tab, glued over the strings"""
        r = None
        for x in s.plies:
            if t >= x["t"] - .02:
                r = x
        if r is None or s.alt(t) > 2500:
            return
        m, z, rot = s.bmat(t)
        f = s.f["bold"]
        f.setSize(39)
        txt = f"{r['no']}{'. ' if r['white'] else '... '}{r['san']}" + {47: "!!", 49: "!!"}.get(r["i"], "")
        w = f.measureText(txt)
        c.save()
        c.concat(m)
        c.translate(-8, -53)
        c.rotate(-.8)
        q = skia.Path()
        pts = [(-6, 1), (w + 26, -2), (w + 31, 7), (w + 25, 15), (w + 30, 24), (w + 24, 33), (w + 28, 41), (-4, 43), (-9, 34), (-4, 25), (-10, 14), (-5, 8)]
        q.addPoly([skia.Point(*p) for p in pts], True)
        c.save()
        c.translate(3, 5)
        c.drawPath(q, skia.Paint(Color=skia.Color(0, 0, 0, 100), AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 4)))
        c.restore()
        c.drawPath(q, skia.Paint(Color=skia.Color(247, 247, 244), AntiAlias=True))
        c.drawString(txt, 9, 34, f, skia.Paint(Color=skia.Color(20, 20, 22), AntiAlias=True))
        c.restore()

    def boardlayer(s, c, t):
        q = s.alt(t)
        if q > 2500:
            return
        m, z, rot = s.bmat(t)
        u = C.UP
        c.save()
        c.concat(m)
        c.translate(14, 26)
        c.scale(4 / u, 4 / u)
        ox = -(C.M_L * u + s.bpad + 160) / 4
        oy = -(C.M_T * u + s.bpad + 160) / 4
        c.translate(ox, oy)
        put(s.buf, c.getTotalMatrix(), s.bshadow, 1.0, .85)
        c.restore()
        c.save()
        c.concat(m)
        c.save()
        c.scale(1 / u, 1 / u)
        c.translate(-(C.M_L * u + s.bpad), -(C.M_T * u + s.bpad))
        put(s.buf, c.getTotalMatrix(), s.board)
        c.restore()
        s.marks(c, t)
        s.header(c, t)
        s.walk(c, t)
        # slack strings lie over the squares but behind the pieces
        ten, _ = s.tension(t)
        st = s.puppet(t)
        if not s.infront(t, ten) and T(7) <= t < T(151):
            c.restore()
            s.strings(c, t, st, under=True)
            c.save()
            c.concat(m)
        king = None
        todo = []
        for p in s.pcs:
            a = s.piece_at(p, t)
            if a is None:
                continue
            if p is s.wk:
                if t < T(7) or t >= T(151):
                    continue
                king = p
            todo.append((p, a))
        air = lambda e: e[1][2] > .02 or (e[0] is s.wk and s.flying(t))
        todo.sort(key=lambda e: (air(e), e[1][1]))
        iv = skia.Matrix()
        m.invert(iv)
        # pieces at rest are painted once per position and reused as layers
        calm = []

        def flush():
            if calm:
                im, ox, oy = s.layer(tuple((p.pt, p.white, x, y) for p, x, y in calm))
                c.save()
                c.translate(ox, oy)
                c.scale(1 / 2.0, 1 / 2.0)
                put(s.buf, c.getTotalMatrix(), im)
                c.restore()
                calm.clear()
        for p, (x, y, lift, r) in todo:
            if p is not king and not lift and abs(r) < .03:
                calm.append((p, x, y))
                continue
            flush()
            sp = s.sp[p.pt, p.white]
            h = 0.0
            if p is king:                               # his place comes from the strings
                x_, y_, u_, r_, _ = st
                v = iv.mapXY(x_, y_)
                h = max(0.0, (y - v.y()) / SQ) if not s.flying(t) else .8
                x, y, r = v.x(), v.y(), r_ - rot
            o = 5 + 26 * lift + 24 * h
            sp.shadow.draw(c, x + o * .8, y + o * .55 + (h * SQ * .5 if h else 0), SQ * PSC, r, skia.Paint(Alphaf=.42 - .10 * lift))
            k = PSC * (1 + .10 * lift)
            sp.draw(c, x, y - 10 * lift, SQ * k, r, pivot=.0)
        flush()
        k = smooth((t - T(114.6)) / .40) * (1 - smooth((t - T(119.2)) / .28))
        if k > 0:
            bx, by = s.foot(chess.G7, -.38 * SQ)
            g = skia.GradientShader.MakeRadial(skia.Point(bx, by), 4.6 * SQ, [skia.Color(0, 0, 0, 0), skia.Color(0, 0, 0, 0), skia.Color(0, 0, 0, int(138 * k)), skia.Color(0, 0, 0, int(165 * k))], [0, .16, .52, 1])
            c.drawRect(skia.Rect(-C.M_L - 4, -C.M_T - 4, 8 * SQ + C.M_L + 4, 8 * SQ + C.M_B + 4), skia.Paint(Shader=g, AntiAlias=True))
        s.thrown(c, t)
        s.pops(c, t)
        c.restore()

    def layer(s, key):
        """a row or more of resting pieces as one picture (2 px per board px)"""
        if key in s.layers:
            return s.layers[key]
        if len(s.layers) > 14:
            s.layers.pop(next(iter(s.layers)))
        y0, y1 = min(k[3] for k in key) - 1.25 * SQ, max(k[3] for k in key) + .45 * SQ
        x0, x1 = -.35 * SQ, 8.35 * SQ
        a, sf = surface(int((y1 - y0) * 2), int((x1 - x0) * 2))
        g = sf.getCanvas()
        g.clear(skia.ColorTRANSPARENT)
        g.scale(2, 2)
        g.translate(-x0, -y0)
        for pt, w, x, y in key:
            sp = s.sp[pt, w]
            sp.shadow.draw(g, x + 4, y + 2.8, SQ * PSC, 0, skia.Paint(Alphaf=.42))
            sp.draw(g, x, y, SQ * PSC)
        s.layers[key] = (Layer(a, True, 3), x0, y0)
        return s.layers[key]

    def infront(s, t, ten):
        return ten >= .5 and not T(36) < t < T(80)

    def flying(s, t):
        for r in s.plies:
            if s.pulled(r) and r["pc"] is s.wk and r["t"] - s.move_time(r) < t < r["t"]:
                return True
        return False

    def thrown(s, c, t):
        """captured pieces: knocked over and swept off the board"""
        for r in s.plies:
            p = r["cap"]
            if not p:
                continue
            d = t - (r["t"] - .012)
            if 0 <= d < 1.6:
                x0, y0 = s.foot(r["capsq"])
                xa, ya = s.foot(r["frm"])
                dx, dy = x0 - xa, y0 - ya
                if r["ep"]:
                    dx, dy = SQ, -.2 * SQ
                L = math.hypot(dx, dy) or 1
                big = r["i"] in (47, 48)
                v = 1750 if r["t"] < T(80) else 1500
                vx, vy = dx / L * v, dy / L * v * .75 - 760
                if abs(vx) < 260:
                    vx = 420 if (r["i"] % 4 < 2) else -420
                g = 4200
                if r["i"] == 47:
                    vx, vy, g = vx * .62, vy * .9, 3000
                if r["i"] == 48:                        # the queen tumbles across the whole board
                    vx, vy, g = -640, -930, 2150
                e = d
                x, y = x0 + vx * e, y0 + vy * e + g * e * e / 2
                rot = (1 if vx > 0 else -1) * (620 if not big else 230 if r["i"] == 48 else 420) * e
                sp = s.sp[p.pt, p.white]
                sp.shadow.draw(c, x + 20, y + 30, SQ * PSC, rot, skia.Paint(Alphaf=.30), pivot=.4)
                sp.draw(c, x, y, SQ * PSC * (1 + .5 * e), rot, pivot=.4)

    def pops(s, c, t):
        """!! made of red paper with a white edge"""
        for i, b, size in ((47, 102.5, 1.0), (49, 111.5, .92)):
            r = s.plies[i]
            d = t - r["t"]
            if d < 0 or t > T(b):
                continue
            x, y = s.foot(r["to"])
            k = size * (1 + 1.5 * math.exp(-d / .045) - .16 * math.exp(-((d - .14) / .05) ** 2)) * (1 - smooth((t - T(b) + .16) / .16))
            if k < .02:
                continue
            c.save()
            c.translate(x + .60 * SQ, y - 1.02 * SQ)
            c.rotate(9 + 3 * math.exp(-d / .2) * math.sin(d * 40))
            c.scale(k, k)
            q = skia.Path()
            for ox in (-24, 24):
                q.addPoly([skia.Point(ox - 17, -52), skia.Point(ox + 17, -52), skia.Point(ox + 9, 16), skia.Point(ox - 9, 16)], True)
                q.addCircle(ox, 38, 13.5)
            c.save()
            c.translate(7, 10)
            c.drawPath(q, s.stroke(skia.ColorBLACK, 34, 120, 5))
            c.restore()
            c.drawPath(q, s.stroke(skia.Color(20, 20, 22), 31))
            c.drawPath(q, s.stroke(skia.Color(250, 250, 248), 25))
            c.drawPath(q, s.stroke(RED, 7))
            c.drawPath(q, skia.Paint(Color=RED, AntiAlias=True))
            c.restore()

    def walk(s, c, t):
        """the end: the red thread shows his whole way, pinned on every square"""
        if t < T(150.0):
            return
        pts = [s.foot(chess.parse_square(q), -.36 * SQ) for q in P.WALK]
        t0, step = T(P.WALK_T[0]), (T(P.WALK_T[1]) - T(P.WALK_T[0])) / (len(pts) - 1)
        n = (t - t0) / step
        for i in range(len(pts) - 1):
            k = smooth(n - i)
            if k <= 0:
                break
            a, b = pts[i], pts[i + 1]
            p = skia.Path()
            p.moveTo(*a)
            m = (lerp(a[0], b[0], k), lerp(a[1], b[1], k))
            sag = 9 * k
            p.quadTo((a[0] + m[0]) / 2, (a[1] + m[1]) / 2 + sag, *m)
            s.thread(c, p, 8, 1.0, 1.0)
        for i, (x, y) in enumerate(pts):
            d = t - (t0 + (i - .15) * step)
            if d < 0:
                break
            k = 1 + .8 * math.exp(-d / .05)
            c.drawCircle(x + 5, y + 8, 13 * k, skia.Paint(Color=skia.Color(0, 0, 0, 90), AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 3)))
            c.drawCircle(x, y, 13 * k, skia.Paint(Color=skia.Color(18, 18, 20), AntiAlias=True))
            c.drawCircle(x, y, 10.5 * k, skia.Paint(Color=skia.Color(244, 244, 242), AntiAlias=True))
            c.drawCircle(x - 3 * k, y - 3 * k, 3.4 * k, skia.Paint(Color=skia.Color(255, 255, 255), AntiAlias=True))

    def strings(s, c, t, st, under=False):
        ten, d0 = s.tension(t)
        q = s.alt(t)
        hs, gs = s.holes(t), s.grips(t, st)
        u = st[2]
        if t < T(7):
            w = lerp(8.5, 13.5, clamp((q - HANG) / (LOFT - HANG)))
        elif t < T(33) and q > 0:
            w = lerp(2.9, 12.5, clamp(q / LOFT))
        elif t >= T(151):
            w = lerp(lerp(7.5, 6.5, smooth((t - T(151)) / 1.0)), 13.5, clamp(q / LOFT))
        else:
            w = lerp(2.9 if t < T(80) else 3.6, 7.8, clamp((ten - .1) / .9))
        vib = 16 * math.exp(-d0 / .17) if d0 < 1.2 else 0.0
        if t < T(6):
            for b in (0, 1, 4):
                if t >= T(b):
                    vib += 13 * math.exp(-(t - T(b)) / .16)
        if T(28) <= t < T(30):
            vib += 13 * math.exp(-(t - T(28)) / .18)
        slack = (1 - ten) * (lerp(1.6, 1.0, s.closing(t)) if t >= T(151) else 1.0)
        light = lerp(.58 if t < T(80) else .70, 1.08, ten) if T(8) < t < T(151) and q < 400 else 1.0
        sh = 0.0 if q > 1500 else (.55 if under else 1.0)
        for i in (0, 4, 1, 3, 2):
            p = s.string_path(hs[i], gs[i], i, t, slack, vib)
            s.thread(c, p, w * (1.0 if i != 2 else .92), light * (1 - .10 * (i % 2)), sh)
        if not under:
            for x, y in gs:                             # knots
                c.drawCircle(x, y, w * .95, skia.Paint(Color=RED_D, AntiAlias=True))
                c.drawCircle(x - .1 * w, y - .1 * w, w * .72, skia.Paint(Color=RED, AntiAlias=True))

    def pawn_strings(s, c, t):
        """28.dxc6 and 31.exd5 are forced too: a spare string grabs the pawn"""
        for i in (54, 60):
            r = s.plies[i]
            a, b = r["t"] - .52, r["t"] + .16
            if a < t < b:
                x, y, lift, rot = s.piece_at(r["pc"], t)
                m, z, _ = s.bmat(t)
                q = m.mapXY(x, y - .62 * SQ)
                h = s.holes(t)[2]
                k = smooth((t - a) / .11) if t < r["t"] else 1 - smooth((t - r["t"]) / .16)
                e = (lerp(h[0], q.x(), k), lerp(h[1], q.y(), k))
                p = s.string_path(h, e, 2, t, 0, 9 * math.exp(-max(0, t - a - .11) / .1))
                s.thread(c, p, 7.6, 1.08, 1.0)
                c.drawCircle(e[0], e[1], 8, skia.Paint(Color=RED_D, AntiAlias=True))
                c.drawCircle(e[0] - 1, e[1] - 1, 6, skia.Paint(Color=RED, AntiAlias=True))

    STRONG = {19: 1.0, 27: .7, 29: .8, 31: 1.0, 35: 1.25, 45: 1.0}      # 10...Qh4 14...f4 15...g5 16...g4 18...Qh3 23...Nb4
    TAGPOS = {41: (2.95, 2.55), 49: (3.0, 2.55), 53: (6.15, 5.5), 57: (6.2, 5.5), 59: (5.4, 5.5), 61: (4.9, 5.5), 63: (4.0, 5.5), 65: (2.0, 4.45)}      # file, rank

    def tag(s, c, t):
        """black label tied to the king: how many legal moves White has"""
        for i, (a, b) in P.TAGS.items():
            a, b = T(a), T(b)
            if not a <= t <= b:
                continue
            n = s.plies[i]["legal"]
            x, y, u, _, _ = s.puppet(t)
            d = t - a
            k = 1 + .5 * math.exp(-d / .04)
            k *= 1 - smooth((t - b + .10) / .10)
            if k < .03:
                return
            m, zz, _ = s.bmat(t)
            o = m.mapXY(s.TAGPOS[i][0] * SQ, (8 - s.TAGPOS[i][1]) * SQ)
            f = s.f["px"]
            f.setSize(54)
            t1, t2 = "legal moves: ", str(n)
            w1, w2 = f.measureText(t1), f.measureText(t2)
            w, h = w1 + w2 + 44, 72
            cx, cy = clamp(o.x(), w / 2 + 34, W - w / 2 - 70), clamp(o.y(), 170, 1430)
            gx, gy = s.grips(t)[2]
            q = skia.Path()
            q.moveTo(gx, gy)
            q.quadTo((gx + cx) / 2, (gy + cy) / 2 + 26, cx, cy)
            s.thread(c, q, 4.5, 1.05, .8)
            c.save()
            c.translate(cx, cy)
            c.rotate(-2.0 + 5 * math.exp(-d / .16) * math.sin(d * 30))
            c.scale(k, k)
            c.drawRect(skia.Rect(-w / 2 + 6, -h / 2 + 9, w / 2 + 6, h / 2 + 9), skia.Paint(Color=skia.Color(0, 0, 0, 110), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 6)))
            c.drawRect(skia.Rect(-w / 2 - 4, -h / 2 - 4, w / 2 + 4, h / 2 + 4), skia.Paint(Color=skia.Color(248, 248, 246), AntiAlias=True))
            c.drawRect(skia.Rect(-w / 2, -h / 2, w / 2, h / 2), skia.Paint(Color=skia.Color(8, 8, 9), AntiAlias=True))
            c.drawString(t1, -w / 2 + 22, 18, f, skia.Paint(Color=skia.Color(248, 248, 246), AntiAlias=True))
            c.drawString(t2, -w / 2 + 22 + w1, 18, f, skia.Paint(Color=skia.Color(255, 44, 48), AntiAlias=True))
            c.restore()

    def draw(s, c, t, bg=None):
        """the world at time t; bg = the collage, already painted for this frame"""
        q = s.alt(t)
        if bg is None:
            c.clear(skia.Color(5, 5, 6))
            s.back(c, t)
        else:
            np.copyto(s.buf, bg)
        s.puppeteer(c, t)
        s.bigqueen(c, t)
        s.boardlayer(c, t)
        st = s.puppet(t)
        ten, _ = s.tension(t)
        front = t < T(7) or t >= T(151) or s.infront(t, ten) or q > 200
        hero = t < T(7) or t >= T(151)
        if front and not hero:
            s.strings(c, t, st)
        if hero:                                        # the close-up king: his strings run in front of him to their knots
            x, y, u, r, k = st
            if y < H + 900:
                if k > .01:
                    if t >= T(151):
                        s.sp[6, True].shadow.draw(c, x + 34, y + 46, u, r, skia.Paint(Alphaf=.38), pivot=.5)
                    s.hero["dark" if t < T(7) else "paper"].draw(c, x, y, u, r, pivot=.5)
                if k < .99:
                    s.sp[6, True].draw(c, x, y, u, r, skia.Paint(Alphaf=1 - k), pivot=.5)
            s.strings(c, t, st)
        s.coil(c, t, lerp(.85, 1.0, clamp(q / 3000)))
        s.pawn_strings(c, t)
        s.label(c, t)
        s.tag(c, t)

    # ---------------------------------------------------------------- subtitles (fixed to the screen)
    def subtitle(s, c, t):
        for a, b, txt in P.SUBS:
            a, b = T(a), T(b)
            if not a <= t < b:
                continue
            f = s.f["px"]
            lines = txt.split("|")
            size = 60
            f.setSize(size)
            y = 1545.0 if len(lines) == 1 else 1500.0
            for ln in lines:
                parts, red = [], False
                buf = ""
                for ch in ln:
                    if ch in "{}":
                        parts.append((buf, red))
                        buf, red = "", ch == "{"
                    else:
                        buf += ch
                parts.append((buf, red))
                parts = [p for p in parts if p[0]]
                w = sum(f.measureText(p[0]) for p in parts)
                x = 530 - w / 2
                yy = y + 2 * noise1(t * 1.3, 9)
                c.drawRect(skia.Rect(x - 20, yy - 48, x + w + 20, yy + 20), skia.Paint(Color=skia.Color(4, 4, 5), AntiAlias=True))
                for p, r in parts:
                    c.drawString(p, x, yy, f, skia.Paint(Color=skia.Color(255, 44, 48) if r else skia.Color(248, 248, 246), AntiAlias=True))
                    x += f.measureText(p)
                y += 72

    # ---------------------------------------------------------------- film
    def film_assets(s):
        w, h = int(W * s.R), int(H * s.R)
        r = np.random.default_rng(3)
        g = r.normal(0, 1, (h + 256, w + 256)).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), .75 * max(s.R, .5))
        s.grain = (g / g.std()).astype(np.float32)
        Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.hypot((X / w - .5) * 1.05, (Y / h - .5) * .95)
        s.vig = (1 - .36 * np.clip((d - .36) / .42, 0, 1) ** 1.7).astype(np.float32)

    def dust(s, c, i):
        """specks and hairs; a new handful every second frame"""
        r = np.random.default_rng(900 + i // 2)
        for _ in range(int(r.poisson(3.2))):
            x, y = r.uniform(0, W), r.uniform(0, H)
            v = 235 if r.random() < .72 else 10
            q = min(5.5, r.exponential(1.9) + .9)
            p = skia.Paint(Color=skia.Color(v, v, v, int(r.uniform(90, 210))), AntiAlias=True)
            if r.random() < .75:
                c.drawOval(skia.Rect(x - q, y - q * r.uniform(.4, 1), x + q, y + q * r.uniform(.4, 1)), p)
            else:
                h = skia.Path()
                h.moveTo(x, y)
                a = r.uniform(0, 6.3)
                L = r.uniform(18, 70)
                h.cubicTo(x + L * math.cos(a), y + L * math.sin(a), x + L * math.cos(a + 1.2), y + L * math.sin(a + .8), x + L * 1.4 * math.cos(a + .6), y + L * 1.4 * math.sin(a + .6))
                p.setStyle(skia.Paint.kStroke_Style)
                p.setStrokeWidth(r.uniform(1.0, 2.0))
                c.drawPath(h, p)

    def speed(s, t):
        """rough picture speed in px per frame -> how many instants to average"""
        e = 1 / 60
        v = abs(s.alt(t + e) - s.alt(t - e))
        a, b = s.cam(t - e), s.cam(t + e)
        m1, m2 = s.bmat(t - e)[0], s.bmat(t + e)[0]
        for q in ((0, 0), (944, 944), (944, 0), (0, 944)):
            p1, p2 = m1.mapXY(*q), m2.mapXY(*q)
            v = max(v, min(math.hypot(p1.x() - p2.x(), p1.y() - p2.y()), 900) if s.alt(t) < 2500 else 0)
        if s.turning(t):                                # sliding pages want blur too
            v = max(v, 61)
        s.speed_cam = v
        a, b = s.queenpos(t - e), s.queenpos(t + e)
        if a and b:
            v = max(v, abs(a[0] - b[0]))
        k1, k2 = s.puppet(t - e), s.puppet(t + e)
        v = max(v, .8 * math.hypot(k1[0] - k2[0], k1[1] - k2[1]) if abs(k1[1]) < 4000 else 0)
        mv = 0
        if s.alt(t) < 2500:
            for r in s.plies:
                if r["t"] - s.move_time(r) - .02 < t < r["t"] + .02:
                    mv = max(mv, 26)
                if r["cap"] and r["t"] - .02 < t < r["t"] + .55:
                    mv = max(mv, 50)
        return max(v, mv)

    def raw(s, t, R, n, shutter):
        w, h = int(W * R), int(H * R)
        if (w, h) not in s.surf:
            s.surf[w, h] = surface(h, w)
        s.buf, sf = s.surf[w, h]
        c = sf.getCanvas()
        acc, bg = np.zeros((h, w, 3), np.float32), None
        if n > 1 and abs(s.alt(t + .017) - s.alt(t - .017)) < 6 and s.speed_cam < 60:
            c.save()
            c.scale(R, R)
            c.clear(skia.Color(5, 5, 6))
            s.back(c, t)
            c.restore()
            bg = s.buf.copy()
        for j in range(n):
            tt = t + ((j + .5) / n - .5) * shutter / P.FPS if n > 1 else t
            c.save()
            c.scale(R, R)
            s.draw(c, max(tt, -.02), bg)
            c.restore()
            accum(acc, s.buf)
        return np.sqrt(acc / n)

    def frame(s, i, sub=True):
        t = i / P.FPS
        R = s.R
        v = s.speed(t)
        n = 1 if v < 3 else int(clamp(math.ceil(v * .75 / 5), 4, 28))
        if v > 160 and R > .6:                          # everything is smeared: half size is enough
            a = s.raw(t, R / 2, n, .78)
            a = cv2.resize(a, (int(W * R), int(H * R)), interpolation=cv2.INTER_CUBIC)
        else:
            a = s.raw(t, R, n, .72)
        gain = 1 + .020 * noise1(t * 13, 20) + .014 * noise1(t * 5, 21)
        gain += .26 * pulse(t, T(96), .06) + .12 * pulse(t, T(108), .07) + .12 * pulse(t, T(148), .07) + .10 * pulse(t, T(28), .09)
        w, h = int(W * R), int(H * R)
        if "ov" not in s.surf:
            s.surf["ov"] = surface(h, w)
        o, sf = s.surf["ov"]
        c = sf.getCanvas()
        c.clear(skia.ColorTRANSPARENT)
        c.save()
        c.scale(R, R)
        s.dust(c, i)
        if sub:
            s.subtitle(c, t)
        c.restore()
        r = np.random.default_rng(i)
        gy, gx = int(r.integers(0, 256)), int(r.integers(0, 256))
        return finish(a, s.vig, np.float32(gain), o, s.grain[gy:gy + h, gx:gx + w])


if __name__ == "__main__":
    import time
    t0 = time.time()
    S = Stage(1.0)
    print("load", round(time.time() - t0, 1))
    out = P.ROOT / "build/edits/puppet-king/stills"
    out.mkdir(parents=True, exist_ok=True)
    for b in sys.argv[1:]:
        t0 = time.time()
        i = int(clamp(round(T(float(b)) * 30), 0, P.NF - 1))
        im = S.frame(i)
        cv2.imwrite(str(out / f"b{float(b):06.2f}.png"), im[..., ::-1])
        print(b, "frame", i, "%.2f s" % (time.time() - t0), flush=True)
