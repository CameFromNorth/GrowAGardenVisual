"""Light and energy: bloom with star streaks, blue fire, speed lines, screentone, impact frames, the ball of light."""
import math

import cv2
import numpy as np

import ink
from stadium import H, W, vn

BLUE = np.array([38, 116, 255], np.float32)             # electric blue, the only colour
ICE = np.array([196, 222, 255], np.float32)
COLD = np.array([214, 226, 244], np.float32)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def bloom(E, big=1.0, star=0.0, haze=1.0, ang=0.0):
    """E: light at quarter size (float32 RGB, may be far above 1) -> glow at quarter size"""
    s = E.shape[1] / 270
    out = .55 * cv2.GaussianBlur(E, (0, 0), 1.4 * s) + .34 * cv2.GaussianBlur(E, (0, 0), 4.5 * s)
    lo = cv2.resize(E, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    up = lambda a: cv2.resize(a, (E.shape[1], E.shape[0]), interpolation=cv2.INTER_CUBIC)
    out += up(.26 * big * cv2.GaussianBlur(lo, (0, 0), 3.2 * s) + .20 * big * cv2.GaussianBlur(lo, (0, 0), 8 * s) + .17 * haze * cv2.GaussianBlur(lo, (0, 0), 20 * s))
    if star > 0:
        for a, L, g in ((ang, 60, 1.0), (ang + 90, 34, .55), (ang + 45, 20, .30), (ang - 45, 20, .30)):
            n = int(L * s) * 2 + 1
            k = np.zeros((n, n), np.float32)
            c = n // 2
            t = np.linspace(-1, 1, n * 3)
            for u in t:
                x, y = c + u * c * math.cos(math.radians(a)), c + u * c * math.sin(math.radians(a))
                k[int(round(y)), int(round(x))] += math.exp(-abs(u) * 4.2)
            k /= k.sum()
            out += star * g * cv2.filter2D(E, -1, k, borderType=cv2.BORDER_CONSTANT)
    return out


def screen(a, b):
    """add light to a display picture (0..255) without harsh clipping"""
    return a + b * (1 - np.clip(a, 0, 255) / 290)


def fire(alpha, t, height=150, seed=0, spread=.35, wind=0.0, rough=1.0):
    """blue fire around a silhouette (0..1, any size).  Returns strength 0..1 with hard, drawn edges in three steps"""
    h, w = alpha.shape
    k = w / 1080
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    sh = t * 620 * k                                    # the noise rises
    def ns(cy, cx, sd, sp=1.0):
        n = vn(h + 700, w, (cy * k, cx * k), seed + sd)
        o = int((sh * sp) % 640)
        return n[o:o + h]
    n1, n2, n3 = ns(150, 62, 1), ns(64, 27, 2, 1.5), ns(27, 13, 3, 2.1)
    warp = (26 * n1 + 13 * n2) * k * rough
    e = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 2.0 * k)
    out = np.zeros_like(e)
    N = 16
    for i in range(N):
        f = i / (N - 1)
        dy = height * k * f
        a = cv2.remap(e, (X - warp * (.25 + 1.2 * f) - float(wind) * dy).astype(np.float32), (Y + dy + 10 * k * n2 * f).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        out = np.maximum(out, a * (1 - f) ** .8)
    side = cv2.GaussianBlur(e, (0, 0), 15 * k * spread * 2)
    out = np.maximum(out, side * .86)
    v = out + (.30 * n1 + .20 * n2 + .12 * n3) * (1 - out) * (out > .02)
    st = lambda a, b: smooth((v - a) / (b - a))
    f = .28 * st(.30, .35) + .34 * st(.47, .52) + .38 * st(.68, .74)
    return np.clip(f, 0, 1) * smooth(out / .10)


def fire_rgb(f):
    """dark blue, electric blue, almost white"""
    f = f[..., None]
    a, b, c = np.array([8, 34, 120], np.float32), BLUE, np.array([205, 230, 255], np.float32)
    return np.where(f < .28, a * (f / .28), np.where(f < .62, a + (b - a) * ((f - .28) / .34), b + (c - b) * ((f - .62) / .38)))


def rush(h, w, cx, cy, r0, n, seed, width=(1.5, 8), aspect=1.0, r1=None, cluster=.55):
    """speed lines towards a point"""
    return ink.focus_lines(h, w, cx, cy, r0, r1 or math.hypot(h, w), n=n, seed=seed, width=width, aspect=aspect, cluster=cluster)


def tone(v, pitch=9, angle=32):
    """picture 0..1 -> screentone in the shadows, clean lights"""
    d = ink.dots(np.clip(.92 - v * 1.55, 0, 1).astype(np.float32), pitch, angle)
    return np.clip(np.where(v > .60, v, 1 - d), 0, 1)


def zoomblur(a, cx, cy, amount, steps=4):
    """smear away from a point"""
    h, w = a.shape[:2]
    for i in range(steps):
        z = 1 + amount / 2 ** (i + 1)
        M = np.float32([[z, 0, cx * (1 - z)], [0, z, cy * (1 - z)]])
        a = .5 * a + .5 * cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return a


def orb(E, x, y, r, v, col=(1.0, 1.0, 1.0), stretch=1.0, ang=0.0):
    """the ball of light in a light buffer (quarter size): a small, very bright point"""
    k = E.shape[1] / W
    h, w = E.shape[:2]
    R = r * k * 6 * max(1, stretch)
    x, y = x * k, y * k
    x0, x1, y0, y1 = max(0, int(x - R)), min(w, int(x + R) + 1), max(0, int(y - R)), min(h, int(y + R) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    a = math.radians(ang)
    u, q = (X - x) * math.cos(a) + (Y - y) * math.sin(a), -(X - x) * math.sin(a) + (Y - y) * math.cos(a)
    d = (u / (r * k * stretch)) ** 2 + (q / (r * k)) ** 2
    E[y0:y1, x0:x1] += (v * np.exp(-d))[..., None] * np.array(col, np.float32)


# ------------------------------------------------------------------ fire from the simulation
def flame(Tm, w, h, M=None, grow=1.0):
    """temperature strip picture (uint8, any size) -> (RGB 0..255 premultiplied, alpha 0..1, light at quarter size): three hard tones, drawn, with a hot seam"""
    a = Tm.astype(np.float32) * (grow / 255)
    if M is None:
        M = np.float32([[w / a.shape[1], 0, 0], [0, h / a.shape[0], 0]])
    a = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    st = lambda x, y: smooth((a - x) / (y - x))
    s1, s2, s3 = st(.085, .115), st(.24, .275), st(.60, .66)
    g = np.clip(a * 1.6, 0, 1)[..., None]
    rgb = np.array([12, 52, 190], np.float32) * (.45 + .75 * g)
    rgb = rgb * (1 - s2[..., None]) + np.array([24, 100, 255], np.float32) * (.70 + .46 * g) * s2[..., None]
    rgb = rgb * (1 - s3[..., None]) + np.array([200, 230, 255], np.float32) * s3[..., None]
    al = s1 * (.50 + .50 * s2)
    rgb = np.clip(rgb, 0, 255) * al[..., None]
    q = cv2.resize(rgb, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
    k = w / 1080
    glow = cv2.GaussianBlur(q, (0, 0), 3.2 * k) * .42 + cv2.GaussianBlur(q, (0, 0), 11 * k) * .55
    return rgb, al, cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)


def tone(v, pitch=9, angle=32, a=.60, b=.72):
    """picture 0..1 -> screentone in the shadows that melts into clean lights"""
    d = 1 - ink.dots(np.clip(.95 - v * 1.45, 0, 1).astype(np.float32), pitch, angle)
    k = smooth((v - a + .22) / (b - a + .22))
    return np.clip(v * k + d * (1 - k) * (.35 + .65 * np.clip(v / a, 0, 1)), 0, 1)


# ------------------------------------------------------------------ time stands still
def manga(a, k=1.0, seed=0, centre=None, rush_=0.0, bright=1.25, pitch=8.5):
    """the frozen world: printed black and white, screentone in the shadows, white rays from the edge"""
    h, w = a.shape[:2]
    g = a @ np.array([.40, .42, .18], np.float32) / 255
    g = np.clip(cv2.GaussianBlur(g, (0, 0), .8 * k) * bright, 0, 1)
    g = np.clip((g - .055) / .80, 0, 1) ** .86
    v = tone(g, pitch * k, 30, .56, .74)
    if centre and rush_:
        m = rush(h, w, centre[0] * k, centre[1] * k, 620 * k, 150, seed, (2 * k, 15 * k), aspect=1.45)
        v = np.maximum(v, m * rush_)
    return (v * 255)[..., None] * np.array([.955, .975, 1.0], np.float32)


def impact(a, k=1.0, seed=0, centre=(540, 960), invert=True, cut=.34):
    """one frame of pure black and white"""
    h, w = a.shape[:2]
    g = a @ np.array([.40, .42, .18], np.float32) / 255
    g = cv2.GaussianBlur(g, (0, 0), 1.6 * k)
    v = np.clip((g - cut) / .06 + .5, 0, 1)
    m = rush(h, w, centre[0] * k, centre[1] * k, 330 * k, 210, seed, (3 * k, 26 * k), aspect=1.3)
    v = np.clip(np.maximum(v, m), 0, 1)
    if invert:
        v = 1 - v
    return (v * 255)[..., None] * np.array([.97, .985, 1.0], np.float32)


def slide(a, dy, blur):
    """vertical whip: the picture is thrown up or down"""
    h, w = a.shape[:2]
    if abs(dy) > .5:
        a = cv2.warpAffine(a, np.float32([[1, 0, 0], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REFLECT)
    n = int(blur) | 1
    if n > 2:
        a = cv2.blur(cv2.blur(a, (1, n), borderType=cv2.BORDER_REFLECT), (1, max(1, n // 2) | 1), borderType=cv2.BORDER_REFLECT)
    return a
