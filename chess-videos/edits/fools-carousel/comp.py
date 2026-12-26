"""The darkroom: beams and dust in the air (marched through the rendered depth), bloom, film curve, grain, words.   linear light in, uint8 RGB out"""
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numba as nb
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import plan as P
import scene as C
from assets import S
from scene import clamp, ease

W, H = P.W, P.H
FONTS = Path(__file__).resolve().parent / "fonts"
jit = nb.njit(cache=True, fastmath=True, nogil=True)
WARM = np.array([1.0, .72, .36], np.float32)


# ---- air ------------------------------------------------------------------------------------------------------------------------------
@lru_cache(None)
def fog3(n=64):
    r = np.random.default_rng(3)
    a = np.zeros((n, n, n), np.float32)
    f = np.fft.fftfreq(n) * n
    k = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + f[None, None] ** 2)
    k[0, 0, 0] = 1
    a = np.fft.ifftn(np.fft.fftn(r.normal(0, 1, (n, n, n))) * k ** -1.5 * (k > 1) * (k < 26)).real
    return np.ascontiguousarray((a / a.std()).astype(np.float32))


_z = np.arange(0, 2.0, .02)
PROF = dict(                                            # outlines of the men that throw shadows into the dust
    king=np.interp(_z, np.array([0, .10, .21, .40, .74, 1.05, 1.09, 1.14, 1.17, 1.30, 1.44, 1.58, 1.64, 1.70, 1.72, 2.03, 2.05]) * S,
                   np.array([.425, .42, .33, .235, .17, .15, .27, .20, .14, .17, .215, .275, .20, .06, .08, .07, 0]) * S),
    pawn=np.interp(_z, np.array([0, .10, .21, .30, .43, .54, .57, .61, .68, .765, .85, .92, .94]) * S, np.array([.345, .34, .26, .19, .135, .115, .20, .11, .15, .172, .15, .07, 0]) * S),
    knight=np.interp(_z, np.array([0, .10, .21, .30, .45, .60, .80, .95, 1.10, 1.17]) * S, np.array([.385, .38, .29, .23, .21, .24, .22, .17, .09, 0]) * S))
MEN = [("king", "h1"), ("knight", "g1"), ("pawn", "g2"), ("pawn", "h2"), ("knight", "f2")]
OCC_XY = np.array([C.xy(C.sq(s)) for _, s in MEN])
OCC_R = np.array([PROF[k] for k, _ in MEN]).astype(np.float64)


@jit
def _march(out, Z, eye, fw, rt, up, tanv, src, dst, half, reach, oxy, prof, fog, off, gain, g, side, nb):
    """light scattered on the way through one cone of light; half size.  Plain numbers only, so that numba makes no arrays"""
    h, w = out.shape
    ax, ay, az = dst[0] - src[0], dst[1] - src[1], dst[2] - src[2]
    L = math.sqrt(ax * ax + ay * ay + az * az)
    ax, ay, az = ax / L, ay / L, az / L
    n = fog.shape[0]
    qx, qy, qz = eye[0] - src[0], eye[1] - src[1], eye[2] - src[2]
    qa = qx * ax + qy * ay + qz * az
    m = 44
    for j in range(h):
        for i in range(w):
            u, v = (2 * (i + .5) / w - 1) * tanv * w / h, (1 - 2 * (j + .5) / h) * tanv
            dx, dy, dz = fw[0] + u * rt[0] + v * up[0], fw[1] + u * rt[1] + v * up[1], fw[2] + u * rt[2] + v * up[2]
            l = math.sqrt(dx * dx + dy * dy + dz * dz)
            dx, dy, dz = dx / l, dy / l, dz / l
            b = dx * ax + dy * ay + dz * az             # where the ray is close to the axis
            den = max(1e-4, 1 - b * b)
            qd = qx * dx + qy * dy + qz * dz
            tc = (b * qa - qd) / den
            R = half * reach * 1.25 + .1
            t0, t1 = max(.2, tc - R / math.sqrt(den) - 1.0), min(tc + R / math.sqrt(den) + 1.0, 60.0)
            t1 = min(t1, Z[j, i])
            if t1 <= t0:
                continue
            dt = (t1 - t0) / m
            s = 0.0
            jit_ = ((i * 7 + j * 13 + (i >> 2) * 5) % 16) / 16.0
            hg = (1 - g * g) / (1 + g * g + 2 * g * b) ** 1.5                                               # light that comes towards us is brighter
            for k in range(m):
                t = t0 + (k + jit_) * dt
                px, py, pz = eye[0] + t * dx, eye[1] + t * dy, eye[2] + t * dz
                if pz < 0:
                    continue
                rx, ry, rz = px - src[0], py - src[1], pz - src[2]
                a = rx * ax + ry * ay + rz * az
                if a < .02 or a > reach:
                    continue
                cx, cy, cz = rx - a * ax, ry - a * ay, rz - a * az
                rr = math.sqrt(cx * cx + cy * cy + cz * cz) / (half * a + .035)
                if rr > 1.25:
                    continue
                e = min(1.0, max(0.0, (1.25 - rr) / .55))
                e = e * e * (3 - 2 * e) * (1 / (a + 1.2) ** .9) * min(1.0, (reach - a) / 1.2)
                if nb > 0:                              # bars before the lamp
                    f = (cx * side[0] + cy * side[1] + cz * side[2]) / (half * a) * nb / 2 + .25
                    f = abs(f - math.floor(f) - .5) * 2
                    e *= min(1.0, max(0.0, (.60 - f) / .12 + .5))
                l2 = rx * rx + ry * ry
                for o in range(oxy.shape[0]):           # behind one of the men
                    f = ((oxy[o, 0] - src[0]) * rx + (oxy[o, 1] - src[1]) * ry) / l2
                    if 0 < f < 1:
                        iz = int((src[2] + f * rz) / .02)
                        if 0 <= iz < prof.shape[1]:
                            x, y = src[0] + f * rx - oxy[o, 0], src[1] + f * ry - oxy[o, 1]
                            e *= min(1.0, max(0.0, (math.sqrt(x * x + y * y) - prof[o, iz]) / .030 + .5))
                if e < 1e-5:
                    continue
                f1 = fog[int(math.floor((px + off[0]) * 9.0)) % n, int(math.floor((py + off[1]) * 9.0)) % n, int(math.floor((pz + off[2]) * 9.0)) % n]
                f2 = fog[int(math.floor((px + 1.7 * off[0]) * 3.1)) % n, int(math.floor((py + off[1]) * 3.1)) % n, int(math.floor((pz + .6 * off[2]) * 3.1)) % n]
                s += e * max(.15, 1 + .22 * f1 + .30 * f2)
            out[j, i] += gain * s * dt * hg


def basis(c):
    f = (c["t"] - c["o"]) / np.linalg.norm(c["t"] - c["o"])
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    return f, r, np.cross(r, f), math.tan(math.radians(c["fov"] / 2))


def project(c, p):
    """world point -> pixel, distance"""
    f, r, u, tv = basis(c)
    q = np.asarray(p, float) - c["o"]
    d = q @ f
    return W / 2 + (q @ r) / d / (tv * W / H) * W / 2, H / 2 - (q @ u) / d / tv * H / 2, d


def beams(b):
    """[(source, target, half angle (tan), length, strength, number of bars before the lamp)]"""
    L, out = C.light(b), []
    if L["prison"] > .002 and not C.CUT_HIGH <= b < C.CUT_BACK:
        out.append((C.LAMP, C.AIM, C.SPREAD, 10.5, .13 * L["prison"], C.BARS))
        out.append((C.BACK, np.array([-2.0, 2.7, .85]), .170, 14.0, .014 * L["prison"], 0))
    if L["star"] > .002:
        x, y = L["star_at"]
        out.append((np.array([x + .9, y - 1.6, 11.0]), np.array([x, y, .5]), .068, 11.2, .07 * L["star"], 0))
    return out


def air(l, z, b, c):
    """adds the light in the dust to the picture l"""
    f, r, u, tv = basis(c)
    zz = cv2.resize(z, (W // 2, H // 2), interpolation=cv2.INTER_AREA).astype(np.float64)
    A = np.zeros((H // 2, W // 2), np.float32)
    t = P.t_of(b)
    bs = beams(b)
    n = 0 if b < 60 else len(MEN)
    for s, d, half, reach, gain, nb_ in bs:
        q = np.cross((d - s) / np.linalg.norm(d - s), [0, 0, 1.0])
        _march(A, zz, c["o"], f, r, u, tv, np.asarray(s, float), np.asarray(d, float), half, reach, OCC_XY[:n], OCC_R[:n], fog3(), np.array([.05 * t, .03 * t, -.04 * t]), gain, .35, q / np.linalg.norm(q), float(nb_))
    A = cv2.GaussianBlur(A, (0, 0), 1.2)
    A = cv2.resize(A, (W, H), interpolation=cv2.INTER_LINEAR)
    l = l + A[..., None] * WARM
    # motes of dust: points in the room that shine where a beam passes
    q = np.random.default_rng(11)
    n = 2600
    p = np.stack([q.uniform(-4, 5, n), q.uniform(-3, 7, n), q.uniform(.05, 3.2, n)], 1)
    p += .06 * np.stack([np.sin(t * .7 + q.uniform(0, 6.28, n)), np.cos(t * .6 + q.uniform(0, 6.28, n)), np.sin(t * .5 + q.uniform(0, 6.28, n))], 1) * 3
    M = np.zeros((H, W), np.float32)
    foc = float(np.dot(c["focus"] - c["o"], f))
    k = q.uniform(.25, 1, n) ** 2
    for i in range(n):
        e = .008
        for s, d, half, reach, gain, nb_ in bs:
            ax = (d - s) / np.linalg.norm(d - s)
            a = (p[i] - s) @ ax
            if 0 < a < reach:
                rr = np.linalg.norm(p[i] - s - a * ax) / (half * a + .035)
                e += .34 * clamp((1.2 - rr) / .6)
        if e < .02:
            continue
        x, y, dd = project(c, p[i])
        if dd < .5 or not (0 <= x < W and 0 <= y < H) or dd > z[int(y), int(x)]:
            continue
        coc = c["f"] * abs(dd - foc) / dd / foc / tv * H / 2 + .8
        m = int(coc * 2 + 3)
        x0, x1, y0, y1 = max(0, int(x) - m), min(W, int(x) + m + 1), max(0, int(y) - m), min(H, int(y) + m + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        M[y0:y1, x0:x1] += e * k[i] * 2.4 / coc ** 1.6 * np.clip(coc + .7 - np.hypot(xx - x, yy - y), 0, 1)
    return l + M[..., None] * WARM


# ---- lens and film ----------------------------------------------------------------------------------------------------------------------
def bloom(l):
    s = cv2.resize(l, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    s = np.minimum(s, 14)
    hot = np.maximum(s - .9, 0)
    g = lambda v, k: cv2.GaussianBlur(v, (0, 0), k)
    B = .085 * g(hot, 2.2) + .060 * g(hot, 8) + .055 * g(hot, 28) + .022 * g(s, 5) + .016 * g(s, 45)
    return cv2.resize(B, (W, H), interpolation=cv2.INTER_LINEAR)


A1 = np.array([[.59719, .35458, .04823], [.07600, .90834, .01566], [.02840, .13383, .83777]], np.float32)
A2 = np.array([[1.60475, -.53108, -.07367], [-.10208, 1.10813, -.00605], [-.00327, -.07276, 1.07602]], np.float32)


@lru_cache(None)
def _grain():
    r = np.random.default_rng(7)
    a = cv2.GaussianBlur(r.normal(0, 1, (1500, 1500)).astype(np.float32), (0, 0), .75)
    return (a / a.std()).astype(np.float32)


@lru_cache(None)
def _vig():
    y, x = np.mgrid[:H, :W].astype(np.float32)
    x, y = (x - W / 2) / (W / 2), (y - H / 2) / (H / 2)
    return (1 - .16 * x * x - .30 * np.abs(y) ** 3).astype(np.float32)


@jit
def _print(l, B, vig, gr, a0, b0, ex, T1, T2, words, has, out):
    """bloom, lens shading, ACES film curve, sRGB, type and grain in one pass"""
    h, w = vig.shape
    for y in range(h):
        for x in range(w):
            e = ex * vig[y, x] * 1.9
            r, g, b = (l[y, x, 0] * .965 + B[y, x, 0]) * e, (l[y, x, 1] * .965 + B[y, x, 1]) * e, (l[y, x, 2] * .965 + B[y, x, 2]) * e
            u0, u1, u2 = T1[0, 0] * r + T1[0, 1] * g + T1[0, 2] * b, T1[1, 0] * r + T1[1, 1] * g + T1[1, 2] * b, T1[2, 0] * r + T1[2, 1] * g + T1[2, 2] * b
            u0 = (u0 * (u0 + .0245786) - .000090537) / (u0 * (.983729 * u0 + .4329510) + .238081)
            u1 = (u1 * (u1 + .0245786) - .000090537) / (u1 * (.983729 * u1 + .4329510) + .238081)
            u2 = (u2 * (u2 + .0245786) - .000090537) / (u2 * (.983729 * u2 + .4329510) + .238081)
            n = gr[(y + a0) % gr.shape[0], (x + b0) % gr.shape[1]] * .0085
            m, v0, v1, v2 = 0.0, 0.0, 0.0, 0.0
            for c in range(3):
                v = T2[c, 0] * u0 + T2[c, 1] * u1 + T2[c, 2] * u2
                v = min(1.0, max(0.0, v))
                v = 12.92 * v if v <= .0031308 else 1.055 * v ** .4166667 - .055
                if has:                                 # the type lies on the finished picture: always the same white and gold
                    v = v * (1 - words[y, x, 3]) + words[y, x, c]
                m += v / 3
                if c == 0:
                    v0 = v
                elif c == 1:
                    v1 = v
                else:
                    v2 = v
            n *= 1 - .55 * m
            out[y, x, 0], out[y, x, 1], out[y, x, 2] = (
                np.uint8(min(255.0, max(0.0, (v0 + n) * 255 + .5))), np.uint8(min(255.0, max(0.0, (v1 + n) * 255 + .5))), np.uint8(min(255.0, max(0.0, (v2 + n) * 255 + .5))))


def develop(l, i, ex=1.0, words=None):
    q = np.random.default_rng(900 + i)
    a, b = (int(v) for v in q.integers(0, 1400, 2))
    out = np.empty((H, W, 3), np.uint8)
    _print(np.ascontiguousarray(l, dtype=np.float32), bloom(l), _vig(), _grain(), a, b, ex, A1, A2, words if words is not None else np.zeros((1, 1, 4), np.float32), words is not None, out)
    return out


# ---- words --------------------------------------------------------------------------------------------------------------------------------
IVORY, GOLD, RED = (1.0, .955, .875), "gold", (.86, .10, .08)
# (first beat, last beat, [(baseline, size, [(words, colour, italic)])])
WORDS = [
    (5.5, 16.8, [(258, 128, [("the king hid", IVORY, 0)]), (388, 93, [("behind ", IVORY, 0), ("his own men.", GOLD, 1)])]),
    (25.5, 38.8, [(258, 100, [("nobody watched", IVORY, 0)]), (396, 136, [("the fool.", GOLD, 1)])]),
    (48.6, 58.3, [(258, 118, [("he gave away", IVORY, 0)]), (400, 136, [("his queen.", GOLD, 1)])]),
    (63.4, 70.9, [(258, 128, [("locked in", IVORY, 0)]), (392, 104, [("by ", IVORY, 0), ("his own men.", GOLD, 1)])]),
    (71.5, 99, [(330, 215, [("mate.", GOLD, 1)])]),
]
SMALL = (82.4, 99, 424, 53, "greco, 1620    \u00b7    CamefromXegave")
TRACK = .012


@lru_cache(None)
def font(size, it):
    return ImageFont.truetype(str(FONTS / ("BodoniModa-600i.ttf" if it else "BodoniModa-600.ttf")), size)


@lru_cache(None)
def line(s, size, it):
    f = font(size * 2, it)
    x, xs = 0.0, []
    for i, c in enumerate(s):
        xs.append(x)
        x += (f.getlength(s[i:i + 2]) - f.getlength(s[i + 1:i + 2]) if i + 1 < len(s) else f.getlength(c)) + TRACK * size * 2
    m = int(.2 * size) * 2
    im = Image.new("L", (int(x) + 2 * m, int(3.2 * size)), 0)
    d = ImageDraw.Draw(im)
    for c, q in zip(s, xs):
        d.text((m + q, 2.2 * size), c, font=f, fill=255, anchor="ls")
    return np.asarray(im, np.float32) / 255, m / 2, 1.1 * size, x / 2


def words(b):
    """premultiplied RGBA of the type on screen, or None"""
    out = None
    b0, b1, y, size, t = SMALL
    T_ = 560                                            # all type stands in the upper 560 rows
    for b0, b1, lines in WORDS + [(b0, b1, [(y, size, [(t, IVORY, 0)])])]:
        if not b0 <= b < b1:
            continue
        out = np.zeros((T_, W, 4), np.float32) if out is None else out
        for n, (y, size, parts) in enumerate(lines):
            u = ease((b - b0 - .8 * n) / 1.1) * (1 - ease((b - b1 + .9) / .9))
            if u <= 0:
                continue
            tot = sum(line(s, size, it)[3] for s, _, it in parts)
            x = W / 2 - tot / 2
            for s, col, it in parts:
                m, ox, oy, wd = line(s, size, it)
                M = np.float32([[.5, 0, x - ox], [0, .5, y - oy]])
                a = cv2.warpAffine(m, M, (W, T_), flags=cv2.INTER_AREA) * u
                if col == GOLD:                         # leaf gold: light from above, a band of reflection
                    yy = (np.arange(T_, dtype=np.float32)[:, None] - (y - .72 * size)) / (.74 * size)
                    k = np.clip(yy, 0, 1)
                    t = .78 + .30 * np.exp(-((k - .30) / .16) ** 2) - .16 * np.exp(-((k - .58) / .12) ** 2) + .10 * k
                    c = [np.clip(t * q, 0, 1) for q in (.985, .775, .400)]
                else:
                    c = [np.full((T_, 1), q, np.float32) for q in col]
                sh = cv2.GaussianBlur(a, (0, 0), 9) * .55       # a breath of shadow under the letters
                out *= (1 - np.maximum(a, sh))[..., None]
                for j in range(3):
                    out[..., j] += a * c[j]
                out[..., 3] += np.maximum(a, sh)
                x += wd
    return np.vstack([out, np.zeros((H - T_, W, 4), np.float32)]) if out is not None else None


def ring(b, c, H_=H // 4, W_=W // 4):
    """the slow run of light round the bulbs above the board: a factor per pixel (quarter size)"""
    f, r, u, tv = basis(c)
    q = np.c_[_BULBS, np.zeros(len(_BULBS))]
    n = np.arange(len(q))
    a = .23 * (np.cos(2 * np.pi * (n / 6 - b / 6)) - .15)
    M = np.zeros((H_, W_), np.float32)
    for k, p in enumerate(q):
        x, y, d = project(c, p)
        x, y, s = x / 4, y / 4, .19 / d / tv * H / 2 / 4
        m = int(3 * s) + 1
        x0, x1, y0, y1 = max(0, int(x) - m), min(W_, int(x) + m + 1), max(0, int(y) - m), min(H_, int(y) + m + 1)
        if x1 > x0 and y1 > y0:
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            M[y0:y1, x0:x1] += a[k] * np.exp(-((xx + .5 - x) ** 2 + (yy + .5 - y) ** 2) / (s * s))
    return 1 + cv2.resize(M, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]


from assets import BUILD as _B                          # noqa: E402
_BULBS = np.load(_B / "bulbs.npy")


def lit(b, c):
    """0..1 per pixel: which part of the ring already burns when the film begins"""
    f, r, u, tv = basis(c)
    y, x = np.mgrid[:H // 4, :W // 4].astype(np.float32) * 4 + 2
    d = f + ((x - W / 2) / (W / 2) * tv * W / H)[..., None] * r - ((y - H / 2) / (H / 2) * tv)[..., None] * u
    p = c["o"] - d * (c["o"][2] / d[..., 2])[..., None]
    a = (np.arctan2(p[..., 1], p[..., 0]) + 2.356194 + .02) % 6.283185
    q = (np.arctan2(_BULBS[:, 1], _BULBS[:, 0]) + 2.356194 + .02) % 6.283185
    k = np.interp(a, np.sort(q), np.arange(len(q))[np.argsort(q)])
    n = (b + .75) * len(q) / 2.6
    return cv2.resize(np.clip((n - k) / 1.5, 0, 1).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]


def finish(l, z, b, i=0, ex=1.0, type_=True, cam=None):
    c = cam or C.camera(b)
    l = l.astype(np.float32)
    if b < C.CUT_HIT or C.CUT_HIGH <= b < C.CUT_BACK:
        k = float(b < P.DARK) if b < C.CUT_HIT else 1
        if k > 0:
            l = l * (1 + k * (ring(b, c) - 1))
    l = air(l, z.astype(np.float32), b, c)
    return develop(l, i, ex, words(b) if type_ else None)


if __name__ == "__main__":
    import sys
    for f in sys.argv[1:]:
        q = np.load(f)
        l, z = q["l"].astype(np.float32), q["z"].astype(np.float32)
        if l.shape[0] != H:
            l, z = cv2.resize(l, (W, H), interpolation=cv2.INTER_CUBIC), cv2.resize(z, (W, H), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(f[:-4] + "_f.png", finish(np.maximum(l, 0), z, float(q["b"]))[..., ::-1])
