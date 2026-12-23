"""Sprites, all drawn here. The six chess silhouettes come from the repo's cburnett set (see CREDITS.md) and are
re-inked as cel-shaded night pieces; the three racing pawns are our own drawing."""
import io
from functools import lru_cache

import cairosvg
import cv2
import numpy as np
import skia
from PIL import Image

from game import ROOT, HERE

COL = [(255, 62, 140), (38, 226, 255), (255, 190, 36)]        # d-, e-, f-racer
S = 512
SMP = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)


def c4(rgb, a=1.0):
    return skia.Color(int(rgb[0]), int(rgb[1]), int(rgb[2]), int(max(0, min(1, a)) * 255))


def to_img(rgba):
    a = np.ascontiguousarray(np.clip(rgba, 0, 255).astype(np.uint8))
    im = skia.Image.fromarray(a, colorType=skia.kRGBA_8888_ColorType, copy=True)
    return im.withDefaultMipmaps()


@lru_cache(None)
def face(w="black"):
    f = {"black": "InterDisplay-BlackItalic.otf", "xb": "InterDisplay-ExtraBoldItalic.otf"}[w]
    return skia.Typeface.MakeFromFile(str(HERE / "fonts" / f))


@lru_cache(None)
def font(size, w="black", sx=1.0):
    f = skia.Font(face(w), size)
    f.setScaleX(sx)
    f.setEdging(skia.Font.Edging.kAntiAlias)
    f.setSubpixel(True)
    return f


def _shift(m, dx, dy):
    return cv2.warpAffine(m, np.float32([[1, 0, dx], [0, 1, dy]]), (m.shape[1], m.shape[0]))


def _ring(a, px):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.GaussianBlur(cv2.dilate(a, k), (0, 0), 1.2)


def cel(key):
    png = cairosvg.svg2png(url=str(ROOT / f"assets/pieces/cburnett/{key}.svg"), output_width=S - 40, output_height=S - 40)
    src = np.pad(np.asarray(Image.open(io.BytesIO(png)).convert("RGBA")).astype(np.float32) / 255, ((20, 20), (20, 20), (0, 0)))
    a = src[..., 3]
    lum = src[..., :3].mean(-1) * (a > 0)
    soft = cv2.GaussianBlur(a, (0, 0), 9)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S
    if key[0] == "w":
        fill = np.array([255, 250, 238], np.float32)
        shade = np.array([150, 160, 205], np.float32)
        ink = np.array([22, 20, 44], np.float32)
        # hard cel shadow on the right side
        sh = ((soft - _shift(soft, -46, -14)) > 0.12).astype(np.float32)
        sh = cv2.GaussianBlur(sh, (0, 0), 1.6)[..., None]
        body = fill * (1 - sh) + shade * sh
        if key[1] in "RQ":                                # road-block chevrons on the base
            ys = np.nonzero(a.max(1) > .5)[0]
            y1 = ys.max() / S
            band = ((yy > y1 - .135) & (yy < y1 - .055)).astype(np.float32)
            st = (((xx + yy * 1.0) * 11.0) % 1.0 < .5).astype(np.float32)
            m = cv2.GaussianBlur(band * st, (0, 0), 1.0)[..., None]
            body = body * (1 - m) + np.array([240, 64, 40], np.float32) * (1 - .35 * sh) * m
        l = np.clip((lum - .25) / .5, 0, 1)[..., None]
        rgb = ink * (1 - l) + body * l
        out, oc = _ring(a, 7), np.array([16, 14, 34], np.float32)
    else:
        fill = np.array([26, 22, 44], np.float32)
        lit = np.array([58, 58, 104] if key[1] == 'Q' else [96, 100, 158], np.float32)
        hi = ((soft - _shift(soft, 34, 12)) > 0.12).astype(np.float32)
        hi = cv2.GaussianBlur(hi, (0, 0), 1.6)[..., None]
        body = fill * (1 - hi) + lit * hi
        l = np.clip((lum - .3) / .5, 0, 1)[..., None]
        rgb = body * (1 - l) + np.array([104, 112, 176], np.float32) * l
        out, oc = _ring(a, {'Q': 8, 'K': 10}.get(key[1], 11)), np.array([222, 234, 255], np.float32)
    al = np.maximum(a, out)
    rgb = rgb * a[..., None] + oc * (1 - a[..., None])
    return to_img(np.dstack([rgb, al * 255]))


def racer(i):
    """A pawn that is also a car: helmet head with visor, coloured collar, bumper base, two round lamps, wheels, wing."""
    col = COL[i]
    surf = skia.Surface(S, S)
    c = surf.getCanvas()
    c.scale(S / 100, S / 100)
    P = lambda col_, **k: skia.Paint(Color=col_, AntiAlias=True, **k)

    def body():
        p = skia.Path()
        p.moveTo(43, 45)
        p.cubicTo(43, 58, 33, 62, 26, 71)
        p.cubicTo(18, 73, 14, 78, 13, 88)
        p.quadTo(13, 92, 18, 92)
        p.lineTo(82, 92)
        p.quadTo(87, 92, 87, 88)
        p.cubicTo(86, 78, 82, 73, 74, 71)
        p.cubicTo(67, 62, 57, 58, 57, 45)
        p.close()
        return p
    wing = skia.Path()
    wing.addRoundRect(skia.Rect.MakeXYWH(15, 57, 70, 5), 2, 2)
    wing.addRoundRect(skia.Rect.MakeXYWH(12, 52.5, 6, 13), 2, 2)
    wing.addRoundRect(skia.Rect.MakeXYWH(82, 52.5, 6, 13), 2, 2)
    wheels = skia.Path()
    wheels.addRoundRect(skia.Rect.MakeXYWH(15, 84, 14, 13), 3.5, 3.5)
    wheels.addRoundRect(skia.Rect.MakeXYWH(71, 84, 14, 13), 3.5, 3.5)
    head = skia.Path().addCircle(50, 27.5, 18.5)
    collar = skia.Path().addRoundRect(skia.Rect.MakeXYWH(32, 43, 36, 7), 3.5, 3.5)
    parts = [wing, wheels, body(), head, collar]
    for w, cc in ((7.0, c4((214, 232, 255))), (3.4, c4((10, 10, 26)))):      # light rim, then ink
        for p in parts:
            c.drawPath(p, P(cc, Style=skia.Paint.kStroke_Style, StrokeWidth=w, StrokeJoin=skia.Paint.kRound_Join))
    dark, mid = c4((26, 27, 50)), c4((88, 100, 165))
    c.drawPath(wing, P(c4(tuple(int(v * .8) for v in col))))
    c.drawPath(wheels, P(c4((12, 12, 24))))
    b = body()
    c.drawPath(b, P(dark))
    c.save(); c.clipPath(b, True)
    hl = skia.Path(); hl.moveTo(30, 40); hl.lineTo(46, 40); hl.cubicTo(47, 60, 35, 66, 27, 76); hl.lineTo(10, 80); hl.close()
    c.drawPath(hl, P(mid))
    st = skia.Path(); st.moveTo(44.5, 44); st.lineTo(55.5, 44); st.lineTo(60, 94); st.lineTo(40, 94); st.close()   # stripe
    c.drawPath(st, P(c4(col)))
    st2 = skia.Path(); st2.moveTo(51.5, 44); st2.lineTo(55.5, 44); st2.lineTo(60, 94); st2.lineTo(53, 94); st2.close()
    c.drawPath(st2, P(c4(tuple(int(v * .72) for v in col))))
    c.drawRect(skia.Rect.MakeLTRB(8, 87.5, 92, 95), P(c4((14, 14, 30))))                       # bumper lip
    c.restore()
    c.drawPath(head, P(dark))
    c.save(); c.clipPath(head, True)
    c.drawCircle(41, 20, 19, P(mid)); c.drawCircle(47, 27, 18, P(dark))
    c.drawRect(skia.Rect.MakeXYWH(45.5, 5, 9, 16), P(c4(col)))                                 # helmet stripe
    c.restore()
    vis = skia.Path().addRoundRect(skia.Rect.MakeXYWH(34, 22.5, 32, 12), 5.5, 5.5)
    c.drawPath(vis, P(c4((8, 8, 20)), Style=skia.Paint.kStroke_Style, StrokeWidth=2.4))
    sh = skia.GradientShader.MakeLinear([skia.Point(34, 22), skia.Point(66, 35)], [c4(tuple(min(255, v + 90) for v in col)), c4(col), c4(tuple(v // 2 for v in col))])
    c.drawPath(vis, skia.Paint(Shader=sh, AntiAlias=True))
    c.save(); c.clipPath(vis, True)
    g = skia.Path(); g.moveTo(38, 36); g.lineTo(44, 21); g.lineTo(49, 21); g.lineTo(43, 36); g.close()
    c.drawPath(g, P(c4((255, 255, 255), .85))); c.restore()
    c.drawPath(collar, P(c4(col)))
    c.drawRoundRect(skia.Rect.MakeXYWH(33, 47, 34, 2.6), 1.3, 1.3, P(c4(tuple(int(v * .62) for v in col))))
    for x in (27, 73):
        c.drawCircle(x, 81, 7.6, P(c4((8, 8, 20))))
        c.drawCircle(x, 81, 5.8, P(c4((122, 132, 170))))
        c.drawCircle(x - 1.6, 79.4, 2.0, P(c4((210, 220, 245))))
    return surf.makeImageSnapshot().withDefaultMipmaps()


LAMPS = ((.27, .81), (.73, .81))                          # headlight centres in the sprite box


def glow(col, core=True):
    """soft round light, premultiplied, for additive blending"""
    n = 256
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    r = np.hypot(x - n / 2 + .5, y - n / 2 + .5) / (n / 2)
    g = np.clip(1 - r, 0, 1) ** 2.6
    k = (np.clip(1 - r / .30, 0, 1) ** .7) if core else 0
    rgb = np.clip(np.array(col, np.float32)[None, None] * g[..., None] + 255 * np.asarray(k)[..., None] if core else np.array(col, np.float32)[None, None] * g[..., None], 0, 255)
    a = rgb.max(-1)
    out = np.dstack([rgb, a]).astype(np.uint8)
    return skia.Image.fromarray(np.ascontiguousarray(out), colorType=skia.kRGBA_8888_ColorType,
                                alphaType=skia.kPremul_AlphaType, copy=True)


def board_tex():
    """asphalt checker, 8x8 squares + a 0.55-square finish strip under rank 1.  128 px per square."""
    q = 128
    rng = np.random.default_rng(4)
    H, W = 8 * q + 80, 8 * q
    im = np.zeros((H, W, 3), np.float32)
    n1 = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), .9)
    n2 = cv2.resize(cv2.GaussianBlur(rng.normal(0, 1, (H // 8, W // 8)).astype(np.float32), (0, 0), 3), (W, H))
    for r in range(8):                                   # r = 0 is the 8th rank (far)
        for f in range(8):
            light = (r + f) % 2 == 0
            im[r * q:(r + 1) * q, f * q:(f + 1) * q] = (150, 164, 196) if light else (60, 72, 120)
    im += (n1 * 9 + n2 / max(1e-3, n2.std()) * 4)[..., None]
    k = 10                                               # finish checks: 32 x 4 little squares
    y0 = 8 * q
    cw = W / 32
    for a in range(3):
        for b in range(32):
            im[y0 + a * 27:y0 + (a + 1) * 27, int(b * cw):int((b + 1) * cw)] = (246, 246, 250) if (a + b) % 2 else (18, 18, 32)
    for i in range(1, 8):
        im[i * q - 1:i * q + 1] *= .72
        im[:y0, i * q - 1:i * q + 1] *= .72
    return to_img(np.dstack([im, np.full((H, W), 255)]))


def sky(W=1500, H=760):
    """night sky, moon, three cel mountain layers with a city in the valley.  horizon = bottom edge"""
    rng = np.random.default_rng(11)
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    stops = np.array([[10, 10, 34], [24, 18, 66], [74, 30, 104], [168, 58, 112], [255, 132, 92]], np.float32)
    pos = np.array([0, .38, .68, .88, 1.0])
    im = np.stack([np.interp(y[:, 0, 0], pos, stops[:, k]) for k in range(3)], -1)[:, None] * np.ones((1, W, 1), np.float32)
    im = im.astype(np.uint8).copy()
    for _ in range(170):
        x_, y_ = rng.integers(0, W), int(rng.random() ** 1.6 * H * .7)
        cv2.circle(im, (int(x_), y_), int(rng.integers(1, 3)), tuple(int(v) for v in rng.integers(150, 255, 3)), -1, cv2.LINE_AA)
    mx, my = 1100, 530                                   # moon
    halo = np.zeros((H, W), np.float32); cv2.circle(halo, (mx, my), 100, 1, -1)
    halo = cv2.GaussianBlur(halo, (0, 0), 60)[..., None]
    im = np.clip(im + halo * np.array([70, 66, 90]), 0, 255).astype(np.uint8).copy()
    cv2.circle(im, (mx, my), 74, (255, 240, 214), -1, cv2.LINE_AA)
    m2 = im.copy()
    for dx, dy, r in ((-26, 14, 20), (30, -30, 13), (22, 34, 24), (-44, -28, 9)):
        cv2.circle(m2, (mx + dx, my + dy), r, (238, 206, 186), -1, cv2.LINE_AA)
    im = m2

    def ridge(base, amp, seed, col, hi, step):
        r = np.random.default_rng(seed)
        xs = np.arange(-step, W + 2 * step, step)
        ys = base - amp * r.random(len(xs)) * np.where(np.arange(len(xs)) % 2, 1.0, .35)
        pts = np.stack([xs, ys], 1)
        poly = np.concatenate([pts, [[W + 2 * step, H], [-step, H]]]).astype(np.int32)
        cv2.fillPoly(im, [poly], col, cv2.LINE_AA)
        for k in range(1, len(pts) - 1):                 # flat lit facet left of every peak
            if ys[k] < ys[k - 1] and ys[k] < ys[k + 1]:
                p, l = pts[k], pts[k - 1]
                fac = np.array([p, l, l + (18, 60), (p[0] - step * .22, p[1] + amp * .55), (p[0] + step * .06, p[1] + amp * .32)]).astype(np.int32)
                cv2.fillPoly(im, [fac], hi, cv2.LINE_AA)
    ridge(560, 250, 3, (52, 32, 92), (86, 48, 124), 118)
    ridge(640, 170, 8, (34, 24, 72), (56, 36, 100), 92)
    for _ in range(420):                                 # city
        x_ = int(rng.normal(480, 210)) % W
        y_ = int(672 + rng.random() ** 1.5 * 62)
        c_ = [(255, 208, 120), (255, 160, 90), (150, 230, 255), (255, 240, 200)][int(rng.integers(0, 4))]
        cv2.rectangle(im, (x_, y_), (x_ + int(rng.integers(2, 5)), y_ + int(rng.integers(2, 4))), c_, -1)
    ridge(752, 70, 21, (18, 15, 44), (28, 23, 62), 64)
    return to_img(np.dstack([im, np.full((H, W), 255, np.uint8)]))


def sheet(path):
    s = skia.Surface(1500, 640); c = s.getCanvas(); c.clear(c4((120, 132, 165)))
    keys = ["wK", "wQ", "wR", "wB", "wN", "wP", "bK", "bQ", "bR", "bB", "bN", "bP"]
    for i, k in enumerate(keys):
        c.drawImageRect(cel(k), skia.Rect.MakeXYWH(10 + (i % 6) * 160, 10 + (i // 6) * 160, 160, 160), SMP)
    for i in range(3):
        c.drawImageRect(racer(i), skia.Rect.MakeXYWH(980 + i * 170, 10, 160, 160), SMP)
        c.drawImageRect(racer(i), skia.Rect.MakeXYWH(10 + i * 300, 330, 300, 300), SMP)
    c.drawImageRect(sky(), skia.Rect.MakeXYWH(920, 330, 560, 284), SMP)
    s.makeImageSnapshot().save(path)


if __name__ == "__main__":
    sheet(str(ROOT / "build/edits/pawn-race/art.png"))
