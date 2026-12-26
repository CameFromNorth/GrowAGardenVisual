"""The eight men of the wall as small flat signs, made to be read at 80 x 88 pixels.      icons.py  -> build/edits/players/icons/

<square>.png        ebony with a thick white edge, eyes alight        291 x 320, straight alpha
<square>_dim.png    beaten: edge and face have gone out, eyes shut
<square>_x.png      the same, crossed out with a brush
strip.png           all of them at the real size, and three times larger"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import skia

sys.path.insert(0, str(Path(__file__).resolve().parent))
from body import BUILD                                  # noqa: E402
from players import assets                              # noqa: E402

W, H, CX = 291, 320, 145.5
OUT = BUILD / "icons"
PX, MID = 545.0, .078                                    # the horse: pixels per metre, what stands in the middle
EDGE = 15.0                                             # at 80 pixels width still four pixels
LIVE = dict(edge=(238, 243, 255), fill=(43, 50, 68), shade=(20, 25, 37), band=(4, 6, 14), eye=(255, 255, 255), glint=(214, 224, 246))
DIM = dict(edge=(112, 128, 172), fill=(24, 30, 46), shade=(15, 20, 32), band=(8, 11, 20), eye=(112, 128, 172), glint=(24, 30, 46))
# every pawn is another man: half width and half height of the ball, its middle, neck, shoulders, eyes (tilt, height)
MEN = dict(a7=(73, 88, 104, 34, 78, 14, 1.0), c7=(100, 86, 116, 58, 142, 9, 1.0), d7=(86, 84, 112, 46, 108, 16, 1.0), f7=(82, 80, 132, 36, 74, 20, 1.28), g7=(88, 82, 106, 64, 146, 27, 1.0), h7=(77, 86, 108, 34, 92, 22, 1.0))


def col(c, a=255):
    return skia.Color(*c, a)


def union(*p):
    q = p[0]
    for r in p[1:]:
        q = skia.Op(q, r, skia.PathOp.kUnion_PathOp)
    return q


def bust(neck, shoulder, y):
    """collar and what is under it, running out of the picture"""
    ring = skia.Path()
    ring.addRRect(skia.RRect.MakeRectXY(skia.Rect(CX - neck - 27, y, CX + neck + 27, y + 30), 15, 15))
    b = skia.Path()
    b.moveTo(CX - neck, y + 24)
    b.cubicTo(CX - neck - 4, y + 62, CX - shoulder, y + 58, CX - shoulder, H + 40)
    b.lineTo(CX + shoulder, H + 40)
    b.cubicTo(CX + shoulder, y + 58, CX + neck + 4, y + 62, CX + neck, y + 24)
    b.close()
    return ring, b


def blade(x, y, s, tilt, tall, half=33.0):
    """one eye: a cut that falls towards the nose; s = -1 left, 1 right in the picture"""
    p = skia.Path()
    pts = [(-1.0, .22), (-.42, -.44), (.36, -.66), (.92, -.46), (1.0, -.10), (.62, .42), (.05, .62), (-.55, .50)]
    a = math.radians(tilt)
    q = []
    for u, v in pts:
        u, v = u * half, v * 21 * tall
        q.append(skia.Point(x + s * (u * math.cos(a) + v * math.sin(a)), y - u * math.sin(a) + v * math.cos(a)))
    p.addPoly(q, True)
    return p


def shut(x, y, s, tilt):
    p = skia.Path()
    a = math.radians(tilt * .6)
    p.moveTo(x - s * 27 * math.cos(a), y + 27 * math.sin(a))
    p.lineTo(x + s * 27 * math.cos(a), y - 27 * math.sin(a))
    return p


def horse():
    """our knight's head from the side, as one outline (from the mesh, so that it is the same man)"""
    z = assets("knight")
    V, F = z["small_V"], z["small_F"]
    k = 4
    s = PX * k
    X = np.stack([(-V[:, 1] + MID) * s + CX * k, (.292 - V[:, 2]) * s + 26 * k], 1)
    m = np.zeros((H * k + 400, W * k), np.uint8)
    for t in X[F]:
        cv2.fillConvexPoly(m, np.round(t).astype(np.int32), 255)
    m = cv2.GaussianBlur(m, (0, 0), 7)
    c = max(cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)[::6] / k
    p = skia.Path()
    p.addPoly([skia.Point(*q) for q in c.tolist()], True)
    at = lambda y, z_: ((-y + MID) * PX + CX, (.292 - z_) * PX + 26)
    b = skia.Path()                                     # the neck runs on, out of the picture
    b.moveTo(*at(.062, -.100))
    b.cubicTo(*at(.074, -.140), *at(.105, -.175), *at(.112, -.330))
    b.lineTo(*at(-.215, -.330))
    b.cubicTo(*at(-.200, -.190), *at(-.150, -.150), *at(-.118, -.060))
    b.close()
    return p, at, b


def bishop_head():
    p = skia.Path()
    p.moveTo(CX, 30)
    p.cubicTo(CX + 26, 52, CX + 86, 104, CX + 86, 156)
    p.cubicTo(CX + 86, 192, CX + 62, 212, CX + 52, 226)
    p.lineTo(CX - 52, 226)
    p.cubicTo(CX - 62, 212, CX - 86, 192, CX - 86, 156)
    p.cubicTo(CX - 86, 104, CX - 26, 52, CX, 30)
    p.close()
    b = skia.Path()
    b.addCircle(CX, 27, 15)
    cut = skia.Path()                                   # the cut in the mitre
    cut.addPoly([skia.Point(CX + 24, 104), skia.Point(CX + 72, 42), skia.Point(CX + 92, 58), skia.Point(CX + 42, 116)], True)
    return skia.Op(union(p, b), cut, skia.PathOp.kDifference_PathOp)


def brush(c, a, b, w, seed, colour, grow=0.0):
    """a stroke with a dry brush: fat at the start, frayed at the end"""
    r = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    t = np.linspace(0, 1, 26)
    bow = 7 * np.sin(np.pi * t)
    half = w * (.42 + .58 * np.clip(t / .16, 0, 1) ** .6) * (1 - .50 * np.clip((t - .62) / .38, 0, 1) ** 1.6)
    p = a + (b - a) * t[:, None] + n * bow[:, None]
    k0, k1 = half + r.normal(0, 1.1, 26) + grow, half + r.normal(0, 1.1, 26) + grow
    q = skia.Path()
    q.addPoly([skia.Point(*x) for x in np.concatenate([p + n * k0[:, None], (p + d * r.uniform(0, 9, 26)[:, None] * (t[:, None] > .97) - n * k1[:, None])[::-1]]).tolist()], True)
    c.drawPath(q, skia.Paint(Color=colour, AntiAlias=True, StrokeJoin=skia.Paint.kRound_Join, Style=skia.Paint.kStrokeAndFill_Style, StrokeWidth=3))
    if not grow:                                        # the hairs run apart
        for _ in range(4):
            u, o = r.uniform(.72, .95), r.uniform(-.7, .7) * w * .6
            e = a + (b - a) * u + n * (o + 7 * math.sin(math.pi * u))
            c.drawLine(*e.tolist(), *(e + d * r.uniform(24, 46)).tolist(), skia.Paint(Color=colour, AntiAlias=True, StrokeWidth=r.uniform(3, 6), StrokeCap=skia.Paint.kRound_Cap))


def icon(sq, live=True, crossed=False):
    P = LIVE if live else DIM
    s = skia.Surface(W, H)
    c = s.getCanvas()
    fill = lambda x: skia.Paint(Color=col(x), AntiAlias=True)
    if sq == "e7":
        head, at, body = horse()
        ring = None
        parts = [union(body, head), head]
    elif sq == "b7":
        head = bishop_head()
        ring, body = bust(46, 100, 224)
        parts = [body, head, ring]
    else:
        rx, ry, cy, neck, sh, tilt, tall = MEN[sq]
        head = skia.Path()
        head.addOval(skia.Rect(CX - rx, cy - ry, CX + rx, cy + ry))
        ring, body = bust(neck, sh, cy + ry - 6)
        parts = [body, head, ring]
    whole = union(*parts)
    c.drawPath(whole, skia.Paint(Color=col(P["edge"]), AntiAlias=True, Style=skia.Paint.kStrokeAndFill_Style, StrokeWidth=2 * EDGE * .62, StrokeJoin=skia.Paint.kRound_Join))
    for p in parts:
        c.drawPath(p, fill(P["fill"]))
    # one shade, one thin line where the collar lies
    for p in parts[:2]:
        c.save()
        c.clipPath(p, True)
        q = skia.Path(p)
        q.offset(-30, -12)
        c.drawPath(skia.Op(p, q, skia.PathOp.kDifference_PathOp), fill(P["shade"]))
        c.restore()
    if ring is not None:
        c.drawPath(ring, skia.Paint(Color=col(P["edge"]), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=6))
        c.drawPath(ring, fill(P["fill"]))
    # face
    if sq == "e7":
        x, y = at(.098, .128)
        c.save()
        c.clipPath(head, True)
        c.drawPath(blade(x + 4, y, 1, 18, 1.75, 47), fill(P["band"]))
        line = lambda pts, w: c.drawPath(_curve([at(*q) for q in pts]), skia.Paint(Color=col(P["edge"]), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=w, StrokeCap=skia.Paint.kRound_Cap))
        line([(.310, -.062), (.262, -.056), (.214, -.040)], 7)                               # mouth
        line([(.012, -.012), (.066, .004), (.090, .050)], 7)                                 # cheek
        c.restore()
        if live:
            c.drawPath(blade(x + 4, y, 1, 18, 1.05, 33), fill(P["eye"]))
        else:
            c.drawPath(shut(x + 4, y, 1, 24), skia.Paint(Color=col(P["eye"]), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=9, StrokeCap=skia.Paint.kRound_Cap))
    else:
        if sq == "b7":
            tilt, tall, cy, ex = 16, .92, 160, 38
        else:
            ex = .47 * rx
            cy = cy + 2
        c.save()
        c.clipPath(head, True)
        band = skia.Path()
        band.addPoly([skia.Point(CX - 130, cy - 44), skia.Point(CX - 60, cy - 37 * tall), skia.Point(CX, cy - 20), skia.Point(CX + 60, cy - 37 * tall), skia.Point(CX + 130, cy - 44), skia.Point(CX + 130, cy + 24 * tall), skia.Point(CX - 130, cy + 24 * tall)], True)
        c.drawPath(band, fill(P["band"]))
        if live and sq != "b7":                         # polished: one light on the ball
            c.save()
            c.translate(CX - rx * .34, cy - ry * .70)
            c.rotate(-24)
            c.drawOval(skia.Rect(-rx * .23, -ry * .105, rx * .23, ry * .105), fill(P["glint"]))
            c.restore()
        c.restore()
        for q in (-1, 1):
            if live:
                c.drawPath(blade(CX + q * ex, cy - 4, q, tilt, tall, 33 * min(1, (ex + 2) / 40)), fill(P["eye"]))
            else:
                c.drawPath(shut(CX + q * ex, cy - 4, q, tilt), skia.Paint(Color=col(P["eye"]), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=9, StrokeCap=skia.Paint.kRound_Cap))
    if crossed:
        for a, b, k in (((34, 40), (262, 286), 5), ((262, 30), (30, 292), 9)):
            brush(c, a, b, 11.5, k, col((4, 8, 20)), 7)
        for a, b, k in (((34, 40), (262, 286), 5), ((262, 30), (30, 292), 9)):
            brush(c, a, b, 11.5, k, col((244, 249, 255)))
    a = s.toarray(colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kUnpremul_AlphaType)
    return a


def _curve(pts):
    p = skia.Path()
    p.moveTo(*pts[0])
    p.quadTo(*pts[1], *pts[2])
    return p


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    order = [f + "7" for f in "abcdefgh"]
    rows = []
    for name, kw in (("", {}), ("_dim", dict(live=False)), ("_x", dict(live=False, crossed=True))):
        r = []
        for q in order:
            a = icon(q, **kw)
            cv2.imwrite(str(OUT / f"{q}{name}.png"), a[..., [2, 1, 0, 3]])
            bg = np.full((H, W, 3), (22, 11, 6) if not name else (150, 58, 18), np.float32)
            k = a[..., 3:] / 255
            r.append((bg * (1 - k) + a[..., [2, 1, 0]] * k).astype(np.uint8))
        rows.append(r)
    small = np.vstack([np.hstack([cv2.copyMakeBorder(cv2.resize(x, (80, 88), interpolation=cv2.INTER_AREA), 4, 4, 3, 3, cv2.BORDER_CONSTANT, value=(60, 34, 16)) for x in r]) for r in rows])
    big = np.vstack([np.hstack([cv2.copyMakeBorder(cv2.resize(x, (240, 264), interpolation=cv2.INTER_AREA), 12, 12, 9, 9, cv2.BORDER_CONSTANT, value=(60, 34, 16)) for x in r]) for r in rows])
    pad = np.zeros((small.shape[0], big.shape[1] - small.shape[1], 3), np.uint8)
    cv2.imwrite(str(OUT / "strip.png"), np.vstack([np.hstack([small, pad]), big]))
    print(len(order) * 3, "signs in", OUT)
