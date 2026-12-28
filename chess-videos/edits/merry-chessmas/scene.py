"""Backgrounds, type and small sprites: made once from the baked firs, kept in build/.../bake as png."""
import math

import cv2
import numpy as np
import skia

import plan as P

B = P.BUILD / "bake"
BGW, BGH, OX, OY = 1500, 2700, 210, 260                 # layers are larger than the picture; (OX, OY) = its top left corner
FONT = str(P.ROOT / "edits/merry-chessmas/fonts/LilitaOne-Regular.ttf")


def rd(n):
    a = cv2.imread(str(B / f"{n}.png"), -1)
    assert a is not None, n
    return cv2.cvtColor(a, cv2.COLOR_BGRA2RGBA if a.shape[2] == 4 else cv2.COLOR_BGR2RGB)


def over(dst, src, x, y):
    """straight-alpha float picture src over premultiplied RGBA float dst, top left corner at (x, y)"""
    h, w = src.shape[:2]
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(0, x), max(0, y), min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[..., 3:]
    d = dst[y0:y1, x0:x1]
    d[..., :3] = d[..., :3] * (1 - a) + s[..., :3] * a
    d[..., 3:] = d[..., 3:] * (1 - a) + a


def soft(im, s):
    return cv2.GaussianBlur(im, (0, 0), s) if s > 0 else im


def noise(w, h, seed, base, octs=5):
    r = np.random.default_rng(seed)
    a, k = np.zeros((h, w), np.float32), 1.0
    for o in range(octs):
        m = base * 2 ** o
        a += k * cv2.resize(r.normal(0, 1, (max(2, m * h // w), m)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        k *= .5
    return a / a.std()


def layers():
    """sky, far, mid, near for the cold and for the warm world, 8 bit premultiplied RGBA"""
    rng = np.random.default_rng(12)
    firs = [rd(f"fir_{i}").astype(np.float32) / 255 for i in (1, 2, 3)]
    y, x = np.mgrid[:BGH, :BGW].astype(np.float32)
    sx, sy = x - OX, y - OY                             # screen coordinates at home
    out = {}
    for w in "ab":
        cold = w == "a"
        # sky
        k = np.clip(sy / 1300, 0, 1)[..., None]
        top, bot = ((.010, .022, .070), (.10, .20, .40)) if cold else ((.012, .052, .062), (.080, .215, .185))
        s = np.array(top) * (1 - k) + np.array(bot) * k
        n = noise(BGW, BGH, 3, 3)
        cl = np.clip(.5 + .5 * n, 0, 1.4) * np.exp(-((sy - 260) / 420) ** 2)
        s += cl[..., None] * (np.array((.020, .040, .085)) if cold else np.array((.034, .036, .022)))
        d = np.hypot(sx - 902, sy - 122)
        mc = np.array((.72, .84, 1.0)) if cold else np.array((1.0, .86, .62))
        s += mc * (.34 * np.exp(-d / 95) + .16 * np.exp(-d / 330))[..., None]
        for _ in range(520):
            a, b, r, l = rng.uniform(0, BGW), rng.uniform(0, 900), rng.uniform(.5, 1.25), rng.uniform(.15, .8) ** 1.5
            cv2.circle(s, (int(a * 16), int(b * 16)), int(r * 16), (s[int(b), int(a)] + l * np.array((.8, .9, 1.0))).tolist(), -1, cv2.LINE_AA, 4)
        disc = np.clip(60 - d + .5, 0, 1)
        maria = 1 - .13 * np.clip(noise(BGW, BGH, 8, 40, 4), -.3, 1.6)
        lim = np.sqrt(np.clip(1 - (d / 61) ** 2, 0, 1)) ** .35
        s = s * (1 - disc[..., None]) + (np.array((.93, .96, 1.0)) if cold else np.array((1.0, .95, .84))) * (maria * lim * disc)[..., None]
        out[f"{w}0"] = np.dstack([s, np.ones((BGH, BGW))]).astype(np.float32)
        # forests: far (foggy), middle, near on the snow
        fog = np.array((.15, .27, .50)) if cold else np.array((.085, .185, .165))
        for q, (cnt, hh, base, blur, fg, lum) in enumerate(((20, (460, 700), 1120, 7, .66, .8), (10, (900, 1250), 1520, 4.2, .46, .85), (7, (300, 430), 1890, 1.2, .16, 1.0))):
            r2 = np.random.default_rng(40 + q)
            im = np.zeros((BGH, BGW, 4), np.float32)
            xs = np.linspace(-60, BGW + 60, cnt) + r2.uniform(-28, 28, cnt)
            for j in r2.permutation(cnt):
                e = abs(xs[j] - OX - 540) / 700
                h = r2.uniform(*hh) * (1 if q != 1 else .62 + .52 * min(1, e))
                f = firs[r2.integers(3)]
                if r2.random() < .5:
                    f = f[:, ::-1]
                f = cv2.resize(f, None, fx=h / f.shape[0], fy=h / f.shape[0], interpolation=cv2.INTER_AREA).copy()
                c = f[..., :3] * lum * r2.uniform(.8, 1.1)
                if q:                                   # soft masses of light instead of speckle: the snow as seen from far away
                    al = f[..., 3:]
                    g = h * .022
                    c = .30 * c + .70 * cv2.GaussianBlur(c * al, (0, 0), g) / np.maximum(cv2.GaussianBlur(al, (0, 0), g)[..., None], .05)
                    v = np.linspace(1.25, .62, f.shape[0])[:, None, None]
                    c = c * v
                if not cold:
                    c = c * np.array((1.02, .98, .74)) * .72
                f[..., :3] = c * (1 - fg) + fog * fg
                yb = base + r2.uniform(-40, 50) + (110 * (1 - min(1, e)) if q == 2 else 0)
                over(im, f, xs[j] - f.shape[1] / 2, OY + yb - h)
                if not cold:                            # lights in the trees
                    for _ in range(int(h / (30 if q < 2 else 20))):
                        v = r2.uniform(.12, .95)
                        lx, ly = xs[j] + r2.normal(0, .38) * v * f.shape[1] * .5, OY + yb - h * (1 - v)
                        col = np.array([(1, .72, .30), (1, .25, .18), (.35, 1, .45), (1, .80, .45)][r2.integers(4)])
                        rr = (5, 4, 4)[q]
                        x0, y0 = int(lx), int(ly)
                        if 30 < x0 < BGW - 30 and 30 < y0 < BGH - 30:
                            g = np.exp(-(np.hypot(*np.mgrid[-24:25, -24:25]) / rr) ** 1.2)[..., None].astype(np.float32)
                            p = im[y0 - 24:y0 + 25, x0 - 24:x0 + 25]
                            p[..., :3] += g * col * (1.0 if q else .8)
                            p[..., 3:] = np.maximum(p[..., 3:], np.clip(g * .9, 0, 1))
            if q < 2:                                   # mist between the rows
                m = np.clip((y - OY - base + 420) / 420, 0, 1)[..., None] ** 1.5 * (.92 if q == 0 else 1.0)
                im = im * (1 - m) + np.dstack([np.broadcast_to(fog * (.9 if cold else .8), (BGH, BGW, 3)), np.ones((BGH, BGW))]) * m
            else:
                edge = 1812 + 40 * np.sin(sx / 330 + 1) + 22 * np.sin(sx / 121) + 10 * noise(BGW, BGH, 5, 10)[BGH // 2][None]
                a = np.clip((sy - edge) / 2, 0, 1)
                hgt = soft(noise(BGW, BGH, 6, 4, 3), 14) * 34 + soft(noise(BGW, BGH, 7, 90, 2), 1.5) * .35
                gx, gy = cv2.Sobel(hgt, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(hgt, cv2.CV_32F, 0, 1) / 8
                sh = np.clip(.74 + .50 * gx - .60 * gy, .30, 1.15) * (1.05 - .40 * np.clip((sy - edge) / 500, 0, 1)) + .16 * np.exp(-np.maximum(0, sy - edge) / 14)
                c = (np.array((.44, .60, .86)) if cold else np.array((.70, .69, .70))) * sh[..., None]
                g = np.dstack([c, a])
                im[..., :3] = im[..., :3] * (1 - a[..., None]) + g[..., :3] * a[..., None]
                im[..., 3] = im[..., 3] * (1 - a) + a
            out[f"{w}{q + 1}"] = soft(im.astype(np.float32), blur)
    r = np.random.default_rng(1)
    for k, v in out.items():
        q = np.clip(v, 0, 1)
        q[..., :3] = np.minimum(q[..., :3], q[..., 3:])
        d = r.uniform(-.5, .5, (BGH, BGW, 1)) * (q[..., 3:] > .999)
        cv2.imwrite(str(B / f"bg_{k}.png"), cv2.cvtColor(np.clip(q * 255 + d + .5, 0, 255).astype(np.uint8), cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_PNG_COMPRESSION, 1])


def mask(text, size, track=0.0):
    """white letters on nothing: float mask, left offset, baseline"""
    f = skia.Font(skia.Typeface.MakeFromFile(FONT), size)
    w = int(f.measureText(text)) + 120
    h = int(size * 1.5)
    a = np.zeros((h, w, 4), np.uint8)
    c = skia.Canvas(a)
    c.drawString(text, 60, size * 1.08, f, skia.Paint(Color=0xFFFFFFFF, AntiAlias=True))
    del c
    return a[..., 3].astype(np.float32) / 255, 60, size * 1.08, f.measureText(text)


def title(text, size, c0, c1, name):
    """letters with a little body, and snow lying on every upper edge"""
    SS = 2
    m, ox, oy, w = mask(text, size * SS)
    h, wd = m.shape
    m = cv2.copyMakeBorder(m, 60, 20, 0, 0, cv2.BORDER_CONSTANT, value=0)
    oy += 60
    h = m.shape[0]
    y = np.arange(h, dtype=np.float32)[:, None]
    k = np.clip((y - (oy - size * SS * .75)) / (size * SS * .8), 0, 1)[..., None]
    col = np.array(c0) * (1 - k) + np.array(c1) * k
    d = cv2.distanceTransform((m > .5).astype(np.uint8), cv2.DIST_L2, 5)
    hh = np.sqrt(np.clip(d / (size * SS * .05), 0, 1))
    hh = soft(hh.astype(np.float32), 2)
    gx, gy = cv2.Sobel(hh, cv2.CV_32F, 1, 0), cv2.Sobel(hh, cv2.CV_32F, 0, 1)
    col = np.clip(col * (1 + np.clip(.30 * gy + .16 * gx, -.35, .35))[..., None], 0, 1)
    im = np.zeros((h, wd, 4), np.float32)
    ex = np.zeros_like(m)                               # the side of the letters
    for i in range(int(size * SS * .05)):
        ex = np.maximum(ex, np.roll(m, i, 0))
    im[..., :3] = np.array(c1) * .42
    im[..., 3] = ex
    im[..., :3] = im[..., :3] * (1 - m[..., None]) + col * m[..., None]
    # snow
    r = np.random.default_rng(len(text))
    up = np.clip(m - np.roll(m, 5, 0), 0, 1)
    up = cv2.erode(up, np.ones((1, int(size * SS * .05))))
    up = cv2.dilate(up, np.ones((1, int(size * SS * .05))))
    dd = cv2.distanceTransform((up < .5).astype(np.uint8), cv2.DIST_L2, 5)
    n = noise(wd, h, 5 + len(text), 26, 3)
    t = size * SS * (.052 + .016 * n)
    s = np.clip(1 - (dd / np.maximum(4, t)) ** 2, 0, 1) ** .5
    s = soft(s.astype(np.float32), 3)
    a = np.clip((s - .38) * 7, 0, 1)
    gx, gy = cv2.Sobel(s, cv2.CV_32F, 1, 0), cv2.Sobel(s, cv2.CV_32F, 0, 1)
    v = np.clip(.90 - .75 * gy * -1 * -1 + .25 * gx, .55, 1.06)
    sc = np.stack([v * .97, v * .985, np.clip(v * 1.0 + .05, 0, 1.06)], -1)
    im[..., :3] = im[..., :3] * (1 - a[..., None]) + sc * a[..., None]
    im[..., 3] = np.maximum(im[..., 3], a)
    im = cv2.resize(np.dstack([im[..., :3] * im[..., 3:], im[..., 3]]), (wd // SS, h // SS), interpolation=cv2.INTER_AREA)
    im[..., :3] /= np.maximum(im[..., 3:], 1e-3)
    np.save(B / f"title_{name}.npy", np.array([ox / SS, oy / SS, w / SS]))
    cv2.imwrite(str(B / f"title_{name}.png"), cv2.cvtColor((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8), cv2.COLOR_RGBA2BGRA))


def panels():
    """the four sides of the box, flying: front and back"""
    p = cv2.resize(cv2.cvtColor(cv2.imread(str(B / "paper.png")), cv2.COLOR_BGR2RGB), (400, 330), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    y, x = np.mgrid[:330, :400].astype(np.float32)
    p *= (1.08 - .35 * y / 330)[..., None]
    b = np.abs(x - 200)
    g = np.array((.93, .66, .22)) * (.80 + .35 * np.exp(-((x - 185) / 14) ** 2))[..., None]
    k = np.clip(38 - b, 0, 1)[..., None]
    p = p * (1 - .4 * np.exp(-np.maximum(0, b - 38) / 5)[..., None]) * (1 - k) + g * k
    q = np.ones((330, 400, 3), np.float32) * np.array((.96, .74, .62)) * (1.0 - .3 * x / 400)[..., None]
    for n, v in (("front", p), ("back", q)):
        cv2.imwrite(str(B / f"panel_{n}.png"), cv2.cvtColor((np.clip(v, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    panels()
    layers()
    title("merry", 196, (1.0, 1.0, .99), (.93, .95, 1.0), "1")
    title("chessmas", 208, (1.0, .84, .36), (.93, .55, .10), "2")
