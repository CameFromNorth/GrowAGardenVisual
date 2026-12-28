"""Low cameras in the same stadium: the rook against the floodlights, the shot up the file, the net from behind, the knight's eye."""
import math

import cv2
import numpy as np
import skia

import look as K
import plan as P
import stadium as S
from look import BLUE, COLD, ICE, smooth
from plan import T
from scene import ART, clamp, lerp, noise1, pulse, whip
from stadium import H, W, Cam, vn

Q = S.SQ * S.UP


def srgb(x):
    return np.clip(np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 1e-9, None) ** (1 / 2.4) - .055), 0, 1)


def blue(v):
    """linear light -> electric blue that burns white where it is strongest (display 0..255)"""
    v = np.clip(v, 0, 30)[..., None]
    c = srgb(v * np.array([.030, .165, 1.25], np.float32)) * 255
    return np.clip(c + srgb(np.clip(v - .85, 0, None) * np.array([.45, .60, .55], np.float32)) * 255, 0, 255)


def cold(v, g=1.0):
    return srgb(np.clip(v, 0, 30)[..., None] * g * np.array([.80, .90, 1.05], np.float32)) * 255


class Low:
    def __init__(s, st):
        s.st = st
        g = st.grass.lv
        s.mip = [l[..., :3] for l in g]
        s.seats, s.ring, s.lamps = st.seats, st.ring, st.lamps
        s.art = {}
        s.sp = {}

    def npz(s, n):
        if n not in s.art:
            z = np.load(ART / f"{n}.npz")
            d = {k: (z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k]) for k in z.files}
            if n.startswith("run"):                            # photographed from the left, used from the right: mirrored
                w = d["alpha"].shape[1]
                d = {k: (v[:, ::-1].copy() if v.ndim == 2 and v.shape[1] == w else v) for k, v in d.items()}
                for k in ("foot_px", "head_px"):
                    d[k] = np.array([w - 1 - d[k][0], d[k][1]])
            s.art[n] = d
        return s.art[n]

    # ------------------------------------------------------------ the world
    def world(s, cam, t, w=W, h=H, ex=0.0, bokeh=0.0, crowd=1.0, on=1.0, pitch=1.0, sheen=1.0, floodk=1.0, haze=1.0, near=1.0):
        """-> picture (float32 0..255), light (quarter size), strong light (quarter size)"""
        k = w / W
        a = np.zeros((h, w, 3), np.float32)
        Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
        far = cam.px([[4 + 40 * cam.fw[0], 4 + 40 * cam.fw[1], 6.0]])[0][0]
        a += np.array([3, 5, 11], np.float32) + np.array([13, 21, 40], np.float32) * np.exp(-((Y / k - far[1]) / 420) ** 2)[..., None] * haze
        E = np.zeros((h // 4, w // 4, 3), np.float32)
        E2 = np.zeros_like(E)
        # --- crowd
        Pp, sz, br, ph, li = s.seats
        q, d = cam.px(Pp)
        r = sz * .070 * cam.f / np.maximum(d, .1)
        ok = (d > near) & (q[:, 0] > -60) & (q[:, 0] < W + 60) & (q[:, 1] > -60) & (q[:, 1] < H + 60)
        q, r, d, br, ph, li, z = q[ok], r[ok], d[ok], br[ok], ph[ok], li[ok], Pp[ok, 2]
        o = np.argsort(-d)
        jump_ = 2.2 * ex * np.abs(np.sin(t * 10 + ph * 6.3)) * r if ex > .5 else np.zeros(len(q))
        jump = ex * np.abs(np.sin(t * 10 + ph * 6.3)) * r * 1.6 if ex else np.zeros(len(q))
        c = np.zeros_like(a)
        c[:] = a
        # bodies first, then heads, row by row
        S.heads(c, q[o, 0] * k, (q[o, 1] - jump[o] + r[o] * 1.5) * k, r[o] * 1.25 * k, np.zeros(len(o)), -np.ones(len(o)), br[o] * 40 * crowd, np.array([.55, .72, 1.05]))
        S.heads(c, q[o, 0] * k, (q[o, 1] - jump[o]) * k, r[o] * k, np.full(len(o), .25), -np.full(len(o), .97), br[o] * 104 * crowd, np.array([.62, .78, 1.05]))
        if bokeh:
            c = cv2.GaussianBlur(c, (0, 0), bokeh * .62 * k)
        a = c
        lit = li < .11 + .42 * ex
        tw = .35 + .65 * np.abs(np.sin(t * (1.2 + 3 * ph) + ph * 40)) ** 2
        bl = (ph * 7.7) % 1 < .30
        col = np.where(bl[:, None], np.array([[.16, .44, 1.0]]), np.array([[.86, .93, 1.0]]))
        rr = np.sqrt((r * .20) ** 2 + (bokeh * .95) ** 2) + .4
        v = tw * (2.6 + 5 * ex) * (r * .20 + .8) ** 2 / (rr + .5) ** 1.35
        S.discs(E, q[lit, 0] * k / 4, (q[lit, 1] - jump_[lit]) * k / 4, rr[lit] * k / 4, v[lit] * on, col[lit], .30)
        # --- band of light between the tiers
        lo, up = s.ring
        for j, (pl, wd, vv) in enumerate(((.5 * (lo + up), .20, 120), (up, .035, 255), (lo, .035, 255))):
            M = S.lines((h // 2, w // 2), cam, [np.vstack([pl, pl[:1]])], wd, vv).astype(np.float32) / 255
            if bokeh:
                M = cv2.GaussianBlur(M, (0, 0), bokeh * .3 * k)
            dash = .35 + .65 * (((X[::2, ::2][:h // 2, :w // 2] / k + t * 300) % 240) < 150) if j == 0 else 1.0
            a = K.screen(a, cv2.resize(M * dash, (w, h), interpolation=cv2.INTER_LINEAR)[..., None] * np.array([58, 80, 122], np.float32) * on)
        # --- pitch
        if pitch:
            a = s.ground(a, cam, k, pitch)
        # --- floodlights
        L, bank = s.lamps
        q, d = cam.px(L)
        ok = d > 1
        r = np.sqrt((.125 * cam.f / np.maximum(d, 1)) ** 2 + (bokeh * .8) ** 2)
        fl = np.array([1, 1, 1, 1, .55, .55])[bank] * floodk * on
        S.discs(E2, q[ok, 0] * k / 4, q[ok, 1] * k / 4, r[ok] * k / 4, 6.5 * fl[ok], np.tile([[.90, .96, 1.0]], (ok.sum(), 1)), .35)
        # wet grass mirrors them
        if pitch and sheen:
            hz = cam.px([[4 + 60 * cam.fw[0], 4 + 60 * cam.fw[1], 0.0]])[0][0][1] * k / 4
            m = np.zeros_like(E2)
            n = E2.shape[0]
            src = E2 + .5 * E
            hi = int(np.clip(hz, 1, n - 1))
            b = min(hi, n - hi)
            m[hi:hi + b] = src[hi - b:hi][::-1]
            m = cv2.GaussianBlur(cv2.GaussianBlur(m, (0, 0), sigmaX=2.5 * k, sigmaY=34 * k), (0, 0), 1.2)
            gr = 1 + .55 * vn(n, m.shape[1], (1.6, 7), 31)[..., None]
            E += m * gr * .85 * sheen
        return a, E, E2

    def ground(s, a, cam, k, light=1.0):
        h, w = a.shape[:2]
        n = s.mip[0].shape[0]
        Hm = cam.hom()
        Tx = lambda f: np.array([[f / Q, 0, -S.RIM], [0, -f / Q, 8 + S.RIM], [0, 0, 1.0]])
        Sc = np.diag([k, k, 1.0])
        # plain grass out to the stands
        Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
        Hi = np.linalg.inv(Sc @ Hm)
        den = Hi[2, 0] * X + Hi[2, 1] * Y + Hi[2, 2]
        gx, gy = (Hi[0, 0] * X + Hi[0, 1] * Y + Hi[0, 2]) / den, (Hi[1, 0] * X + Hi[1, 1] * Y + Hi[1, 2]) / den
        dep = (gx - cam.eye[0]) * cam.fw[0] + (gy - cam.eye[1]) * cam.fw[1] - cam.eye[2] * cam.fw[2]
        out = np.maximum(np.maximum(-gx, gx - 8), np.maximum(-gy, gy - 8))
        on = (dep > .02) & (out < 2.05)
        base = np.array([9, 13, 21], np.float32) * np.clip(1.25 - .28 * np.maximum(out, 0), .3, 1.2)[..., None]
        img = np.where(on[..., None], base, a)
        # the pitch itself: far away from a smaller picture so that nothing flickers
        tex = np.zeros_like(a)
        wt = np.zeros((h, w), np.float32)
        for l in range(min(4, len(s.mip))):
            M = Sc @ Hm @ Tx(2 ** l)
            lo, hi_ = cam.f / Q * .62 / 2 ** -l, cam.f / Q * .62 / 2 ** -(l + 1)
            z0, z1 = (0 if l == 0 else lo), (1e9 if l == min(4, len(s.mip)) - 1 else hi_)
            m = np.clip((dep - z0 * .8) / (z0 * .4 + 1e-6), 0, 1) if l else np.ones((h, w), np.float32)
            m = m * (np.clip((z1 * 1.2 - dep) / (z1 * .4), 0, 1) if z1 < 1e8 else 1)
            m = np.where(on & (out < S.RIM - .02), m, 0).astype(np.float32)
            if m.max() <= 0:
                continue
            p = cv2.warpPerspective(s.mip[l], M, (w, h), flags=cv2.INTER_LINEAR).astype(np.float32)
            tex += p * m[..., None]
            wt += m
        inn = np.clip((S.RIM - .05 - out) / .25, 0, 1) * (wt > 0)
        tex = tex / np.maximum(wt, 1e-3)[..., None]
        img = img * (1 - inn[..., None]) + tex * inn[..., None] * 1.05
        g = 1 + .16 * vn(h, w, (2.2 * k, 5 * k), 44) * np.clip(2.5 / np.maximum(dep, .2), 0, 1)
        return img * g[..., None].astype(np.float32) * np.where(on, light, 1.0)[..., None].astype(np.float32)

    def lines(s, a, cam, polys, wd, col, al, blur=0.0):
        M = S.lines(a.shape[:2], cam, polys, wd, 255).astype(np.float32) / 255
        if blur:
            M = cv2.GaussianBlur(M, (0, 0), blur)
        M = M[..., None] * al
        return a * (1 - M) + np.array(col, np.float32) * M

    def goal(s, a, cam, side=1, net=.8, post=1.0, blur=0.0, push=0.0):
        fr, nt = S.goal(side, push, (3.5, .9), 0, (34, 8, 14))
        a = s.lines(a, cam, nt, .011, (190, 206, 236), .55 * net, blur)
        return s.lines(a, cam, fr, .060, (244, 249, 255), post, blur)

    # ------------------------------------------------------------ pieces as pictures
    def sprite(s, kind, white, yaw=0, pitch=5, side="rim"):
        key = (kind, white, yaw, pitch)
        if key not in s.sp:
            from photo_set import cutout
            kw = dict(size=700, yaw=yaw, pitch=pitch, lens=60, spp=64, meta=True, contrast=.7)
            im, m = cutout(kind, "white" if white else "black", light="rim", **kw)
            r = im[..., 0].astype(np.float32)
            b = cutout(kind, "white" if white else "black", light="studio", **{k: v for k, v in kw.items() if k != "meta"})[..., 0].astype(np.float32)
            al = im[..., 3].astype(np.float32) / 255
            if white:
                e = np.clip((r / 255)[..., None] * 1.25, 0, 1) ** 1.1
                c = b[..., None] * .98 * np.array([.95, .98, 1.02], np.float32) * (1 - e) + e * np.array([44, 126, 255], np.float32) + np.clip(e - .8, 0, 1) * 300
            else:
                c = b[..., None] * .55 * np.array([.85, .95, 1.1], np.float32) + (r / 255)[..., None] ** 1.1 * np.array([205, 220, 244], np.float32)
            s.sp[key] = np.dstack([np.clip(c, 0, 255) * al[..., None], al]), m
        return s.sp[key]

    def paste(s, a, pic, x, y, k, ax, ay, rot=0.0, alpha=1.0, light=1.0, blur=0.0, flip=False, smear=(0, 0)):
        """premultiplied float picture (RGB 0..255, A 0..1): its point (ax, ay) goes to (x, y)"""
        h, w = a.shape[:2]
        ph, pw = pic.shape[:2]
        c, sn = math.cos(math.radians(rot)) * k, math.sin(math.radians(rot)) * k
        fx = -1 if flip else 1
        M = np.float32([[c * fx, -sn, x - c * fx * ax + sn * ay], [sn * fx, c, y - sn * fx * ax - c * ay]])
        cor = (M @ np.array([[0, pw, 0, pw], [0, 0, ph, ph], [1, 1, 1, 1.0]]))
        pad = 6 * blur + max(abs(smear[0]), abs(smear[1])) + 4
        x0, x1 = int(max(0, cor[0].min() - pad)), int(min(w, cor[0].max() + pad))
        y0, y1 = int(max(0, cor[1].min() - pad)), int(min(h, cor[1].max() + pad))
        if x1 <= x0 or y1 <= y0:
            return a
        M[0, 2] -= x0
        M[1, 2] -= y0
        src = pic
        kk = k
        while kk < .5:
            src = cv2.resize(src, (src.shape[1] // 2, src.shape[0] // 2), interpolation=cv2.INTER_AREA)
            M = M @ np.float32([[2, 0, 0], [0, 2, 0], [0, 0, 1]])
            kk *= 2
        q = cv2.warpAffine(src, M.astype(np.float32), (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if blur > .3:
            q = cv2.GaussianBlur(q, (0, 0), blur)
        if smear != (0, 0):
            n = int(max(abs(smear[0]), abs(smear[1])) / 3) + 1
            acc = np.zeros_like(q)
            for i in range(n):
                f = i / max(1, n - 1) - .5
                acc += cv2.warpAffine(q, np.float32([[1, 0, smear[0] * f], [0, 1, smear[1] * f]]), (q.shape[1], q.shape[0]))
            q = acc / n
        A = q[..., 3:] * alpha
        a[y0:y1, x0:x1] = a[y0:y1, x0:x1] * (1 - A) + q[..., :3] * alpha * light
        return a

    def man(s, a, cam, kind, white, x, y, yaw=0, blur=0.0, light=1.0, shadow=.6, rot=0.0, smear=(0, 0), z=0.0, scale=1.0):
        """a piece standing on the pitch"""
        pic, m = s.sprite(kind, white, yaw)
        q, d = cam.px([[x, y, z]])
        if d[0] < .3:
            return a
        k = a.shape[1] / W
        u = cam.f / d[0] * k * (scale or 1)
        px, py = q[0] * k
        if shadow:
            w_, h_ = .52 * u, .10 * u
            x0, x1, y0, y1 = int(max(0, px - 2 * w_)), int(min(a.shape[1], px + 2 * w_)), int(max(0, py - 3 * h_)), int(min(a.shape[0], py + 3 * h_))
            if x1 > x0 and y1 > y0:
                Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                e = np.exp(-(((X - px) / w_) ** 2 + ((Y - py) / h_) ** 2))
                a[y0:y1, x0:x1] *= (1 - shadow * e)[..., None]
        if not scale:
            return a
        return s.paste(a, pic, px, py, u / m["unit"], m["base"][0], m["base"][1], rot, 1.0, light, blur, smear=smear)

    # ------------------------------------------------------------ the hero
    def rook(s, name, rim=1.0, body=1.0, ball=0.0, flick=0.0):
        """the scorer: white porcelain, blue light on both sides"""
        z = s.npz(name)
        al = z["alpha"]
        e = (z["left"] + z["right"]) * rim * (1 + flick)
        lin = z["sky"][..., None] ** 2 * np.array([.026, .044, .090], np.float32) * body
        f = .185 * (z["front"] / .185) ** 1.6              # a clear light side and a clear shadow side
        lin = lin + f[..., None] * np.array([3.5, 3.8, 4.2], np.float32) * body
        lin = lin + z["up" if "up" in z else "top"][..., None] * np.array([.8, 1.15, 1.8], np.float32) * body
        lin = lin * (1 - .80 * np.clip(e * 1.5, 0, 1))[..., None]                       # where the blue light lies, it is blue
        lin = lin + e[..., None] * np.array([.010, .135, 1.20], np.float32) + np.clip(e - .80, 0, None)[..., None] * np.array([.50, .62, .50], np.float32)
        if ball:
            lin = lin + z["ball"][..., None] * np.array([.16, .42, 1.5], np.float32) * ball
        c = srgb(lin) * 255
        return np.dstack([np.clip(c, 0, 255) * al[..., None], al]).astype(np.float32), z

    def rain(s, a, t, v=1.0, n=240, ang=-9, seed=0):
        h, w = a.shape[:2]
        r = np.random.default_rng(7 + seed)
        M = np.zeros((h, w), np.uint8)
        k = w / W
        dx = math.tan(math.radians(ang))
        for i in range(n):
            sp, x, L, y0 = r.uniform(1400, 3200), r.uniform(-200, W + 200), r.uniform(26, 90), r.uniform(0, H + 200)
            y = (y0 + sp * t) % (H + 200) - 100
            xx = x - dx * -y * .5
            cv2.line(M, (int(xx * k * 16), int(y * k * 16)), (int((xx - dx * -L) * k * 16), int((y + L) * k * 16)), int(r.uniform(30, 120) * sp / 3200), max(1, int(1.3 * k)), cv2.LINE_AA, 4)
        lum = cv2.resize(cv2.GaussianBlur(cv2.resize(a.mean(-1), (w // 16, h // 16), interpolation=cv2.INTER_AREA), (0, 0), 4), (w, h))
        return K.screen(a, (M.astype(np.float32) / 255 * (.12 + np.clip(lum / 120, 0, 1.3)) * v)[..., None] * np.array([170, 205, 255], np.float32) * .9)

    def light(s, a, E, E2, g=62, star=.55, big=1.0, haze=1.2, crowd=1.0):
        up = lambda e: cv2.resize(e, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
        a = K.screen(a, up(E + K.bloom(E, big=.5, haze=.3)) * 66 * crowd)
        return K.screen(a, up(E2 + K.bloom(E2, star=star, big=big, haze=haze)) * g)

    # ------------------------------------------------------------ air
    def air(s, a, cam, t, v=1.0, back=None):
        """shafts from the floodlight banks and a glow of lit mist; back = (x, y, radius, strength) of a glow behind the hero"""
        h, w = a.shape[:2]
        k = w / W / 8
        M = np.zeros((h // 8, w // 8), np.float32)
        L, bank = s.lamps
        for b in range(4):
            q, d = cam.px([L[bank == b].mean(0)])
            if d[0] < 1:
                continue
            x, y = q[0]
            for j, (dx, wd, g) in enumerate(((-520, 190, .5), (-160, 150, .7), (190, 170, .6), (560, 210, .45))):
                p = np.zeros_like(M)
                o = 34 * noise1(t * .25, 5 * b + j)
                sg = 1 if x < W / 2 else -1
                cv2.fillPoly(p, [(np.array([[x - 30, y], [x + 30, y], [x + sg * dx + wd + o, y + 1500], [x + sg * dx - wd + o, y + 1500]]) * k).astype(np.int32)], 1.0)
                M += g * cv2.GaussianBlur(p, (0, 0), 6 * w / W)
            Y, X = np.mgrid[0:M.shape[0], 0:M.shape[1]].astype(np.float32)
            r = np.hypot(X - x * k, Y - y * k) / k
            M += 1.5 * np.exp(-r / 210) + .75 * np.exp(-r / 620)
        n = 1 + .38 * vn(M.shape[0], M.shape[1], (26, 60), 71) + .2 * vn(M.shape[0], M.shape[1], (9, 20), 72)
        Y = np.linspace(0, 1, M.shape[0], dtype=np.float32)[:, None]
        M = M * n * np.clip(1.25 - Y, .1, 1)
        if back:
            x, y, r, g = back
            Yy, X = np.mgrid[0:M.shape[0], 0:M.shape[1]].astype(np.float32)
            M += g * np.exp(-(((X - x * k) / (r * k)) ** 2 + ((Yy - y * k) / (r * 1.25 * k)) ** 2)) * n
        M = cv2.resize(M, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
        return K.screen(a, np.clip(M, 0, 6) * np.array([46, 68, 112], np.float32) * v)

    def fire(s, name, i, key="a"):
        z = s.npz("fire_" + name)[key]
        return z[int(i) % len(z)]

    def burning(s, a, pic, name, t, x, y, kk, z0, w, h, rot=0.0, grow=1.0, dx=0.0, dy=0.0, behind=1.0, fps=30):
        """fire strip behind the hero, then the hero"""
        T_ = s.fire(name, round(t * fps))
        M = np.float32([[w / T_.shape[1], 0, dx], [0, h / T_.shape[0], dy]])
        rgb, al, gl = K.flame(T_, w, h, M, grow)
        a = K.screen(a, gl * .95 * behind)
        a = a * (1 - al[..., None] * behind) + rgb * behind
        a = s.paste(a, pic, x, y, kk, z0[0], z0[1], rot)
        return K.screen(a, gl * .10 * behind)

    # ------------------------------------------------------------ hook and end: the rook against the floodlights
    PCAM = ((3.5, -2.75, .24), (3.5, .5, .985), 46)

    def portrait(s, t, w=W, h=H, burn=1.0, ex=0.0, on=1.0, push=0.0, sway=1.0):
        """on: floodlights 0..1, burn: the fire, push: the camera goes in"""
        k = w / W
        e, g, fov = s.PCAM
        cam = Cam((e[0] + .10 * sway * noise1(t * .35, 3), e[1] + .28 * push, e[2]), (g[0] + .02 * sway * noise1(t * .4, 4), g[1], g[2] - .03 * push), fov)
        a, E, E2 = s.world(cam, t, w, h, ex=ex, bokeh=10, on=.25 + .75 * on, crowd=.34 + .22 * on, haze=.35)
        a = s.goal(a, cam, 1, blur=6 * k, net=.42, post=.42)
        q, d = cam.px([[3.5, .5, 0]])
        x, y = q[0] * k
        a = s.air(a, cam, t, .50 * on, back=(540, 1060, 400, 1.9))
        a = s.light(a, E, E2 * on, g=60, star=.95, haze=1.15, big=1.0)
        pic, z = s.rook("rook", rim=1.15 * (.45 + .55 * burn), body=.80 * (.35 + .65 * on), flick=.10 * noise1(t * 11, 4))
        z0, z1 = z["foot_px"], z["head_px"]
        kk = cam.f / d[0] * 1.12 / (z0[1] - z1[1]) * k
        a = s.paste(a, pic[::-1].copy(), x, y + 8 * k, kk, z0[0], pic.shape[0] - 1 - z0[1], alpha=.26, light=.9, blur=7 * k)       # his mirror in the wet grass
        c0 = Cam(*s.PCAM).px([[3.5, .5, 0]])[0][0] * k
        a = s.burning(a, pic, "portrait", t, x, y, kk, z0, w, h, 0, .35 + .65 * burn, x - c0[0], y - c0[1])
        E3 = np.zeros_like(E2)                          # the light at his foot
        K.orb(E3, x / k + 262, y / k - 62, 13, 5.0, (1, 1, 1))
        K.orb(E3, x / k + 262, y / k - 62, 55, .7, (.4, .66, 1.2))
        a = K.screen(a, cv2.resize(E3 + K.bloom(E3, star=.9, haze=.8), (w, h), interpolation=cv2.INTER_LINEAR) * 62)
        return s.rain(a, t, .9 * (.4 + .6 * on))

    # ------------------------------------------------------------ the shot
    OFF = np.array([.80, -2.45, .36])                   # the camera from the rook's foot

    @staticmethod
    def pose(q):
        """q 0..1 = beat 142..144.  Almost still, he leans back, then into it; the kick; then everything stretches until the net has it"""
        b = 2 * q
        lean = -5 * smooth(b / .44) if b < .50 else lerp(-5, 17, float(smooth((b - .50) / .42)))
        x = clamp((b - .68) / 1.32)
        u = .012 * float(smooth(b / .7)) + .988 * x ** 2.45
        v = x ** 1.25                                   # speed 0..1
        fly = clamp((x - .80) / .20)                    # the light leaves him
        return dict(b=b, lean=float(lean), u=u, v=v, fly=fly, lane=float(smooth((b - .06) / .46)), burn=float(smooth((b - .10) / .60)), lead=.46 + .74 * float(smooth((b - .70) / .34)), x=x)

    @staticmethod
    def shotcam(p, shake=(0, 0)):
        r0 = np.array([3.5, lerp(.5, 7.5, p["u"]), 0.0])
        eye = r0 + Low.OFF
        kg, rk = np.array([5.62, 7.5, .80]), r0 + np.array([-.06, 0, .66])
        n = lambda v: v / np.linalg.norm(v)
        a = .385 - .09 * p["v"]
        roll = 3 + 6.5 * p["v"]
        return Cam(eye, eye + a * n(kg - eye) + (1 - a) * n(rk - eye), 60 + 20 * p["v"], roll=roll, centre=(540 + shake[0], 985 + shake[1])), r0, roll

    def lean(s, p):
        """the picture of him at this moment, and the small turn that is still missing"""
        if not hasattr(s, "leans"):
            s.leans = [(float(s.npz(f"run{i:02d}")["lean"]), i) for i in range(len(list(ART.glob("run[0-9][0-9].npz"))))]
            z = [s.npz(f"run{i:02d}") for _, i in s.leans]
            s.axis = [math.degrees(math.atan2(k["head_px"][0] - k["foot_px"][0], k["foot_px"][1] - k["head_px"][1])) for k in z]
        L = [l for l, _ in s.leans]
        j = min(range(len(L)), key=lambda k: abs(L[k] - p["lean"]))
        return f"run{s.leans[j][1]:02d}", float(np.interp(p["lean"], L, s.axis)) - s.axis[j]

    def shot(s, q, w=W, h=H, on=.10, tw=0.0, i=None):
        """one movement without a cut.  The stadium is dark and silent: only the lane, the light and he"""
        k = w / W
        p = s.pose(q)
        v = p["v"]
        t = tw + 2 * q * P.BEAT
        sh = (7 * noise1(t * 13, 1) * v, 7 * noise1(t * 13, 2) * v)
        cam, r0, roll = s.shotcam(p, sh)
        ry = r0[1]
        a, E, E2 = s.world(cam, tw, w, h, on=.35 + .65 * on, crowd=.30 + .5 * on, haze=.25, sheen=.8, pitch=1.15)
        far = lerp(ry + .3, 8.0, p["lane"])
        lane = np.zeros((h, w), np.uint8)               # the open lane: it lights up before he goes
        c_, d = cam.px([[3.04, cam.eye[1] + .35, 0], [3.96, cam.eye[1] + .35, 0], [3.96, far, 0], [3.04, far, 0]])
        cv2.fillPoly(lane, [np.round(c_ * k * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        e = cv2.morphologyEx(lane, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32) / 255
        ln = lane.astype(np.float32)[..., None] / 255
        lum = a.mean(-1, keepdims=True)                 # its squares stay readable: they are what makes the speed
        a = a * (1 - ln) + ln * np.clip(lum * np.array([.55, 1.75, 4.6], np.float32) + np.array([2, 16, 74], np.float32), 0, 235)
        a = K.screen(a, cv2.GaussianBlur(ln[..., 0], (0, 0), 26 * k)[..., None] * .45 * np.array([14, 66, 210], np.float32))
        a = K.screen(a, (e * .8)[..., None] * np.array([90, 160, 255], np.float32))
        a = s.goal(a, cam, 1, net=1.0)
        g0 = cam.px([[4.2, 8.6, .7]])[0][0]
        a = s.air(a, cam, tw, .20 + .25 * on, back=(g0[0], g0[1], 330, 1.6))
        a = s.light(a, E, E2 * (.30 + .7 * on), g=60, star=.8, haze=.9, big=.8)
        vx, vy = cam.px([[3.90, 9.0, .75]])[0][0] * k
        if v > .02:
            a = K.zoomblur(a, vx, vy, .10 * v, 5)
            for n, wd, r0_, g, sd in ((170, (1.0, 5.5), 300, .44, int(t * 30) // 2), (46, (5, 20), 600, .66, 50 + int(t * 30) // 2)):
                m = K.rush(h, w, vx, vy, r0_ * k, n, sd, (wd[0] * k, wd[1] * k), aspect=1.15)
                a = K.screen(a, m[..., None] * np.array([120, 178, 255], np.float32) * g * v)
        for kd, wh, x, y in sorted(P.men(s.st.plies[73]["fen"], ("d1", "h1")), key=lambda m: -m[3]):            # the men stand sharp in the rush
            if y - cam.eye[1] < .75:
                continue
            q0 = cam.px([[x, y, .5]])[0][0] * k
            sm = (q0 - np.array([vx, vy])) * .055 * v
            a = s.man(a, cam, kd, wh, x, y, 180 if kd == "knight" else 0, light=.95, smear=(float(sm[0]), float(sm[1])))
        E3 = np.zeros((h // 4, w // 4, 3), np.float32)  # the light: at his foot, then ahead of him, stretched, then in the net
        b0 = np.array([3.56, ry + p["lead"], .17])
        b1 = b0 + (np.array([3.55, 8.95, .64]) - b0) * p["fly"] ** 1.25
        tail = np.array([3.55, b1[1] - (.10 + 1.7 * v), .17])
        n = 30
        for j in range(n):
            f = j / (n - 1)
            c_, d = cam.px([b1 + (tail - b1) * f])
            if d[0] > .3:
                K.orb(E3, c_[0][0], c_[0][1], .064 * cam.f / d[0] * (1 - .6 * f), (4.2 if j == 0 else 1.05) * (1 - f) ** 1.3, (1, 1, 1) if j < 2 else (.36, .64, 1.3))
        c_, d = cam.px([b1])
        K.orb(E3, c_[0][0], c_[0][1], .20 * cam.f / d[0], .72 + .5 * p["lane"], (.42, .68, 1.2))
        Lb = cv2.resize(E3 + K.bloom(E3, star=.9, haze=.9), (w, h), interpolation=cv2.INTER_LINEAR) * 60
        a = K.screen(a, Lb)
        nm, rest = s.lean(p)
        pic, z = s.rook(nm, rim=1.10 + .35 * p["burn"], body=.98 + .30 * p["burn"], ball=(.35 + .65 * p["lane"]) * (1 - .6 * p["fly"]))
        c_, d = cam.px([r0])
        x, y = c_[0] * k
        kk = cam.f / float(z["ppu"]) * k
        z0 = z["foot_px"]
        back = np.array([x - vx, y - vy], np.float32) / max(1, math.hypot(x - vx, y - vy))
        rot = roll + rest
        if v > .25:                                     # after-images towards us
            for sc, al_, bl in ((1.20, .10, 10), (1.10, .18, 6)):
                gh = np.dstack([pic[..., :3] * np.array([.22, .55, 1.25], np.float32), pic[..., 3]]).astype(np.float32)
                a = s.paste(a, gh, x + float(back[0]) * (sc - 1) * 800 * k, y + float(back[1]) * (sc - 1) * 800 * k, kk * sc, z0[0], z0[1], rot, alpha=al_ * v, blur=bl * k)
        a = s.burning(a, pic, "run", i / 30 if i is not None else q * 2 * P.BEAT, x, y, kk, z0, w, h, rot, p["burn"])
        a = K.screen(a, Lb * .30)
        if v > .1:                                      # torn grass
            r = np.random.default_rng(int(t * 30))
            for _ in range(int(80 * v)):
                f = r.random()
                px, py = x + (r.normal() * 150 + float(back[0]) * 420 * f) * k, y + (-abs(r.normal()) * 80 + float(back[1]) * 330 * f) * k
                L = r.uniform(8, 40) * k
                cv2.line(a, (int(px), int(py)), (int(px + float(back[0]) * L), int(py + float(back[1]) * L - 4 * k)), (float(40 + 90 * f), float(90 + 100 * f), float(190 + 60 * f)), max(1, int(r.uniform(1, 4.5) * k)), cv2.LINE_AA)
        return a

    # ------------------------------------------------------------ one touch from losing: over the black queen's shoulder
    DCAM = ((3.17, 5.45, .60), (7.13, .70, 1.22), 62)

    def duel(s, t, w=W, h=H, on=1.0, push=0.0, tw=None):
        """33...Qf4: White's king has left his goal, h2 is open"""
        k = w / W
        tw = t if tw is None else tw
        e, g, fov = s.DCAM
        d_ = np.array([.64, -.77, 0])
        eye = np.array(e) + d_ * .30 * push + np.array([.05 * noise1(t * .5, 5), 0, .02 * noise1(t * .4, 6)])
        cam = Cam(eye, g, fov, roll=-4, centre=(540, 1045))
        a, E, E2 = s.world(cam, tw, w, h, on=on, crowd=.62, haze=.6, bokeh=4.5)
        a = s.goal(a, cam, -1, net=1.0)
        a = s.air(a, cam, tw, .45 * on, back=(600, 900, 420, .8))
        men = sorted(P.men(s.st.plies[65]["fen"]), key=lambda m: -float(np.linalg.norm(np.array(m[2:4]) - eye[:2])))
        # the open way to h2
        ln = np.zeros((h, w), np.uint8)
        c = lambda x, y: cam.px([[x, y, 0]])[0][0] * k
        n = np.array([.707, .707]) * .10
        cv2.fillPoly(ln, [np.round(np.array([c(5.5 - n[0], 3.5 - n[1]), c(5.5 + n[0], 3.5 + n[1]), c(7.5 + n[0], 1.5 + n[1]), c(7.5 - n[0], 1.5 - n[1])]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        ln = ln.astype(np.float32) / 255
        a = K.screen(a, (ln * .55 + cv2.GaussianBlur(ln, (0, 0), 16 * k) * .9)[..., None] * np.array([190, 210, 240], np.float32))
        a = s.light(a, E, E2, g=60, star=.8, haze=1.0, big=.9)
        for kd, wh, x, y in men:
            ds = float(np.linalg.norm(np.array([x, y]) - eye[:2]))
            q, dp = cam.px([[x, y, 0]])
            if dp[0] < .9 or (kd, wh) == ("queen", False):
                continue
            yw = 180 if kd == "knight" else 0
            if (kd, wh) == ("king", True):              # he stands alone in the light
                u = cam.f / dp[0]
                g_ = np.exp(-(((np.arange(w)[None] / k - q[0][0]) / (u * .75)) ** 2 + ((np.arange(h)[:, None] / k - q[0][1] + u * .8) / (u * 1.15)) ** 2)).astype(np.float32)
                a = K.screen(a, g_[..., None] * np.array([26, 92, 235], np.float32) * .62)
            a = s.man(a, cam, kd, wh, x, y, yw, blur=max(0, (2.2 - dp[0]) * 7) * k, light=1.05 if (kd, wh) == ("king", True) else .85)
        q, d = cam.px([[5.5, 3.5, 0]])                  # the queen, large, cold edges
        pic, m = s.queen()
        u = cam.f / d[0] * k
        a = s.man(a, cam, "pawn", False, 5.5, 3.5, shadow=.7, scale=0)
        kk = u / m["unit"]
        x, y = q[0] * k
        al = np.zeros((h // 4, w // 4, 3), np.float32)
        al = s.paste(al, np.dstack([pic[..., 3:] * 255] * 3 + [pic[..., 3:]]).astype(np.float32), x / 4, y / 4, kk / 4, m["base"][0], m["base"][1], 0)
        gl = cv2.resize(cv2.GaussianBlur(al, (0, 0), 9 * k), (w, h), interpolation=cv2.INTER_LINEAR) / 255
        a = K.screen(a, gl * np.array([110, 128, 160], np.float32) * .55)
        a = s.paste(a, pic, x, y, kk, m["base"][0], m["base"][1], 0)
        E3 = np.zeros_like(E2)                          # the light lies at her foot
        o = cam.px([[5.78, 3.12, .12]])[0][0]
        K.orb(E3, o[0], o[1], 17, 5.0, (1, 1, 1))
        K.orb(E3, o[0], o[1], 70, .7, (.75, .86, 1.05))
        a = K.screen(a, cv2.resize(E3 + K.bloom(E3, star=1.0, haze=.9), (w, h), interpolation=cv2.INTER_LINEAR) * 62)
        return s.rain(a, tw, .9 * on)

    def queen(s):
        if "queen" not in s.sp:
            from photo_set import cutout
            kw = dict(size=1700, yaw=11, pitch=3, lens=50, spp=64, meta=True, contrast=.7)
            r, m = cutout("queen", "black", light="rim", **kw)
            b, _ = cutout("queen", "black", light="studio", **kw)
            al = r[..., 3].astype(np.float32) / 255
            c = b[..., :1].astype(np.float32) * .42 * np.array([.85, .95, 1.1], np.float32) + (r[..., :1].astype(np.float32) / 255) ** 1.1 * np.array([216, 230, 252], np.float32) * 1.1
            s.sp["queen"] = np.dstack([np.clip(c, 0, 255) * al[..., None], al]).astype(np.float32), m
        return s.sp["queen"]

    # ------------------------------------------------------------ the net, from behind
    NCAM = ((4.44, 11.80, .24), (3.56, 9.0, .70), 39)                               # = CAM in net.py

    def net(s, t, f, w=W, h=H, flash=0.0, ex=1.0):
        k = w / W
        cam = Cam(*s.NCAM)
        a, E, E2 = s.world(cam, t, w, h, ex=ex, bokeh=13, crowd=.52, pitch=.9, haze=.4, near=6, on=.62)
        for kd, wh, x, y in sorted(P.men(s.st.plies[74]["fen"], ("d8",)), key=lambda m: m[3]):
            a = s.man(a, cam, kd, wh, x, y, 0, blur=(3.0 if y > 7 else 6) * k, light=.9)
        a = s.air(a, cam, t, .50, back=(620, 900, 520, 1.2))
        a = s.light(a, E, E2, g=62, star=.9, haze=1.2, big=1.0)
        if not hasattr(s, "shots"):
            s.shots = sorted(int(p.stem[-3:]) for p in ART.glob("netshot_*.npz"))
        f0 = min(s.shots, key=lambda q: abs(q - f))
        z = s.npz(f"netshot_{f0:03d}")
        rs = lambda n: cv2.resize(z[n], (w, h), interpolation=cv2.INTER_AREA if z[n].shape[1] > w else cv2.INTER_CUBIC) if z[n].shape[1] != w else z[n]
        al = np.clip(np.maximum(rs("a_ball"), rs("a_flood")), 0, 1)[..., None]
        bx, by = z["ball_px"] * np.array([w / z["ball"].shape[1], h / z["ball"].shape[0]])
        pic, zz = s.rook("rook", rim=1.1, body=.95)     # he stands behind the net
        q, d = cam.px([[3.5, 7.45, 0]])
        z0, z1 = zz["foot_px"], zz["head_px"]
        kk = cam.f / d[0] * 1.12 / (z0[1] - z1[1]) * k
        gl = np.zeros((h // 8, w // 8, 3), np.float32)   # blue light around him
        gl = s.paste(gl, np.dstack([pic[..., 3:] * 255] * 3 + [pic[..., 3:]]).astype(np.float32), q[0][0] * k / 8, q[0][1] * k / 8, kk / 8, z0[0], z0[1])
        g1 = cv2.resize(cv2.GaussianBlur(gl, (0, 0), 3.5 * k) + .8 * cv2.GaussianBlur(gl, (0, 0), 11 * k), (w, h), interpolation=cv2.INTER_LINEAR) / 255
        a = K.screen(a * (1 - .45 * np.clip(g1, 0, 1)), g1 * np.array([20, 92, 255], np.float32) * .95)
        a = s.paste(a, pic, q[0][0] * k, q[0][1] * k, kk, z0[0], z0[1], blur=1.6 * k)
        E3 = np.zeros((h // 4, w // 4, 3), np.float32)
        K.orb(E3, bx / k, by / k, 58, 4.5 + 9 * flash, (.96, .98, 1.0))
        K.orb(E3, bx / k, by / k, 170, .55 + flash, (.42, .68, 1.2))
        G = cv2.resize(E3 + K.bloom(E3, star=1.0, haze=1.0, big=1.0), (w, h), interpolation=cv2.INTER_LINEAR) * 62
        a = K.screen(a, G)
        c = srgb(rs("ball")[..., None] * np.array([1.9, 2.5, 3.6], np.float32)) * 255 + srgb(rs("flood")[..., None] * np.array([.95, 1.1, 1.4], np.float32)) * 200 + srgb(rs("back")[..., None] * np.array([.3, .5, 1.1], np.float32)) * 90
        a = a * (1 - al) + np.clip(c, 0, 255) * al
        a = K.screen(a, G * .42)
        near = np.exp(-((np.arange(w)[None] - bx) ** 2 + (np.arange(h)[:, None] - by) ** 2) / (2 * (150 * k) ** 2)).astype(np.float32)[..., None]
        a = K.screen(a, near * al * np.array([150, 200, 255], np.float32) * .9)       # the cord burns where the light sits
        r = np.random.default_rng(5)                    # sparks
        for i in range(90):
            an, sp = r.uniform(0, 6.3), r.uniform(150, 700)
            ds = max(0.0, (f - 10) / 30)
            e = 1 - math.exp(-ds / .35)
            px, py = bx + math.cos(an) * sp * e * k, by + math.sin(an) * sp * e * k * .9 + 60 * ds * ds * k
            L = r.uniform(4, 30) * k * (1 - .5 * e)
            cv2.line(a, (int(px), int(py)), (int(px + math.cos(an) * L), int(py + math.sin(an) * L)), (205., 228., 255.) if i % 3 else (60., 140., 255.), max(1, int(r.uniform(1, 3.6) * k)), cv2.LINE_AA)
        return a + 255 * flash * .5

    # ------------------------------------------------------------ the eye
    def iris(s, n=900, open_=1.0, seed=6):
        """grey iris 0..1 in a unit disc: fibres, collar, dark rim; second map: pupil mask"""
        Y, X = np.mgrid[0:n, 0:n].astype(np.float32)
        X, Y = (X + .5) / n * 2 - 1, (Y + .5) / n * 2 - 1
        r, th = np.hypot(X, Y), np.arctan2(Y, X)
        rp = .34 * open_
        q = np.clip((r - rp) / (1 - rp), 0, 1)
        tex = lambda cr, ca, sd: cv2.remap(vn(300, 2048 + 64, (cr, ca), sd), ((th / (2 * math.pi) + .5) * 2048).astype(np.float32), (q * 290).astype(np.float32), cv2.INTER_LINEAR)
        f = .5 * tex(150, 9, seed) + .32 * tex(90, 4.5, seed + 1) + .22 * tex(34, 15, seed + 2)
        z = .30 + .05 * tex(400, 26, seed + 3)
        col = np.exp(-((q - z) / .055) ** 2)
        v = .42 + .55 * f + .35 * col + .20 * np.exp(-((q - .62) / .2) ** 2)
        v = v * (1 - .92 * smooth((r - .86) / .13)) * (1 - .55 * np.exp(-q / .05))
        v = np.where(r < rp, 0, v)
        pup = np.clip((rp - r) * n / 2 + .5, 0, 1)
        return np.clip(v, 0, 1.4).astype(np.float32), pup.astype(np.float32), np.clip((1 - r) * n / 2, 0, 1).astype(np.float32)

    def pupil(s, k=1.0):
        z = s.npz("eye")
        r = z["ring"] * np.array([W * k / z["side"].shape[1], H * k / z["side"].shape[0]])
        return float(r[:, 0].mean()), float(r[:, 1].mean())

    def eye(s, t, d, w=W, h=H, beams=None):
        """d: seconds since the iris began to burn.  beams: what he sees, drawn in his pupil"""
        z = s.npz("eye")
        k = w / W
        rs = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA) if a.shape[1] != w else a
        L = rs(z["side"]) * .62 + rs(z["rim"]) * 1.7 + rs(z["top"]) * .22 + rs(z["fill"]) * .22
        al = np.clip(rs(z["alpha"]), 0, 1)
        ball = np.clip(rs(z["ball"]), 0, 1)
        n, lab, st_, _ = cv2.connectedComponentsWithStats((ball > .4).astype(np.uint8))
        big = 1 + int(np.argmax(st_[1:, cv2.CC_STAT_AREA]))
        ball = ball * (cv2.dilate((lab == big).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        v = srgb(L) * al
        v = np.clip((v - .07) * 1.22, 0, 1) ** 1.12
        v = K.tone(np.clip(cv2.GaussianBlur(v, (0, 0), 1.6 * k), 0, 1), 8.5 * k, 30)                 # printed: clean lights, dots in the shadows
        a = (v * 255)[..., None] * np.array([.97, .985, 1.0], np.float32)
        bg = K.rush(h, w, 760 * k, 930 * k, 320 * k, 260, 5, (2 * k, 13 * k), aspect=1.3)
        a = a * al[..., None] + (bg * 215)[..., None] * (1 - al[..., None])
        ring = z["ring"] * np.array([w / z["side"].shape[1], h / z["side"].shape[0]])
        c, v0, v1 = ring.mean(0), ring[0] - ring.mean(0), ring[12] - ring.mean(0)
        v0, v1 = v0 * np.sign(v0[0]), v1 * np.sign(v1[1])                 # upright
        on = float(smooth(np.float32(clamp((d + .02) / .12))))
        op = 1.0 - .30 * on * (1 - .25 * math.exp(-max(0, d) / .2))
        N = 900
        ir, pup, dsk = s.iris(N, op)
        M = np.float32([[v0[0] * 2 / N, v1[0] * 2 / N, c[0] - v0[0] - v1[0]], [v0[1] * 2 / N, v1[1] * 2 / N, c[1] - v0[1] - v1[1]]])
        wp = lambda q: cv2.warpAffine(q, M, (w, h), flags=cv2.INTER_AREA)
        ir_, pu_, ds_ = wp(ir), wp(pup), wp(dsk)
        up = cv2.GaussianBlur(np.roll(1 - ball, int(34 * k), 0), (0, 0), 20 * k)            # shadow of the upper lid
        shd = np.clip(1.12 - 1.35 * up, .05, 1) * np.clip(cv2.distanceTransform((ball > .5).astype(np.uint8), cv2.DIST_L2, 5) / (16 * k), .25, 1)
        white = np.array([150, 160, 176], np.float32) * (shd * (.55 + .45 * smooth(cv2.GaussianBlur(ball, (0, 0), 30 * k))))[..., None] * .62
        grey = (ir_ * 118)[..., None] * np.array([.92, .97, 1.05], np.float32)
        hot = np.clip(ir_[..., None] * np.array([20, 92, 330], np.float32) + np.clip(ir_ - .55, 0, 1)[..., None] * np.array([230, 260, 120], np.float32), 0, 255) * (1.15 + .5 * math.exp(-max(0, d) / .12))
        iris = (grey * (1 - on) + hot * on)
        e = white * (1 - ds_[..., None]) + iris * ds_[..., None] * (shd * (1 - on) + (shd * .45 + .55) * on)[..., None]
        if beams is not None and on > 0:                # what he sees: the pitch itself, bent on the wet ball of his eye
            n = beams.shape[0]
            Yq, Xq = np.mgrid[0:N, 0:N].astype(np.float32)
            Xq, Yq = (Xq + .5) / N * 2 - 1, (Yq + .5) / N * 2 - 1
            r = np.hypot(Xq, Yq)
            f = (1 + .30 * (r / .62) ** 2) / .62 * .80
            im = cv2.remap(beams, ((Xq * f + 1) * n / 2).astype(np.float32), ((Yq * f + 1) * n / 2).astype(np.float32), cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)
            m = np.clip((.60 - r) / .05, 0, 1)
            im, m = wp(im), wp(m.astype(np.float32)) * on
            e = e * (1 - .80 * m[..., None]) + im * m[..., None]
        e = K.screen(e, srgb(rs(z["bank"]) * .85)[..., None] * 255)
        a = a * (1 - ball[..., None]) + e * ball[..., None]
        gl = cv2.resize(ir_ * ball * on, (w // 8, h // 8), interpolation=cv2.INTER_AREA)            # the blue light falls on the lids
        sp = cv2.resize(cv2.GaussianBlur(gl, (0, 0), 5 * k) * 1.0 + cv2.GaussianBlur(gl, (0, 0), 15 * k) * 1.1, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
        a = a * (1 - np.clip(sp * .55, 0, .6) * (1 - ball[..., None])) + sp * np.array([26, 104, 330], np.float32) * (1.0 - .45 * ball[..., None])
        return a


def masks(what):
    """silhouettes for the fire, at a quarter of the picture"""
    w, h = 270, 480
    if what == "piece":
        from photo_set import cutout
        from scene import CMP, PSC
        out = {}
        for kind in ("queen", "rook", "knight"):
            im, m = cutout(kind, "white", light="studio", size=520, yaw=18 if kind == "knight" else 0, spp=96, contrast=.65, meta=True, gain=1.62, **CMP)
            k = 90 * PSC / m["unit"]                    # 90 cells = one square; the foot stands at (108, 186) of 216 x 216
            M = np.float32([[k, 0, 108 - k * m["base"][0]], [0, k, 186 - k * m["base"][1]]])
            out[kind] = cv2.warpAffine(im[..., 3].astype(np.float32) / 255, M, (216, 216), flags=cv2.INTER_AREA)
        return out
    L = Low.__new__(Low)
    L.art = {}
    k = w / W

    def sil(name, x, y, kk, rot):
        z = L.npz(name)
        A = np.zeros((h, w, 3), np.float32)
        al = z["alpha"]
        A = L.paste(A, np.dstack([al * 255] * 3 + [al]).astype(np.float32), x, y, float(kk), z["foot_px"][0], z["foot_px"][1], rot)
        return np.clip(A[..., 0] / 255, 0, 1)
    if what == "portrait":
        z = L.npz("rook")
        cam = Cam(*Low.PCAM)
        q, d = cam.px([[3.5, .5, 0]])
        return sil("rook", q[0][0] * k, q[0][1] * k, cam.f / d[0] * 1.12 / (z["foot_px"][1] - z["head_px"][1]) * k, 0.0)

    def at(i):
        """silhouette and wind for frame i of the shot"""
        p = L.pose(min(1.0, i / 30 / (2 * P.BEAT)))
        cam, r0, roll = L.shotcam(p)
        nm, rest = L.lean(p)
        q, d = cam.px([r0])
        x, y = q[0] * k
        v = cam.px([[3.90, 9.0, .75]])[0][0] * k
        b = np.array([x - v[0], y - v[1]])
        b /= np.linalg.norm(b)
        f = (float(b[0]) * .85 * p["v"], float(b[1]) * .85 * p["v"] - .28 * (1 - p["v"]) - .05)
        return sil(nm, x, y, cam.f / float(L.npz(nm)["ppu"]) * k, roll + rest), f
    return at
