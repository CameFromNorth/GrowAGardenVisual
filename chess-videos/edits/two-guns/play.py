"""Pictures of match.py: the players in ink, the pitch of our stadium, the light, fire, torn grass, smears, rain.
python play.py [-c = stand-ins, -q = players without new cloth] <out.png> <columns> <width> <beats ...>"""
import math
import sys

import cv2
import numpy as np

import look as K
import match as A
import plan as PL
import stadium as S
from stadium import H, W, Cam

sm, V, J = A.sm, A.V, A.J
BLUE_, WHITE_ = np.array([46, 136, 255], np.float32), np.array([240, 247, 255], np.float32)

# how a scene looks: crowd ex, blur of the far away bk, speed lines rush and the point they run to, printed in black and white, slow = blue and wet
LOOK = dict(hook=dict(bk=5, ex=.12, air=1.0), away=dict(bk=5, ex=.12, air=1.0), wall=dict(bk=8, air=.6), aim=dict(bk=9, air=.4), queen=dict(bk=13, air=.4), open=dict(bk=3, air=.5), eyes=dict(bk=14, ink=1, rush=1.0, at="face"), eight=dict(bk=8, ink=1),
            go=dict(bk=5, ink=1, rush=1.0), hop=dict(bk=7, rush=.9), chase=dict(bk=5, rush=1.0, at="goal"), duel=dict(bk=8, rush=.9), cut1=dict(bk=3, rush=.4), under=dict(bk=9, rush=.8), feet=dict(bk=10, rush=.7), tunnel=dict(bk=6, rush=.5), cut2=dict(bk=9, rush=.8),
            step=dict(bk=7, rush=.35), cut3=dict(bk=6, rush=1.0, at="goal"), spin=dict(bk=8, rush=.8), cut4=dict(bk=11, rush=1.0), lob=dict(bk=8, rush=.4), cut5=dict(bk=8, rush=1.0), left=dict(bk=6, air=.5), grab=dict(bk=8, rush=.6), held=dict(bk=11, air=.5), up=dict(bk=6, rush=.8),
            drum=dict(bk=1), strike1=dict(), strike2=dict(), lock=dict(), dive=dict(bk=5, rush=.6), turn=dict(bk=13, slow=1), slow=dict(bk=12, slow=1), past=dict(bk=8, rush=.8), inside=dict(bk=8, ex=.35), ropes=dict(bk=15, ex=1.2),
            land=dict(bk=10, ex=1.0, air=.8), smoke=dict(bk=9, ex=.7, air=1.0), above=dict(bk=3, ex=.5))


def look(shot):
    d = dict(bk=6, ex=.22, rush=0.0, at="hero", ink=0, slow=0, air=.25)
    if shot.startswith("king"):
        d |= dict(bk=6, ink=1)
    return d | LOOK.get(shot, {})


def bank(c, i0, nx=6, nz=4, s_=.44):
    """one more bank of floodlights, turned towards the pitch"""
    d = np.array([4 - c[0], 4 - c[1]])
    d /= np.linalg.norm(d)
    r = np.array([-d[1], d[0], 0])
    p = [np.array(c) + r * (i - (nx - 1) / 2) * s_ + np.array([0, 0, (j - (nz - 1) / 2) * s_]) for i in range(nx) for j in range(nz)]
    return np.array(p), np.full(len(p), i0)


class Moved:
    """a baked player a little further on his way"""

    def __init__(s, b, d):
        s.b, s.d, s.player = b, d, b.player

    def __getattr__(s, n):
        return getattr(s.b, n)

    def at(s, i, near=None):
        return {k: v + s.d for k, v in s.b.at(i, near).items()}


class Play:
    def __init__(s, st, real=True):
        import figure as F
        s.F, s.st, s.low, s.real, s.quick = F, st, st.low, real, False
        L, b = st.lamps
        ex = [bank((-6.6, 19.0, 11.4), 6), bank((14.6, 19.0, 11.4), 7), bank((-13.5, 6.5, 12.0), 8), bank((21.5, 6.5, 12.0), 9), bank((-6.6, -11.0, 11.4), 10), bank((14.6, -11.0, 11.4), 11)]
        s.lamps = np.vstack([L] + [e[0] for e in ex]), np.concatenate([b] + [e[1] for e in ex])
        s.fig = {n: F.Figure(k, w) for n, (k, w) in A.KIND.items()}
        s.fires, s.turf = {}, {}

    # ------------------------------------------------------------ time and camera
    @staticmethod
    def times(i):
        """beat, scene, beat of the drawing (figures on twos, the camera on ones; hits and the slow turn on ones)"""
        b = A.beat(i)
        shot = A.shot_at(b)
        lo, hi = A.span(shot)
        one = shot in ("turn", "slow", "lock", "strike1", "strike2", "land") or min(abs(b - q) for q in (112.0, 116.0)) < .06 or shot in ("hook", "away", "smoke")
        c = lambda x: min(max(x, lo + 1e-4), hi - 1e-4)
        return c(b), shot, c(b if one else A.beat(i // 2 * 2))

    def camera(s, b, shot):
        e, t, f, r = A.cams(b, shot)
        return Cam(e / A.S, t / A.S, f, roll=r)

    def matrix(s, b, shot):
        lo, hi = A.span(shot)
        cam = s.camera(min(max(b, lo + 1e-4), hi - 1e-4), shot)
        R3 = np.stack([cam.f * cam.rt + cam.cx * cam.fw, -cam.f * cam.up + cam.cy * cam.fw, cam.fw])
        return np.c_[R3, -R3 @ (cam.eye * A.S)]

    def cast(s, b, bf, shot):
        """stand-ins: poses are held (bf), the way goes on (b)"""
        out = []
        for n, f in A.CASTS[shot].items():
            R, r = f(bf)
            out.append((s.fig[n], R, r + (f(b)[1] - r) * [1, 1, 0] if bf != b else r))
        return out

    def drawn(s, i, b, bf, shot, cam, w, h):
        """the players in ink: (light 0..255 premultiplied, cover, distance in metres, glow of the eyes)"""
        import squad
        import toon
        men = []
        for n, f in A.CASTS[shot].items():
            d = (f(b)[1] - f(bf)[1]) * [1, 1, 0] if bf != b else 0
            if s.quick:
                R, r = f(bf)
                men.append((squad.still(n), (R, r + d, A.hands(n, shot))))
                continue
            k, f0 = squad.baked(n, shot, make=False)
            j = i - (PL.NF if shot == "away" else 0) - f0
            if bf != b:
                men.append((Moved(k, d), min(max(i // 2 * 2 - f0, 0), k.n - 1)))
            else:
                men.append((k, min(max(j, 0), k.n - 1)))
        nm = len(men)
        if shot == "drum":
            men.append((s.arm("w"), A.drum(b)))
        men += [(s.pawn(w_), m) for w_, m in A.bullets(b, shot)]
        if not men:
            return np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32), np.full((h, w), 1e3, np.float32), None
        key = -.55 * cam.fw - .42 * cam.rt + .72 * V(0, 0, 1)
        rim = .70 * cam.fw + .50 * cam.rt + .40 * V(0, 0, 1)
        fast = look(shot)["rush"] > 0 and not s.quick
        L = toon.render(men, s.matrix(b, shot), dict(key=tuple(key), rim=tuple(rim)), scale=h / H, eyes=[A.eyes(n, bf, shot) for n in A.CASTS[shot]] + [None] * (len(men) - nm), want_velocity=fast, prev=s.matrix(b - 1 / A.P.FPS / A.P.BEAT, shot) if fast else None)
        r = L["rim"][..., None] * .95
        c = L["color"] * (1 - r) + np.asarray(L["rim_color"], np.float32) * r
        al = L["alpha"][..., None]
        e = L["eyes"]
        on = (e.max(2, keepdims=True) > 0).astype(np.float32)
        c = c * (1 - np.clip(e.max(2, keepdims=True) * 1.2, 0, 1) * on) + e * on
        k_ = L["ink"][..., 3:]
        c = c * (1 - k_) + L["ink"][..., :3]
        al = 1 - (1 - al) * (1 - k_)
        if fast and "velocity" in L:
            c, al = s.smear(c, al, L["velocity"], w)
        g = cv2.GaussianBlur(e, (0, 0), 7 * w / W) * 1.6 + cv2.GaussianBlur(e, (0, 0), 24 * w / W) * 2.2
        if shot == "eyes":                              # they blaze up on the beat: light runs out of them to both sides and up
            v = sum(math.exp(-(b - q) * A.P.BEAT / .16) for q in (104.0, 105.0) if b >= q)
            q = cv2.resize(e, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
            for sx, sy, x in ((90, 1.2, 1.5), (3, 60, .8)):
                g = g + cv2.resize(cv2.GaussianBlur(q, (0, 0), sigmaX=sx * w / W / 1.0, sigmaY=max(.6, sy * w / W)), (w, h), interpolation=cv2.INTER_LINEAR) * x * (1.2 + 3.0 * v)
        return c * 255, al[..., 0], np.where(np.isfinite(L["depth"]), L["depth"], 1e3).astype(np.float32), g * np.array([.70, .9, 1.15], np.float32) * 255

    @staticmethod
    def smear(c, al, vel, w):
        """what moves fast is drawn out against its way, with a dry brush"""
        k = w / W
        v = np.linalg.norm(vel, axis=-1)
        fast = ((v > 34 * k) & (al[..., 0] > .5)).astype(np.uint8)
        if fast.mean() < .0008:
            return c, al
        h, w_ = v.shape
        q = 4
        z = (w_ // q, h // q)
        n = cv2.resize(fast.astype(np.float32), z, interpolation=cv2.INTER_AREA)
        vs = cv2.resize(vel * fast[..., None], z, interpolation=cv2.INTER_AREA)
        sg = 9 * k + 2
        den = cv2.GaussianBlur(n, (0, 0), sg)
        F_ = cv2.resize(cv2.GaussianBlur(vs, (0, 0), sg) / np.maximum(den, 1e-3)[..., None], (w_, h), interpolation=cv2.INTER_LINEAR)
        reach = cv2.resize(np.clip(den / .06, 0, 1), (w_, h), interpolation=cv2.INTER_LINEAR)[..., None]
        m = np.linalg.norm(F_, axis=-1)
        F_ = F_ * np.minimum(1, 150 * k / np.maximum(m, 1e-3))[..., None]
        Y, X = np.mgrid[0:h, 0:w_].astype(np.float32)
        u = F_ / np.maximum(np.linalg.norm(F_, axis=-1, keepdims=True), 1e-3)
        across = (-X * u[..., 1] + Y * u[..., 0]) / k
        br = .5 + .5 * np.sin(across * .55 + 2.3 * np.sin(across * .13)) * np.sin(across * .21 + 1.0)
        near = cv2.resize(cv2.dilate(cv2.resize(fast, z, interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8)), (w_, h), interpolation=cv2.INTER_NEAREST)[..., None].astype(np.float32)
        pre = np.dstack([c, al]) * near
        oc, oa = np.zeros_like(c), np.zeros_like(al)
        N = 9
        for j in range(1, N + 1):
            f = j / N
            t = cv2.remap(pre, X + F_[..., 0] * f * .95, Y + F_[..., 1] * f * .95, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            g = np.clip((br - f * .85) * 3.0, 0, 1)[..., None] * (1 - .55 * f)
            a = t[..., 3:] * g
            oc, oa = np.where(a > oa, t[..., :3] * g, oc), np.maximum(oa, a)
        oa, oc = oa * reach, oc * reach
        return c + oc * (1 - al), al + oa * (1 - al)

    # ------------------------------------------------------------ the world
    def shadows(s, a, figs, cam, w, h, light, dark=.62):
        """every figure thrown on the grass"""
        k = w / W
        M_ = np.zeros((h, w), np.uint8)
        L = np.asarray(light, float)
        for g, R, r in figs:
            X, _, _ = g.pose(R, r)
            q = X - L[None] * (np.maximum(X[:, 2], 0) / L[2])[:, None]
            q[:, 2] = 0
            p, d = s.F.project(cam, q / A.S, k)
            for t in g.f[d[g.f].min(1) > .05]:
                cv2.fillConvexPoly(M_, np.round(p[t]).astype(np.int32), 255)
        m = cv2.GaussianBlur(M_, (0, 0), 1.6 * k + .4).astype(np.float32)[..., None] / 255
        return a * (1 - dark * m)

    def netting(s, b):
        if not hasattr(s, "netP"):
            q = np.load(A.M.ROOT / "build/edits/stoppage-time/art3d/net3.npz")["P"].astype(float)
            f = A.GW / 6.0
            s.netP = np.stack([A.GX + (q[..., 0] - 4) * f, A.GY + (q[..., 1] - 8) * f, q[..., 2] * A.GH / 2.05], -1) / A.S
        i = 0 if b < PL.NET else 10 + (b - PL.NET if b < 144.45 else (b - 144.45) * .5) * A.P.BEAT * 60 * .5
        i0 = min(int(i), len(s.netP) - 2)
        return s.netP[i0] + (s.netP[i0 + 1] - s.netP[i0]) * (min(1, i - i0) if i else 0)

    def goal(s, a, cam, w, h, b, net=True):
        """posts and net in real size; after the hit the net of the simulation"""
        if net:
            N = s.netting(b)
            M1 = S.lines((h, w), cam, [N[j] for j in range(N.shape[0])] + [N[:, j] for j in range(N.shape[1])], .012, 235).astype(np.float32)[..., None] / 255
            a = a * (1 - .8 * M1) + np.array([205, 220, 246], np.float32) * .8 * M1
        x0, x1, y, zt = (A.GX - A.GW / 2) / A.S, (A.GX + A.GW / 2) / A.S, A.GY / A.S, A.GH / A.S
        fr = [np.array([[x0, y, 0], [x0, y, zt]]), np.array([[x1, y, 0], [x1, y, zt]]), np.array([[x0, y, zt], [x1, y, zt]])]
        I, G_ = (S.lines((h, w), cam, fr, q, 255).astype(np.float32)[..., None] / 255 for q in (.062 + 7 / max(300, cam.f), .062))
        a = a * (1 - I) + np.array([8, 10, 18], np.float32) * I
        return a * (1 - G_) + np.array([240, 246, 255], np.float32) * G_

    def ropes(s, a, cam, w, h, b):
        """so near that the cords are ropes: a net of its own, pressed towards us by the light, still swinging"""
        t = A.sec(b, 144.45)
        c = A.light(b, "ropes")[0]
        u, v = np.meshgrid(np.arange(-9, 10) * .125, np.arange(-9, 10) * .125, indexing="ij")
        x, z = u * math.cos(.22) - v * math.sin(.22) + .03, u * math.sin(.22) + v * math.cos(.22) + .02
        r = np.hypot(x, z)
        push = .30 * math.exp(-t / .55) * (1 + .22 * math.cos(t * 21) * math.exp(-t / .22))
        y = A.RB + .02 + push * np.exp(-(r / .26) ** 2) - .34 * r + .012 * np.sin(u * 23 + t * 17) * math.exp(-t / .3)
        pull = 1 + .16 * np.exp(-(r / .22) ** 2)        # the meshes open where the light presses
        N = np.stack([c[0] + x * pull, c[1] + y, c[2] + z * pull], -1) / A.S
        k = w / W
        q = [cam.px(e) for e in N]
        P_, D = np.stack([e[0] for e in q]) * k, np.stack([e[1] for e in q])
        I = np.ascontiguousarray(a.astype(np.float32))
        T = lambda p: (int(round(p[0] * 8)), int(round(p[1] * 8)))
        cords = [(P_[u], D[u]) for u in range(N.shape[0])] + [(P_[:, v], D[:, v]) for v in range(N.shape[1])]
        for p, d in sorted(cords, key=lambda x: -np.median(x[1])):
            on = [m for m in range(len(p) - 1) if min(d[m], d[m + 1]) > .03 and max(p[m, 0], p[m + 1, 0]) > -120 and min(p[m, 0], p[m + 1, 0]) < w + 120 and max(p[m, 1], p[m + 1, 1]) > -120 and min(p[m, 1], p[m + 1, 1]) < h + 120]
            for pas in range(4):                        # ink, rope, light side, twist: the whole cord each time
                for m in on:
                    dd, e0, e1 = .5 * (d[m] + d[m + 1]), p[m], p[m + 1]
                    r, L = .0062 * cam.f / dd * k, np.linalg.norm(e1 - e0)
                    if L < 1:
                        continue
                    u = (e1 - e0) / L
                    n = np.array([-u[1], u[0]])
                    n = n if n[1] < 0 else -n
                    f = float(np.clip(1.30 - dd * .55, .42, 1))
                    if pas == 0:
                        cv2.line(I, T(e0), T(e1), (8, 11, 22), max(1, int(round(2 * r + 8 * k))), cv2.LINE_AA, 3)
                    elif pas == 1:
                        cv2.line(I, T(e0), T(e1), (96 * f, 126 * f, 192 * f), max(1, int(round(2 * r))), cv2.LINE_AA, 3)
                    elif pas == 2:
                        cv2.line(I, T(e0 + n * r * .28), T(e1 + n * r * .28), (232 * f, 241 * f, 255 * f), max(1, int(round(1.2 * r))), cv2.LINE_AA, 3)
                    elif r > 5 * k:
                        for x in np.arange(0, L, max(1.5 * r, 6 * k)):
                            c = e0 + u * x
                            cv2.line(I, T(c - n * r * .82 - u * r * .45), T(c + n * r * .82 + u * r * .45), (34, 50, 96), max(1, int(round(1.4 * k + .08 * r))), cv2.LINE_AA, 3)
        return I

    # ------------------------------------------------------------ what flies
    def fire(s, i, shot):
        key = "hook" if shot == "away" else shot
        if key not in s.fires:
            p = PL.BUILD / "fire" / f"{key}.npz"
            s.fires[key] = (np.load(p)["a"], int(np.load(p)["f0"])) if p.exists() else None
        q = s.fires[key]
        return None if q is None else q[0][min(max(i - q[1] - (PL.NF if shot == "away" else 0), 0), len(q[0]) - 1)]

    def bits(s, a, cam, b, shot, dep, w, h, slow):
        """torn grass: bits that fly in the world, from every foot that stamps or slides"""
        if shot not in s.turf:
            r = np.random.default_rng(len(shot) * 7 + ord(shot[0]))
            lo, hi = A.span(shot)
            out = []
            quiet = shot in ("hook", "wall", "eight", "left", "smoke", "above", "away", "held", "inside", "open", "eyes", "queen", "aim", "dive", "gun1", "turn")
            for n, f in A.CASTS[shot].items():
                if quiet or n in ("king", "wking", "queen", "bishop"):
                    continue
                for t in np.arange(lo - .5, hi, .02):
                    u = max(t, lo)
                    q, _ = A.M.fk(*f(u), A.KIND[n][0])
                    v = (f(u + .01)[1] - f(u)[1]) / (.01 * A.P.BEAT)
                    for sd in ("Left", "Right"):
                        p = q[J[sd + "ToeBase"]] + v * (t - u) * A.P.BEAT
                        if p[2] < .10 and r.random() < (.75 if n == "hero" else .5):
                            for _ in range(5 if np.linalg.norm(v[:2]) > 3 else 1):
                                vel = -v * r.uniform(-.1, .30) + r.normal(0, .8, 3) + V(0, 0, r.uniform(.8, 3.6))
                                out.append((t, p[0] + r.normal(0, .08), p[1] + r.normal(0, .08), *vel, r.uniform(.004, .013), r.random()))
            s.turf[shot] = np.array(out) if out else np.zeros((0, 8))
        B = s.turf[shot]
        B = B[(B[:, 0] <= b) & (B[:, 0] > b - 1.2)]
        if not len(B):
            return a
        k = w / W
        t = (b - B[:, 0]) * A.P.BEAT / slow
        at = lambda t: np.stack([B[:, 1] + B[:, 3] * t, B[:, 2] + B[:, 4] * t, .03 + B[:, 5] * t - 4.9 * t * t], 1)
        P0 = at(t)
        q0, d0 = cam.px(P0 / A.S)
        q1, _ = cam.px(at(np.maximum(0, t - .010)) / A.S)
        a = np.ascontiguousarray(a)
        for j in np.where((P0[:, 2] > 0) & (d0 > .08) & (q0[:, 0] > -40) & (q0[:, 0] < W + 40) & (q0[:, 1] > -40) & (q0[:, 1] < H + 40))[0]:
            x, y = int(np.clip(q0[j, 0] * k, 0, w - 1)), int(np.clip(q0[j, 1] * k, 0, h - 1))
            if dep[y, x] < d0[j] * A.S - .15:
                continue
            wd = B[j, 6] / A.S * cam.f / d0[j] * k
            an = j * 2.3 + b * 14
            e = q0[j] + (q0[j] - q1[j]) * .5 + V(math.cos(an), math.sin(an)) * min(30, wd * 1.6 / k)
            c = (44, 92, 176) if B[j, 7] < .5 else (120, 164, 232) if B[j, 7] < .85 else (16, 36, 84)
            cv2.line(a, (int(q1[j, 0] * k), int(q1[j, 1] * k)), (int(e[0] * k), int(e[1] * k)), c, max(1, int(min(10 * k, wd))), cv2.LINE_AA)
        return a

    def rain(s, a, cam, b, w, h, al):
        """rain that has stopped in the air"""
        k = w / W
        if not hasattr(s, "dr"):
            r = np.random.default_rng(4)
            s.dr = np.c_[r.uniform([5, 9, .3], [14, 20, 5.5], (900, 3)), r.uniform(.5, 1.3, 900), r.random(900)]
        p = s.dr[:, :3].copy()
        p[:, 2] = (p[:, 2] - .35 * (b - 141.0)) % 5.4
        q, d = cam.px(p / A.S)
        d = d * A.S
        ok = (d > .5) & (q[:, 0] > -40) & (q[:, 0] < W + 40) & (q[:, 1] > -40) & (q[:, 1] < H + 40)
        coc = np.abs(1 / np.maximum(d, .2) - 1 / 3.4) * 34
        r = np.sqrt((.011 * s.dr[:, 3] / A.S * cam.f / np.maximum(d / A.S, .1)) ** 2 + coc ** 2)
        val = 1.6 * s.dr[:, 3] / (1 + (coc / 5) ** 1.5)
        col = np.where(s.dr[:, 4:5] < .5, np.array([[.30, .62, 1.25]]), np.array([[.86, .95, 1.1]]))
        E = np.zeros((h // 4, w // 4, 3), np.float32)
        S.discs(E, q[ok, 0] * k / 4, q[ok, 1] * k / 4, np.maximum(.45, r[ok] * k / 4), val[ok], col[ok], .3)
        E *= 1 - .8 * cv2.resize(al, (w // 4, h // 4), interpolation=cv2.INTER_AREA)[..., None]
        return K.screen(a, cv2.resize(E + K.bloom(E, big=.4, haze=.1), (w, h), interpolation=cv2.INTER_LINEAR) * 120)

    def eyetrail(s, a, cam, b, shot, w, h, al):
        """his eyes draw two lines of light behind them"""
        f = A.CASTS[shot]["hero"]
        F = A.M.fk(*f(b))[1]
        if (F[J["Head"]] @ V(0, 1, 0)) @ cam.fw > -.12:
            return a
        k = w / W
        L = []
        for t in np.linspace(b, max(A.span(shot)[0] + 1e-3, b - .24), 14):
            q, F = A.M.fk(*f(t))
            L.append([q[J["Head"]] + F[J["Head"]] @ V(sx, .135, .145) for sx in (-.052, .052)])
        M_ = np.zeros((h // 2, w // 2), np.uint8)
        for e in range(2):
            p, d = cam.px(np.array([x[e] for x in L]) / A.S)
            for j in range(len(p) - 1):
                if min(d[j], d[j + 1]) > .05 and np.linalg.norm(p[j] - p[j + 1]) > .5:
                    g = 1 - j / len(p)
                    cv2.line(M_, tuple(int(x * k * 8) for x in p[j]), tuple(int(x * k * 8) for x in p[j + 1]), int(255 * g), max(1, int(9 * g * k)), cv2.LINE_AA, 4)
        m = cv2.resize(M_, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        return K.screen(a, ((cv2.GaussianBlur(m, (0, 0), 7 * k) * 1.6)[..., None] * BLUE_ + (m * .9)[..., None] * WHITE_) * (1 - al[..., None]))

    TAIL = dict(cut1=.55, chase=.4, cut4=.35, spin=.35, under=.35, tunnel=.16, past=.2, lob=.5, inside=.12, slow=.10, dive=.12, up=.25, held=.2, smoke=0, hook=0, away=0, turn=0, ropes=0, land=0)

    def tail(s, a, cam, b, shot, w, h):
        """the way of the light: a ribbon that runs behind it"""
        D = s.TAIL.get(shot, .26)
        if not D:
            return a
        p, d = cam.px(np.array([A.light(t, shot)[0] for t in np.linspace(b, max(A.span(shot)[0] + 1e-3, b - D), 26)]) / A.S)
        k = w / W
        if d.min() < .05 or np.linalg.norm(p[0] - p[-1]) < 12:
            return a
        r = A.RB / A.S * cam.f / d
        M_ = np.zeros((h // 2, w // 2), np.uint8)
        for j in range(len(p) - 1, 0, -1):
            f = 1 - j / len(p)
            cv2.line(M_, tuple(int(x * k * 8) for x in p[j]), tuple(int(x * k * 8) for x in p[j - 1]), int(230 * f ** 1.2), max(1, int(min(130, 1.15 * r[j]) * f ** .8 * k)), cv2.LINE_AA, 4)
        m = cv2.resize(M_, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        g = cv2.resize(cv2.GaussianBlur(cv2.resize(m, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (0, 0), 9 * k), (w, h), interpolation=cv2.INTER_LINEAR)
        a = K.screen(a, (g * 1.3)[..., None] * BLUE_)
        return a * (1 - .55 * m[..., None]) + (BLUE_ * .55 + WHITE_ * .45) * (.55 * m[..., None])

    def orb(s, a, cam, b, shot, w, h, dep, al):
        """far away a point of light; from about 90 points on the ball itself, checks in ink, with the light around it"""
        p, rb = A.light(b, shot)
        q, d = cam.px([p / A.S])
        if d[0] < .05:
            return a
        k = w / W
        x, y = q[0]
        r = rb / A.S * cam.f / d[0]
        if p[2] < .6 and shot not in ("hook", "away"):  # it lights the grass
            E = np.zeros((h // 4, w // 4, 3), np.float32)
            K.orb(E, x, y + r * .6, min(r, 60) * 7, .10, (.30, .55, 1.2))
            a = K.screen(a, cv2.resize(E, (w, h), interpolation=cv2.INTER_LINEAR) * 60)
        if r > 40 and -r < x < W + r and -r < y < H + r:
            hide = ((dep < d[0] * A.S - .10) & (al > .4)).astype(np.float32)
            t = A.P.T(b)
            return s.chessball(a, x, y, min(r, 210), t * (1.3 if look(shot)["slow"] else 7.5), w, h, hide)
        yi, xi = int(np.clip(y * k, 0, h - 1)), int(np.clip(x * k, 0, w - 1))
        hid = 1.0 if 0 <= x < W and 0 <= y < H and dep[yi, xi] < d[0] * A.S - .16 and al[yi, xi] > .5 else 0.0
        Lb = np.zeros((h // 4, w // 4, 3), np.float32)
        K.orb(Lb, x, y, r, 4.6 * (1 - .9 * hid), (1, 1, 1))
        K.orb(Lb, x, y, r * 2.6, .7 * (1 - .6 * hid), (.42, .68, 1.2))
        return K.screen(a, cv2.resize(Lb + K.bloom(Lb, star=.9, haze=.9), (w, h), interpolation=cv2.INTER_LINEAR) * 60)

    # ------------------------------------------------------------ the two guns: apparitions at his sides
    def arm(s, w):
        import props
        if not hasattr(s, "arms"):
            s.arms = {q: props.Gun(q) for q in "wb"}
        return s.arms[w]

    def pawn(s, w):
        """a whole pawn, as a bullet"""
        import props

        class Bullet(props.Prop):
            pen = .55

            def __init__(q, side):
                m = props.Solid()
                m.mat = props.PAWN
                props.pawn(m, .12, False)
                super().__init__(m, side)
        if not hasattr(s, "pawns"):
            s.pawns = {q: Bullet(q) for q in "wb"}
        return s.pawns[w]

    CELL = .042                                         # a board square on the gun, in gun lengths

    def ghost(s, cam, g, b, shot, w, h):
        """one gun, see-through, with a glowing edge; it is put together out of small board squares -> (light premultiplied, cover, glow)"""
        import toon
        which, M_, prog, cock, turn, charge, fr = g
        k = w / W
        L = toon.render([(s.arm(which), (M_, cock, turn))], s.matrix(b, shot), dict(key=tuple(-.4 * cam.fw - .5 * cam.rt + .75 * V(0, 0, 1)), rim=tuple(.7 * cam.fw + .5 * cam.rt + .4 * V(0, 0, 1))), scale=h / H, lines=1.25)
        al, dep, ik = L["alpha"], L["depth"], L["ink"]
        Y, X = np.mgrid[0:h, 0:w].astype(np.float32) / k
        d = np.where(np.isfinite(dep), dep, 0)[..., None]
        P_ = cam.eye * A.S + (cam.fw + ((X - cam.cx) / cam.f)[..., None] * cam.rt - ((Y - cam.cy) / cam.f)[..., None] * cam.up) * d
        q = (P_ - M_[:, 3]) @ np.linalg.inv(M_[:, :3]).T
        iu, iv = np.floor(q[..., 1] / s.CELL), np.floor(q[..., 2] / s.CELL)
        rnd = np.modf(np.abs(np.sin(iu * 12.9898 + iv * 78.233) * 43758.5453))[0]
        thr = np.clip(1 - q[..., 1], 0, 1) * .55 + .32 * rnd + .03                   # from the muzzle to the grip
        age = prog - thr
        vis = np.clip(age / .02, 0, 1) if prog < .999 else 1.0
        new = np.exp(-np.maximum(age, 0) / .07) * (age > 0) if prog < .999 else 0 * age
        chk = ((iu + iv) % 2)[..., None]
        m = al * vis
        dark = which == "b"
        op = .82 if dark else .52                       # ebony behind him, porcelain in front of him: his body stays readable
        c = L["color"] * (1 - L["rim"][..., None] * .9) + np.asarray(L["rim_color"], np.float32) * L["rim"][..., None] * .9
        c = c * 255 * vis[..., None] if prog < .999 else c * 255
        rgb, cov = c * op, m * op
        i4 = ik[..., 3:] * (vis[..., None] if prog < .999 else 1)
        line = np.array([232, 241, 255] if dark else [70, 130, 255], np.float32)
        rgb, cov = rgb * (1 - i4 * .95) + line * i4 * .95, 1 - (1 - cov) * (1 - i4[..., 0] * .95)
        if prog < .999:                                 # fresh squares are light: blue and white like a board
            n = (new * al)[..., None]
            sq_ = np.where(chk > .5, np.array([248, 251, 255], np.float32), np.array([30, 104, 255], np.float32))
            rgb, cov = rgb * (1 - n) + sq_ * n, 1 - (1 - cov) * (1 - n[..., 0])
        e = cv2.resize((m > .5).astype(np.uint8) * 255, (w, h))
        r = max(1, int(round(2.6 * k)))
        el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        edge = cv2.GaussianBlur(cv2.subtract(cv2.dilate(e, el), cv2.erode(e, el)), (0, 0), .7).astype(np.float32) / 255
        rgb, cov = rgb * (1 - edge[..., None]) + np.array([245, 250, 255] if dark else [96, 162, 255], np.float32) * edge[..., None], 1 - (1 - cov) * (1 - edge)
        sm_ = cv2.resize(edge, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        glow = cv2.resize(cv2.GaussianBlur(sm_, (0, 0), 2.4 * k) * 1.5 + cv2.GaussianBlur(sm_, (0, 0), 8 * k) * 2.2, (w, h), interpolation=cv2.INTER_LINEAR)[..., None] * (np.array([150, 190, 255], np.float32) if dark else BLUE_ * 1.35)
        if .02 < prog < .97:                            # squares on their way
            r_ = np.random.default_rng(5 if dark else 6)
            rgb, cov = np.ascontiguousarray(rgb.astype(np.float32)), np.ascontiguousarray(cov.astype(np.float32))
            for j in range(90):
                u, v = r_.uniform(0, 1), r_.uniform(-.16, .10)
                t_ = (1 - u) * .55 + .32 * r_.random() + .03 - prog
                o = np.array([r_.normal(0, .25), r_.uniform(-.5, .3), r_.normal(0, .8)])
                a0 = r_.uniform(0, 6.3)
                if 0 < t_ < .26:
                    p = M_[:, :3] @ (np.array([0, u, v]) + o * t_ * 2.4) + M_[:, 3]
                    z, dz = cam.px([p / A.S])
                    sz = .5 * s.CELL * np.linalg.norm(M_[:, 1]) / A.S * cam.f / dz[0] * (1.25 - t_ * 2.2) * k
                    an = a0 + t_ * 9
                    qd = np.array([[math.cos(an + f) * sz * 1.41, math.sin(an + f) * sz * 1.41] for f in (0, 1.5708, 3.1416, 4.7124)]) + z[0] * k
                    pt = [np.round(qd * 16).astype(np.int32)]
                    cv2.fillPoly(rgb, pt, (248, 251, 255) if j % 2 else (40, 116, 255), cv2.LINE_AA, 4)
                    cv2.fillPoly(cov, pt, 1.0, cv2.LINE_AA, 4)
        return rgb.astype(np.float32), np.clip(cov, 0, 1).astype(np.float32), glow

    def charge(s, a, cam, g, w, h):
        """rings of light grow in the muzzle"""
        M_, v = g[1], g[5]
        if v <= .02:
            return a
        k = w / W
        at = lambda p: M_[:, :3] @ np.asarray(p, float) + M_[:, 3]
        q, d = cam.px(np.array([at((0, 1.01, 0))]) / A.S)
        E = np.zeros((h // 4, w // 4, 3), np.float32)
        K.orb(E, q[0][0], q[0][1], 10 + 26 * v, 3.2 * v, (.9, .96, 1.0))
        K.orb(E, q[0][0], q[0][1], 70 * v + 8, .55 * v, (.35, .62, 1.3))
        a = K.screen(a, cv2.resize(E + K.bloom(E, star=.9, haze=.8), (w, h), interpolation=cv2.INTER_LINEAR) * 60)
        for r, y, z in ((.050, 1.015, 5.5), (.085, 1.05, 4.0), (.125, 1.10, 3.0)):
            u = np.clip(v * 1.6 - (r - .05) * 6, 0, 1)
            if u > 0:
                c, _ = cam.px(np.array([at((r * math.cos(e), y, r * math.sin(e))) for e in np.linspace(0, 6.2832, 41)]) / A.S)
                M1 = np.zeros((h, w), np.uint8)
                cv2.polylines(M1, [np.round(c * k * 16).astype(np.int32)], True, int(255 * u), max(1, int(z * k)), cv2.LINE_AA, 4)
                m = M1.astype(np.float32)[..., None] / 255
                a = K.screen(a * (1 - m) + WHITE_ * m, cv2.GaussianBlur(M1, (0, 0), 6 * k).astype(np.float32)[..., None] / 255 * BLUE_ * 1.4)
        return a

    def flash(s, a, cam, M_, t, seed, w, h, size=1.0):
        """the flash at a muzzle and the pressure waves along its bore; t: seconds since the shot"""
        if not 0 <= t < .30:
            return a
        k = w / W
        at = lambda v: M_[:, :3] @ np.asarray(v, float) + M_[:, 3]
        p, d = cam.px(np.array([at((0, 1.0, 0)), at((0, 1.35, 0))]) / A.S)
        (x, y), ax = p[0], p[1] - p[0]
        an = math.atan2(ax[1], ax[0])
        v = math.exp(-t / .045)
        out = np.ascontiguousarray(a.astype(np.float32))
        for r0, y0 in ((.10, 1.04), (.19, 1.20), (.29, 1.42)):
            grow = 1 + 2.2 * (1 - math.exp(-t / .07))
            q, z = cam.px(np.array([at((r0 * grow * math.cos(e), y0 + .5 * t, r0 * grow * math.sin(e))) for e in np.linspace(0, 2 * math.pi, 49)]) / A.S)
            if z.min() > .05:
                M1 = np.zeros((h, w), np.uint8)
                cv2.polylines(M1, [np.round(q * k * 16).astype(np.int32)], True, 255, max(1, int(9 * k * math.exp(-t / .12))), cv2.LINE_AA, 4)
                m = M1.astype(np.float32)[..., None] / 255 * math.exp(-t / .10)
                out = K.screen(out * (1 - m) + WHITE_ * m, cv2.GaussianBlur(M1, (0, 0), 9 * k).astype(np.float32)[..., None] / 255 * BLUE_ * math.exp(-t / .10))
        if v > .06:
            r = np.random.default_rng(seed)
            for R, col in ((300, (30, 104, 255)), (215, (150, 200, 255)), (150, (255, 255, 255))):
                e = np.linspace(0, 2 * math.pi, 27)[:-1]
                rad = size * R * v ** .5 * (1 + np.where(np.arange(26) % 2, r.uniform(.25, .95, 26), -r.uniform(.45, .62, 26)))
                f = 1 + 1.5 * np.clip(np.cos(e), 0, 1) ** 3     # longer along the bore
                pt = np.stack([x + rad * f * np.cos(e + an), y + rad * f * np.sin(e + an)], 1)
                M1 = np.zeros((h, w), np.uint8)
                cv2.fillPoly(M1, [np.round(pt * k * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
                m = M1.astype(np.float32)[..., None] / 255
                out = out * (1 - m) + np.array(col, np.float32) * m
                if R == 300:
                    out = K.screen(out, cv2.resize(cv2.GaussianBlur(cv2.resize(M1, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (0, 0), 22 * k), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255 * BLUE_ * 1.6)
        return out

    @staticmethod
    def thread(a, x0, y0, t, hi, wd, ph, w, h, see, sg=1, g=1.0):
        """a thread of smoke, drawn as a ribbon with a white edge.  x0, y0: where it is born, t: seconds, see: where it may be seen"""
        k = w / W
        u = np.linspace(0, 1, 60)
        top = min(1.0, max(0.0, t / 1.0)) ** .7
        if top <= .02:
            return a
        y = y0 - hi * u * top
        x = x0 + (10 + 84 * u ** 1.2) * np.sin(5.2 * u - 2.6 * t + ph + sg * .7) - (10) * math.sin(-2.6 * t + ph + sg * .7) + 24 * u * np.sin(13 * u - 4.4 * t + ph) + 60 * sg * u * u
        th = wd * (.22 + 1.5 * u) * (1 - u ** 5) * (.72 + .28 * np.sin(9 * u - 3 * t + ph))
        dx, dy = np.gradient(x), np.gradient(y)
        L = np.hypot(dx, dy) + 1e-6
        e0, e1 = np.stack([x - dy / L * th, y + dx / L * th], 1), np.stack([x + dy / L * th, y - dx / L * th], 1)
        F_, E_ = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
        cv2.fillPoly(F_, [np.round(np.vstack([e0, e1[::-1]]) * k * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        for e, wl in ((e0, 5.0), (e1, 3.0)):
            for m in range(len(e) - 1):
                cv2.line(E_, tuple(int(c * k * 16) for c in e[m]), tuple(int(c * k * 16) for c in e[m + 1]), int(255 * (1 - u[m]) ** .7), max(1, int(round(wl * k * (1 - .5 * u[m])))), cv2.LINE_AA, 4)
        fade = np.clip((np.arange(h, dtype=np.float32)[:, None] / k - (y0 - hi * top)) / (hi * .8), 0, 1)[..., None]
        f = F_.astype(np.float32)[..., None] / 255 * fade * .30 * g * see
        a = a * (1 - f) + np.array([150, 184, 240], np.float32) * f
        m = E_.astype(np.float32)[..., None] / 255 * g * see
        return a * (1 - m) + np.array([236, 244, 255], np.float32) * m

    # ------------------------------------------------------------ the ball: a chessboard bent round, with the light around it
    @staticmethod
    def sphere(n, spin, tilt=.42):
        """(picture n x n x 3, cover) of the ball in ink"""
        q = 2
        Y, X = (np.mgrid[0:n * q, 0:n * q].astype(np.float32) + .5) / (n * q / 2) - 1
        X, Y = X * 1.04, Y * 1.04
        d = np.hypot(X, Y)
        p = np.stack([X, -Y, np.sqrt(np.clip(1 - d * d, 0, 1))], -1)
        lit = p @ np.array([-.45, .62, .64], np.float32)
        Ry = np.array([[math.cos(spin), 0, math.sin(spin)], [0, 1, 0], [-math.sin(spin), 0, math.cos(spin)]])
        Rx = np.array([[1, 0, 0], [0, math.cos(tilt), -math.sin(tilt)], [0, math.sin(tilt), math.cos(tilt)]])
        p = p @ (Ry @ Rx)
        lon, lat = np.arctan2(p[..., 0], p[..., 2]) / (math.pi / 5), np.arcsin(np.clip(p[..., 1], -1, 1)) / (math.pi / 6)
        on = ((np.floor(lon) + np.floor(lat)) % 2 > .5)[..., None]
        c = np.where(on, np.where(lit[..., None] > -.05, np.array([248, 251, 255], np.float32), np.array([176, 202, 250], np.float32)), np.where(lit[..., None] > .78, np.array([58, 96, 200], np.float32), np.array([14, 22, 52], np.float32)))
        c = np.where((d > .93)[..., None], np.array([8, 12, 26], np.float32), c)
        al = np.clip((1 - d) * n * q / 4, 0, 1)
        f = lambda z: cv2.resize(z.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
        return f(c * al[..., None]), f(al)

    def chessball(s, a, x, y, r, spin, w, h, hide=None, glow=1.0, squash=None):
        """x, y, r in film points; hide: where something stands in front of it"""
        k = w / W
        if glow:
            E = np.zeros((h // 4, w // 4, 3), np.float32)
            K.orb(E, x, y, r * 1.25, 1.0 * glow, (.42, .68, 1.25))
            K.orb(E, x, y, r * 2.4, .26 * glow, (.30, .58, 1.3))
            g = cv2.resize(E + K.bloom(E, star=.5, haze=.9), (w, h), interpolation=cv2.INTER_LINEAR) * 60
            a = K.screen(a, g if hide is None else g * (1 - .8 * hide[..., None]))
        n = int(math.ceil(2 * r * k * 1.04)) | 1
        c, m = s.sphere(n, spin)
        M_ = np.float32([[1, 0, x * k - n / 2], [0, 1, y * k - n / 2]])
        if squash:                                      # pressed flat along a direction
            an, f = squash
            R = np.array([[math.cos(an), -math.sin(an)], [math.sin(an), math.cos(an)]]) @ np.diag([f, 1 / f ** .5]) @ np.array([[math.cos(an), math.sin(an)], [-math.sin(an), math.cos(an)]])
            M_ = np.float32(np.c_[R, np.array([x * k, y * k]) - R @ np.array([n / 2, n / 2])])
        z = cv2.warpAffine(np.dstack([c, m]), M_, (w, h), flags=cv2.INTER_LINEAR)
        if hide is not None:
            z = z * (1 - hide[..., None])
        return a * (1 - z[..., 3:]) + z[..., :3]

    # ------------------------------------------------------------ the count: behind the men, in front of the stadium
    def word(s, a, b, al, w, h):
        import skia
        for t0, t1, tx in PL.COUNT:
            if not t0 - .02 <= b < t1:
                continue
            key_ = (tx, w)
            if key_ not in s.__dict__.setdefault("words", {}):
                k = w / W
                f = skia.Font(skia.Typeface.MakeFromFile(str(A.M.Path(__file__).resolve().parent / "fonts/Saira-CondensedBlackItalic.ttf")), 100)
                size = min(100 * 890 / f.measureText(tx), 560) * k
                f.setSize(size)
                f.setEdging(skia.Font.Edging.kAntiAlias)
                sf = skia.Surface(w, h)
                c = sf.getCanvas()
                c.clear(skia.ColorTRANSPARENT)
                x = (W * k - f.measureText(tx)) / 2
                put = [(tx, x)]
                if " " in tx:                           # room for a head between the two words
                    l, r = tx.split(" ")
                    f.setSize(min(size * 1.22, 318 * k / f.measureText(r) * size))
                    put = [(l, 392 * k - f.measureText(l)), (r, 716 * k)]
                    size = f.getSize()
                y = 640 * k + size * .30
                p = skia.Paint(AntiAlias=True, Color=skia.Color(3, 8, 24, 210), Style=skia.Paint.kStrokeAndFill_Style, StrokeWidth=16 * k, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 9 * k))
                for q_, x in put:
                    c.drawString(q_, x, y, f, p)
                p = skia.Paint(AntiAlias=True, Shader=skia.GradientShader.MakeLinear([skia.Point(0, y - size * .75), skia.Point(0, y)], [skia.Color(168, 212, 255), skia.Color(62, 140, 255), skia.Color(22, 88, 250)], [0.0, .45, 1.0]))
                for q_, x in put:
                    c.drawString(q_, x, y, f, p)
                s.words[key_] = sf.toarray(colorType=skia.kRGBA_8888_ColorType).astype(np.float32)
            z = s.words[key_]
            d = (b - t0) * A.P.BEAT
            g = 1 + .30 * math.exp(-max(0, d) / .045)
            o = min(1.0, (t1 - b) / .12)
            M_ = np.float32([[g, 0, w / 2 * (1 - g) + 9 * w / W * math.exp(-max(0, d) / .05) * math.sin(d * 90)], [0, g, 640 * w / W * (1 - g)]])
            z = cv2.warpAffine(z, M_, (w, h), flags=cv2.INTER_LINEAR) if g > 1.004 else z
            m = z[..., 3:] / 255 * (1 - al[..., None]) * o
            return a * (1 - m) + z[..., :3] * (m if m.max() <= 1 else 1)
        return a

    # ------------------------------------------------------------ silence: the ball in white ink
    @staticmethod
    def ball(b, w, h):
        """black.  The light is a ball after all: a chessboard, bent round, drawn in white ink"""
        import ink
        i = round(A.P.T(b) * 30)
        n = 700
        t = sm((b - PL.DARK) / .06)
        R = 218 + 22 * (b - PL.DARK) / .38
        k = w / W
        Y, X = np.mgrid[0:n, 0:n].astype(np.float32) - n / 2
        q = np.hypot(X, Y) / R
        p = np.stack([X / R, -Y / R, np.sqrt(np.clip(1 - q * q, 0, 1))], -1)
        an, el = .5 + 1.15 * (b - PL.DARK), .42
        Ry = np.array([[math.cos(an), 0, math.sin(an)], [0, 1, 0], [-math.sin(an), 0, math.cos(an)]])
        Rx = np.array([[1, 0, 0], [0, math.cos(el), -math.sin(el)], [0, math.sin(el), math.cos(el)]])
        p = p @ (Ry @ Rx)
        lon, lat = np.arctan2(p[..., 0], p[..., 2]) / (math.pi / 5), np.arcsin(np.clip(p[..., 1], -1, 1)) / (math.pi / 6)
        g = np.where((q < 1) & ((np.floor(lon) + np.floor(lat)) % 2 > .5), 1.0, 0.0).astype(np.float32)
        g = np.maximum(g, np.clip(1 - np.abs(q - .985) * R / 9, 0, 1))
        g = np.asarray(ink.rough(g, amp=2.6, cell=9, seed=i // 3, dry=.35), np.float32)
        g = cv2.warpAffine(g, np.float32([[k, 0, w / 2 - n / 2 * k], [0, k, h * .47 - n / 2 * k]]), (w, h), flags=cv2.INTER_AREA)
        sp = np.asarray(ink.splatter(h // 2, w // 2, seed=5, n=26, big=5), np.float32)
        sp = cv2.resize(sp / max(1e-3, sp.max()), (w, h), interpolation=cv2.INTER_LINEAR)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        g = np.maximum(g, sp * np.clip(1 - np.abs(np.hypot(xx - w / 2, yy - h * .47) / k - 330) / 120, 0, 1) * .8)
        gl = cv2.resize(cv2.GaussianBlur(cv2.resize(g, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (0, 0), 11 * k), (w, h), interpolation=cv2.INTER_LINEAR)
        out = np.array([2, 3, 6], np.float32) + gl[..., None] * np.array([18, 52, 130], np.float32) * t
        return out * (1 - g[..., None] * t) + np.array([246, 250, 255], np.float32) * g[..., None] * t

    # ------------------------------------------------------------ the volley in the dark
    def place(s, cam, p, rb=None):
        """where a point of the world stands in the film picture, and how large the ball is there"""
        q, d = cam.px([np.asarray(p, float) / A.S])
        return float(q[0][0]), float(q[0][1]), (rb or A.RB) / A.S * cam.f / float(d[0])

    @staticmethod
    def lay(a, g, k=1.0):
        rgb, cov, glow = g
        return K.screen(a * (1 - cov[..., None] * k) + rgb * k, glow * k)

    def lock(s, i, b, bf, shot, w, h):
        """black.  The ball, then the two guns from both sides, he between them"""
        import ink
        k, cam = w / W, s.camera(b, shot)
        ax = A.shotline(b)[1]
        x0, y0, r0 = s.place(cam, A.light(b, shot)[0])
        x1, y1, _ = s.place(cam, A.light(b, shot)[0] + ax * .5)
        an = math.degrees(math.atan2(y1 - y0, x1 - x0))
        come = A.ramp(b, 139.02, 139.3)
        L = np.asarray(ink.speed_lines(h, w, an, n=70, seed=i // 2, width=(1.4 * k, 9 * k), length=(.4, 1.2)), np.float32)
        L = L / max(1e-3, float(L.max()))
        a = np.array([2, 3, 7], np.float32) + L[..., None] * np.array([18, 62, 190], np.float32) * (.25 + .75 * A.ramp(b, 139.4, 139.95)) * come
        G = A.guns(b, shot)
        for g in G:
            if not g[6] and g[2] > 0:
                a = s.lay(a, s.ghost(cam, g, b, shot, w, h))
        rgb, al, dep, glow = s.drawn(i, b, bf, shot, cam, w, h)
        a = K.screen(a * (1 - al[..., None] * come) + rgb * come, glow * come)
        for g in G:
            if g[6] and g[2] > 0:
                a = s.lay(a, s.ghost(cam, g, b, shot, w, h))
        for g in G:
            a = s.charge(a, cam, g, w, h)
        e = A.ramp(b, 139.0, 139.34)
        x, y, r = 540 + (x0 - 540) * e, .47 * H + (y0 - .47 * H) * e, 240 + (r0 - 240) * e
        return s.chessball(a, x, y, r, 2.1 + 1.3 * A.sec(b, 139), w, h)

    def strike(s, i, b, shot, w, h):
        """the frames of ink: gun, ball and boot stay readable.  black / white / a star / blue / colour"""
        import toon
        k, cam = w / W, s.camera(b, shot)
        lo = A.span(shot)[0]
        n = i - A.frame(lo)
        both = shot == "strike2"
        G = A.guns(lo + 1e-3, "turn" if both else "lock")
        G = [(g[0], g[1], 1.0, 0.0, g[4], 0.0, g[6]) for g in G]
        x, y, r = s.place(cam, A.contact("Right" if both else "Left"))
        d = A.shotline(lo)[1]
        x1, y1, _ = s.place(cam, A.contact("Right" if both else "Left") + d)
        an = math.atan2(y1 - y, x1 - x)
        sq = (an, .80)
        if n >= 4:                                      # colour again: the shot leaves
            t = (n - 3) / 30
            a = np.full((h, w, 3), 0, np.float32) + np.array([4, 12, 44], np.float32)
            m = K.rush(h, w, x * k, y * k, 300 * k, 170, i, (2 * k, 14 * k), aspect=1.3)
            a = K.screen(a, m[..., None] * np.array([90, 160, 255], np.float32))
            for g in G:
                if not g[6]:
                    a = s.lay(a, s.ghost(cam, g, b, shot, w, h))
            rgb, al, dep, glow = s.drawn(i, b, b, shot, cam, w, h)
            a = K.screen(a * (1 - al[..., None]) + rgb, glow)
            for g in G:
                if g[6]:
                    a = s.lay(a, s.ghost(cam, g, b, shot, w, h))
            for g in G:
                if both or g[0] == "b":
                    a = s.flash(a, cam, g[1], t, i, w, h, 1.15)
            return s.chessball(a, x + (x1 - x) * .5 * t / .033 * .4, y + (y1 - y) * .5 * t / .033 * .4, r, 3.0 + i, w, h)
        import squad
        kk, f0 = squad.baked("hero", shot, make=False)
        L = toon.render([(kk, min(max(i - f0, 0), kk.n - 1))] + [(s.arm(g[0]), (g[1], 0.0, g[4])) for g in G], s.matrix(lo + 1e-3, shot), dict(key=(0, 0, 1), rim=(0, 1, 0)), scale=h / H, lines=1.5)
        al, li = L["alpha"], np.clip(L["ink"][..., 3], 0, 1)
        er = cv2.erode((al > .5).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        li = li * er                                    # lines inside the black shapes
        ry = np.maximum(K.rush(h, w, x * k, y * k, 190 * k, 230, 11 + n + 7 * both, (3 * k, 26 * k), aspect=1.25), 0)
        v = lambda ground, rays, fill, line: (ground * (1 - ry) + rays * ry) * (1 - al) + fill * al * (1 - li) + line * al * li
        cool = np.array([.97, .985, 1.0], np.float32)
        if n == 0:
            a = v(0, 255, 255, 0)[..., None] * cool
            a = s.chessball(a, x, y, r * 1.06, 2.6, w, h, glow=0, squash=sq)
        elif n == 1:
            a = v(255, 0, 0, 255)[..., None] * cool
            q = np.zeros((h, w), np.uint8)
            cv2.circle(q, (int(x * k), int(y * k)), int(r * 1.22 * k), 255, -1, cv2.LINE_AA)
            a = a * (1 - q[..., None] / 255) + 255 * (q[..., None] / 255.0)
            a = s.chessball(a, x, y, r * 1.06, 2.6, w, h, glow=0, squash=sq)
        elif n == 2:                                    # only outlines, and a star on the ball
            e = cv2.subtract(cv2.dilate((al > .5).astype(np.uint8) * 255, np.ones((5, 5), np.uint8)), cv2.erode((al > .5).astype(np.uint8) * 255, np.ones((3, 3), np.uint8))).astype(np.float32) / 255
            a = (np.maximum(e, li * .8) * 255)[..., None] * cool
            Y, X = np.mgrid[0:h, 0:w].astype(np.float32) / k
            for ro, L_, wd in ((an, 900, 26), (an + math.pi / 2, 620, 20), (an + math.pi / 4, 260, 12), (an - math.pi / 4, 260, 12)):
                u, q = (X - x) * math.cos(ro) + (Y - y) * math.sin(ro), -(X - x) * math.sin(ro) + (Y - y) * math.cos(ro)
                f = np.clip(1 - np.abs(u) / L_, 0, 1)
                a = K.screen(a, (np.exp(-(q / (wd * f ** 1.5 + 1)) ** 2) * f)[..., None] * 300 * np.array([.92, .97, 1.0], np.float32))
                a = K.screen(a, (np.exp(-(q / (wd * 3.4 * f + 4)) ** 2) * f)[..., None] * BLUE_ * 1.3)
        else:
            z = v(0, 1, 0, 0)[..., None]
            a = (1 - al[..., None]) * (np.array([14, 60, 232], np.float32) * (1 - z) + np.array([235, 244, 255], np.float32) * z) + al[..., None] * (li[..., None] * np.array([235, 244, 255], np.float32) + (1 - li[..., None]) * np.array([4, 7, 18], np.float32))
            a = s.chessball(a, x, y, r * 1.1, 2.8, w, h, glow=0)
        return np.clip(a, 0, 255).astype(np.float32)

    def bootarc(s, a, cam, b, w, h, al):
        """the way of the right boot while he turns: a blue flame, white inside"""
        k = w / W
        from scipy.ndimage import gaussian_filter1d
        T_ = np.linspace(b, max(141.3, b - .62), 160)
        if b - T_[-1] < .05:
            return a
        p, _ = cam.px(np.array([A.foot(t, "Right")[0] for t in T_]) / A.S)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])               # evenly along its way, so that the fast part is round, too
        u = np.linspace(0, min(L[-1], 1500), 70)
        p = np.stack([np.interp(u, L, p[:, c]) for c in (0, 1)], 1)
        p = p + (gaussian_filter1d(p, 5, axis=0, mode="nearest") - p) * np.clip(np.arange(70) / 10, 0, 1)[:, None]
        r = np.random.default_rng(int(b * 24))
        for wd, col, j in ((62, BLUE_, 1.0), (26, WHITE_, .5)):
            M1 = np.zeros((h, w), np.uint8)
            for m in range(len(p) - 1, 0, -1):
                f = 1 - m / len(p)
                q = wd * f ** .7 * (1 + j * r.uniform(-.35, .55)) * k
                cv2.line(M1, tuple(int(c * k * 16) for c in p[m]), tuple(int(c * k * 16) for c in p[m - 1]), 255, max(1, int(q)), cv2.LINE_AA, 4)
            m = cv2.GaussianBlur(M1, (0, 0), 1.2 * k).astype(np.float32)[..., None] / 255 * (1 - .85 * al[..., None])
            if j == 1.0:
                g = cv2.resize(cv2.GaussianBlur(cv2.resize(M1, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (0, 0), 9 * k), (w, h), interpolation=cv2.INTER_LINEAR)
                a = K.screen(a, g.astype(np.float32)[..., None] / 255 * BLUE_ * 1.7)
            a = a * (1 - m) + col * m
        return a

    @staticmethod
    def parting(a, t, w, h):
        """clouds of smoke, drawn, that move apart"""
        k = w / W
        r = np.random.default_rng(12)
        a = np.ascontiguousarray(a.astype(np.float32))
        for j in range(34):
            an, R0, rad, v = r.uniform(0, 6.283), r.uniform(60, 760), r.uniform(150, 330), r.uniform(900, 1700)
            d = R0 + v * (1 - math.exp(-t / .5)) + 260 * t
            x, y = 540 + math.cos(an) * d * .8, 900 + math.sin(an) * d
            q = rad * (1 + .5 * t)
            o = float(np.clip(1.25 - t / .62 - .2 * r.random(), 0, 1))
            if o <= 0 or not (-q < x < W + q and -q < y < H + q):
                continue
            M1, M2 = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
            for u in range(7):
                e = u / 7 * 6.283 + j
                c = (int((x + math.cos(e) * q * .55) * k * 16), int((y + math.sin(e) * q * .42) * k * 16))
                cv2.circle(M1, c, int(q * .52 * k * 16), 255, -1, cv2.LINE_AA, 4)
                cv2.circle(M2, (c[0] - int(q * .10 * k * 16), c[1] - int(q * .16 * k * 16)), int(q * .46 * k * 16), 255, -1, cv2.LINE_AA, 4)
            ed = cv2.subtract(cv2.dilate(M1, np.ones((max(1, int(9 * k)) | 1,) * 2, np.uint8)), M1)
            m, m2, e_ = (z.astype(np.float32)[..., None] / 255 * o for z in (M1, cv2.min(M1, M2), ed))
            a = a * (1 - e_) + np.array([16, 26, 60], np.float32) * e_
            a = a * (1 - m) + np.array([134, 164, 224], np.float32) * m
            a = a * (1 - m2) + np.array([226, 236, 253], np.float32) * m2
        return a

    # ------------------------------------------------------------ the picture
    def picture(s, i, w=W, h=H):
        b, shot, bf = s.times(i)
        if shot == "silence":
            return s.ball(b, w, h)
        k, L = w / W, look(shot)
        if shot == "lock":
            return s.lock(i, b, bf, shot, w, h)
        if shot in ("strike1", "strike2"):
            return s.strike(i, b, shot, w, h)
        if shot == "drum":                              # still black: only the drum, in ink
            cam = s.camera(b, shot)
            rgb, al, _, glow = s.drawn(i, b, bf, shot, cam, w, h)
            m = K.rush(h, w, .56 * w, .52 * h, 700 * k, 90, i // 2, (2 * k, 12 * k), aspect=1.3)[..., None]
            a = np.array([2, 3, 6], np.float32) + m * np.array([30, 64, 150], np.float32)
            return K.screen(a * (1 - al[..., None]) + rgb, glow * .6)
        slow, hero = L["slow"], "hero" in A.CASTS[shot]
        tw = A.P.T(104.0) if 104 <= b < 112 else A.P.T(141.0) if slow else A.P.T(b) - (PL.DUR if shot == "away" else 0)
        cam = s.camera(b, shot)
        a, E, E2 = s.low.world(cam, tw, w, h, ex=L["ex"], bokeh=L["bk"], on=.9 - .2 * slow, crowd=.55, pitch=1.15, haze=.5, near=2.0, lamps=s.lamps, sheen=.7)
        figs = s.cast(b, bf, shot)
        a = s.shadows(a, figs, cam, w, h, V(-.42, -.30, .85))
        front = cam.eye[1] > A.GY / A.S
        if L["air"] > .3:
            a = s.low.air(a, cam, tw, .45 * L["air"], back=(540, 700, 420, .8) if shot in ("hook", "away", "smoke", "land") else None, lamps=s.lamps)
        a = s.low.light(a, E, E2, g=58, star=.8, haze=.9, big=.9)
        if not front:
            a = s.goal(a, cam, w, h, b)
        G = (A.guns(b, shot) + A.beside(b, shot)) if s.real and b < PL.NET or shot in ("land", "smoke") else []
        if s.real:
            rgb, al, dep, glow = s.drawn(i, b, bf, shot, cam, w, h)
        else:
            rgb, al, d_ = s.F.draw(figs, cam, w, h, scale=A.S)
            dep, glow = d_ * A.S, None
        lit = A.LIGHT[shot] is not None
        if L["rush"] > .03:
            p = cam.px([figs[0][2] / A.S])[0][0] if L["at"] == "hero" else cam.px([V(A.GX, A.GY, 1.2) / A.S])[0][0] if L["at"] == "goal" else (540, 900)
            for n, wd, r0, g, sd in ((130, (1.0, 5.5), 420, .34, i // 2), (34, (5, 19), 700, .50, 50 + i // 2)):
                m = K.rush(h, w, p[0] * k, p[1] * k, r0 * k, n, sd, (wd[0] * k, wd[1] * k), aspect=1.35)
                a = K.screen(a, m[..., None] * np.array([130, 184, 255], np.float32) * g * L["rush"])
        if slow:                                        # the world turns blue and stands still; he keeps his colours
            l = np.clip(a @ np.array([.30, .55, .15], np.float32) / 255, 0, 1)
            c = np.array([[1, 3, 12], [3, 16, 66], [10, 62, 200], [58, 148, 255], [190, 224, 255], [255, 255, 255]], np.float32)
            a = a * .2 + np.stack([np.interp(l, [0, .10, .34, .62, .86, 1.0], c[:, j]) for j in range(3)], -1).astype(np.float32) * .8
        if lit:
            a = s.tail(a, cam, b, shot, w, h)
        T_ = s.fire(i, shot) if hero else None
        hot = None
        if T_ is not None:
            hot = K.flame(T_, w, h, None, 1.0)
            a = K.screen(a, hot[2] * .85)
            a = a * (1 - hot[1][..., None]) + hot[0]
        if shot == "turn":
            a = s.bootarc(a, cam, b, w, h, al)
        for g in G:
            if not g[6]:
                a = s.lay(a, s.ghost(cam, g, b, shot, w, h))
        a = a * (1 - al[..., None]) + rgb
        if glow is not None:
            a = K.screen(a, glow)
        a = s.bits(a, cam, b, shot, dep, w, h, A.SLOW.get(shot, 1.0))
        if front and shot != "ropes":                   # before the hit the camera stands inside the goal: only the posts
            a = s.goal(a, cam, w, h, b, net=b >= PL.NET)
        if slow:
            a = s.rain(a, cam, b, w, h, al)
        if L["ink"] or (shot == "hop" and b < 112.0):   # printed: only his eyes, the light and the fire keep their blue
            g = np.clip(a @ np.array([.35, .5, .15], np.float32) / 255 * (1.35 if shot.startswith("king") else 1.25), 0, 1)
            a = (K.tone(g, 8.5 * k, 30, .56, .72) * 255)[..., None] * np.array([.955, .975, 1.0], np.float32)
            if hot is not None:
                q = 1 - al[..., None]
                a = K.screen(a * (1 - hot[1][..., None] * q) + hot[0] * q, hot[2] * .8)
            if glow is not None and hero:
                a = K.screen(a, glow * 1.3)
        a = s.word(a, b, al, w, h)
        if hero and shot in ("go", "hop", "duel", "cut2", "spin", "cut5", "cut4", "under", "turn", "tunnel", "past", "step") and s.real:
            a = s.eyetrail(a, cam, b, shot, w, h, al)
        if lit:
            a = s.orb(a, cam, b, shot, w, h, dep, al)
        for g in G:
            if g[6]:
                a = s.lay(a, s.ghost(cam, g, b, shot, w, h))
        for g in G:
            a = s.charge(a, cam, g, w, h) if shot == "turn" else a
            if shot in ("slow", "inside"):
                a = s.flash(a, cam, g[1], (b - PL.GUN2) * A.P.BEAT / 3, int(b * 30) // 2, w, h, .8)
        if shot in ("land", "smoke"):
            t = A.sec(b, 145.9 if shot == "land" else 149.2)
            for j, g in enumerate(G):
                p = g[1][:, :3] @ V(0, 1.02, .0) + g[1][:, 3]
                x, y, _ = s.place(cam, p)
                q = t if shot == "land" or j == 0 else A.sec(b, 152.6)
                for m, (ph, hi, wd) in enumerate(((0.0, 760, 26), (2.4, 520, 15))):
                    a = s.thread(a, x, y, q - .2 * m, hi, wd, ph + j, w, h, 1 - .7 * al[..., None], 1 if j else -1, .9)
        if shot == "land":
            a = s.parting(a, A.sec(b, 145.5), w, h)
        return s.ropes(a, cam, w, h, b) if shot == "ropes" else a

    def ball2d(s, i):
        b, shot, _ = s.times(i)
        q = s.camera(b, shot).px([A.light(b, shot)[0] / A.S])[0][0]
        return float(q[0]), float(q[1])


if __name__ == "__main__":
    import time

    import low
    from fast import Layer

    class St:
        pass
    st = St()
    p = S.pitch()
    st.grass = Layer(np.dstack([p, np.full(p.shape[:2], 255, np.uint8)]), True, 5)
    st.seats, st.ring, st.lamps = S.seats(), S.ring_board(), S.lamps()
    st.low = low.Low(st)
    a = sys.argv[1:]
    G = Play(st, real="-c" not in a)
    G.quick = "-q" in a
    a = [x for x in a if x not in ("-c", "-q")]
    cols, tw = int(a[1]), int(a[2])
    fr = [int(round(A.P.T(float(x)) * 30)) for x in a[3:]]
    R = next(r for r in (.3, .4, .5, .6, .8, 1.0) if r >= min(1.0, tw * 1.15 / 1080))
    ims, t0 = [], time.time()
    for i in fr:
        x = np.clip(G.picture(i, round(1080 * R), round(1920 * R)), 0, 255).astype(np.uint8)
        x = cv2.resize(x, (tw, tw * 16 // 9), interpolation=cv2.INTER_AREA)
        cv2.putText(x, f"{A.beat(i):.2f} {A.shot_at(A.beat(i))}", (4, tw * 16 // 9 - 7), 0, .40, (255, 255, 0), 1, cv2.LINE_AA)
        ims.append(x)
    print(len(fr), "pictures, %.2f s each" % ((time.time() - t0) / len(fr)))
    while len(ims) % cols:
        ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(a[0], np.vstack([np.hstack(ims[j:j + cols]) for j in range(0, len(ims), cols)])[..., ::-1])
