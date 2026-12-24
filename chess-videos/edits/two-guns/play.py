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
            drum=dict(bk=1), gun1=dict(bk=9, slow=1), dive=dict(bk=5, slow=1), turn=dict(bk=12, slow=1), inside=dict(bk=8, ex=.35), ropes=dict(bk=15, ex=1.2), knees=dict(bk=11, ex=1.2), smoke=dict(bk=9, ex=.7, air=1.0), above=dict(bk=3, ex=.5))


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
        s.fires, s.turf, s.bare = {}, {}, False               # bare: for the frames of ink, a small hard ball and no flash

    # ------------------------------------------------------------ time and camera
    @staticmethod
    def times(i):
        """beat, scene, beat of the drawing (figures on twos, the camera on ones; hits and the slow turn on ones)"""
        b = A.beat(i)
        shot = A.shot_at(b)
        lo, hi = A.span(shot)
        one = shot in ("turn", "gun1") or min(abs(b - q) for q in (112.0, 116.0)) < .06 or shot in ("hook", "away", "smoke")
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
        g_, hide, nm = A.gun(b, shot, cam) if not s.quick else None, [None] * len(men), len(men)
        cs = A.cases(b, shot)
        if g_ or cs or shot == "drum":
            import props
            if not hasattr(s, "arms"):
                s.arms = props.Gun("w"), props.Case("w")
            if g_:
                hide[list(A.CASTS[shot]).index("hero")] = g_[0] + "UpLeg"
                men.append((s.arms[0], g_[1:]))
            if shot == "drum":
                men.append((s.arms[0], A.drum(b)))
            men += [(s.arms[1], m) for m in cs]
        if not men:
            return np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32), np.full((h, w), 1e3, np.float32), None
        key = -.55 * cam.fw - .42 * cam.rt + .72 * V(0, 0, 1)
        rim = .70 * cam.fw + .50 * cam.rt + .40 * V(0, 0, 1)
        fast = look(shot)["rush"] > 0 and not s.quick
        L = toon.render(men, s.matrix(b, shot), dict(key=tuple(key), rim=tuple(rim)), scale=h / H, eyes=[A.eyes(n, bf, shot) for n in A.CASTS[shot]] + [None] * (len(men) - nm), hide=hide, want_velocity=fast, prev=s.matrix(b - 1 / A.P.FPS / A.P.BEAT, shot) if fast else None)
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

    TAIL = dict(cut1=.55, chase=.4, cut4=.35, spin=.35, under=.35, tunnel=.16, lob=.5, inside=.12, gun1=.10, up=.25, held=.2, smoke=0, hook=0, away=0, turn=0, ropes=0, dive=0)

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

    CAP = dict(tunnel=84, gun1=74, turn=92, inside=70, held=60, up=60, ropes=150, hook=52, away=52)

    def orb(s, a, cam, b, shot, w, h, dep, al):
        p, rb = A.light(b, shot)
        q, d = cam.px([p / A.S])
        if d[0] < .05:
            return a
        k = w / W
        x, y = q[0]
        r = rb / A.S * cam.f / d[0]
        r = min(r, s.CAP.get(shot, 50) + .12 * r)       # near the lens it stays a light and does not become a wall
        yi, xi = int(np.clip(y * k, 0, h - 1)), int(np.clip(x * k, 0, w - 1))
        hit = abs(b - PL.GUN1) < .12 or abs(b - PL.GUN2) < .12
        hid = 1.0 if 0 <= x < W and 0 <= y < H and dep[yi, xi] < d[0] * A.S - .16 and al[yi, xi] > .5 and not hit else 0.0
        Lb = np.zeros((h // 4, w // 4, 3), np.float32)
        K.orb(Lb, x, y, r, 4.6 * (1 - .9 * hid), (1, 1, 1))
        K.orb(Lb, x, y, r * 2.6, .7 * (1 - .6 * hid), (.42, .68, 1.2))
        if p[2] < .6 and shot not in ("hook", "away"):  # it lights the grass
            K.orb(Lb, x, y + r * .6, r * 7, .10, (.30, .55, 1.2))
        return K.screen(a, cv2.resize(Lb + K.bloom(Lb, star=.9, haze=.9), (w, h), interpolation=cv2.INTER_LINEAR) * 60)

    @staticmethod
    def smoke(a, cam, b, w, h, al):
        """two guns have fired: smoke curls from both legs, drawn as ribbons with a white edge"""
        k = w / W
        q, _ = A.M.fk(*A.CASTS["smoke"]["hero"](b))
        t = A.sec(b, 150)
        out = np.ascontiguousarray(a.astype(np.float32))
        for side, sg in (("Left", 1), ("Right", -1)):
            p, _ = cam.px(np.array([q[J[side + "Foot"]] + V(0, .05, .16), q[J[side + "Leg"]]]) / A.S)
            for j, (ph, hi, wd, st, g) in enumerate(((0.0, 1150, 40, 0.0, 1.0), (2.1, 860, 26, .25, .8), (4.0, 640, 18, .12, .7))):
                x0, y0 = p[0] * (1 - .35 * j) + p[1] * .35 * j
                u = np.linspace(0, 1, 60)
                top = min(1.0, max(0.0, (t - st) / 1.1)) ** .7
                y = y0 - hi * u * top
                amp = 14 + 96 * u ** 1.2
                x = x0 + sg * 30 * j + amp * np.sin(5.2 * u - 2.6 * t + ph + sg * .7) + 26 * u * np.sin(13 * u - 4.4 * t + ph) + 70 * u * u
                th = wd * (.25 + 1.5 * u) * (1 - u ** 5) * (.72 + .28 * np.sin(9 * u - 3 * t + ph))
                dx, dy = np.gradient(x), np.gradient(y)
                L = np.hypot(dx, dy) + 1e-6
                nx, ny = -dy / L, dx / L
                e0, e1 = np.stack([x + nx * th, y + ny * th], 1), np.stack([x - nx * th, y - ny * th], 1)
                F_ = np.zeros((h, w), np.uint8)
                cv2.fillPoly(F_, [np.round(np.vstack([e0, e1[::-1]]) * k * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
                E_ = np.zeros((h, w), np.uint8)
                for e, wl in ((e0, 5.0), (e1, 3.0)):
                    for m in range(len(e) - 1):
                        cv2.line(E_, tuple(int(c * k * 16) for c in e[m]), tuple(int(c * k * 16) for c in e[m + 1]), int(255 * (1 - u[m]) ** .7), max(1, int(round(wl * k * (1 - .5 * u[m])))), cv2.LINE_AA, 4)
                fade = np.clip((np.arange(h, dtype=np.float32)[:, None] / k - (y0 - hi * top)) / (hi * .8), 0, 1)
                see = (1 - .75 * al)[..., None]         # behind him, a little in front of the legs
                f = F_.astype(np.float32)[..., None] / 255 * fade[..., None] * .30 * g * see
                out = out * (1 - f) + np.array([150, 184, 240], np.float32) * f
                m = E_.astype(np.float32)[..., None] / 255 * g * see
                out = out * (1 - m) + np.array([236, 244, 255], np.float32) * m
        return out

    def muzzle(s, a, cam, b, shot, w, h):
        """the flash at the muzzle and the pressure waves that run along the bore"""
        if shot not in A.GUNS or not 0 <= b - A.GUNS[shot][3] < .30:
            return a
        fire = A.GUNS[shot][3]
        g = A.gun(max(b, fire) if b < A.GUNS[shot][2] else A.GUNS[shot][2] - 1e-3, shot, cam)
        M_, k, t = g[1], w / W, (b - fire) * A.P.BEAT
        at = lambda v: M_[:, :3] @ np.asarray(v, float) + M_[:, 3]
        p, d = cam.px(np.array([at((0, 1.0, 0)), at((0, 1.35, 0))]) / A.S)
        x, y = p[0]
        ax = p[1] - p[0]
        L = float(np.hypot(*ax))
        an = math.atan2(ax[1], ax[0])
        v = math.exp(-t / .045)
        out = np.ascontiguousarray(a.astype(np.float32))
        for r0, y0 in ((.16, 1.04), (.30, 1.22), (.46, 1.46)):                   # rings round the bore
            grow = 1 + 2.4 * (1 - math.exp(-t / .07))
            c = np.array([at((r0 * grow * math.cos(e), y0 + .5 * t, r0 * grow * math.sin(e))) for e in np.linspace(0, 2 * math.pi, 49)])
            q, z = cam.px(c / A.S)
            if z.min() > .05:
                M1 = np.zeros((h, w), np.uint8)
                cv2.polylines(M1, [np.round(q * k * 16).astype(np.int32)], True, 255, max(1, int(9 * k * math.exp(-t / .12))), cv2.LINE_AA, 4)
                m = M1.astype(np.float32)[..., None] / 255 * math.exp(-t / .10)
                out = K.screen(out * (1 - m) + WHITE_ * m, cv2.GaussianBlur(M1, (0, 0), 9 * k).astype(np.float32)[..., None] / 255 * BLUE_ * math.exp(-t / .10))
        if v > .06:
            r = np.random.default_rng(int(b * 40))
            for R, col in ((330, (30, 104, 255)), (235, (150, 200, 255)), (165, (255, 255, 255))):
                e = np.linspace(0, 2 * math.pi, 27)[:-1]
                rad = R * v ** .5 * (1 + np.where(np.arange(26) % 2, r.uniform(.25, .95, 26), -r.uniform(.45, .62, 26)))
                f = 1 + 1.5 * np.clip(np.cos(e), 0, 1) ** 3     # longer along the bore
                pt = np.stack([x + rad * f * np.cos(e + an) , y + rad * f * np.sin(e + an)], 1)
                M1 = np.zeros((h, w), np.uint8)
                cv2.fillPoly(M1, [np.round(pt * k * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
                m = M1.astype(np.float32)[..., None] / 255
                out = out * (1 - m) + np.array(col, np.float32) * m
                if R == 330:
                    out = K.screen(out, cv2.resize(cv2.GaussianBlur(cv2.resize(M1, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (0, 0), 22 * k), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255 * BLUE_ * 1.6)
        return out

    # ------------------------------------------------------------ silence: the ball in white ink
    @staticmethod
    def ball(b, w, h):
        """black.  The light is a ball after all: a chessboard, bent round, drawn in white ink"""
        import ink
        i = round(A.P.T(b) * 30)
        n = 700
        t = sm((b - 141.0) / .06)
        R = 218 + 22 * (b - 141.0) / .42
        k = w / W
        Y, X = np.mgrid[0:n, 0:n].astype(np.float32) - n / 2
        q = np.hypot(X, Y) / R
        p = np.stack([X / R, -Y / R, np.sqrt(np.clip(1 - q * q, 0, 1))], -1)
        an, el = .5 + 1.15 * (b - 141.0), .42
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

    # ------------------------------------------------------------ the picture
    def picture(s, i, w=W, h=H):
        b, shot, bf = s.times(i)
        if shot == "silence":
            return s.ball(b, w, h)
        k, L = w / W, look(shot)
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
            a = s.low.air(a, cam, tw, .45 * L["air"], back=(540, 700, 420, .8) if shot in ("hook", "away", "smoke") else None, lamps=s.lamps)
        a = s.low.light(a, E, E2, g=58, star=.8, haze=.9, big=.9)
        if not front:
            a = s.goal(a, cam, w, h, b)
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
        if lit:
            a = s.tail(a, cam, b, shot, w, h)
        T_ = s.fire(i, shot) if hero else None
        hot = None
        if T_ is not None:
            hot = K.flame(T_, w, h, None, 1.0)
            a = K.screen(a, hot[2] * .85)
            a = a * (1 - hot[1][..., None]) + hot[0]
        a = a * (1 - al[..., None]) + rgb
        if glow is not None:
            a = K.screen(a, glow)
        a = s.bits(a, cam, b, shot, dep, w, h, A.SLOW.get(shot, 1.0))
        if front and shot != "ropes":                   # before the hit the camera stands inside the goal: only the posts
            a = s.goal(a, cam, w, h, b, net=b >= PL.NET)
        if slow:
            l = np.clip(a @ np.array([.30, .55, .15], np.float32) / 255, 0, 1)
            c = np.array([[1, 3, 12], [3, 16, 66], [10, 62, 200], [58, 148, 255], [190, 224, 255], [255, 255, 255]], np.float32)
            d = np.stack([np.interp(l, [0, .10, .34, .62, .86, 1.0], c[:, j]) for j in range(3)], -1).astype(np.float32)
            q = .8 * (1 - .75 * al[..., None])
            a = s.rain(a * (1 - q) + d * q, cam, b, w, h, al)
        if L["ink"] or (shot == "hop" and b < 112.0):   # printed: only his eyes, the light and the fire keep their blue
            g = np.clip(a @ np.array([.35, .5, .15], np.float32) / 255 * (1.35 if shot.startswith("king") else 1.25), 0, 1)
            a = (K.tone(g, 8.5 * k, 30, .56, .72) * 255)[..., None] * np.array([.955, .975, 1.0], np.float32)
            if hot is not None:
                q = 1 - al[..., None]
                a = K.screen(a * (1 - hot[1][..., None] * q) + hot[0] * q, hot[2] * .8)
            if glow is not None and hero:
                a = K.screen(a, glow * 1.3)
        if hero and shot in ("go", "hop", "duel", "cut2", "spin", "cut5", "cut4", "under", "turn", "tunnel", "step") and s.real:
            a = s.eyetrail(a, cam, b, shot, w, h, al)
        if s.bare and lit:
            p, rb = A.light(b, shot)
            q, d = cam.px([p / A.S])
            a = np.ascontiguousarray(a.astype(np.float32))
            for r, c in ((1.16, (0, 0, 0)), (1.0, (255, 255, 255))):
                cv2.circle(a, (int(q[0][0] * k), int(q[0][1] * k)), max(2, int(min(120, rb / A.S * cam.f / d[0]) * r * k)), c, -1, cv2.LINE_AA)
            return a
        a = s.muzzle(a, cam, b, shot, w, h)
        if shot == "smoke":
            a = s.smoke(a, cam, b, w, h, al)
        if lit:
            a = s.orb(a, cam, b, shot, w, h, dep, al)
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
