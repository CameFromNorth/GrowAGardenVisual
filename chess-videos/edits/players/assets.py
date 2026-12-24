"""Everything a player is made of, once per kind -> build/edits/players/<kind>[_gk].npz      (run in build/edits/players/venv)

assets.py [kinds]      a goalkeeper (long sleeves, gloves) is built for every kind as well, with _gk behind the name"""
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

import body as B
import heads as H
import kit as K
from body import J, JOINTS, PARENT

SKIN, SHIRT, SHORTS, SOCK, BOOT, SOLE, STUD, HEAD, GLOVE = range(9)


def finger_rig(b):
    """30 extra joints for the fingers, driven by the shape of the hand and not by the motion"""
    names, par, pos = [], [], []
    g, v = b["groups"], b["all"]
    for s, S in (("l", "Left"), ("r", "Right")):
        for k in range(1, 6):
            for m in range(1, 4):
                names.append(f"finger{k}-{m}.{s.upper()}")
                par.append(len(JOINTS) + len(names) - 2 if m > 1 else J[S + ("Hand" if k == 1 else "FingerBase")])
                pos.append(v[np.unique(g[f"joint-{s}-finger-{k}-{m}"])].mean(0))
    tips = np.array([v[np.unique(g[f"joint-{s}-finger-{k}-4"])].mean(0) for s in "lr" for k in range(1, 6)])
    return names, np.array(par), np.array(pos), tips


def four(W):
    """four strongest joints per point"""
    i = np.argsort(-W, 1)[:, :4]
    w = np.take_along_axis(W, i, 1)
    return i.astype(np.int16), (w / np.maximum(w.sum(1, keepdims=True), 1e-9)).astype(np.float32)


def tri(Q):
    return np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]).astype(np.int64)


class Parts:
    """collects skinned pieces"""

    def __init__(self, nj):
        self.nj, self.d, self.n = nj, dict(V=[], W=[], A=[], B=[], F=[], mat=[], grp=[], L=[], LT=[]), 0

    def add(self, V, F, W, mat, grp, A=None, lines=None, lt=1, bias=None):
        d = self.d
        d["B"].append(np.zeros(len(V)) if bias is None else np.ravel(bias))
        d["V"].append(V)
        d["W"].append(np.hstack([W, np.zeros((len(V), self.nj - W.shape[1]))]) if W.shape[1] < self.nj else W)
        d["A"].append(np.hstack([V, np.zeros((len(V), 1))]) if A is None else A)
        d["F"].append(F + self.n)
        d["mat"].append(np.full(len(F), mat, np.uint8))
        d["grp"].append(np.full(len(F), grp, np.uint8))
        if lines is not None and len(lines):
            d["L"].append(np.asarray(lines) + self.n)
            d["LT"].append(np.full(len(lines), lt, np.uint8))
        self.n += len(V)

    def done(self):
        return {k: np.concatenate(v) for k, v in self.d.items()}


def rigid(n, nj, j):
    W = np.zeros((n, nj))
    W[:, j] = 1
    return W


def carve(V, F, W, k):
    """caricature: what sticks out sticks out more (muscles, kneecaps, elbows); hands and feet stay as they are"""
    A = K.lap(F, len(V), False)
    S = V
    for _ in range(70):
        S = S + .6 * (A @ S - S)
    limb = W[:, [J[n] for n in ("LeftUpLeg", "LeftLeg", "RightUpLeg", "RightLeg", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm")]].sum(1)
    fine = V
    for _ in range(5):                                  # leave out the smallest wrinkles
        fine = fine + .5 * (A @ fine - fine)
    d = fine - S
    n = K.vnormals(S, F)
    h = np.clip((d * n).sum(1), -.012, .014)
    # the smoothed limb is thinner everywhere: only the difference to its surroundings counts
    m = h
    for _ in range(90):
        m = m + .6 * (A @ m - m)
    e = (h - m) * K.ramp(limb, .55, .95)
    return V + (k * e)[:, None] * n, np.clip(e / .0032, -1, 1)


def neck(R, top, nj, col, helm):
    """a short, strong neck of our own: it spreads into the shoulders, with the two muscles from behind the ears to the breastbone"""
    a, b = np.array([0, R[J["Neck"], 1] - .026, R[J["Neck"], 2] - .100]), top + np.array([0, 0, -.018])
    m, n = 24, 72
    s_, t = np.linspace(0, 1, m), np.arange(n) * 2 * np.pi / n
    sc = R[J["Neck"], 2] / 1.64
    v = []
    for s in s_:
        x, y = np.sin(t) * (col * 1.03 + max(0.0, .150 * sc - col) * (1 - s) ** 1.7), np.cos(t) * (col * .98 - max(0.0, col - .078 * sc) * (1 - s))
        an = np.radians(17 + 78 * s ** .9)
        q = np.minimum(np.abs((t - an + np.pi) % (2 * np.pi) - np.pi), np.abs((t + an + np.pi) % (2 * np.pi) - np.pi))
        k = 1 + .135 * np.exp(-(q / .17) ** 2) * np.sin(np.pi * np.clip(s * 1.05 + .06, 0, 1)) ** .5
        c = a + s * (b - a)
        v.append(np.stack([c[0] + x * k, c[1] + y * k, np.full(n, c[2])], 1))
    v = np.concatenate(v)
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij")
    p, q, r, u = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
    f = np.concatenate([np.stack([p, r, q], -1).reshape(-1, 3), np.stack([q, r, u], -1).reshape(-1, 3)])
    S = np.repeat(s_, n)
    w = np.zeros((len(v), nj))
    k = [K.ramp(S, .20, .62), K.ramp(S, .55, .98)]
    w[:, J["Spine1"]], w[:, J["Neck"]], w[:, helm] = 1 - k[0], k[0] - k[1], k[1]
    # two lines along the front edge of the muscles
    lines = []
    for sg in (-1, 1):
        u = np.linspace(.10, .97, 30)
        x = (sg * np.radians(17 + 78 * u ** .9 - 10)) % (2 * np.pi) / (2 * np.pi) * n
        a0, b0 = np.floor(u * (m - 1)).astype(int), np.floor(x).astype(int)
        fa, fb = u * (m - 1) - a0, x - b0
        lines.append([(((a0 + i) * n + (b0 + j) % n), (fa if i else 1 - fa) * (fb if j else 1 - fb)) for i in (0, 1) for j in (0, 1)])
    return v, f, w, lines


# ---- what the pen draws on the body: place along the limb (0 shoulder or hip, 1 elbow or knee, 2 wrist or ankle), angle (0 front, 90 outside, -90 inside)
LEG = [([(.930, 17), (.958, 33), (1.000, 37), (1.038, 25)], 1.0), ([(.930, -17), (.958, -33), (1.000, -37), (1.038, -25)], 1.0),                         # kneecap
       ([(.66, -26), (.77, -44), (.865, -58), (.925, -54)], 1.1), ([(.50, 24), (.64, 27), (.78, 33), (.885, 37)], .9),                                    # the muscles above it
       ([(.80, 142), (.91, 139), (1.01, 142)], .9), ([(.80, -142), (.91, -139), (1.01, -142)], .9), ([(.985, 158), (.998, 180), (.985, 202)], .8),        # tendons and fold behind the knee
       ([(1.13, -112), (1.26, -104), (1.40, -114), (1.51, -140)], 1.1), ([(1.13, 114), (1.25, 108), (1.36, 118), (1.455, 142)], 1.1),                     # calf
       ([(1.15, -15), (1.32, -19), (1.52, -16), (1.68, -11)], .8)]                                                                                        # shin
ARM = [([(.86, 74), (.98, 60), (1.16, 40), (1.38, 24), (1.60, 13)], 1.1), ([(.998, -36), (1.014, -8), (1.004, 20)], .8),                                  # thumb side of the forearm, fold of the elbow
       ([(1.05, 128), (1.20, 113), (1.40, 101), (1.58, 97)], .9), ([(1.06, -72), (1.25, -63), (1.48, -52)], .8),
       ([(.955, 168), (.995, 150), (1.030, 166)], .8), ([(.50, 88), (.66, 85), (.83, 80)], .9), ([(.50, -82), (.70, -77), (.88, -66)], .9)]


def pen_lines(V, F, N, W, limb, joints, sign, table, lift):
    """curves (place, angle) -> points on the surface, found with rays from the bone"""
    from scipy.interpolate import PchipInterpolator
    a, b, c = joints
    T = F[(limb[F] > .3).all(1)]
    p0, e1, e2 = V[T[:, 0]], V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
    u1, u2 = (b - a) / np.linalg.norm(b - a), (c - b) / np.linalg.norm(c - b)
    out = []
    for pts, wd in table:
        pts = np.array(pts, float)
        s = np.linspace(0, 1, len(pts))
        q = np.linspace(0, 1, 26)
        t, ph = PchipInterpolator(s, pts[:, 0])(q), np.radians(PchipInterpolator(s, pts[:, 1])(q))
        P, M, Q = [], [], []
        for x, y in zip(t, ph):
            o = a + x * (b - a) if x < 1 else b + (x - 1) * (c - b)
            k = K.ramp(np.array(x), .88, 1.12)
            u = (1 - k) * u1 + k * u2
            u /= np.linalg.norm(u)
            f = np.array([0, 1.0, 0]) - u[1] * u
            f /= np.linalg.norm(f)
            l = np.array([sign, 0, 0.0])
            l = l - (l @ u) * u - (l @ f) * f
            l /= np.linalg.norm(l)
            d = np.cos(y) * f + np.sin(y) * l
            h = np.cross(d, e2)
            det = (e1 * h).sum(1)
            det = np.where(np.abs(det) < 1e-12, 1e-12, det)
            s0 = o - p0
            m1 = (s0 * h).sum(1) / det
            g = np.cross(s0, e1)
            m2 = (g @ d) / det
            r = (e2 * g).sum(1) / det
            ok = (m1 >= 0) & (m2 >= 0) & (m1 + m2 <= 1) & (r > .004) & (r < .16)
            if not ok.any():
                continue
            i = np.where(ok)[0][np.argmin(r[ok])]
            w3 = np.array([1 - m1[i] - m2[i], m1[i], m2[i]])
            n = w3 @ N[T[i]]
            n /= np.linalg.norm(n)
            P.append(w3 @ V[T[i]] + n * (lift if x > 1.10 else .0010))
            M.append(n)
            Q.append(w3 @ W[T[i]])
        if len(P) > 8:
            out.append((np.array(P), np.array(M), np.array(Q), wd))
    return out


def edge_dist(V, F):
    """rough distance of every point to the nearest open edge"""
    b = np.unique(K.border(F))
    return cKDTree(V[b]).query(V)[0]


def build(kind, keeper=False):
    b = B.build(kind)
    R = b["REST"]
    S1, Q1 = B.catmull_clark(b["Q"], len(b["V"]))
    names, fpar, fpos, tips = finger_rig(b)
    nj = len(JOINTS) + len(names) + 1                   # the last one carries the head: it sits low on the neck and turns like the head
    helm = nj - 1
    top = R[J["Neck"]] + np.array([0, .000, .058]) * [1, 1, b["scale"] / .1043]             # the base ring almost on the collarbone
    Wf = B.weights("default", names, len(b["all"]))[:len(b["V"])]
    s = np.clip(Wf.sum(1, keepdims=True), 0, 1)
    W61 = np.hstack([b["W"] * (1 - s), Wf / np.maximum(Wf.sum(1, keepdims=True), 1e-9) * s])
    V, F, W, Wb = S1 @ b["V"], tri(Q1), S1 @ W61, S1 @ b["W"]
    V, bias = carve(V, F, Wb, 1.55 if kind != "bishop" else 1.2)
    N = K.vnormals(V, F)
    arm, leg, ta, tl = K.along(V, Wb, R)
    La, Ll = np.linalg.norm(R[J["LeftForeArm"]] - R[J["LeftArm"]]), np.linalg.norm(R[J["LeftLeg"]] - R[J["LeftUpLeg"]])
    P = Parts(nj)
    # smooth between the legs, as under tight shorts
    A_, V0 = K.lap(F, len(V), False), V
    h_ = R[J["LeftUpLeg"], 2]
    m_ = (K.ramp(-np.abs(V[:, 0]), -.085, -.045) * K.ramp(V[:, 2], h_ - .16, h_ - .09) * K.ramp(-V[:, 2], -h_ - .09, -h_ - .02) * (V[:, 1] > R[J["Hips"], 1] - .02))[:, None]
    for _ in range(120):
        V = V + .6 * m_ * (A_ @ V - V)
    N = K.vnormals(V, F)
    big = np.full(len(V), 9.0)
    thick = dict(knight=.104, king=.100, rook=.098, queen=.080, pawn=.086, bishop=.074, pawn_tall=.074, pawn_barrel=.098, pawn_small=.080, pawn_bull=.102, pawn_lank=.076)[kind] * b["scale"] / .1043

    # ---- skin that can be seen: neck, arms, hands, knees
    v, f, w, nl = neck(R, top, nj, thick, helm)
    P.add(v, f, w, SKIN, 0)
    nn = K.vnormals(v, f)
    mix = lambda A, g: sum(c[:, None] * A[i] for i, c in g)
    ink = [(mix(v, g) + .0010 * mix(nn, g), mix(nn, g), mix(w, g), 1.0) for g in nl]
    for g, q in enumerate("lr"):
        a = np.where(arm[q] > .3, (ta[q] - (.30 if not keeper else 1.62)) * La, -1)
        if keeper:
            a = np.minimum(a, (1.99 - ta[q]) * La)
        v, f, w, bb = K.clip(V, F, a, W, bias[:, None])
        P.add(v, f, w, SKIN, 1 + g, bias=bb)
        a = np.where(leg[q] > .5, np.minimum(tl[q] - .38, 1.24 - tl[q]) * Ll, -1)
        v, f, w, bb = K.clip(V, F, a, W, bias[:, None])
        P.add(v, f, w, SKIN, 3 + g, bias=bb)
        # sock: turned over below the knee, into the boot
        top_s, cuff = 1.095, .075
        an, kn = R[J[("Left" if q == "l" else "Right") + "Foot"]], R[J[("Left" if q == "l" else "Right") + "Leg"]]
        a = np.where(leg[q] > .5, np.minimum((tl[q] - top_s) * Ll, (V - an) @ (kn - an) / np.linalg.norm(kn - an) - .014), -1)
        v, f, n, w, tt, bb = K.clip(V, F, a, N, W, tl[q][:, None], bias[:, None])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        d = (tt[:, 0] - top_s) * Ll
        v = v + (.0040 + .0030 * (1 - K.ramp(d, cuff * .40, cuff * .52)))[:, None] * n
        b_ = K.border(f)
        up = b_[v[b_[:, 0], 2] > .2]
        P.add(v, f, w, SOCK, 5 + g, np.hstack([v, d[:, None]]), up, bias=bb * .8)
        if keeper:                                      # glove
            a = np.where(arm[q] > .5, (ta[q] - 1.80) * La, -1)
            v, f, n, w, tt = K.clip(V, F, a, N, W, ta[q][:, None])
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
            d = (tt[:, 0] - 1.80) * La
            v = v + (.0062 + .0060 * (1 - K.ramp(d, .030, .046)))[:, None] * n
            P.add(v, f, w, GLOVE, 7 + g, np.hstack([v, d[:, None]]), K.border(f))
        # boot
        an, tb = R[J[("Left" if q == "l" else "Right") + "Foot"]], R[J[("Left" if q == "l" else "Right") + "ToeBase"]]
        dr = (tb - an) * [1, 1, 0]
        dr /= np.linalg.norm(dr)
        lat = np.array([dr[1], -dr[0], 0]) * (1 if q == "r" else -1)                         # to the outside
        ft = V[(leg[q] > .5) & (V[:, 2] < an[2] - .02)]
        x = (ft - an) @ dr
        L = (x.max() - x.min()) * 1.045
        o = an + dr * (x.min() - .004)
        o[2] = 0
        y = (ft - an) @ lat
        o = o + lat * ((y.max() + y.min()) / 2 * .8)
        m = 0
        kn = R[J[("Left" if q == "l" else "Right") + "Leg"]]
        sh = an + (kn - an) / np.linalg.norm(kn - an) * .075
        loc = lambda p_: np.array([(p_ - o) @ dr, (p_ - o) @ lat, p_[2] - .0145])
        for bv, bf, nm in K.boot(L, loc(an), loc(sh)):
            m += 1
            p = o + bv[:, :1] * dr + bv[:, 1:2] * lat + (bv[:, 2:] + .0145) * [0, 0, 1]
            if q == "l":
                bf = bf[:, ::-1]
            ww = np.zeros((len(p), nj))
            xt = (tb - o) @ dr
            z = K.ramp(bv[:, 0], xt - .030, xt + .012)
            ww[:, J[("Left" if q == "l" else "Right") + "ToeBase"]] = z
            ww[:, J[("Left" if q == "l" else "Right") + "Foot"]] = 1 - z
            ln = K.border(bf) if nm == "upper" else None
            if nm == "sole":
                k_ = (len(bv) - 2) // 4
                ring = lambda a_: np.stack([a_ * k_ + np.arange(k_), a_ * k_ + (np.arange(k_) + 1) % k_], 1)
                ln = np.concatenate([ring(1), ring(2)])
            if nm == "stud":
                g_ = (len(bv) - 1) // 2
                ln = np.stack([g_ + np.arange(g_), g_ + (np.arange(g_) + 1) % g_], 1)
            P.add(p, bf, ww, dict(upper=BOOT, sole=SOLE, stud=STUD)[nm], 9 + g, np.hstack([bv / L * [1, 1 if q == "r" else 1, 1], np.full((len(bv), 1), 1.0 if q == "r" else -1.0)]), ln)
    for q, sg in (("l", -1), ("r", 1)):
        nm = K.SIDE[q]
        ink += pen_lines(V, F, N, W, leg[q], [R[J[k]] for k in nm[3:6]], sg, LEG, .0052)
        if not keeper:
            ink += pen_lines(V, F, N, W, arm[q], [R[J[k]] for k in nm[:3]], sg, ARM, .0010)
    # ---- head
    if kind in H.HEADS:
        hv, hf, hl = H.HEADS[kind]()
        ww = rigid(len(hv), nj, helm)
        P.add(hv * H.WIDE[kind] + top, hf, ww, HEAD, 11, np.hstack([hv, np.zeros((len(hv), 1))]), hl, 2)
    d = P.done()
    if kind == "knight":                                # his head once more with few triangles, for the hammer of the pistol
        import fast_simplification as fs
        sv, sf = fs.simplify(hv.astype(np.float32), hf, target_reduction=1 - 7000 / len(hf), agg=3)
    i4, w4 = four(d.pop("W"))
    out = dict(REST=R, JPAR=np.concatenate([PARENT, fpar, [J["Neck"]]]), JREST=np.vstack([R, fpos, top + [0, 0, -.03]]), TIPS=tips, TOP=top, i4=i4, w4=w4, V=d["V"].astype(np.float32), A=d["A"].astype(np.float32), B=d["B"].astype(np.float32), F=d["F"].astype(np.int32),
               mat=d["mat"], grp=d["grp"], L=d["L"].astype(np.int32), LT=d["LT"])
    iw = np.concatenate([np.hstack([q[2], np.zeros((len(q[2]), nj - q[2].shape[1]))]) for q in ink])
    i, w = four(iw)
    out |= dict(ink_V=np.concatenate([q[0] for q in ink]).astype(np.float32), ink_N=np.concatenate([q[1] for q in ink]).astype(np.float32), ink_i4=i, ink_w4=w,
                ink_o=np.concatenate([[0], np.cumsum([len(q[0]) for q in ink])]).astype(np.int32), ink_wd=np.array([q[3] for q in ink], np.float32))
    # ---- clothes, and the body they fall on
    for nm, g in (("shirt", K.shirt(V, F, Wb, R, keeper, neck=thick)), ("shorts", K.shorts(V, F, Wb, R))):
        i, w = four(np.hstack([g["W"], np.zeros((len(g["V"]), 1))]))
        out |= {nm + "_V": g["V"].astype(np.float32), nm + "_F": g["F"].astype(np.int32), nm + "_i4": i, nm + "_w4": w, nm + "_e": edge_dist(g["V"], g["F"]).astype(np.float32)}
    keep = (Wb[:, [J[n] for n in ("Head", "LeftHand", "RightHand", "LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase", "LeftFingerBase", "RightFingerBase", "LeftHandFinger1", "RightHandFinger1", "LThumb", "RThumb")]].sum(1) < .3)
    cf = F[keep[F].all(1)]
    cv, cf, cw = K.compact(V, cf, Wb)
    i, w = four(np.hstack([cw, np.zeros((len(cv), 1))]))
    if kind == "knight":
        out |= dict(small_V=sv.astype(np.float32), small_F=sf.astype(np.int32))
    out |= dict(body_V=cv.astype(np.float32), body_F=cf.astype(np.int32), body_i4=i, body_w4=w)
    return out


if __name__ == "__main__":
    for name in sys.argv[1:] or (*B.KINDS, "king_gk"):  # _gk: a goalkeeper of any kind
        t0 = time.time()
        k, gk = name.replace("_gk", ""), name.endswith("_gk")
        for gk in (gk,):
            a = build(k, gk)
            np.savez(B.BUILD / f"{k}{'_gk' * gk}.npz", **a)
            print(k, "gk" * gk, "skin and hard parts", a["V"].shape[0], "points", a["F"].shape[0], "triangles; shirt", len(a["shirt_V"]), "shorts", len(a["shorts_V"]), "body", len(a["body_V"]), "height %.2f m" % a["V"][:, 2].max(), "%.0f s" % (time.time() - t0), flush=True)
