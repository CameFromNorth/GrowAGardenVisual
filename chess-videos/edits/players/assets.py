"""Everything a player is made of, once per kind -> build/edits/players/<kind>[_gk].npz      (run in build/edits/players/venv)

assets.py [kinds]      a goalkeeper (long sleeves, gloves) is built for every kind as well, with _gk behind the name"""
import sys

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
        self.nj, self.d, self.n = nj, dict(V=[], W=[], A=[], F=[], mat=[], grp=[], L=[], LT=[]), 0

    def add(self, V, F, W, mat, grp, A=None, lines=None, lt=1):
        d = self.d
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


def neck(R, top, nj, col):
    """a strong neck of our own: a column that spreads into the shoulders, with the two muscles from behind the ears to the breastbone"""
    a, b = np.array([0, R[J["Neck"], 1] - .030, R[J["Neck"], 2] - .085]), top + np.array([0, 0, -.006])
    m, n = 26, 64
    s_, t = np.linspace(0, 1, m), np.arange(n) * 2 * np.pi / n
    v = []
    for s in s_:
        x, y = np.sin(t) * (col * 1.02 + max(0.0, .150 * R[J["Neck"], 2] / 1.64 - col) * (1 - s) ** 2.4), np.cos(t) * (col * .98 - max(0.0, col - .078) * (1 - s))
        an = np.radians(16 + 96 * s ** .9)
        q = np.minimum(np.abs((t - an + np.pi) % (2 * np.pi) - np.pi), np.abs((t + an + np.pi) % (2 * np.pi) - np.pi))
        k = 1 + .115 * np.exp(-(q / .20) ** 2) * np.sin(np.pi * np.clip(s * 1.1 + .02, 0, 1)) ** .6
        th = np.abs((t + np.pi) % (2 * np.pi) - np.pi)
        k = k + .07 * np.exp(-(th / .16) ** 2) * np.exp(-((s - .62) / .10) ** 2)                 # larynx
        c = a + s * (b - a)
        v.append(np.stack([c[0] + x * k, c[1] + y * k, np.full(n, c[2])], 1))
    v = np.concatenate(v)
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij")
    p, q, r, u = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
    f = np.concatenate([np.stack([p, r, q], -1).reshape(-1, 3), np.stack([q, r, u], -1).reshape(-1, 3)])
    S = np.repeat(s_, n)
    w = np.zeros((len(v), nj))
    k = [K.ramp(S, .30, .52), K.ramp(S, .52, .74), K.ramp(S, .74, .97)]
    w[:, J["Spine1"]], w[:, J["Neck"]], w[:, J["Neck1"]], w[:, J["Head"]] = 1 - k[0], k[0] - k[1], k[1] - k[2], k[2]
    return v, f, w


def edge_dist(V, F):
    """rough distance of every point to the nearest open edge"""
    b = np.unique(K.border(F))
    return cKDTree(V[b]).query(V)[0]


def build(kind, keeper=False):
    b = B.build(kind)
    R = b["REST"]
    S1, Q1 = B.catmull_clark(b["Q"], len(b["V"]))
    names, fpar, fpos, tips = finger_rig(b)
    nj = len(JOINTS) + len(names)
    Wf = B.weights("default", names, len(b["all"]))[:len(b["V"])]
    s = np.clip(Wf.sum(1, keepdims=True), 0, 1)
    W61 = np.hstack([b["W"] * (1 - s), Wf / np.maximum(Wf.sum(1, keepdims=True), 1e-9) * s])
    V, F, W, Wb = S1 @ b["V"], tri(Q1), S1 @ W61, S1 @ b["W"]
    N = K.vnormals(V, F)
    arm, leg, ta, tl = K.along(V, Wb, R)
    La, Ll = np.linalg.norm(R[J["LeftForeArm"]] - R[J["LeftArm"]]), np.linalg.norm(R[J["LeftLeg"]] - R[J["LeftUpLeg"]])
    P = Parts(nj)
    top = R[J["Head"]] + np.array([0, -.010, -.004])                                        # where the head sits
    big = np.full(len(V), 9.0)

    # ---- skin that can be seen: neck, arms, hands, knees
    v, f, w = neck(R, top, nj, dict(knight=.092, king=.081, rook=.078, queen=.067, pawn=.071, bishop=.061)[kind] * b["scale"] / .1043)
    P.add(v, f, w, SKIN, 0)
    for g, q in enumerate("lr"):
        a = np.where(arm[q] > .3, (ta[q] - (.30 if not keeper else 1.62)) * La, -1)
        if keeper:
            a = np.minimum(a, (1.99 - ta[q]) * La)
        v, f, w = K.clip(V, F, a, W)
        P.add(v, f, w, SKIN, 1 + g)
        a = np.where(leg[q] > .5, np.minimum(tl[q] - .38, 1.24 - tl[q]) * Ll, -1)
        v, f, w = K.clip(V, F, a, W)
        P.add(v, f, w, SKIN, 3 + g)
        # sock: turned over below the knee, into the boot
        top_s, cuff = 1.095, .075
        an, kn = R[J[("Left" if q == "l" else "Right") + "Foot"]], R[J[("Left" if q == "l" else "Right") + "Leg"]]
        a = np.where(leg[q] > .5, np.minimum((tl[q] - top_s) * Ll, (V - an) @ (kn - an) / np.linalg.norm(kn - an) - .014), -1)
        v, f, n, w, tt = K.clip(V, F, a, N, W, tl[q][:, None])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        d = (tt[:, 0] - top_s) * Ll
        v = v + (.0040 + .0030 * (1 - K.ramp(d, cuff * .40, cuff * .52)))[:, None] * n
        b_ = K.border(f)
        up = b_[v[b_[:, 0], 2] > .2]
        P.add(v, f, w, SOCK, 5 + g, np.hstack([v, d[:, None]]), up)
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
    # ---- head
    if kind in H.HEADS:
        hv, hf, hl = H.HEADS[kind]()
        ww = rigid(len(hv), nj, J["Head"])
        P.add(hv * [1, 1, 1] + top, hf, ww, HEAD, 11, np.hstack([hv, np.zeros((len(hv), 1))]), hl, 2)
    d = P.done()
    i4, w4 = four(d.pop("W"))
    out = dict(REST=R, JPAR=np.concatenate([PARENT, fpar]), JREST=np.vstack([R, fpos]), TIPS=tips, TOP=top, i4=i4, w4=w4, V=d["V"].astype(np.float32), A=d["A"].astype(np.float32), F=d["F"].astype(np.int32),
               mat=d["mat"], grp=d["grp"], L=d["L"].astype(np.int32), LT=d["LT"])
    # ---- clothes, and the body they fall on
    for nm, g in (("shirt", K.shirt(V, F, Wb, R, keeper)), ("shorts", K.shorts(V, F, Wb, R))):
        i, w = four(np.hstack([g["W"], np.zeros((len(g["V"]), 1))]))
        out |= {nm + "_V": g["V"].astype(np.float32), nm + "_F": g["F"].astype(np.int32), nm + "_i4": i, nm + "_w4": w, nm + "_e": edge_dist(g["V"], g["F"]).astype(np.float32)}
    keep = (Wb[:, [J[n] for n in ("Head", "LeftHand", "RightHand", "LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase", "LeftFingerBase", "RightFingerBase", "LeftHandFinger1", "RightHandFinger1", "LThumb", "RThumb")]].sum(1) < .3)
    cf = F[keep[F].all(1)]
    cv, cf, cw = K.compact(V, cf, Wb)
    i, w = four(np.hstack([cw, np.zeros((len(cv), 1))]))
    out |= dict(body_V=cv.astype(np.float32), body_F=cf.astype(np.int32), body_i4=i, body_w4=w)
    return out


if __name__ == "__main__":
    for k in sys.argv[1:] or B.KINDS:
        for gk in (False, True):
            if gk and k not in ("king", "rook"):
                continue
            a = build(k, gk)
            np.savez(B.BUILD / f"{k}{'_gk' * gk}.npz", **a)
            print(k, "gk" * gk, "skin and hard parts", a["V"].shape[0], "points", a["F"].shape[0], "triangles; shirt", len(a["shirt_V"]), "shorts", len(a["shorts_V"]), "body", len(a["body_V"]), flush=True)
