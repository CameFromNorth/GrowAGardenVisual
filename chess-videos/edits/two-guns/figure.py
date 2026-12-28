"""A stand-in player for choosing takes and for previews: round limbs on the players' skeleton, the head is the chess piece.  Own z-buffer, two tones, ink line.
Replaced by edits/players in the film."""
import math
from pathlib import Path

import cv2
import numba as nb
import numpy as np

import moves as M
from moves import J

M3D = M.ROOT / "build/edits/stoppage-time/m3d"


def capsule(a, b, ra, rb, sx=1.0, seg=12, cap=4, side=None):
    """rounded, tapered limb from a to b; sx widens it along `side`"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    d = d / max(L, 1e-6)
    s = np.asarray(side if side is not None else ([1, 0, 0] if abs(d[0]) < .9 else [0, 1, 0]), float)
    s = s - d * (s @ d)
    s /= np.linalg.norm(s)
    t = np.cross(d, s)
    rows = [(-ra * math.cos(math.pi / 2 * i / cap), ra * math.sin(math.pi / 2 * i / cap)) for i in range(cap + 1)] + [(L + rb * math.sin(math.pi / 2 * i / cap), rb * math.cos(math.pi / 2 * i / cap)) for i in range(cap + 1)]
    V, N = [], []
    for z, r in rows:
        for k in range(seg):
            an = 2 * math.pi * k / seg
            u = s * math.cos(an) * sx + t * math.sin(an)
            V.append(a + d * z + u * r)
            n = s * math.cos(an) / sx + t * math.sin(an) + d * (0 if ra * .2 < z < L - rb * .2 else (z / ra if z <= 0 else (z - L) / rb))
            N.append(n / (np.linalg.norm(n) + 1e-9))
    F = []
    for i in range(len(rows) - 1):
        for k in range(seg):
            p, q = i * seg + k, i * seg + (k + 1) % seg
            F += [(p, q, p + seg), (q, q + seg, p + seg)]
    return np.array(V), np.array(N), np.array(F)


HEADS = dict(rook=(.40, .52), queen=(.50, .58), king=(.60, .60), pawn=(.32, .50), knight=(.44, .0), bishop=(.50, .55))      # height in metres, cut below this share


def _head(kind):
    p = M3D / f"head_{kind}.npz"
    if p.exists():
        z = np.load(p)
        return z["v"], z["n"], z["f"]
    z = np.load(M3D / f"{kind}.npz")
    v, f = z["v"].astype(float), z["f"].astype(int)
    h, cut = HEADS[kind]
    top = v[:, 2].max()
    keep = v[:, 2] > cut * top
    f = f[keep[f].all(1)]
    # coarse clustering: a few hundred triangles are enough for a preview
    c = top * (1 - cut) / 26
    k = np.round(v / c).astype(int)
    _, inv = np.unique(k, axis=0, return_inverse=True)
    inv = inv.ravel()
    n_ = inv.max() + 1
    w = np.bincount(inv, minlength=n_).astype(float)
    v2 = np.stack([np.bincount(inv, v[:, i], n_) / w for i in range(3)], 1)
    f2 = inv[f]
    f2 = f2[(f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 0] != f2[:, 2])]
    used = np.unique(f2)
    m = -np.ones(n_, int)
    m[used] = np.arange(len(used))
    v2, f2 = v2[used], m[f2]
    v2[:, 2] -= cut * top
    v2 *= h / (top * (1 - cut))
    n = np.zeros_like(v2)
    a = np.cross(v2[f2[:, 1]] - v2[f2[:, 0]], v2[f2[:, 2]] - v2[f2[:, 0]])
    for i in range(3):
        np.add.at(n, f2[:, i], a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    np.savez(p, v=v2, n=n, f=f2)
    return v2, n, f2


SKIN, SHIRT, SHORTS, BOOT, HEAD, SOCK = range(6)


class Figure:
    """kind: chess piece; white: side"""
    _c = {}

    def __init__(s, kind, white):
        s.kind, s.white, s.rest = kind, white, M.bones(kind)
        if kind not in s._c:
            s._c[kind] = s.build(kind)
        s.v, s.n, s.f, s.j, s.m = s._c[kind]

    @staticmethod
    def build(kind):
        V, N, F, B, Mt = [], [], [], [], []
        o = 0

        def add(j, a, b, ra, rb, m, sx=1.0, side=(1, 0, 0)):
            nonlocal o
            v, n, f = capsule(a, b, ra, rb, sx, side=side)
            V.append(v)
            N.append(n)
            F.append(f + o)
            B.append(np.full(len(v), J[j]))
            Mt.append(np.full(len(v), m))
            o += len(v)
        REST = M.bones(kind)
        r = lambda k: REST[J[k]]
        FLOOR = 0.0
        up = np.array([0, 0, 1.0])
        add("Hips", r("Hips") + up * -.02, r("LowerBack"), .088, .10, SHORTS, 1.35)
        add("Spine", r("LowerBack"), r("Spine1"), .092, .10, SHIRT, 1.32)
        add("Spine1", r("Spine1"), r("Spine1") + up * .11, .102, .082, SHIRT, 1.55)
        add("Neck", r("Neck") - up * .03, r("Head") + up * .02, .044, .040, SKIN)
        for s_ in ("Left", "Right"):
            add(f"{s_}UpLeg", r(f"{s_}UpLeg"), r(f"{s_}UpLeg") + .62 * (r(f"{s_}Leg") - r(f"{s_}UpLeg")), .086, .082, SHORTS)
            add(f"{s_}UpLeg", r(f"{s_}UpLeg") + .55 * (r(f"{s_}Leg") - r(f"{s_}UpLeg")), r(f"{s_}Leg"), .068, .050, SKIN)
            add(f"{s_}Leg", r(f"{s_}Leg"), r(f"{s_}Foot") + up * .05, .056, .036, SOCK)
            t = r(f"{s_}ToeBase")
            h = r(f"{s_}Foot") * [1, 1, 0] + up * (FLOOR + .038) + np.array([0, -.035, 0])
            add(f"{s_}Foot", h, t * [1, 1, 0] + up * (FLOOR + .034), .036, .034, BOOT, 1.05)
            add(f"{s_}ToeBase", t * [1, 1, 0] + up * (FLOOR + .032), t * [1, 1, 0] + up * (FLOOR + .028) + np.array([0, .055, 0]), .034, .026, BOOT, 1.15)
            add(f"{s_}Shoulder", r(f"{s_}Shoulder") + .3 * (r(f"{s_}Arm") - r(f"{s_}Shoulder")), r(f"{s_}Arm"), .058, .056, SHIRT)
            add(f"{s_}Arm", r(f"{s_}Arm"), r(f"{s_}Arm") + .5 * (r(f"{s_}ForeArm") - r(f"{s_}Arm")), .054, .052, SHIRT)
            add(f"{s_}Arm", r(f"{s_}Arm") + .4 * (r(f"{s_}ForeArm") - r(f"{s_}Arm")), r(f"{s_}ForeArm"), .040, .034, SKIN)
            add(f"{s_}ForeArm", r(f"{s_}ForeArm"), r(f"{s_}Hand"), .036, .025, SKIN)
            add(f"{s_}Hand", r(f"{s_}Hand"), r(f"{s_}HandFinger1"), .028, .024, SKIN, 1.3)
        v, n, f = _head(kind.split("_")[0])
        V.append(v + r("Head") - up * .035)
        N.append(n)
        F.append(f + o)
        B.append(np.full(len(v), J["Head"]))
        Mt.append(np.full(len(v), HEAD))
        return np.vstack(V), np.vstack(N), np.vstack(F).astype(np.int64), np.concatenate(B), np.concatenate(Mt)

    def pose(s, R, root):
        """-> world vertices (metres) and normals"""
        P, G = M.fk(R, root, s.kind)
        g = G[s.j]
        return np.einsum("nij,nj->ni", g, s.v - s.rest[s.j]) + P[s.j], np.einsum("nij,nj->ni", g, s.n), P


@nb.njit(cache=True, fastmath=True)
def raster(P, D, F, fid, zb, ib, fb):
    """triangles in picture points, 1 / depth is linear"""
    h, w = zb.shape
    for t in range(len(F)):
        a, b, c = F[t]
        if D[a] < .02 or D[b] < .02 or D[c] < .02:
            continue
        x0, y0, x1, y1, x2, y2 = P[a, 0], P[a, 1], P[b, 0], P[b, 1], P[c, 0], P[c, 1]
        A = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(A) < 1e-6:
            continue
        lx, hx = max(0, int(math.floor(min(x0, x1, x2)))), min(w - 1, int(math.ceil(max(x0, x1, x2))))
        ly, hy = max(0, int(math.floor(min(y0, y1, y2)))), min(h - 1, int(math.ceil(max(y0, y1, y2))))
        ia, ib_, ic = 1 / D[a], 1 / D[b], 1 / D[c]
        for y in range(ly, hy + 1):
            for x in range(lx, hx + 1):
                w1 = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / A
                w2 = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / A
                w0 = 1 - w1 - w2
                if w0 < -1e-4 or w1 < -1e-4 or w2 < -1e-4:
                    continue
                z = w0 * ia + w1 * ib_ + w2 * ic
                if z > zb[y, x]:
                    zb[y, x] = z
                    ib[y, x] = fid[t]
                    fb[y, x] = t


def project(cam, X, k):
    """world points in squares -> picture points, distance along the view"""
    v = X - cam.eye
    d = v @ cam.fw
    q = cam.f / np.where(np.abs(d) < 1e-6, 1e-6, d)
    return np.stack([(cam.cx + v @ cam.rt * q) * k, (cam.cy - v @ cam.up * q) * k], 1), d


KIT = {True: {SKIN: (244, 246, 250), SHIRT: (252, 253, 255), SHORTS: (52, 116, 255), BOOT: (30, 60, 140), HEAD: (250, 251, 254), SOCK: (240, 245, 255)},
       False: {SKIN: (92, 98, 110), SHIRT: (34, 37, 44), SHORTS: (22, 24, 30), BOOT: (200, 206, 216), HEAD: (26, 28, 34), SOCK: (40, 43, 52)}}


def draw(figs, cam, w, h, scale=1.0, light=None, ss=2, line=2.0, rim=1.0):
    """figs: list of (Figure, R, root in metres); scale: metres per square of the camera's world.  -> rgb, alpha, depth (squares)"""
    W_, H_ = w * ss, h * ss
    k = W_ / 1080
    zb = np.zeros((H_, W_), np.float32)
    ib = np.full((H_, W_), -1, np.int32)
    fb = np.full((H_, W_), -1, np.int32)
    NN, CC, FF, o, of = [], [], [], 0, 0
    if light is None:                                   # from the upper left of the camera
        light = -.55 * cam.fw - .42 * cam.rt + .72 * np.array([0, 0, 1.0])
    L = np.array(light) / np.linalg.norm(light)
    for i, (g, R, root) in enumerate(figs):
        X, n, _ = g.pose(R, np.asarray(root, float))
        P, D = project(cam, X / scale, k)
        part = g.m[g.f[:, 0]] + 8 * g.j[g.f[:, 0]] + 1000 * i
        fb2 = np.full((H_, W_), -1, np.int32)
        raster(P, D, g.f, part.astype(np.int32), zb, ib, fb2)
        fb = np.where(fb2 >= 0, fb2 + of, fb)
        NN.append(n)
        CC.append(np.array([KIT[g.white][m] for m in g.m], np.float32))
        FF.append(g.f + o)
        o += len(X)
        of += len(g.f)
    if not NN:
        return np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32), np.full((h, w), 1e3, np.float32)
    NN, CC, FF = np.vstack(NN), np.vstack(CC), np.vstack(FF)
    m = fb >= 0
    t = FF[fb[m]]
    n = NN[t].mean(1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    base = CC[t[:, 0]]
    lam = n @ L
    v = cam.fw
    edge = 1 - np.abs(n @ v)
    dark = base.sum(1) < 380
    tone = np.where(lam > .12, 1.0, .56)[:, None]
    c = base * tone
    side = n @ cam.rt
    r = (edge > np.where(dark, .60, .74)) & np.where(dark, np.abs(side) > .45, side + .45 * n[:, 2] > .28)
    c = np.where((r & (rim > 0))[:, None], np.array([150, 200, 255], np.float32), c)
    img = np.zeros((H_, W_, 3), np.float32)
    img[m] = c
    d = np.where(zb > 0, 1 / np.maximum(zb, 1e-6), 1e3)
    who = np.where(ib >= 0, ib // 1000, -1)
    # ink: outline, and where one limb lies in front of another
    e = np.zeros((H_, W_), np.uint8)
    for dx, dy in ((1, 0), (0, 1)):
        a, b = np.roll(who, (dy, dx), (0, 1)), np.roll(d, (dy, dx), (0, 1))
        e |= ((a != who) | ((np.abs(b - d) > .035 * np.minimum(b, d) + .02 / scale) & (who >= 0) & (a >= 0))).astype(np.uint8)
    lw = max(1, int(round(line * k)))
    e = cv2.dilate(e, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lw * 2 + 1, lw * 2 + 1)))
    al = np.maximum(m.astype(np.float32), e)
    img = np.where((e > 0)[..., None], np.array([8, 10, 18], np.float32), img)
    blk = np.isin(who, [i for i, (g, _, _) in enumerate(figs) if not g.white]).astype(np.uint8)
    if blk.any():                                       # black men stand out by a thin cold line round them
        q = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lw * 2 + 3, lw * 2 + 3))
        o = (cv2.dilate(blk, q) > 0) & (blk == 0) & (who < 0)
        img = np.where(o[..., None], np.array([150, 190, 240], np.float32), img)
        al = np.maximum(al, o)
    f = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA) if ss > 1 else a
    pre = f(img * al[..., None])
    a2 = f(al)
    return pre, a2, f(d.astype(np.float32))


def sheet(names, out, n=12, cell=(150, 200), t0=0.0, t1=None, az=0, kind="rook", fps=60):
    """contact sheet of takes, seen from the side of the way (az: turn the camera)"""
    from stadium import Cam
    rows = []
    g = Figure(kind, True)
    for nm in names:
        nm, *rg = nm.split(":")
        a, b = (float(x) for x in rg[0].split("-")) if rg else (t0, t1)
        R, r = M.take(nm, fps)
        i0, i1 = int(a * fps), min(len(R) - 1, int((b or 1e9) * fps))
        row = []
        for i in np.linspace(i0, i1, n).astype(int):
            c = r[i]
            an = math.radians(az)
            dr = r[i1] - r[i0]
            base = math.atan2(dr[1], dr[0]) if np.hypot(dr[0], dr[1]) > .8 else math.pi / 2
            e = np.array([c[0] + 4.3 * math.cos(base - math.pi / 2 + an), c[1] + 4.3 * math.sin(base - math.pi / 2 + an), 1.15])
            cam = Cam(e, (c[0], c[1], .85), 38, f=1080 / 2 / math.tan(math.radians(19)) * 1.0, centre=(540, 720))
            w, h = cell
            rgb, al, d = draw([(g, R[i], r[i])], cam, w, h, ss=2)
            Y, X = np.mgrid[0:h, 0:w].astype(np.float32) * (1080 / w)
            ray = cam.fw[None, None] + cam.rt * ((X - cam.cx) / cam.f)[..., None] - cam.up * ((Y - cam.cy) / cam.f)[..., None]
            gz = np.where(ray[..., 2] < -1e-3, -cam.eye[2] / ray[..., 2], 1e4)
            gx, gy = cam.eye[0] + ray[..., 0] * gz, cam.eye[1] + ray[..., 1] * gz
            bg = np.where(gz < 60, 150 + 26 * ((np.floor(gx) + np.floor(gy)) % 2), 205)[..., None] * np.ones(3)
            im = bg * (1 - al[..., None]) + rgb
            im = np.clip(im, 0, 255).astype(np.uint8).copy()
            cv2.putText(im, "%.2f" % (i / fps), (3, h - 5), 0, .38, (200, 0, 0), 1, cv2.LINE_AA)
            row.append(im)
        cv2.putText(row[0], nm, (3, 13), 0, .42, (0, 60, 200), 1, cv2.LINE_AA)
        rows.append(np.hstack(row))
    cv2.imwrite(out, np.vstack(rows)[..., ::-1])


if __name__ == "__main__":
    import sys
    sheet(sys.argv[2:], sys.argv[1])
