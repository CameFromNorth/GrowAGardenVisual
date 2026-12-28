"""Ink instead of photograph.      layers = render([(baked, frame), ...], P, light, size=(1080, 1920), scale=1.0)

Lines are found on the mesh, not in the picture: where a surface turns away from the eye, at hems and at sharp edges.  They are joined to strokes, tested
against the depth picture, smoothed, and drawn with a pen whose width follows light, depth and the ends of the stroke.
Colour is flat: light, shade (surface turned away, or in the cast shadow of the floodlight), dark; plus hard highlights and a rim of light from behind.

P       3 x 4, K [R | t], world metres -> pixels of a 1080 x 1920 picture, x right, y down
light   dict(key=(x, y, z) towards the floodlight, rim=(x, y, z) towards the light behind, rim_color=(r, g, b))
layers  color (H, W, 3) flat colours 0..1, alpha (mask 0..1), ink (H, W, 4) premultiplied, rim, spec, eyes (glow, colour), shade, id (player, -1 = none), depth (metres, inf = none), normal, velocity"""
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numba as nb
import numpy as np

import heads as H
import raster as RA
from raster import project, raster

SKIN, SHIRT, SHORTS, SOCK, BOOT, SOLE, STUD, HEAD, GLOVE, METAL, ACCENT, PAWN, GRIP, BORE, CHECK, GLOW, FRAME = range(17)
HERE = Path(__file__).resolve().parent
hexc = lambda s: tuple(int(s[i:i + 2], 16) / 255 for i in (0, 2, 4))

# colours: light, shade, dark, highlight
INK_W, INK_B = hexc("0a0e1c"), hexc("0a0e1c")
BLUE, BLUE2, BLUE3 = hexc("1f5cff"), hexc("1238b8"), hexc("0a1f6e")
PAL = dict(
    w={SKIN: ("f3f5fb", "a9b9dc", "6d7fae", "ffffff"), SHIRT: ("fbfcff", "b4c2e2", "7787b4", "ffffff"), SHORTS: ("1f5cff", "1238b8", "0a1f6e", "5c8cff"), SOCK: ("fbfcff", "b4c2e2", "7787b4", "ffffff"),
       BOOT: ("2a68ff", "1238b8", "0a1f6e", "a9c6ff"), SOLE: ("fbfcff", "9fb0d8", "6d7fae", "ffffff"), STUD: ("dfe6f7", "8fa0c8", "5a6a96", "ffffff"), HEAD: ("f6f8fd", "a9b9dc", "66779f", "ffffff"), GLOVE: ("1f5cff", "1238b8", "0a1f6e", "8fb0ff")},
    b={SKIN: ("343c50", "141926", "0b0e17", "dfe8fa"), SHIRT: ("2b3142", "12161f", "090b12", "8a9bc0"), SHORTS: ("262c3b", "10131c", "080a10", "8a9bc0"), SOCK: ("262c3b", "10131c", "080a10", "8a9bc0"),
       BOOT: ("2b3142", "12161f", "090b12", "dfe8fa"), SOLE: ("e9effb", "95a3c0", "596580", "ffffff"), STUD: ("cfd8ea", "7c89a5", "4b566e", "ffffff"), HEAD: ("3a4358", "151a27", "0a0d15", "e9f0ff"), GLOVE: ("e9effb", "95a3c0", "596580", "ffffff")})
# the pistols
PAL["w"] |= {METAL: ("f6f8fd", "a9b9dc", "66779f", "ffffff"), ACCENT: ("1f5cff", "1238b8", "0a1f6e", "9dbcff"), PAWN: ("333c54", "131826", "0a0d15", "e9f0ff"), GRIP: ("f6f8fd", "a9b9dc", "66779f", "ffffff"), BORE: ("0b1230", "0b1230", "0b1230", "0b1230"), GLOW: ("dff0ff",) * 4}
PAL["b"] |= {METAL: ("2b3142", "12161f", "090b12", "dfe8fa"), ACCENT: ("e9effb", "95a3c0", "596580", "ffffff"), PAWN: ("e9effb", "95a3c0", "596580", "ffffff"), GRIP: ("2b3142", "12161f", "090b12", "dfe8fa"), BORE: ("05070d",) * 4, GLOW: ("ffffff",) * 4}


for _s in "wb":
    PAL[_s][FRAME] = PAL[_s][METAL]


def line_colours(side, prop):
    """colour of inner and outer lines on every material: dark ink on light things, light ink on dark ones"""
    ink = np.array(INK_W)
    i, o = np.repeat(ink[None], 17, 0), np.repeat(ink[None], 17, 0)
    if side == "b":
        i[:], o[:] = hexc("66749b"), hexc("eef3ff")
        for m in (GLOVE, SOLE, STUD, ACCENT, PAWN):
            i[m] = hexc("39456a")
        if prop:
            o[ACCENT] = o[PAWN] = ink
    else:
        i[PAWN], o[PAWN] = hexc("8492ba"), hexc("eef3ff")     # Black's pawns, taken along
    return i.astype(np.float64), o.astype(np.float64)


def palette(side):
    t = np.zeros((17, 4, 3), np.float32)
    for m, c in PAL[side].items():
        t[m] = [hexc(x) for x in c]
    return t


@lru_cache(None)
def word(text, h=420):
    """the square on the back: a soft-edged mask, its height and the middle of the figures, both measured in heights of a figure"""
    import skia
    tf = skia.Typeface.MakeFromFile(str(HERE / "fonts/Saira-CondensedBlackItalic.ttf"))
    f = skia.Font(tf, h * 1.32)
    p = skia.TextBlob.MakeFromString(text, f)
    w = f.measureText(text)
    s = skia.Surface(int(w + h * .4), int(h * 1.5))
    s.getCanvas().drawTextBlob(p, h * .2, h * 1.18, skia.Paint(Color=skia.ColorWHITE, AntiAlias=True))
    a = s.toarray()[..., 3].astype(np.float32) / 255
    y, x = np.where(a > .5)
    c = f.getMetrics().fCapHeight
    y0, y1 = y.min() - 8, y.max() + 9
    a = a[y0:y1, x.min() - 8:x.max() + 9]
    return cv2.GaussianBlur(a, (0, 0), 1.2), (y1 - y0) / c, (h * 1.18 - .5 * c - y0) / c


# ---- topology --------------------------------------------------------------------------------------------------------------------------
def tri_edges(F):
    e = np.sort(np.stack([F, np.roll(F, -1, 1)], 2).reshape(-1, 2), 1)
    k = e[:, 0].astype(np.int64) * (int(F.max()) + 1) + e[:, 1]
    u, inv = np.unique(k, return_inverse=True)
    return inv.reshape(-1, 3).astype(np.int32), len(u)


def chains(L):
    """edges -> lists of points in a row"""
    nx = {}
    for i, (a, b) in enumerate(L):
        nx.setdefault(int(a), []).append((int(b), i))
        nx.setdefault(int(b), []).append((int(a), i))
    used = np.zeros(len(L), bool)
    out = []
    starts = [k for k, v in nx.items() if len(v) != 2] + list(nx)
    for s in starts:
        for b, i in nx[s]:
            if used[i]:
                continue
            c, p = [s], s
            while True:
                used[i] = True
                c.append(b)
                p, nxt = b, [(q, j) for q, j in nx[b] if not used[j]]
                if len(nx[b]) != 2 or not nxt:
                    break
                b, i = nxt[0]
            out.append(c)
    return out


class Static:
    """what does not change from picture to picture: one per player"""

    def __init__(self, player):
        a = player.a
        n0, n1, n2 = len(a["V"]), len(a["shirt_V"]), len(a["shorts_V"])
        self.n = (n0, n1, n2)
        self.F = np.concatenate([a["F"], a["shirt_F"] + n0, a["shorts_F"] + n0 + n1]).astype(np.int32)
        self.mat = np.concatenate([a["mat"], np.full(len(a["shirt_F"]), SHIRT, np.uint8), np.full(len(a["shorts_F"]), SHORTS, np.uint8)])
        self.grp = np.concatenate([a["grp"], np.full(len(a["shirt_F"]), 20, np.uint8), np.full(len(a["shorts_F"]), 21, np.uint8)])
        from body import J, JOINTS
        arms = [J[k] for k in JOINTS if any(q in k for q in ("Arm", "Hand", "Finger", "Thumb"))]
        limb = lambda g: (a[g + "_w4"] * np.isin(a[g + "_i4"], arms)).sum(1)
        A = np.zeros((n0 + n1 + n2, 5), np.float32)
        A[:n0, :4], A[:n0, 4] = a["A"], a["B"]
        for o, g in ((n0, "shirt"), (n0 + n1, "shorts")):
            m = len(a[g + "_V"])
            A[o:o + m, :3], A[o:o + m, 3], A[o:o + m, 4] = a[g + "_V"], a[g + "_e"], limb(g)
        self.A = A
        self.TE, self.nE = tri_edges(self.F)
        cs = [(c, 1) for c in chains(a["L"][a["LT"] == 1])] + [(c, 2) for c in chains(a["L"][a["LT"] == 2])]
        import kit_edges
        for o, g in ((n0, "shirt"), (n0 + n1, "shorts")):
            if len(a[g + "_F"]):
                cs += [([q + o for q in c], 3) for c in chains(kit_edges.border(a[g + "_F"]))]
        self.ci = np.concatenate([np.array(c, np.int32) for c, _ in cs])
        self.co = np.concatenate([[0], np.cumsum([len(c) for c, _ in cs])]).astype(np.int32)
        self.ct = np.array([t for _, t in cs], np.uint8)
        vm = np.zeros(n0 + n1 + n2, np.uint8)
        vm[self.F] = self.mat[:, None]
        self.cm = vm[self.ci[self.co[:-1]]]
        self.io, self.iw = a["ink_o"], a["ink_wd"]
        self.white = player.side == "w"
        self.pal, self.lines = palette(player.side), line_colours(player.side, player.kind == "prop")
        if player.kind == "prop":
            self.par, self.word, self.wh, self.wc = np.zeros(20), np.zeros((8, 8), np.float32), 1.0, 1.0
            return
        r = a["REST"]
        f = H.FACE[player.build]
        self.par = np.array([*f["visor"], *f["eye"], r[J["Neck"], 2], r[J["LowerBack"], 2], r[J["Spine1"], 2], r[J["LeftUpLeg"], 2], abs(r[J["LeftUpLeg"], 0]), r[J["LeftLeg"], 2], float(player.kind == "knight"), 0, 0], np.float64)
        self.word, self.wh, self.wc = word(player.square)


_static = {}


def static(p):
    k = id(p)
    if k not in _static:
        _static[k] = (Static(p), p)
    return _static[k][0]


# ---- lines -----------------------------------------------------------------------------------------------------------------------------
@nb.njit(cache=True, fastmath=True)
def contour(V, N, F, TE, nE, C, mat):
    """the lines where the surface turns away from the eye C -> points, normals, start of every chain, its material"""
    n = len(V)
    g = np.empty(n, np.float32)
    for i in range(n):
        g[i] = N[i, 0] * (C[0] - V[i, 0]) + N[i, 1] * (C[1] - V[i, 1]) + N[i, 2] * (C[2] - V[i, 2])
        if g[i] == 0:
            g[i] = 1e-9
    l1, l2 = np.full(nE, -1, np.int32), np.full(nE, -1, np.int32)
    ea, eb, em = np.empty(nE, np.int32), np.empty(nE, np.int32), np.zeros(nE, np.uint8)
    act = np.empty(len(F) * 2, np.int32)
    na = 0
    for t in range(len(F)):
        s0, s1, s2 = g[F[t, 0]] > 0, g[F[t, 1]] > 0, g[F[t, 2]] > 0
        if s0 == s1 and s1 == s2:
            continue
        p = q = -1
        for k in range(3):
            a, b = F[t, k], F[t, (k + 1) % 3]
            if (g[a] > 0) != (g[b] > 0):
                e = TE[t, k]
                if l1[e] < 0 and l2[e] < 0:
                    act[na] = e
                    na += 1
                    ea[e], eb[e], em[e] = a, b, mat[t]
                if p < 0:
                    p = e
                else:
                    q = e
        for x, y in ((p, q), (q, p)):
            if l1[x] < 0:
                l1[x] = y
            elif l2[x] < 0:
                l2[x] = y
    seen = np.zeros(nE, np.bool_)
    P = np.empty((na + na, 3), np.float32)
    M = np.empty((na + na, 3), np.float32)
    off = np.empty(na + 1, np.int32)
    cm = np.zeros(na + 1, np.uint8)
    off[0] = 0
    m = c = 0
    for run in range(2):
        for i in range(na):
            e = act[i]
            if seen[e] or (run == 0 and l2[e] >= 0):
                continue
            s, prev, e0 = m, -1, e
            while e >= 0 and not seen[e]:
                seen[e] = True
                a, b = ea[e], eb[e]
                t = g[a] / (g[a] - g[b])
                for k in range(3):
                    P[m, k] = V[a, k] + t * (V[b, k] - V[a, k])
                    M[m, k] = N[a, k] + t * (N[b, k] - N[a, k])
                m += 1
                nx = l1[e] if l1[e] != prev else l2[e]
                prev, e = e, nx
            if run == 1 and m - s > 2 and m < len(P):   # closed: back to the start
                P[m], M[m] = P[s], M[s]
                m += 1
            if m - s < 3:
                m = s
                continue
            cm[c] = em[e0]
            c += 1
            off[c] = m
    return P[:m], M[:m], off[:c + 1], cm[:c]


@nb.njit(cache=True, fastmath=True)
def strokes(P, M, off, typ, cw, Pm, sx, Z, OB, obj, ink, far0, far1, L, col_out, col_in, wid, seed, C):
    """3D chains -> ink.  Z: inverse depth of the finished picture, OB: object number per pixel;  ink: (h, w, 4) premultiplied, at the final size
    col_out, col_in: colour of every chain where it is an outer or an inner line
    typ: 0 contour, 1 hem or sole edge, 2 edge of a hard piece, 3 hem of cloth, 5 muscle;  cw: width of every chain
    far0, far1: step in depth (metres) from which a line begins to be, and is, an outer line"""
    H_, W_ = Z.shape
    h, w = ink.shape[:2]
    ss = W_ / w
    X = np.empty((len(P), 3), np.float32)
    for i in range(len(P)):
        x, y, z = P[i, 0], P[i, 1], P[i, 2]
        d = Pm[2, 0] * x + Pm[2, 1] * y + Pm[2, 2] * z + Pm[2, 3]
        q = 1 / d if d > .03 else 0.0
        X[i, 0] = (Pm[0, 0] * x + Pm[0, 1] * y + Pm[0, 2] * z + Pm[0, 3]) * q * sx
        X[i, 1] = (Pm[1, 0] * x + Pm[1, 1] * y + Pm[1, 2] * z + Pm[1, 3]) * q * sx
        X[i, 2] = d if d > .03 else -1.0
    f = abs(Pm[0, 0] * 0 + math.sqrt(Pm[0, 0] ** 2 + Pm[0, 1] ** 2 + Pm[0, 2] ** 2))
    cap = 4096
    q2, jw, fv, lt = np.empty((cap, 2)), np.empty(cap), np.empty(cap), np.empty(cap)
    for c in range(len(off) - 1):
        a, b = off[c], off[c + 1]
        t = typ[c]
        i = a
        while i < b:
            # a visible run
            n = 0
            gap = 0
            jump0 = jump1 = 1.0
            last = -1.0
            while i < b and n < cap - 1:
                d = X[i, 2]
                vis = False
                front = 0.0
                if d > 0:
                    x, y = X[i, 0] * ss, X[i, 1] * ss
                    px, py = int(x), int(y)
                    if -2 <= px < W_ + 2 and -2 <= py < H_ + 2:
                        lo = 1e9
                        r = 1 if ss < 1.5 else 2
                        for v in range(py - r, py + r + 1):
                            for u in range(px - r, px + r + 1):
                                if 0 <= u < W_ and 0 <= v < H_:
                                    if Z[v, u] < lo:
                                        lo = Z[v, u]
                        if lo == 1e9:
                            vis = False
                        else:
                            tol = .0040 if t != 0 else .0060
                            vis = lo <= 1 / max(d - tol, .02)
                            front = d - 1 / max(lo, 1e-6) if lo > 0 else 0.0
                face_ = 1.0
                if vis and t == 5:                      # turned away: no line
                    ex, ey, ez = C[0] - P[i, 0], C[1] - P[i, 1], C[2] - P[i, 2]
                    face_ = (ex * M[i, 0] + ey * M[i, 1] + ez * M[i, 2]) / math.sqrt(ex * ex + ey * ey + ez * ez)
                    vis = face_ > .07
                if vis:
                    if n == 0:
                        jump0 = last if i > a else -1.0
                    q2[n, 0], q2[n, 1] = X[i, 0], X[i, 1]
                    jw[n] = d
                    fv[n] = face_
                    lt[n] = M[i, 0] * L[0] + M[i, 1] * L[1] + M[i, 2] * L[2]
                    n += 1
                    gap = 0
                    i += 1
                else:
                    last = front
                    i += 1
                    if n > 0:
                        gap += 1
                        if gap > 2 or t == 0 and front > .03:
                            jump1 = front
                            break
            else:
                jump1 = -1.0
            if n < 2:
                continue
            # even spacing, then smooth
            ln = 0.0
            for k in range(1, n):
                ln += math.hypot(q2[k, 0] - q2[k - 1, 0], q2[k, 1] - q2[k - 1, 1])
            s = f * sx / jw[n // 2]                     # pixels per metre there
            unit = (s / 790) ** .55
            if ln < (9 if t == 0 else 16 if t == 5 else 4) * unit + 2:
                continue
            m = min(cap - 1, max(3, int(ln / 2.2) + 1))
            R = np.empty((m, 6))
            k, acc = 1, 0.0
            seg = math.hypot(q2[1, 0] - q2[0, 0], q2[1, 1] - q2[0, 1])
            for j in range(m):
                want = ln * j / (m - 1)
                while k < n - 1 and acc + seg < want:
                    acc += seg
                    k += 1
                    seg = math.hypot(q2[k, 0] - q2[k - 1, 0], q2[k, 1] - q2[k - 1, 1])
                u = min(1.0, max(0.0, (want - acc) / (seg + 1e-9)))
                R[j, 0] = q2[k - 1, 0] + u * (q2[k, 0] - q2[k - 1, 0])
                R[j, 1] = q2[k - 1, 1] + u * (q2[k, 1] - q2[k - 1, 1])
                R[j, 2] = jw[k - 1] + u * (jw[k] - jw[k - 1])
                R[j, 3] = lt[k - 1] + u * (lt[k] - lt[k - 1])
                R[j, 4] = 0
                R[j, 5] = fv[k - 1] + u * (fv[k] - fv[k - 1])
            closed = jump0 == -1.0 and jump1 == -1.0 and math.hypot(R[0, 0] - R[m - 1, 0], R[0, 1] - R[m - 1, 1]) < 3 and ln > 20
            for _ in range(4 if t in (0, 5) else 2):
                p0, p1 = R[0, 0], R[0, 1]
                for j in range(1, m - 1):
                    o0, o1 = R[j, 0], R[j, 1]
                    R[j, 0] = .25 * p0 + .5 * o0 + .25 * R[j + 1, 0]
                    R[j, 1] = .25 * p1 + .5 * o1 + .25 * R[j + 1, 1]
                    p0, p1 = o0, o1
            # outside or inside?
            for j in range(m):
                k0, k1 = max(0, j - 2), min(m - 1, j + 2)
                tx, ty = R[k1, 0] - R[k0, 0], R[k1, 1] - R[k0, 1]
                q = math.hypot(tx, ty) + 1e-9
                nx, ny = -ty / q, tx / q
                far = 0.0
                for r in (-1, 1):
                    e = (2.2 + 1.2 * unit) * r
                    u, v = int((R[j, 0] + nx * e) * ss), int((R[j, 1] + ny * e) * ss)
                    zz = Z[v, u] if 0 <= u < W_ and 0 <= v < H_ else 0.0
                    dd = (1 / zz if zz > 0 else 1e3) - R[j, 2]
                    other = 0 <= u < W_ and 0 <= v < H_ and OB[v, u] >= 0 and OB[v, u] != obj
                    if other and dd > 0:
                        dd = max(dd, .5)
                    far = max(far, dd)
                R[j, 4] = far
            if t == 0:
                k0 = 0
                for j in range(m):
                    k0 += R[j, 4] > .0035
                if k0 < .5 * m or ln < 16 * unit:
                    continue
            for _ in range(3):                          # the pen does not jump
                p0 = R[0, 4]
                for j in range(1, m - 1):
                    o0 = R[j, 4]
                    R[j, 4] = max(.25 * min(p0, 2.0) + .5 * min(o0, 2.0) + .25 * min(R[j + 1, 4], 2.0), 0.0)
                    p0 = o0
            tp0 = 0.0 if closed else 1.0 if jump0 < .03 else 0.0
            tp1 = 0.0 if closed else 1.0 if jump1 < .03 else 0.0
            T0 = min(ln * .5, 46 * unit)
            sd = seed + c * 1.7
            prevw = 0.0
            for j in range(m):
                want = ln * j / (m - 1)
                out = min(1.0, max(0.0, (R[j, 4] - far0) / (far1 - far0))) if t != 5 else 0.0
                if t == 0:
                    bw = wid[0] * out + wid[1] * (1 - out)
                elif t == 1:
                    bw = wid[2] * (1 - out) + wid[0] * .8 * out
                elif t == 2:
                    bw = wid[3] * (1 - out) + wid[0] * out
                elif t == 3:
                    bw = wid[2] * (1 - out) + wid[0] * .85 * out
                else:
                    bw = wid[5]
                bw *= cw[c]
                k = 1.0
                if t == 5:
                    q = want / ln
                    k = (min(1.0, q / .36) * min(1.0, (1 - q) / .46)) ** .72 * min(1.0, (R[j, 5] - .05) / .36) ** .8
                if tp0 > 0 and t != 5:
                    k *= min(1.0, (want + .4) / T0) ** .62
                if tp1 > 0 and t != 5:
                    k *= min(1.0, (ln - want + .4) / T0) ** .62
                k *= 1 - .34 * min(1.0, max(-1.0, R[j, 3]))
                k *= 1 + .10 * math.sin(want * .045 / unit + sd) + .06 * math.sin(want * .013 / unit + 2.1 * sd)
                rad = max(.5 * bw * unit * k, .34 if t != 5 else .10)
                if j > 0:
                    x0, y0, x1, y1 = R[j - 1, 0], R[j - 1, 1], R[j, 0], R[j, 1]
                    r0, r1 = prevw, rad
                    rm = max(r0, r1) + 1
                    ex, ey = x1 - x0, y1 - y0
                    l2 = ex * ex + ey * ey + 1e-9
                    cr, cg, cb = col_in[c, 0] + out * (col_out[c, 0] - col_in[c, 0]), col_in[c, 1] + out * (col_out[c, 1] - col_in[c, 1]), col_in[c, 2] + out * (col_out[c, 2] - col_in[c, 2])
                    for v in range(max(0, int(min(y0, y1) - rm)), min(h, int(max(y0, y1) + rm) + 1)):
                        for u in range(max(0, int(min(x0, x1) - rm)), min(w, int(max(x0, x1) + rm) + 1)):
                            q = ((u + .5 - x0) * ex + (v + .5 - y0) * ey) / l2
                            q = 0.0 if q < 0 else 1.0 if q > 1 else q
                            d = math.hypot(u + .5 - x0 - q * ex, v + .5 - y0 - q * ey)
                            cov = r0 + q * (r1 - r0) + .5 - d
                            cov = min(1.0, max(0.0, cov))
                            if cov > ink[v, u, 3]:
                                ink[v, u, 0], ink[v, u, 1], ink[v, u, 2], ink[v, u, 3] = cr * cov, cg * cov, cb * cov, cov
                prevw = rad


@nb.njit(cache=True, fastmath=True)
def valleys(D, E, sig, hi, lo, lim):
    """dark creases of a smooth picture D (cosine between surface and eye): thin lines, joined to chains.   E: distance to the nearest drawn line
    -> points x, y, strength; start of every chain"""
    h, w = D.shape
    R = np.zeros((h, w), np.float32)
    TX, TY = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    q = sig * sig
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if E[y, x] < lim:
                continue
            c = D[y, x]
            a, b = (D[y, x + 1] - 2 * c + D[y, x - 1]) * q, (D[y + 1, x] - 2 * c + D[y - 1, x]) * q
            m = (D[y + 1, x + 1] - D[y + 1, x - 1] - D[y - 1, x + 1] + D[y - 1, x - 1]) * .25 * q
            t = math.sqrt((a - b) ** 2 * .25 + m * m)
            l = (a + b) * .5 + t
            if l < lo:
                continue
            ex, ey = (m, l - a) if abs(l - a) > abs(l - b) else (l - b, m)              # across the crease
            n = math.hypot(ex, ey)
            if n < 1e-9:
                ex, ey = (1.0, 0.0) if a > b else (0.0, 1.0)
            else:
                ex, ey = ex / n, ey / n
            d1 = _bil(D, x + ex, y + ey)
            d2 = _bil(D, x - ex, y - ey)
            if c <= d1 and c <= d2:
                R[y, x], TX[y, x], TY[y, x] = l, -ey, ex
    seen = np.zeros((h, w), np.bool_)
    cap = 200000
    P = np.empty((cap, 3), np.float32)
    off = np.zeros(6000, np.int32)
    m = c = 0
    bufx, bufy = np.empty(6000, np.int32), np.empty(6000, np.int32)
    for y0 in range(1, h - 1):
        for x0 in range(1, w - 1):
            if R[y0, x0] < hi or seen[y0, x0] or c >= 5998 or m > cap - 7000:
                continue
            na = nb_ = 0
            for way in (1, -1):
                x, y = x0, y0
                dx, dy = TX[y, x] * way, TY[y, x] * way
                k = 0
                while k < 2900:
                    seen[y, x] = True
                    best, bx, by = -1.0, -1, -1
                    for v in range(-2, 3):
                        for u in range(-2, 3):
                            if u == 0 and v == 0:
                                continue
                            X, Y = x + u, y + v
                            if X < 1 or Y < 1 or X >= w - 1 or Y >= h - 1 or seen[Y, X] or R[Y, X] < lo:
                                continue
                            n = math.hypot(u, v)
                            al = (u * dx + v * dy) / n
                            if al < .55:
                                continue
                            sc = al * 1.5 - .28 * n + min(R[Y, X], .4)
                            if sc > best:
                                best, bx, by = sc, X, Y
                    if bx < 0:
                        break
                    # points beside the line are used up as well
                    for v in range(-1, 2):
                        for u in range(-1, 2):
                            seen[y + v, x + u] = True
                    nx, ny = TX[by, bx], TY[by, bx]
                    if nx * dx + ny * dy < 0:
                        nx, ny = -nx, -ny
                    dx, dy = .5 * dx + .5 * nx, .5 * dy + .5 * ny
                    n = math.hypot(dx, dy) + 1e-9
                    dx, dy = dx / n, dy / n
                    x, y = bx, by
                    if way == 1:
                        bufx[2999 + k + 1], bufy[2999 + k + 1] = x, y
                        na += 1
                    else:
                        bufx[2999 - k - 1], bufy[2999 - k - 1] = x, y
                        nb_ += 1
                    k += 1
            bufx[2999], bufy[2999] = x0, y0
            n = na + nb_ + 1
            for i in range(n):
                X, Y = bufx[2999 - nb_ + i], bufy[2999 - nb_ + i]
                P[m, 0], P[m, 1], P[m, 2] = X + .5, Y + .5, R[Y, X]
                m += 1
            c += 1
            off[c] = m
    return P[:m], off[:c + 1]


@nb.njit(cache=True, fastmath=True)
def pen(P, off, ox, oy, ink, wid, unit, shortest, top, col, seed):
    """creases -> strokes: thick where the crease is deep, thin at both ends"""
    h, w = ink.shape[:2]
    for c in range(len(off) - 1):
        a, b = off[c], off[c + 1]
        n = b - a
        if n < 4:
            continue
        Q = P[a:b].copy()
        for _ in range(8):
            p0, p1, p2 = Q[0, 0], Q[0, 1], Q[0, 2]
            for j in range(1, n - 1):
                o0, o1, o2 = Q[j, 0], Q[j, 1], Q[j, 2]
                Q[j, 0], Q[j, 1], Q[j, 2] = .25 * p0 + .5 * o0 + .25 * Q[j + 1, 0], .25 * p1 + .5 * o1 + .25 * Q[j + 1, 1], .25 * p2 + .5 * o2 + .25 * Q[j + 1, 2]
                p0, p1, p2 = o0, o1, o2
        ln = 0.0
        for j in range(1, n):
            ln += math.hypot(Q[j, 0] - Q[j - 1, 0], Q[j, 1] - Q[j - 1, 1])
        if ln < shortest * unit:
            continue
        s = 0.0
        prev = 0.0
        for j in range(n):
            if j > 0:
                s += math.hypot(Q[j, 0] - Q[j - 1, 0], Q[j, 1] - Q[j - 1, 1])
            u = s / ln
            k = min(1.0, Q[j, 2] / top) ** .7
            tp = (min(1.0, u / .30) * min(1.0, (1 - u) / .42)) ** .75
            r = .5 * wid * unit * (.30 + .95 * k) * tp * (1 + .10 * math.sin(s * .05 + seed + c))
            if j > 0 and max(r, prev) > .12:
                x0, y0, x1, y1 = Q[j - 1, 0] + ox, Q[j - 1, 1] + oy, Q[j, 0] + ox, Q[j, 1] + oy
                rm = max(prev, r) + 1
                ex, ey = x1 - x0, y1 - y0
                l2 = ex * ex + ey * ey + 1e-9
                for v in range(max(0, int(min(y0, y1) - rm)), min(h, int(max(y0, y1) + rm) + 1)):
                    for q in range(max(0, int(min(x0, x1) - rm)), min(w, int(max(x0, x1) + rm) + 1)):
                        t = ((q + .5 - x0) * ex + (v + .5 - y0) * ey) / l2
                        t = 0.0 if t < 0 else 1.0 if t > 1 else t
                        d = math.hypot(q + .5 - x0 - t * ex, v + .5 - y0 - t * ey)
                        cov = min(1.0, max(0.0, prev + t * (r - prev) + .5 - d))
                        if cov > ink[v, q, 3]:
                            ink[v, q, 0], ink[v, q, 1], ink[v, q, 2], ink[v, q, 3] = col[0] * cov, col[1] * cov, col[2] * cov, cov
            prev = r


# groups of parts, size of the creases in metres, strength at which a line starts and ends, strength of a full line, shortest line, width
FOLDS = (((20,), .0080, .050, .018, .26, 40, 1.0), ((21,), .0085, .050, .018, .26, 40, 1.0), ((0, 1, 2, 3, 4), .0065, .055, .026, .30, 28, .80), ((5, 6), .0065, .070, .035, .32, 34, .8), ((11,), .0050, .055, .024, .26, 24, 1.0))


def folds(nv, grp, oid, k, s, unit, ppm, ink, wid, col, w, h):
    """creases of cloth and muscles of player k, group by group"""
    m = oid == k
    if not m.any():
        return
    ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
    y0, y1, x0, x1 = max(0, ys[0] - 4), min(h, ys[-1] + 5), max(0, xs[0] - 4), min(w, xs[-1] + 5)
    D0, G, M, K = nv[y0:y1, x0:x1], grp[y0:y1, x0:x1], m[y0:y1, x0:x1], ink[y0:y1, x0:x1, 3]
    for gs, sg, hi, lo, top, short, wd in FOLDS:
        if gs == (11,) and not s.par[17]:               # turned heads have their edges
            continue
        q = (M & np.isin(G, gs)).astype(np.float32)
        if q.sum() < 60:
            continue
        sig = max(1.1, sg * ppm)
        a = cv2.GaussianBlur(q, (0, 0), sig)
        D = cv2.GaussianBlur(D0 * q, (0, 0), sig) / np.maximum(a, 1e-3)
        E = cv2.distanceTransform(((q > 0) & (K < .4)).astype(np.uint8), cv2.DIST_L2, 3)
        P, off = valleys(D.astype(np.float32), E, sig, hi, lo, max(2.0, .75 * sig))
        pen(P, off, x0, y0, ink, wid * wd, unit, short, top, col, 1.3 * k)


# ---- colour ----------------------------------------------------------------------------------------------------------------------------
@nb.njit(cache=True, fastmath=True, inline="always")
def _bil(A, u, v):
    if u < 0 or v < 0 or u >= A.shape[1] - 1 or v >= A.shape[0] - 1:
        return 0.0
    i, j = int(u), int(v)
    f, g = u - i, v - j
    return (A[j, i] * (1 - f) + A[j, i + 1] * f) * (1 - g) + (A[j + 1, i] * (1 - f) + A[j + 1, i + 1] * f) * g


@nb.njit(cache=True, fastmath=True, inline="always")
def _line(x, x0, y0, x1, y1, x2, y2, x3, y3, x4, y4):
    if x < x1:
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    if x < x2:
        return y1 + (y2 - y1) * (x - x1) / (x2 - x1)
    if x < x3:
        return y2 + (y3 - y2) * (x - x2) / (x3 - x2)
    return y3 + (y4 - y3) * (x - x3) / (x4 - x3)


@nb.njit(cache=True, fastmath=True, inline="always")
def face(par, x, y, z, op, lx, ly):
    """visor and eyes on the head: 0 nothing, 1 visor, 2 eye, 3 bright part of the eye, 4 pupil line;  and the distance to the visor's edge in metres"""
    zc, hh, ang, slant, drop, brow, ex, ez, el, eh, tilt = par[0], par[1], par[2], par[3], par[4], par[5], par[6], par[7], par[8], par[9], par[10]
    r = math.hypot(x, y)
    if y <= -.02 or r < .03 or hh <= 0:
        return 0, 1.0
    a = math.atan2(x, y)
    u = a * .125
    U = ang * math.pi / 180 * .125
    k = abs(u) / U
    if k >= 1.1 or abs(z - zc) > 2.2 * hh + .03:
        return 0, 1.0
    mid = zc + slant * u
    # the brow comes down to the middle like a frown, the cheek line drops to a point: straight cuts, no curves
    top = _line(k, 0.0, .52 - brow / hh, .16, .60, .52, 1.0, .86, .82, 1.0, .30)
    low = -_line(k, 0.0, .66 + drop / hh, .35, .74, .72, .84, .90, .70, 1.0, -.20)
    if brow == 0:                                       # an embrasure under the ledge: one straight, dark slit, cut off slantwise at the sides
        top = 1.0
        low = -_line(k, 0.0, .80, .40, .82, .70, .87, .88, .90, 1.0, -1.0)
    top, low = mid + hh * top, mid + hh * low
    d = min(min(top - z, z - low), (1 - k) * U * 1.1)
    if d <= 0:
        return 0, -d
    s = 1.0 if u > 0 else -1.0
    t = tilt * math.pi / 180
    px, pz = (u - s * ex) * s, z - ez - slant * u
    ca, sa = math.cos(t), math.sin(t)
    p, q = (px * ca - pz * sa) / el, (px * sa + pz * ca) / eh
    p, q = (px * ca + pz * sa) / el, (-px * sa + pz * ca) / eh
    if abs(p) < 1:
        o = max(op, .04)
        up = _line(p, -1.0, -.10, -.35, .42, .40, .74, .78, .62, 1.0, .10) * (o if o < 1 else .5 + .5 * o)
        dn = _line(p, -1.0, -.10, -.55, -.62, .10, -.80, .62, -.44, 1.0, .10) * o
        if dn < q < up:
            m = min((up - q), (q - dn)) * eh
            e = min(m, (1 - abs(p)) * el * .55)
            c = math.hypot((p - .02 - lx * .45) * el, (q + .04 - ly * .30) * eh)
            if c < .0062 * min(1.0, o + .2):
                return 4, d                             # a small dark point: where he looks
            return (3 if e > .0026 else 2), d
    return 1, d


@nb.njit(cache=True, fastmath=True, inline="always")
def horse_eye(par, x, y, z, op):
    if abs(x) < .040:
        return 0, 1.0
    ca, sa = .82, .57
    u, v = (y - par[6]) * ca - (z - par[7]) * sa, (y - par[6]) * sa + (z - par[7]) * ca
    p, q = u / par[8], v / par[9]
    o = max(op, .04)
    if abs(p) < 1:
        up, dn = (1 - p * p) * (.80 - .25 * p) * min(o, 1.1), -(1 - p * p) * .70 * o
        if dn < q < up:
            c = math.hypot((p - .05) * par[8], (q - .02) * par[9])
            if c < .0050:
                return 4, .01
            return (3 if min(up - q, q - dn) * par[9] > .0024 else 2), .01
    e = abs(u / (1.46 * par[8])) ** 1.5 + abs((v - .0010) / (1.55 * par[9])) ** 1.5
    if e < 1:
        return 1, (1 - e) * .012
    return 0, (e - 1) * .01


@nb.njit(cache=True, fastmath=True, parallel=True)
def tones(I, S, F, NS, A, mat, own, SM, SP, Lk, V, out, oid, bk):
    """light (0) or shade (1), the raw decision for every pixel"""
    H_, W_ = I.shape
    for y in nb.prange(H_):
        for x in range(W_):
            t = I[y, x]
            if t < 0:
                continue
            i0, i1, i2 = F[t, 0], F[t, 1], F[t, 2]
            px, py = x + .5, y + .5
            x0, y0, w0, x1, y1, w1, x2, y2, w2 = S[i0, 0], S[i0, 1], S[i0, 2], S[i1, 0], S[i1, 1], S[i1, 2], S[i2, 0], S[i2, 1], S[i2, 2]
            ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            b0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / ar / w0
            b1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / ar / w1
            b2 = ((x0 - px) * (y1 - py) - (x1 - px) * (y0 - py)) / ar / w2
            q = 1 / (b0 + b1 + b2)
            b0, b1, b2 = b0 * q, b1 * q, b2 * q
            nx, ny, nz = (b0 * NS[i0, 0] + b1 * NS[i1, 0] + b2 * NS[i2, 0]), (b0 * NS[i0, 1] + b1 * NS[i1, 1] + b2 * NS[i2, 1]), (b0 * NS[i0, 2] + b1 * NS[i1, 2] + b2 * NS[i2, 2])
            q = 1 / (math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9)
            nx, ny, nz = nx * q, ny * q, nz * q
            m = mat[t]
            back = ar > 0 and (m == SHIRT or m == SHORTS)
            oid[y, x] = own[t]
            if back:
                out[y, x] = 1.0
                bk[y, x] = 1
                continue
            nl = nx * Lk[0] + ny * Lk[1] + nz * Lk[2]
            if m == SKIN or m == SOCK or m == GLOVE:    # the shade bends round the muscles
                nl += .34 * (b0 * A[i0, 4] + b1 * A[i1, 4] + b2 * A[i2, 4])
            if nl < .20:
                out[y, x] = 1.0
                continue
            wx, wy, wz = b0 * V[i0, 0] + b1 * V[i1, 0] + b2 * V[i2, 0], b0 * V[i0, 1] + b1 * V[i1, 1] + b2 * V[i2, 1], b0 * V[i0, 2] + b1 * V[i1, 2] + b2 * V[i2, 2]
            e = .012
            qx, qy, qz = wx + nx * e, wy + ny * e, wz + nz * e
            u, v = SP[0, 0] * qx + SP[0, 1] * qy + SP[0, 2] * qz + SP[0, 3], SP[1, 0] * qx + SP[1, 1] * qy + SP[1, 2] * qz + SP[1, 3]
            d = SP[2, 0] * qx + SP[2, 1] * qy + SP[2, 2] * qz + SP[2, 3]
            c = 0
            for j in range(-1, 2):
                for i in range(-1, 2):
                    ii, jj = int(u + i * .9), int(v + j * .9)
                    if 0 <= ii < SM.shape[1] and 0 <= jj < SM.shape[0] and SM[jj, ii] > d + .014:
                        c += 1
            out[y, x] = c / 9


def tidy(T, oid, bk, n, ppm):
    """clean edges: round off everything smaller than a few millimetres.  T: raw tone, bk: inside of the cloth, ppm: pixels per metre for every player"""
    for k in range(n):
        m = oid == k
        ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
        if not len(ys):
            continue
        g = int(max(3, .02 * ppm[k])) + 2
        y0, y1, x0, x1 = max(0, ys[0] - g), ys[-1] + g, max(0, xs[0] - g), xs[-1] + g
        q = m[y0:y1, x0:x1].astype(np.float32)
        s = max(1.2, .0058 * ppm[k])
        a = cv2.GaussianBlur(T[y0:y1, x0:x1] * q, (0, 0), s) / np.maximum(cv2.GaussianBlur(q, (0, 0), s), 1e-3)
        T[y0:y1, x0:x1][q > 0] = a[q > 0]
        # specks where cloth crosses itself are no inside
        c = bk[y0:y1, x0:x1] * m[y0:y1, x0:x1]
        if c.any():
            f = max(1, int(.004 * ppm[k]))
            d = cv2.resize(c, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA) if f > 1 else c
            r = max(3, int(.030 * ppm[k] / f)) | 1
            d = cv2.morphologyEx(d, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
            d = cv2.dilate(d, np.ones((3, 3), np.uint8))
            e = cv2.resize(d, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_NEAREST)
            bk[y0:y1, x0:x1][q > 0] = (c * e)[q > 0]
    return T


@nb.njit(cache=True, fastmath=True, parallel=True)
def shade(I, S, F, N, NS, A, mat, own, PAL, WHITE, PARS, WORD, WSZ, RAW, BK, Lk, Lr, C, V, FACES, col, tone, spec, eye, nrm, rimc, nvw, grp, GR):
    """every pixel of the big picture: which colour of which material"""
    H_, W_ = I.shape
    for y in nb.prange(H_):
        for x in range(W_):
            t = I[y, x]
            if t < 0:
                continue
            i0, i1, i2 = F[t, 0], F[t, 1], F[t, 2]
            px, py = x + .5, y + .5
            x0, y0, w0, x1, y1, w1, x2, y2, w2 = S[i0, 0], S[i0, 1], S[i0, 2], S[i1, 0], S[i1, 1], S[i1, 2], S[i2, 0], S[i2, 1], S[i2, 2]
            ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            b0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / ar / w0
            b1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / ar / w1
            b2 = ((x0 - px) * (y1 - py) - (x1 - px) * (y0 - py)) / ar / w2
            q = 1 / (b0 + b1 + b2)
            b0, b1, b2 = b0 * q, b1 * q, b2 * q
            nx, ny, nz = (b0 * NS[i0, 0] + b1 * NS[i1, 0] + b2 * NS[i2, 0]), (b0 * NS[i0, 1] + b1 * NS[i1, 1] + b2 * NS[i2, 1]), (b0 * NS[i0, 2] + b1 * NS[i1, 2] + b2 * NS[i2, 2])
            q = 1 / (math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9)
            nx, ny, nz = nx * q, ny * q, nz * q
            wx, wy, wz = b0 * V[i0, 0] + b1 * V[i1, 0] + b2 * V[i2, 0], b0 * V[i0, 1] + b1 * V[i1, 1] + b2 * V[i2, 1], b0 * V[i0, 2] + b1 * V[i1, 2] + b2 * V[i2, 2]
            ex, ey, ez = C[0] - wx, C[1] - wy, C[2] - wz
            q = 1 / math.sqrt(ex * ex + ey * ey + ez * ez)
            ex, ey, ez = ex * q, ey * q, ez * q
            m = mat[t]
            o = own[t]
            back = ar > 0                               # seen from the inside (y runs down in the picture)
            nv = nx * ex + ny * ey + nz * ez
            if back and m in (SHIRT, SHORTS):
                nx, ny, nz, nv = -nx, -ny, -nz, -nv
            qx, qy, qz = b0 * N[i0, 0] + b1 * N[i1, 0] + b2 * N[i2, 0], b0 * N[i0, 1] + b1 * N[i1, 1] + b2 * N[i2, 1], b0 * N[i0, 2] + b1 * N[i1, 2] + b2 * N[i2, 2]
            nvw[y, x] = abs(qx * ex + qy * ey + qz * ez) / (math.sqrt(qx * qx + qy * qy + qz * qz) + 1e-9)
            GR[y, x] = grp[t]
            a0, a1, a2 = b0 * A[i0, 0] + b1 * A[i1, 0] + b2 * A[i2, 0], b0 * A[i0, 1] + b1 * A[i1, 1] + b2 * A[i2, 1], b0 * A[i0, 2] + b1 * A[i1, 2] + b2 * A[i2, 2]
            a3, a4 = b0 * A[i0, 3] + b1 * A[i1, 3] + b2 * A[i2, 3], b0 * A[i0, 4] + b1 * A[i1, 4] + b2 * A[i2, 4]
            P = PARS[o]
            tn = 1 if RAW[y, x] > .5 else 0
            if m == SHIRT or m == SHORTS:
                back = BK[y, x] > 0
                if back:
                    tn = 2
            glow = 0
            mm = m
            cr, cg, cb = 0.0, 0.0, 0.0
            pal = PAL[o]
            use = -1
            if m == HEAD:
                if P[17] > 0:
                    fc, dv = horse_eye(P, a0, a1, a2, FACES[o, 0])
                else:
                    fc, dv = face(P, a0, a1, a2, FACES[o, 0], FACES[o, 1], FACES[o, 2])
                if fc >= 1:
                    use = 1
                    cr, cg, cb = .020, .028, .060
                    if fc == 1 and dv < .0042 and not WHITE[o] and (P[5] > 0 or a2 < P[0] + P[1] - .006):
                        cr, cg, cb = .62, .70, .84     # the edge of the visor on black
                    if fc >= 2:
                        glow = fc
                elif WHITE[o] and dv < .0030:
                    use = 1
                    cr, cg, cb = .04, .055, .11
            elif m == SHIRT and not (back):
                blue = False
                zb = P[13] + .012                       # the band runs over the chest
                rows, sq = 3, .0265
                if a4 < .42 and a1 > -.012 and zb - .5 * rows * sq < a2 < zb + .5 * rows * sq:
                    u = math.atan2(a0, a1 + .02) * .150 / sq
                    ro = int(math.floor((a2 - zb) / sq + .5 * rows))
                    blue = (int(math.floor(u)) + ro) % 2 == 0
                if a4 > .5 and .006 < a3 < .019:
                    blue = True
                if a4 < .5 and a2 > P[11] - .14 and a3 < .013:
                    blue = True
                if a1 < -.005 and a4 < .45:             # the square he stands on
                    hh = WSZ[o, 1]
                    zc = P[13] + .012
                    u, v = (a0 / WSZ[o, 0] + .5), (zc + WSZ[o, 2] - a2) / hh     # seen from behind his left is on the left
                    if 0 < u < 1 and 0 < v < 1:
                        W = WORD[o]
                        if _bil(W, u * (W.shape[1] - 1), v * (W.shape[0] - 1)) > .5:
                            blue = True
                if blue:
                    use = 0
                    if WHITE[o]:
                        cr, cg, cb = (.122, .361, 1.0) if tn == 0 else (.071, .220, .722) if tn == 1 else (.04, .12, .43)
                    else:
                        cr, cg, cb = (.93, .96, 1.0) if tn == 0 else (.56, .63, .76) if tn == 1 else (.30, .35, .45)
            elif m == SHORTS and not back:
                s = abs(a0) - P[15]
                if a3 < .012 and a2 < P[14]:
                    use = 0
                    cr, cg, cb = (.98, .99, 1.0) if tn == 0 else (.62, .70, .88) if tn == 1 else (.4, .45, .6)
                    if not WHITE[o]:
                        cr, cg, cb = (.93, .96, 1.0) if tn == 0 else (.56, .63, .76) if tn == 1 else (.30, .35, .45)
            elif m == SOCK:
                if .012 < a3 < .021 or .027 < a3 < .036:
                    use = 0
                    if WHITE[o]:
                        cr, cg, cb = (.122, .361, 1.0) if tn == 0 else (.071, .220, .722)
                    else:
                        cr, cg, cb = (.93, .96, 1.0) if tn == 0 else (.56, .63, .76)
            elif m == GLOW:
                glow = 2 if a0 < -.5 and WHITE[o] else 3
            elif m == CHECK:
                k = ACCENT if (int(math.floor(a0 / .0165 + 1e-4)) + int(math.floor(a1 / .0165 + 1e-4))) % 2 == 0 else METAL
                use = 0
                cr, cg, cb = pal[k, tn, 0], pal[k, tn, 1], pal[k, tn, 2]
            elif m == GRIP:                             # a band of small chess squares, like on the shirt
                if .138 < a1 < .186 and (int(math.floor((a1 - .138) / .024)) + int(math.floor(a0 / .7854))) % 2 == 0:
                    use = 0
                    cr, cg, cb = pal[ACCENT, tn, 0], pal[ACCENT, tn, 1], pal[ACCENT, tn, 2]
            elif m == BOOT:
                # chess squares on the outside of the heel, laces over the instep
                if a3 > -9:
                    if a0 < .30 and a2 < .30 and a2 > .10:
                        u, v = int(math.floor(a0 / .052)), int(math.floor(a2 / .052))
                        if (u + v) % 2 == 0:
                            use = 0
                            cr, cg, cb = (.97, .98, 1.0) if tn == 0 else (.62, .70, .88)
                    g = (a0 - .30) / .034
                    if .30 < a0 < .56 and abs(a1) < .075 and a2 > .16 and g - math.floor(g) < .30:
                        use = 0
                        cr, cg, cb = (.97, .98, 1.0) if tn == 0 else (.62, .70, .88)
            if use < 0:
                cr, cg, cb = pal[mm, tn, 0], pal[mm, tn, 1], pal[mm, tn, 2]
            # hard highlights on what is polished
            sp = 0.0
            if m in (SKIN, HEAD, BOOT, SOLE, METAL, ACCENT, PAWN, GRIP) and use != 1 and tn == 0:
                hx, hy, hz = Lk[0] + ex, Lk[1] + ey, Lk[2] + ez
                q = 1 / math.sqrt(hx * hx + hy * hy + hz * hz)
                nh = (nx * hx + ny * hy + nz * hz) * q
                if WHITE[o]:
                    sp = 1.0 if nh > (.988 if m not in (HEAD, METAL, GRIP) else .991 if m == HEAD else .984) else 0.0
                else:
                    sp = 1.0 if nh > .955 else .38 if nh > .915 else 0.0
            if sp > 0:
                cr, cg, cb = cr + sp * (pal[mm, 3, 0] - cr), cg + sp * (pal[mm, 3, 1] - cg), cb + sp * (pal[mm, 3, 2] - cb)
            col[y, x, 0], col[y, x, 1], col[y, x, 2] = cr, cg, cb
            tone[y, x] = tn
            spec[y, x] = sp
            eye[y, x] = glow
            nrm[y, x, 0], nrm[y, x, 1], nrm[y, x, 2] = nx, ny, nz
            rimc[y, x] = nx * Lr[0] + ny * Lr[1] + nz * Lr[2]


@nb.njit(cache=True, fastmath=True, parallel=True)
def rimlight(Z, OB, rimc, M, dx, dy, px, thick, out):
    """a band of light of even width along the outlines that face the light behind"""
    H_, W_ = Z.shape
    for y in nb.prange(H_):
        for x in range(W_):
            z = Z[y, x]
            if z <= 0 or rimc[y, x] < .06 or M[y, x]:
                continue
            w = min(max(px * z, 2.0), 60.0) * thick     # pixels
            u, v = int(x + dx * w), int(y + dy * w)
            f = 0.0
            if 0 <= u < W_ and 0 <= v < H_:
                f = Z[v, u]
            if f <= 0 or 1 / f > 1 / z + .10:
                out[y, x] = 1.0


@nb.njit(cache=True, fastmath=True, parallel=True)
def velocity(I, S, F, D, out):
    H_, W_ = I.shape
    for y in nb.prange(H_):
        for x in range(W_):
            t = I[y, x]
            if t >= 0:
                a, b, c = F[t, 0], F[t, 1], F[t, 2]
                out[y, x, 0], out[y, x, 1] = (D[a, 0] + D[b, 0] + D[c, 0]) / 3, (D[a, 1] + D[b, 1] + D[c, 1]) / 3


@nb.njit(cache=True, fastmath=True)
def soften(N, F, k):
    """mean of the normals of the neighbours, k times"""
    A = N.copy()
    for _ in range(k):
        B = A.copy()
        for t in range(len(F)):
            a, b, c = F[t, 0], F[t, 1], F[t, 2]
            for q in range(3):
                s = A[a, q] + A[b, q] + A[c, q]
                B[a, q] += s
                B[b, q] += s
                B[c, q] += s
        for i in range(len(B)):
            q = 1 / (math.sqrt(B[i, 0] ** 2 + B[i, 1] ** 2 + B[i, 2] ** 2) + 1e-12)
            A[i, 0], A[i, 1], A[i, 2] = B[i, 0] * q, B[i, 1] * q, B[i, 2] * q
    return A


def eye_point(P):
    """camera centre of P = K [R | t]"""
    return -np.linalg.solve(P[:, :3], P[:, 3])


LIGHT = dict(key=(-.55, .35, .85), rim=(.7, -.75, .35), rim_color=(.25, .55, 1.0))


def norm(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def render(players, P, light=None, size=(1080, 1920), scale=1.0, ss=2, eyes=None, hide=None, lines=1.0, detail=1.0, prev=None, want_velocity=False):
    """players: [(baked, frame)], frame may be a fraction or an explicit (R, root)
    eyes: one (open, look x, look y) or None per player;  hide: one joint name ("LeftLeg": from the knee down, "LeftUpLeg": from the hip), a tuple of names or None per player
    prev: P of the picture before, for the velocity"""
    light = {**LIGHT, **(light or {})}
    Lk, Lr = norm(light["key"]), norm(light["rim"])
    P = np.asarray(P, float)
    w, h = int(round(size[0] * scale)), int(round(size[1] * scale))
    Wb, Hb = w * ss, h * ss
    C = eye_point(P)
    Vs, Fs, Ns, NSs, As, mats, owns, sts, offs, inks, gone = [], [], [], [], [], [], [], [], [0], [], []
    for k, (b, i) in enumerate(players):
        s = static(b.player)
        q = b.at(i)
        parts = [q["skin"], q["shirt"], q["shorts"]]
        inks.append((q["ink"].astype(np.float32), q["inkn"].astype(np.float32)))
        V = np.concatenate(parts).astype(np.float32)
        N = RA.normals(V, s.F)
        NS = N.copy()
        n0, n1, n2 = s.n
        t0 = len(b.player.a["F"])
        t1 = t0 + len(b.player.a["shirt_F"])
        NS[n0:] = soften(N[n0:], s.F[t0:] - n0, 5)
        NS[:n0] = soften(N[:n0], s.F[:t0][(s.mat[:t0] == SKIN) | (s.mat[:t0] == SOCK) | (s.mat[:t0] == GLOVE) | ((s.mat[:t0] == HEAD) & (s.par[17] > 0))], 5)
        Vs.append(V), Ns.append(N), NSs.append(NS), As.append(s.A)
        f = s.F
        gone.append(b.player.hidden(hide[k]) if hide is not None and k < len(hide) and hide[k] else None)
        if gone[k]:                                     # left out: triangles without area
            m = gone[k][0][f].any(1)
            f = np.where(m[:, None], f[:, :1], f)
        Fs.append(f + offs[-1]), mats.append(s.mat), owns.append(np.full(len(s.F), k, np.int32)), sts.append(s)
        offs.append(offs[-1] + len(V))
    V, F, N, NS, A = np.concatenate(Vs), np.concatenate(Fs).astype(np.int32), np.concatenate(Ns), np.concatenate(NSs), np.concatenate(As)
    mat, own = np.concatenate(mats), np.concatenate(owns)
    S = project(V, P, scale * ss, scale * ss)
    Z, I = np.zeros((Hb, Wb), np.float32), np.full((Hb, Wb), -1, np.int32)
    raster(S, F, Z, I)
    # shadow map of the floodlight, straight rays
    seen = np.unique(own[np.unique(I[I >= 0])]) if (I >= 0).any() else np.array([], int)
    pts = np.concatenate([Vs[k] for k in range(len(Vs))])
    a = norm(np.cross(Lk, (0, 0, 1.0) if abs(Lk[2]) < .95 else (1.0, 0, 0)))
    b_ = np.cross(Lk, a)
    u, v = pts @ a, pts @ b_
    span = max(u.max() - u.min(), v.max() - v.min()) + .05
    n = int(min(3000, max(900, span / .0016)))
    k_ = n / span
    SP = np.stack([np.append(a * k_, -u.min() * k_ + 8), np.append(b_ * k_, -v.min() * k_ + 8), np.append(Lk, 100.0)])
    SS = np.stack([pts @ SP[0, :3] + SP[0, 3], pts @ SP[1, :3] + SP[1, 3], 1 / (pts @ Lk + 100.0)], 1).astype(np.float32)
    SM, SI = np.zeros((n + 16, n + 16), np.float32), np.full((n + 16, n + 16), -1, np.int32)
    _ortho(SS, F, SM)
    # light and shade, with clean edges
    focal = np.linalg.norm(P[0, :3])
    dep = [max(.05, float(np.median(Vs[k] @ P[2, :3] + P[2, 3]))) for k in range(len(Vs))]
    ppm = np.array([focal * scale / d for d in dep])
    raw, oid, bk = np.zeros((Hb, Wb), np.float32), np.full((Hb, Wb), -1, np.int32), np.zeros((Hb, Wb), np.uint8)
    tones(I, S, F, NS, A, mat, own, SM, SP, Lk, V, raw, oid, bk)
    raw = tidy(raw, oid, bk, len(sts), ppm * ss)
    # colour
    col, tone, spec = np.zeros((Hb, Wb, 3), np.float32), np.zeros((Hb, Wb), np.uint8), np.zeros((Hb, Wb), np.float32)
    eye, nrm, rimc = np.zeros((Hb, Wb), np.uint8), np.zeros((Hb, Wb, 3), np.float32), np.zeros((Hb, Wb), np.float32)
    nvw, GR = np.zeros((Hb, Wb), np.float32), np.full((Hb, Wb), 255, np.uint8)
    wsz = np.zeros((len(players), 3))
    for k, s in enumerate(sts):
        cap = .118 * s.par[13] + .045                   # height of the figures: a big man wears big ones
        wsz[k] = cap * s.wh * s.word.shape[1] / s.word.shape[0], cap * s.wh, cap * s.wc
    WORD = np.zeros((len(sts), 440, 700), np.float32)
    for k, s in enumerate(sts):
        WORD[k] = cv2.resize(s.word, (700, 440), interpolation=cv2.INTER_AREA)
    FACES = np.array([(eyes[k] if eyes is not None and k < len(eyes) and eyes[k] else (1.0, 0, 0)) for k in range(len(players))], np.float64)
    PARS = np.stack([s.par for s in sts])
    for k in range(len(sts)):                           # far away the eyes grow, or they would be lost
        g = 1 + .55 * min(1.0, max(0.0, (430 - ppm[k] / scale) / 300))
        PARS[k, 9] *= g
        PARS[k, 8] *= 1 + .35 * (g - 1)
    shade(I, S, F, N, NS, A, mat, own, np.stack([s.pal for s in sts]), np.array([s.white for s in sts]), PARS, WORD, wsz, raw, bk, Lk, Lr, C, V, FACES, col, tone, spec, eye, nrm, rimc, nvw, np.concatenate([q.grp for q in sts]), GR)
    # rim: towards the light behind, seen in the picture
    c0 = V.mean(0)
    p0, p1 = P @ np.append(c0, 1), P @ np.append(c0 + .3 * Lr, 1)
    d = p1[:2] / p1[2] - p0[:2] / p0[2]
    d = d / (np.linalg.norm(d) + 1e-9)
    rim = np.zeros((Hb, Wb), np.float32)
    rimlight(Z, oid, rimc, eye > 0, d[0], d[1], focal * scale * ss, .0150, rim)
    down = lambda q: cv2.resize(q, (w, h), interpolation=cv2.INTER_AREA) if ss > 1 else q
    alpha = down((I >= 0).astype(np.float32))
    # ink
    ink = np.zeros((h, w, 4), np.float32)
    for k, s in enumerate(sts):
        # black: a strong white outline, and only few and darker lines inside
        wid = np.array([5.4, 3.0, 3.0, 2.5, 3.0, 3.1] if s.white else [5.4, 2.2, 2.5, 2.1, 2.2, 2.3]) * lines * getattr(players[k][0].player, "pen", 1.0)
        far = (.05, .25) if s.white else (.12, .42)
        ci, co = s.lines
        o = offs[k]
        VV, NN = Vs[k], Ns[k]
        LV, IV = VV[s.ci], inks[k][0]
        if gone[k]:
            LV[gone[k][0][s.ci]] = C
            IV = np.where(gone[k][1][:, None], C, IV).astype(np.float32)
        cp, cn, cf, cm = contour(VV, NN, Fs[k] - offs[k], s.TE, s.nE, C.astype(np.float32), s.mat)
        one = np.ones(max(len(cf), len(s.co)), np.float32)
        strokes(cp, cn, cf, np.zeros(len(cf), np.uint8), one, P, scale, Z, oid, k, ink, *far, Lk, co[cm], ci[cm], wid, 3.1 * k, C)
        strokes(LV, NN[s.ci], s.co, s.ct, one, P, scale, Z, oid, k, ink, *far, Lk, co[s.cm], ci[s.cm], wid, 3.1 * k + 1, C)
        if detail:                                      # muscles: not on the smallest figures
            f = s.iw * detail * float(np.clip((ppm[k] / scale - 130) / 170, 0, 1))
            if len(f) and f.max() > .05:
                strokes(IV, inks[k][1], s.io, np.full(len(s.io), 5, np.uint8), f, P, scale, Z, oid, k, ink, *far, Lk, *[np.repeat(np.array([INK_W if s.white else hexc("8492ba")]), len(f), 0)] * 2, wid, 3.1 * k + 2, C)
    if detail:
        nv, gr, ob = down(nvw), cv2.resize(GR, (w, h), interpolation=cv2.INTER_NEAREST), cv2.resize(oid.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        z1 = cv2.resize(Z, (w, h), interpolation=cv2.INTER_NEAREST)
        for k, s in enumerate(sts):
            zz = z1[ob == k]
            if len(zz) < 100:
                continue
            pm = focal * scale * float(np.median(zz))
            folds(nv, gr, ob, k, s, (pm / 790) ** .55, pm, ink, (3.0 if s.white else 2.0) * lines * detail, np.array(INK_W) if s.white else np.array(hexc("66749b")), w, h)
    out = dict(color=down(col), alpha=alpha, ink=ink, rim=down(rim), spec=down(spec), shade=down((tone > 0).astype(np.float32)))
    e = np.zeros((Hb, Wb, 3), np.float32)
    for k, s in enumerate(sts):
        m = (oid == k) & (eye > 0)
        base, core, line = (hexc("2f7dff"), hexc("e6f1ff"), hexc("0b2f9e")) if s.white else (hexc("b9cdf5"), hexc("ffffff"), hexc("51648f"))
        e[m & (eye == 2)], e[m & (eye == 3)], e[m & (eye == 4)] = base, core, line
    out["eyes"] = down(e)
    q = cv2.resize(oid.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    zz = cv2.resize(Z, (w, h), interpolation=cv2.INTER_NEAREST)
    out |= dict(id=q, depth=np.where(zz > 0, 1 / np.maximum(zz, 1e-9), np.inf).astype(np.float32), normal=cv2.resize(nrm, (w, h), interpolation=cv2.INTER_NEAREST), rim_color=light["rim_color"])
    if want_velocity:
        P0 = np.asarray(P if prev is None else prev, float)
        Vp = np.concatenate([np.concatenate([q["skin"], q["shirt"], q["shorts"]]) for q in (b.at(b.before(i)) for b, i in players)]).astype(np.float32)
        S0 = project(Vp, P0, scale * ss, scale * ss)
        vel = np.zeros((Hb, Wb, 2), np.float32)
        velocity(I, S, F, (S - S0)[:, :2] / ss, vel)
        out["velocity"] = cv2.resize(vel, (w, h), interpolation=cv2.INTER_NEAREST)
    return out


@nb.njit(cache=True, fastmath=True, parallel=True)
def _ortho(S, F, Z, bands=16):
    """depth picture for parallel light: Z = largest height towards the light"""
    H_, W_ = Z.shape
    for b in nb.prange(bands):
        ya, yb = H_ * b // bands, H_ * (b + 1) // bands
        for t in range(len(F)):
            i0, i1, i2 = F[t, 0], F[t, 1], F[t, 2]
            y0, y1, y2 = S[i0, 1], S[i1, 1], S[i2, 1]
            lo, hi = min(y0, y1, y2), max(y0, y1, y2)
            if hi < ya or lo > yb:
                continue
            x0, x1, x2 = S[i0, 0], S[i1, 0], S[i2, 0]
            z0, z1, z2 = 1 / S[i0, 2], 1 / S[i1, 2], 1 / S[i2, 2]
            ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if ar == 0:
                continue
            q = 1 / ar
            for y in range(max(ya, int(math.ceil(lo - .5))), min(yb - 1, int(math.floor(hi - .5))) + 1):
                py = y + .5
                for x in range(max(0, int(math.ceil(min(x0, x1, x2) - .5))), min(W_ - 1, int(math.floor(max(x0, x1, x2) - .5))) + 1):
                    px = x + .5
                    b0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * q
                    b1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * q
                    b2 = 1 - b0 - b1
                    if b0 < 0 or b1 < 0 or b2 < 0:
                        continue
                    z = b0 * z0 + b1 * z1 + b2 * z2
                    if z > Z[y, x]:
                        Z[y, x] = z


def compose(L, background, glow=1.0):
    """all layers over a background (h, w, 3), 0..1"""
    h, w = L["alpha"].shape
    im = np.broadcast_to(np.asarray(background, np.float32), (h, w, 3)).copy()
    a = L["alpha"][..., None]
    c = L["color"]
    r = L["rim"][..., None] * .95
    c = c * (1 - r) + np.asarray(L["rim_color"], np.float32) * r
    m = (L["eyes"].max(2, keepdims=True) > 0) * 1.0
    im = im * (1 - a) + c
    k = np.clip(L["eyes"].max(2, keepdims=True) * 1.2, 0, 1)
    im = im * (1 - k * m) + L["eyes"] * m
    im = im * (1 - L["ink"][..., 3:]) + L["ink"][..., :3]
    if glow:
        s = h / 1920
        g = cv2.GaussianBlur(L["eyes"], (0, 0), 7 * s) * .9 + cv2.GaussianBlur(L["eyes"], (0, 0), 24 * s) * 1.1
        im = im + glow * g * np.array([.75, .9, 1.1], np.float32)
    return np.clip(im, 0, 1)
