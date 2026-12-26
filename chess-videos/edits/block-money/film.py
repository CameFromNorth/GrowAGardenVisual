"""The 3D pictures of the film -> build/edits/block-money/TAG/*.exr; what exists is kept, so it can be stopped at any time.

film.py TAG shots=C,D [scale=.75] [spp=12] [threads=1] [range=100-140] [frames=120,180] [step=1]"""
import math
import sys
import time
from pathlib import Path

import numpy as np

import plan as P
import stage as S
import world as W
from world import bpy

GOLD = np.load(P.OUT / "gold.npz")
GAME, _ = P.game()
STEPS = {22: ("pawn1", "bishop"), 36: ("pawn2", "rook1"), 38: ("rook1", "rook2"), 44: ("rook2", "queen")}   # heap before, flight
NEW = 210
FLY = GOLD["queen"].shape[0]
HEAP = {k: GOLD[k][-1].copy() for k in GOLD.files}         # a few blocks fall over the edge: gone below z = -1
for _h in HEAP.values():                                 # and none may lie on the invisible upper part of the walls
    _h[(np.abs(_h[:, 0]) > 3.98) & (_h[:, 2] > .8) | (_h[:, 1] > 7.52) & (_h[:, 2] > .8), 2] = -50


def ply(b, k):
    """the move that is on its way or was made last in shot k -> (ply, u) with u < 1 while it moves"""
    p = {"A": 22, "B": 22, "C": 22, "D": 36, "E": 38}.get(k)
    if p is None:
        p = max([q for q, l in P.KEEP.items() if q > 38 and b >= l - glide(q)] or [38])
    return p, (b - (P.KEEP[p] - glide(p))) / glide(p)


def glide(p):
    """length of a move in beats"""
    return {22: 1.0, 36: 1.15, 38: .9, 39: 1.05, 45: 1.0}.get(p, .95)


def state(b, k):
    """-> pieces [(letter, name, place)], gold (n, 7), scale of the flying gold, dark debris"""
    p, u = ply(b, k)
    m = GAME[p - 1]
    pos, mv, cap = dict(m["before"]), None, False
    if u >= 1:
        pos = dict(m["after"])
    elif u > 0:
        pos.pop(m["a"])
        a, c = P.sq(m["a"]), P.sq(m["b"])
        e = P.smooth(u) * .55 + u ** 2.0 * .45           # slow start, heavy landing
        h = {"n": 1.25}.get(m["piece"].lower(), .30)
        z = h * math.sin(math.pi * min(1, u ** .8)) ** 1.0 * (1 - u ** 6)
        mv = (m["piece"], a + (c - a) * e + [0, 0, z])
        cap = m["cap"] and u > .93
        if cap:
            pos.pop(m["b"], None)
    out = [(ch, q, P.sq(q)) for q, ch in pos.items()]
    if mv:
        out.append((mv[0], "mover", mv[1]))
    # gold
    g0 = "rook2" if p > 38 else STEPS[p][0]
    T, sc = HEAP[g0], None
    if b >= P.KEEP[44] and p == 45:
        g0 = "rook2"
    if (p in STEPS and (u >= 1 or cap)) or p == 45:
        c = 44 if p == 45 else p
        fly = GOLD[STEPS[c][1]]
        t = (b - P.KEEP[c]) * P.TB * 30
        i = min(FLY - 1, max(0, t))
        i0, w = int(i), i - int(i)
        T = fly[i0] * (1 - w) + fly[min(FLY - 1, i0 + 1)] * w
        n = len(HEAP[g0])
        sc = np.ones(len(T))
        sc[n:] = .35 + .65 * P.out3(t / 9)
    debris = None
    if p in (41, 45) and u >= .97:
        t = (b - P.KEEP[p]) * P.TB
        if 0 <= t < 1.3:
            debris = (p, t)
    return out, T, sc, debris


class Shoot:
    def __init__(s, kind, tilt, scale, spp, threads, mountain=False):
        s.kind, s.scale = kind, scale
        s.S = S.Stage(kind, int(round(1080 * scale)), int(round(1920 * scale)), spp, threads, tilt, mountain=mountain)
        s.obj, s.deb = {}, []

    def set(s, b, k, blur=True, rest=None):
        """the world at beat b, or at rest after a ply"""
        if rest:
            out, T, sc, deb = [(ch, q, P.sq(q)) for q, ch in GAME[rest - 1]["after"].items()], HEAP["queen" if rest > 43 else "rook2"], None, None
        else:
            out, T, sc, deb = state(b, k)
        used = {}
        for ch, name, x in out:
            key = (ch, name)
            if key not in s.obj:
                s.obj[key] = W.statue(ch, None, s.S.root)
                s.obj[key].scale = (W.SCALE,) * 3
            o = s.obj[key]
            o.animation_data_clear()
            w = (b - P.KEEP[45]) * P.TB if k == "X" and not rest else -1
            o.location = np.asarray(x) + [0, 0, float(W.ring(x[0], x[1], P.sq("e7"), w))]
            used[key] = o
        for key, o in s.obj.items():
            o.hide_render = key not in used
        if k == "X" and not rest:
            W.shake(P.sq("e7"), (b - P.KEEP[45]) * P.TB)
        s.S.gold_at(T)
        for i, o in enumerate(s.S.gold):
            q = 1.0 if sc is None or i >= len(T) else sc[i]
            if i < len(T) and T[i, 2] < -1 and (sc is None or i < len(T) - NEW or T[i, 2] < -9):
                o.hide_render = True
            o.scale = (q,) * 3
        s.debris(deb)
        if blur:                                         # neighbours in time for the motion blur
            s.S.sc.frame_set(1)
            f = 1 / 30 / P.TB
            a, c = state(b - f * .5, k), state(b + f * .5, k)
            for ch, name, x in out:
                if name == "mover":
                    for fr_, st in ((0, a), (1, None), (2, c)):
                        y = x if st is None else next((q[2] for q in st[0] if q[1] == "mover"), x)
                        o = used[ch, name]
                        o.location = y
                        o.keyframe_insert("location", frame=fr_)
                    s.S.sc.frame_set(1)

    def debris(s, d):
        """dark cubes of a broken pawn, or splinters of the board under the bishop: free fall, computed"""
        if not s.deb:
            r = np.random.default_rng(3)
            V, M, Q = W.X.surface(np.ones((1, 1, 1), np.int8))
            for i in range(90):
                m = W.mesh(f"deb{i % 6}", (V - .5) * .5, np.full((6, 3), .2), np.full(6, r.random()), [W.MAT[("b", "b", "bg", "bt", "w", "wg" if i % 12 == 5 else "wt")[i % 6]]])
                o = W.obj("deb", m, parent=s.S.root)
                o["v"] = (*(r.normal(0, 1, 2) * 1.7), r.uniform(2.0, 6.5))
                o["w"], o["s"], o["p"] = tuple(r.normal(0, 6, 3)), r.uniform(.07, .17), (*(r.uniform(-.25, .25, 2)), r.uniform(.05, .8))
                s.deb.append(o)
        for i, o in enumerate(s.deb):
            o.hide_render = True
            if d is None:
                continue
            p, t = d
            c = P.sq("g7" if p == 41 else "e7")
            if (p == 41) != (i % 6 < 4):
                continue
            v, w, q = np.array(o["v"]), np.array(o["w"]), np.array(o["p"])
            if p == 45:
                q = q * [1.6, 1.6, .1]
            x = c + q + v * [t, t, t] - [0, 0, 11 * t * t]
            k = o["s"] * 2 * (1 - P.smooth((t - .55) / .6))
            if x[2] < .06 and max(abs(x[0]), abs(x[1])) < 4.5:
                x[2] = .06
            o.hide_render = k < .01
            o.location, o.rotation_euler, o.scale = x, w * t, (k,) * 3

    def shoot(s, path, M, f, box=None):
        W.camera(M, f)
        s.S.border(box)
        s.S.sc.render.use_crop_to_border = box is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        t, c = time.time(), time.process_time()
        W.render(str(path) + ".part.exr")
        Path(str(path) + ".part.exr").rename(path)
        print(path.name, "%.0f s, cpu %.0f s" % (time.time() - t, time.process_time() - c), flush=True)


# ---- the board film: one picture per world, then only what moves -------------------------------------------------------------
LAND_F = .90                                             # the landscape is photographed a little wider than needed


def home_plan(k):
    """-> ply that stands at the beginning, plies that land in this shot, frames in which something moves"""
    a, z = P.span(k)
    b0 = P.bt(a)
    first = max([p for p, l in P.KEEP.items() if p >= 38 and l <= b0 + .05])
    land = [p for p, l in P.KEEP.items() if p > first and l < P.SHOTS[k][1] - .05]
    busy = {}
    for f in range(a, z + 1):
        out, T, sc, deb = state(P.bt(f), k)
        mv = any(n == "mover" for _, n, _ in out)
        p = ply(P.bt(f), k)[0]
        if P.bt(f) >= P.KEEP[44] and k == "M6":
            busy[f] = "gold"
        elif mv or deb is not None:
            busy[f] = p
    return first, land, busy


def box(k, what):
    """part of the picture (0..1, y up) that a move can change, with the shadow"""
    if what == "gold":
        return (0.0, 1.0, 1 - 1530 / 1920, 1 - 300 / 1920)
    from lands import SKY
    I = np.linalg.inv(S.home_matrix())
    R = S.rot(S.TILT)
    d = SKY[P.SHOTS[k][2]]["dir"]                        # the sun turns with the board (stage.py)
    m = GAME[what - 1]
    pts = []
    for q in (P.sq(m["a"]), P.sq(m["b"])):
        for i in (-.62, .62):
            for j in (-.62, .62):
                for z in (0, 2.6 if m["piece"] in "nN" else 2.2):
                    c = q + [i, j, z]
                    pts.append(c)
                    if S.LIGHT[P.SHOTS[k][2]]["sun"] > 2:
                        pts.append(c - d * z / max(.25, d[2]))
    if what == 41:
        pts += [P.sq("g7") + [x, y, z] for x in (-2.2, 2.2) for y in (-1.8, 2.2) for z in (0, 3.0)]
    c = np.c_[np.array(pts), np.ones(len(pts))] @ R.T @ I.T
    x, y = 540 - c[:, 0] / c[:, 2] * S.F_HOME, 960 + c[:, 1] / c[:, 2] * S.F_HOME
    x0, x1, y0, y1 = max(0, x.min() - 24), min(1080, x.max() + 24), max(0, y.min() - 24), min(1920, y.max() + 24)
    return x0 / 1080, x1 / 1080, 1 - y1 / 1920, 1 - y0 / 1920


def paste(a, z, p, bx, load):
    A, Z = load(p)
    h, w = z.shape
    x0, y0 = int(round(bx[0] * w)), int(round((1 - bx[3]) * h))
    x0, y0 = min(x0, w - A.shape[1]), min(y0, h - A.shape[0])
    ih, iw = Z.shape
    r = 10 * w / 1080
    mx = np.minimum(np.arange(iw) + .5 if x0 > 0 else np.full(iw, 1e9), iw - np.arange(iw) - .5 if x0 + iw < w else np.full(iw, 1e9))
    my = np.minimum(np.arange(ih) + .5 if y0 > 0 else np.full(ih, 1e9), ih - np.arange(ih) - .5 if y0 + ih < h else np.full(ih, 1e9))
    m = np.clip(np.minimum(mx[None], my[:, None]) / r, 0, 1).astype(np.float32)
    s = np.s_[y0:y0 + ih, x0:x0 + iw]
    a[s] = a[s] * (1 - m[..., None]) + A * m[..., None]
    z[s] = np.where(m > .5, Z, z[s])


def home_picture(D, k, f, load):
    first, land, busy = home_plan(k)
    a, z = (q.copy() for q in load(D / f"{k}_base.exr"))
    if f in busy and not (D / f"{k}_{f:04d}.exr").exists():
        f = f - 1 if (D / f"{k}_{f - 1:04d}.exr").exists() else f + 1
    if busy.get(f) == "gold":
        paste(a, z, D / f"{k}_{f:04d}.exr", box(k, "gold"), load)
        return a, z
    for p in land:
        if P.bt(f) >= P.KEEP[p]:
            paste(a, z, D / f"{k}_after{p}.exr", box(k, p), load)
    if f in busy:
        paste(a, z, D / f"{k}_{f:04d}.exr", box(k, busy[f]), load)
    return a, z


def home(D, k, scale, spp, th, only=None, step=1):
    first, land, busy = home_plan(k)
    jobs = ([("land", None, first)] if P.SHOTS[k][2] != "void" else []) + [("base", None, first)] + [(f"after{p}", box(k, p), p) for p in land if p != 44] + [(f"{f:04d}", box(k, w), f) for f, w in busy.items() if (f - min(busy)) % step == 0]
    if only:
        jobs = [j for j in jobs if j[0] in only]
    jobs = [j for j in jobs if not (D / f"{k}_{j[0]}.exr").exists()]
    if not jobs:
        return
    C = Shoot(P.SHOTS[k][2], S.TILT, scale, spp[0], th)
    cy = C.S.sc.cycles
    for name, bx, v in jobs:
        still = not name.isdigit()
        cy.samples = spp[0] if still else spp[1]
        C.S.sc.render.use_motion_blur = not still
        if still:
            C.set(P.KEEP[v] + 40, k, False, v)
        else:
            C.set(P.bt(v), k)
        C.S.layer("land" if name == "land" else "board")
        C.shoot(D / f"{k}_{name}.exr", S.home_matrix(), S.F_HOME * (LAND_F if name == "land" else 1), bx)


def matrix(k, b, tilt=0.0):
    c, a, f, roll, _ = P.cam(k, b)
    return W.look(c, a, roll), f


if __name__ == "__main__":
    TAG = sys.argv[1]
    arg = dict(a.split("=") for a in sys.argv[2:])
    scale, spp, th = float(arg.get("scale", .75)), int(arg.get("spp", 12)), int(arg.get("threads", 1))
    R0, R1 = (int(x) for x in arg.get("range", f"0-{P.N}").split("-"))
    D = P.OUT / TAG
    for k in arg["shots"].split(","):
        kind, mode = P.SHOTS[k][2:]
        a, z = P.span(k)
        if "frames" in arg:
            fs = [int(x) for x in arg["frames"].split(",")]
        elif mode == "top":
            fs = [z - 4]
        elif mode == "keys":
            fs = sorted({int(round(q)) for q in np.linspace(a, z, P.KEYS[k])})
        else:
            fs = list(range(a, z + 1, int(arg.get("step", 1))))
        if mode == "home":
            home(D, k, scale, (int(arg.get("plate", 24)), spp), th, arg["only"].split(",") if "only" in arg else None, int(arg.get("step", 1)))
            continue
        fs = [f for f in fs if a <= f <= z and R0 <= f < R1 and not (D / f"{k}_{f:04d}.exr").exists()]
        if not fs:
            continue
        C = Shoot(kind, 0.0, scale, spp, th, k in "ZY")
        for f in fs:
            C.set(P.bt(f), k)
            C.S.sc.render.use_motion_blur = mode == "real"
            C.S.mark(P.COVERED if k == "T" else [], "d8" if k == "T" else None)
            M, fo = matrix(k, P.bt(f))
            C.shoot(D / f"{k}_{f:04d}.exr", M, fo)
