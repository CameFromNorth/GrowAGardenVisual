"""Solid things, one multilayer exr a frame, resumable.
render.py test 0.5,10,18.5 [scale spp a|b]     render.py film a|b scale spp [from to]     every second frame; a, b = the two first pictures"""
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Quaternion

import plan as P
import state as S
import world as W

OUT = P.BUILD / "exr"                                 # single test pictures; the film goes to exr_a, exr_b


class Stage:
    def __init__(s, w, h, spp):
        W.reset(w, h, spp)
        W.place()
        s.k = W.water_sky()
        s.sun = W.light("sun", "SUN", (1.0, .97, .84), 3.6, (-2.6, -4.6, 9), (0, 0, 0), 7)
        s.rim = W.light("rim", "AREA", (.42, .90, 1.0), 2600, (4.5, 15.5, 15), (4, 4, 2.4), 9, 3)
        s.sl = W.light("sl", "AREA", (.10, .55, 1.0), 260, size=1.2, size_y=5)
        s.sr = W.light("sr", "AREA", (.16, .30, 1.0), 260, size=1.2, size_y=5)
        s.kl = W.light("kl", "AREA", (.16, .70, 1.0), 20, size=.7, size_y=1.8)      # shines on him alone
        s.lamp = W.light("lamp", "POINT", (1.0, .52, .19), 60, size=.09)
        s.cam = W.camera()
        s.P = {n: W.piece(d["sym"], n) for n, d in S.track().items()}
        c = bpy.data.collections.new("him")
        c.objects.link(s.P["k_e8"])
        s.kl.light_linking.receiver_collection = c
        s.em = next(n for n in W.MAT["lamp"].node_tree.nodes if n.name == "e")

    def set(s, t):
        L = S.light(t)
        s.k.default_value = 1.0 * L["sky"]
        s.sun.data.energy, s.rim.data.energy = 3.6 * L["sun"], 2600 * L["sun"] ** .8
        k = S.slow_king(max(t, 3)) if t >= S.SWAP else S.G1
        for o, x, a in ((s.sl, -2.6, .8), (s.sr, 10.6, .8)):
            c = np.array((x, k[1] + 1.4, k[2] + 2.3))
            W.point_at(o, c.tolist(), (4.5, k[1] - .2, k[2] + .5))
            o.data.energy = 520 * L["side"] * a
        q = S.king(t)[0] if t >= S.SWAP else S.G1        # a cold edge on the king himself
        W.point_at(s.kl, (q + (-2.0, -1.0, 1.7)).tolist(), (q + (0, 0, .9)).tolist())
        s.kl.data.energy = 34 * L["side"]
        p, f = S.lamp(t)
        s.lamp.location = p.tolist()
        s.lamp.location.y -= .16
        s.lamp.data.energy = 62 * L["lamp"] * f
        Q = S.pieces(t)
        for n, o in s.P.items():
            o.hide_render = n not in Q
            if n not in Q:
                continue
            d = Q[n]
            o.location = d["loc"].tolist()
            lx, ly = d["lean"]
            a = math.hypot(lx, ly)
            q = Quaternion((-ly / a, lx / a, 0), a) if a > 1e-6 else Quaternion()
            o.rotation_quaternion = q @ Quaternion((0, 0, 1), o["turn"] + d["spin"])
            me = W.body(d["sym"], d["foam"] > 0)
            if o.data != me:
                o.data = me
            o.color = (d["foam"], 0, 0, 1)
        e, g, fov, roll = S.camera(t)
        W.point_at(s.cam, e.tolist(), g.tolist(), roll)
        s.cam.data.angle = math.radians(fov)
        lit = t >= P.TOPT or t < P.LIFT                  # while the light is under way the king has none
        s.em.inputs[1].default_value = 1.7 if lit else .05


def key(t):
    """what a picture depends on"""
    L, (p, f) = S.light(t), S.lamp(t)
    e, g, fov, roll = S.camera(t)
    r = lambda v: tuple(np.round(np.asarray(v, float).ravel(), 3))
    still = P.TOPT + .1 < t < P.SAC - 1                 # there only the pieces move: the flicker of the flame is left to the water
    return json.dumps([[round(v, 4) for v in L.values()], r(p), 0 if still else round(f, 3), r(e), r(g), round(fov, 3)] + [[n, r(d["loc"]), r(d["lean"]), round(d["foam"], 3)] for n, d in sorted(S.pieces(t).items())])


def same():
    """every second frame is rendered (warp.py makes the others): frame -> frame whose picture it can use"""
    seen, m = {}, {}
    for i in range(0, P.NF, 2):
        m[i] = seen.setdefault(key(i / P.FPS), i)
    return m


def compact(src, dst):
    """only what comp.py needs: 1.5 instead of 5 MB a picture"""
    import OpenEXR
    c = {}
    for q in OpenEXR.File(str(src), separate_channels=True).parts:
        c.update({n.split(".", 1)[-1]: v.pixels for n, v in q.channels.items()})
    h = lambda n: c[n].astype(np.float16)
    p = [OpenEXR.Part({"compression": OpenEXR.DWAA_COMPRESSION, "type": OpenEXR.scanlineimage}, {"Combined." + q: h("Combined." + q) for q in "RGB"} | {"A." + q: h("A." + q) for q in "RGB"}, "p.c"),
         OpenEXR.Part({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, {"Mist.Z": h("Mist.Z")}, "p.d")]
    t = dst.with_suffix(".part")
    OpenEXR.File(p).write(str(t))
    t.rename(dst)
    src.unlink()


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "test":
        OUT.mkdir(parents=True, exist_ok=True)
        sc, spp = float((sys.argv + [.5] * 9)[3]), int((sys.argv + [8] * 9)[4])
        S.HOOK = (sys.argv + ["a"] * 9)[5]
        st = Stage(round(P.W * sc / 2) * 2, round(P.H * sc / 2) * 2, spp)
        for q in sys.argv[2].split(","):
            t = time.time()
            st.set(float(q))
            W.shoot(OUT / f"test_{float(q):.2f}")
            print("TEST", q, "%.1f s" % (time.time() - t), flush=True)
    else:                                               # film a|b scale spp [first frame, last frame]
        S.HOOK = sys.argv[2]
        out = P.BUILD / (os.environ.get("TD_SET", "exr") + "_" + S.HOOK)
        out.mkdir(parents=True, exist_ok=True)
        m = same()
        if S.HOOK == "b":
            m = {i: k for i, k in m.items() if i <= math.ceil(P.TOPT * P.FPS / 2) * 2}
        (out / "same.json").write_text(json.dumps(m))
        sc, spp = float(sys.argv[3]), int(sys.argv[4])
        a, b = (int(v) for v in (sys.argv + [0, P.NF])[5:7]) if len(sys.argv) > 6 else (0, P.NF)
        todo = [i for i in sorted(set(m.values())) if a <= i <= b and not (out / f"{i:04d}.exr").exists()]
        print(len(set(m.values())), "pictures,", len(todo), "to do", flush=True)
        st, t0 = Stage(round(P.W * sc / 2) * 2, round(P.H * sc / 2) * 2, spp) if todo else None, time.time()
        for k, i in enumerate(todo):
            st.set(i / P.FPS)
            W.shoot(out / f"tmp{a}")
            compact(out / f"tmp{a}.exr", out / f"{i:04d}.exr")
            if k % 10 == 9 or k == len(todo) - 1:
                print("PIC", time.strftime("%H:%M:%S"), i, k + 1, "of", len(todo), "%.1f s each" % ((time.time() - t0) / (k + 1)), flush=True)
