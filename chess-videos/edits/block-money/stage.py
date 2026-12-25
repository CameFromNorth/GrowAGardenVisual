"""One world with the floating board in it, ready to be photographed: light, haze, pieces, gold."""
import math
import sys

import numpy as np

import lands as L
import plan as P
import voxels as X
import world as W
from world import bpy, Matrix, Quaternion, Vector

F_HOME, PITCH, HORIZON = 1700.0, 57.0, 330.0
TILT = PITCH - math.degrees(math.atan((960 - HORIZON) / F_HOME))   # the board leans towards us, so that board and horizon fit into one picture


def home():
    """camera of the board film in the frame of the board: near edge 1024 px wide at y = 1466"""
    p, f = math.radians(PITCH), F_HOME
    d = f * 4.45 / 512
    v = -(1466 - 960) / f * d
    a = d * math.cos(p) + v * math.sin(p)
    return (0, -4.45 - a, d * math.sin(p) - v * math.cos(p)), (0, math.cos(p), -math.sin(p))


def rot(t):
    return np.array(Matrix.Rotation(math.radians(t), 4, "X"))


def home_matrix(tilt=TILT):
    c, d = home()
    M = W.look(c, np.array(c) + d)
    return rot(tilt) @ M


# sun power, sun angle, strength of the sky, extra lights that only belong to the board (loc, target, size, power, colour), power of the glow (white, black, lamps)
LIGHT = dict(
    meadow=dict(sun=5.2, ang=1.0, sky=1.05, glow=(1.3, 3.2, 5.0)),
    canyon=dict(sun=5.6, ang=1.2, sky=.85, glow=(1.4, 3.6, 8.0)),
    snow=dict(sun=4.6, ang=1.5, sky=1.15, glow=(1.4, 3.6, 8.0)),
    moon=dict(sun=1.6, ang=2.0, sky=2.2, glow=(1.0, 2.6, 14.0), extra=[((-8, -8, 10), (0, 0, 0), (4, 4), 900, (.60, .77, 1.0)), ((8, 7, 5), (0, 1, 0), (1.5, 6), 500, (.45, .65, 1.0))]),
    blossom=dict(sun=4.6, ang=1.6, sky=.75, glow=(1.4, 3.6, 8.0)),
    void=dict(sun=0, ang=1, sky=0.0, glow=(2.2, 4.5, 8.0), extra=[((-8, -4, 7), (0, 0, 0), (2.5, 6), 620, (.74, .86, 1.0)), ((8, 6, 6), (0, 1, 0), (1.5, 7), 520, (.80, .86, 1.0)), ((0, -10, 8), (0, 0, 0), (6, 3), 220, (.85, .9, 1.0))]),
    red=dict(sun=.9, ang=3.0, sky=.55, glow=(2.0, 4.0, 10.0), extra=[((-6, -10, 9), (0, 0, 0), (6, 4), 1100, (1.0, .86, .72)), ((8, 8, 5), (0, 2, 0), (2, 8), 650, (1.0, .22, .06)), ((-9, 7, 5), (0, 2, 0), (2, 8), 380, (1.0, .25, .08))]))


class Stage:
    def __init__(s, kind, w=1080, h=1920, spp=16, threads=1, tilt=0.0, noise=.03, landscape=True, mountain=False):
        s.kind, s.tilt = kind, tilt
        s.sc = W.setup(w, h, spp, threads, noise)
        W.materials()
        W.statues()
        s.root = bpy.data.objects.new("root", None)
        s.sc.collection.objects.link(s.root)
        s.root.rotation_euler = (math.radians(tilt), 0, 0)
        W.board(s.root, dict(meadow=.86, canyon=.86, snow=.76, blossom=.70).get(kind, 1.0))       # ivory has to stand out from the light squares
        if mountain:
            W.mountain(s.root)
            W.area((-3.5, -1.5, 8.5), (1.5, 7.5, 1.5), (3, 3), 1500, (1.0, .80, .55)).parent = s.root
        s.land = W.land(kind) if landscape else []
        l, k = LIGHT[kind], L.SKY[kind]
        W.env(L.equirect(kind), l["sky"])
        if l["sun"]:
            W.sun(rot(tilt)[:3, :3] @ k["dir"], l["sun"], k["sun"], l["ang"])
        for a in l.get("extra", []):
            W.area(*a).parent = s.root
        W.set_value("turquoise", "glow", l["glow"][0])
        W.set_value("ember", "glow", l["glow"][1])
        W.set_value("lamp", "glow", l["glow"][2])
        s.pieces, s.gold, s.marks = {}, [], []

    def place(s, pos):
        """pos = {square: letter}; objects are used again"""
        pool = {}
        for o, ch in s.pieces.values():
            pool.setdefault(ch, []).append(o)
        s.pieces = {}
        for q, ch in sorted(pos.items()):
            o = pool[ch].pop() if pool.get(ch) else W.statue(ch, None, s.root)
            o.hide_render = False
            o.location, o.scale = P.sq(q), (W.SCALE,) * 3
            o.rotation_euler = (0, 0, 0)
            s.pieces[q] = (o, ch)
        for v in pool.values():
            for o in v:
                bpy.data.objects.remove(o)

    def gold_at(s, T):
        """T (n, 7): place and quaternion of every block, board frame"""
        me = W.gold_mesh()
        while len(s.gold) < len(T):
            o = W.obj("gold", me, parent=s.root)
            o.rotation_mode = "QUATERNION"
            s.gold.append(o)
        for i, o in enumerate(s.gold):
            o.hide_render = i >= len(T)
            if i < len(T):
                o.location, o.rotation_quaternion = T[i, :3], T[i, 3:]

    def mark(s, squares, king=None):
        for o in s.marks:
            bpy.data.objects.remove(o)
        s.marks = []
        for q in [*squares, *([king] if king else [])]:
            V, n = [], 4
            for i in range(n):
                for j in range(n):
                    x, y = P.sq(q)[:2] - .5 + np.array([i, j]) / n
                    V.append(W.quads_box((x, y, -.1), (x + 1 / n, y + 1 / n, .012), [4]))
            me = W.mesh("mark", np.concatenate(V), None, np.random.default_rng(1).random(n * n), [W.MAT["markk" if q == king else "mark"]])
            s.marks.append(W.obj("mark", me, parent=s.root))

    def layer(s, what):
        """what the camera sees: the board alone (the landscape still lights it), the landscape alone (with the shadow of the board), or both"""
        for o in s.land:
            o.visible_camera = what != "board"
        for o in s.root.children_recursive:
            o.visible_camera = what != "land"

    def border(s, box=None):
        r = s.sc.render
        r.use_border = box is not None
        if box:
            r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = box


def load(path):
    """-> rgba (premultiplied, linear), depth"""
    import OpenEXR
    with OpenEXR.File(str(path)) as f:
        c = f.parts[0].channels if len(f.parts) == 1 else {k: v for p in f.parts for k, v in p.channels.items()}
        for k, v in c.items():
            if k.endswith("Combined") or "Combined.RGBA" in k or (k in ("RGBA", "Combined")):
                rgba = v.pixels.astype(np.float32)
            elif "Depth" in k:
                z = v.pixels.astype(np.float32)
    return rgba, z


if __name__ == "__main__":
    import time
    kind, out = sys.argv[1], sys.argv[2]
    sc = float(sys.argv[3]) if len(sys.argv) > 3 else .33
    spp = int(sys.argv[4]) if len(sys.argv) > 4 else 24
    t = time.time()
    S = Stage(kind, int(1080 * sc), int(1920 * sc), spp, 1, TILT)
    g, _ = P.game()
    S.place(g[38]["after"])
    W.camera(home_matrix(), F_HOME)
    print("built", time.time() - t, flush=True)
    t = time.time()
    W.render(out)
    print("rendered", time.time() - t, flush=True)
