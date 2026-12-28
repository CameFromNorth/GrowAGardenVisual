"""Everything the board film needs, as linear pictures from one fixed camera: the empty wet board, and every piece on every square it ever
stands on together with its own shadow, reflection and light on the stone. Split by light: key (quiet night), rim (the city), own (a queen's line).

bake.py list | empty | poses | petals          resumable: what is there stays there"""
import json
import math
import sys
import time

import bpy
import chess
import numpy as np

import plan as P
import world as W
from cam import AIM, CH, CW, EYE, FOV, crop, poses, px

OUT = P.BUILD / "bake"
def lights(g):
    if g == "key":
        W.sky(.35)
        W.area("key", (-4, 1, 11), (4, 4, 0), 4.5, 4.5, (1, .90, .88), 900)
        W.area("fill", (4, -9, 6), (4, 4, 0), 7, 2, (.9, .8, 1), 90)
    elif g == "rim":
        W.sky(.9)
        W.area("rimR", (13.5, 10.5, 5), (4.5, 4, .4), 2.5, 8, (.34, .14, 1), 1900)
        W.area("rimL", (-5.5, 10.5, 5), (3.5, 4, .4), 2.5, 8, (1, .10, .30), 1300)
        W.card("card", (4, 18, 20), (4, 4, 0), 26, 20, "card.hdr", 1.7)
    else:
        W.sky(0.0)


def stage(g, spp, wh=(CW, CH)):
    W.CROSS_TILT, W.ROSE = 34.0, dict(size=.285, tilt=30, turn=24, stem=.80, at=(-.30, -.47))
    s = W.reset(*wh, spp)
    W.slab()
    lights(g)
    W.camera(EYE.tolist(), AIM.tolist(), FOV)
    if g != "own":
        for n in ("pink", "viol"):                      # unlit glass
            t = W.MAT[n].node_tree
            e = next(n for n in t.nodes if n.type == "EMISSION")
            for l in list(e.inputs[1].links):
                t.links.remove(l)
            e.inputs[1].default_value = 0
    return s


def border(s, c):
    x0, y0, x1, y1 = c
    r = s.render
    r.use_border = r.use_crop_to_border = True
    r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = x0 / CW, x1 / CW, 1 - y1 / CH, 1 - y0 / CH


def plate(n, spp=16, scale=.66):
    """one whole position in one go, for the first stills: python bake.py plate 35"""
    g, _ = P.game()
    pos = g[int(n) - 1]["after"] if int(n) else g[0]["before"]
    for k in ("mat", "matb", "key", "rim", "own"):
        f = OUT / f"plate{int(n)}_{k}.npy"
        if f.exists():
            continue
        t = time.time()
        s = stage("own" if k[:3] == "mat" else k, spp, (int(CW * scale), int(CH * scale)))
        if k[:3] == "mat":
            s.view_layers[0].material_override = W.emission("one", (1, 1, 1), 1.0)
            s.cycles.use_denoising, s.cycles.max_bounces = False, 0
            bpy.data.objects["slab"].visible_camera = False
        for q, p in pos.items():
            if k == "matb" and p.isupper():
                continue
            W.piece(p, (chess.square_file(q) + .5, chess.square_rank(q) + .5), name=f"{p}{q}")
        W.shoot(OUT / "tmp_pl.exr")
        a = W.exr(OUT / "tmp_pl.exr")
        np.save(f, (a[..., 0] if k[:3] == "mat" else a[..., :3]).astype(np.float16))
        print(f.name, "%.0f s" % (time.time() - t), flush=True)


def empty(spp=56):
    for g in ("key", "rim"):
        f = OUT / f"empty_{g}.npy"
        if f.exists():
            continue
        t = time.time()
        stage(g, spp)
        W.shoot(OUT / "tmp_e.exr")
        np.save(f, W.exr(OUT / "tmp_e.exr")[..., :3].astype(np.float16))
        print(f.name, "%.0f s" % (time.time() - t), flush=True)
    f = OUT / "slab.npy"
    if not f.exists():
        s = W.reset(CW, CH, 32)
        W.sky(0.0)
        W.slab()
        W.camera(EYE.tolist(), AIM.tolist(), FOV)
        s.view_layers[0].material_override = W.emission("one", (1, 1, 1), 1.0)
        s.cycles.use_denoising = False
        W.shoot(OUT / "tmp_e.exr")
        np.save(f, W.exr(OUT / "tmp_e.exr")[..., 0].astype(np.float16))


def bake_poses(spp=30):
    ps = poses()
    for g in ("mat", "own", "key", "rim"):
        todo = [(p, q) for p, q in ps if not (OUT / f"{g}_{ord(p)}_{q}.npy").exists() and (g != "own" or p in "Qq")]
        if not todo:
            continue
        t0 = time.time()
        s = stage("own" if g == "mat" else g, spp)
        if g == "mat":
            s.view_layers[0].material_override = W.emission("one", (1, 1, 1), 1.0)
            s.cycles.use_denoising, s.cycles.samples, s.cycles.max_bounces = False, 24, 0
            bpy.data.objects["slab"].visible_camera = False
        E = {p: W.piece(p, (0, 0), name=f"P{ord(p)}") for p in {p for p, _ in todo}}
        for e in E.values():
            for o in e.children_recursive:
                o.hide_render = True
        for i, (p, q) in enumerate(todo):
            e = E[p]
            e.location = (chess.square_file(q) + .5, chess.square_rank(q) + .5, 0)
            for o in e.children_recursive:
                o.hide_render = False
            border(s, crop(p, q))
            W.shoot(OUT / f"tmp_{g}.exr")
            a = W.exr(OUT / f"tmp_{g}.exr")
            np.save(OUT / f"{g}_{ord(p)}_{q}.npy", (a[..., 0] if g == "mat" else a[..., :3]).astype(np.float16))
            for o in e.children_recursive:
                o.hide_render = True
            if i % 10 == 9 or i == len(todo) - 1:
                print(time.strftime("%H:%M:%S"), g, i + 1, "of", len(todo), "%.1f s each," % ((time.time() - t0) / (i + 1)), s.render.threads, "threads", flush=True)


def petals(n=24, size=200):
    """tumbling petals: 3 shapes, dark red and pale rose, n turns each"""
    for col in ("red", "pale", "dark"):
        for k in range(3):
            f = OUT / f"petal_{col}_{k}.npy"
            if f.exists():
                continue
            s = W.reset(size, size, 24)
            s.render.film_transparent = True
            W.sky(1.0)
            W.area("k", (-3, -2, 5), (0, 0, 0), 2, 2, (1, .92, .92), 170)
            W.area("r", (3, 3, 1.5), (0, 0, 0), 1, 3, (.55, .25, 1), 160)
            W.area("l", (-3, 3, -1), (0, 0, 0), 1, 3, (1, .2, .4), 120)
            if col == "pale":
                W.MAT["petal"] = W.principled("pale", (.72, .40, .41), .5, Sheen_Weight=.4, Subsurface_Weight=.2, Subsurface_Radius=(.1, .03, .03), Subsurface_Scale=.06)
            if col == "dark":
                W.MAT["petal"] = W.principled("dark", (.020, .006, .034), .32, Sheen_Weight=.6, Sheen_Tint=(.5, .2, 1, 1), Coat_Weight=.6)
            v, fc = W.petal_mesh(.78, (.70, .60, .80)[k], (.20, .30, .14)[k], (.20, .10, .30)[k], k)
            v, i = v, None
            o = W.obj("p", W.mesh("p", v, fc, W.MAT["petal"]))
            o.rotation_mode = "XYZ"
            W.camera((0, 0, 9), (0, 0, 0), 2 * math.degrees(math.atan(.62 / 9)))
            r = []
            for j in range(n):
                a = 2 * math.pi * j / n
                o.rotation_euler = (a, .55 * math.sin(a + k), .5 * math.sin(2 * a + 1 + k))
                W.shoot(OUT / "tmp_p.exr")
                r.append(W.exr(OUT / "tmp_p.exr").astype(np.float16))
            np.save(f, np.stack(r))
            print(f.name, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    w = sys.argv[1]
    if w == "list":
        ps = poses()
        print(len(ps), "poses", sum(p in "Qq" for p, _ in ps), "queens", [(p, chess.square_name(q)) for p, q in ps if p in "Qq"], sum((c[2] - c[0]) * (c[3] - c[1]) for c in (crop(*v) for v in ps)) / 1e6, "Mpx")
        print(px([0, 8, 0, 8], [0, 0, 8, 8]))
    elif w == "plate":
        for n in sys.argv[2].split(","):
            plate(n, *[f(v) for f, v in zip((int, float), sys.argv[3:5])])
    elif w == "poses":
        bake_poses(*[int(v) for v in sys.argv[2:3]])
    else:
        globals()[w]()
