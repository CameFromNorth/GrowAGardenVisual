"""Renders everything that is 3D into layers (npz with light groups and depth). Every picture that exists is skipped, so it can be stopped at any time.

film.py stills [w] [spp]      the four stills            film.py board [spp]      the whole board film (crops)
film.py break [w] [spp] [step]      the splinters         film.py views [w] [spp]      face, king, above, after"""
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                      # noqa: E402

import look as L                                        # noqa: E402
import plan as P                                        # noqa: E402
import world as W                                       # noqa: E402

B = P.BUILD
GAME, _ = P.game()
HIT = dict(at=(2.5, .5), blow=(-.707, -.707, 0), hit=(.25, .25, .45))


FRONT = math.degrees(math.atan2(-1.0 - 2.5, 2.9 - .5)) - 24                                 # the side of the king that the camera of his last shot sees


def queen_burst():
    import sim
    V, N, _ = W.read_ply("queen")
    return sim.Burst(V.astype(float), N.astype(float), HIT["at"], HIT["blow"], HIT["hit"], n=330, ndust=850, seed=5, avoid=[(.5, 2.5, .42), (2.5, 1.5, .40), (.5, .5, .33), (2.5, .5, .20)])


def place(w, name, width, spp, bounces=12):
    c = P.CAMS[name]
    cam = w.camera(tuple(c.loc), tuple(c.to), lens=c.lens, fstop=c.f, focus=math.dist(c.loc, c.focus) if c.focus is not None else None)
    w.setup(width, round(width * 16 / 9), spp, threads=int(os.environ.get("GH_THREADS", "1")), bounces=bounces)
    return cam


def shoot(w, out, crop=None, at=False):
    """at: also keep where the crop sits in the picture"""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    tmp = out.with_suffix(".exr")
    w.render(tmp, crop)
    d = L.layers(tmp)
    if at:
        q = crop or [0, 0, d["z"].shape[1], d["z"].shape[0]]
        assert d["z"].shape == (q[3] - q[1], q[2] - q[0]), (d["z"].shape, q)
        d["at"] = np.array(q)
    L.save(out, d)
    tmp.unlink()
    print("%s %.0f s" % (out.relative_to(B), time.time() - t), flush=True)


def shards(w, V, F, mat="shard"):
    o = w.ob.pop("_" + mat, None)
    if o:
        me = o.data
        W.bpy.data.objects.remove(o)
        W.bpy.data.meshes.remove(me)
    o = W.obj("shards_" + mat, W.mesh("shards_" + mat, V, F, False, [w.M[mat]]))
    w.ob["_" + mat] = o


def stills(width=1080, spp=16, which="abcd"):
    if "h" in which and not (B / "stills/home.npz").exists():
        w = W.World(GAME[0]["before"], tilt=15, **P.LIGHT["home"])
        place(w, "home", width, spp)
        shoot(w, B / "stills/home.npz")
    if "a" in which and not (B / "stills/open.npz").exists():
        w = W.World(GAME[0]["before"], **P.LIGHT["board"])
        place(w, "board", width, spp)
        shoot(w, B / "stills/open.npz")
    if "b" in which and not (B / "stills/break.npz").exists():
        w = W.World(GAME[21]["after"], tilt=15, **P.LIGHT["face"])
        shards(w, *queen_burst().mesh(.33))
        place(w, "face", width, spp)
        shoot(w, B / "stills/break.npz")
    if "c" in which and not (B / "stills/king.npz").exists():
        w = W.World(GAME[22]["after"], tilt=15, crack=(FRONT, 1.0), **P.LIGHT["king"])
        shards(w, *queen_burst().mesh(3.6))
        place(w, "king", width, spp)
        shoot(w, B / "stills/king.npz")
    if "d" in which and not (B / "stills/above.npz").exists():
        w = W.World(GAME[22]["after"], tilt=48, beams=True, **P.LIGHT["above"])
        shards(w, *queen_burst().mesh(3.6))
        place(w, "above", width, spp)
        shoot(w, B / "stills/above.npz")


# ------------------------------------------------------------------------------------------------ the board film
CAM = P.CAMS["board"]


def box(pts, pad=14):
    """pixels (1206 wide) round points"""
    q = CAM.px(pts)
    x0, y0, x1, y1 = q[:, 0].min() - pad, q[:, 1].min() - pad, q[:, 0].max() + pad, q[:, 1].max() + pad
    return [int(max(0, x0)), int(max(0, y0)), int(min(P.BW, x1)), int(min(P.BH, y1))]


def corners(x, y, p, z=0.0, r=.52):
    """the room a piece needs, with its reflection below the board"""
    t = W.TOPZ[p.lower()] * (W.KING if p == "k" else 1)
    return [(x + i * r, y + j * r, z + k) for i in (-1, 1) for j in (-1, 1) for k in (0, t + .05)] + [(x + i * r * .8, y, -.55 * t) for i in (-1, 1)]


def join(*b):
    b = np.array(b)
    return [int(v) for v in (*b[:, :2].min(0), *b[:, 2:].max(0))]


def ease(u):
    return u * u * (3 - 2 * u) if u < 1 else 1.0


def way(a, b, p, u, hop):
    (x0, y0), (x1, y1) = W.sq(a), W.sq(b)
    s = ease(min(1, max(0, u)))
    z = hop * 4 * s * (1 - s)
    return x0 + (x1 - x0) * s, y0 + (y1 - y0) * s, .002 + z


def hop_of(m, k):
    p = m["piece"].lower()
    return 1.15 if p == "n" and m["i"] < 12 else .75 if p == "n" else 1.25 if k == 1 else .05                          # the rook jumps over the king when he castles


def show(w, q, on):
    for o in w.ob[q]:
        o.hide_render = not on


def set_hl(w, a, b):
    for o in [o for o in W.bpy.data.objects if o.name.startswith(("hl_", "hlb_"))]:
        W.bpy.data.objects.remove(o)
    w.lit(a, "hl")
    w.lit(b, "hlb")


def move_to(w, o, f):
    """f(d) = place at d frames from the middle of the exposure"""
    o.animation_data_clear()
    for k in (-1, 0, 1):
        o.location = f(k * .5)
        o.keyframe_insert("location", frame=1 + k * .5)
    w.sc.frame_set(1)


def board(spp=14, plies=range(21)):
    d = B / "board"
    d.mkdir(parents=True, exist_ok=True)
    todo = [i for i in plies if not (d / f"{i + 1:02d}_done").exists()]
    if (d / "base.npz").exists() and not todo:
        return
    bpy = W.bpy
    w = W.World(GAME[0]["before"], groups=("hl", "hlb"), **P.LIGHT["board"])
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    place(w, "board", P.BW, spp)
    w.sc.render.use_motion_blur, w.sc.render.motion_blur_shutter = True, .5

    def pic(name, crop):
        if not (d / f"{name}.npz").exists():
            shoot(w, d / f"{name}.npz", crop, True)
    pic("base", None)
    for i, m in enumerate(GAME[:21]):
        n = f"{i + 1:02d}"
        work = i in todo
        set_hl(w, m["a"], m["b"])
        obs = [w.ob[a][0] for a, _ in m["slides"]]
        king = m["piece"] == "k"
        if work and king:                                # his light moves with him: a large part of the board at once
            big = box([(x, y, z) for x in (-3.3, 3.98) for y in (.2, 5.05) for z in (0, 1.0)])
            for f in range(1, P.GLIDE):
                move_to(w, obs[0], lambda e: way(m["a"], m["b"], "k", (f + e) / P.GLIDE, .05))
                pic(f"{n}_{f:02d}", big)
        elif work:
            for a, b in m["slides"]:
                show(w, a, False)
            for k, (a, b) in enumerate(m["slides"]):
                pp = m["before"][a]
                pic(f"{n}_e{k}a", box(corners(*W.sq(a), pp)))
                pic(f"{n}_e{k}b", box(corners(*W.sq(b), pp)))
            for a, b in m["slides"]:
                show(w, a, True)
            for f in range(1, P.GLIDE):
                bb = []
                for k, (a, b) in enumerate(m["slides"]):
                    h = hop_of(m, k)
                    move_to(w, obs[k], lambda e: way(a, b, m["piece"], (f + e) / P.GLIDE, h))
                    bb += [box(corners(*(lambda q: (q[0], q[1], m["before"][a], q[2]))(way(a, b, 0, (f + e) / P.GLIDE, h)))) for e in (-.26, .26)]
                pic(f"{n}_{f:02d}", join(*bb))
        # landed
        gone = w.ob.pop(m["b"], None) if m["cap"] else None
        for o in gone or []:
            o.hide_render = True
        for (a, b), o in zip(m["slides"], obs):
            o.animation_data_clear()
            o.location = (*W.sq(b), .002)
            w.ob[b] = w.ob.pop(a)
        w.sc.frame_set(1)
        if work:
            if gone:
                import sim
                victim = m["before"][m["b"]]
                V, N, _ = W.read_ply(W.KIND[victim.lower()])
                v = np.subtract(W.sq(m["b"]), W.sq(m["a"]))
                v = v / np.linalg.norm(v)
                bu = sim.Burst(V.astype(float), N.astype(float), W.sq(m["b"]), (*v * .9, 0), (*-v * .3, .4), n=90, ndust=170, seed=i, power=.85, up=1.0, avoid=[(*W.sq(m["b"]), .34)])
                mat = "shard" if victim.isupper() else "bshard"
                x, y = W.sq(m["b"])
                q = box([(x + a, y + b, c) for a in (-1.7, 1.7) for b in (-1.5, 1.6) for c in (0, 1.6)])
                for f in range(16):
                    shards(w, *bu.mesh(.05 + .058 * f, scale=1 - ease(max(0, (f - 9) / 7)) * .97), mat)
                    pic(f"{n}_{P.GLIDE + f:02d}", q)
                bpy.data.objects.remove(w.ob.pop("_" + mat))
                pic(f"{n}_rest", box([(xx, yy, z) for xx in (-4.3, 4.3) for yy in (-1.2, 5.05) for z in (0, 1.0)]) if king else q)
            else:
                if king:
                    pic(f"{n}_rest", box([(xx, yy, z) for xx in (-4.3, 4.3) for yy in (-1.2, 5.05) for z in (0, 1.0)]))
                else:
                    pic(f"{n}_rest", join(*[box(corners(*W.sq(b), m["before"][a])) for a, b in m["slides"]]))
            (d / f"{n}_done").touch()


# ------------------------------------------------------------------------------------------------ the splinters
def brk(width=1080, spp=12, step=1, a=None, z=None, out="break"):
    """one camera, from the pawn's first step to the bishop among the falling splinters"""
    f0, f1, f2 = P.frame_of(P.BREAK), P.frame_of(P.MATE), P.frame_of(P.SHOTS[4][0])
    fr = [f for f in range(f0 - P.GLIDE + 1, f2) if (a is None or f >= a) and (z is None or f < z) and (f - f0) % step == 0]
    d = B / out
    fr = [f for f in fr if not (d / f"{f}.npz").exists()]
    if not fr:
        return
    import sim
    bpy = W.bpy
    w = W.World(GAME[20]["after"], tilt=15, **P.LIGHT["face"])
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    place(w, "face", width, spp)
    w.sc.render.use_motion_blur, w.sc.render.motion_blur_shutter = True, .5
    bu = queen_burst()
    V, N, _ = W.read_ply("pawn")
    b2 = sim.Burst(V.astype(float), N.astype(float), (2.5, .5), (.6, .6, 0), (-.25, -.25, .3), n=130, ndust=220, seed=9, power=.9, up=.9, avoid=[(2.5, .5, .33), (2.5, 1.5, .4)])
    pawn, queen, bishop = w.ob["h6"], w.ob["g5"], w.ob["c1"]
    t2 = lambda f: 0 if f <= f1 else .06 * min(f - f1, 2) + .03 * min(max(f - f1 - 2, 0), 2) + .009 * max(f - f1 - 4, 0)
    for f in fr:
        if (d / f"{f}.npz").exists():
            continue
        move_to(w, pawn[0], lambda e: way("h6", "g5", "p", (f + e - f0 + P.GLIDE) / P.GLIDE, .05))
        move_to(w, bishop[0], lambda e: way("c1", "g5", "b", (f + e - f1 + 11) / 11, .05))
        for o in queen:
            o.hide_render = f >= f0
        for o in pawn:
            o.hide_render = f >= f1
        if f >= f0:
            shards(w, *bu.mesh(P.tau(f) + .004))
        if f >= f1:
            shards(w, *b2.mesh(t2(f) + .02), "bshard")
        shoot(w, d / f"{f}.npz")


def views(width=1080, spp=20, which=("face", "king", "above")):
    """the still cameras; they come alive later (light, depth, crack)"""
    if "face" in which and not (B / "views/face.npz").exists():
        w = W.World(GAME[20]["after"], hl=("h5", "g5"), tilt=15, **P.LIGHT["face"])
        place(w, "face", width, spp)
        shoot(w, B / "views/face.npz")


if __name__ == "__main__":
    L.one_thread()
    a = sys.argv[1:]
    n = [int(x) for x in a[1:] if x.isdigit()]
    if a[0] == "stills":
        stills(*n, *[x for x in a[1:] if not x.isdigit()])
    if a[0] == "board":
        board(*n)
    if a[0] == "break":
        brk(*n)
    if a[0] == "views":
        views(*n)
