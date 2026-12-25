"""Renders everything that is 3D into layers (npz with light groups and depth). Every picture that exists is skipped, so it can be stopped at any time.

The chessboard itself is flat and is drawn by flat.py; here are only the inserts.

film.py stills [w] [spp] h|c      his heart at home, his last picture            film.py views [w] [spp]      the queen in front of him, the king before the crack
film.py break [frame ...]         the splinters                                  film.py heart               the small heart for the flat board          film.py all"""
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
    """thrown wide; a splinter that would stand between the lens and the heart while time is slow is left out"""
    import sim
    V, N, _ = W.read_ply("queen")
    b = sim.Burst(V.astype(float), N.astype(float), HIT["at"], HIT["blow"], HIT["hit"], n=330, ndust=850, seed=5, power=1.85, avoid=[(.5, 2.5, .42), (2.5, 1.5, .40), (.5, .5, .33), (2.5, .5, .20)])
    c = P.CAMS["face"]
    o = c.px([(.5, 2.47, .86)])[0]
    b.keep = np.ones(len(b.parts), bool)
    for t in np.arange(.20, .66, .04):
        q = b.P[int(t / b.dt)]
        b.keep &= ~((np.linalg.norm((c.px(q) - o) / [1, 1.15], axis=1) < 88 + b.size * 260) & (np.linalg.norm(q - c.loc, axis=1) < 8.0) & (b.size > .02))
    b.late = np.where(b.P[90][:, 2] > 1.5)[0]
    b.late_side = np.random.default_rng(3).uniform(-1.7, 1.7, (len(b.late), 2))
    return b


def drop(w, mat):
    o = w.ob.pop("_" + mat, None)
    if o:
        W.bpy.data.objects.remove(o)


NEAR = [(.09, .60, 2.6, .115), (.91, .50, 2.9, .105), (.95, .84, 2.2, .125), (.17, .93, 2.25, .135), (.60, .98, 2.8, .125), (.03, .33, 3.2, .095), (.83, .29, 3.5, .075), (.33, .83, 3.4, .070), (.73, .75, 3.2, .065)]


def splinters(b, tau):
    """everything the queen leaves behind at tau"""
    return b.mesh(tau, keep=b.keep)


def lens(b, tau):
    """the large pieces close to the camera"""
    if not hasattr(b, "close"):
        b.near(P.CAMS["face"], NEAR)
    return b.close_at(tau)


def lying(b, n=64):
    """the splinters at rest, with those that reached the king"""
    from sim import rot
    V, F = b.mesh(3.6, keep=b.keep & (b.P[360][:, 2] < .3))
    r = np.random.default_rng(8)
    P_, F_, o = [V], [F], len(V)
    big = [k for k in range(len(b.parts)) if .030 < b.size[k] < .115]
    while n:
        x, y = r.uniform(-.1, 2.4), r.uniform(1.0, 2.35)
        if np.hypot(x - .5, y - 2.5) < .46 or np.hypot(x - 2.5, y - 1.5) < .42 or r.random() > .35 + .65 * (x + 2.4 - y) / 3:
            continue
        v, f = b.parts[r.choice(big)]
        q = r.normal(size=4)
        v = v @ rot((q / np.linalg.norm(q))[None])[0].T
        P_.append(v * r.uniform(.6, 1.05) + [x, y, 0] - [0, 0, v[:, 2].min() - .002])
        F_.append(f + o)
        o += len(v)
        n -= 1
    return np.vstack(P_), np.vstack(F_)


def place(w, name, width, spp, bounces=12):
    c = P.CAMS[name]
    cam = w.camera(tuple(c.loc), tuple(c.to), lens=c.lens, fstop=c.f, focus=math.dist(c.loc, c.focus) if c.focus is not None else None)
    w.setup(width, round(width * 16 / 9), spp, threads=int(os.environ.get("GH_THREADS", "1")), bounces=bounces)
    return cam


def shoot(w, out, crop=None, at=False, slim=False):
    """at: also keep where the crop sits in the picture"""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    tmp = out.with_suffix(".exr")
    w.render(tmp, crop)
    d = L.layers(tmp)
    if slim:                                             # one of many frames: the light of the joints goes into the room light, depth at half size
        d["key"] = d["key"].astype(np.float32) + .05 * d.pop("edge", 0)
        d["z2"] = d.pop("z")[::2, ::2]
        if "rim" in d:
            d["rim"] = d["rim"].mean(-1)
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
    if "h" in which and not (B / "stills/home.lay").exists():
        w = W.World(GAME[0]["before"], tilt=15, **P.LIGHT["home"])
        place(w, "home", width, spp)
        shoot(w, B / "stills/home.lay")
    if "b" in which and not (B / "stills/break.lay").exists():
        w = W.World(GAME[21]["after"], tilt=15, **P.LIGHT["face"])
        b = queen_burst()
        shards(w, *splinters(b, .33))
        shards(w, *lens(b, .33), "w")
        place(w, "face", width, spp)
        shoot(w, B / "stills/break.lay")
    if "c" in which and not (B / "stills/king.lay").exists():
        w = W.World(GAME[22]["after"], tilt=15, crack=(FRONT, 1.0), **P.LIGHT["king"])
        shards(w, *lying(queen_burst()))
        place(w, "king", width, spp)
        shoot(w, B / "stills/king.lay")


def ease(u):
    return u * u * (3 - 2 * u) if u < 1 else 1.0


def way(a, b, p, u, hop):
    (x0, y0), (x1, y1) = W.sq(a), W.sq(b)
    s = ease(min(1, max(0, u)))
    z = hop * 4 * s * (1 - s)
    return x0 + (x1 - x0) * s, y0 + (y1 - y0) * s, .002 + z


def move_to(w, o, f):
    """f(d) = place at d frames from the middle of the exposure"""
    o.animation_data_clear()
    for k in (-1, 0, 1):
        o.location = f(k * .5)
        o.keyframe_insert("location", frame=1 + k * .5)
    w.sc.frame_set(1)


# ------------------------------------------------------------------------------------------------ the splinters
def brk(width=810, spp=10, frames=None, out="break"):
    """one camera, from the pawn's first step to the bishop among the falling splinters"""
    f0, f1 = P.frame_of(P.BREAK), P.frame_of(P.MATE)
    fr = frames or P.break_frames()
    d = B / out
    fr = [f for f in fr if not (d / f"{f}.lay").exists()]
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
    b2 = sim.Burst(V.astype(float), N.astype(float), (2.5, .5), (.6, .6, 0), (-.25, -.25, .3), n=230, ndust=300, seed=9, power=1.6, up=.8, avoid=[(2.5, .5, .33), (2.5, 1.5, .4)])
    c = P.CAMS["face"]
    o = c.px([(2.5, .5, .75)])[0]
    b2.keep = np.ones(len(b2.parts), bool)               # the bishop that mates stays visible
    for t in np.arange(.16, .72, .04):
        q = b2.P[int(t / b2.dt)]
        b2.keep &= ~((np.linalg.norm((c.px(q) - o) / [1, 1.9], axis=1) < 105 + b2.size * 200) & (np.linalg.norm(q - c.loc, axis=1) < np.linalg.norm(np.array([2.5, .5, .75]) - c.loc) + .1) & (b2.size > .018))
    pawn, queen, bishop = w.ob["h6"], w.ob["g5"], w.ob["c1"]
    t2 = lambda f: 0 if f <= f1 else .08 * min(f - f1, 2) + .05 * min(max(f - f1 - 2, 0), 2) + .012 * max(f - f1 - 4, 0)
    for f in fr:
        if (d / f"{f}.lay").exists():
            continue
        move_to(w, pawn[0], lambda e: way("h6", "g5", "p", (f + e - f0 + P.GLIDE) / P.GLIDE, .05))
        move_to(w, bishop[0], lambda e: way("c1", "g5", "b", (f + e - f1 + 11) / 11, .05))
        for o in queen:
            o.hide_render = f >= f0
        for o in pawn:
            o.hide_render = f >= f1
        for q in ("shard", "w", "bshard"):               # the frames do not come in order: nothing stays from the one before
            drop(w, q)
        if f >= f0:
            shards(w, *splinters(bu, P.tau(f) + .004))
            shards(w, *lens(bu, P.tau(f) + .004), "w")
        if f >= f1:
            shards(w, *b2.mesh(t2(f) + .02, keep=b2.keep), "bshard")
        shoot(w, d / f"{f}.lay", slim=True)


def views(width=1080, spp=20):
    """the still cameras; they come alive later (light, depth, crack)"""
    if not (B / "views/face.lay").exists():
        w = W.World(GAME[20]["after"], hl=("h5", "g5"), tilt=15, **P.LIGHT["face"])
        place(w, "face", width, spp)
        shoot(w, B / "views/face.lay")
    if not (B / "views/king0.lay").exists():             # his last picture before the crack
        w = W.World(GAME[22]["after"], tilt=15, **P.LIGHT["king"])
        shards(w, *lying(queen_burst()))
        place(w, "king", width, spp)
        shoot(w, B / "views/king0.lay")


def heart_sprite():
    """the heart alone from the front, on nothing: for the king of the flat board"""
    w = W.World({}, **P.LIGHT["home"])
    V, F, ves = W.heart_mesh()
    me = W.mesh("heart", V, F, True, [w.M["heart"]])
    me.attributes.new("vessel", "FLOAT", "POINT").data.foreach_set("value", np.asarray(ves, np.float32))
    for o in list(W.bpy.data.objects):
        if o.type == "MESH":
            W.bpy.data.objects.remove(o)
    W.obj("heart", me, (0, 0, 0), group="heart")
    w.camera((0, -6, .4), (0, 0, 0), lens=185)
    w.setup(420, 420, 48, threads=1)
    w.sc.render.film_transparent = True
    t = B / "flat/heart.exr"
    t.parent.mkdir(exist_ok=True)
    w.render(t)
    r = L.load(t)
    np.savez_compressed(B / "flat/heart.npz", key=r["Combined_key"].astype(np.float16), heart=r["Combined_heart"].astype(np.float16), al=L.alpha(t).astype(np.float16))
    t.unlink()


def probe(name, w, spp, x0, y0, x1, y1):
    """a crop (in thousandths of the picture) of a still set-up, for looking at the glass"""
    k = dict(board=0, home=0, face=20, king=22)[name]
    wd = W.World(GAME[17]["after"] if name == "board" else GAME[k]["before" if k == 0 else "after"], tilt=38 if name == "board" else 15, **P.LIGHT[name])
    place(wd, name, w, spp)
    h = round(w * 16 / 9)
    (B / f"probe/{name}.lay").unlink(missing_ok=True)
    shoot(wd, B / f"probe/{name}.lay", [int(x0 * w / 1000), int(y0 * h / 1000), int(x1 * w / 1000), int(y1 * h / 1000)], True)


if __name__ == "__main__":
    L.few_threads()
    a = sys.argv[1:]
    n = [int(x) for x in a[1:] if x.isdigit()]
    if a[0] == "stills":
        stills(*n, *[x for x in a[1:] if not x.isdigit()])
    if a[0] == "look":                                   # look width spp frame frame ...   frames of the splinters into look/
        for f in n[2:]:
            brk(n[0], n[1], [f], "look")
    if a[0] == "probe":
        probe(a[1], *n)
    if a[0] == "break":
        brk(frames=n or None)                            # break [frame frame ...]
    if a[0] == "heart":
        heart_sprite()
    if a[0] == "views":
        views(*n)
    if a[0] == "all":                                    # everything, the pictures that decide first
        stills(1080, 18, "hc")
        views(1080, 18)
        heart_sprite()
        brk()
