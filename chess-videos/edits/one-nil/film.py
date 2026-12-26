"""render the film's 3-D pictures, one EXR per frame or plate; files that exist are kept, so it can be stopped at any time

  python film.py TAG [scale=.75] [spp=8] [threads=2] [step=1] [shots=ATLMVDEFGHIS] [range=0-851] [plate=26]
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import plan as P
import world as W
from plan import G, bt, clamp, fr
from world import bpy, math
from mathutils import Matrix, Quaternion, Vector

arg = dict(a.split("=") for a in sys.argv[2:])
TAG = sys.argv[1]
SCALE, SPP, TH, STEP = float(arg.get("scale", .75)), int(arg.get("spp", 8)), int(arg.get("threads", 2)), int(arg.get("step", 1))
SPP_P, SPP_T, SCALE_T = int(arg.get("plate", 30)), int(arg.get("spt", 14)), float(arg.get("scale_t", 1.0))
ONLY = arg.get("shots", "ATLMVDEFGHIS")
R0, R1 = (int(x) for x in arg.get("range", f"0-{P.N}").split("-"))
DIR = P.OUT / TAG
DIR.mkdir(parents=True, exist_ok=True)
t0 = time.time()
say = lambda *a: print(round(time.time() - t0), *a, flush=True)

sc = W.setup(1080, 1920, SPP, TH, .03)
lib = W.build_statues()
W.build_grass(n=9000)
W.build_goal()
BALL = W.build_ball()
W.build_stadium()
W.build_screen()
W.build_crowd()
W.build_lights()
sc.render.use_motion_blur, sc.render.motion_blur_shutter = True, .5
OBJ = {}
for i, ch in G.kind.items():
    o = W.statue(lib, ch, i == P.HERO, f"s_{i}")
    o["statue"], o["yaw"] = 1, G.yaw(i)
    o.rotation_mode = "QUATERNION"
    OBJ[i] = o
RIMS = W.cold_rim([o for i, o in OBJ.items() if G.kind[i].islower()])
bpy.data.meshes  # keep
RAW = {}
SHARDS = {}                                               # id: [(object, centre, velocity, spin)]


def shards(i):
    if i in SHARDS:
        return SHARDS[i]
    k = G.kind[i].lower()
    if k not in RAW:
        RAW[k] = W.load_ply(W.KIND[k])
    mat = bpy.data.materials["marble" if G.kind[i].isupper() else "obsidian"]
    p = G.dead[i]
    m = G.plies[p - 1]
    d = P.sq(m.to_square) - P.sq(m.from_square)
    d = d / np.linalg.norm(d)
    r = np.random.default_rng(p)
    out = []
    for j, (c, v, f) in enumerate(W.fracture(*RAW[k], seed=p)):
        o = W.obj(f"shard_{i}_{j}", W.mesh(f"shard_{i}_{j}", v, f, True, mat))
        o.rotation_mode = "QUATERNION"
        rad = c * [1, 1, 0]
        vel = np.array([*d, 0]) * r.uniform(.6, 3.4) + rad / (np.linalg.norm(rad) + .1) * r.uniform(.8, 2.6) + [0, 0, r.uniform(.8, 3.4)]
        ax = r.normal(0, 1, 3)
        out.append((o, c, vel, ax / np.linalg.norm(ax) * r.uniform(2, 13)))
    SHARDS[i] = out
    return out


def drop_shards(keep):
    for i in [i for i in SHARDS if i not in keep]:
        for o, *_ in SHARDS.pop(i):
            m = o.data
            bpy.data.objects.remove(o)
            bpy.data.meshes.remove(m)


def statue_matrix(i, b):
    x, lean, hit = P.pose(i, b)
    q = Quaternion((0, 0, 1), OBJ[i]["yaw"])
    a = float(np.linalg.norm(lean))
    if a > 1e-6:
        q = Quaternion(Vector(lean / a), a) @ q
        x = x + [0, 0, P.RAD[G.kind[i].lower()] * math.sin(a) * .9]
    if i == P.KING and b > P.FALL0:
        t, R = P.king_fall(b), P.RAD["k"]
        d = P.FALL
        f = Quaternion((-d[1], d[0], 0), t)
        x = np.array([x[0] + d[0] * R, x[1] + d[1] * R, 0]) + np.array(f @ Vector((-d[0] * R, -d[1] * R, 0)))
        q = f @ q
    return x, q, hit


def key(o, f, loc, q=None, scale=None):
    o.location = loc
    o.keyframe_insert("location", frame=f)
    if q is not None:
        o.rotation_quaternion = q
        o.keyframe_insert("rotation_quaternion", frame=f)
    if scale is not None:
        o.scale = (scale,) * 3
        o.keyframe_insert("scale", frame=f)


ANIM = set()


def apply(f, still=None):
    """put the world into the state of frame f; still = ply: everything at rest after that ply"""
    global ANIM
    for o in ANIM:
        if o.name in bpy.data.objects:
            o.animation_data_clear()
    ANIM = set()
    b = bt(f) if still is None else (P.LAND[still] if still else 11.0)       # still: no fragments, no slide
    sc.frame_set(int(f))
    alive = set()
    for i, o in OBJ.items():
        x, q, hit = statue_matrix(i, b)
        if still is not None and hit is not None:
            hit = 9
        o.hide_render = hit is not None
        o.location, o.rotation_quaternion = x, q
        if still is not None:
            continue
        x1, q1, _ = statue_matrix(i, bt(f + 1))
        x0, q0, _ = statue_matrix(i, bt(f - 1))
        if hit is None and (np.abs(x1 - x0).max() > 1e-4 or q1.rotation_difference(q0).angle > 1e-3):
            for g, x_, q_ in ((f - 1, x0, q0), (f, x, q), (f + 1, x1, q1)):
                key(o, g, x_, q_)
            ANIM.add(o)
        if hit is not None and hit < P.SHARD:
            alive.add(i)
            base = np.array(x)
            for o_, c, v, w in shards(i):
                for g in (-1, 0, 1):
                    t = max(0.0, hit + g / 30)
                    p = base + c + v * [1, 1, 0] * (1 - math.exp(-2.2 * t)) / 2.2 + [0, 0, v[2] * t - 4.9 * t * t]
                    p[2] = max(p[2], .03)
                    a = float(np.linalg.norm(w)) * t
                    key(o_, f + g, p, Quaternion(Vector(w / np.linalg.norm(w)), a), 1 - P.smooth((t - .26) / (P.SHARD - .26)))
                ANIM.add(o_)
    drop_shards(alive)
    # ball and net
    p, push, roll = P.ball(b if still != 33 else 54)
    BALL.rotation_mode = "XYZ"
    BALL.location, BALL.rotation_euler = p, (roll, .3, .9)
    if still is None and b > 46:
        for g in (-1, 0, 1):
            p_, _, r_ = P.ball(bt(f + g))
            BALL.location, BALL.rotation_euler = p_, (r_, .3, .9)
            BALL.keyframe_insert("location", frame=f + g)
            BALL.keyframe_insert("rotation_euler", frame=f + g)
        ANIM.add(BALL)
    if abs(push - apply.push) > 1e-4:
        W.set_net(tuple(P.HIT) if b < 52.4 else (P.HIT[0], .2), push)
        apply.push = push
    # light
    n = P.shot(int(f))[1]
    vis = P.smooth((b - 41.36) / .30) if n == "V" else 0.0
    goal = P.smooth((b - 47.2) / .8) if n == "E" else 1.0 if n in "FG" else .55 if n == "I" else 0.0
    flash = 1.1 * math.exp(-(b - 48) * 4.5) * (1 - P.smooth((b - 48.15) / .30)) if n == "E" and b >= 48 else 0.0
    hero = 7 + 2 * vis + (3 * P.smooth((b - 46.5) / 1.2) * (1 - P.smooth((b - 48.05) / .38)) if n == "E" else 0) + 5 * flash
    if still is not None:
        vis = goal = flash = 0
        hero = 7 if still != 33 else 4.5
    W.light(goal, vis, hero, tuple(OBJ[P.HERO].location), flash, 1.0, RIMS)
    bpy.data.objects["ads"].hide_render = n == "G"        # the camera stands where the boards are
    if n == "G":                                          # light from the far side: net and water are edged, not flat
        for k, v in dict(flood0=.08, flood1=.10, flood2=4.6, flood3=4.2, flood4=1.1, flood5=1.6).items():
            o, e = W.LAMPS[k]
            o.data.energy = e * v if k != "flood3" else W.LAMPS["flood2"][1] * v
    # camera
    if still is None:
        c0 = None
        for g in (f - 1, f + 1, f):
            c = P.camera(f if P.shot(int(clamp(g, 0, P.N - 1)))[0] != P.shot(int(f))[0] else g)
            W.camera(c["loc"], c["target"], c["hfov"], c["fstop"], c["focus"], c["roll"])
            cam = sc.camera
            cam.keyframe_insert("location", frame=g)
            q = cam.rotation_quaternion.copy()
            if c0 is not None and c0.dot(q) < 0:
                q = -q
                cam.rotation_quaternion = q
            c0 = q
            cam.keyframe_insert("rotation_quaternion", frame=g)
        ANIM.add(cam)


apply.push = 0.0


# ------------------------------------------------------------------------------------------------ the high camera: only what moves is rendered
import fx                                                 # noqa: E402

TCAM = fx.Cam(P.TAC["loc"], P.TAC["target"], P.TAC["hfov"], 1080, 1920)
SUN = [np.array(q.location) for n, (q, e) in W.LAMPS.items() if n in ("flood0", "flood1")]


def influence(x, y, z, h, r):
    """pixels (at 1080 x 1920) that a statue standing at x, y touches: itself and its long shadows"""
    p = [(x + a * r, y + b * r, z + c * h) for a in (-1, 1) for b in (-1, 1) for c in (0, 1)]
    for s in SUN:
        k = min((z + h) / (s[2] - z - h), .5)
        q = np.array([x, y]) + (np.array([x, y]) - s[:2]) * k
        p += [(q[0] + a * r, q[1] + b * r, 0) for a in (-1, 1) for b in (-1, 1)]
    q = TCAM.p(np.array(p))
    return [q[:, 0].min() - 8, q[:, 1].min() - 8, q[:, 0].max() + 8, q[:, 1].max() + 8]


def box_union(B):
    B = np.array(B)
    x0, y0, x1, y1 = B[:, 0].min(), B[:, 1].min(), B[:, 2].max(), B[:, 3].max()
    return [int(max(0, x0)) // 8 * 8, int(max(0, y0)) // 8 * 8, int(min(1080, x1 + 8)) // 8 * 8, int(min(1920, y1 + 8)) // 8 * 8]


def region(ply, f=None):
    """box of everything that changes: ply p as a whole (f None) or at frame f"""
    B = []
    b = bt(f) if f is not None else None
    for p in ([ply] if f is None else [q for q in P.LAND if P.LAND[q] - P.DUR[q] < b < P.LAND[q] + P.SHARD / P.SEC]):
        for i in G.kind:
            k = G.kind[i].lower()
            for q, a, z in G.moves[i]:
                if q != p:
                    continue
                r = P.RAD[k] * 1.15 if i != P.HERO else 1.3
                B.append(influence(*P.sq(a), 0, P.TOPZ[k], r))
                B.append(influence(*P.sq(z), 0, P.TOPZ[k], r) if f is None else influence(*P.pose(i, b)[0], P.TOPZ[k], r * 1.25))
            if G.dead.get(i) == p:
                x, _, hit = P.pose(i, P.LAND[p] - P.DUR[p])
                B.append(influence(x[0], x[1], 0, P.TOPZ[k], P.RAD[k] * 1.15))
                hit = P.pose(i, b)[2] if f is not None else None
                if hit is not None and hit < P.SHARD:
                    c = np.array([tuple(o.location) for o, *_ in SHARDS.get(i, [])] or [x])
                    q = TCAM.p(c)
                    B.append([q[:, 0].min() - 26, q[:, 1].min() - 26, q[:, 0].max() + 26, q[:, 1].max() + 26])
    region.parts = [[round(float(v)) for v in q] for q in B]
    return box_union(B)


NETP = W.net_points()[0]


def changed(f0, f, cam):
    """shots with a resting camera: box of what is different at frame f from the picture of frame f0"""
    n = P.shot(f)[1]
    B = []
    pix = lambda q, m=10: B.append([q[:, 0].min() - m, q[:, 1].min() - m, q[:, 0].max() + m, q[:, 1].max() + m])
    for g in (f0, f):
        b = bt(g)
        if n == "I":
            x, q, _ = statue_matrix(P.KING, b)
            R, H = P.RAD["k"], P.TOPZ["k"]
            c = np.array([(a * R, d * R, h) for a in (-1, 1) for d in (-1, 1) for h in (0, H * .8)] + [(a * .2, d * .1, H) for a in (-1, 1) for d in (-1, 1)])
            c = np.array([np.array(q @ Vector(v)) + x for v in c])
            s = [v + (v - W_) * v[2] / (W_[2] - v[2]) for v in c for W_ in SUN]
            pix(cam.p(np.vstack([c, np.array(s) * [1, 1, 0]])))
        else:
            p, push, _ = P.ball(b)
            pix(cam.p(p + np.array([(a, d, e) for a in (-1, 1) for d in (-1, 1) for e in (-1, 1)]) * P.BR))
    if n in "FG":
        a, z = (W.push_net(NETP, tuple(P.HIT), P.ball(bt(g))[1]) for g in (f0, f))
        m = np.abs(a - z).max(1) > .004
        if m.any():
            pix(cam.p(np.vstack([a[m], z[m]])))
    changed.parts = [[round(float(v)) for v in q] for q in B]
    return box_union(B)


def shoot(path, w, h, spp, box=None, seed=0):
    if path.exists():
        return
    if "polite" in arg:                                   # give the machine back between two pictures when another film starts
        import polite
        if polite.busy(.6) and polite.busy(3.0, 1.0):
            say("another render has started: stopping here")
            META.write_text(json.dumps(meta))
            sys.exit(3)
    r = sc.render
    r.resolution_x, r.resolution_y = w, h
    sc.cycles.samples, sc.cycles.seed = spp, seed
    r.use_border = r.use_crop_to_border = box is not None
    if box:
        r.border_min_x, r.border_max_x = box[0] / 1080, box[2] / 1080
        r.border_min_y, r.border_max_y = 1 - box[3] / 1920, 1 - box[1] / 1920
    tmp = path.with_name("tmp_" + path.name)
    W.render(tmp)
    tmp.rename(path)
    say(path.name, w, h, spp, box or "")


wh = lambda k: (int(round(1080 * k / 2)) * 2, int(round(1920 * k / 2)) * 2)
say("built")
META = DIR / "regions.json"
meta = json.loads(META.read_text()) if META.exists() else {}
meta["scale"], meta["scale_t"] = SCALE, SCALE_T
META.write_text(json.dumps(meta))
todo = [f for f in range(R0, R1) if P.shot(f)[1] in ONLY and (f % (int(arg.get("stept", 1)) if P.shot(f)[1] == "T" else STEP) == 0)]


def tactical_camera():
    c = P.TAC
    cam = sc.camera
    if cam:
        cam.animation_data_clear()
    W.camera(c["loc"], c["target"], c["hfov"])


if any(P.shot(f)[1] in "TH" for f in todo):               # plates: start position whole, then every ply where it changes the picture
    b0, b1 = bt(min(f for f in todo if P.shot(f)[1] in "TH")), bt(max(f for f in todo if P.shot(f)[1] in "TH"))
    tactical_camera()
    if any(P.shot(f)[1] == "T" for f in todo):
        first = P.ply_state(b0)
        for p in range(0, P.ply_state(min(b1, 41.4)) + 1):
            path = DIR / f"plate_{p:02d}.exr"
            if path.exists():
                continue
            apply(0, still=p)
            box = region(p) if p else None
            meta[f"plate_{p:02d}"] = box
            if box:
                meta[f"plate_{p:02d}_parts"] = region.parts
            shoot(path, *wh(SCALE_T), SPP_P, box)
            META.write_text(json.dumps(meta))
    if any(P.shot(f)[1] == "H" for f in todo) and not (DIR / "plate_33.exr").exists():
        apply(0, still=33)
        shoot(DIR / "plate_33.exr", *wh(SCALE_T), SPP_P)
if "S" in ONLY and any(P.shot(f)[1] == "S" for f in todo):
    if not (DIR / "plate_S.exr").exists():
        apply(P.N - 1)
        sc.camera.animation_data_clear()
        c = P.camera(P.N - 1)
        W.camera(c["loc"], c["target"], c["hfov"], c["fstop"], c["focus"])
        shoot(DIR / "plate_S.exr", *wh(SCALE_T), SPP_P)
for n in "FGI":                                           # the resting pictures of the goal, whole and in full size
    F = [f for f in todo if P.shot(f)[1] == n]
    if F and not (DIR / f"plate_{n}.exr").exists():
        f0 = fr(P.shot(F[0])[2])
        apply(f0)
        sc.render.motion_blur_shutter = .3
        shoot(DIR / f"plate_{n}.exr", *wh(SCALE_T), SPP_P + 6, None, f0)
SPPS = dict(A=.65, E=.8, L=.9)
for f in todo:
    n = P.shot(f)[1]
    path = DIR / f"f_{f:04d}.exr"
    if n in "HS" or path.exists():
        continue
    if n == "T":
        if not P.moving(bt(f)):
            continue
        apply(f)
        sc.render.motion_blur_shutter = .32               # short exposure: the statue stays readable while it glides
        tactical_camera()
        box = region(None, f)
        meta[f"f_{f:04d}"], meta[f"f_{f:04d}_parts"] = box, region.parts
        shoot(path, *wh(SCALE_T), SPP_T, box)
        META.write_text(json.dumps(meta))
    elif n in "FGI":
        f0 = fr(P.shot(f)[2])
        if f == f0 or (n == "I" and (bt(f) < P.FALL0 or f > fr(P.REST))):
            continue
        apply(f)
        sc.render.motion_blur_shutter = .3
        c = P.camera(f)
        box = changed(f0, f, fx.Cam(c["loc"], c["target"], c["hfov"], 1080, 1920, c["roll"]))
        meta[f"f_{f:04d}"], meta[f"f_{f:04d}_parts"] = box, changed.parts
        shoot(path, *wh(SCALE_T), SPP_T if n != "I" else max(3, round(SPP_T * .7)), box, f0)
        META.write_text(json.dumps(meta))
    else:
        apply(f)
        sc.render.motion_blur_shutter = .5
        shoot(path, *wh(SCALE), max(3, round(SPP * SPPS.get(n, 1))), None, f)
say("finished")
