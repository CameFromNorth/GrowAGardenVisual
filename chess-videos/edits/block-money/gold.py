"""The treasure: every white piece that Black takes turns into blocks of gold that fly over the board and fall on the terrace behind his king.
Rigid bodies (Bullet inside Blender), 30 frames a second -> build/edits/block-money/gold.npz: NAME = (frames, blocks, 7) place and quaternion, frame 0 = the capture."""
import math

import bpy
import numpy as np

import plan as P
import world as W

GRAV = 22.0
# name, square, blocks, height of the piece, middle of the heap (x, y), spread
GROUPS = [("pawn1", None, 10, 0, (.9, 5.8), (.8, .35)), ("bishop", "b5", 80, 1.35, (-1.1, 6.1), (.55, .30)), ("pawn2", None, 10, 0, (-.2, 5.7), (1.2, .3)),
          ("rook1", "g1", 115, 1.0, (.35, 6.1), (.55, .30)), ("rook2", "a1", 115, 1.0, (-.5, 6.15), (.5, .28)), ("queen", "f6", 210, 1.5, (-.35, 6.1), (.55, .30))]
FR = 84


def body(o, kind, shape="BOX", **kw):
    bpy.context.view_layer.objects.active = o
    for q in bpy.context.selected_objects:
        q.select_set(False)
    o.select_set(True)
    bpy.ops.rigidbody.object_add(type=kind)
    rb = o.rigid_body
    rb.collision_shape = shape
    rb.friction, rb.restitution = 1.0, .08
    rb.use_margin, rb.collision_margin = True, .004
    for k, v in kw.items():
        setattr(rb, k, v)
    return rb


def cube(name, lo, hi):
    lo, hi = np.array(lo, float), np.array(hi, float)
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    me.vertices.foreach_set("co", (np.array([v.co for v in me.vertices]) * (hi - lo)).astype(np.float32).ravel())
    o = W.obj(name, me, (lo + hi) / 2)
    return o


def run(rest, name, square, n, height, heap, spread, rng):
    """rest (k, 7) = blocks that already lie there; returns (FR, k + n, 7)"""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = 30
    sc.frame_start, sc.frame_end = 1, FR + 40
    sc.gravity = (0, 0, -GRAV)
    bpy.ops.rigidbody.world_add()
    rw = sc.rigidbody_world
    rw.substeps_per_frame, rw.solver_iterations = 12, 20
    rw.point_cache.frame_start, rw.point_cache.frame_end = 1, FR + 40
    for i, (lo, hi) in enumerate((((-4.5, 3, -2), (4.5, 8.05, 0)), ((-4.5, 4, 0), (-4, 8.05, 1.5)), ((4, 4, 0), (4.5, 8.05, 1.5)), ((-4.5, 7.55, 0), (4.5, 8.05, 1.7)), ((-9, 3, 0), (9, 4.42, 6)))):
        body(cube(f"s{i}", lo, hi), "PASSIVE")
    me = bpy.data.meshes.new("g")
    src = cube("proto", (-W.G / 2,) * 3, (W.G / 2,) * 3)
    me = src.data
    objs, T0 = [], []
    for q in rest:
        o = W.obj("r", me, q[:3])
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = q[3:]
        body(o, "ACTIVE", use_deactivation=True, linear_damping=.25, angular_damping=.5)
        objs.append(o)
    path = np.zeros((FR + 41, n, 7))
    kin = np.zeros(n, int)
    sq = P.sq(square) if square else None
    for i in range(n):
        o = W.obj("n", me)
        o.rotation_mode = "QUATERNION"
        rb = body(o, "ACTIVE", linear_damping=.10, angular_damping=.5)
        to = np.array([np.clip(rng.normal(heap[0], spread[0]), -3.6, 3.6), np.clip(rng.normal(heap[1], spread[1]), 4.9, 7.2), .4])
        ax = rng.normal(0, 1, 3)
        ax /= np.linalg.norm(ax)
        spin = rng.uniform(2, 9)
        a0 = rng.uniform(0, 6)
        if square:
            a, r = rng.uniform(0, 6.28), .30 * math.sqrt(rng.uniform(0, 1))
            p0 = sq + [r * math.cos(a), r * math.sin(a), rng.uniform(.1, height)]
            T = (.42 + .041 * np.linalg.norm(to - p0)) * rng.uniform(.86, 1.30)
            delay = rng.uniform(0, .10)
        else:
            p0, T, delay = to + [0, 0, 1.5 + i * .3], .55, 0
        v = (to - p0) / T
        v[2] = (to[2] - p0[2] + .5 * GRAV * T * T) / T
        k_end = 2
        for k in range(0, FR + 1):
            t = max(0.0, k / 30 - delay)
            p = p0 + v * t - [0, 0, .5 * GRAV * t * t]
            q = np.r_[math.cos((a0 + spin * t) / 2), ax * math.sin((a0 + spin * t) / 2)]
            path[k, i] = np.r_[p, q]
            k_end = k
            if (square and p[1] > 4.62 and v[2] - GRAV * t < 0) or (not square and k >= 2):
                break
        kin[i] = k_end
        for k in range(max(0, k_end - 3), k_end + 1):
            o.location, o.rotation_quaternion = path[k, i, :3], path[k, i, 3:]
            o.keyframe_insert("location", frame=k + 1)
            o.keyframe_insert("rotation_quaternion", frame=k + 1)
        rb.kinematic = True
        o.keyframe_insert("rigid_body.kinematic", frame=1)
        o.keyframe_insert("rigid_body.kinematic", frame=k_end)
        rb.kinematic = False
        o.keyframe_insert("rigid_body.kinematic", frame=k_end + 1)
        objs.append(o)
    out = np.zeros((FR, len(objs), 7), np.float32)
    k0 = len(rest)
    for f in range(FR + 30):
        sc.frame_set(f + 1)
        dg = bpy.context.evaluated_depsgraph_get()
        for i, o in enumerate(objs):
            if i >= k0 and f <= kin[i - k0]:
                r = path[f, i - k0]
            else:
                m = o.evaluated_get(dg).matrix_world
                q = m.to_quaternion()
                r = (*m.to_translation(), *q)
            out[min(f, FR - 1), i] = r                   # the last frame is the picture at rest
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    rest, res = np.zeros((0, 7)), {}
    for g in GROUPS:
        out = run(rest, *g, rng)
        rest = out[-1].copy()
        lost = (rest[:, 2] < -.5).sum()
        up = rest[rest[:, 2] > -.1]
        print(g[0], out.shape, "top %.2f" % rest[:, 2].max(), "front %.2f" % up[:, 1].min(), "fallen", lost, flush=True)
        res[g[0]] = out
    np.savez_compressed(P.OUT / "gold.npz", **res)
