"""The cloak: real cloth over hidden shoulders, arms and legs, simulated once over the whole shot -> build/.../cloak.npy (frames, points, 3).
sim.py [last frame]"""
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix

import kit as K
import plan3d as P

NA, NR, PRE = 128, 46, 30                                 # columns round, rows down, frames to settle before the shot
SPAN = 173                                               # degrees to each side from the middle of the back: a gap in front
SLIT = 86                                                # the hands come out here
ZS = .815                                                # so high the opening for the arms begins
ZC = .56
ZN = .935                                                # collar


def garment():
    """points (rows x columns), faces, uv = metres along the hem / down, pinned rows. The body looks to +y, the back is -y"""
    a = np.radians(np.linspace(-SPAN, SPAN, NA))         # 0 = back
    s = np.linspace(0, 1, NR)
    train = .10 * np.clip(np.cos(a), 0, 1) ** 1.5
    V = np.zeros((NR, NA, 3))
    # profile: collar, over the shoulders, down, out over the floor
    for j, q in enumerate(a):
        side = abs(np.sin(q))
        w = .335 + .075 * side ** 2
        pr = K.spline([(.232, ZN), (.27, ZN - .035), (w * .92, ZN - .115), (w + .03, ZN - .24), (w + .075, .42), (w + .12, .05), (w + .15, .016), (w + .215 + .7 * train[j], .012)], 10)
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(pr, axis=0).T))]
        l = s * d[-1]
        r, z = np.interp(l, d, pr[:, 0]), np.interp(l, d, pr[:, 1])
        fold = np.clip((s - .06) / .5, 0, 1) ** 1.2
        r = r + fold * (.040 * np.sin(q * 10 + .8 * np.sin(3 * q)) + .010 * np.sin(q * 21 + 1))
        V[:, j] = np.stack([r * np.sin(q), -r * np.cos(q), z], 1)
    F = K.grid_faces(NR, NA).tolist()
    G = V.copy()
    cum = np.concatenate([np.zeros((NR, 1)), np.cumsum(np.linalg.norm(np.diff(G, axis=1), axis=2), 1)], 1)
    down = np.concatenate([np.zeros((1, NA)), np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=2), 0)], 0)
    hem = down[-1:] - down
    ed = np.minimum(np.minimum(cum, cum[:, -1:] - cum), hem)
    # the arms: from the shoulder down the cloak is open at +-SLIT: that column is doubled, the front panels use the new points
    V = V.reshape(-1, 3)
    extra, twin = [], []
    for sg in (-1, 1):
        c = int(np.argmin(abs(np.degrees(a) - sg * SLIT)))
        r0 = int(np.argmax(G[:, c, 2] < ZS))
        ed = np.minimum(ed, np.hypot(cum - cum[:, c:c + 1], np.maximum(0, down[r0] - down)))
        new = {}
        for i in range(r0 + 1, NR):
            new[i] = NR * NA + len(extra)
            extra.append(V[i * NA + c].copy())
            twin.append(i * NA + c)
        front = c if sg > 0 else c - 1
        for k, f in enumerate(F):
            if k % (NA - 1) == front:
                F[k] = [new.get(v // NA, v) if v < NR * NA and v % NA == c else v for v in f]
        for i, v in new.items():
            o = .100 * np.clip((ZS - V[twin[v - NR * NA], 2]) / .10, 0, 1) * np.clip((V[twin[v - NR * NA], 2] - .30) / .15, .12, 1)
            for d in range(-5, 6):                       # opened round the arm, the neighbours follow
                w = o * (1 - abs(d) / 6)
                if d:
                    V[i * NA + c + d, 1] += w * (1 if d * sg > 0 else -1)
            V[i * NA + c, 1] -= o
            extra[v - NR * NA][1] += o
    uv = np.stack([ed.ravel(), np.where(hem.ravel() < .07, cum.ravel(), down.ravel())], 1)
    pin = list(range(NA * 2))                            # the collar, and the chest: closed in front down to ZC, open like a tent below
    for i in range(2, NR):
        if G[i, 0, 2] > ZC:
            for j in (0, 1, 2, NA - 3, NA - 2, NA - 1):
                V[i * NA + j, 1] -= .035 * np.clip((ZN - G[i, 0, 2]) / .1, 0, 1)
                pin.append(i * NA + j)
    return np.vstack([V, extra]), np.array(F), np.vstack([uv, uv[twin]]), np.array(pin)


def body_prof():
    z = np.array([-.35, -.12, .10, .22, .36, .55, .70, .85, .93, .96, 1.0])      # below the foot it goes on, so that no hem is caught on it
    r = np.array([.380, .380, .375, .355, .30, .25, .22, .205, .212, .25, .30])
    return np.c_[r + .004, z]


def capsule(name, n=1):
    V, F = K.lathe([(max(1e-3, np.sin(q)), -np.cos(q)) for q in np.linspace(0, np.pi, 14)], 20)
    return K.obj(name, K.mesh(name, V, F))


def put(o, a, b, r, f, r2=None):
    """capsule-like body from a to b"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    z = K.unit(d)
    x = K.unit(np.cross(z, [0.03, 1, .02]))
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x * r, np.cross(z, x) * (r2 or r), z * (np.linalg.norm(d) / 2 + r * .6), (a + b) / 2
    o.matrix_world = Matrix(M)
    o.keyframe_insert("location", frame=f)
    o.keyframe_insert("rotation_quaternion", frame=f)
    o.keyframe_insert("scale", frame=f)


def collide(o, thick=.012, fr=12):
    m = o.modifiers.new("c", "COLLISION")
    o.collision.thickness_outer, o.collision.thickness_inner = thick, .05
    o.collision.cloth_friction = fr


def main(last, sit=False):
    P.SPIN = False
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = P.FPS
    sc.gravity = (0, 0, -17)                             # heavy cloth
    V, F, uv, pin = garment()
    np.savez(P.BUILD / "cloak_mesh.npz", V=V, F=F, uv=uv)
    c = K.obj("cloak", K.mesh("cloak", V, F))
    g = c.vertex_groups.new(name="pin")
    g.add([int(i) for i in pin], 1.0, "REPLACE")
    floor = K.obj("floor", K.mesh("floor", [(-9, -9, 0), (9, -9, 0), (9, 9, 0), (-9, 9, 0)], [(0, 1, 2, 3)]))
    body = K.obj("body", K.mesh("body", *K.lathe(body_prof(), 40)))
    sh = [capsule(f"sh{i}") for i in range(2)]
    toes = [capsule(f"toe{i}") for i in range(2)]
    legs = [capsule(f"leg{i}") for i in range(2)]
    arms = [capsule(f"arm{i}") for i in range(4)]
    for o in [body, c, *sh, *legs, *toes, *arms]:
        o.rotation_mode = "QUATERNION"
    for o in (floor, body, *sh, *legs, *toes, *arms):
        collide(o, .010, 30 if o == floor else 6)
    n0 = -PRE
    for f in range(n0, last + 1):
        t = P.END if sit else max(0, f) / P.FPS
        M = P.frame(t)
        w = lambda p: M[:3, :3] @ np.asarray(p, float) + M[:3, 3]
        for o in (body, c):
            o.matrix_world = Matrix(M)
            o.keyframe_insert("location", frame=f)
            o.keyframe_insert("rotation_quaternion", frame=f)
        ft = P.feet(t)
        for i, sg in enumerate((-1, 1)):
            put(sh[i], w((sg * .05, 0, .83)), w((sg * .23, 0, .775)), .105, f, .13)
            hip = w((sg * .12, 0, .50))
            fo = ft[i]
            d = np.array([-np.sin(fo[4]), np.cos(fo[4]), 0])
            an = fo[:3] + [0, 0, .13]
            put(legs[i], hip, an, .085, f, .10)
            put(toes[i], fo[:3] + d * -.03 + [0, 0, .07], fo[:3] + d * .15 + [0, 0, .055 + .15 * np.sin(fo[3])], .062, f)
            h, e = P.arm(t, sg)
            put(arms[2 * i], w(P.SHOULDER * [sg, 1, 1]), w(e), .070, f)
            put(arms[2 * i + 1], w(e), w(h), .058, f)
    for a in bpy.data.actions:
        for fc in (a.fcurves if hasattr(a, "fcurves") else [q for l in a.layers for s in l.strips for b in s.channelbags for q in b.fcurves]):
            for k in fc.keyframe_points:
                k.interpolation = "LINEAR"
    m = c.modifiers.new("cloth", "CLOTH")
    s, k = m.settings, m.collision_settings
    s.quality, s.mass = 7, .55
    s.tension_stiffness = s.compression_stiffness = 40
    s.shear_stiffness, s.bending_stiffness = 8, .55
    s.tension_damping = s.compression_damping = s.shear_damping = 8
    s.bending_damping, s.air_damping = .9, .8
    s.vertex_group_mass = "pin"
    k.collision_quality, k.distance_min = 3, .012
    k.use_self_collision, k.self_distance_min, k.self_friction = True, .010, 4
    m.point_cache.frame_start, m.point_cache.frame_end = n0, last
    out, t0 = [], time.time()
    X = np.zeros(len(V) * 3, np.float32)
    for f in range(n0, last + 1):
        sc.frame_set(f)
        if f >= 0:
            d = c.evaluated_get(bpy.context.evaluated_depsgraph_get())
            d.data.vertices.foreach_get("co", X)
            M = np.array(d.matrix_world)
            out.append((X.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]).astype(np.float32))
        if f % 5 == 0:
            print("SIM", f, "%.0f s" % (time.time() - t0), flush=True)
    A = np.array(out)
    if sit:                                              # how the cloak falls when he simply sits there: the end of the spin goes over into this
        np.save(P.BUILD / "cloak_sit.npy", A[-1] - P.pose(P.END)["p"].astype(np.float32))
        return
    np.save(P.BUILD / "cloak.npy", A)
    print("cloak", A.shape, np.abs(A[1:] - A[:-1]).max(), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["sit"]:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else P.NF)
    main(70, True)
