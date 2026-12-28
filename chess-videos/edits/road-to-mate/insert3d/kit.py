"""Small helpers: meshes from arrays, tubes, a node wrapper (from edits/snow-king/world.py)."""
import bpy
import numpy as np


def mesh(name, V, F, mats=(), smooth=True, mi=None, uv=None):
    me = bpy.data.meshes.new(name)
    V, F = np.asarray(V, np.float32), np.asarray(F, np.int32)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    me.loops.add(F.size)
    me.loops.foreach_set("vertex_index", F.ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, F.size, F.shape[1], dtype=np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.full(len(F), smooth))
    for m in mats:
        me.materials.append(m)
    if mi is not None:
        me.polygons.foreach_set("material_index", np.asarray(mi, np.int32))
    if uv is not None:
        me.uv_layers.new(name="uv").data.foreach_set("uv", np.asarray(uv, np.float32)[F.ravel()].ravel())
    return me


def obj(name, me, loc=(0, 0, 0), parent=None):
    o = bpy.data.objects.new(name, me)
    o.location = loc
    bpy.context.scene.collection.objects.link(o)
    if parent:
        o.parent = parent
    return o


def grid_faces(a, b, wrap=False):
    i, j = np.meshgrid(np.arange(a - 1), np.arange(b if wrap else b - 1), indexing="ij")
    k = (j + 1) % b
    return np.stack([i * b + j, i * b + k, (i + 1) * b + k, (i + 1) * b + j], -1).reshape(-1, 4)


def unit(v):
    return v / np.maximum(1e-9, np.linalg.norm(v, axis=-1, keepdims=True))


def tubes(P, r, seg=6):
    """many tubes at once: P (n, k, 3), r (n, k)"""
    P = np.asarray(P, float)
    n, k, _ = P.shape
    r = np.broadcast_to(np.asarray(r, float), (n, k))
    T = unit(np.gradient(P, axis=1))
    ref = np.where(np.abs(T[..., 2:3]) < .92, np.array([0, 0, 1.0]), np.array([1.0, 0, 0]))
    A = unit(np.cross(T, ref))
    B = np.cross(T, A)
    q = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    V = P[:, :, None] + r[..., None, None] * (np.cos(q)[:, None] * A[:, :, None] + np.sin(q)[:, None] * B[:, :, None])
    f = grid_faces(k, seg, True)
    F = (f[None] + np.arange(n)[:, None, None] * k * seg).reshape(-1, 4)
    return V.reshape(-1, 3), F


def lathe(prof, seg=96):
    """prof: (radius, z) from bottom to top"""
    p = np.asarray(prof, float)
    q = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    V = np.stack([p[:, None, 0] * np.cos(q), p[:, None, 0] * np.sin(q), np.broadcast_to(p[:, None, 1], (len(p), seg))], -1)
    return V.reshape(-1, 3), grid_faces(len(p), seg, True)


def spline(pts, n=12):
    a = np.asarray(pts, float)
    q = np.vstack([2 * a[:1] - a[1:2], a, 2 * a[-1:] - a[-2:-1]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    seg = lambda a, b, c, d: .5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
    return np.vstack([seg(*q[i:i + 4]) for i in range(len(a) - 1)] + [a[-1:]])


def join(parts):
    V, F, o = [], [], 0
    for v, f in parts:
        V.append(v)
        F.append(np.asarray(f) + o)
        o += len(v)
    return np.vstack(V), np.vstack(F)


class Nodes:
    def __init__(s, name):
        s.mat = bpy.data.materials.new(name)
        s.mat.use_nodes = True
        s.t = s.mat.node_tree
        s.t.nodes.clear()

    def link(s, v, sock):
        if isinstance(v, bpy.types.NodeSocket):
            s.t.links.new(v, sock)
        else:
            try:
                sock.default_value = v
            except (TypeError, ValueError):
                sock.default_value = (*v, 1.0)

    def n(s, kind, out=0, sets=None, **inp):
        nd = s.t.nodes.new(kind)
        for k, v in (sets or {}).items():
            setattr(nd, k, v)
        for k, v in inp.items():
            s.link(v, nd.inputs[int(k[1:]) if k[0] == "i" and k[1:].isdigit() else k.replace("_", " ")])
        return nd.outputs[out] if out is not None else nd

    def m(s, op, a, b=0.0, c=0.0, clamp=False):
        nd = s.t.nodes.new("ShaderNodeMath")
        nd.operation, nd.use_clamp = op, clamp
        for i, v in enumerate((a, b, c)):
            s.link(v, nd.inputs[i])
        return nd.outputs[0]

    def step(s, v, a, b, x=0.0, y=1.0):
        nd = s.t.nodes.new("ShaderNodeMapRange")
        nd.interpolation_type = "SMOOTHSTEP"
        for i, q in enumerate((v, a, b, x, y)):
            s.link(q, nd.inputs[i])
        return nd.outputs[0]

    def mix(s, f, a, b, kind="MIX"):
        nd = s.t.nodes.new("ShaderNodeMix")
        nd.data_type, nd.blend_type = "RGBA", kind
        for i, v in ((0, f), (6, a), (7, b)):
            s.link(v, nd.inputs[i])
        return nd.outputs[2]

    def noise(s, vec, scale, detail=3.0, rough=.55, dist=0.0):
        return s.n("ShaderNodeTexNoise", 0, Vector=vec, Scale=scale, Detail=detail, Roughness=rough, Distortion=dist)

    def out(s, surf):
        nd = s.t.nodes.new("ShaderNodeOutputMaterial")
        s.t.links.new(surf, nd.inputs[0])
        return s.mat
