"""The sunken stairs (Blender as bpy, Cycles). One square = 1 unit; every rank is a step, R deep: rank 8 lies under the surface, rank 1 on the sea floor.

Only solid things and their light are rendered here. Water (haze, sun shafts, caustics, glow, bubbles) comes in comp.py from the distance of every
pixel, which is saved with the picture, together with masks: r = living light in the seams of the white pieces, g = stone (tread 1, riser .5), b and -g = edges of the pieces."""
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P                                        # noqa: E402

R = .62                                                 # one rank deeper
MESH = P.ROOT / "build/edits/two-queens/mesh"            # our own Staunton set (edits/two-queens/meshes.sh)
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
ZS = dict(p=.90, n=.98, b=.86, r=.92, q=.86, k=.84)
TOP = dict(p=.94 * .90, n=1.17 * .98, b=1.44 * .86, r=1.12 * .92, q=1.69 * .86, k=2.12 * .84)
FAR = 60.0                                              # mist pass: distance / FAR
rng = np.random.default_rng(1912)
tread = lambda r: r * R


# ---- helpers ----------------------------------------------------------------------------------------------------------------
def mesh(name, V, F, mats=(), smooth=True, mi=None):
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


def tube(p, r, seg=8):
    p = np.asarray(p, float)
    r = np.broadcast_to(np.asarray(r, float), (len(p),))
    T = np.gradient(p, axis=0)
    T /= np.maximum(1e-9, np.linalg.norm(T, axis=1, keepdims=True))
    a = np.array((1., 0, 0)) if abs(T[0][0]) < .9 else np.array((0, 1., 0))
    n = a - (a @ T[0]) * T[0]
    N = [n / np.linalg.norm(n)]
    for k in range(1, len(p)):
        n = N[-1] - (N[-1] @ T[k]) * T[k]
        N.append(n / np.linalg.norm(n))
    N = np.array(N)
    B = np.cross(T, N)
    q = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    v = p[:, None] + r[:, None, None] * (np.cos(q)[None, :, None] * N[:, None] + np.sin(q)[None, :, None] * B[:, None])
    return v.reshape(-1, 3), grid_faces(len(p), seg, True)


_lat = np.random.default_rng(5).uniform(-1, 1, (32, 32, 32)).astype(np.float32)


def noise3(p):
    """smooth value noise, any (..., 3)"""
    p = np.asarray(p, np.float32)
    i = np.floor(p).astype(int)
    f = p - i
    f = f * f * (3 - 2 * f)
    out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (f[..., 0] if a else 1 - f[..., 0]) * (f[..., 1] if b else 1 - f[..., 1]) * (f[..., 2] if c else 1 - f[..., 2])
                out = out + w * _lat[(i[..., 0] + a) % 32, (i[..., 1] + b) % 32, (i[..., 2] + c) % 32]
    return out


fbm = lambda p, n=4: sum(noise3(np.asarray(p) * 2 ** k + 7.3 * k) / 2 ** k for k in range(n))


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

    def aov(s, r=0.0, g=0.0, b=0.0):
        nd = s.t.nodes.new("ShaderNodeOutputAOV")
        nd.aov_name = "A"
        s.link(s.n("ShaderNodeCombineColor", i0=r, i1=g, i2=b), nd.inputs[0])

    def out(s, surf):
        nd = s.t.nodes.new("ShaderNodeOutputMaterial")
        s.t.links.new(surf, nd.inputs[0])
        return s.mat


# ---- materials --------------------------------------------------------------------------------------------------------------
MAT = {}


def marble(N, p, pt):
    """pale marble, stained in the hollows: colour, roughness, metal, seam"""
    z = N.n("ShaderNodeSeparateXYZ", 2, Vector=p)
    n1, n2 = N.noise(p, 2.6, 4), N.noise(p, 11.0, 4)
    v = N.m("ABSOLUTE", N.m("SUBTRACT", N.noise(p, 1.7, 5, .6, 1.4), .5))
    col = N.mix(N.step(v, .045, .0, 0, 1), (.84, .83, .78, 1), (.46, .50, .51, 1))
    low = N.m("ADD", N.step(pt, .497, .455, 0, .85), N.step(z, .30, .0, 0, .38), clamp=True)
    col = N.mix(N.m("MULTIPLY", low, N.step(n2, .35, .62)), col, (.20, .30, .24, 1))
    col = N.mix(N.m("MULTIPLY", N.step(n1, .60, .72), .35), col, (.55, .42, .36, 1))               # a breath of coral pink
    w = N.n("ShaderNodeVectorMath", sets=dict(operation="SCALE"), i0=N.n("ShaderNodeTexNoise", 1, Vector=p, Scale=3.5, Detail=3.0), Scale=.30)
    c = N.n("ShaderNodeTexVoronoi", 0, sets=dict(feature="DISTANCE_TO_EDGE"), Vector=N.n("ShaderNodeVectorMath", sets=dict(operation="ADD"), i0=p, i1=w), Scale=2.3)
    seam = N.m("MULTIPLY", N.step(c, .020, .004), N.step(n1, .42, .60))
    return col, N.step(n2, .3, .7, .34, .60), 0.0, N.m("MAXIMUM", seam, N.step(pt, .470, .440, 0, .8))


def bronze(N, p, pt):
    """bronze, green in the hollows and in drifts, bare on the edges"""
    n1, n2 = N.noise(p, 2.6, 4), N.noise(p, 11.0, 4)
    e = N.m("ADD", N.step(pt, .512, .470), N.step(n1, .42, .60, -.15, .80), clamp=True)
    e = N.m("MULTIPLY", e, N.step(n2, .28, .55, .35, 1))
    edge = N.step(pt, .520, .575)
    base = N.mix(edge, N.mix(n1, (.075, .040, .022, 1), (.165, .085, .036, 1)), (.95, .58, .27, 1))
    green = N.mix(n2, (.022, .120, .105, 1), (.095, .36, .30, 1))
    e = N.m("MULTIPLY", e, N.m("SUBTRACT", 1.0, N.m("MULTIPLY", edge, .9)))
    return N.mix(e, base, green), N.m("ADD", .30, N.m("MULTIPLY", e, .42)), N.m("SUBTRACT", .92, N.m("MULTIPLY", e, .85)), 0.0


def piece_material(name, white, foam=False):
    """from the vertices: alb = colour, aux = roughness, metal, seam. Masks: b = edge of a bronze piece turned to the light, -g = edge of a marble one. foam: dissolves (object colour, red = how far)"""
    N = Nodes(name)
    a = N.n("ShaderNodeSeparateColor", None, Color=N.n("ShaderNodeAttribute", "Color", sets=dict(attribute_name="aux")))
    surf = N.n("ShaderNodeBsdfPrincipled", Base_Color=N.n("ShaderNodeAttribute", "Color", sets=dict(attribute_name="alb")), Roughness=a.outputs[0], Metallic=a.outputs[1], Specular_IOR_Level=.5)
    f = N.m("POWER", N.n("ShaderNodeLayerWeight", "Facing", Blend=.5), 2.6 if white else 3.0)
    if white:
        N.aov(r=a.outputs[2], g=N.m("MULTIPLY", f, -1.0))
    else:
        u = N.n("ShaderNodeSeparateXYZ", 2, Vector=N.n("ShaderNodeNewGeometry", "Normal"))
        N.aov(b=N.m("MULTIPLY", f, N.step(u, -.45, .55, .25, 1.0)))
    if foam:
        p = N.n("ShaderNodeTexCoord", "Object")
        f = N.n("ShaderNodeSeparateColor", 0, Color=N.n("ShaderNodeObjectInfo", "Color"))
        h = N.m("ADD", N.m("MULTIPLY", N.noise(p, 5.0, 3), .75), N.m("MULTIPLY", N.n("ShaderNodeTexVoronoi", 0, Vector=p, Scale=9.0), .35))
        gone = N.m("LESS_THAN", h, N.m("SUBTRACT", N.m("MULTIPLY", f, 1.05), .02))
        surf = N.n("ShaderNodeMixShader", i0=gone, i1=surf, i2=N.n("ShaderNodeBsdfTransparent"))
    return N.out(surf)


def stone(N, p, up, a, b, algae=.5):
    """worn stone, silt in the inner corner, algae: colour, height"""
    s = N.n("ShaderNodeSeparateXYZ", None, Vector=p)
    n1, n2, n3 = N.noise(p, 1.15, 5, .6, .6), N.noise(p, 7.0, 5, .62), N.noise(p, 26.0, 2)
    col = N.mix(N.step(n1, .34, .66), a, b)
    v = N.step(N.m("ABSOLUTE", N.m("SUBTRACT", N.noise(p, .85, 6, .62, 2.2), .5)), .022, .0)
    col = N.mix(N.m("MULTIPLY", v, .55), col, tuple(min(1, 1.9 * q + .03) for q in b[:3]) + (1,))
    fy = N.m("FRACT", s.outputs[1])
    silt = N.m("MULTIPLY", N.step(up, .5, .9), N.step(N.m("ADD", fy, N.m("MULTIPLY", N.m("SUBTRACT", n2, .5), .5)), .74, 1.02))
    col = N.mix(N.m("MULTIPLY", silt, .8), col, (.34, .34, .27, 1))
    col = N.mix(N.m("MULTIPLY", N.step(n2, .50, .68), algae), col, (.045, .135, .085, 1))
    col = N.mix(N.step(n3, .55, .8, 0, .35), col, tuple(.45 * q for q in a[:3]) + (1,))
    return col, N.m("ADD", N.m("MULTIPLY", n2, .8), N.m("MULTIPLY", n3, .25))


STONES = dict(light=((.200, .300, .290, 1), (.330, .430, .390, 1), .42), dark=((.012, .030, .044, 1), (.026, .054, .070, 1), .22), kerb=((.20, .25, .24, 1), (.34, .38, .34, 1), .75))
TW, TH = 9.0, 8 + 8 * R                                 # the stairs unrolled: x, and y + z (treads and risers one after the other)


def stairs_material():
    N = Nodes("steps")
    s = N.n("ShaderNodeSeparateXYZ", None, Vector=N.n("ShaderNodeNewGeometry", "Position"))
    uv = N.n("ShaderNodeCombineXYZ", i0=N.m("DIVIDE", N.m("ADD", s.outputs[0], .5), TW), i1=N.m("DIVIDE", N.m("ADD", N.m("ADD", s.outputs[1], s.outputs[2]), R), TH), i2=0.0)
    up = N.n("ShaderNodeSeparateXYZ", 2, Vector=N.n("ShaderNodeNewGeometry", "True Normal"))

    def img(name, raw):
        nd = N.t.nodes.new("ShaderNodeTexImage")
        nd.image = bpy.data.images.load(str(P.BUILD / "tex" / name), check_existing=True)
        nd.image.colorspace_settings.name = "Non-Color" if raw else "sRGB"
        nd.extension = "EXTEND"
        N.link(uv, nd.inputs[0])
        return nd.outputs[0]
    b = N.n("ShaderNodeBump", Strength=.55, Distance=.03, Height=img("height.png", True))
    inside = N.m("MULTIPLY", N.m("GREATER_THAN", s.outputs[0], 0.0), N.m("LESS_THAN", s.outputs[0], 8.0))
    N.aov(g=N.m("MULTIPLY", inside, N.step(up, .3, .8, .5, 1.0)))
    return N.out(N.n("ShaderNodeBsdfPrincipled", Base_Color=img("stairs.png", False), Roughness=.68, Specular_IOR_Level=.35, Normal=b))


def stone_material(name, a, b, algae=.5):
    """the ruin: seen far off, no fine grain"""
    N = Nodes(name)
    p = N.n("ShaderNodeNewGeometry", "Position")
    n1, n2 = N.noise(p, 1.15, 3, .6), N.noise(p, 7.0, 3, .62)
    col = N.mix(N.step(n1, .34, .66), a, b)
    col = N.mix(N.m("MULTIPLY", N.step(n2, .48, .66), algae), col, (.045, .135, .085, 1))
    N.aov()
    return N.out(N.n("ShaderNodeBsdfPrincipled", Base_Color=col, Roughness=.7, Specular_IOR_Level=.3))


def simple(name, base, rough=.7, vary=None, scale=4.0, seam=None, **k):
    N = Nodes(name)
    p = N.n("ShaderNodeNewGeometry", "Position")
    n = N.noise(p, scale, 3, .62)
    col = N.mix(N.step(n, .32, .68), (*base, 1), (*(vary or base), 1))
    N.aov(r=N.step(N.n("ShaderNodeNewGeometry", "Pointiness"), .53, .62, 0, seam) if seam else 0.0)
    return N.out(N.n("ShaderNodeBsdfPrincipled", Base_Color=col, Roughness=rough, Specular_IOR_Level=.3, **k))


def materials():
    MAT.clear()
    for c in "wb":
        MAT[c], MAT[c + "f"] = piece_material("piece_" + c, c == "w"), piece_material("foam_" + c, c == "w", True)
    if (P.BUILD / "tex/stairs.png").exists():
        MAT["steps"] = stairs_material()
    MAT["ruin"] = stone_material("ruin", (.17, .23, .22, 1), (.32, .38, .34, 1), .70)
    MAT["rock"] = simple("rock", (.030, .055, .060), .85, (.11, .15, .13), 1.6)
    MAT["sand"] = simple("sand", (.26, .27, .22), .9, (.42, .41, .33), 1.4)
    MAT["coral0"] = simple("coral0", (.62, .13, .12), .6, (.85, .36, .25), 9, .5)
    MAT["coral1"] = simple("coral1", (.70, .30, .08), .6, (.80, .52, .20), 9, .5)
    MAT["coral2"] = simple("coral2", (.30, .12, .42), .6, (.52, .28, .60), 9, .7)
    MAT["weed"] = simple("weed", (.020, .085, .030), .6, (.08, .20, .05), 5)
    N = Nodes("lamp")                                    # the king's cross: amber glass with a flame in it
    lw = N.n("ShaderNodeLayerWeight", "Facing", Blend=.35)
    N.aov()
    e = N.n("ShaderNodeEmission", Color=N.mix(lw, (1, .58, .20, 1), (1, .24, .03, 1)), Strength=3.2)
    N.t.nodes[-1].name = "e"
    MAT["lamp"] = N.out(e)
    MAT["lamp"].cycles.emission_sampling = "NONE"


# ---- pieces -----------------------------------------------------------------------------------------------------------------
_me = {}


def ply(kind):
    f = open(MESH / f"{kind}.ply", "rb")
    nv = nf = 0
    while True:
        s = f.readline().decode().strip()
        if s.startswith("element vertex"):
            nv = int(s.split()[-1])
        if s.startswith("element face"):
            nf = int(s.split()[-1])
        if s == "end_header":
            break
    v = np.frombuffer(f.read(nv * 24), "<f4").reshape(nv, 6)
    q = np.frombuffer(f.read(nf * 13), dtype=[("n", "u1"), ("i", "<i4", 3)])["i"]
    return v[:, :3].copy(), q.copy(), v[:, 3:].copy()


def body(p, foam=False):
    """one mesh a kind and colour (Cycles copies a mesh again and again when objects disagree on its materials).
    The black king's cross is its own part: it is the lamp"""
    key = p + "f" * foam
    if key not in _me:
        k = p.lower()
        v, f, nn = ply(KIND[k])
        v *= (1, 1, ZS[k])
        nn = nn / (1, 1, ZS[k])
        me = mesh(key, v, f)
        me.materials.append(MAT[("w" if p.isupper() else "b") + "f" * foam])
        if p == "k":
            me.materials.append(MAT["lamp"])
            me.polygons.foreach_set("material_index", (v[:, 2] / ZS[k] > 1.712)[f].all(1).astype(np.int32))
        me.normals_split_custom_set_from_vertices((nn / np.maximum(1e-9, np.linalg.norm(nn, axis=1, keepdims=True))).astype(np.float32))
        t = P.BUILD / "tex" / f"{'w' if p.isupper() else 'b'}_{k}.npz"
        if t.exists():
            for n, a in np.load(t).items():
                c = me.color_attributes.new(n, "FLOAT_COLOR", "POINT")
                c.data.foreach_set("color", np.c_[a, np.ones(len(a))].astype(np.float32).ravel())
        _me[key] = me
    return _me[key]


def piece(p, name):
    o = obj(name, body(p))
    o.rotation_mode = "QUATERNION"
    o["turn"] = math.radians({"N": -18, "n": 198}.get(p, 0))
    o.rotation_quaternion = Quaternion((0, 0, 1), o["turn"])
    return o


# ---- the place --------------------------------------------------------------------------------------------------------------
def block(x0, x1, y0, y1, top, bottom, seed, n=34, rad=.045, rough=1.0):
    """tread and riser of one stone in one skin: rounded nose, worn and chipped edges, joints at both ends"""
    ty = np.r_[np.linspace(y1 + .02, y0 + rad, 22)[:-1], y0 + rad * (1 - np.sin(np.linspace(0, np.pi / 2, 9))), np.full(16, y0)]
    tz = np.r_[np.full(21, top), top - rad * (1 - np.cos(np.linspace(0, np.pi / 2, 9))), np.linspace(top - rad, bottom, 17)[1:]]
    ny = np.r_[np.zeros(21), -np.sin(np.linspace(0, np.pi / 2, 9)), -np.ones(16)]
    nz = np.r_[np.ones(21), np.cos(np.linspace(0, np.pi / 2, 9)), np.zeros(16)]
    u = np.r_[0, .15, .35, .6, 1]
    m = .035
    xs = np.r_[x0 + .004 + m * u * .9, np.linspace(x0 + .004 + m, x1 - .004 - m, n)[1:-1], (x1 - .004 - m * u * .9)[::-1]]
    d = np.minimum(xs - x0 - .004, x1 - .004 - xs) / m
    drop = np.where(d < 1, m * (1 - np.sqrt(np.clip(1 - (1 - np.clip(d, 0, 1)) ** 2, 0, 1))), 0)
    drop[[0, -1]] = .10
    V = np.stack([np.broadcast_to(xs[None], (len(ty), len(xs))), ty[:, None] - ny[:, None] * drop, tz[:, None] - nz[:, None] * drop], -1)
    q = V + seed * 3.1
    nose = np.exp(-((np.arange(len(ty)) - 25) / 5.0) ** 2)[:, None]
    a = -.010 * np.abs(fbm(q * 3.0, 3)) * rough - nose * .075 * rough * np.clip(fbm(q * (4.2, 2, 2), 3) - .42, 0, 1) - .035 * rough * np.clip(fbm(q * 2.2 + 9, 3) - .75, 0, 1)
    V[..., 1] += ny[:, None] * a
    V[..., 2] += nz[:, None] * a
    return V.reshape(-1, 3), grid_faces(len(ty), len(xs))[:, ::-1]


def merge(parts):
    V, F, n = [], [], 0
    for v, f in parts:
        V.append(v)
        F.append(np.asarray(f) + n)
        n += len(v)
    return np.vstack(V), np.vstack(F)


def stairs():
    ps = [block(f, f + 1, r, r + 1, tread(r) + .006 * math.sin(f * 7 + r * 3), tread(r - 1) - .06, f + 8 * r) for r in range(8) for f in range(8)]
    for r in range(8):
        for x0, x1 in ((-.46, 0.0), (8.0, 8.46)):
            ps.append(block(x0, x1, r - .02, r + 1, tread(r) + .13, tread(r - 1) - .06, 91 + r * 2 + x0, 16, .06, 1.8))
    obj("steps", mesh("steps", *merge(ps), (MAT["steps"],)))


def rock(c, s, seed):
    """a boulder: a ball pushed about by noise"""
    a, b = np.linspace(0, np.pi, 40), np.linspace(0, 2 * np.pi, 64, endpoint=False)
    A, B_ = np.meshgrid(a, b, indexing="ij")
    d = np.stack([np.sin(A) * np.cos(B_), np.sin(A) * np.sin(B_), np.cos(A)], -1)
    r = 1 + .42 * fbm(d * 1.3 + seed * 5.7, 5)
    return (d * r[..., None] * np.asarray(s) + np.asarray(c)).reshape(-1, 3), grid_faces(40, 64, True)


def column(h, rad=.40, broken=True, seed=0):
    """a fluted shaft on a base; broken: the top is torn off"""
    n = 144
    q = np.linspace(0, 2 * np.pi, n, endpoint=False)
    zs = np.r_[0, .0, .10, .12, .16, .20, .24, .27, np.linspace(.30, h, 46)]
    rs = np.r_[0, 1.42, 1.42, 1.34, 1.38, 1.30, 1.16, 1.06, 1 - .12 * np.linspace(0, 1, 46) ** 1.5] * rad
    fl = np.r_[np.zeros(8), np.clip(np.linspace(0, 46, 46) / 2, 0, 1)]
    V = np.zeros((len(zs), n, 3))
    rr = rs[:, None] - fl[:, None] * .050 * rad / .4 * np.abs(np.sin(q * 9))[None] ** .7
    V[..., 0], V[..., 1], V[..., 2] = rr * np.cos(q), rr * np.sin(q), zs[:, None]
    if broken:
        cut = h - .55 + .5 * fbm(np.stack([np.cos(q) * 1.4 + seed, np.sin(q) * 1.4, q * 0], -1), 3) + .22 * np.cos(q - seed)
        V[..., 2] = np.minimum(V[..., 2], cut[None])
        V = np.concatenate([V, np.stack([V[-1, :, 0] * 0, V[-1, :, 1] * 0, np.full(n, cut.mean() - .1)], -1)[None]])
    else:
        cap = [(1.0, 0), (1.12, .05), (1.02, .08), (1.35, .22), (1.55, .24), (1.55, .40), (0, .40)]
        V = np.concatenate([V, np.stack([np.stack([a * rad * .9 * np.cos(q), a * rad * .9 * np.sin(q), np.full(n, h + b)], -1) for a, b in cap])])
    V = V + (.018 * fbm(V * 3 + seed, 4))[..., None] * np.array((1, 1, .3))
    return V.reshape(-1, 3), grid_faces(len(V), n, True)


def branch(p, d, r, n, g, out, spread=.75):
    k = 5
    t = np.linspace(0, 1, k)[:, None]
    L = r * g.uniform(6, 9)
    q = p + d * L * t + .10 * L * t * t * g.normal(0, 1, 3)
    out.append(tube(q, r * (1 - .28 * t[:, 0]) if n else r * np.sqrt(np.clip(1.02 - t[:, 0] ** 3, 0, 1)), 7))
    if n:
        for _ in range(2 if g.random() < .7 else 3):
            e = d + spread * g.normal(0, .62, 3)
            e[2] = abs(e[2]) * .7 + .25
            branch(q[-1], e / np.linalg.norm(e), r * .76, n - 1, g, out, spread)


def coral(size, seed, depth=4):
    g, out = np.random.default_rng(seed), []
    for _ in range(3):
        d = np.r_[g.normal(0, .5, 2), 1.0]
        branch(np.zeros(3), d / np.linalg.norm(d), .055, depth, g, out)
    v, f = merge(out)
    return v * size / max(1e-6, v[:, 2].max()), f


def sponge(size, seed):
    """a clump of open tubes"""
    g, out = np.random.default_rng(seed), []
    for _ in range(g.integers(4, 8)):
        h, r, a = g.uniform(.5, 1), g.uniform(.09, .14), g.uniform(0, 6.28)
        p = np.array((.22 * math.cos(a), .22 * math.sin(a), 0)) * g.uniform(.3, 1)
        t = np.linspace(0, 1, 9)
        z = np.r_[t * h, h - .02, h - .25]
        w = np.r_[r * (.7 + .5 * t), r * .85, r * .6]
        q = np.linspace(0, 6.2832, 18, endpoint=False)
        lean = p * 1.2
        out.append((np.stack([p[0] + lean[0] * z[:, None] + w[:, None] * np.cos(q), p[1] + lean[1] * z[:, None] + w[:, None] * np.sin(q), np.broadcast_to(z[:, None], (11, 18))], -1).reshape(-1, 3), grid_faces(11, 18, True)))
    v, f = merge(out)
    v = v + .02 * fbm(v * 6, 2)[..., None]
    return v * size, f


def place():
    """landing with ruined columns under the surface, rocks beside the stairs, growth, sea floor"""
    stairs()
    L = tread(8) + .02
    ps = [block(x, x + 2.0, 8.02, 9.6, L, tread(7) - .1, 200 + x, 40, .07, 2.0) for x in np.arange(-6, 14, 2.0)] + [block(x, x + 3.0, 9.6, 14, L + .30, L - .1, 230 + x, 40, .07, 2.0) for x in np.arange(-9, 17, 3.0)]
    for x, h, br, y in ((-2.6, 6.2, 0, 11.2), (.15, 5.6, 0, 11.0), (2.75, 2.1, 1, 11.1), (5.3, 3.5, 1, 11.2), (7.85, 5.6, 0, 11.0), (10.6, 4.2, 1, 11.2)):
        v, f = column(h, .46, bool(br), x)
        ps.append((v + (x, y, L + .28), f[:, ::-1]))
    v, f = block(-1.35, 1.35, -.45, .45, .62, -.0, 77, 60, .06, 2.5)                     # what is left of the beam on the left pair
    v2 = v * (1, -1, 1)
    for q in ((v, f), (v2, f[:, ::-1])):
        ps.append((q[0] + (-1.22, 11.1, L + .28 + 6.0), q[1]))
    v, f = column(2.0, .44, True, 9)                     # a drum that fell
    M = np.array(Matrix.Rotation(math.radians(96), 3, "Y") @ Matrix.Rotation(.5, 3, "X"))
    ps.append((v @ M.T + (3.7, 10.0, L + .70), f[:, ::-1]))
    obj("ruin", mesh("ruin", *merge(ps), (MAT["ruin"],)))
    g = np.random.default_rng(3)
    ps = []
    for i in range(26):
        s = -1 if i % 2 else 1
        r = -1.5 + (i // 2) * .86
        w = g.uniform(.7, 1.3)
        ps.append(rock((4 + s * (4.95 + w * .9 + g.uniform(0, .4)), r + g.uniform(-.3, .3), max(-.6, r * R) - .15), (w, w * 1.1, w * g.uniform(.7, 1.1)), i))
    for i in range(7):
        ps.append(rock((g.uniform(-14, 22), g.uniform(-9, -3) if i % 2 else g.uniform(1, 6), -.8), (g.uniform(1, 2.4),) * 3, 50 + i) if i > 3 else rock((-7 + 5 * i, -13, -1.0), (1.2, 1, .9), 70 + i))
    obj("rock", mesh("rock", *merge(ps), (MAT["rock"],)))
    n = 220                                             # the floor of the sea, a hand below rank 1
    X, Y = np.meshgrid(np.linspace(-26, 34, n), np.linspace(-26, 3, n), indexing="ij")
    Z = -.40 + .05 * np.sin(Y * 5.2 + 1.4 * fbm(np.stack([X * .4, Y * .4, X * 0], -1), 3)) * np.clip(1.2 + fbm(np.stack([X * .3, Y * .3, X * 0 + 4], -1), 2), .2, 1.4) + .10 * fbm(np.stack([X * .7, Y * .7, X * 0 + 9], -1), 3)
    Z += .22 * np.exp(-((Y - .1) / .5) ** 2) * (.6 + fbm(np.stack([X, Y, X * 0], -1), 2))
    obj("sand", mesh("sand", np.stack([X, Y, Z], -1).reshape(-1, 3), grid_faces(n, n), (MAT["sand"],)))
    # growth: always beside the board or on the kerb, never on a square
    kinds = [mesh(f"c{i}", *(coral(1, 40 + i) if i % 3 else sponge(1, 40 + i)), (MAT["coral%d" % (i % 3)],)) for i in range(9)]
    i = 0
    for r in np.arange(-.4, 10.6, .46):
        for s in (-1, 1):
            for _ in range(2):
                x = 4 + s * (4.62 + abs(g.normal(0, .45)))
                o = obj(f"g{i}", kinds[g.integers(9)], (x, r + g.uniform(-.3, .3), max(-.4, math.floor(min(r, 8)) * R) + (.08 if abs(x - 4) < 4.5 else .35 * (abs(x - 4) - 4.3))))
                o.scale = [g.uniform(.28, .72) * (1.0 if abs(x - 4) > 4.8 else .55)] * 3
                o.rotation_euler = (g.normal(0, .2), g.normal(0, .2), g.uniform(0, 6.28))
                i += 1
    for x, y, s in ((-.9, 10.3, 1.0), (1.5, 9.9, .7), (4.9, 10.2, .9), (6.7, 9.8, .6), (9.0, 10.1, 1.1), (2.2, 9.3, .35), (6.1, 9.1, .30), (-.6, -1.6, .8), (8.9, -1.2, .7), (3.2, -2.9, .4)):
        o = obj(f"g{i}", kinds[g.integers(9)], (x, y, L + .28 if y > 9.6 else (L if y > 0 else -.42)))
        o.scale = [s] * 3
        o.rotation_euler = (0, 0, g.uniform(0, 6.28))
        i += 1


# ---- stage ------------------------------------------------------------------------------------------------------------------
def threads():
    """TD_THREADS; auto: two while another film renders on this machine, else all four"""
    n = os.environ.get("TD_THREADS", "3")
    if n != "auto":
        return int(n)
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            c = p.read_bytes().split(b"\0")
        except OSError:
            continue
        if b"python" in c[0] and any(b"edits/" in a and a.endswith(b".py") and b"the-deep" not in a for a in c[1:4]):
            return 2
    return 4


def reset(w, h, spp):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _me.clear()
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.render.threads_mode, s.render.threads = "FIXED", threads()
    s.cycles.samples, s.cycles.use_adaptive_sampling = spp, True
    s.cycles.adaptive_threshold, s.cycles.adaptive_min_samples = .03, max(4, spp // 2)
    s.cycles.use_denoising, s.cycles.denoiser = True, "OPENIMAGEDENOISE"
    s.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    s.cycles.max_bounces, s.cycles.diffuse_bounces, s.cycles.glossy_bounces, s.cycles.transmission_bounces, s.cycles.transparent_max_bounces = 2, 1, 1, 0, 4
    s.cycles.caustics_reflective = s.cycles.caustics_refractive = False
    s.cycles.sample_clamp_indirect = 3.0
    s.cycles.blur_glossy = 1.0
    s.render.use_persistent_data = True
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = w, h, 100
    s.view_settings.view_transform = "Raw"
    im = s.render.image_settings
    try:
        im.media_type = "MULTI_LAYER_IMAGE"
    except (AttributeError, TypeError):
        pass
    im.file_format, im.color_depth, im.exr_codec = "OPEN_EXR_MULTILAYER", "16", "DWAA"
    v = s.view_layers[0]
    v.use_pass_mist = True
    a = v.aovs.add()
    a.name, a.type = "A", "COLOR"
    materials()
    return s


def water_sky():
    """light of the water itself: bright from above, nearly nothing from below. Not seen by the camera"""
    w = bpy.data.worlds.new("w")
    bpy.context.scene.world = w
    w.use_nodes = True
    t = w.node_tree
    t.nodes.clear()
    g = t.nodes.new("ShaderNodeTexCoord")
    x = t.nodes.new("ShaderNodeSeparateXYZ")
    r = t.nodes.new("ShaderNodeValToRGB")
    e = r.color_ramp.elements
    e[0].position, e[0].color = 0.0, (.006, .020, .040, 1)
    e[1].position, e[1].color = 1.0, (.52, 1.0, .96, 1)
    for p, c in ((.45, (.030, .110, .170, 1)), (.62, (.10, .36, .42, 1))):
        q = e.new(p)
        q.color = c
    m = t.nodes.new("ShaderNodeMapRange")
    m.inputs[1].default_value = -1
    b = t.nodes.new("ShaderNodeBackground")
    b.name = "bg"
    l = t.nodes.new("ShaderNodeLightPath")
    k = t.nodes.new("ShaderNodeMath")
    k.operation, k.name = "MULTIPLY", "k"
    k.inputs[1].default_value = 1.0
    s = t.nodes.new("ShaderNodeMath")
    s.operation = "SUBTRACT"
    s.inputs[0].default_value = 1.0
    o = t.nodes.new("ShaderNodeOutputWorld")
    for a, z in ((g.outputs["Generated"], x.inputs[0]), (x.outputs[2], m.inputs[0]), (m.outputs[0], r.inputs[0]), (r.outputs[0], b.inputs[0]), (l.outputs["Is Camera Ray"], s.inputs[1]), (s.outputs[0], k.inputs[0]), (k.outputs[0], b.inputs[1]), (b.outputs[0], o.inputs[0])):
        t.links.new(a, z)
    w.mist_settings.start, w.mist_settings.depth, w.mist_settings.falloff = 0.0, FAR, "LINEAR"
    return k.inputs[1]


def light(name, kind, col, power, loc=(0, 0, 5), target=(0, 0, 0), size=1.0, size_y=None):
    l = bpy.data.lights.new(name, kind)
    l.color, l.energy = col, power
    if kind == "AREA":
        l.shape, l.size, l.size_y = "RECTANGLE", size, size_y or size
    elif kind == "SUN":
        l.angle = math.radians(size)
    else:
        l.shadow_soft_size = size
    o = obj(name, l, loc)
    o.visible_camera = False
    point_at(o, loc, target)
    return o


def point_at(o, loc, target, roll=0.0):
    o.rotation_mode = "QUATERNION"
    o.location = loc
    q = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y")
    o.rotation_quaternion = q @ Quaternion((0, 0, 1), roll)


def camera():
    c = bpy.data.cameras.new("cam")
    o = obj("cam", c)
    c.sensor_fit, c.clip_start, c.clip_end = "VERTICAL", .02, 200
    bpy.context.scene.camera = o
    return o


def shoot(path):
    s = bpy.context.scene
    s.render.threads = threads()
    s.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
