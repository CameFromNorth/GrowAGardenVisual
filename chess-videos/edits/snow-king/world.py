"""The stairs in the snow (Blender as bpy, Cycles). One square = 1 unit; every rank is a step, R lower: rank 8 lies on the icy mountain in the moonlight,
rank 1 at the camp fire. The pieces are rolled from snow and wear the heads of our own Staunton set.

Only solid things and their light are rendered here. Air, falling snow, flames and sparks come in comp.py from the distance of every pixel, which is
saved with the picture, together with masks: r = snow that can glitter, g = stone of the board (tread 1, riser .5), -g / b = edges of white / black pieces."""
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
FAR = 60.0                                              # mist pass: distance / FAR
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
FIRE = (3.05, -2.55, -.36)                              # the camp fire


def finish(N, surf, foam):
    """foam: the piece crumbles away (object colour, red = how far)"""
    if foam:
        p = N.n("ShaderNodeTexCoord", "Object")
        f = N.n("ShaderNodeSeparateColor", 0, Color=N.n("ShaderNodeObjectInfo", "Color"))
        h = N.m("ADD", N.m("MULTIPLY", N.noise(p, 5.0, 3), .75), N.m("MULTIPLY", N.n("ShaderNodeTexVoronoi", 0, Vector=p, Scale=9.0), .35))
        surf = N.n("ShaderNodeMixShader", i0=N.m("LESS_THAN", h, N.m("SUBTRACT", N.m("MULTIPLY", f, 1.05), .02)), i1=surf, i2=N.n("ShaderNodeBsdfTransparent"))
    return N.out(surf)


def normal_z(N):
    return N.n("ShaderNodeSeparateXYZ", 2, Vector=N.n("ShaderNodeNewGeometry", "Normal"))


def snow_piece(name, white, foam=False, wet=False):
    """white: clean snow. black: snow dark as smoke and night, fresh frost only on top. wet: the king, it thaws (value nodes wet)"""
    N = Nodes(name)
    p = N.n("ShaderNodeTexCoord", "Object")
    n1, n2 = N.noise(p, 9.0, 3, .6), N.noise(p, 46.0, 2)
    up = normal_z(N)
    if white:
        col = N.mix(N.step(n1, .35, .65), (.80, .83, .88, 1), (.92, .93, .94, 1))
    else:
        col = N.mix(N.step(n1, .35, .68), (.018, .028, .058, 1), (.045, .066, .120, 1))
        col = N.mix(N.step(n2, .66, .74, 0, .55), col, (.30, .40, .58, 1))                             # crumbs of old frost
        col = N.mix(N.m("MULTIPLY", N.step(up, .60, .95, 0, .92), N.step(n1, .36, .56)), col, (.50, .62, .82, 1))
    f = N.m("POWER", N.n("ShaderNodeLayerWeight", "Facing", Blend=.5), 2.6)
    if white:
        N.aov(r=1.0, g=N.m("MULTIPLY", f, -1.0))
    else:
        N.aov(r=.45, b=N.m("MULTIPLY", f, N.step(up, -.45, .55, .25, 1.0)))
    b = N.n("ShaderNodeBump", Strength=.55, Distance=.03, Height=N.m("ADD", N.m("MULTIPLY", n1, .8), N.m("MULTIPLY", n2, .35)))
    k = dict(Roughness=.78, Coat_Weight=0.0)
    if wet:
        w = N.t.nodes.new("ShaderNodeValue")
        w.name = "wet"
        k = dict(Roughness=N.m("SUBTRACT", .74, N.m("MULTIPLY", w.outputs[0], .55)), Coat_Weight=w.outputs[0], Coat_Roughness=.05, Coat_IOR=1.45)
    return finish(N, N.n("ShaderNodeBsdfPrincipled", Base_Color=col, Specular_IOR_Level=.4, Normal=b, **k), foam)


def plain(name, col, rough=.6, foam=False, metal=0.0, vary=None, scale=20.0, edge=0.0, **k):
    N = Nodes(name)
    p = N.n("ShaderNodeTexCoord", "Object")
    n = N.noise(p, scale, 2)
    c = N.mix(N.step(n, .35, .65), (*col, 1), (*(vary or tuple(.7 * q for q in col)), 1))
    N.aov(b=N.m("MULTIPLY", N.m("POWER", N.n("ShaderNodeLayerWeight", "Facing", Blend=.5), 2.6), edge)) if edge else N.aov()
    return finish(N, N.n("ShaderNodeBsdfPrincipled", Base_Color=c, Roughness=rough, Metallic=metal, Normal=N.n("ShaderNodeBump", Strength=.4, Distance=.02, Height=n), **k), foam)


def stone(N, p, up, a, b, frost=.5):
    """a step: worn stone, frost in patches, blown snow in the inner corner: colour, height"""
    s = N.n("ShaderNodeSeparateXYZ", None, Vector=p)
    n1, n2, n3 = N.noise(p, 1.15, 5, .6, .6), N.noise(p, 7.0, 5, .62), N.noise(p, 26.0, 2)
    col = N.mix(N.step(n1, .34, .66), a, b)
    v = N.step(N.m("ABSOLUTE", N.m("SUBTRACT", N.noise(p, .85, 6, .62, 2.2), .5)), .016, .0)
    col = N.mix(N.m("MULTIPLY", v, .35), col, tuple(min(1, 1.9 * q + .03) for q in b[:3]) + (1,))
    col = N.mix(N.m("MULTIPLY", N.step(n2, .50, .68), frost), col, (.34, .42, .55, 1))
    fy = N.m("FRACT", s.outputs[1])
    drift = N.m("MULTIPLY", N.step(up, .5, .9), N.step(N.m("ADD", fy, N.m("MULTIPLY", N.m("SUBTRACT", n2, .5), .55)), .82, .95))
    col = N.mix(N.m("MULTIPLY", drift, .9), col, (.74, .79, .86, 1))
    col = N.mix(N.step(n3, .55, .8, 0, .30), col, tuple(.5 * q for q in a[:3]) + (1,))
    return col, N.m("ADD", N.m("MULTIPLY", n2, .8), N.m("ADD", N.m("MULTIPLY", n3, .25), N.m("MULTIPLY", drift, .5)))


# light squares: pale worn stone, darker than snow; dark squares: slate under a skin of ice
STONES = dict(light=((.150, .165, .185, 1), (.265, .275, .290, 1), .20), dark=((.010, .014, .024, 1), (.024, .033, .052, 1), .13), kerb=((.62, .67, .74, 1), (.80, .84, .90, 1), .9))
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
    b = N.n("ShaderNodeBump", Strength=.45, Distance=.03, Height=img("height.png", True))
    inside = N.m("MULTIPLY", N.m("GREATER_THAN", s.outputs[0], 0.0), N.m("LESS_THAN", s.outputs[0], 8.0))
    N.aov(g=N.m("MULTIPLY", inside, N.step(up, .3, .8, .5, 1.0)), r=N.m("SUBTRACT", 1.0, inside))
    c = img("stairs.png", False)
    l = N.step(N.n("ShaderNodeSeparateColor", 1, Color=c), .02, .14, .24, .72)                          # icy slate shines, dry stone does not
    return N.out(N.n("ShaderNodeBsdfPrincipled", Base_Color=c, Roughness=l, Specular_IOR_Level=.5, Normal=b))


def ground(name, a, b, scale, thaw=False, glitter=1.0):
    """lying snow; thaw: near the fire it is gone and the wet earth shows"""
    N = Nodes(name)
    p = N.n("ShaderNodeNewGeometry", "Position")
    n = N.noise(p, scale, 4, .6)
    col, ro, r = N.mix(N.step(n, .32, .68), (*a, 1), (*b, 1)), .8, glitter
    if thaw:
        d = N.n("ShaderNodeVectorMath", 1, sets=dict(operation="DISTANCE"), i0=p, i1=FIRE)
        k = N.step(N.m("ADD", d, N.m("MULTIPLY", N.m("SUBTRACT", n, .5), 1.3)), 1.05, 1.75)
        col = N.mix(k, N.mix(n, (.020, .014, .010, 1), (.055, .038, .026, 1)), col)
        ro, r = N.m("ADD", .30, N.m("MULTIPLY", k, .5)), N.m("MULTIPLY", k, glitter)
    N.aov(r=r)
    return N.out(N.n("ShaderNodeBsdfPrincipled", Base_Color=col, Roughness=ro, Specular_IOR_Level=.4, Normal=N.n("ShaderNodeBump", Strength=.5, Distance=.05, Height=n)))


def firs():
    """dark needles, snow on everything that looks up"""
    N = Nodes("fir")
    p = N.n("ShaderNodeNewGeometry", "Position")
    n = N.noise(p, 5.0, 3)
    k = N.step(N.m("ADD", normal_z(N), N.m("MULTIPLY", N.m("SUBTRACT", n, .5), .9)), .28, .55)
    N.aov(r=k)
    return N.out(N.n("ShaderNodeBsdfPrincipled", Base_Color=N.mix(k, N.mix(n, (.020, .040, .044, 1), (.040, .074, .072, 1)), (.72, .78, .86, 1)), Roughness=.8, Specular_IOR_Level=.3))


def glow(name, a, b, e, seen=True):
    N = Nodes(name)
    N.aov()
    lw = N.n("ShaderNodeLayerWeight", "Facing", Blend=.35)
    N.n("ShaderNodeEmission", Color=N.mix(lw, (*a, 1), (*b, 1)), Strength=e)
    N.t.nodes[-1].name = "e"
    m = N.out(N.t.nodes["e"].outputs[0])
    m.cycles.emission_sampling = "NONE"
    return m


def materials():
    MAT.clear()
    for f in ("", "f"):
        F = f == "f"
        MAT["w" + f], MAT["b" + f] = snow_piece("snow_w" + f, True, F), snow_piece("snow_b" + f, False, F)
        MAT["red" + f] = plain("red" + f, (.50, .016, .014), .85, F, vary=(.30, .008, .010), scale=60)
        MAT["blue" + f] = plain("blue" + f, (.085, .34, .95), .85, F, vary=(.045, .19, .62), scale=60, edge=.7)
        MAT["coal" + f] = plain("coal" + f, (.010, .010, .012), .35, F)
        MAT["ice" + f] = plain("ice" + f, (.30, .55, .85), .16, F, .55, (.16, .36, .70), 8, edge=1.0)
        MAT["gold" + f] = plain("gold" + f, (1.0, .56, .16), .24, F, 1.0, (.95, .46, .10), 6)
    MAT["king"] = snow_piece("snow_king", False, False, True)
    MAT["face"] = plain("face", (.62, .70, .82), .62, vary=(.74, .80, .88), scale=9, edge=.6, Emission_Color=(.60, .72, 1.0, 1), Emission_Strength=.075)
    MAT["carrot"] = plain("carrot", (.95, .20, .012), .42, vary=(.62, .10, .006), scale=14, Emission_Color=(1.0, .20, .02, 1), Emission_Strength=.16)
    MAT["felt"] = plain("felt", (.012, .012, .018), .62, vary=(.022, .022, .032), scale=40, edge=1.0)
    MAT["cross"] = plain("cross", (1.0, .56, .16), .22, False, 1.0, (1.0, .50, .12), 6, Emission_Color=(1.0, .42, .08, 1), Emission_Strength=1.1)
    if (P.BUILD / "tex/stairs.png").exists():
        MAT["steps"] = stairs_material()
    MAT["ruin"] = ground("ledge", (.25, .29, .36), (.36, .41, .50), 1.4)
    MAT["rock"] = ground("mound", (.62, .68, .77), (.82, .86, .92), 1.1)
    MAT["sand"] = ground("field", (.42, .46, .54), (.60, .64, .70), 1.6, True)
    MAT["peak"] = ground("peak", (.10, .13, .20), (.62, .70, .82), .35, glitter=0.0)
    MAT["fir"] = firs()
    MAT["iron"] = simple("iron", (.012, .012, .016), .45, (.03, .028, .03), 8, Metallic=.6)
    MAT["wood"] = simple("wood", (.030, .016, .010), .8, (.10, .052, .028), 6)
    MAT["ring"] = simple("ring", (.05, .05, .055), .7, (.16, .15, .15), 3)
    MAT["candle"] = glow("candle", (1, .62, .24), (1, .34, .07), 9.0)
    MAT["ember"] = glow("ember", (1, .30, .05), (.6, .06, .01), 5.0)
    MAT["flame"] = glow("flame", (1, .50, .12), (1, .22, .03), 14.0)


def simple(name, base, rough=.7, vary=None, scale=4.0, **k):
    N = Nodes(name)
    n = N.noise(N.n("ShaderNodeNewGeometry", "Position"), scale, 3, .62)
    N.aov()
    return N.out(N.n("ShaderNodeBsdfPrincipled", Base_Color=N.mix(N.step(n, .32, .68), (*base, 1), (*(vary or base), 1)), Roughness=rough, Specular_IOR_Level=.4, **k))


# ---- pieces -----------------------------------------------------------------------------------------------------------------
_me = {}
_ply = {}


def ply(kind):
    if kind in _ply:
        return _ply[kind]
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
    _ply[kind] = v[:, :3].copy(), q.copy(), v[:, 3:].copy()
    return _ply[kind]


def lump(c, r, seed, flat=1.0, n=(72, 96), rough=1.0):
    """a ball rolled from snow"""
    a, b = np.linspace(0, np.pi, n[0]), np.linspace(0, 2 * np.pi, n[1], endpoint=False)
    A, B = np.meshgrid(a, b, indexing="ij")
    d = np.stack([np.sin(A) * np.cos(B), np.sin(A) * np.sin(B), np.cos(A)], -1)
    k = 1 + rough * (.045 * fbm(d * 1.7 + seed * 3.7, 3) + .014 * noise3(d * 9 + seed) + .008 * noise3(d * 21 + seed))
    return (d * k[..., None] * r * np.array((1, 1, flat)) + np.asarray(c, float)).reshape(-1, 3), grid_faces(*n, True)[:, ::-1]


def tri(f):
    return np.vstack([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]) if f.shape[1] == 4 else f


def top_of(k, z0, scale, z, turn=0.0, rough=.012):
    """the head of the Staunton piece, set in snow"""
    v, f, nn = ply(KIND[k])
    f = f[(v[:, 2] > z0)[f].all(1)]
    u, i = np.unique(f, return_inverse=True)
    v, nn = v[u], nn[u]
    v = v + nn * (rough * fbm(v * 9 + 3, 2) + .006)[:, None]
    v = (v - (0, 0, z0)) * scale
    c, s = math.cos(turn), math.sin(turn)
    return np.c_[v[:, 0] * c - v[:, 1] * s, v[:, 0] * s + v[:, 1] * c, v[:, 2] + z], i.reshape(-1, 3)


def scarf(z, r, tail=.30, side=.35, w=.052, seed=0, a=2.0):
    """wool round the neck, two ends hanging in front"""
    q = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    s = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    k = 1 + .06 * np.sin(q * 26)[:, None]
    x = r + w * .72 * k * np.cos(s)[None]
    zz = z + w * 1.15 * k * np.sin(s)[None] + .018 * np.sin(q * 2 + seed)[:, None] - .02 * np.cos(q + np.pi / 2)[:, None]
    out = [(np.stack([x * np.cos(q)[:, None], x * np.sin(q)[:, None], zz], -1).reshape(-1, 3), np.vstack([grid_faces(72, 12, True), [[71 * 12 + j, 71 * 12 + (j + 1) % 12, (j + 1) % 12, j] for j in range(12)]]))]
    for o, l in ((side, 1.0), (side + .34, .74)):       # the ends
        t = np.linspace(0, 1, 14)
        ang = -math.pi / 2 + o + .10 * t
        rr = r + w * .9 + a * .05 * np.sin(np.pi * t * .8) + .035 * t
        c = np.stack([rr * np.cos(ang), rr * np.sin(ang), z - .01 - tail * l * t], -1)
        d = np.stack([-np.sin(ang), np.cos(ang), 0 * t], -1)
        n = np.stack([np.cos(ang), np.sin(ang), 0 * t], -1)
        ww = w * 1.05
        v = np.stack([c - d * ww - n * .012, c - d * ww + n * .018, c + n * .026, c + d * ww + n * .018, c + d * ww - n * .012, c - n * .02], 1)
        out.append((v.reshape(-1, 3), np.vstack([grid_faces(14, 6, True), [[78, 79, 80, 81], [81, 82, 83, 78]]])))
    return merge(out)


def eyes(z, r, k=1.0, spread=.36, lift=.0):
    out = []
    for s in (-1, 1):
        a = -math.pi / 2 + s * spread
        out.append(lump((r * math.cos(a), r * math.sin(a), z + lift), .034 * k, 3 + s, 1.05, (12, 16)))
    return merge(out)


# balls (height, radius, flatness), neck, height of the whole
BODY = dict(p=[(.31, .335, .93), (.71, .205, 1.0)], r=[(.33, .385, .90), (.77, .290, .92)], n=[(.31, .375, .90), (.66, .235, .85)], b=[(.32, .375, .90), (.77, .262, .95)],
            q=[(.34, .395, .90), (.83, .285, .92), (1.215, .190, 1.0)], k=[(.36, .405, .92), (.90, .305, .94), (1.345, .250, .98)])


def parts(p):
    """(vertices, faces, material) of a snow piece at home in the origin"""
    k, W_ = p.lower(), p.isupper()
    c, wool, sd = ("w", "red") if W_ else ("b", "blue"), None, ord(p) % 17
    c, wool = c
    out = [(*lump((0, 0, z), r, sd + i * 5, f), c) for i, (z, r, f) in enumerate(BODY[k])]
    if k == "p":
        out += [(*scarf(.555, .205, .20, .30, .044, sd), wool), (*eyes(.745, .198, .82), "coal" if W_ else "ice")]
    if k == "r":
        out += [(*top_of("r", .735, 1.02, .985), c), (*scarf(.985, .262, .27, .32, .048, sd), wool)]
    if k == "n":
        out += [(*top_of("n", .36, 1.16, .74, math.radians(-24 if W_ else 204)), c), (*scarf(.735, .245, .26, .30 if W_ else -.62, .046, sd), wool)]
    if k == "b":
        out += [(*top_of("b", .80, 1.12, .965), c), (*scarf(1.02, .222, .28, .32, .046, sd), wool)]
    if k == "q":
        out += [(*top_of("q", 1.27, .92, 1.335, 0, .0), "gold" if W_ else "ice"), (*scarf(1.055, .205, .33, .34, .050, sd), wool), (*eyes(1.235, .186, .9), "coal" if W_ else "ice")]
    if k == "k":
        out += [(*top_of("k", 1.44, .92, 1.47, 0, .0), "gold" if W_ else "cross"), (*scarf(1.145, .222, .36, .34, .054, sd), wool), (*eyes(1.355, .216), "coal")]
    return out


def body(p, foam=False):
    key = p + "f" * foam
    if key not in _me:
        ps = parts(p)
        names = sorted({m for _, _, m in ps})
        V, F, n, mi = [], [], 0, []
        for v, f, m in ps:
            f = tri(np.asarray(f))
            V.append(v)
            F.append(f + n)
            mi.append(np.full(len(f), names.index(m)))
            n += len(v)
        _me[key] = mesh(key, np.vstack(V), np.vstack(F), [MAT[m + ("f" if foam else "")] for m in names], True, np.concatenate(mi))
    return _me[key]


def piece(p, name):
    if p == "k":
        return King(name).o
    o = obj(name, body(p))
    o.rotation_mode = "QUATERNION"
    o["turn"] = 0.0
    return o


class King:
    """the hunted one: he thaws. m 0 ... .6: he stands, thinner and wetter from step to step; c 0 ... 1: he gives way and is a puddle"""
    one = None

    def __init__(s, name):
        King.one = s
        s.o = obj(name, bpy.data.meshes.new("k_root"))
        s.o.rotation_mode = "QUATERNION"
        s.o["turn"] = 0.0
        s.b = [lump((0, 0, 0), 1.0, 7 + i * 5, 1.0, (110, 160), .8) for i in range(3)]
        s.th = np.linspace(0, 2 * np.pi, 160, endpoint=False)
        f = np.vstack([f + i * 110 * 160 for i, (_, f) in enumerate(s.b)])
        nf = len(s.b[0][1])
        s.body = obj("k_body", mesh("k_body", np.vstack([v for v, _ in s.b]), f, (MAT["king"], MAT["face"]), True, np.r_[np.zeros(2 * nf), np.ones(nf)]), parent=s.o)
        q = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        ring = lambda z, r, bump=0: np.stack([r * np.cos(q) * (1 + bump * np.sin(3 * q + 1)), r * np.sin(q), z + .03 * np.cos(2 * q) * (r > .27) * 1.0], -1)
        hat = np.stack([ring(-.002, .0), ring(.0, .20), ring(.0, .372), ring(.012, .385), ring(.026, .372), ring(.022, .235), ring(.05, .212), ring(.20, .206), ring(.34, .222), ring(.362, .214), ring(.366, .16), ring(.350, 0)])
        band = np.stack([ring(.045, .218), ring(.050, .226), ring(.112, .224), ring(.117, .214)])
        v, f = merge([(hat.reshape(-1, 3), grid_faces(12, 72, True)), (band.reshape(-1, 3), grid_faces(4, 72, True))])
        cr, cf = top_of("k", 1.735, .92, .352, 0, 0)
        n = len(v)
        f = tri(f)
        nh = 11 * 72
        mi = np.r_[np.tile(np.r_[np.zeros(nh), np.ones(3 * 72)], 2), np.full(len(cf), 2)]
        s.hat = obj("k_hat", mesh("k_hat", np.vstack([v, cr]), np.vstack([f, cf + n]), (MAT["felt"], MAT["blue"], MAT["cross"]), True, mi), parent=s.o)
        t = np.linspace(0, 1, 26)
        v, f = tube(np.c_[.006 * np.sin(t * 9), -.40 * t, .014 * np.sin(t * 5)], .066 * (1 - t) ** .8 * (1 + .05 * np.sin(t * 40)) + .003, 16)
        s.nose = obj("k_nose", mesh("k_nose", v, f, (MAT["carrot"],)), parent=s.o)
        s.eye = [obj("k_eye%d" % i, mesh("k_eye%d" % i, *lump((0, 0, 0), .036, 3 + i, 1.0, (14, 18), 2.0), (MAT["coal"],)), parent=s.o) for i in range(5)]
        v, f = scarf(0, .222, .36, .34, .054, 5)
        s.scarf = obj("k_scarf", mesh("k_scarf", v, tri(f), (MAT["blue"],)), parent=s.o)
        s.drop = obj("k_drop", mesh("k_drop", *lump((0, 0, 0), .030, 1, 1.4, (16, 20), 0), (MAT["water"],)), parent=s.o)
        q = np.linspace(0, 2 * np.pi, 160, endpoint=False)[None]
        u = np.linspace(0, 1, 24)[:, None]
        s.U = u
        s.pool = obj("k_pool", mesh("k_pool", np.stack([u * np.cos(q), u * np.sin(q), 0 * u * q], -1).reshape(-1, 3), grid_faces(24, 160, True), (MAT["pool"],)), parent=s.o)
        s.V0 = np.empty(len(s.scarf.data.vertices) * 3, np.float32)
        s.scarf.data.vertices.foreach_get("co", s.V0)
        s.V0 = s.V0.reshape(-1, 3).copy()
        s.last = None

    def set(s, m, c, drop):
        """drop: way of the drop on his nose, 0 ... 1, < 0 none"""
        key = (round(m, 3), round(c, 3), round(drop, 2))
        if key == s.last:
            return
        s.last = key
        th, V = s.th[None], []
        z0 = 0.0
        g = lambda a, k: noise3(np.stack([np.cos(a) * k, np.sin(a) * k, a * 0 + 3.3], -1))
        RP = .375 * (1 + .20 * g(s.th, 1.6) + .09 * g(s.th, 4.0))                        # outline of the puddle
        e = lambda a, b: float(np.clip((c - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((c - a) / (b - a), 0, 1)))
        H = []
        for i, (z, r, fl) in enumerate(BODY["k"]):
            v = s.b[i][0].reshape(110, 160, 3)
            sh = 1 - (.10, .34, .30)[i] * m
            rx, rz = r * sh * (1.0 + (.16 if i == 0 else 0) * m), r * fl * sh * (1 - (.14, .06, .02)[i] * m)
            zc = (rz * .93 if i == 0 else z0 + rz * .80)
            rr, zz = np.hypot(v[..., 0], v[..., 1]), v[..., 2]
            low = np.clip(-zz, 0, 1)
            run = (.5 + .5 * g(np.broadcast_to(th, rr.shape), 5.0 + i)) ** 2              # it runs down in ribs
            q = rr * rx * (1 + m * (.26 * run * (.35 + .65 * low) - .06)) + (m * .20 * np.clip(-zz - .55, 0, 1) * (.6 + run) if i == 0 else 0)
            h = np.maximum(zc + zz * rz - (m * .10 * run * np.clip(.55 - np.abs(zz + .25), 0, 1) if i else 0), .004)
            z0 = zc + rz * .82
            H.append((zc, rz, rx))
            k = e((.10, .0, .0)[i], (1.0, .80, .62)[i])
            u = rr / rr.max()
            if i == 0:                                   # the lowest one runs out flat, a rest of slush in the middle
                tq = u ** .8 * RP[None] * 1.18
                tz = .030 * np.sqrt(np.clip(1 - u ** 4, 0, 1)) + .085 * np.exp(-(u / .42) ** 2) * (1 + .5 * v[..., 0] / rr.max()) + .012
                tz = np.where(zz > 0, tz, .003)
            else:
                tq, tz = u * RP[None] * (.60, .42)[i - 1], .03 + .055 * np.clip(zz, 0, 1) * (1 - u ** 2)
            q, h = q * (1 - k) + tq * k, h * (1 - k) + tz * k
            x, y = q * np.cos(th), q * np.sin(th)
            y = np.where(k > 0, np.maximum(y, -.485 * k - 9 * (1 - k)), y)
            V.append(np.stack([x, y, h], -1).reshape(-1, 3))
        s.body.data.vertices.foreach_set("co", np.vstack(V).astype(np.float32).ravel())
        s.body.data.update()
        k = max(e(.05, .9), .55 * m if m > .2 else 0)       # the water that runs out from under him
        w = RP[None] * (1.55 + .10 * g(s.th, 7.0)) * k
        x, y = s.U * w * np.cos(th), np.clip(s.U * w * np.sin(th), -.492, .47)
        s.pool.data.vertices.foreach_set("co", np.stack([np.clip(x, -.6, .49), y, .013 * np.sqrt(np.clip(1 - s.U ** 6, 0, 1)) + 0 * x], -1).astype(np.float32).ravel())
        s.pool.data.update()
        s.pool.hide_render = bool(k < .02)
        zc, rz, rx = H[2]
        k = e(.0, .78)
        hz = zc + rz * .80                               # the hat slides with the head and comes to rest askew
        E = lambda *a: Matrix.Rotation(a[2], 4, "Z") @ Matrix.Rotation(a[1], 4, "Y") @ Matrix.Rotation(a[0], 4, "X")
        L = lambda a, b, u: [p * (1 - u) + q * u for p, q in zip(a, b)]
        s.hat.matrix_local = Matrix.Translation(L((.03 * m, -.01, hz), (.07, .10, .135), k)) @ E(*L((.10 * m, .30 * m, 0), (-.34, .20, .35), k))
        n = e(.22, .70)
        NM = s.nose.matrix_local = Matrix.Translation(L((0, -rx * .88, zc - .01), (-.24, -.17, .070), n)) @ E(*L((.10 + .35 * m, 0, -.26), (.05, .3, -.62), n))
        for i, o in enumerate(s.eye):
            n = e(.10 + .05 * i, .60 + .06 * i)
            if i < 2:
                a = -math.pi / 2 + (-.36, .36)[i]
                p = (rx * .95 * math.cos(a), rx * .95 * math.sin(a), zc + .045 - .05 * m * (i == 1))
            else:                                        # buttons
                zb, rb, qx = H[1]
                p = (0, -qx * (.93 + .05 * (i == 3)), zb + (.13, .0, -.13)[i - 2])
            s.eye[i].matrix_local = Matrix.Translation(L(p, ((-.05, -.36, .050), (.13, -.31, .055), (.30, -.22, .05), (-.36, .06, .045), (.02, -.24, .07))[i], n))
        k = e(.05, .85)
        zb, rb, qx = H[1]
        v = s.V0 * (1 - .10 * m, 1 - .10 * m, 1)
        zn = zb + rb * .86
        a = np.arctan2(v[:, 1], v[:, 0])
        rr = np.hypot(v[:, 0], v[:, 1])
        out = np.clip(-v[:, 2] - .05, 0, 1)
        f = np.stack([(rr + out * .55) * np.cos(a) * 1.05 + .10, np.maximum((rr + out * .55) * np.sin(a) * 1.05 + .02, -.47), .055 + v[:, 2] * .25 * (out <= 0) + .02 * np.sin(5 * a)], -1)
        v = (v + (0, 0, zn)) * (1 - k) + f * k
        s.scarf.data.vertices.foreach_set("co", v.astype(np.float32).ravel())
        s.scarf.data.update()
        w = next(n for n in MAT["king"].node_tree.nodes if n.name == "wet")
        w.outputs[0].default_value = float(np.clip(m * 1.2 + c, 0, 1))
        s.drop.hide_render = bool(drop < 0)
        if drop >= 0:                                    # along the carrot, then down
            t = min(1.0, drop / .72)
            tip = NM @ Vector((0, -.39 * (.25 + .75 * t), -.030 * (1 - t) - .014))
            s.drop.location = tip - Vector((0, 0, 1.6 * max(0, drop - .72) ** 2 * 6))

    def hide(s, v):
        for o in s.o.children_recursive:
            o.hide_render = v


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
    for r in range(8):                                  # the sides are deep in snow
        for x0, x1 in ((-.50, 0.0), (8.0, 8.50)):
            ps.append(block(x0, x1, r - .05, r + 1, tread(r) + .19, tread(r - 1) - .06, 91 + r * 2 + x0, 16, .13, 2.4))
    obj("steps", mesh("steps", *merge(ps), (MAT["steps"],)))


def rock(c, s, seed):
    """a boulder: a ball pushed about by noise"""
    a, b = np.linspace(0, np.pi, 40), np.linspace(0, 2 * np.pi, 64, endpoint=False)
    A, B_ = np.meshgrid(a, b, indexing="ij")
    d = np.stack([np.sin(A) * np.cos(B_), np.sin(A) * np.sin(B_), np.cos(A)], -1)
    r = 1 + .42 * fbm(d * 1.3 + seed * 5.7, 5)
    return (d * r[..., None] * np.asarray(s) + np.asarray(c)).reshape(-1, 3), grid_faces(40, 64, True)


def fir(h, seed):
    """a fir: layers of drooping, torn skirts"""
    g, ps = np.random.default_rng(seed), []
    n, q = 84, np.linspace(0, 2 * np.pi, 84, endpoint=False)
    L = 9
    for i in range(L):
        u = i / (L - 1)
        z0, r = h * (.13 + .80 * u), h * .27 * (1 - u) ** .85 + .03 * h
        d = h * .17 * (1 - .45 * u)
        tooth = 1 - .30 * (np.arange(n) % 4 == 0) - .10 * g.random(n) - .16 * np.abs(np.sin(q * (3 + i % 3) + g.uniform(0, 6)))
        k = np.linspace(0, 1, 8)[:, None]
        rr = r * k ** .85 * (1 - k * (1 - tooth[None]))
        z = z0 + d * (1 - k) - d * .75 * k ** 2.2 + .012 * h * np.sin(q * 11 + i)[None] * k
        ps.append((np.stack([rr * np.cos(q), rr * np.sin(q), np.broadcast_to(z, rr.shape)], -1).reshape(-1, 3), grid_faces(8, n, True)[:, ::-1]))
    ps.append(tube([(0, 0, -.1), (0, 0, h * .5), (0, 0, h * 1.02)], (.035 * h, .025 * h, .004 * h), 10))
    return merge(ps)


def lantern(x, y, z, seed):
    """an iron lantern on a post; its light is a lamp of the scene"""
    iron, box = [], lambda cx, cy, cz, a, b, c: ([(cx + i * a, cy + j * b, cz + k * c) for k in (-1, 1) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    h = z + .80
    iron += [tube([(x, y, z - .1), (x, y, h)], .026, 8), box(x, y, h + .01, .105, .105, .014), box(x, y, h + .275, .125, .125, .014)]
    iron += [box(x + i * .088, y + j * .088, h + .14, .010, .010, .13) for i in (-1, 1) for j in (-1, 1)]
    q = [(np.array(v), np.array(f)) for v, f in iron]
    r = np.linspace(0, 2 * np.pi, 5)[:4] + np.pi / 4
    q.append((np.array([(x + a * math.cos(t), y + a * math.sin(t), h + b) for a, b in ((.17, .285), (.06, .37), (.0, .40)) for t in r]), grid_faces(3, 4, True)))
    obj("lan%d" % seed, mesh("lan%d" % seed, *merge(q), (MAT["iron"],), False))
    obj("can%d" % seed, mesh("can%d" % seed, *lump((x, y, h + .125), .050, seed, 1.5, (16, 20), .3), (MAT["candle"],)))
    obj("cap%d" % seed, mesh("cap%d" % seed, *lump((x, y, h + .375), .125, seed + 4, .42, (20, 28)), (MAT["rock"],)))
    o = light("lamp%d" % seed, "POINT", (1.0, .50, .17), 20, (x, y - .02, h + .13), size=.05)
    for n in ("lan%d" % seed, "can%d" % seed):
        bpy.data.objects[n].visible_shadow = False
    return o


LANTERNS = ((8.27, 5.5, 5), (-.27, 4.5, 4), (8.27, 2.5, 2), (-.27, 1.5, 1), (2.0, 8.72, 8), (6.0, 8.72, 8))


def place():
    """a ledge with firs under the mountain, drifts beside the stairs, the camp fire below the last step"""
    MAT["water"] = plain("water", (.75, .85, .95), .03, vary=(.7, .8, .9), Transmission_Weight=.0, Specular_IOR_Level=1.0)
    MAT["pool"] = plain("pool", (.040, .058, .090), .03, vary=(.030, .046, .075), scale=3, Specular_IOR_Level=1.0, Coat_Weight=1.0, Coat_Roughness=.01)
    stairs()
    L = tread(8) + .02
    n = 170
    X, Y = np.meshgrid(np.linspace(-20, 28, n), np.linspace(8.0, 26, n), indexing="ij")
    Z = L - .02 + .16 * fbm(np.stack([X * .5, Y * .5, X * 0], -1), 4) * np.clip((Y - 8.05) * 2, 0, 1) + .10 * np.clip((Y - 8.02) * 6, 0, 1) + .10 * np.clip(Y - 10, 0, 9) + .3 * np.clip(np.abs(X - 4) - 5.5, 0, 9)
    fr = np.stack([X[:, :1], np.full((n, 1), 7.99), np.full((n, 1), tread(7) - .2)], -1)
    obj("ledge", mesh("ledge", np.concatenate([fr, np.stack([X, Y, Z], -1)], 1).reshape(-1, 3), grid_faces(n, n + 1), (MAT["ruin"],)))
    g = np.random.default_rng(3)
    ps = []
    for i in range(30):
        s = -1 if i % 2 else 1
        r = -2.2 + (i // 2) * .80
        w = g.uniform(.8, 1.4)
        if s > 0 and r < 2.6:                            # room for the camera after the mate
            continue
        ps.append(rock((4 + s * (5.02 + w * .95 + g.uniform(0, .5)), r + g.uniform(-.3, .3), max(-.6, r * R) - .25), (w, w * 1.15, w * g.uniform(.65, 1.0)), i))
    obj("rock", mesh("rock", *merge(ps), (MAT["rock"],)))
    n = 240                                             # the field below rank 1, trodden and thawed round the fire
    X, Y = np.meshgrid(np.linspace(-26, 34, n), np.linspace(-26, 3, n), indexing="ij")
    d = np.hypot(X - FIRE[0], Y - FIRE[1])
    Z = -.40 + (.07 * fbm(np.stack([X * 1.1, Y * 1.1, X * 0 + 9], -1), 4) + .03 * fbm(np.stack([X * 4, Y * 4, X * 0], -1), 2)) * np.clip(d - .8, .15, 1) - .10 * np.exp(-(d / 1.3) ** 4) + .20 * np.exp(-((Y - .1) / .5) ** 2) * (.6 + fbm(np.stack([X, Y, X * 0], -1), 2))
    obj("sand", mesh("sand", np.stack([X, Y, Z], -1).reshape(-1, 3), grid_faces(n, n), (MAT["sand"],)))
    X, Y = np.meshgrid(np.linspace(-34, 42, 150), np.linspace(27, 40, 50), indexing="ij")               # the mountain behind
    rid = np.abs(fbm(np.stack([X * .13, Y * .13, X * 0 + 2], -1), 5))
    Z = 4 + np.clip((Y - 27) / 9, 0, 1) * (17 * np.exp(-((X - 9) / 11) ** 2) + 9 * np.exp(-((X + 16) / 9) ** 2) + 7 * np.exp(-((X - 32) / 8) ** 2) + 3) * (1.15 - .9 * rid)
    obj("peak", mesh("peak", np.stack([X, Y, Z], -1).reshape(-1, 3), grid_faces(150, 50), (MAT["peak"],)))
    kinds = [mesh(f"fir{i}", *fir(1.0, 30 + i), (MAT["fir"],)) for i in range(4)]
    i = 0
    spots = [(-1.6, 11.6, 5.2), (1.2, 12.6, 6.6), (3.5, 11.2, 3.4), (6.0, 12.4, 6.0), (8.6, 11.4, 4.6), (11.2, 12.3, 6.4), (-4.6, 12.0, 6.2)] + [(x, 14 + g.uniform(0, 5), g.uniform(5, 8)) for x in np.arange(-15, 24, 2.3)]
    spots += [(4 + s * g.uniform(5.7, 7.2), r, g.uniform(1.3, 2.7)) for r in np.arange(-1.5, 8.5, 1.1) for s in (-1, 1) if s < 0 or r > 3] + [(-3.3, -3.8, 3.0)]
    for x, y, h in spots:
        o = obj(f"f{i}", kinds[i % 4], (x, y, L + .1 if y > 9 else max(-.5, y * R) + .1))
        o.scale = (h, h, h)
        o.rotation_euler = (g.normal(0, .03), g.normal(0, .03), g.uniform(0, 6.28))
        i += 1
    q = [lantern(x, y, tread(r) + (.19 if r < 8 else .10), i) for i, (x, y, r) in enumerate(LANTERNS)]
    fx, fy, fz = FIRE                                   # stones, logs, embers
    ps = [rock((fx + .72 * math.cos(a), fy + .62 * math.sin(a), fz + .05), (.15, .14, .12), 300 + k) for k, a in enumerate(np.linspace(0, 6.28, 15)[:-1])]
    obj("ring", mesh("ring", *merge(ps), (MAT["ring"],)))
    ps = []
    for k, a in enumerate((.2, 1.35, 2.5, 3.6, 4.7, 5.6)):
        c, s = math.cos(a), math.sin(a)
        ps.append(tube([(fx + .56 * c, fy + .50 * s, fz + .02), (fx + .20 * c, fy + .18 * s, fz + .30), (fx - .10 * c, fy - .10 * s, fz + .52)], (.080, .072, .058), 14))
    v, f = merge(ps)
    obj("logs", mesh("logs", v + .015 * fbm(v * 9, 3)[:, None], f, (MAT["wood"],)))
    obj("embers", mesh("embers", *merge([lump((fx + .30 * math.cos(a) * b, fy + .26 * math.sin(a) * b, fz + .05), .10, k, .6, (14, 18), 3) for k, (a, b) in enumerate(((0, 0), (0, 1), (1, 1), (2.1, 1), (3.2, 1), (4.2, 1), (5.2, 1)))]), (MAT["ember"],)))
    z = np.linspace(0, 1, 16)[:, None]                  # only mirrors see this flame; the real one is drawn in comp.py
    a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    w = .34 * np.sin(np.pi * z ** .6) ** .8 + .01
    o = obj("flame", mesh("flame", np.stack([fx + w * np.cos(a) + .06 * np.sin(z * 7), fy + w * np.sin(a), np.broadcast_to(fz + .2 + 1.25 * z, (16, 20))], -1).reshape(-1, 3), grid_faces(16, 20, True), (MAT["flame"],)))
    o.visible_camera = o.visible_diffuse = o.visible_shadow = False
    MAT["shine"] = glow("shine", (1, .46, .12), (1, .30, .05), 2.6)
    v = np.array([(6.05, 1.75, .62), (7.35, 1.75, .62), (7.35, 2.35, 1.25), (6.05, 2.35, 1.25)])
    o = obj("shine", mesh("shine", v, [(0, 1, 2, 3)], (MAT["shine"],)))     # firelight in the puddle; only mirrors see it
    o.visible_camera = o.visible_diffuse = o.visible_shadow = False
    for n in ("logs", "embers", "ring"):
        bpy.data.objects[n].visible_shadow = False
    return q


def left_behind():
    """what is left of the white queen: her coronet and her red scarf in the snow"""
    v, f = top_of("q", 1.27, .92, 0, 0, 0)
    a = mesh("coronet", v, f, (MAT["gold"],))
    v, f = scarf(0, .20, .34, .34, .050, 2)
    v = np.stack([v[:, 0] * 1.25, v[:, 1] * 1.05 + np.minimum(0, v[:, 2] + .05) * .8, .055 + np.maximum(v[:, 2], -.05) * .3 + .02 * np.sin(v[:, 0] * 14)], -1)
    b = mesh("shawl", v, tri(f), (MAT["red"],))
    e = bpy.data.objects.new("left", None)
    bpy.context.scene.collection.objects.link(e)
    o = obj("coronet", a, (-.36, .10, .10), e)
    o.rotation_euler = (math.radians(24), math.radians(-14), .3)
    obj("shawl", b, (.12, -.05, 0), e)
    return e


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
        if b"python" in c[0] and any(b"edits/" in a and a.endswith(b".py") and b"snow-king" not in a for a in c[1:4]):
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
    """light of the night sky. Not seen by the camera"""
    w = bpy.data.worlds.new("w")
    bpy.context.scene.world = w
    w.use_nodes = True
    t = w.node_tree
    t.nodes.clear()
    g = t.nodes.new("ShaderNodeTexCoord")
    x = t.nodes.new("ShaderNodeSeparateXYZ")
    r = t.nodes.new("ShaderNodeValToRGB")
    e = r.color_ramp.elements
    e[0].position, e[0].color = 0.0, (.030, .034, .055, 1)
    e[1].position, e[1].color = 1.0, (.30, .46, .85, 1)
    for p, c in ((.45, (.040, .060, .115, 1)), (.62, (.10, .17, .34, 1))):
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
