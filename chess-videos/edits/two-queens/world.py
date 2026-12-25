"""The 3D world (Blender 5.3 as bpy, Cycles): wet stone board, porcelain and lacquer, two dressed queens, the rose, light.

One square = 1 unit, a1 = (.5, .5), White at the near side (small y)."""
import math
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P                                        # noqa: E402

MESH = P.BUILD / "mesh"                                 # made by meshes.sh
TEX = P.BUILD / "tex"
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
ZS = dict(p=.82, n=.90, b=.80, r=.86, q=.80, k=.78)     # the tall set, a little shorter
TOP = dict(p=.94 * .82, n=1.17 * .90, b=1.44 * .80, r=1.12 * .86, q=1.69 * .80, k=2.12 * .78)
SXY = 1.0
PINK, VIOL, RED = (1.0, .035, .24), (.24, .035, 1.0), (1.0, .010, .012)
CROSS_TILT = 0.0                                        # the board film looks down: there the kings' crosses lean back to face us
ROSE = dict(size=.23, tilt=54, turn=30, stem=.62, at=(-.30, -.46))
sq = lambda n: (ord(n[0]) - 96.5, int(n[1]) - .5)


# ---- small helpers ----------------------------------------------------------------------------------------------------------
def mesh(name, V, F, mat=None, smooth=True, uv=None):
    me = bpy.data.meshes.new(name)
    V = np.asarray(V, np.float32)
    F = np.asarray(F, np.int32)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    me.loops.add(F.size)
    me.loops.foreach_set("vertex_index", F.ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, F.size, F.shape[1], dtype=np.int32))
    if uv is not None:
        me.uv_layers.new(name="uv").data.foreach_set("uv", np.asarray(uv, np.float32)[F.ravel()].ravel())
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.full(len(F), smooth))
    if mat:
        me.materials.append(mat)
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
    j2 = (j + 1) % b
    return np.stack([i * b + j, i * b + j2, (i + 1) * b + j2, (i + 1) * b + j], -1).reshape(-1, 4)


def tube(P_, r, seg=12):
    P_ = np.asarray(P_, float)
    r = np.broadcast_to(np.asarray(r, float), (len(P_),))
    T = np.gradient(P_, axis=0)
    T /= np.maximum(1e-9, np.linalg.norm(T, axis=1, keepdims=True))
    a = np.array((1., 0, 0)) if abs(T[0][0]) < .9 else np.array((0, 1., 0))
    n = a - (a @ T[0]) * T[0]
    Nn = [n / np.linalg.norm(n)]
    for k in range(1, len(P_)):
        n = Nn[-1] - (Nn[-1] @ T[k]) * T[k]
        Nn.append(n / np.linalg.norm(n))
    Nn = np.array(Nn)
    B = np.cross(T, Nn)
    q = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    v = P_[:, None] + r[:, None, None] * (np.cos(q)[None, :, None] * Nn[:, None] + np.sin(q)[None, :, None] * B[:, None])
    return v.reshape(-1, 3), grid_faces(len(P_), seg, True)


class Nodes:
    """a thin wrapper so that materials stay short"""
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

    def m(s, op, a, b=0.0, c=0.0):
        nd = s.t.nodes.new("ShaderNodeMath")
        nd.operation = op
        for i, v in enumerate((a, b, c)):
            s.link(v, nd.inputs[i])
        return nd.outputs[0]

    def img(s, name, raw, vec, interp="Linear"):
        nd = s.t.nodes.new("ShaderNodeTexImage")
        nd.image = bpy.data.images.load(str(TEX / name), check_existing=True)
        nd.image.colorspace_settings.name = "Non-Color" if raw else "sRGB"
        nd.interpolation = interp
        nd.extension = "EXTEND"
        s.link(vec, nd.inputs[0])
        return nd.outputs[0]

    def mix(s, f, a, b, kind="MIX"):
        nd = s.t.nodes.new("ShaderNodeMix")
        nd.data_type, nd.blend_type = "RGBA", kind
        for i, v in ((0, f), (6, a), (7, b)):
            s.link(v, nd.inputs[i])
        return nd.outputs[2]

    def mul(s, a, b):
        nd = s.t.nodes.new("ShaderNodeVectorMath")
        nd.operation = "MULTIPLY"
        s.link(a, nd.inputs[0])
        s.link(b, nd.inputs[1])
        return nd.outputs[0]

    def out(s, surf):
        nd = s.t.nodes.new("ShaderNodeOutputMaterial")
        s.t.links.new(surf, nd.inputs[0])
        return s.mat


def principled(name, base, rough, **k):
    N = Nodes(name)
    return N.out(N.n("ShaderNodeBsdfPrincipled", Base_Color=(*base, 1), Roughness=rough, **k))


def emission(name, col, e, seen=None):
    """seen: strength for the camera and mirrors; e: what it gives to the things round it"""
    N = Nodes(name)
    if seen is not None:
        d = N.n("ShaderNodeLightPath", "Is Diffuse Ray")
        g = N.n("ShaderNodeLightPath", "Is Camera Ray")
        e = N.m("ADD", N.m("MULTIPLY", N.m("SUBTRACT", 1.0, g), e), N.m("MULTIPLY", g, seen))
    return N.out(N.n("ShaderNodeEmission", Color=(*col, 1), Strength=e))


# ---- materials --------------------------------------------------------------------------------------------------------------
MAT = {}


def materials():
    MAT.clear()
    MAT["w"] = principled("porcelain", (.80, .655, .635), .20, Coat_Weight=.7, Coat_Roughness=.05, Specular_IOR_Level=.5, Subsurface_Weight=.10, Subsurface_Radius=(.10, .035, .03), Subsurface_Scale=.12)
    MAT["b"] = principled("lacquer", (.0100, .0065, .0145), .24, Coat_Weight=1.0, Coat_Roughness=.05, Coat_IOR=1.7, Specular_IOR_Level=.7)
    MAT["gold"] = principled("gold", (1.0, .60, .42), .24, Metallic=.75, Coat_Weight=.5)
    MAT["ame"] = principled("amethyst", (.50, .34, .95), .20, Metallic=1.0)
    MAT["petal"] = principled("petal", (.300, .0040, .0140), .46, Sheen_Weight=.55, Sheen_Roughness=.35, Sheen_Tint=(1, .10, .16, 1), Subsurface_Weight=.16, Subsurface_Radius=(.09, .010, .010), Subsurface_Scale=.05, Specular_IOR_Level=.35)
    MAT["leaf"] = principled("leaf", (.010, .036, .012), .34, Specular_IOR_Level=.5)
    MAT["pink"] = emission("pink", (1.0, .045, .27), 17, 2.6)
    MAT["viol"] = emission("viol", (.30, .055, 1.0), 26, 2.6)
    MAT["drop"] = principled("drop", (1, 1, 1), .0, Transmission_Weight=1.0, IOR=1.33)


def stone_material(ripple=None, wet=1.0, glow=None, sat=1.0):
    """albedo and water come as pictures; ripple = a picture with the rings of the rain, glow = light in the stone; both change with every frame"""
    N = Nodes("stone")
    p = N.n("ShaderNodeNewGeometry", "Position")
    uv = N.n("ShaderNodeVectorMath", sets=dict(operation="MULTIPLY_ADD"), i0=p, i1=(1 / 9, 1 / 9, 0), i2=(.5 / 9, .5 / 9, 0))
    col = N.img("albedo.png", False, uv)
    if sat < 1:
        col = N.n("ShaderNodeHueSaturation", Saturation=sat, Color=col)
    met = N.img("metal.png", True, uv)
    h = N.m("MULTIPLY", N.img("water.png", True, uv, "Cubic"), .03 * wet)
    if ripple:
        nd = N.t.nodes.new("ShaderNodeTexImage")
        nd.name = "ripple"
        nd.image, nd.interpolation, nd.extension = ripple, "Cubic", "EXTEND"
        N.link(uv, nd.inputs[0])
        h = N.m("ADD", h, N.m("MULTIPLY", N.m("SUBTRACT", nd.outputs[0], .5), .02))
    b = N.n("ShaderNodeBump", Strength=1.0, Distance=1.0, Height=h)
    q = N.t.nodes.new("ShaderNodeBsdfPrincipled")
    for k, v in (("Base Color", col), ("Roughness", .17), ("Metallic", N.m("MULTIPLY", met, .8)), ("Specular IOR Level", .55), ("Coat Weight", 1.0), ("Coat Roughness", .025), ("Coat IOR", 1.42), ("Coat Normal", b)):
        N.link(v, q.inputs[k])
    if glow:
        nd = N.t.nodes.new("ShaderNodeTexImage")
        nd.name = "glow"
        nd.image, nd.interpolation, nd.extension = glow, "Linear", "EXTEND"
        N.link(uv, nd.inputs[0])
        N.link(N.mix(.55, nd.outputs[0], N.mul(nd.outputs[0], N.mul(col, (9., 9., 9.)))), q.inputs["Emission Color"])
        q.inputs["Emission Strength"].default_value = 1.0
    return N.out(q.outputs[0])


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


def body(p):
    """mesh of a piece, letter as in FEN"""
    if p not in _me:
        k, col = p.lower(), "w" if p.isupper() else "b"
        v, f, nn = ply(KIND[k])
        v *= (SXY, SXY, ZS[k])
        nn = nn / (SXY, SXY, ZS[k])
        z, r = v[:, 2] / ZS[k], np.hypot(v[:, 0], v[:, 1])
        jewel = z > 1.712 if k == "k" else (z > 1.545) & (r > .283) | (z > 1.585) & (r < .085) if k == "q" else None
        if k == "k" and CROSS_TILT:
            a, h = math.radians(CROSS_TILT), 1.705 * ZS[k]
            m, c, s = z > 1.705, math.cos(a), math.sin(a)
            for q, o in ((v, h), (nn, 0.0)):
                y0, z0 = q[m, 1].copy(), q[m, 2] - o
                q[m, 1], q[m, 2] = y0 * c + z0 * s, o + z0 * c - y0 * s
        if k == "n":                                    # knights look at each other's side, a little turned to us
            a = math.radians(28 if col == "w" else 152)
            c, s = math.cos(a), math.sin(a)
            v, nn = (np.c_[q[:, 0] * c - q[:, 1] * s, q[:, 0] * s + q[:, 1] * c, q[:, 2]] for q in (v, nn))
        _me[p] = mesh(p, v, f, MAT[col])
        if jewel is not None:                           # crosses and crowns in metal
            _me[p].materials.append(MAT["gold" if col == "w" else "ame"])
            _me[p].polygons.foreach_set("material_index", jewel[f].all(1).astype(np.int32))
        _me[p].normals_split_custom_set_from_vertices((nn / np.maximum(1e-9, np.linalg.norm(nn, axis=1, keepdims=True))).astype(np.float32))
    return _me[p]


def profile(k):
    """outer radius at every height"""
    v = ply(KIND[k])[0]
    z = v[:, 2] * ZS[k]
    r = np.hypot(v[:, 0], v[:, 1]) * SXY
    e = np.linspace(0, z.max(), 90)
    i = np.clip(np.digitize(z, e) - 1, 0, 88)
    q = np.zeros(89)
    np.maximum.at(q, i, r)
    return (e[1:] + e[:-1]) / 2, q


def dress(col):
    """white queen: one hot pink line that winds once and a half round her, a ring at the collar. black queen: three violet rings, violet pearl"""
    z, r = profile("q")
    top = TOP["q"]
    out = []
    ring = lambda h, k, w: tube([(k * math.cos(a), k * math.sin(a), h) for a in np.linspace(0, 2 * np.pi, 97)], w, 10)
    if col == "w":
        t = np.linspace(0, 1, 260)
        h = .15 + (top * .60 - .15) * t
        a = math.radians(215) + 2 * np.pi * 1.55 * t
        k = np.interp(h, z, r) + .013
        for _ in range(3):
            k = np.maximum(k, np.convolve(np.pad(k, 7, mode="edge"), np.ones(15) / 15, "valid"))
        out.append(tube(np.c_[k * np.cos(a), k * np.sin(a), h], .0125 * np.sin(np.pi * np.clip(t * 14, 0, .5)) * np.sin(np.pi * np.clip((1 - t) * 14, 0, .5)) + .0005, 10))
        h = top * .672
        out.append(ring(h, np.interp(h, z, r) + .008, .0095))
    else:
        for h, w in ((.128 * .8 + .06, .0125), (top * .672, .0115)):
            out.append(ring(h, np.interp(h, z, r) + .010, w))
        t = np.linspace(0, 1, 60)
        for i in range(3):                              # three fine seams up the gown
            a = 2 * np.pi * (i / 3) + math.radians(-78)
            h = .24 + (top * .56 - .24) * t
            k = np.interp(h, z, r) + .004
            out.append(tube(np.c_[k * np.cos(a), k * np.sin(a), h], .0055, 8))
    n, V, F = 0, [], []
    for v, f in out:
        V.append(v)
        F.append(f + n)
        n += len(v)
    return np.vstack(V), np.vstack(F)


def rose_mesh(size=.20, seed=3):
    """many petals on one spiral (after Paul Nylander's rose), edges curled and uneven"""
    nx, nt = 26, 1150
    x = np.linspace(0, 1, nx)[None]
    th = np.linspace(-2 * np.pi, 15 * np.pi, nt)[:, None]
    rng = np.random.default_rng(seed)
    ph = np.pi / 2 * np.exp(-th / (8 * np.pi))
    c = 3.6 * th + .22 * np.sin(1.7 * th + 1)
    X = 1 - .5 * (1.25 * (1 - np.mod(c, 2 * np.pi) / np.pi) ** 2 - .25) ** 2
    y = 1.95653 * x ** 2 * (1.27689 * x - 1) ** 2 * np.sin(ph)
    y = y + .030 * x ** 5 * np.sin(7.3 * th + 2 * np.sin(2.1 * th)) * np.clip(th / 8, 0, 1)      # wavy rims
    r = X * (x * np.sin(ph) + y * np.cos(ph))
    z = X * (x * np.cos(ph) - y * np.sin(ph))
    r *= 1 + .02 * np.sin(5 * th)
    v = np.stack([r * np.sin(th), r * np.cos(th), z * 1.02], -1) * size
    f = grid_faces(nt, nx)
    # the seam between two petals would be stretched: leave it out
    m = np.mod(c[:, 0], 2 * np.pi)
    jump = np.r_[np.diff(m) < 0, False]
    keep = ~jump[np.repeat(np.arange(nt - 1), nx - 1)]
    return v.reshape(-1, 3), f[keep]


def petal_mesh(L=.20, wd=.17, cup=.05, curl=.05, seed=0):
    u, v = np.meshgrid(np.linspace(0, 1, 22), np.linspace(-1, 1, 19), indexing="ij")
    rng = np.random.default_rng(seed)
    w = wd * .5 * np.sin(np.pi * np.clip(u * .93 + .07, 0, 1) ** .72) ** .62
    x = v * w
    y = L * (u - .5) - .012 * np.cos(np.pi * v) * (u > .9) * (u - .9) * 10 * 0
    y = y - .10 * L * np.abs(v) ** 2.2 * u ** 2 + .022 * L * np.cos(3 * np.pi * v) * u ** 5
    z = cup * (v ** 2) * np.sin(np.pi * u) ** .7 + curl * (u - .35) ** 2 * 2.2 - .012 * np.sin(5 * u + 6 * v + rng.uniform(0, 6)) * u + curl * .9 * np.clip(u - .82, 0, 1) * 1.6 * (v ** 2 - .4) * -1
    return np.stack([x, y, z], -1).reshape(-1, 3), grid_faces(22, 19)


def rose(name, loc, size=.17, tilt=62, turn=-35, stem=.62, parent=None, drops=0):
    """a cut rose lying on the stone: head towards us, stem behind it"""
    e = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(e)
    e.location = loc
    if parent:
        e.parent = parent
    v, f = rose_mesh(size)
    R = Matrix.Rotation(math.radians(turn), 4, "Z") @ Matrix.Rotation(math.radians(tilt), 4, "X")
    lift = size * .80
    o = obj(name + "_head", mesh(name + "_head", v, f, MAT["petal"]), parent=e)
    o.matrix_local = Matrix.Translation((0, 0, lift)) @ R
    d = np.array(R.to_3x3() @ Vector((0, 0, -1)))
    side = np.array((d[1], -d[0], 0))
    t = np.linspace(0, 1, 40)[:, None]
    p = np.array((0, 0, lift)) + d * stem * t + side * .12 * stem * np.sin(np.pi * t * .9) * t
    p[:, 2] = np.maximum(p[:, 2] * 0 + lift * (1 - np.minimum(1, t[:, 0] * 2.2)) ** 1.5 + .020, .020)
    sv, sf = tube(p, .0135 + .008 * np.exp(-t[:, 0] * 18), 12)
    obj(name + "_stem", mesh(name + "_stem", sv, sf, MAT["leaf"]), parent=e)
    for i, a in enumerate(np.linspace(0, 360, 6)[:-1]):                       # sepals
        lv, lf = petal_mesh(size * .95, size * .26, .02, .06, 20 + i)
        q = obj(f"{name}_sep{i}", mesh(f"{name}_sep{i}", lv + (0, size * .52, 0), lf, MAT["leaf"]), parent=e)
        q.matrix_local = Matrix.Translation((0, 0, lift)) @ R @ Matrix.Rotation(math.radians(a), 4, "Z") @ Matrix.Rotation(math.radians(28), 4, "X")
    for i, (u, s, k) in enumerate(((.42, 1, 1.0), (.60, -1, .82), (.80, 1, .66))):       # leaves
        lv, lf = petal_mesh(.30 * k * stem / .62, .15 * k * stem / .62, .018, .05, 40 + i)
        q = obj(f"{name}_leaf{i}", mesh(f"{name}_leaf{i}", lv + (0, .15 * k * stem / .62, 0), lf, MAT["leaf"]), parent=e)
        g = p[int(u * 39)]
        ang = math.atan2(d[1], d[0]) - math.pi / 2 + s * .85
        q.matrix_local = Matrix.Translation(g + (0, 0, .012)) @ Matrix.Rotation(ang, 4, "Z") @ Matrix.Rotation(math.radians(9), 4, "X")
    if drops:
        rng = np.random.default_rng(8)
        idx = rng.choice(len(v), drops, replace=False)
        idx = idx[np.linalg.norm(v[idx][:, :2], axis=1) > size * .3]
        import bmesh
        bm = bmesh.new()
        for i in idx:
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=float(rng.uniform(.004, .012) * size / .17), matrix=Matrix.Translation(v[i].tolist()) @ Matrix.Diagonal((1, 1, .8, 1)))
        me = bpy.data.meshes.new(name + "_drops")
        bm.to_mesh(me)
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        me.materials.append(MAT["drop"])
        q = obj(name + "_drops", me, parent=e)
        q.matrix_local = o.matrix_local
    return e


def piece(p, loc, dressed=True, with_rose=True, name=None):
    """an empty that carries the piece (and what a queen wears)"""
    e = bpy.data.objects.new(name or p, None)
    bpy.context.scene.collection.objects.link(e)
    e.location = (*loc, 0) if len(loc) == 2 else loc
    obj(e.name + "_body", body(p), parent=e)
    if p in "Qq" and dressed:
        v, f = dress("w" if p == "Q" else "b")
        obj(e.name + "_line", mesh(e.name + "_line", v, f, MAT["pink" if p == "Q" else "viol"]), parent=e)
        if p == "Q" and with_rose:
            rose(e.name + "_rose", (*ROSE["at"], 0), ROSE["size"], ROSE["tilt"], ROSE["turn"], ROSE["stem"], e)
    return e


_seen = [time.time()]


def threads():
    """1 while the film that goes first is rendering (its shoot.py is in the process list, or was within the last minute), then 4; TQ_THREADS fixes it"""
    if os.environ.get("TQ_THREADS"):
        return int(os.environ["TQ_THREADS"])
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                c = (p / "cmdline").read_bytes()
            except OSError:
                continue
            if b"fools-carousel/shoot.py" in c and b"python" in c.split(b"\0")[0]:
                _seen[0] = time.time()
                break
    n = 1 if time.time() - _seen[0] < 60 else 4
    try:                                                # weight of this session among the others
        Path(f"/proc/{os.getpid()}/autogroup").write_text("15" if n == 1 else "0")
    except OSError:
        pass
    return n


# ---- stage ------------------------------------------------------------------------------------------------------------------
def reset(w, h, spp):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _me.clear()
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.render.threads_mode, s.render.threads = "FIXED", threads()
    s.cycles.samples, s.cycles.use_adaptive_sampling = spp, True
    s.cycles.adaptive_threshold, s.cycles.adaptive_min_samples = .02, max(4, spp // 3)
    s.cycles.use_denoising, s.cycles.denoiser = True, "OPENIMAGEDENOISE"
    s.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    s.cycles.max_bounces, s.cycles.diffuse_bounces, s.cycles.glossy_bounces, s.cycles.transmission_bounces = 6, 2, 4, 4
    s.cycles.caustics_reflective = s.cycles.caustics_refractive = False
    s.cycles.sample_clamp_indirect, s.cycles.sample_clamp_direct = 4.0, 0
    s.cycles.blur_glossy = .5
    s.render.use_persistent_data = True
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = w, h, 100
    s.render.image_settings.file_format, s.render.image_settings.color_depth, s.render.image_settings.exr_codec = "OPEN_EXR", "16", "ZIP"
    s.view_settings.view_transform = "Raw"
    s.render.film_transparent = False
    materials()
    return s


def sky(strength=1.0, turn=0.0, tint=(1, 1, 1), sat=1.0):
    w = bpy.data.worlds.new("w")
    bpy.context.scene.world = w
    w.use_nodes = True
    t = w.node_tree
    t.nodes.clear()
    c = t.nodes.new("ShaderNodeTexCoord")
    m = t.nodes.new("ShaderNodeMapping")
    m.inputs["Rotation"].default_value = (0, 0, math.radians(turn))
    e = t.nodes.new("ShaderNodeTexEnvironment")
    e.image = bpy.data.images.load(str(TEX / "panorama.hdr"), check_existing=True)
    b = t.nodes.new("ShaderNodeBackground")
    g = t.nodes.new("ShaderNodeMix")
    g.data_type, g.blend_type = "RGBA", "MULTIPLY"
    g.inputs[0].default_value = 1.0
    g.inputs[7].default_value = (*tint, 1)
    o = t.nodes.new("ShaderNodeOutputWorld")
    t.links.new(c.outputs["Generated"], m.inputs[0])
    t.links.new(m.outputs[0], e.inputs[0])
    h = t.nodes.new("ShaderNodeHueSaturation")
    h.inputs["Saturation"].default_value = sat
    t.links.new(e.outputs[0], h.inputs["Color"])
    t.links.new(h.outputs[0], g.inputs[6])
    t.links.new(g.outputs[2], b.inputs[0])
    b.inputs[1].default_value = strength
    t.links.new(b.outputs[0], o.inputs[0])
    return b, m


def area(name, loc, target, sx, sy, col, power, spread=180, vis=False):
    l = bpy.data.lights.new(name, "AREA")
    l.shape, l.size, l.size_y, l.color, l.energy = "RECTANGLE", sx, sy, col, power
    l.spread = math.radians(spread)
    o = obj(name, l, loc)
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y")
    o.visible_camera = vis
    return o


def card(name, loc, target, sx, sy, pic, strength):
    """a lit picture that only shows in reflections"""
    N = Nodes(name)
    uv = N.n("ShaderNodeTexCoord", "UV")
    c = N.img(pic, True, uv)
    m = N.out(N.n("ShaderNodeEmission", Color=c, Strength=strength))
    me = mesh(name, [(-sx / 2, -sy / 2, 0), (sx / 2, -sy / 2, 0), (sx / 2, sy / 2, 0), (-sx / 2, sy / 2, 0)], [(0, 1, 2, 3)], m, False, [(0, 0), (1, 0), (1, 1), (0, 1)])
    o = obj(name, me, loc)
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = (Vector(target) - Vector(loc)).to_track_quat("Z", "Y")
    o.visible_camera = o.visible_diffuse = o.visible_shadow = False
    m.cycles.emission_sampling = "NONE"
    return o


def spot(name, loc, target, col, power, size=40, blend=.6, r=.15):
    l = bpy.data.lights.new(name, "SPOT")
    l.color, l.energy, l.spot_size, l.spot_blend, l.shadow_soft_size = col, power, math.radians(size), blend, r
    o = obj(name, l, loc)
    o.visible_camera = o.visible_glossy = False
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y")
    return o


def point(name, loc, col, power, r=.08, parent=None):
    l = bpy.data.lights.new(name, "POINT")
    l.color, l.energy, l.shadow_soft_size = col, power, r
    o = obj(name, l, loc, parent)
    o.visible_camera = o.visible_glossy = False
    return o


def slab(ripple=None, wet=1.0, glow=None, sat=1.0):
    m = stone_material(ripple, wet, glow, sat)
    b = .03
    z = [(-.5, 0), (-.5 - b * .3, -b * .12), (-.5 - b * .8, -b * .6), (-.5 - b, -b * 1.4), (-.5 - b, -.42), (-.5 - .05, -.46)]
    V, F = [], []
    for o, h in z:
        q = -o
        V += [(-q, -q, h), (8 + q, -q, h), (8 + q, 8 + q, h), (-q, 8 + q, h)]
    F.append((0, 1, 2, 3))
    for i in range(len(z) - 1):
        for k in range(4):
            F.append((4 * i + k, 4 * (i + 1) + k, 4 * (i + 1) + (k + 1) % 4, 4 * i + (k + 1) % 4))
    return obj("slab", mesh("slab", V, F, m, smooth=False))


def camera(loc, target, fov, fstop=None, focus=None, roll=0.0):
    """fov: vertical degrees"""
    c = bpy.data.cameras.new("cam")
    o = obj("cam", c, loc)
    aim(o, loc, target, roll)
    c.sensor_fit, c.angle = "VERTICAL", math.radians(fov)
    c.clip_start, c.clip_end = .02, 500
    if fstop:
        c.dof.use_dof = True
        c.dof.aperture_fstop = fstop
        c.dof.focus_distance = focus
    bpy.context.scene.camera = o
    return o


def aim(o, loc, target, roll=0.0):
    o.rotation_mode = "QUATERNION"
    o.location = loc
    q = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y")
    o.rotation_quaternion = q @ Matrix.Rotation(math.radians(roll), 3, "Z").to_quaternion()


def shoot(path):
    s = bpy.context.scene
    n = threads()
    if n != s.render.threads:
        s.render.threads = n
    s.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def exr(path):
    import OpenEXR
    f = OpenEXR.File(str(path))
    c = f.channels()
    k = next((c[q] for q in ("RGBA", "RGB") if q in c), None)
    a = k.pixels if k is not None else np.stack([c[q].pixels for q in "RGBA" if q in c], -1)
    return np.asarray(a, np.float32)


def tone(x, e=1.0):
    """linear light -> picture: soft shoulder that keeps the colour of bright light"""
    x = np.maximum(x * e, 0)
    l = x.max(-1, keepdims=True)
    k = np.where(l > .6, .6 + .4 * (1 - np.exp(-(l - .6) / .55)), l) / np.maximum(l, 1e-6)
    d = np.clip((l - 1.2) / 6, 0, .75)                   # very bright: towards white
    y = x * k
    y = y * (1 - d) + d * k * l
    y = np.where(y <= .0031308, y * 12.92, 1.055 * np.maximum(y, 1e-9) ** (1 / 2.4) - .055)
    return np.clip(y + .16 * (y - .42) * y * (1 - y) * 2, 0, 1)
