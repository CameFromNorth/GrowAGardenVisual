"""glass-heart: the board, the glass pieces, the heart, the splinters. Everything is generated in code (Blender/Cycles).

One chess square = 1 unit. a1 = (-3.5, -3.5), White at -y. Light is split into light groups, so that the film can let each of them
live on its own (all in linear light):  key = the room,  heart = the red heart,  hl / hlb = square from / to,  rim = far glass bar (mask of the monitor line),
edge = thin light in the joints, beamb / beamc = the two bishops' diagonals at the mate."""
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "build/edits/glass-heart"
MESH = OUT / "mesh"                                      # solids.py of edits/photo_set at 190 cells a square (less memory than its own 300); the king keeps 300
FINE = ROOT / "build/edits/photo_set/mesh"
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
SXY, SZ = 1.10, 1.30                                     # compact set, a little wider and taller
TOPZ = {k: v * SZ for k, v in dict(p=.68, n=.86, b=.915, r=.79, q=.955, k=1.03).items()}
GROUPS = ["key", "heart", "hl", "hlb", "rim", "edge", "beamb", "beamc", "mate"]
RIM = (4.12, 5.05)                                       # far glass bar, y from / to
KING = 1.10                                              # the black king is a little larger than the set
GAP = .010                                               # half of the joint between two squares
HEART_Z, HEART_S = .80, .42                              # height of the heart in the king, its size


def sq(name):
    return ord(name[0]) - 97 - 3.5, int(name[1]) - 4.5


def mesh(name, V, F, smooth=False, mats=(), midx=None, N=None):
    me = bpy.data.meshes.new(name)
    Fs = F if isinstance(F, list) else [F]
    Fs = [np.asarray(f, np.int32) for f in Fs if len(f)]
    V = np.asarray(V, np.float32)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    loops = np.concatenate([f.ravel() for f in Fs])
    size = np.concatenate([np.full(len(f), f.shape[1], np.int32) for f in Fs])
    me.loops.add(len(loops))
    me.loops.foreach_set("vertex_index", loops)
    me.polygons.add(len(size))
    me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(size)[:-1]].astype(np.int32))
    for m in mats:
        me.materials.append(m)
    if midx is not None:
        me.polygons.foreach_set("material_index", np.asarray(midx, np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.full(len(size), smooth))
    if N is not None:
        me.normals_split_custom_set_from_vertices(np.asarray(N, np.float32))
    return me


def obj(name, me, loc=(0, 0, 0), group=None, shadow=True):
    o = bpy.data.objects.new(name, me)
    o.location = loc
    bpy.context.scene.collection.objects.link(o)
    if group:
        o.lightgroup = group
    o.visible_shadow = shadow
    return o


class Nodes:
    """tiny wrapper so that materials stay short"""
    def __init__(s, name):
        s.mat = bpy.data.materials.new(name)
        s.mat.use_nodes = True
        s.t = s.mat.node_tree
        s.t.nodes.clear()

    def n(s, kind, _out=0, _set=None, **inp):
        nd = s.t.nodes.new(kind)
        for k, v in (_set or {}).items():
            setattr(nd, k, v)
        for k, v in inp.items():
            k = int(k[1:]) if k[0] == "i" and k[1:].isdigit() else k.replace("_", " ")
            s.link(v, nd.inputs[k])
        return nd.outputs[_out] if _out is not None else nd

    def link(s, v, sock):
        if isinstance(v, bpy.types.NodeSocket):
            s.t.links.new(v, sock)
        else:
            try:
                sock.default_value = v
            except (TypeError, ValueError):
                sock.default_value = (*v, 1.0)

    def m(s, op, a, b=0.0, c=0.0, clamp=False):
        nd = s.t.nodes.new("ShaderNodeMath")
        nd.operation, nd.use_clamp = op, clamp
        for i, v in enumerate((a, b, c)):
            s.link(v, nd.inputs[i])
        return nd.outputs[0]

    def mixc(s, f, a, b):
        nd = s.t.nodes.new("ShaderNodeMix")
        nd.data_type = "RGBA"
        s.link(f, nd.inputs[0])
        s.link(a, nd.inputs[6])
        s.link(b, nd.inputs[7])
        return nd.outputs[2]

    def mixs(s, f, a, b):
        nd = s.t.nodes.new("ShaderNodeMixShader")
        s.link(f, nd.inputs[0])
        s.t.links.new(a, nd.inputs[1])
        s.t.links.new(b, nd.inputs[2])
        return nd.outputs[0]

    def add(s, a, b):
        nd = s.t.nodes.new("ShaderNodeAddShader")
        s.t.links.new(a, nd.inputs[0])
        s.t.links.new(b, nd.inputs[1])
        return nd.outputs[0]

    def out(s, surf=None, vol=None):
        nd = s.t.nodes.new("ShaderNodeOutputMaterial")
        if surf:
            s.t.links.new(surf, nd.inputs[0])
        if vol:
            s.t.links.new(vol, nd.inputs[1])
        return s.mat


# ------------------------------------------------------------------------------------------------ glass
def glass(name, tint, shadow, rimc, rim, power=5.0, ior=1.5, rough=0.0, body=(0, 0, 0), bodyf=0.0, absorb=None, dens=0.0, frost=0.0, line=0.0):
    """solid polished glass; shadow rays pass (coloured), so the heart lights the squares round the king without noise.
    rim: extra light that the edges catch; body: a little milk in the glass; line: a cold edge that does not depend on where the lights stand"""
    m = Nodes(name)
    g = m.n("ShaderNodeBsdfGlass", Color=tint, Roughness=rough, IOR=ior)
    lw = m.n("ShaderNodeLayerWeight", 1, Blend=.5)                                     # facing: 0 in the middle, 1 at the edge
    s = g
    if bodyf or frost:
        d = m.add(m.n("ShaderNodeBsdfTranslucent", Color=body), m.n("ShaderNodeBsdfDiffuse", Color=body))
        f = m.m("ADD", bodyf, m.m("MULTIPLY", frost, m.m("POWER", lw, 2.2)), clamp=True)
        s = m.mixs(f, g, d)
    if rim:
        e = m.n("ShaderNodeBsdfDiffuse", Color=rimc)
        s = m.mixs(m.m("MULTIPLY", rim, m.m("POWER", lw, power), clamp=True), s, m.add(e, m.n("ShaderNodeBsdfTranslucent", Color=rimc)))
    if line:
        s = m.add(s, m.n("ShaderNodeEmission", Color=(.62, .84, 1.0), Strength=m.m("MULTIPLY", line, m.m("POWER", lw, 4.5))))
    lp = m.n("ShaderNodeLightPath", None)
    s = m.mixs(lp.outputs["Is Shadow Ray"], s, m.n("ShaderNodeBsdfTransparent", Color=shadow))
    vol = m.n("ShaderNodeVolumeAbsorption", Color=absorb, Density=dens) if absorb else None
    return m.out(s, vol)


def vessel():
    """the black king is blown, hollow smoked glass: nothing bends the picture of the heart inside"""
    m = Nodes("vessel")
    lw = m.n("ShaderNodeLayerWeight", 1, Blend=.5)
    wall = m.mixc(m.m("POWER", lw, 1.6), (.62, .60, .64), (.10, .11, .14))
    s = m.mixs(m.m("MULTIPLY_ADD", m.n("ShaderNodeFresnel", IOR=1.45), .85, .012, clamp=True), m.n("ShaderNodeBsdfTransparent", Color=wall), m.n("ShaderNodeBsdfGlossy", Color=(.95, .97, 1), Roughness=.03))
    rim = m.n("ShaderNodeBsdfDiffuse", Color=(.70, .88, 1.0))
    s = m.mixs(m.m("MULTIPLY", .22, m.m("POWER", lw, 4.5), clamp=True), s, rim)
    s = m.add(s, m.n("ShaderNodeEmission", Color=(.62, .84, 1.0), Strength=m.m("MULTIPLY", .30, m.m("POWER", lw, 4.5))))
    lp = m.n("ShaderNodeLightPath", None)
    return m.out(m.mixs(lp.outputs["Is Shadow Ray"], s, m.n("ShaderNodeBsdfTransparent", Color=(.78, .74, .74))))


def mats():
    M = {}
    M["w"] = glass("ice", (.97, .99, 1.0), (.72, .80, .86), (.80, .92, 1.0), .85, body=(.70, .84, .95), bodyf=.055, frost=.17)
    M["b"] = glass("smoke", (.42, .46, .52), (.16, .18, .22), (.74, .90, 1.0), .95, power=4.8, body=(.020, .028, .042), bodyf=.35, line=.42)
    M["k"] = vessel()
    M["shard"] = glass("shard", (.93, .975, 1.0), (.75, .84, .90), (.80, .92, 1.0), .28, body=(.70, .84, .95), bodyf=.020)
    M["bshard"] = glass("bshard", (.42, .46, .52), (.16, .18, .22), (.55, .72, .95), .5)
    m = Nodes("crack")
    M["crack"] = m.out(m.add(m.n("ShaderNodeBsdfDiffuse", Color=(.30, .36, .42)), m.n("ShaderNodeBsdfGlossy", Color=(.55, .62, .70), Roughness=.18)))
    M["air"] = glass("bubble", (1, 1, 1), (1, 1, 1), (1, 1, 1), 0, ior=1 / 1.5)
    # board
    m = Nodes("mirror")
    tc = m.n("ShaderNodeNewGeometry", None).outputs["Position"]
    wear = m.n("ShaderNodeTexNoise", 0, Vector=tc, Scale=2.1, Detail=6.0, Roughness=.62)
    M["dark"] = m.out(m.n("ShaderNodeBsdfPrincipled", Base_Color=(.0125, .0190, .0320), Roughness=m.m("MULTIPLY_ADD", wear, .10, -.015, clamp=True), IOR=1.62))
    m = Nodes("frosted")
    tc = m.n("ShaderNodeNewGeometry", None).outputs["Position"]
    fine = m.n("ShaderNodeTexNoise", 0, Vector=tc, Scale=95.0, Detail=3.0)
    big = m.n("ShaderNodeTexNoise", 0, Vector=tc, Scale=1.7, Detail=5.0, Roughness=.6)
    bump = m.n("ShaderNodeBump", 0, Strength=.10, Distance=.02, Height=fine)
    col = m.mixc(m.m("MULTIPLY_ADD", big, 1.5, -.25, clamp=True), (.013, .040, .098), (.034, .092, .200))
    M["light"] = m.out(m.n("ShaderNodeBsdfPrincipled", Base_Color=col, Roughness=.42, IOR=1.45, Normal=bump, Coat_Weight=.35, Coat_Roughness=.10))
    m = Nodes("rimglass")
    M["rim"] = m.out(m.n("ShaderNodeBsdfPrincipled", Base_Color=(.004, .008, .016), Roughness=.06, IOR=1.55))
    m = Nodes("floor")
    M["floor"] = m.out(m.n("ShaderNodeBsdfDiffuse", Color=(.0001, .0003, .0010)))
    for g, c in dict(edge=(.45, .75, 1.0)).items():
        m = Nodes("em_" + g)
        M["em_" + g] = m.out(m.n("ShaderNodeEmission", Color=c, Strength=1.0))
    # heart: wet muscle lit from inside: glow in the middle, dark at the edge, the vessels stand dark in front of the light
    m = Nodes("heart")
    lw = m.n("ShaderNodeLayerWeight", 1, Blend=.42)
    inner = m.m("POWER", m.m("SUBTRACT", 1.0, lw), 1.7)
    ob = m.n("ShaderNodeTexCoord", None).outputs["Object"]
    cloud = m.n("ShaderNodeTexNoise", 0, Vector=ob, Scale=5.5, Detail=4.0, Roughness=.6)
    fibre = m.n("ShaderNodeTexNoise", 0, Vector=m.n("ShaderNodeMapping", 0, Vector=ob, Scale=(26, 26, 7), Rotation=(.3, .5, 0)), Scale=1.0, Detail=2.0)
    ves = m.n("ShaderNodeAttribute", None, _set=dict(attribute_name="vessel")).outputs["Fac"]
    glow = m.m("MULTIPLY", inner, m.m("MULTIPLY_ADD", cloud, 2.6, -.55, clamp=True))
    glow = m.m("MULTIPLY", glow, m.m("MULTIPLY_ADD", fibre, .9, .55))
    glow = m.m("MULTIPLY", m.m("MULTIPLY_ADD", glow, 3.3, .10), m.m("MULTIPLY_ADD", ves, -.76, 1.0))
    M["heart"] = m.out(m.n("ShaderNodeBsdfPrincipled", Base_Color=m.mixc(ves, (.30, .010, .012), (.12, .004, .010)), Roughness=.22, IOR=1.5, Coat_Weight=.6,
                           Emission_Color=m.mixc(inner, (1, .005, .009), (1, .058, .032)), Emission_Strength=glow))
    return M


# ------------------------------------------------------------------------------------------------ meshes
_cache = {}


def read_ply(kind):
    if kind not in _cache:
        raw = ((FINE if kind == "king" else MESH) / f"{kind}_c.ply").read_bytes()
        h, d = raw.split(b"end_header\n", 1)
        nv, nf = (int(h.split(k)[1].split()[0]) for k in (b"element vertex", b"element face"))
        A = np.frombuffer(d, "<f4", nv * 6).reshape(-1, 6)
        F = np.frombuffer(d[nv * 24:], np.dtype([("n", "u1"), ("i", "<i4", 3)]), nf)["i"].copy()
        V, N = A[:, :3] * [SXY, SXY, SZ], A[:, 3:] / [SXY, SXY, SZ]
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        _cache[kind] = V.astype(np.float32), N.astype(np.float32), F
    return _cache[kind]


def vessels(seed=4):
    """the coronary vessels as polylines in the plane of the picture (x, z) with a width: two trunks, branches, fine twigs"""
    r = np.random.default_rng(seed)
    out = []

    def grow(x, z, a, length, w, depth):
        n = max(4, int(length / .035))
        pts = [(x, z, w)]
        for i in range(n):
            a += r.normal(0, .16)
            x, z = x + math.cos(a) * length / n, z + math.sin(a) * length / n
            pts.append((x, z, w * (1 - .62 * (i + 1) / n)))
            if depth < 3 and r.random() < (.20, .17, .10)[depth]:
                grow(x, z, a + r.choice([-1, 1]) * r.uniform(.45, .95), length * r.uniform(.30, .55), w * (1 - .5 * i / n) * .62, depth + 1)
        out.append(np.array(pts))
    grow(.12, .58, -1.66, 1.50, .036, 0)                                                # down the furrow
    grow(-.12, .50, -2.40, 1.00, .030, 0)                                               # round the right side
    grow(.40, .52, -1.02, 1.15, .030, 0)                                                # over the left chamber
    grow(.62, .30, -1.45, .80, .020, 1)
    return out


def heart_mesh(n=100):
    """a small sculpted heart, more muscle than sign: two unequal chambers, a shallow saddle, a furrow, a point that bends to one side,
    aorta and two more stumps, raised vessels. About 1 high, centre at 0. Returns points, triangles, 'vessel' (0..1 per point)"""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes
    g = np.linspace(-1.65, 1.65, n * 2, dtype=np.float32)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    xb = (x - .15 * np.clip(.25 - z, 0, 2) ** 1.5 + .03) * np.where(x > 0, .95, 1.10) * (1 + .22 * np.clip(-z, 0, 1.2))      # the point bends, the left chamber is the larger one
    zb = z + .16 * x
    yb = 1.40 * y * np.where(y < 0, .94, 1.1)
    f = (xb ** 2 + yb ** 2 + zb ** 2 - 1) ** 3 - .95 * xb ** 2 * zb ** 3 - .10 * yb ** 2 * zb ** 3
    f = np.sign(f) * np.abs(f) ** (1 / 3) * .55
    groove = np.abs(x - .14 + .20 * z + .08 * np.sin(4 * z))                             # the furrow between the chambers, on the front
    f = f + .075 * np.exp(-(groove / .085) ** 2) * (y < .1) * np.clip(.95 - z, 0, 1)
    f = f + .020 * np.sin(5.1 * x + 1.7 * z) * np.sin(3.7 * z + 2.1 * y + 1) + .012 * np.sin(11 * x - 4 * z + 2) * np.sin(9 * z + 3 * y)      # muscle is never smooth

    def tube(p, r0):
        d = np.full(x.shape, 9.0, np.float32)
        for (ax, ay, az), (bx, by, bz) in zip(p[:-1], p[1:]):
            e = np.array([bx - ax, by - ay, bz - az], np.float32)
            t = np.clip(((x - ax) * e[0] + (y - ay) * e[1] + (z - az) * e[2]) / (e @ e), 0, 1)
            d = np.minimum(d, np.sqrt((x - ax - t * e[0]) ** 2 + (y - ay - t * e[1]) ** 2 + (z - az - t * e[2]) ** 2))
        return np.maximum(d - r0, r0 * .58 - d)                                           # open tube
    k = .15
    for q in (tube([(.02, .04, .50), (.04, .05, .98), (.20, .06, 1.27), (.46, .08, 1.30), (.60, .10, 1.12)], .200), tube([(.16, -.16, .55), (-.06, -.20, .98), (-.36, -.16, 1.20)], .165),
              tube([(-.60, .08, .45), (-.64, .08, 1.12)], .130)):
        h = np.clip(.5 + .5 * (q - f) / k, 0, 1)
        f = q * (1 - h) + f * h - k * h * (1 - h)
    f = gaussian_filter(f, .8)
    V, F, _, _ = marching_cubes(f, 0, spacing=(float(g[1] - g[0]),) * 3)
    V = V + g[0]
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if (fn * V[F[:, 0]]).sum() < 0:
        F, fn = F[:, ::-1], -fn
    N = np.zeros_like(V)
    for i in range(3):
        np.add.at(N, F[:, i], fn)
    N /= np.maximum(1e-9, np.linalg.norm(N, axis=1, keepdims=True))
    P = np.vstack([np.c_[np.interp(np.linspace(0, len(p) - 1, len(p) * 5), range(len(p)), p[:, 0]), np.interp(np.linspace(0, len(p) - 1, len(p) * 5), range(len(p)), p[:, 1]),
                         np.interp(np.linspace(0, len(p) - 1, len(p) * 5), range(len(p)), p[:, 2])] for p in vessels()])
    d, i = cKDTree(P[:, :2]).query(V[:, [0, 2]])
    w = np.maximum(P[i, 2], .010)
    ves = np.exp(-(d / w) ** 2) * (V[:, 2] < .72) * np.clip(np.abs(N[:, 1]) * 3, 0, 1)
    V = V + N * (ves * np.minimum(w * .75, .024))[:, None]
    s = 1 / (V[:, 2].max() - V[:, 2].min())
    V[:, 2] -= (V[:, 2].max() + V[:, 2].min()) / 2
    return V * s * [.93, .95, 1], F, ves


def slab(sx, sy, h, bev):
    """box with a small two-step bevel round the top; top at z = 0"""
    P, F = [], []
    prof = [(0, -h), (0, -bev), (.3 * bev, -.3 * bev), (bev, 0)]
    for i, z in prof:
        P += [(-sx + i, -sy + i, z), (sx - i, -sy + i, z), (sx - i, sy - i, z), (-sx + i, sy - i, z)]
    for k in range(len(prof) - 1):
        for j in range(4):
            F.append((4 * k + j, 4 * k + (j + 1) % 4, 4 * k + 4 + (j + 1) % 4, 4 * k + 4 + j))
    F.append(tuple(range(4 * len(prof) - 4, 4 * len(prof))))
    return np.array(P, float), np.array(F)


def crack_mesh(V, front, p=1.0, seed=11, z0=.86):
    """a jagged crack on the wall of the king: V = skin of the king; front = angle of the camera side; p = how far it has run (0..1)"""
    r = np.random.default_rng(seed)
    zz = np.linspace(.02, V[:, 2].max() - .30, 220)
    R = np.array([np.hypot(*V[np.abs(V[:, 2] - z) < .010][:, :2].T).max() for z in zz])
    rad = lambda z: np.interp(z, zz, R)
    P, F, o = [], [], 0

    def run(a, z, da, dz, length, w0, t0, depth=0):
        nonlocal o
        pts, s = [(a, z)], 0
        n = max(3, int(length / .035))
        for i in range(n):
            a += da / n + r.normal(0, .038) / max(.10, rad(z)) * .30
            z += dz / n + r.normal(0, .010)
            z = min(max(z, .03), zz[-1])
            pts.append((a, z))
            if depth < 2 and r.random() < (.26 if depth == 0 else .12):
                sg = r.choice([-1, 1])
                run(a, z, sg * r.uniform(.25, .75), np.sign(dz) * r.uniform(-.02, .13), r.uniform(.08, .22), w0 * .6, t0 + (i + 1) / n * length, depth + 1)
        for i in range(n):
            t = t0 + i / n * length
            if t > p * 1.02:
                break
            k = w0 * (1 - .75 * i / n) * r.uniform(.6, 1.35)
            (a0, z0_), (a1, z1) = pts[i], pts[i + 1]
            q0, q1 = (np.array([math.cos(b) * (rad(c) + .003), math.sin(b) * (rad(c) + .003), c]) for b, c in (pts[i], pts[i + 1]))
            m = (q0 + q1) / 2
            nrm = np.array([m[0], m[1], 0]) / max(1e-6, math.hypot(m[0], m[1]))
            side = np.cross(q1 - q0, nrm)
            side /= max(1e-9, np.linalg.norm(side))
            P.extend([q0 - side * k, q0 + side * k, q1 + side * k * .9, q1 - side * k * .9, m + nrm * k * .8, m - nrm * .03])
            F.extend([(o, o + 1, o + 4), (o + 1, o + 2, o + 4), (o + 2, o + 3, o + 4), (o + 3, o, o + 4), (o, o + 1, o + 5), (o + 1, o + 2, o + 5), (o + 2, o + 3, o + 5), (o + 3, o, o + 5)])
            o += 6
    run(front, z0, .10, .42, .50, .0044, 0)
    run(front, z0, -.30, -.80, .98, .0046, 0)
    run(front + .04, z0 + .05, .95, .16, .55, .0030, .12, 1)
    run(front - .03, z0 - .02, -.85, .22, .50, .0030, .10, 1)
    return np.array(P), np.array(F)


class World:
    def __init__(s, pos, hl=(), beams=False, bubbles=True, crack=None, tilt=38, turn=None, back=(0, 11.5, 4.6), power=None, groups=()):
        """pos: square name -> piece letter"""
        bpy.ops.wm.read_factory_settings(use_empty=True)
        s.sc = bpy.context.scene
        s.M = mats()
        s.me, s.ob = {}, {}
        s.board(hl, beams)
        s.lights(back, power)
        s.turn, s.groups = turn or {}, set(groups)
        s.bubbles, s.tilt = bubbles, tilt                                              # tilt: the heart leans towards the camera
        for q, p in pos.items():
            s.piece(q, p)
        if crack:
            s.set_crack(*crack)

    def set_crack(s, front, p, q="e7"):
        """front in degrees; p = 0 ... 1"""
        o = s.ob.pop("_crack", None)
        if o:
            bpy.data.objects.remove(o)
        if p > 0:
            V, F = crack_mesh(read_ply("king")[0] * KING, math.radians(front), p)
            s.ob["_crack"] = obj("crack", mesh("crack", V, F, False, [s.M["crack"]]), (*sq(q), .002), shadow=False)

    # -------------------------------------------------------------------------------------------- board
    def board(s, hl, beams):
        for c in ("dark", "light"):
            V, F = slab(.5 - GAP, .5 - GAP, .16, .018)
            Vs, Fs = [], []
            for f in range(8):
                for r in range(8):
                    if ((f + r) % 2 == 0) == (c == "dark"):
                        Fs.append(F + len(Vs) * len(V))
                        Vs.append(V + [f - 3.5, r - 3.5, 0])
            obj("squares_" + c, mesh("squares_" + c, np.vstack(Vs), np.vstack(Fs), mats=[s.M[c]]))
        # thin light in the joints
        V = np.array([(-4, -4, -.030), (4, -4, -.030), (4, 4, -.030), (-4, 4, -.030)], float)
        obj("edge", mesh("edge", V, np.array([[0, 1, 2, 3]]), mats=[s.M["em_edge"]]), group="edge")
        # frame of dark polished glass, far bar carries the monitor line
        for n, (x0, x1, y0, y1) in dict(far=(-4.32, 4.32, 4.02, RIM[1] + .06), near=(-4.32, 4.32, -4.32, -4.02), left=(-4.32, -4.02, -4.02, 4.02), right=(4.02, 4.32, -4.02, 4.02)).items():
            V, F = slab((x1 - x0) / 2 - .004, (y1 - y0) / 2 - .004, .20, .030)
            obj("frame_" + n, mesh("frame_" + n, V, F, mats=[s.M["rim"]]), loc=((x0 + x1) / 2, (y0 + y1) / 2, 0))
        y0, y1 = RIM
        V = np.array([(-4.1, y0, .0015), (4.1, y0, .0015), (4.1, y1, .0015), (-4.1, y1, .0015)])
        s.sheet("rim", V, "rim", shadow=False)
        for i, q in enumerate(hl):
            s.lit(q, "hlb" if i % 2 else "hl")
        if beams:
            for q in ("f6", "d8"):
                s.lit(q, "beamb")
            for q in ("e6", "f7"):
                s.lit(q, "beamc")
            s.lit("e7", "mate")
            s.lit("g5", "hl")
            for q in ("c4", "d5"):
                s.lit(q, "hlb")
        V, F = slab(40, 40, .1, .01)
        obj("floor", mesh("floor", V, F, mats=[s.M["floor"]]), loc=(0, 0, -.9))

    def sheet(s, name, V, group, shadow=False):
        """emission in a light group on top of a surface that itself stays unchanged: additive sheet (emission + transparent)"""
        k = "sheet_" + group
        if k not in s.M:
            m = Nodes(k)
            c = dict(hl=(.36, .70, 1.0), hlb=(.36, .70, 1.0), rim=(1, 1, 1), beamb=(.40, .78, 1.0), beamc=(.40, .78, 1.0), mate=(1, .02, .02))[group]
            uv = m.n("ShaderNodeTexCoord", None).outputs["Generated"]
            sep = m.n("ShaderNodeSeparateXYZ", None, Vector=uv)
            if group == "rim":
                st = 1.0
            else:                                                                       # soft inner glow: brighter towards the edges of the square
                a = [m.m("SUBTRACT", 1.0, m.m("POWER", m.m("ABSOLUTE", m.m("MULTIPLY_ADD", sep.outputs[i], 2.0, -1.0)), 4.0)) for i in (0, 1)]
                st = m.m("MULTIPLY_ADD", m.m("SUBTRACT", 1.0, m.m("MULTIPLY", *a)), .78, .22)
            s.M[k] = m.out(m.add(m.n("ShaderNodeEmission", Color=c, Strength=st), m.n("ShaderNodeBsdfTransparent", Color=(1, 1, 1))))
        o = obj(name, mesh(name, V, np.array([[0, 1, 2, 3]]), mats=[s.M[k]]), group=group, shadow=shadow)
        return o

    def lit(s, q, group):
        x, y = sq(q)
        r = .5 - GAP - .018
        s.sheet(f"{group}_{q}", np.array([(x - r, y - r, .001), (x + r, y - r, .001), (x + r, y + r, .001), (x - r, y + r, .001)]), group)

    # -------------------------------------------------------------------------------------------- light
    def area(s, name, loc, to, size, power, col, group="key", cam=False, spread=180):
        L = bpy.data.lights.new(name, "AREA")
        L.shape, (L.size, L.size_y) = "RECTANGLE", size
        L.energy, L.color, L.spread = power, col, math.radians(spread)
        o = bpy.data.objects.new(name, L)
        o.location = loc
        o.rotation_euler = (Vector(to) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        o.visible_camera = cam
        o.lightgroup = group
        s.sc.collection.objects.link(o)
        return o

    def lights(s, back=(0, 11.5, 4.6), power=None):
        w = bpy.data.worlds.new("w")
        s.sc.world = w
        w.use_nodes = True
        t = w.node_tree
        t.nodes.clear()
        tc = t.nodes.new("ShaderNodeTexCoord")
        sp = t.nodes.new("ShaderNodeSeparateXYZ")
        t.links.new(tc.outputs["Generated"], sp.inputs[0])
        rp = t.nodes.new("ShaderNodeValToRGB")
        e = rp.color_ramp.elements
        e[0].position, e[0].color = .0, (.0004, .0008, .002, 1)
        e[1].position, e[1].color = .60, (.006, .015, .034, 1)
        q = e.new(.90)
        q.color = (.022, .052, .105, 1)
        t.links.new(sp.outputs[2], rp.inputs[0])
        bg = t.nodes.new("ShaderNodeBackground")
        t.links.new(rp.outputs[0], bg.inputs[0])
        bg.inputs[1].default_value = 1.0
        o = t.nodes.new("ShaderNodeOutputWorld")
        t.links.new(bg.outputs[0], o.inputs[0])
        w.lightgroup = "key"
        ice, cold = (.78, .90, 1.0), (.42, .66, 1.0)
        k = dict(back=1, left=1, right=1, top=1, front=1) | (power or {})
        s.area("back", back, (0, 0, .3), (15, 2.0), 2900 * k["back"], ice)             # long strip behind: the bright edges
        s.area("left", (-8.0, .5, 4.2), (0, 0, .3), (2.0, 10), 1100 * k["left"], cold)
        s.area("right", (8.0, 1.5, 3.4), (0, 0, .3), (1.4, 9), 800 * k["right"], ice)
        s.area("top", (0, -2.0, 9), (0, 0, 0), (4, 4), 170 * k["top"], cold).visible_glossy = False
        s.area("front", (-2, -9.5, 3.0), (0, 0, .5), (6, .8), 160 * k["front"], cold)

    # -------------------------------------------------------------------------------------------- pieces
    def piece(s, q, p):
        k, white = p.lower(), p.isupper()
        name = KIND[k]
        mat = s.M["w"] if white else s.M["k"] if k == "k" else s.M["b"]
        key = (name, mat.name)
        if key not in s.me:
            V, N, F = read_ply(name)
            s.me[key] = mesh(name + mat.name, V, F, True, [mat], N=N)
        x, y = sq(q)
        o = obj(f"{q}_{p}", s.me[key], (x, y, .002), group="key")
        o.rotation_euler = (0, 0, math.radians({"n": -28 if white else 24}.get(k, 0) + s.turn.get(q, 0)))
        if k == "k" and not white:
            o.scale = (KING,) * 3
        s.ob[q] = [o]
        if white and s.bubbles:
            s.ob[q].append(s.bub(name, o))
        if p == "k":
            s.ob[q] += s.heart(o)
        return o

    def bub(s, name, o):
        key = name + "_bub"
        if key not in s.me:
            V, N, F = read_ply(name)
            r = np.random.default_rng(len(name) * 7 + ord(name[0]))
            i = r.choice(len(V), 400, replace=False)
            dep = r.uniform(.05, .13, 400)
            P = V[i] - N[i] * dep[:, None]
            ok = (P[:, 2] > .05) & (P[:, 2] < V[:, 2].max() * .93)
            P = P[ok][:46]
            R = .0035 + .010 * r.random(len(P)) ** 3
            ico = _ico()
            Vs = np.vstack([p + ico[0] * q for p, q in zip(P, R)])
            Fs = np.vstack([ico[1] + j * len(ico[0]) for j in range(len(P))])
            s.me[key] = mesh(key, Vs, Fs, True, [s.M["air"]])
        b = obj(o.name + "_bub", s.me[key], (0, 0, 0), shadow=False)
        b.parent = o
        return b

    def heart(s, o):
        if "heart" not in s.me:
            V, F, ves = heart_mesh()
            me = s.me["heart"] = mesh("heart", V, F, True, [s.M["heart"]])
            me.attributes.new("vessel", "FLOAT", "POINT").data.foreach_set("value", np.asarray(ves, np.float32))
        h = obj("heart", s.me["heart"], (0, -.03, HEART_Z), group="heart", shadow=False)
        h.scale = (HEART_S,) * 3
        h.rotation_euler = (math.radians(-s.tilt), 0, 0)
        h.parent = o
        L = bpy.data.lights.new("heartlight", "POINT")
        L.energy, L.color, L.shadow_soft_size = 700, (1, .030, .022), .07
        l = bpy.data.objects.new("heartlight", L)
        l.location, l.parent, l.lightgroup = (0, -.03, HEART_Z), o, "heart"
        l.visible_camera = l.visible_transmission = l.visible_glossy = False
        s.sc.collection.objects.link(l)
        s.hearts = [h, l]
        return [h, l]

    # -------------------------------------------------------------------------------------------- camera and render
    def camera(s, loc, to, lens=60, fstop=None, focus=None, shift=(0, 0), roll=0):
        c = bpy.data.cameras.new("c")
        c.sensor_fit, c.sensor_width, c.lens = "HORIZONTAL", 36, lens
        c.shift_x, c.shift_y = shift
        o = bpy.data.objects.new("c", c)
        o.location = loc
        o.rotation_euler = (Matrix((Vector(to) - Vector(loc)).to_track_quat("-Z", "Y").to_matrix()) @ Matrix.Rotation(roll, 3, "Z")).to_euler()
        if fstop:
            c.dof.use_dof, c.dof.aperture_fstop, c.dof.focus_distance = True, fstop, focus
        s.sc.collection.objects.link(o)
        s.sc.camera = o
        return o

    def setup(s, w, h, spp, threads=1, bounces=12):
        r = s.sc.render
        r.engine = "CYCLES"
        r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
        r.threads_mode, r.threads = "FIXED", threads
        r.use_persistent_data = True
        c = s.sc.cycles
        c.device, c.samples, c.use_adaptive_sampling, c.adaptive_threshold, c.adaptive_min_samples = "CPU", spp, True, .03, max(4, spp // 4)
        c.use_denoising = False
        c.max_bounces, c.transmission_bounces, c.glossy_bounces, c.diffuse_bounces, c.transparent_max_bounces, c.volume_bounces = bounces, bounces, 5, 2, 16, 0
        c.caustics_reflective = c.caustics_refractive = False
        c.sample_clamp_indirect, c.sample_clamp_direct, c.blur_glossy = 4.0, 0, .3
        c.use_light_tree = True
        vl = s.sc.view_layers[0]
        used = {o.lightgroup for o in s.sc.objects if o.lightgroup} | {"key"} | s.groups
        for g in GROUPS:                                                                # only what this shot has: every group costs memory
            if g in used:
                vl.lightgroups.add(name=g)
        vl.use_pass_normal = vl.use_pass_z = True
        vl.cycles.denoising_store_passes = True
        s.sc.view_settings.view_transform = "Raw"
        im = r.image_settings
        im.media_type = "MULTI_LAYER_IMAGE"
        im.file_format, im.color_depth, im.exr_codec = "OPEN_EXR_MULTILAYER", "16", "ZIP"

    def render(s, path, crop=None):
        r = s.sc.render
        if crop:
            r.use_border = r.use_crop_to_border = True
            X, Y, e = r.resolution_x, r.resolution_y, .02                              # e: Blender cuts off, it does not round
            r.border_min_x, r.border_max_x = (crop[0] + e) / X, (crop[2] + e) / X
            r.border_min_y, r.border_max_y = (Y - crop[3] + e) / Y, (Y - crop[1] + e) / Y
        else:
            r.use_border = False
        r.filepath = str(path)
        bpy.ops.render.render(write_still=True)


def _ico():
    if "ico" not in _cache:
        import bmesh
        b = bmesh.new()
        bmesh.ops.create_icosphere(b, subdivisions=2, radius=1)
        b.verts.ensure_lookup_table()
        _cache["ico"] = np.array([v.co[:] for v in b.verts]), np.array([[v.index for v in f.verts] for f in b.faces])
        b.free()
    return _cache["ico"]
