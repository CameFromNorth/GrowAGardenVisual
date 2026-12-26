"""one-nil: the stadium, the grass board, the statues, the goal and the ball, all generated in code (Blender/Cycles).

One chess square = 1 unit.  a1 = (-3.5, -3.5), White at -y, the goal stands behind the 8th rank at y = 4.
"""
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "build/edits/one-nil"
MESH = ROOT / "build/edits/one-nil/mesh"                 # made by meshes.py
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
SXY, SZ = 1.20, 1.36                                     # statues: the compact set, a little wider and taller
HX, HY, RC = 5.5, 6.0, 2.2                               # pitch edge (advertising boards), corner radius
GOAL_W, GOAL_H, GOAL_D = 3.7, 1.62, 1.12                 # goal: width, height, depth
BALL_R = .175
BLUE = (.02, .16, 1.0)


def sq(name):
    return ord(name[0]) - 97 - 3.5, int(name[1]) - 4.5


# ------------------------------------------------------------------------------------------------ helpers
def mesh(name, V, F, smooth=False, mat=None, attrs=None):
    """V (n,3); F (m,3) or (m,4) or list of both kinds [tri, quad]"""
    me = bpy.data.meshes.new(name)
    Fs = F if isinstance(F, list) else [F]
    Fs = [f for f in Fs if len(f)]
    V = np.asarray(V, np.float32)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    loops = np.concatenate([np.asarray(f, np.int32).ravel() for f in Fs])
    size = np.concatenate([np.full(len(f), np.asarray(f).shape[1], np.int32) for f in Fs])
    me.loops.add(len(loops))
    me.loops.foreach_set("vertex_index", loops)
    me.polygons.add(len(size))
    me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(size)[:-1]].astype(np.int32))
    for k, a in (attrs or {}).items():
        a = np.asarray(a, np.float32)
        if a.ndim == 1:
            at = me.attributes.new(k, "FLOAT", "POINT")
            at.data.foreach_set("value", a)
        else:
            at = me.attributes.new(k, "FLOAT_COLOR", "POINT")
            at.data.foreach_set("color", np.c_[a, np.ones(len(a), np.float32)].ravel())
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.full(len(size), smooth))
    if mat:
        me.materials.append(mat)
    return me


def obj(name, me, loc=(0, 0, 0), parent=None, coll=None):
    o = bpy.data.objects.new(name, me)
    o.location = loc
    (coll or bpy.context.scene.collection).objects.link(o)
    if parent:
        o.parent = parent
    return o


class Nodes:
    """tiny wrapper so that materials stay short"""
    def __init__(s, name, tree=None):
        if tree is None:
            s.mat = bpy.data.materials.new(name)
            s.mat.use_nodes = True
            tree = s.mat.node_tree
        s.t = tree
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
        elif isinstance(v, bpy.types.Node):
            s.t.links.new(v.outputs[0], sock)
        else:
            if hasattr(sock, "default_value"):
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

    def mix(s, f, a, b, blend="MIX"):
        nd = s.t.nodes.new("ShaderNodeMix")
        nd.data_type, nd.blend_type = "RGBA", blend
        s.link(f, nd.inputs[0])
        s.link(a, nd.inputs[6])
        s.link(b, nd.inputs[7])
        return nd.outputs[2]

    def ramp(s, f, stops):
        nd = s.t.nodes.new("ShaderNodeValToRGB")
        e = nd.color_ramp.elements
        while len(e) < len(stops):
            e.new(.5)
        for q, (p, c) in zip(e, stops):
            q.position, q.color = p, (*c, 1) if not np.isscalar(c) else (c, c, c, 1)
        s.link(f, nd.inputs[0])
        return nd.outputs[0]

    def smooth(s, x, a, b):
        nd = s.t.nodes.new("ShaderNodeMapRange")
        nd.interpolation_type = "SMOOTHSTEP"
        s.link(x, nd.inputs[0])
        nd.inputs[1].default_value, nd.inputs[2].default_value = a, b
        return nd.outputs[0]

    def value(s, name, v):
        nd = s.t.nodes.new("ShaderNodeValue")
        nd.name = nd.label = name
        nd.outputs[0].default_value = v
        return nd.outputs[0]

    def out(s, surf, disp=None):
        nd = s.t.nodes.new("ShaderNodeOutputMaterial")
        s.t.links.new(surf, nd.inputs[0])
        if disp:
            s.t.links.new(disp, nd.inputs[2])
        return s.mat


def set_value(mat, name, v):
    bpy.data.materials[mat].node_tree.nodes[name].outputs[0].default_value = v


# ------------------------------------------------------------------------------------------------ grass
def pitch_colour(N, pos):
    """world position -> albedo: mown checkerboard, chalk, small natural variation"""
    xyz = N.n("ShaderNodeSeparateXYZ", None, i0=pos)
    x, y = xyz.outputs[0], xyz.outputs[1]
    wob = N.n("ShaderNodeTexNoise", 0, Vector=pos, Scale=38.0, Detail=2.0)
    wb = N.m("MULTIPLY", N.m("SUBTRACT", wob, .5), .035)
    xw, yw = N.m("ADD", x, wb), N.m("SUBTRACT", y, wb)
    ch = N.m("FLOORED_MODULO", N.m("ADD", N.m("FLOOR", xw), N.m("FLOOR", yw)), 2.0)          # a1 is dark: floor(-3.5)*2 = even
    light = ch
    mx = N.m("MAXIMUM", N.m("ABSOLUTE", xw), N.m("ABSOLUTE", yw))
    inside = N.m("LESS_THAN", mx, 4.0)
    stripe = N.m("FLOORED_MODULO", N.m("FLOOR", N.m("DIVIDE", N.m("ADD", yw, 40.0), 1.0)), 2.0)
    big = N.n("ShaderNodeTexNoise", 0, Vector=pos, Scale=1.3, Detail=5.0, Roughness=.62)
    col = N.mix(light, (.024, .080, .017, 1), (.100, .205, .042, 1))
    fine = N.m("FLOORED_MODULO", N.m("FLOOR", N.m("MULTIPLY", N.m("ADD", xw, 40.0), 4.0)), 2.0)          # two passes of the mower in every square
    outc = N.mix(stripe, (.030, .080, .018, 1), (.040, .102, .022, 1))
    col = N.mix(inside, outc, col)
    col = N.mix(N.m("MULTIPLY", N.smooth(big, .35, .75), .55), col, (.120, .150, .030, 1), "MIX") if False else col
    v = N.m("MULTIPLY", N.m("ADD", .70, N.m("MULTIPLY", big, .60)), N.m("ADD", .91, N.m("MULTIPLY", fine, .17)))
    col = N.mix(1.0, col, N.n("ShaderNodeCombineColor", 0, i0=v, i1=v, i2=v), "MULTIPLY")
    # chalk: a line just outside the 8 x 8 field
    dl = N.m("ABSOLUTE", N.m("SUBTRACT", mx, 4.045))
    chalk = N.m("SUBTRACT", 1.0, N.smooth(dl, .034, .048))
    # the goal area line of the football pitch in front of the goal posts is the 8th rank edge itself, so no more lines
    return col, chalk


def mat_blade():
    N = Nodes("blade")
    pos = N.n("ShaderNodeNewGeometry", None)
    col, chalk = pitch_colour(N, pos.outputs["Position"])
    rnd = pos.outputs["Random Per Island"]
    h = N.n("ShaderNodeAttribute", 2, _set=dict(attribute_name="h"))
    var = N.ramp(rnd, [(0, (.55, .62, .45)), (.45, (.95, 1.0, .9)), (.85, (1.25, 1.2, 1.0)), (.97, (1.5, 1.25, .8)), (1, (2.0, 1.5, .8))])
    col = N.mix(1.0, col, var, "MULTIPLY")
    dk = N.m("ADD", .28, N.m("MULTIPLY", h, .95))
    col = N.mix(1.0, col, N.n("ShaderNodeCombineColor", 0, i0=dk, i1=dk, i2=dk), "MULTIPLY")
    paint = N.m("MULTIPLY", chalk, N.smooth(N.m("ADD", N.m("MULTIPLY", h, .8), N.m("MULTIPLY", rnd, .5)), .22, .5))
    col = N.mix(paint, col, (.80, .82, .80, 1))
    p = N.n("ShaderNodeBsdfPrincipled", Base_Color=col, Roughness=.24, Specular_IOR_Level=.85, Coat_Weight=.35, Coat_Roughness=.10)
    tr = N.n("ShaderNodeBsdfTranslucent", Color=N.mix(.35, col, (.5, .8, .1, 1), "MIX") if False else col)
    return N.out(N.n("ShaderNodeMixShader", 0, i0=.28, i1=p, i2=tr))


def mat_soil():
    N = Nodes("soil")
    pos = N.n("ShaderNodeNewGeometry", None).outputs["Position"]
    col, chalk = pitch_colour(N, pos)
    fine = N.n("ShaderNodeTexNoise", 0, Vector=pos, Scale=170.0, Detail=3.0)
    k = N.m("MULTIPLY", N.smooth(fine, .3, .75), .5)
    col = N.mix(1.0, col, N.n("ShaderNodeCombineColor", 0, i0=k, i1=k, i2=k), "MULTIPLY")
    col = N.mix(N.m("MULTIPLY", chalk, .55), col, (.6, .62, .6, 1))
    return N.out(N.n("ShaderNodeBsdfPrincipled", Base_Color=col, Roughness=.6))


def blade_patch(seed, lean, n, size=.5, length=.030, width=.0036):
    r = np.random.default_rng(seed)
    root = np.c_[r.uniform(0, size, (n, 2)), np.zeros(n)]
    L = length * r.uniform(.55, 1.15, n) * (1 - .25 * (r.random(n) < .2))
    a = r.uniform(0, 2 * np.pi, n)                                  # facing
    side = np.c_[np.cos(a), np.sin(a), np.zeros(n)]
    dr = np.c_[r.normal(0, .42, n), lean * .62 + r.normal(0, .36, n), np.ones(n)]       # the mower lays the blades
    dr /= np.linalg.norm(dr, axis=1)[:, None]
    bend = np.c_[r.normal(0, .35, n), lean * .55 + r.normal(0, .3, n), -np.full(n, .25)]
    w = width * r.uniform(.7, 1.25, n)
    V, H = [], []
    for t, ww in ((0, .75), (.38, 1.0), (.74, .72), (1.0, 0)):
        c = root + (dr * t + bend * t * t * .75) * L[:, None]
        if ww:
            V += [c - side * (w * ww / 2)[:, None], c + side * (w * ww / 2)[:, None]]
            H += [np.full(n, t)] * 2
        else:
            V += [c]
            H += [np.full(n, t)]
    i = np.arange(n)
    Q = np.vstack([np.c_[i, i + n, i + 3 * n, i + 2 * n], np.c_[i + 2 * n, i + 3 * n, i + 5 * n, i + 4 * n]])
    T = np.c_[i + 4 * n, i + 5 * n, i + 6 * n]
    return np.vstack(V), [T, Q], np.concatenate(H)


def icos(sub):
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1)
    V = np.array([v.co[:] for v in bm.verts])
    F = np.array([[v.index for v in f.verts] for f in bm.faces])
    bm.free()
    return V, F


def scatter(V0, F0, P, S, stretch=None):
    """many copies of a small mesh as one mesh"""
    n, m = len(P), len(V0)
    S = np.broadcast_to(np.asarray(S, float).reshape(-1, 1), (n, 1))
    st = np.ones((n, 3)) if stretch is None else stretch
    V = (V0[None] * S[:, None] * st[:, None] + P[:, None]).reshape(-1, 3)
    F = (F0[None] + (np.arange(n) * m)[:, None, None]).reshape(-1, F0.shape[1])
    return V, F


def mat_water():
    N = Nodes("water")
    g = N.n("ShaderNodeBsdfGlass", Color=(1, 1, 1, 1), Roughness=.0, IOR=1.33)
    tp = N.n("ShaderNodeBsdfTransparent")
    lp = N.n("ShaderNodeLightPath", None)
    return N.out(N.n("ShaderNodeMixShader", 0, i0=lp.outputs["Is Shadow Ray"], i1=g, i2=tp))


def build_grass(reach=6.6, n=9000, dew=150):
    mb = mat_blade()
    coll = bpy.data.collections.new("grass")
    bpy.context.scene.collection.children.link(coll)
    pats = {}
    ic, icf = icos(1)
    dewm = []
    for lean in (-1, 1):
        for s in range(3):
            V, F, H = blade_patch(10 + s + 7 * lean, lean, n)
            pats[lean, s] = mesh(f"patch{lean}{s}", V, F, False, mb, dict(h=H))
    r = np.random.default_rng(3)
    for s in range(3):
        P = np.c_[r.uniform(0, .5, (dew, 2)), r.uniform(.012, .027, dew)]
        V, F = scatter(ic, icf, P, r.gamma(3, .00075, dew) + .0006)
        dewm.append(mesh(f"dew{s}", V, F, True, mat_water() if s == 0 else bpy.data.materials["water"]))
    k = int(math.ceil(reach / .5))
    for i in range(-k, k):
        for j in range(-k - 1, k + 1):
            x, y = i * .5, j * .5
            if max(abs(x + .25), abs(y + .25)) < 4:
                lean = 1 if (math.floor(x + .01) + math.floor(y + .01)) % 2 else -1
            else:
                lean = 1 if math.floor(y + .01) % 2 else -1
            o = obj("g", pats[lean, r.integers(3)], (x, y, 0), coll=coll)
            if r.random() < .5:
                o.scale.x, o.location.x = -1, x + .5
            if dew:
                obj("dew", dewm[r.integers(3)], (x, y, 0), coll=coll)
    G = 40
    obj("soil", mesh("soil", [(-G, -G, 0), (G, -G, 0), (G, G, 0), (-G, G, 0)], np.array([[0, 1, 2, 3]]), False, mat_soil()))


# ------------------------------------------------------------------------------------------------ statues
def drops_bump(N, vec, scale, strength):
    """standing water drops on polished stone"""
    v = N.n("ShaderNodeTexVoronoi", None, Vector=vec, Scale=scale, Randomness=1.0)
    rnd = N.n("ShaderNodeSeparateColor", 0, i0=v.outputs["Color"])
    rad = N.m("MULTIPLY", N.smooth(rnd, .45, 1.0), .42)
    h = N.m("SUBTRACT", 1.0, N.m("DIVIDE", v.outputs["Distance"], N.m("MAXIMUM", rad, .001)), clamp=True)
    h = N.m("SQRT", h)
    b = N.t.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = strength
    b.inputs["Distance"].default_value = .006
    N.link(h, b.inputs["Height"])
    return b.outputs[0]


def mat_marble(name="marble", hero=False):
    N = Nodes(name)
    c = N.n("ShaderNodeTexCoord", None).outputs["Object"]
    warp = N.n("ShaderNodeTexNoise", 1, Vector=c, Scale=2.1, Detail=5.0, Roughness=.6)
    off = N.n("ShaderNodeVectorMath", 0, _set=dict(operation="MULTIPLY_ADD"), i0=warp, i1=(.9, .9, .9), i2=c)
    w1 = N.n("ShaderNodeTexNoise", 0, Vector=off, Scale=1.7, Detail=6.0, Roughness=.55)
    vein = N.m("SUBTRACT", 1.0, N.smooth(N.m("ABSOLUTE", N.m("SUBTRACT", w1, .5)), .0, .045))
    cloud = N.n("ShaderNodeTexNoise", 0, Vector=off, Scale=3.2, Detail=3.0)
    col = N.mix(N.m("MULTIPLY", cloud, .5), (.60, .59, .57, 1), (.40, .41, .42, 1))
    col = N.mix(N.m("MULTIPLY", vein, .60), col, (.24, .25, .27, 1))
    kw = dict(Base_Color=col, Roughness=.32, Coat_Weight=1.0, Coat_Roughness=.035, Coat_Normal=drops_bump(N, c, 34.0, .55))
    if hero:                                              # a thin electric light inside the stone
        v = N.n("ShaderNodeTexVoronoi", 0, _set=dict(feature="DISTANCE_TO_EDGE"), Vector=off, Scale=2.3)
        v2 = N.n("ShaderNodeTexVoronoi", 0, _set=dict(feature="DISTANCE_TO_EDGE"), Vector=off, Scale=5.2)
        crack = N.m("SUBTRACT", 1.0, N.smooth(v, .006, .024))
        halo = N.m("SUBTRACT", 1.0, N.smooth(v, .0, .16))
        fine = N.m("MULTIPLY", N.m("SUBTRACT", 1.0, N.smooth(v2, .004, .018)), .45)
        z = N.n("ShaderNodeSeparateXYZ", 2, i0=c)
        ring = 0.0
        for z0, hw in ((.115, .0045), (.518, .005), (.742, .004)):
            q = N.m("SUBTRACT", 1.0, N.smooth(N.m("ABSOLUTE", N.m("SUBTRACT", z, z0)), hw * .5, hw * 1.6))
            ring = N.m("MAXIMUM", ring, q)
        e = N.m("ADD", N.m("MAXIMUM", N.m("MAXIMUM", crack, fine), ring), N.m("MULTIPLY", halo, .10))
        k = N.value("power", 7.0)
        kw.update(Emission_Color=N.mix(N.m("MULTIPLY", crack, .35), (*BLUE, 1), (.25, .55, 1.0, 1)), Emission_Strength=N.m("MULTIPLY", e, k))
    return N.out(N.n("ShaderNodeBsdfPrincipled", **kw))


def mat_obsidian():
    N = Nodes("obsidian")
    c = N.n("ShaderNodeTexCoord", None).outputs["Object"]
    n = N.n("ShaderNodeTexNoise", 0, Vector=c, Scale=5.0, Detail=6.0, Roughness=.7, Distortion=1.2)
    col = N.ramp(n, [(.35, .008), (.62, .014), (.72, .035)])
    return N.out(N.n("ShaderNodeBsdfPrincipled", Base_Color=col, Roughness=.16, Specular_IOR_Level=.75, Coat_Weight=1.0,
                     Coat_Roughness=.03, Coat_IOR=1.7, Coat_Normal=drops_bump(N, c, 34.0, .55)))


def load_ply(kind):
    raw = (MESH / f"{kind}_c.ply").read_bytes()
    i = raw.index(b"end_header\n") + 11
    head = raw[:i].decode()
    nv, nf = int(head.split("element vertex ")[1].split()[0]), int(head.split("element face ")[1].split()[0])
    V = np.frombuffer(raw, "<f4", nv * 6, i).reshape(-1, 6)[:, :3]
    F = np.frombuffer(raw, np.dtype([("n", "u1"), ("i", "<i4", 3)]), nf, i + nv * 24)["i"]
    return V * (SXY, SXY, SZ), F


def build_statues():
    mats = dict(w=mat_marble(), b=mat_obsidian(), h=mat_marble("hero", True))
    lib = {}
    for k, name in KIND.items():
        V, F = load_ply(name)
        for c in "wb" + ("h" if k == "r" else ""):
            lib[k, c] = mesh(f"{name}_{c}", V, F, True, mats[c])
    return lib


def statue(lib, letter, hero=False, name=None):
    c = "w" if letter.isupper() else "b"
    o = obj(name or letter, lib[letter.lower(), "h" if hero else c])
    if letter.lower() == "n":                             # knights look at the enemy, a little to the side
        o.rotation_euler.z = math.radians(-38 if c == "w" else 38)
    if letter.lower() == "b":
        o.rotation_euler.z = math.radians(-60 if c == "w" else 120)
    return o


# ------------------------------------------------------------------------------------------------ goal, net, ball
def tubes(P, E, rad, sides=6):
    """edges (pairs of points) as thin tubes"""
    a, b = P[E[:, 0]], P[E[:, 1]]
    d = b - a
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    ref = np.where(np.abs(d[:, 2:3]) < .9, [[0, 0, 1.0]], [[1.0, 0, 0]])
    u = np.cross(d, ref)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(d, u)
    n = len(E)
    t = np.arange(sides) * 2 * np.pi / sides
    ring = (u[:, None] * np.cos(t)[None, :, None] + v[:, None] * np.sin(t)[None, :, None]) * rad
    V = np.concatenate([a[:, None] + ring, b[:, None] + ring], 1).reshape(-1, 3)
    k = np.arange(sides)
    q = np.c_[k, (k + 1) % sides, (k + 1) % sides + sides, k + sides]
    F = (q[None] + (np.arange(n) * 2 * sides)[:, None, None]).reshape(-1, 4)
    return V, F


def net_points(cell=.062):
    """the goal net as grid panels: back (leaning), roof, two sides -> points, edges"""
    W, H, D = GOAL_W, GOAL_H, GOAL_D
    top = .42                                             # depth of the roof
    P, E, k0 = [], [], 0

    def grid(f, nu, nv):
        nonlocal k0
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
        P.append(f(u.ravel(), v.ravel()))
        i = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1) + k0
        E.append(np.c_[i[:-1].ravel(), i[1:].ravel()])
        E.append(np.c_[i[:, :-1].ravel(), i[:, 1:].ravel()])
        k0 += i.size
    nw, nh, nd = int(W / cell), int(H * 1.12 / cell), int(D / cell)
    sag = lambda u, v, a: a * 4 * v * (1 - v) * (1 + .25 * np.sin(u * 21))
    grid(lambda u, v: np.c_[(u - .5) * W, 4 + D - (D - top) * v ** 1.25 + sag(u, v, .05), H * v], nw, nh)                  # back
    grid(lambda u, v: np.c_[(u - .5) * W, 4 + top * v, H - sag(u, v, .035)], nw, int(top / cell))                         # roof
    for s in (-1, 1):
        grid(lambda u, v: np.c_[np.full(u.shape, s * W / 2) + s * sag(u, v, .02), 4 + u * (D - (D - top) * v ** 1.25), H * v], nd, nh)
    return np.vstack(P), np.vstack(E)


def push_net(P, hit, amount, width=.42):
    """bulge of the net where the ball sits: hit = (x, z), amount in units (depth beyond the resting net)"""
    if amount <= 0:
        return P
    d = np.hypot(P[:, 0] - hit[0], (P[:, 2] - hit[1]) * 1.1)
    g = np.exp(-(d / width) ** 1.35)
    back = np.clip((P[:, 1] - 4) / .5, 0, 1)
    Q = P.copy()
    Q[:, 1] += amount * g * back
    pull = np.exp(-(d / (width * 2.3)) ** 2) * back * amount * .16
    Q[:, 0] += (hit[0] - P[:, 0]) * pull
    Q[:, 2] += (hit[1] - P[:, 2]) * pull
    return Q


def simple(name, col, rough=.4, **kw):
    N = Nodes(name)
    return N.out(N.n("ShaderNodeBsdfPrincipled", Base_Color=(*col, 1), Roughness=rough, **kw))


def build_goal(hit=None, amount=0):
    paint = simple("goalpaint", (.86, .87, .88), .22, Coat_Weight=1.0, Coat_Roughness=.05)
    cord = simple("cord", (.86, .87, .88), .5)
    W, H, D = GOAL_W / 2, GOAL_H, GOAL_D
    pts = np.array([(-W, 4.04, 0), (-W, 4.04, H), (W, 4.04, H), (W, 4.04, 0)], float)
    V, F = tubes(pts, np.array([[0, 1], [1, 2], [2, 3]]), .042, 24)
    V2, F2 = scatter(*icos(3), pts[1:3], [.042])
    obj("posts", mesh("posts", V, F, True, paint))
    obj("knees", mesh("knees", V2, F2, True, paint))
    p2 = np.array([(-W, 4.04, H), (-W, 4.42, H), (-W, 4 + D, 0), (W, 4.04, H), (W, 4.42, H), (W, 4 + D, 0), (-W, 4.04, 0), (W, 4.04, 0)], float)
    V, F = tubes(p2, np.array([[0, 1], [1, 2], [3, 4], [4, 5], [2, 5], [6, 2], [7, 5]]), .016, 12)
    obj("stay", mesh("stay", V, F, True, simple("stay", (.25, .26, .27), .35)))
    return set_net(hit, amount, cord)


def set_net(hit=None, amount=0, mat=None):
    P, E = net_points()
    V, F = tubes(push_net(P, hit or (0, .5), amount), E, .0042, 5)
    old = bpy.data.objects.get("net")
    me = mesh("net", V, F, True, mat or bpy.data.materials["cord"])
    if old:
        q = old.data
        old.data = me
        bpy.data.meshes.remove(q)
        return old
    return obj("net", me)


def build_ball():
    """own neutral design: twelve swirling panels, graphite blades on white"""
    V, F = icos(7)
    g = (1 + 5 ** .5) / 2
    C = np.array([(0, s, t * g) for s in (-1, 1) for t in (-1, 1)] + [(s, t * g, 0) for s in (-1, 1) for t in (-1, 1)] + [(t * g, 0, s) for s in (-1, 1) for t in (-1, 1)])
    C /= np.linalg.norm(C[0])
    d = V @ C.T
    o = np.argsort(-d, axis=1)
    c1 = C[o[:, 0]]                                       # swirl every panel around its own centre -> curved seams
    ang = np.arccos(np.clip(np.take_along_axis(d, o[:, :1], 1)[:, 0], -1, 1))
    ref = np.cross(c1, np.where(np.abs(c1[:, 2:]) < .8, [[0, 0, 1.0]], [[1.0, 0, 0]]))
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    d2 = np.sort(d, axis=1)[:, ::-1]
    seam = (d2[:, 0] - d2[:, 1])
    ph = np.arctan2((np.cross(c1, ref) * V).sum(1), (ref * V).sum(1))
    # neighbour direction gives a phase that is the same for all panels
    c2 = C[o[:, 1]]
    ph0 = np.arctan2((np.cross(c1, ref) * c2).sum(1), (ref * c2).sum(1))
    loc = (ph - ph0 + np.pi) % (2 * np.pi) - np.pi        # -36..36 deg inside the wedge towards that neighbour
    curve = seam - .085 * np.sin(loc * 5) * np.clip(ang / .6, 0, 1) ** 2
    line = np.exp(-(seam / .016) ** 2)
    rad = 1 - .030 * line
    blade = 1 / (1 + np.exp(-(curve - .05 - .17 * np.clip(np.cos(loc * 2.5), 0, 1)) / .004))
    dark = (1 - blade) * (np.sin(loc * 5) > 0)
    col = np.where(dark[:, None] > .5, [[.045, .047, .052]], [[.86, .86, .85]]) * (1 - .75 * np.exp(-(seam / .010) ** 2))[:, None]
    N = Nodes("ball")
    a = N.n("ShaderNodeAttribute", 0, _set=dict(attribute_name="col"))
    tc = N.n("ShaderNodeTexCoord", None).outputs["Object"]
    v = N.n("ShaderNodeTexVoronoi", 0, Vector=tc, Scale=26.0)
    b = N.t.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = .25, .02
    N.link(v, b.inputs["Height"])
    m = N.out(N.n("ShaderNodeBsdfPrincipled", Base_Color=a, Roughness=.35, Coat_Weight=.6, Coat_Roughness=.12, Normal=b.outputs[0]))
    o = obj("ball", mesh("ball", V * rad[:, None], F, True, m, dict(col=col)))
    o.scale = (BALL_R,) * 3
    return o


# ------------------------------------------------------------------------------------------------ stadium
def loop(o, step):
    """points around the pitch at distance o from its edge: position, inward normal"""
    hx, hy, r = HX + o - (RC + o), HY + o - (RC + o), RC + o
    seg = [2 * hx, r * np.pi / 2, 2 * hy, r * np.pi / 2] * 2
    L = sum(seg)
    s = np.arange(0, L, step)
    P, D = np.zeros((len(s), 2)), np.zeros((len(s), 2))
    a = 0
    corners = [(hx, -hy, -90), (hx, hy, 0), (-hx, hy, 90), (-hx, -hy, 180)]
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    for i in range(4):
        d = np.array(dirs[i], float)
        nrm = np.array([d[1], -d[0]])                     # outward
        m = (s >= a) & (s < a + seg[2 * i])
        c = np.array(corners[i][:2], float)
        start = c - d * seg[2 * i] + nrm * r
        P[m] = start + d * (s[m] - a)[:, None]
        D[m] = nrm
        a += seg[2 * i]
        m = (s >= a) & (s < a + seg[2 * i + 1])
        t = np.radians(corners[i][2]) + (s[m] - a) / r
        n = np.c_[np.cos(t), np.sin(t)]
        P[m], D[m] = c + n * r, n
        a += seg[2 * i + 1]
    return P, -D, s


def strip(o0, z0, o1, z1, step=.4):
    """a surface between two offset loops"""
    n = 260
    A, _, s = loop(o0, 1e-9 + _len(o0) / n)
    B, _, s = loop(o1, 1e-9 + _len(o1) / n)
    A, B = A[:n], B[:n]
    V = np.vstack([np.c_[A, np.full(n, z0)], np.c_[B, np.full(n, z1)]])
    i = np.arange(n)
    j = (i + 1) % n
    return V, np.c_[i, j, j + n, i + n]


def _len(o):
    r = RC + o
    return 4 * (HX - RC) + 4 * (HY - RC) + 2 * np.pi * r


TIERS = [(1.5, .42, .26, .125, 20), (7.0, 3.75, .25, .175, 22)]        # start offset, height, row depth, row rise, rows


def person_mesh(arms):
    """a small rounded figure, quads only: coat, shoulders, head, two arms"""
    V, F, part = [], [], []

    def loft(rings, sides, k, frame=None):
        """rings: (height, half width x, half width y, offset x, offset y)"""
        n0 = len(V)
        t = np.arange(sides) * 2 * np.pi / sides + np.pi / sides
        for h, a, b, ox, oy in rings:
            for c, s in zip(np.cos(t), np.sin(t)):
                q = np.array([ox + a * c, oy + b * s, h])
                V.append(q if frame is None else frame(q))
                part.append(k)
        for i in range(len(rings) - 1):
            for j in range(sides):
                F.append([n0 + i * sides + j, n0 + i * sides + (j + 1) % sides, n0 + (i + 1) * sides + (j + 1) % sides, n0 + (i + 1) * sides + j])
    loft([(0, .046, .036, 0, 0), (.09, .044, .034, 0, 0), (.165, .058, .036, 0, 0), (.200, .050, .032, 0, 0), (.218, .020, .018, 0, 0), (.232, .014, .014, 0, 0)], 8, 0)
    r, c = .0285, .262
    loft([(c + r * 1.12 * math.sin(t), max(r * .92 * math.cos(t), .001), max(r * math.cos(t), .001), 0, 0) for t in np.linspace(-1.35, 1.571, 6)], 8, 1)
    for s in (-1, 1):
        up = arms == 3 or (arms == 1 and s > 0)
        a = math.radians(158 if up else 14) * s
        ca, sa = math.cos(a), math.sin(a)
        sh = np.array([s * .054, 0, .182])
        loft([(-.004, .012, .012, 0, 0), (.065, .011, .011, 0, 0), (.125, .009, .009, 0, 0), (.140, .002, .002, 0, 0)], 6, 0,
             lambda q: sh + np.array([q[0] * ca + q[2] * sa, q[1] - q[2] * (.35 if not up else .12), q[0] * sa - q[2] * ca]))
    return np.array(V), np.array(F), np.array(part, float)


def build_crowd(seed=5, phones=.13):
    r = np.random.default_rng(seed)
    P, D, zz = [], [], []
    for o0, z0, dep, rise, rows in TIERS:
        for i in range(rows):
            p, d, s = loop(o0 + i * dep + .08, .125)
            tang = np.where(np.abs(d[:, 0]) > .999, p[:, 1], p[:, 0])                # stairways: straight ones and radial ones
            ang = np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0])))
            aisle = np.where(np.abs(d).max(1) > .999, (tang + 1.15) % 2.3 < .15, np.abs((ang % 30) - 15) < 6 / (RC + o0 + i * dep) * .9)
            keep = ~aisle & (r.random(len(s)) < .95)
            P.append(p[keep] + r.normal(0, .012, (keep.sum(), 2)))
            D.append(d[keep])
            zz.append(np.full(keep.sum(), z0 + i * rise))
    P, D, zz = np.vstack(P), np.vstack(D), np.concatenate(zz)
    n = len(P)
    pal = .11 * np.array([(.03, .03, .035), (.05, .05, .055), (.55, .54, .52), (.72, .71, .69), (.16, .03, .03), (.20, .17, .13), (.10, .10, .11), (.32, .06, .05),
                    (.30, .28, .25), (.015, .015, .018), (.11, .12, .10)])
    skin = .16 * np.array([(.42, .26, .18), (.55, .36, .26), (.20, .11, .07), (.32, .20, .13)])
    kind = r.choice(3, n, p=[.72, .18, .10])
    Vs, Fs, Cs, k0 = [], [], [], 0
    for k in range(3):
        V0, F0, part = person_mesh((0, 1, 3)[k])
        q = np.where(kind == k)[0]
        a = np.arctan2(D[q, 0], -D[q, 1]) + r.normal(0, .25, len(q))    # face the pitch
        ca, sa = np.cos(a)[:, None], np.sin(a)[:, None]
        s = r.uniform(.88, 1.12, len(q))[:, None]
        X = (V0[None, :, 0] * ca - V0[None, :, 1] * sa) * s + P[q, 0][:, None]
        Y = (V0[None, :, 0] * sa + V0[None, :, 1] * ca) * s + P[q, 1][:, None]
        Z = V0[None, :, 2] * s + zz[q][:, None]
        Vs.append(np.stack([X, Y, Z], -1).reshape(-1, 3))
        Fs.append((F0[None] + (np.arange(len(q)) * len(V0))[:, None, None] + k0).reshape(-1, 4))
        c = np.where(part[None, :, None] > .5, skin[r.integers(len(skin), size=len(q))][:, None], pal[r.integers(len(pal), size=len(q))][:, None])
        Cs.append(np.broadcast_to(c, (len(q), len(V0), 3)).reshape(-1, 3) * r.uniform(.6, 1.2, (len(q), 1, 1)).repeat(len(V0), 1).reshape(-1, 1))
        k0 += len(q) * len(V0)
    N = Nodes("crowd")
    a = N.n("ShaderNodeAttribute", 0, _set=dict(attribute_name="col"))
    m = N.out(N.n("ShaderNodeBsdfDiffuse", Color=a))
    obj("crowd", mesh("crowd", np.vstack(Vs), np.vstack(Fs), True, m, dict(col=np.vstack(Cs))))
    # phone lights: small bright cards held up in the crowd
    q = np.where(r.random(n) < phones)[0]
    c = np.c_[P[q] + D[q] * .10, zz[q] + r.uniform(.26, .40, len(q))]
    V0, F0 = icos(1)
    V, F = scatter(V0, F0, c, r.uniform(.006, .011, len(q)))
    pw = r.lognormal(0, .7, len(q)).repeat(len(V0))
    ph = r.random(len(q)).repeat(len(V0))
    N = Nodes("phones")
    e = N.n("ShaderNodeAttribute", 2, _set=dict(attribute_name="pw"))
    k = N.value("power", 26.0)
    c = N.ramp(N.n("ShaderNodeAttribute", 2, _set=dict(attribute_name="ph")), [(0, (1, .93, .82)), (.60, (1, .60, .26)), (.78, (.34, .56, 1.0)), (.93, (1, .97, .92))])
    c.node.color_ramp.interpolation = "CONSTANT"
    m = N.out(N.n("ShaderNodeEmission", Color=c, Strength=N.m("MULTIPLY", e, k)))
    m.cycles.emission_sampling = "NONE"
    obj("phones", mesh("phones", V, F, False, m, dict(pw=pw, ph=ph)))
    print("crowd", n, "phones", len(q))


def text_image(name, w, h, draw):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (w, h), (0, 0, 0))
    draw(im, ImageDraw.Draw(im))
    p = OUT / f"tex_{name}.png"
    im.save(p)
    bi = bpy.data.images.load(str(p), check_existing=False)
    return bi


def mat_led(name, img, power, rep=1.0, pix=None):
    N = Nodes(name)
    uv = N.n("ShaderNodeAttribute", 1, _set=dict(attribute_name="uvw"))
    t = N.t.nodes.new("ShaderNodeTexImage")
    t.image = img
    N.link(uv, t.inputs[0])
    k = N.value("power", power)
    if name == "led":
        k = N.m("MULTIPLY", k, N.m("SUBTRACT", 1.0, N.n("ShaderNodeNewGeometry", None).outputs["Backfacing"]))
    e = N.n("ShaderNodeEmission", Color=t.outputs[0], Strength=k)
    g = N.n("ShaderNodeBsdfPrincipled", Base_Color=(.01, .01, .012, 1), Roughness=.35)
    m = N.out(N.n("ShaderNodeAddShader", 0, i0=e, i1=g))
    m.cycles.emission_sampling = "NONE"
    return m


def font(name, size):
    from PIL import ImageFont
    return ImageFont.truetype(str(OUT / "fonts" / name), size)


def build_stadium():
    conc = simple("concrete", (.0045, .0045, .0055), .8)
    dark = simple("dark", (.012, .012, .014), .55)
    V, F, k = [], [], 0
    for a in (strip(0.9, 0, 1.2, .55), strip(1.2, .55, 1.4, .42)) + tuple(strip(o, z, o + d * n, z + r * n) for o, z, d, r, n in TIERS) + \
            (strip(6.75, 3.2, 6.8, 4.2), strip(6.8, 4.2, 7.0, 3.75), strip(6.75, 3.2, 8.2, 2.9), strip(12.5, 7.6, 12.6, 10.4)):
        V.append(a[0]); F.append(a[1] + k); k += len(a[0])
    obj("bowl", mesh("bowl", np.vstack(V), np.vstack(F), False, conc))
    V, F, k = [], [], 0
    for a in (strip(6.2, 10.3, 13.5, 11.0), strip(6.2, 10.3, 6.2, 10.75), strip(6.2, 10.75, 13.5, 11.4)):
        V.append(a[0]); F.append(a[1] + k); k += len(a[0])
    obj("roof", mesh("roof", np.vstack(V), np.vstack(F), False, dark))
    # truss
    A, _, _ = loop(6.3, _len(6.3) / 120)
    B, _, _ = loop(13.0, _len(13.0) / 120)
    n = min(len(A), len(B), 120)
    P = np.vstack([np.c_[A[:n], np.full(n, 10.2)], np.c_[B[:n], np.full(n, 10.2)], np.c_[A[:n], np.full(n, 9.75)]])
    i = np.arange(n)
    V, F = tubes(P, np.vstack([np.c_[i, i + n], np.c_[i + 2 * n, i + n], np.c_[i, (i + 1) % n], np.c_[i + 2 * n, (i + 1) % n + 2 * n], np.c_[i, (i + 1) % n + 2 * n]]), .025, 5)
    obj("truss", mesh("truss", V, F, False, simple("steel", (.30, .31, .32), .4, Metallic=.6)))
    # advertising boards around the pitch
    def ads(im, d):
        f = font("SairaExtraCondensed-Bold.ttf", 108)
        x = 0
        for i, s in enumerate(("CamefromXegave", "PARIS 1858", "CamefromXegave", "ONE AGAINST TWO")):
            d.rectangle((x, 0, x + 1024, 128), fill=(0, 0, 0) if i % 2 else (225, 225, 220))
            w = d.textlength(s, font=f)
            d.text((x + 512 - w / 2, -22), s, font=f, fill=(235, 235, 230) if i % 2 else (8, 8, 8))
            x += 1024
    img = text_image("ads", 4096, 128, ads)
    n = 400
    A, D, s = loop(0, _len(0) / n)
    A, s = A[:n + 1], s[:n + 1]
    A = np.vstack([A[:n], A[:1]])
    u = np.arange(n + 1) / n * 4.0 + .125
    V = np.vstack([np.c_[A, np.full(n + 1, .02)], np.c_[A, np.full(n + 1, .34)]])
    uv = np.vstack([np.c_[-u, np.zeros(n + 1), u * 0], np.c_[-u, np.ones(n + 1), u * 0]])
    uv[:, 0] = -uv[:, 0] * -1
    i = np.arange(n)
    F = np.c_[i + 1, i, i + n + 1, i + n + 2]
    obj("ads", mesh("ads", V, F, False, mat_led("led", img, 1.6), dict(uvw=uv)))
    # show lights on the balcony edge
    A, D, _ = loop(6.62, _len(6.62) / 88)
    A, D = A[:88], D[:88]
    P = np.vstack([np.c_[A + np.c_[-D[:, 1], D[:, 0]] * e, np.full(88, 3.98)] for e in (-.085, 0, .085)])
    V, F = scatter(*icos(2), P, [.036])
    N = Nodes("show")
    m = N.out(N.n("ShaderNodeEmission", Color=(1, .95, .88, 1), Strength=N.value("power", 26.0)))
    m.cycles.emission_sampling = "NONE"
    obj("show", mesh("show", V, F, True, m))
    # light ribbon on the balcony
    V, F = strip(6.74, 3.55, 6.74, 3.75)
    N = Nodes("ribbon")
    m = N.out(N.n("ShaderNodeEmission", Color=(1, .95, .88, 1), Strength=N.value("power", .16)))
    m.cycles.emission_sampling = "NONE"
    obj("ribbon", mesh("ribbon", V, F, False, m))


def build_screen(text="0 - 0"):
    """the giant screen under the roof behind the goal"""
    W, H = 6.4, 3.0
    c = Vector((0, HY + 9.2, 8.70))
    tilt = math.radians(-12)
    f = simple("frame", (.02, .02, .022), .4)
    bpy.ops.mesh.primitive_cube_add(size=1, location=c + Vector((0, .16, 0)))
    b = bpy.context.object
    b.name, b.scale = "screenbox", (W + .25, .28, H + .25)
    b.data.materials.append(f)
    V = np.array([(-W / 2, 0, -H / 2), (W / 2, 0, -H / 2), (W / 2, 0, H / 2), (-W / 2, 0, H / 2)])
    img = screen_image(text)
    o = obj("screen", mesh("screen", V, np.array([[0, 1, 2, 3]]), False, mat_led("screen", img, 2.2), dict(uvw=np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]))), c)
    return o


def screen_image(text, sub="MORPHY  v  DUKE & COUNT"):
    def d(im, dr):
        dr.rectangle((0, 0, 1280, 600), fill=(6, 7, 10))
        f = font("SairaExtraCondensed-ExtraBold.ttf", 470)
        w = dr.textlength(text, font=f)
        dr.text((640 - w / 2, -120), text, font=f, fill=(245, 245, 240))
        g = font("SairaExtraCondensed-Medium.ttf", 84)
        w = dr.textlength(sub, font=g)
        dr.text((640 - w / 2, 455), sub, font=g, fill=(200, 200, 196))
    return text_image("screen", 1280, 600, d)


# ------------------------------------------------------------------------------------------------ light
def lamp(name, loc, target, w, h, power, col=(1, .965, .92), grid=(9, 4), cam=True):
    L = bpy.data.lights.new(name, "AREA")
    L.shape, L.size, L.size_y, L.energy = "RECTANGLE", w, h, power
    L.color = col
    if grid:                                              # single lamps: seen as rows of dots in every polished surface
        L.use_nodes = True
        N = Nodes(None, L.node_tree)
        g = N.n("ShaderNodeNewGeometry", None).outputs["Parametric"]
        s = N.n("ShaderNodeSeparateXYZ", None, i0=g)
        a = N.m("SUBTRACT", N.m("FRACT", N.m("MULTIPLY", s.outputs[0], grid[0])), .5)
        b = N.m("SUBTRACT", N.m("FRACT", N.m("MULTIPLY", s.outputs[1], grid[1])), .5)
        r2 = N.m("SQRT", N.m("ADD", N.m("MULTIPLY", a, a), N.m("MULTIPLY", b, b)))
        k = N.m("ADD", N.m("MULTIPLY", N.m("SUBTRACT", 1.0, N.smooth(r2, .27, .40)), 2.7), .04)
        e = N.n("ShaderNodeEmission", Color=(1, 1, 1, 1), Strength=k)
        o = N.t.nodes.new("ShaderNodeOutputLight")
        N.t.links.new(e, o.inputs[0])
    o = bpy.data.objects.new(name, L)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(o)
    o.visible_camera = cam
    return o


LAMPS = {}


def build_lights():
    k = 4300
    for i, (x, y, p) in enumerate(((-9.5, 12.0, 1.45), (9.5, 12.0, .55), (-11.6, -8.0, .30), (11.6, -9.5, .10), (-11.8, 3.0, .28), (11.8, 3.0, .12))):
        LAMPS[f"flood{i}"] = (lamp(f"flood{i}", (x, y, 9.5), (x * .04, y * .04, 0), 3.0, 1.1, k * p), k * p)
    w = bpy.data.worlds.new("w")
    bpy.context.scene.world = w
    w.use_nodes = True
    N = Nodes(None, w.node_tree)
    z = N.n("ShaderNodeSeparateXYZ", 2, i0=N.n("ShaderNodeTexCoord", None).outputs["Generated"])
    c = N.mix(N.smooth(z, -.1, .8), (.020, .022, .030, 1), (.0015, .002, .005, 1))
    b = N.n("ShaderNodeBackground", Color=c, Strength=N.value("power", 1.0))
    o = N.t.nodes.new("ShaderNodeOutputWorld")
    N.t.links.new(b, o.inputs[0])


# ------------------------------------------------------------------------------------------------ camera, render
def camera(loc, target, hfov=40.0, fstop=None, focus=None, roll=0.0, shift=(0, 0)):
    sc = bpy.context.scene
    c = sc.camera
    if c is None:
        c = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        sc.collection.objects.link(c)
        sc.camera = c
    d = c.data
    d.sensor_fit, d.sensor_width = "HORIZONTAL", 20.25
    d.lens = d.sensor_width / 2 / math.tan(math.radians(hfov / 2))
    d.clip_start, d.clip_end = .01, 200
    d.shift_x, d.shift_y = shift
    q = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y")
    c.location = loc
    c.rotation_mode = "QUATERNION"
    from mathutils import Quaternion
    c.rotation_quaternion = q @ Quaternion((0, 0, 1), math.radians(roll))
    d.dof.use_dof = fstop is not None
    if fstop:                                             # aperture radius in units is what counts: lens is in mm, 1 unit = 1 m
        d.dof.aperture_fstop = fstop
        d.dof.focus_distance = (Vector(focus) - Vector(loc)).length if not np.isscalar(focus) else focus
    return c


def setup(w=1080, h=1920, spp=64, threads=2, noise=.02):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    import addon_utils
    addon_utils.enable("cycles")
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
    sc.render.fps = 30
    sc.render.threads_mode, sc.render.threads = "FIXED", threads
    c = sc.cycles
    c.device, c.samples, c.use_adaptive_sampling, c.adaptive_threshold = "CPU", spp, True, noise
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces = 5, 2, 3, 5, 8
    c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_indirect, c.sample_clamp_direct, c.blur_glossy = 4.0, 60.0, .5
    c.use_light_tree = True
    c.use_denoising, c.denoiser, c.denoising_input_passes, c.denoising_prefilter = True, "OPENIMAGEDENOISE", "RGB_ALBEDO_NORMAL", "ACCURATE"
    sc.render.use_persistent_data = True
    vl = sc.view_layers[0]
    vl.use_pass_z = True
    return sc


def render(path):
    sc = bpy.context.scene
    s = sc.render.image_settings
    if hasattr(s, "media_type"):
        s.media_type = "MULTI_LAYER_IMAGE"
    s.file_format = "OPEN_EXR_MULTILAYER"
    s.color_depth = "16"
    s.exr_codec = "DWAA"
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def build(grass=9000, crowd=True):
    build_grass(n=grass)
    lib = build_statues()
    build_goal()
    ball = build_ball()
    build_stadium()
    build_screen()
    if crowd:
        build_crowd()
    build_lights()
    return lib, ball


def place(lib, fen, hero=None):
    """statues of a position; hero = square of the blue rook.  -> dict square: object"""
    for o in [o for o in bpy.data.objects if o.get("statue")]:
        bpy.data.objects.remove(o)
    out = {}
    for r, row in enumerate(fen.split()[0].split("/")):
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
                continue
            s = "abcdefgh"[f] + str(8 - r)
            o = statue(lib, ch, s == hero, f"{ch}_{s}")
            o["statue"] = 1
            o.location.x, o.location.y = sq(s)
            if ch in "Nn" and f < 4:                      # turned towards the middle, seen in profile
                o.rotation_euler.z = math.radians(180 + 38 if ch == "N" else 180 - 38)
            out[s] = o
            f += 1
    return out


def point(name, loc, power, col, r=.05):
    L = bpy.data.lights.get(name) or bpy.data.lights.new(name, "POINT")
    L.energy, L.color, L.shadow_soft_size = power, col, r
    o = bpy.data.objects.get(name) or bpy.data.objects.new(name, L)
    if o.name not in bpy.context.scene.collection.objects:
        bpy.context.scene.collection.objects.link(o)
    o.location = loc
    o.visible_camera = o.visible_glossy = False
    return o


def mood(kind, k=1.0):
    """light of a scene: match, vision (time stands still), goal"""
    hero = next((o for o in bpy.data.objects if o.get("statue") and o.data.name.startswith("rook_h")), None)
    x, y = hero.location[:2]
    if kind == "vision":
        w = dict(flood0=.20, flood1=.45, flood2=.10, flood3=.10, flood4=.10, flood5=.20)
        for n, (o, p) in LAMPS.items():
            o.data.energy, o.data.color = p * w[n], (.22, .42, 1.0)
        set_value("phones", "power", 5.0)
        set_value("ribbon", "power", .05)
        set_value("show", "power", .0)
        set_value("led", "power", .10)
        set_value("screen", "power", .0)
        set_value("hero", "power", 9.0)
        point("glow", (x, y, .16), 14, (.05, .22, 1.0), .3)
        point("rim", (.75, 4.7, 1.9), 26, (.45, .68, 1.0), .25)
    elif kind == "goal":
        w = dict(flood0=1.5, flood1=1.35, flood2=.75, flood3=.25, flood4=.8, flood5=.6)
        for n, (o, p) in LAMPS.items():
            o.data.energy, o.data.color = p * w[n], (1, .965, .92)
        set_value("phones", "power", 60.0)
        set_value("hero", "power", 6.5)
        set_value("show", "power", 60.0)
        set_value("screen", "power", .0)
        point("glow", (x + .02, y - .42, .10), 3.5, (.05, .22, 1.0), .1)
        point("glow2", (x + .45, y + .1, .30), 3, (.05, .22, 1.0), .1)
    else:
        for n, (o, p) in LAMPS.items():
            o.data.energy, o.data.color = p, (1, .965, .92)
        point("glow", (x, y, .16), 5, (.05, .22, 1.0), .3)


def turf_burst(at, n, t, seed=8, speed=3.4):
    """clods and torn grass thrown up where the rook lands, t seconds after the blow"""
    r = np.random.default_rng(seed)
    a = r.uniform(0, 2 * np.pi, n)
    v = r.gamma(2.2, .45, n) * speed * .45
    up = r.gamma(2.5, .5, n) * speed * .62
    P = np.c_[at[0] + np.cos(a) * (.34 + v * t), at[1] + np.sin(a) * (.34 + v * t), .02 + up * t - 4.9 * .6 * t * t]
    P = P[P[:, 2] > .01]
    n = len(P)
    V0, F0 = icos(2)
    V0 = V0 * (1 + r.normal(0, .16, (len(V0), 1)))
    S = r.gamma(2.0, .5, n) * .0055
    Vs, F = scatter(V0, F0, P, S, r.uniform(.5, 1.5, (n, 3)))
    N = Nodes("clod")
    rn = N.n("ShaderNodeNewGeometry", None).outputs["Random Per Island"]
    m = N.out(N.n("ShaderNodeBsdfPrincipled", Base_Color=N.ramp(rn, [(0, (.030, .020, .012)), (.5, (.045, .032, .018)), (.55, (.05, .13, .02)), (1, (.09, .20, .03))]), Roughness=.6))
    old = bpy.data.objects.get("clods")
    if old:
        bpy.data.objects.remove(old)
    o = obj("clods", mesh("clods", Vs, F, False, m))
    # torn blades
    k = n * 12
    p = P[r.integers(n, size=k)] * [1, 1, .8] + r.normal(0, .09, (k, 3))
    d = r.normal(0, 1, (k, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
    s = np.cross(d, r.normal(0, 1, (k, 3))); s /= np.linalg.norm(s, axis=1)[:, None]
    L = r.uniform(.012, .034, k)[:, None]
    V = np.stack([p - s * .0016, p + s * .0016, p + d * L], 1).reshape(-1, 3)
    V = V.reshape(-1, 3)
    H = np.tile([.6, .6, 1.0], k)
    old = bpy.data.objects.get("torn")
    if old:
        bpy.data.objects.remove(old)
    obj("torn", mesh("torn", V, np.arange(3 * k).reshape(-1, 3), False, bpy.data.materials["blade"], dict(h=H)))
    return o


def hanging_drops(n=420, seed=6):
    """rain that has stopped in the air, close to the camera: real glass drops"""
    r = np.random.default_rng(seed)
    c = bpy.context.scene.camera
    m = c.matrix_world if False else None
    from mathutils import Quaternion
    q = c.rotation_quaternion
    f, u, s = (np.array(q @ Vector(v)) for v in ((0, 0, -1), (0, 1, 0), (1, 0, 0)))
    z = 1.2 + 5.5 * r.random(n) ** .8
    P = np.array(c.location) + f * z[:, None] + s * (r.uniform(-.48, .48, n) * z)[:, None] + u * (r.uniform(-.8, .8, n) * z)[:, None]
    ok = P[:, 2] > .1
    P = P[ok]
    V0, F0 = icos(3)
    V, F = scatter(V0, F0, P, r.uniform(.004, .013, len(P)), np.c_[np.ones((len(P), 2)), r.uniform(1.05, 1.5, len(P))])
    me = mesh("hang", V, F, True, bpy.data.materials["water"])
    o = bpy.data.objects.get("hang")
    if o:
        o.data = me
        return o
    return obj("hang", me)


# ------------------------------------------------------------------------------------------------ film: light per beat, fragments
def cold_rim(objs):
    """a cold light from behind that only the black statues receive"""
    c = bpy.data.collections.new("black statues")
    for o in objs:
        c.objects.link(o)
    out = []
    for i, (x, y, z, e) in enumerate(((-6.5, 11.5, 5.0, 520), (7.5, 11.0, 4.6, 420), (-9.0, -1.0, 5.5, 150))):
        o = lamp(f"rim{i}", (x, y, z), (x * .1, 1.0, .5), 5.5, 1.0, e, (.50, .74, 1.0), None, False)
        o.light_linking.receiver_collection = c
        out.append((o, e))
    return out


def light(goal=0.0, vision=0.0, hero=7.0, at=(0, 0, 0), flash=0.0, rim=1.0, rims=()):
    """light of a frame, mixed from the three states"""
    V = dict(flood0=.20, flood1=.45, flood2=.12, flood3=.10, flood4=.12, flood5=.20)
    H = dict(flood0=1.5, flood1=1.35, flood2=.75, flood3=.25, flood4=.8, flood5=.6)
    warm, blue = np.array([1, .965, .92]), np.array([.22, .42, 1.0])
    for n, (o, p) in LAMPS.items():
        k = (1 + (H[n] - 1) * goal) * (1 - vision) + V[n] * vision
        o.data.energy = p * k * (1 + flash)
        a = V[n] * vision / max(k, 1e-6)
        o.data.color = tuple(warm * (1 - a) + blue * a)
    for o, e in rims:
        o.data.energy = e * rim * (1 - .45 * vision)
    m = lambda a, b, c: (a + (b - a) * goal) * (1 - vision) + c * vision
    set_value("phones", "power", m(26, 60, 5))
    set_value("ribbon", "power", m(.16, .16, .05))
    set_value("show", "power", m(26, 60, 0) * (1 + 2 * flash))
    set_value("led", "power", m(1.6, 1.9, .10))
    set_value("screen", "power", 0.0)                     # the picture on the screen is drawn in finish.py
    set_value("hero", "power", hero)
    x, y, z = at
    point("glow", (x, y, z + .16), 14 * vision + 5 * (1 - vision) * (1 + 1.5 * flash), (.05, .22, 1.0), .3)
    point("rim", (.75, 4.7, 1.9), 26 * vision, (.45, .68, 1.0), .25)


def fracture(V, F, n=24, seed=0):
    """split a statue into n cells -> [(centre, verts, faces)]"""
    r = np.random.default_rng(seed)
    c = V[F].mean(1)
    S = c[r.choice(len(c), n, replace=False)] * [.8, .8, 1]
    from scipy.spatial import cKDTree
    q = cKDTree(S).query(c + r.normal(0, .012, c.shape))[1]
    out = []
    for i in range(n):
        f = F[q == i]
        if len(f) < 20:
            continue
        u, inv = np.unique(f, return_inverse=True)
        v = V[u]
        m = v.mean(0)
        out.append((m, v - m, inv.reshape(-1, 3)))
    return out
