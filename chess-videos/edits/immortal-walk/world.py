"""3D world: squares that are pillars, marble and onyx pieces, the queen whose shell breaks off.  1 square = 1 unit.
Everything is a function of the beat b, so any frame can be rendered alone."""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plan as P                                        # noqa: E402

MESH = P.ROOT / "build/edits/photo_set/mesh"
OWN = P.BUILD / "mesh"                                  # bishop.py
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
SXY, SZ = 1.10, 1.30
clamp = lambda u, a=0.0, b=1.0: min(b, max(a, u))
smooth = lambda u: (lambda v: v * v * (3 - 2 * v))(np.clip(u, 0, 1))
sq = lambda s: np.array([ord(s[0]) - 97 - 3.5, int(s[1]) - 4.5])


# ---------------------------------------------------------------------------------------------- nodes and meshes
class N:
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
        nd = s.t.nodes.new("ShaderNode" + kind)
        for k, v in (sets or {}).items():
            setattr(nd, k, v)
        for k, v in inp.items():
            s.link(v, nd.inputs[k.replace("_", " ")])
        return nd if out is None else nd.outputs[out]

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

    def mix(s, f, a, b):
        nd = s.t.nodes.new("ShaderNodeMix")
        nd.data_type = "RGBA"
        for i, v in ((0, f), (6, a), (7, b)):
            s.link(v, nd.inputs[i])
        return nd.outputs[2]

    def mixs(s, f, a, b):
        nd = s.t.nodes.new("ShaderNodeMixShader")
        s.link(f, nd.inputs[0])
        s.t.links.new(a, nd.inputs[1])
        s.t.links.new(b, nd.inputs[2])
        return nd.outputs[0]

    def out(s, surf):
        nd = s.t.nodes.new("ShaderNodeOutputMaterial")
        s.t.links.new(surf, nd.inputs[0])
        return s.mat


def value(name, v=0.0):
    """a number that all materials read and that can change from frame to frame"""
    if name not in bpy.data.node_groups:
        g = bpy.data.node_groups.new(name, "ShaderNodeTree")
        g.interface.new_socket("v", in_out="OUTPUT", socket_type="NodeSocketFloat")
        a, o = g.nodes.new("ShaderNodeValue"), g.nodes.new("NodeGroupOutput")
        g.links.new(a.outputs[0], o.inputs[0])
        a.name = "v"
    bpy.data.node_groups[name].nodes["v"].outputs[0].default_value = v
    return bpy.data.node_groups[name]


def read(m, name):
    nd = m.t.nodes.new("ShaderNodeGroup")
    nd.node_tree = value(name) if name not in bpy.data.node_groups else bpy.data.node_groups[name]
    return nd.outputs[0]


def mesh(name, V, F, mats=(), smooth_=True, mi=None, attrs=None, me=None):
    me = me or bpy.data.meshes.new(name)
    me.clear_geometry()
    V, F = np.asarray(V, np.float32), np.asarray(F, np.int32)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    me.loops.add(F.size)
    me.loops.foreach_set("vertex_index", F.ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, F.size, F.shape[1], dtype=np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.full(len(F), smooth_))
    if not me.materials:
        for m in mats:
            me.materials.append(m)
    if mi is not None:
        me.polygons.foreach_set("material_index", np.asarray(mi, np.int32))
    for k, v in (attrs or {}).items():
        a = me.attributes.get(k) or me.attributes.new(k, "FLOAT", "POINT")
        a.data.foreach_set("value", np.asarray(v, np.float32))
    return me


def obj(name, me, loc=(0, 0, 0)):
    o = bpy.data.objects.new(name, me)
    o.location = loc
    bpy.context.scene.collection.objects.link(o)
    return o


_ply = {}


def ply(kind):
    if kind not in _ply:
        raw = ((OWN if kind == "bishop" else MESH) / f"{kind}_c.ply").read_bytes()
        h, d = raw.split(b"end_header\n", 1)
        nv, nf = (int(h.split(k)[1].split()[0]) for k in (b"element vertex", b"element face"))
        A = np.frombuffer(d, "<f4", nv * 6).reshape(-1, 6)
        F = np.frombuffer(d[nv * 24:], np.dtype([("n", "u1"), ("i", "<i4", 3)]), nf)["i"].copy()
        V, NN = A[:, :3] * [SXY, SXY, SZ], A[:, 3:] / [SXY, SXY, SZ]
        _ply[kind] = V.astype(np.float32), (NN / np.linalg.norm(NN, axis=1, keepdims=True)).astype(np.float32), F
    return _ply[kind]


# ---------------------------------------------------------------------------------------------- materials
def veins(m, vec, scale, width):
    """thin lines of a cracked net: 1 on the line"""
    w = m.n("TexNoise", 1, Vector=vec, Scale=scale * .8, Detail=1.5)
    v = m.t.nodes.new("ShaderNodeVectorMath")
    v.operation = "MULTIPLY_ADD"
    m.link(w, v.inputs[0])
    v.inputs[1].default_value = (.55 / scale,) * 3
    m.link(vec, v.inputs[2])
    d = m.n("TexVoronoi", 0, dict(feature="DISTANCE_TO_EDGE"), Vector=v.outputs[0], Scale=scale)
    return m.step(d, 0.0, width, 1.0, 0.0)


def materials():
    M = {}
    for name, col, vein, rough in (("white", (.80, .775, .72), (.42, .40, .36), .24), ("tile_w", (.50, .485, .45), (.24, .235, .22), .20)):
        m = N(name)
        ob = m.n("TexCoord", 3) if name == "white" else m.n("NewGeometry", 0)
        big = m.n("TexNoise", 0, Vector=ob, Scale=1.1 if name[0] == "t" else 2.6, Detail=5.0 if name == "white" else 3.0, Roughness=.62 if name == "white" else .5, Distortion=1.4 if name == "white" else 2.2)
        f = m.step(m.m("ABSOLUTE", m.m("SUBTRACT", big, .5)), .0, .055 if name == "white" else .11, 1.0, 0.0)
        c = m.mix(m.m("MULTIPLY", f, .34 if name[0] == "t" else .38), col, vein)
        r = m.m("MULTIPLY_ADD", m.n("TexNoise", 0, Vector=ob, Scale=7.0, Detail=2.0), .16, rough - .08)
        M[name] = [m, c, r]
    m = N("tile_b")
    ob = m.n("NewGeometry", 0)
    f = veins(m, ob, .85, .020)
    big = m.n("TexNoise", 0, Vector=ob, Scale=1.3, Detail=3.0)
    f = m.m("MULTIPLY", m.m("MULTIPLY", f, m.step(big, .50, .62)), read(m, "vein"))
    M["tile_b"] = [m, m.mix(f, (.0085, .0100, .0098), (.34, .235, .085)), m.m("MULTIPLY_ADD", big, .16, .02)]
    m = N("black")
    ob = m.n("TexCoord", 3)
    M["black"] = [m, (.0075, .0085, .0085), m.m("MULTIPLY_ADD", m.n("TexNoise", 0, Vector=ob, Scale=6.0, Detail=2.0), .14, .07)]
    out = {}
    for k, (m, c, r) in M.items():
        a = m.n("Attribute", 2, dict(attribute_name="glow"))
        kw = dict(Subsurface_Weight=.10, Subsurface_Radius=(.10, .08, .05), Subsurface_Scale=.5) if k == "white" else {}
        if k[0] == "t":                                 # light in the stone: gold where it is strong, green where it fades
            fr = [m.m("SUBTRACT", m.m("FRACT", m.m("ADD", v, read(m, "half"))), .5) for v in m.n("SeparateXYZ", None, Vector=m.n("NewGeometry", 0)).outputs[:2]]
            rr = m.m("ADD", m.m("MULTIPLY", fr[0], fr[0]), m.m("MULTIPLY", fr[1], fr[1]))
            g2 = m.m("MULTIPLY", m.m("MULTIPLY", a, a), m.m("MULTIPLY_ADD", m.step(rr, .06, .24, 1.0, 0.0), 1.5, .45))
            kw = dict(Emission_Color=m.mix(m.m("MINIMUM", a, 1.0), (.05, 1.0, .42), (1.0, .74, .30)), Emission_Strength=m.m("MULTIPLY", g2, 2.4))
        out[k] = m.out(m.n("BsdfPrincipled", Base_Color=c, Roughness=r, IOR=1.52, Coat_Weight=.35 if k != "white" else .22, Coat_Roughness=.06, **kw))

    # ---- the queen: her shell, eaten away from the crown down; the border of the hole glows
    m = N("shell")
    ob = m.n("TexCoord", 3)
    big = m.n("TexNoise", 0, Vector=ob, Scale=2.6, Detail=5.0, Roughness=.62, Distortion=1.4)
    f = m.step(m.m("ABSOLUTE", m.m("SUBTRACT", big, .5)), .0, .055, 1.0, 0.0)
    col = m.mix(m.m("MULTIPLY", f, .38), (.80, .775, .72), (.42, .40, .36))
    fld = m.n("Attribute", 2, dict(attribute_name="field"))
    e = m.m("SUBTRACT", fld, read(m, "gone"))           # > 0: still there
    rim = m.step(e, 0.0, .020, 1.0, 0.0)
    crack = m.m("MULTIPLY", veins(m, ob, 13.0, .055), m.step(e, .02, .22, 1.0, 0.0))    # hairlines run ahead of the hole
    glow = m.m("ADD", m.m("MULTIPLY", rim, 5.0), m.m("MULTIPLY", crack, 2.2))
    glow = m.m("MULTIPLY", glow, m.step(read(m, "gone"), 0.0, .05))
    p = m.n("BsdfPrincipled", Base_Color=col, Roughness=.22, IOR=1.52, Coat_Weight=.22, Coat_Roughness=.06, Subsurface_Weight=.10, Subsurface_Radius=(.10, .08, .05), Subsurface_Scale=.5,
            Emission_Color=m.mix(rim, (.75, .80, .30), (1.0, .66, .24)), Emission_Strength=glow)
    out["shell"] = m.out(m.mixs(m.m("GREATER_THAN", e, 0.0), m.n("BsdfTransparent"), p))

    # ---- what is under it: dark green glass, a net of gold threads, and light that comes from deep inside
    m = N("core")
    ob = m.n("TexCoord", 3)
    lw = m.n("LayerWeight", 1, Blend=.5)
    deep = m.m("POWER", m.m("SUBTRACT", 1.0, lw), 2.2)
    n1 = m.n("TexNoise", 0, Vector=ob, Scale=5.0, Detail=5.0, Roughness=.65, Distortion=.8)
    t1, t2 = veins(m, ob, 6.5, .034), veins(m, ob, 17.0, .050)
    flow = m.step(n1, .36, .66)
    net = m.m("ADD", m.m("MULTIPLY", t1, 1.0), m.m("MULTIPLY", t2, m.m("MULTIPLY", flow, .42)))
    inner = m.m("MULTIPLY", deep, m.step(n1, .42, .80, .0, 1.0))
    st = m.m("MULTIPLY", m.m("ADD", m.m("MULTIPLY", net, 3.4), m.m("MULTIPLY", inner, .75)), read(m, "life"))
    ecol = m.mix(m.m("MINIMUM", m.m("MULTIPLY", net, 1.6), 1.0), (.02, .62, .30), (1.0, .70, .27))
    ce = m.m("SUBTRACT", m.n("Attribute", 2, dict(attribute_name="field")), read(m, "melt"))
    hot = m.m("MULTIPLY", m.step(ce, 0.0, .10, 1.0, 0.0), m.step(read(m, "melt"), -.02, .02))
    ecol = m.mix(hot, ecol, (1.0, .72, .30))
    st = m.m("ADD", st, m.m("MULTIPLY", hot, 9.0))
    body = (m.n("BsdfPrincipled", Base_Color=m.mix(m.m("MINIMUM", net, 1.0), (.004, .020, .015), (.60, .38, .12)), Roughness=.12, IOR=1.6, Metallic=m.m("MULTIPLY", t1, .9),
                                 Coat_Weight=.6, Coat_Roughness=.04, Emission_Color=ecol, Emission_Strength=st))
    out["core"] = m.out(m.mixs(m.m("GREATER_THAN", ce, 0.0), m.n("BsdfTransparent"), body))

    # ---- the bishop that takes over her light: gold hairlines grow on it from the foot up
    m = N("heir")
    ob = m.n("TexCoord", 3)
    big = m.n("TexNoise", 0, Vector=ob, Scale=2.6, Detail=5.0, Roughness=.62, Distortion=1.4)
    f = m.step(m.m("ABSOLUTE", m.m("SUBTRACT", big, .5)), .0, .055, 1.0, 0.0)
    z = m.m("ADD", m.m("DIVIDE", m.n("SeparateXYZ", 2, Vector=ob), 1.2), m.m("MULTIPLY", m.n("TexNoise", 0, Vector=ob, Scale=7.0), .35))
    k = m.step(m.m("SUBTRACT", m.m("MULTIPLY", read(m, "heir"), 1.45), z), .0, .10)
    net = m.m("MULTIPLY", veins(m, ob, 4.6, .016), k)
    out["heir"] = m.out(m.n("BsdfPrincipled", Base_Color=m.mix(m.m("MULTIPLY", f, .38), (.80, .775, .72), (.42, .40, .36)), Roughness=.22, IOR=1.52, Coat_Weight=.22, Coat_Roughness=.06,
                             Emission_Color=m.mix(m.m("MINIMUM", net, 1.0), (.40, .75, .25), (1.0, .66, .24)), Emission_Strength=m.m("MULTIPLY", net, 2.6)))
    m = N("wave")                                       # the wall of light that runs over the board: gold on the stone, green and thin above
    z = m.n("SeparateXYZ", 2, Vector=m.n("TexCoord", 3))
    k = m.m("POWER", m.m("SUBTRACT", 1.0, z, clamp=True), 5.0)
    nz = m.n("TexNoise", 0, Vector=m.n("TexCoord", 3), Scale=9.0, Detail=3.0)
    st = m.m("MULTIPLY", m.m("MULTIPLY", k, m.step(nz, .25, .7, .35, 1.3)), read(m, "wave"))
    ad = m.t.nodes.new("ShaderNodeAddShader")
    m.link(m.n("Emission", Color=m.mix(k, (.05, 1.0, .45), (1.0, .72, .30)), Strength=st), ad.inputs[0])
    m.link(m.n("BsdfTransparent"), ad.inputs[1])
    out["wave"] = m.out(ad.outputs[0])
    m = N("shard")
    a = m.n("Attribute", 2, dict(attribute_name="hot"))
    out["shard"] = m.out(m.n("BsdfPrincipled", Base_Color=(.62, .59, .53), Roughness=.35, Emission_Color=m.mix(m.m("MULTIPLY", a, 2.6, clamp=True), (.10, 1.0, .45), (1.0, .70, .28)), Emission_Strength=m.m("MULTIPLY", a, 4.0)))
    return out


# ---------------------------------------------------------------------------------------------- squares as pillars
BEV, GAP = .022, .006


def pillars(name, X, Y, H_, L, mi, glow, mats, me=None, tilt=None, size=None):
    """n boxes with a small bevel round the top; top centre (X, Y, H_), length L downwards"""
    n = len(X)
    s = .5 - GAP
    c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
    ring = [(s, 0), (s, 1), (s - .3 * BEV, 2), (s - BEV, 3)]
    V = np.empty((n, 16, 3), np.float32)
    for k, (r, lv) in enumerate(ring):
        V[:, 4 * k:4 * k + 4, 0] = c[None, :, 0] * r
        V[:, 4 * k:4 * k + 4, 1] = c[None, :, 1] * r
        V[:, 4 * k:4 * k + 4, 2] = (-np.asarray(L) if lv == 0 else np.full(n, [0, -BEV, -.3 * BEV, 0][lv]))[:, None]
    if size is not None:
        V[..., :2] *= np.asarray(size, np.float32)[:, None, None]
    if tilt is not None:
        ax, ay = tilt[:, 0][:, None], tilt[:, 1][:, None]
        z, x, y = V[..., 2].copy(), V[..., 0].copy(), V[..., 1].copy()
        V[..., 2] = z + x * ax + y * ay
        V[..., 0], V[..., 1] = x - z * ax, y - z * ay
    V += np.stack([X, Y, H_], -1)[:, None]
    f = [[4 * k + j, 4 * k + (j + 1) % 4, 4 * k + 4 + (j + 1) % 4, 4 * k + 4 + j] for k in range(3) for j in range(4)] + [[12, 13, 14, 15], [3, 2, 1, 0]]
    F = (np.array(f)[None] + np.arange(n)[:, None, None] * 16).reshape(-1, 4)
    g = np.repeat(np.asarray(glow, np.float32), 16).reshape(n, 16).copy()
    g[:, :4] = 0
    line = g[:, 12:].max(1) < 0                          # negative: only the edge glows
    g[line, :4] = 0
    g[line, 4:8] = 0
    g[line, 8:12] = -np.repeat(np.asarray(glow, np.float32)[line, None], 4, 1) * 2.2
    g[line, 12:] = 0
    return mesh(name, V.reshape(-1, 3), F, mats, False, np.repeat(mi, 14), dict(glow=g.ravel()), me)


# ---------------------------------------------------------------------------------------------- the queen's shell field and shards
def field():
    """0..1 per vertex: the order in which her shell breaks off: crown first, in plates"""
    from scipy.ndimage import map_coordinates
    from scipy.spatial import cKDTree
    V, NN, F = ply("queen")
    r = np.random.default_rng(12)
    c = V[r.choice(len(V), 420, replace=False)]
    G = r.normal(0, 1, (24, 24, 24)).astype(np.float32)
    w = np.stack([map_coordinates(G, (V * 9 + 7.7 * i + 40).T, order=1, mode="grid-wrap") for i in range(3)], -1) * .028
    _, i = cKDTree(c).query(V + w)
    z = V[:, 2] / V[:, 2].max()
    jag = r.random(420)
    f = .60 * (1 - c[i, 2] / V[:, 2].max()) + .40 * jag[i]
    f = f + .03 * map_coordinates(G, (V * 30 + 3).T, order=1, mode="grid-wrap")
    return np.clip((f - .02) / .96, .004, 1.0).astype(np.float32)


class Queen:
    def __init__(s, M):
        V, NN, F = ply("queen")
        s.f = field()
        s.shell = obj("shell", mesh("shell", V, F, [M["shell"]], attrs=dict(field=s.f)))
        s.core = obj("core", mesh("core", V - NN * .017, F, [M["core"]], attrs=dict(field=s.f)))
        r = np.random.default_rng(8)
        tri = V[F]
        a = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        k = r.choice(len(F), 11000, p=a / a.sum())
        s.p0, s.n0, s.when = tri[k].mean(1), NN[F[k, 0]], s.f[F[k, 0]]
        s.size = np.minimum(.0036 * (1 + r.pareto(2.1, len(k))), .021)
        s.r = r.normal(0, 1, (len(k), 8))
        t = r.normal(0, 1, (len(k), 6, 3))
        t *= np.array([1.0, .8, .22])                   # flat splinters
        q = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
        base = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, .28], [0, 0, -.28]], float)
        s.form = base[None] * (1 + .9 * r.random((len(k), 6, 1))) + .24 * t
        s.tri = q
        s.sh = obj("shards", mesh("shards", np.zeros((3, 3)), [[0, 1, 2]], [M["shard"]]))
        s.M = M

    def set(s, loc, gone, life, age, wind, melt=-1.0, thin=1.0):
        """gone 0..1: how much of the shell is off;  age(field) -> beats since a plate with that field value came loose (< 0: still on)
        wind(beats) -> how far she has moved on since (3-vector per shard)"""
        value("gone", gone)
        value("life", life)
        value("melt", melt)
        s.shell.location = s.core.location = loc
        s.shell.hide_render = bool(gone >= 1)
        s.core.hide_render = bool(life <= 0)
        a = age(s.when)
        on = (a > 0) & (a < 9)
        if not on.any():
            s.sh.hide_render = True
            return
        s.sh.hide_render = False
        a, r = a[on], s.r[on]
        q = a[:, None]
        sw = np.stack([np.sin(q[:, 0] * 1.1 + r[:, 0] * 3), np.cos(q[:, 0] * .9 + r[:, 1] * 3), np.sin(q[:, 0] * .8 + r[:, 2] * 3)], -1)
        p = s.p0[on] + s.n0[on] * (.05 * np.minimum(q, .6) + (.10 + .16 * np.abs(r[:, 3:4])) * (1 - np.exp(-q * .8))) + sw * .05 * q ** .8 + np.stack([.05 * r[:, 4] * q[:, 0], -.10 * np.abs(r[:, 5]) * q[:, 0], (.10 + .10 * r[:, 6]) * q[:, 0]], -1)
        p = p + np.asarray(loc) - wind(a)
        few = np.exp(-a / 3.2) > np.abs(r[:, 6]) % 1        # they burn up on the way
        th = r[:, 7] + q[:, 0] * (1.5 + r[:, 5])
        ax = r[:, :3] / np.linalg.norm(r[:, :3], axis=1, keepdims=True)
        v = s.form[on] * (s.size[on] * few * thin * np.clip(1.1 - a / 7, .2, 1))[:, None, None]
        c, si = np.cos(th)[:, None, None], np.sin(th)[:, None, None]
        v = v * c + np.cross(ax[:, None], v) * si + ax[:, None] * (v * ax[:, None]).sum(-1, keepdims=True) * (1 - c)
        V = v + p[:, None]
        F = (s.tri[None] + np.arange(len(V))[:, None, None] * 6).reshape(-1, 3)
        hot = np.exp(-a / .5) * .8 * (s.r[on][:, 6] > -.4) + .30 * (s.size[on] < .010) * np.exp(-a / 5)
        mesh("shards", V.reshape(-1, 3), F, [s.M["shard"]], False, None, dict(hot=np.repeat(hot, 6)), s.sh.data)
        s.pts = p


# ---------------------------------------------------------------------------------------------- scene
def aim(o, frm, to, roll=0.0):
    q = (Vector(to) - Vector(frm)).to_track_quat("-Z", "Y")
    o.matrix_world = Matrix.Translation(Vector(frm)) @ q.to_matrix().to_4x4() @ Matrix.Rotation(roll, 4, "Z")


def light(name, kind, col, e, size=1.0, size_y=None, spread=None):
    d = bpy.data.lights.new(name, kind)
    d.color, d.energy = col, e
    if kind == "AREA":
        d.shape = "RECTANGLE" if size_y else "DISK"
        d.size = size
        if size_y:
            d.size_y = size_y
        if spread:
            d.spread = math.radians(spread)
    elif kind != "SUN":
        d.shadow_soft_size = size
    o = bpy.data.objects.new(name, d)
    bpy.context.scene.collection.objects.link(o)
    return o


def reset(w, h, spp, threads):
    import space
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = w, h, 100
    s.render.film_transparent = True
    s.render.threads_mode, s.render.threads = "FIXED", threads
    s.render.use_persistent_data = True
    c = s.cycles
    c.device, c.samples, c.use_adaptive_sampling, c.adaptive_threshold = "CPU", spp, True, .03
    c.use_light_tree = False                            # few lamps: choosing them one by one costs more than it brings
    c.use_denoising, c.denoiser = True, "OPENIMAGEDENOISE"
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces = 5, 2, 4, 2, 32
    c.sample_clamp_indirect, c.blur_glossy, c.caustics_reflective, c.caustics_refractive = 4.0, .6, False, False
    s.view_settings.view_transform = "Raw"
    im = s.render.image_settings
    im.media_type = "MULTI_LAYER_IMAGE"
    im.file_format, im.color_mode, im.color_depth = "OPEN_EXR_MULTILAYER", "RGBA", "16"
    s.view_layers[0].use_pass_z = True
    w_ = bpy.data.worlds.new("w")
    s.world = w_
    w_.use_nodes = True
    t = w_.node_tree
    a = space.light()
    img = bpy.data.images.new("sky", a.shape[1], a.shape[0], float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(np.concatenate([a, np.ones((*a.shape[:2], 1), np.float32)], -1).ravel())
    e = t.nodes.new("ShaderNodeTexEnvironment")
    e.image = img
    bg = next(n for n in t.nodes if n.type == "BACKGROUND")
    t.links.new(e.outputs[0], bg.inputs[0])
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    s.collection.objects.link(cam)
    s.camera = cam
    cam.data.sensor_fit = "VERTICAL"
    cam.data.clip_end = 400
    return cam, bg.inputs[1]


class World:
    def __init__(s, w, h, spp, threads=2):
        s.cam, s.sky = reset(w, h, spp, threads)
        s.M = materials()
        s.q = Queen(s.M)
        s.tiles = obj("tiles", bpy.data.meshes.new("tiles"))
        s.data = {}
        q, n = np.linspace(0, 2 * np.pi, 256, endpoint=False), 10
        V = np.concatenate([np.stack([np.cos(q), np.sin(q), 0 * q + z], -1) for z in np.linspace(0, 1, n)])
        i, j = np.meshgrid(np.arange(n - 1), np.arange(256), indexing="ij")
        F = np.stack([i * 256 + j, i * 256 + (j + 1) % 256, (i + 1) * 256 + (j + 1) % 256, (i + 1) * 256 + j], -1).reshape(-1, 4)
        s.ring = obj("wave", mesh("wave", V, F, [s.M["wave"]]))
        s.ring.visible_shadow = False
        s.ring.hide_render = True
        for k, n in KIND.items():
            V, NN, F = ply(n)
            for c, m in (("w", "white"), ("b", "black")):
                s.data[c + k] = mesh(c + k, V, F, [s.M[m]])
        V, NN, F = ply("bishop")
        s.data["heir"] = mesh("heir", V, F, [s.M["heir"]])
        r = np.random.default_rng(2)
        a, c = r.choice(len(s.q.f), 6000), r.choice(len(V), 6000)
        np.savez(P.BUILD / "burst.npz", q=ply("queen")[0][a], n=ply("queen")[1][a], f=s.q.f[a], b=V[c])
        s.pool = []
        s.L = {n: light(n, *a) for n, a in dict(
            back=("AREA", (1.0, .93, .80), 0, 2.2, 1.0, 100), rl=("AREA", (.62, 1.0, .82), 0, .8, 3.0), rr=("AREA", (1.0, .86, .62), 0, .8, 3.0), top=("SPOT", (1.0, .95, .86), 0, .25),
            fill=("AREA", (.86, .95, 1.0), 0, 1.6), abyss=("AREA", (.10, 1.0, .55), 0, 12), spot2=("SPOT", (1.0, .80, .45), 0, .2), her=("POINT", (1.0, .78, .40), 0, .25),
            sun1=("SUN", (1.0, .80, .50), 0), sun2=("SUN", (.30, 1.0, .68), 0)).items()}
        for n in ("sun1", "sun2"):
            s.L[n].data.angle = math.radians(5)
        s.L["her"].visible_glossy = False
        s.L["abyss"].visible_glossy = False

    def lamp(s, n, frm, to, e, spot=None):
        o = s.L[n]
        aim(o, frm, to)
        o.data.energy = e
        o.hide_render = bool(e <= 0)
        if spot:
            o.data.spot_size, o.data.spot_blend = math.radians(spot), .9

    def pieces(s, items, moving=None):
        """items: (key like 'wq', (x, y, z), turn);  moving = (index, place half a shutter before, place after): that one is blurred by its motion"""
        sc = bpy.context.scene
        sc.render.use_motion_blur = moving is not None
        sc.render.motion_blur_shutter = .55
        while len(s.pool) < len(items):
            s.pool.append(obj("pc%d" % len(s.pool), s.data["wp"]))
        for o in s.pool:
            o.hide_render = True
            o.animation_data_clear()
        for o, (k, loc, turn) in zip(s.pool, items):
            o.data, o.location, o.rotation_euler, o.hide_render = s.data[k], loc, (0, 0, turn), False
        if moving:
            o = s.pool[moving[0]]
            for fr, q in ((0, moving[1]), (2, moving[2])):
                o.location = q
                o.keyframe_insert("location", frame=fr)
            sc.frame_set(1)

    def camera(s, frm, to, vfov, roll=0.0, focus=None, fstop=None):
        aim(s.cam, frm, to, roll)
        d = s.cam.data
        d.angle = math.radians(vfov)
        d.dof.use_dof = focus is not None
        if focus is not None:
            d.dof.focus_distance = (Vector(focus) - Vector(frm)).length
            d.dof.aperture_fstop = fstop
        s.view = dict(M=np.array(s.cam.matrix_world), vfov=vfov, focus=d.dof.focus_distance if focus is not None else 0)

    def straight(s, frm, to, up, vfov, focus, fstop):
        """camera with a given upward direction (for the view from straight above)"""
        f = (Vector(to) - Vector(frm)).normalized()
        r = f.cross(Vector(up)).normalized()
        s.camera(frm, to, vfov, 0, focus, fstop)
        u = r.cross(f)
        s.cam.matrix_world = Matrix(((r.x, u.x, -f.x, frm[0]), (r.y, u.y, -f.y, frm[1]), (r.z, u.z, -f.z, frm[2]), (0, 0, 0, 1)))
        s.view["M"] = np.array(s.cam.matrix_world)

    def shoot(s, path):
        bpy.context.view_layer.update()
        sc = bpy.context.scene
        sc.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        np.savez(str(path)[:-4] + "_cam.npz", **s.view, **s.extra)
