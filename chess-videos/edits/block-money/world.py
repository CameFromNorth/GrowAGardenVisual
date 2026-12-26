"""The voxel world in Blender (bpy, Cycles on the CPU): materials, statues, the floating board, gold, landscapes, light, camera.

Board frame: x = files (a -3.5 ... h 3.5), y = ranks (1 -3.5 ... 8 3.5), z up, the squares are at z = 0, one square = 1."""
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

import lands as L
import voxels as X

V3 = lambda *a: np.array(a, float)


# ---- helpers ---------------------------------------------------------------------------------------------------------------
def mesh(name, V, tone, rnd, mats, slot=None, uv=None):
    """quads with four vertices of their own; tone = colour per face, uv = position on the cube face"""
    n = len(V) // 4
    me = bpy.data.meshes.new(name)
    me.vertices.add(n * 4)
    me.vertices.foreach_set("co", np.asarray(V, np.float32).ravel())
    me.loops.add(n * 4)
    me.loops.foreach_set("vertex_index", np.arange(n * 4, dtype=np.int32))
    me.polygons.add(n)
    me.polygons.foreach_set("loop_start", np.arange(n, dtype=np.int32) * 4)
    if uv is None:
        uv = np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32), (n, 1))
    a = me.attributes.new("q", "FLOAT_VECTOR", "POINT")
    a.data.foreach_set("vector", np.c_[uv, np.repeat(rnd, 4)].astype(np.float32).ravel())
    if tone is not None:
        a = me.attributes.new("tone", "FLOAT_COLOR", "POINT")
        a.data.foreach_set("color", np.c_[np.repeat(np.asarray(tone, np.float32), 4, 0), np.ones(n * 4, np.float32)].ravel())
    for m in mats:
        me.materials.append(m)
    if slot is not None:
        me.polygons.foreach_set("material_index", np.asarray(slot, np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.zeros(n, bool))
    return me


def obj(name, me, loc=(0, 0, 0), parent=None):
    o = bpy.data.objects.new(name, me)
    o.location = loc
    bpy.context.scene.collection.objects.link(o)
    if parent:
        o.parent = parent
    return o


class Nodes:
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
        else:
            try:
                sock.default_value = v
            except (TypeError, ValueError):
                sock.default_value = (*v, 1.0)

    def m(s, op, a, b=0.0, c=0.0):
        nd = s.t.nodes.new("ShaderNodeMath")
        nd.operation = op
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

    def out(s, surf):
        nd = s.t.nodes.new("ShaderNodeOutputMaterial")
        s.t.links.new(surf, nd.inputs[0])
        return s.mat


def set_value(mat, name, v):
    bpy.data.materials[mat].node_tree.nodes[name].outputs[0].default_value = v


# ---- materials -------------------------------------------------------------------------------------------------------------
def block(name, col=None, rough=.6, spec=.4, coat=0.0, size=1 / 24, vary=.20, grain=.10, scale=9.0, edge=.10, bump=.55, metal=0.0, back=False, glow=None, power=0.0, sheen=0.0):
    """cubes of a real material: rounded edges, dark joints, every cube a little different, fine grain"""
    N = Nodes(name)
    q = N.n("ShaderNodeAttribute", 1, dict(attribute_name="q"))
    s = N.n("ShaderNodeSeparateXYZ", None, i0=q)
    u, v, r = s.outputs
    e = N.m("MINIMUM", N.m("MINIMUM", u, N.m("SUBTRACT", 1.0, u)), N.m("MINIMUM", v, N.m("SUBTRACT", 1.0, v)))
    h = N.smooth(e, 0.0, edge)
    if col is None:
        c = N.n("ShaderNodeAttribute", 0, dict(attribute_name="tone"))
    else:
        c = N.n("ShaderNodeRGB")
        c.default_value = (*col, 1)
    k = N.m("ADD", 1 - vary / 2, N.m("MULTIPLY", r, vary))
    if grain:
        pos = N.n("ShaderNodeTexCoord", 3)
        no = N.n("ShaderNodeTexNoise", 0, dict(noise_dimensions="3D"), Vector=pos, Scale=scale / size, Detail=2.0, Roughness=.6)
        k = N.m("MULTIPLY", k, N.m("ADD", 1 - grain, N.m("MULTIPLY", no, 2 * grain)))
    k = N.m("MULTIPLY", k, N.m("ADD", .62, N.m("MULTIPLY", h, .38)))
    c = N.n("ShaderNodeVectorMath", 0, dict(operation="SCALE"), i0=c, Scale=k)
    nrm = N.n("ShaderNodeBump", 0, None, Height=h, Strength=bump, Distance=size * .11)
    kw = dict(Base_Color=c, Roughness=rough, Metallic=metal, Normal=nrm, Coat_Weight=coat, Coat_Roughness=.12, Specular_IOR_Level=spec)
    if glow is not None:
        kw |= dict(Emission_Color=(*glow, 1), Emission_Strength=N.m("MULTIPLY", N.value("glow", power), N.m("ADD", .75, N.m("MULTIPLY", h, .25))))
    b = N.n("ShaderNodeBsdfPrincipled", **kw)
    if back:                                            # leaves let the light through
        t = N.n("ShaderNodeBsdfTranslucent", 0, None, Color=c)
        b = N.n("ShaderNodeMixShader", 0, None, i0=back, i1=b, i2=t)
    return N.out(b)


TURQ, EMBER = (.03, .80, .72), (1.0, .20, .015)
MAT = {}


def materials():
    MAT["w"] = block("ivory", (.87, .815, .70), rough=.42, coat=.30, vary=.14, grain=.04)
    MAT["wt"] = block("ivory_trim", (.015, .33, .32), rough=.35, coat=.3)
    MAT["wg"] = block("turquoise", (.02, .20, .19), rough=.3, glow=TURQ, power=5.0, grain=0)
    MAT["b"] = block("basalt", (.022, .021, .024), rough=.36, spec=.55, coat=.35, vary=.55, grain=.15)
    MAT["bt"] = block("basalt_trim", (.10, .030, .012), rough=.35, coat=.3, vary=.4)
    MAT["bg"] = block("ember", (.22, .03, .004), rough=.35, glow=EMBER, power=7.0, grain=0)
    MAT["tile"] = block("tile", None, rough=.55, size=.25, vary=.15, grain=.12, scale=3.0, edge=.055, bump=.5, coat=.05)
    MAT["rock"] = block("rock", None, rough=.8, size=.5, vary=.35, grain=.22, scale=2.5, edge=.07, bump=.7)
    MAT["land"] = block("land", None, rough=.85, spec=.25, size=1.0, vary=.22, grain=.20, scale=3.0, edge=.05, bump=.6)
    MAT["leaf"] = block("leaf", None, rough=.75, spec=.25, size=.5, vary=.45, grain=0, edge=.09, bump=.5, back=.38)
    MAT["blade"] = block("blade", None, rough=.7, spec=.2, size=.1, vary=.5, grain=0, edge=.02, bump=0, back=.45)
    MAT["gold"] = gold()
    MAT["lamp"] = block("lamp", (.5, .3, .1), rough=.4, glow=(1.0, .50, .16), power=14.0, grain=0)
    MAT["mark"] = block("mark", (.04, .30, .28), rough=.4, size=.25, edge=.055, glow=TURQ, power=.55, grain=0)
    MAT["markk"] = block("markk", (.30, .05, .01), rough=.4, size=.25, edge=.055, glow=EMBER, power=.9, grain=0)
    MAT["water"] = water()
    MAT["lava"] = lava()


def gold():
    N = Nodes("gold")
    inf = N.n("ShaderNodeObjectInfo", None)
    r = inf.outputs["Random"]
    c = N.mix(r, (1.0, .56, .11, 1), (1.0, .70, .24, 1))
    pos = N.n("ShaderNodeTexCoord", 3)
    no = N.n("ShaderNodeTexNoise", 0, None, Vector=pos, Scale=14.0, Detail=3.0)
    rough = N.m("ADD", N.m("MULTIPLY", no, .22), N.m("ADD", .12, N.m("MULTIPLY", r, .10)))
    b = N.n("ShaderNodeBsdfPrincipled", Base_Color=c, Roughness=rough, Metallic=1.0, Normal=N.n("ShaderNodeBump", 0, None, Height=no, Strength=.10, Distance=.02))
    return N.out(b)


def lava():
    N = Nodes("lava")
    pos = N.n("ShaderNodeNewGeometry", 0)
    a = N.n("ShaderNodeTexNoise", 0, None, Vector=pos, Scale=.35, Detail=4.0, Roughness=.6)
    k = N.smooth(a, .42, .62)
    c = N.mix(k, (.05, .004, .002, 1), (1.0, .16, .02, 1))
    b = N.n("ShaderNodeEmission", 0, None, Color=c, Strength=N.m("ADD", .05, N.m("MULTIPLY", k, .45)))
    return N.out(b)


def water():
    N = Nodes("water")
    pos = N.n("ShaderNodeNewGeometry", 0)
    pos = N.n("ShaderNodeVectorMath", 0, dict(operation="MULTIPLY"), i0=pos, i1=(1.0, .8, 1.0))
    a = N.n("ShaderNodeTexNoise", 0, None, Vector=pos, Scale=.55, Detail=3.0, Roughness=.55, Distortion=.4)
    nrm = N.n("ShaderNodeBump", 0, None, Height=a, Strength=.32, Distance=.35)
    deep = N.n("ShaderNodeRGB")
    deep.node.name = "deep"
    deep.default_value = (.008, .05, .06, 1)
    b = N.n("ShaderNodeBsdfPrincipled", Base_Color=deep, Roughness=.045, IOR=1.33, Specular_IOR_Level=.6, Normal=nrm)
    return N.out(b)


# ---- statues ---------------------------------------------------------------------------------------------------------------
LIB = {}


def statues():
    for k, f in X.PIECES.items():
        g = f()
        V, M, Q = X.surface(g, ord(k), bottom=False)
        V = (V - [X.S / 2, X.S / 2, 0]) / X.C
        for side in "wb":
            LIB[k, side] = mesh(f"{k}_{side}", V, None, Q, [MAT[side], MAT[side + "g"], MAT[side + "t"]], M - 1)


SCALE = 1.20


def statue(letter, square=None, root=None, name=None):
    o = obj(name or f"{letter}_{square}", LIB[letter.lower(), "w" if letter.isupper() else "b"], (0, 0, 0), root)
    if square:
        o.location = (ord(square[0]) - 97 - 3.5, int(square[1]) - 4.5, 0)
    if letter in "Nn":
        o.rotation_euler = (0, 0, 0 if letter == "N" else 0)
    return o


# ---- the board -------------------------------------------------------------------------------------------------------------
LIGHT_SQ, DARK_SQ = V3(.47, .415, .32), V3(.060, .115, .125)
TERR = (4.55, 7.55)                                     # the terrace behind the eighth rank, where the gold falls


def quads_box(lo, hi, faces=range(6)):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.concatenate([lo + np.array(X.FACES[i][1]) * (hi - lo) for i in faces])


def board(root, light=1.0):
    r = np.random.default_rng(4)
    V, T, Q = [], [], []
    n = 4
    for i in range(8 * n):                               # the squares
        for j in range(8 * n):
            x, y = -4 + i / n, -4 + j / n
            V.append(quads_box((x, y, -.25), (x + 1 / n, y + 1 / n, 0), [0, 1, 2, 3, 4]))
            c = LIGHT_SQ * light if (i // n + j // n) % 2 else DARK_SQ
            T += [c * r.uniform(.93, 1.07) * (1 + r.normal(0, .02, 3))] * 5
    global TILES
    TILES = np.concatenate(V)
    obj("squares", mesh("squares", TILES, np.array(T), np.repeat(r.random(len(T) // 5), 5), [MAT["tile"]]), parent=root)
    # rim, walls and the rock underneath: a grid of half squares
    s, m = .5, 26
    g = np.zeros((m, 34, 16), np.int8)                   # x -6.5..6.5, y -6.5..10.5, z -7.5..+.5
    ox, oy, oz = -6.5, -6.5, -7.5
    xs, ys, zs = (np.arange(k) * s + o0 + s / 2 for k, o0 in zip(g.shape, (ox, oy, oz)))
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    inb = (np.abs(XX) < 4) & (np.abs(YY) < 4)
    deck = (np.abs(XX) < 4.5) & (YY > -4.5) & (YY < TERR[1] + .5)
    for k, z in enumerate(zs):
        if z > 0:                                        # low wall round the terrace
            g[(YY > 4) & deck & ((np.abs(XX) > 4) | (YY > TERR[1])), k] = 2
        elif z > -1.6:
            g[deck, k] = 1 if z > -.5 else 3
        else:
            t = (-1.5 - z) / 6
            wob = .55 * np.sin(XX * 1.7 + z) + .5 * np.cos(YY * 1.3 + 2 * z) + r.uniform(-.5, .5, XX.shape)
            e = np.maximum(np.abs(XX) / 4.4, np.abs(YY - 1.5) / 6.0)
            g[(e < (1 - t ** .8 * .95) + .09 * wob), k] = 4 if z > -2.2 else 5
    g[inb, 14] = 6                                       # under the squares
    V, M, Q = X.surface(g, 3)
    mid = V.reshape(-1, 4, 3).mean(1)
    V = V * s + [ox, oy, oz]
    rim = np.array([(0, 0, 0), (.15, .125, .11), (.17, .14, .12), (.23, .20, .17), (.16, .135, .11), (.12, .11, .105), (.05, .05, .05)])
    drop = (M == 6)
    keep = ~drop
    V = V.reshape(-1, 4, 3)[keep].reshape(-1, 3)
    M, Q = M[keep], Q[keep]
    top = V.reshape(-1, 4, 3)
    V[:, 2] = np.where(np.abs(V[:, 2]) < 1e-6, .0, V[:, 2])
    obj("rock", mesh("rock", V, rim[M] * r.uniform(.8, 1.2, (len(M), 1)), Q, [MAT["rock"]]), parent=root)
    # four lamps on the corners of the terrace and of the board
    for x, y, z in ((-4.25, 4.25, .5), (4.25, 4.25, .5), (-4.25, -4.25, 0), (4.25, -4.25, 0)):
        lamp(root, (x, y, z), .8 if y > 0 else .55)


TILES = None


def ring(x, y, c, t):
    """height of the shock wave that runs through the ground from c, t seconds after the blow"""
    r = np.hypot(x - c[0], y - c[1])
    return np.where(r < .7, 0, .40 * np.exp(-r / 4.5) * np.exp(-((r - .5 - 5.2 * t) / .62) ** 2)) if 0 <= t < 1.4 else np.zeros_like(r)


def shake(c, t):
    q = TILES.reshape(-1, 20, 3)
    m = q.mean(1)
    v = (q + (ring(m[:, 0], m[:, 1], c, t)[:, None, None] * np.array([0, 0, 1]))).reshape(-1, 3)
    me = bpy.data.meshes["squares"]
    me.vertices.foreach_set("co", v.astype(np.float32).ravel())
    me.update()


def lamp(root, p, k=1.0):
    """our own lantern: a dark post, a light cube in a cage of four bars, a flat hat"""
    V, S = [], []

    def add(lo, hi, s):
        q = quads_box(V3(*lo) * k, V3(*hi) * k)
        V.append(q)
        S.extend([s] * 6)
    add((-.17, -.17, 0), (.17, .17, .10), 0)
    add((-.06, -.06, .10), (.06, .06, .42), 0)
    add((-.17, -.17, .42), (.17, .17, .48), 0)
    add((-.115, -.115, .48), (.115, .115, .74), 1)
    for a in (-1, 1):
        for b in (-1, 1):
            add((a * .15 - .02, b * .15 - .02, .48), (a * .15 + .02, b * .15 + .02, .74), 0)
    add((-.20, -.20, .74), (.20, .20, .80), 0)
    add((-.10, -.10, .80), (.10, .10, .88), 0)
    n = len(S)
    me = bpy.data.meshes.get(f"lamp{k}") or mesh(f"lamp{k}", np.concatenate(V), None, np.full(n, .5), [MAT["bt"], MAT["lamp"]], S)
    return obj("lamp", me, p, root)


# ---- gold ------------------------------------------------------------------------------------------------------------------
G = .25


def gold_mesh():
    """a cube with chamfered edges"""
    if "goldcube" in bpy.data.meshes:
        return bpy.data.meshes["goldcube"]
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=G)
    bmesh.ops.bevel(bm, geom=bm.edges[:], offset=G * .085, segments=2, affect="EDGES", profile=.6)
    me = bpy.data.meshes.new("goldcube")
    bm.to_mesh(me)
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.materials.append(MAT["gold"])
    return me


def mountain(root, n=5200, c=(1.9, 9.4), rad=6.4, h=5.4, seed=5):
    """the picture after the game: more gold than anybody needs (only the skin of the heap, the blocks underneath are never seen)"""
    r = np.random.default_rng(seed)
    V = []
    a = np.sqrt(r.random(n)) * rad
    t = r.uniform(0, 2 * np.pi, n)
    x, y = c[0] + a * np.cos(t), c[1] + a * np.sin(t) * .8
    z = h * np.clip(1 - a / rad, 0, 1) ** 1.12 + .25 * np.sin(x * 2.1) * np.cos(y * 1.7) + r.uniform(-.22, .10, n)
    m = y > 4.75
    q = r.normal(0, 1, (n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    me = gold_mesh()
    for i in np.flatnonzero(m):
        o = obj("mount", me, (x[i], y[i], max(z[i], .1)), root)
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = q[i]


# ---- landscape -------------------------------------------------------------------------------------------------------------
def instances(name, me, P, scale, turn, mat=None):
    """one object on many small faces: cheap real instances"""
    P, scale, turn = np.asarray(P, float), np.asarray(scale, float), np.asarray(turn, float)
    c, s = np.cos(turn), np.sin(turn)
    h = np.sqrt(1.0) / 2 * scale
    q = np.stack([np.stack([P[:, 0] + c * a * h - s * b * h, P[:, 1] + s * a * h + c * b * h, P[:, 2]], 1) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], 1)
    m = bpy.data.meshes.new(name + "_f")
    m.from_pydata(q.reshape(-1, 3).tolist(), [], np.arange(len(P) * 4).reshape(-1, 4).tolist())
    host = obj(name + "_host", m)
    host.instance_type, host.use_instance_faces_scale = "FACES", True
    host.show_instancer_for_render = False
    child = obj(name, me)
    child.parent = host
    return host


def land(kind):
    d = L.build(kind)
    root = []
    for i, (V, tone, rnd, uv, mat) in enumerate(d["mesh"]):
        root.append(obj(f"land{i}", mesh(f"land{i}", V, tone, rnd, [MAT[mat]], uv=uv)))
    for i, (V, tone, rnd, uv, mat, P, sc, turn) in enumerate(d["inst"]):
        root.append(instances(f"inst{i}", mesh(f"im{i}", V, tone, rnd, [MAT[mat]], uv=uv), P, sc, turn))
    if d.get("water") is not None:
        z, col = d["water"]
        me = bpy.data.meshes.new("water")
        me.from_pydata([(-900, -200, z), (900, -200, z), (900, 1500, z), (-900, 1500, z)], [], [(0, 1, 2, 3)])
        me.materials.append(MAT["lava" if kind == "red" else "water"])
        MAT["water"].node_tree.nodes["deep"].outputs[0].default_value = (*col, 1)
        root.append(obj("water", me))
    for p, k in d.get("lamps", []):
        root.append(lamp(None, p, k))
    return [o for r in root for o in (r, *r.children)]


# ---- light, camera, render -------------------------------------------------------------------------------------------------
def env(img, strength=1.0):
    """light of the sky: an equirectangular picture (numpy, linear), invisible for the camera because the film is transparent"""
    w = bpy.context.scene.world or bpy.data.worlds.new("w")
    bpy.context.scene.world = w
    w.use_nodes = True
    N = Nodes("w", w.node_tree)
    h, wd = img.shape[:2]
    im = bpy.data.images.new("sky", wd, h, float_buffer=True, alpha=False)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(np.dstack([img[::-1], np.ones((h, wd))]).astype(np.float32).ravel())
    t = N.n("ShaderNodeTexEnvironment", 0, dict(image=im, interpolation="Linear"))
    b = N.n("ShaderNodeBackground", 0, None, Color=t, Strength=strength)
    o = N.t.nodes.new("ShaderNodeOutputWorld")
    N.t.links.new(b, o.inputs[0])


def sun(d, power, col, angle=1.0):
    l = bpy.data.lights.new("sun", "SUN")
    l.energy, l.color, l.angle = power, col, math.radians(angle)
    o = bpy.data.objects.new("sun", l)
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector(d).to_track_quat("Z", "Y")
    bpy.context.scene.collection.objects.link(o)
    return o


def area(loc, target, size, power, col):
    l = bpy.data.lights.new("area", "AREA")
    l.shape, l.size, l.size_y, l.energy, l.color = "RECTANGLE", size[0], size[1], power, col
    o = bpy.data.objects.new("area", l)
    o.location = loc
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y")
    bpy.context.scene.collection.objects.link(o)
    return o


def point(loc, power, col, r=.08):
    l = bpy.data.lights.new("pt", "POINT")
    l.energy, l.color, l.shadow_soft_size = power, col, r
    o = bpy.data.objects.new("pt", l)
    o.location = loc
    bpy.context.scene.collection.objects.link(o)
    return o


def camera(M, f, fstop=0.0, focus=10.0):
    """M = camera matrix (world), f = focal length in px at 1080 px width, fstop = radius of the aperture in squares"""
    sc = bpy.context.scene
    c = sc.camera
    if c is None:
        c = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        sc.collection.objects.link(c)
        sc.camera = c
        c.rotation_mode = "QUATERNION"
    d = c.data
    d.sensor_fit, d.sensor_width = "HORIZONTAL", 36
    d.lens = 36 * f / 1080
    d.clip_start, d.clip_end = .02, 3000
    c.matrix_world = Matrix(M.tolist())
    d.dof.use_dof = fstop > 0
    if fstop > 0:
        d.dof.aperture_fstop = d.lens / 1000 / (2 * fstop)
        d.dof.focus_distance = focus
    return c


def setup(w, h, spp, threads=1, noise=.03):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    import addon_utils
    addon_utils.enable("cycles")
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
    sc.render.fps = 30
    sc.render.threads_mode, sc.render.threads = "FIXED", threads
    sc.render.film_transparent = True
    c = sc.cycles
    c.device, c.samples, c.use_adaptive_sampling, c.adaptive_threshold = "CPU", spp, True, noise
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces = 4, 2, 3, 2, 8
    c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_indirect, c.sample_clamp_direct, c.blur_glossy = 4.0, 0.0, .5
    c.use_light_tree = True
    c.use_denoising, c.denoiser, c.denoising_input_passes, c.denoising_prefilter = True, "OPENIMAGEDENOISE", "RGB_ALBEDO_NORMAL", "ACCURATE"
    sc.render.use_persistent_data = True
    sc.view_layers[0].use_pass_z = True
    sc.view_settings.view_transform = "Raw"
    return sc


def render(path):
    sc = bpy.context.scene
    s = sc.render.image_settings
    if hasattr(s, "media_type"):
        s.media_type = "MULTI_LAYER_IMAGE"
    s.file_format, s.color_depth, s.exr_codec = "OPEN_EXR_MULTILAYER", "16", "ZIP"
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def look(loc, target, roll=0.0):
    q = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y") @ Quaternion((0, 0, 1), math.radians(roll))
    return np.array(Matrix.Translation(Vector(loc)) @ q.to_matrix().to_4x4())
