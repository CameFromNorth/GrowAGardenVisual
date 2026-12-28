"""Board, pieces, the rook in his cloak, light (Blender as bpy, Cycles)."""
import math
import os

import bpy
import numpy as np
from mathutils import Matrix, Vector

import kit as K
import plan3d as P
import strands3d as S

MESH = P.ROOT / "build/edits/two-queens/mesh"             # our own Staunton set
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
SXY, SZ, HZ = .96, .80, 1.22                              # the set; the height of our rook
threads = lambda: int(os.environ.get("THREADS", "2"))
MAT = {}


# ---- materials ----------------------------------------------------------------------------------------------------------------
def materials():
    pr = lambda N, **k: N.n("ShaderNodeBsdfPrincipled", **k)
    obj = lambda N: N.n("ShaderNodeTexCoord", "Object")

    def bone(name, a, b, rough):
        N = K.Nodes(name)
        g = N.noise(N.n("ShaderNodeMapping", 0, Vector=obj(N), Scale=(22, 22, 3.0)), 1.0, 2, .6)
        c = N.mix(N.step(g, .35, .7), (*a, 1), (*b, 1))
        MAT[name] = N.out(pr(N, Base_Color=c, Roughness=N.m("MULTIPLY_ADD", g, .14, rough - .07), Coat_Weight=.5, Coat_Roughness=.12))
    bone("ivory", (.76, .755, .745), (.71, .705, .69), .30)
    bone("black", (.010, .010, .011), (.018, .018, .019), .22)

    # lacquered wood: the grain comes from a picture (grain.py), one for the whole board
    img = {k: bpy.data.images.load(str(P.BUILD / f"tex/{k}.png")) for k in ("grain", "wear")}
    for i in img.values():
        i.colorspace_settings.name = "Non-Color"

    def wood(name, a, b, rough, coat, size=8.8):
        N = K.Nodes(name)
        p = N.n("ShaderNodeMapping", 0, Vector=N.n("ShaderNodeNewGeometry", "Position"), Location=(.5, .5, 0), Scale=(1 / size, 1 / size, 1))
        g, w = (N.n("ShaderNodeTexImage", 0, Vector=p, sets=None) for _ in range(2))
        for q, k in ((g, "grain"), (w, "wear")):
            q.node.image = img[k]
        c = N.mix(g, (*a, 1), (*b, 1))
        MAT[name] = N.out(pr(N, Base_Color=c, Roughness=N.m("MULTIPLY_ADD", w, .20, rough - .10), Coat_Weight=coat, Coat_Roughness=N.m("MULTIPLY_ADD", w, .16, .03),
                             Normal=N.n("ShaderNodeBump", Strength=.12, Distance=.004, Height=g)))
    wood("light", (.36, .36, .365), (.52, .52, .525), .36, .45)
    wood("dark", (.036, .036, .038), (.070, .070, .073), .34, .50)
    wood("frame", (.010, .010, .011), (.018, .018, .019), .26, .6)
    N = K.Nodes("table")
    MAT["table"] = N.out(pr(N, Base_Color=(.008, .008, .009), Roughness=.42))
    N = K.Nodes("curtain")
    MAT["curtain"] = N.out(pr(N, Base_Color=(.020, .020, .022), Roughness=.9, Sheen_Weight=.5, Sheen_Tint=(.5, .5, .5)))

    # gold: worn, engraved a little
    for name, scale in (("gold", 24.0), ("goldh", 11.0)):
        N = K.Nodes(name)
        p = obj(N)
        n, n2 = N.noise(p, scale, 3, .62), 0.0
        c = N.mix(N.step(n, .36, .62), (.62, .36, .11, 1), (.98, .68, .27, 1))
        MAT[name] = N.out(pr(N, Base_Color=c, Metallic=1.0, Roughness=N.m("MULTIPLY_ADD", n, .26, .12), Normal=N.n("ShaderNodeBump", Strength=.16, Distance=.004, Height=n)))

    # the cloak: heavy green velvet, gold band along every edge (uv.x = distance from the edge, uv.y = way along it)
    N = K.Nodes("cloak")
    uv = N.n("ShaderNodeSeparateXYZ", None, Vector=N.n("ShaderNodeUVMap", 0, dict(uv_map="uv")))
    e, l = uv.outputs[0], uv.outputs[1]
    p = obj(N)
    band = N.m("MULTIPLY", N.step(e, .007, .009), N.step(e, .044, .042))
    line = N.m("MULTIPLY", N.step(e, .052, .0535), N.step(e, .0585, .057))
    # a braid of two waves and a row of points inside the band
    x = N.m("DIVIDE", N.m("SUBTRACT", e, .0255), .0165)
    ph = N.m("MULTIPLY", l, 75.0)
    w1 = N.m("ABSOLUTE", N.m("SUBTRACT", x, N.m("MULTIPLY", N.m("SINE", ph), .62)))
    w2 = N.m("ABSOLUTE", N.m("ADD", x, N.m("MULTIPLY", N.m("SINE", ph), .62)))
    braid = N.step(N.m("MINIMUM", w1, w2), .34, .12)
    rim = N.step(N.m("ABSOLUTE", x), .80, .90)
    orn = N.m("MAXIMUM", braid, rim)
    gold = N.m("MAXIMUM", band, line)
    weave = N.noise(p, 210.0, 0)
    soft = N.noise(p, 5.0, 2, .6)
    green = N.mix(N.step(soft, .32, .7), (.0045, .050, .022, 1), (.010, .092, .040, 1))
    velvet = pr(N, Base_Color=green, Roughness=.82, Specular_IOR_Level=.25, Sheen_Weight=.85, Sheen_Roughness=.38, Sheen_Tint=(.22, .95, .48, 1), Normal=N.n("ShaderNodeBump", Strength=.22, Distance=.003, Height=weave))
    gc = N.mix(orn, (.16, .085, .022, 1), (.95, .64, .24, 1))
    metal = pr(N, Base_Color=gc, Metallic=1.0, Roughness=N.m("MULTIPLY_ADD", weave, .25, .20), Normal=N.n("ShaderNodeBump", Strength=.75, Distance=.006, Height=orn))
    MAT["cloak"] = N.out(N.n("ShaderNodeMixShader", i0=gold, i1=velvet, i2=metal))

    # the threads. point attributes: on = light, au = gold
    N = K.Nodes("strand")
    on = N.n("ShaderNodeAttribute", "Fac", dict(attribute_name="on"))
    au = N.n("ShaderNodeAttribute", "Fac", dict(attribute_name="au"))
    face = N.m("SUBTRACT", 1.0, N.n("ShaderNodeLayerWeight", "Facing", Blend=.5))
    col = N.mix(au, (.008, 1.0, .150, 1), (1.6, .82, .15, 1))
    col = N.mix(N.m("MULTIPLY", N.step(on, .9, 2.2), .45), col, (1.0, .78, .30, 1))
    em = N.n("ShaderNodeEmission", Color=col, Strength=N.m("MULTIPLY", N.m("MULTIPLY", on, 1.9), N.m("MULTIPLY_ADD", face, .7, .3)))
    dead = pr(N, Base_Color=(.42, .42, .43), Roughness=.5, Emission_Color=(.5, .5, .5, 1), Emission_Strength=.05)
    MAT["strand"] = N.out(N.n("ShaderNodeAddShader", i0=em, i1=dead))
    MAT["strand"].cycles.emission_sampling = "NONE"

    N = K.Nodes("seat")                                  # soft gold light in the square he sits on
    q = N.n("ShaderNodeSeparateXYZ", None, Vector=N.n("ShaderNodeTexCoord", "Generated"))
    a = [N.m("POWER", N.m("ABSOLUTE", N.m("MULTIPLY_ADD", q.outputs[i], 2.0, -1.0)), 5.0) for i in (0, 1)]
    v = N.n("ShaderNodeValue", None)
    v.name = "k"
    MAT["seat"] = N.out(N.n("ShaderNodeAddShader", i0=N.n("ShaderNodeEmission", Color=(1.0, .62, .20, 1), Strength=N.m("MULTIPLY", N.m("MULTIPLY_ADD", N.m("MAXIMUM", *a), .8, .14), v.outputs[0])), i1=N.n("ShaderNodeBsdfTransparent")))
    MAT["seat"].cycles.emission_sampling = "NONE"


# ---- things -------------------------------------------------------------------------------------------------------------------
_me = {}


def read(kind):
    raw = (MESH / f"{kind}.ply").read_bytes()
    h, d = raw.split(b"end_header\n", 1)
    nv, nf = (int(h.split(k)[1].split()[0]) for k in (b"element vertex", b"element face"))
    V = np.frombuffer(d, "<f4", nv * 6).reshape(-1, 6)[:, :3]
    F = np.frombuffer(d[nv * 24:], np.dtype([("n", "u1"), ("i", "<i4", 3)]), nf)["i"]
    return V, F


def slab(sx, sy, h, bev):
    Q, F = [], []
    prof = [(0, -h), (0, -bev), (.3 * bev, -.3 * bev), (bev, 0)]
    for i, z in prof:
        Q += [(-sx + i, -sy + i, z), (sx - i, -sy + i, z), (sx - i, sy - i, z), (-sx + i, sy - i, z)]
    for k in range(3):
        F += [(4 * k + j, 4 * k + (j + 1) % 4, 4 * k + 4 + (j + 1) % 4, 4 * k + 4 + j) for j in range(4)]
    F.append((12, 13, 14, 15))
    return np.array(Q, float), np.array(F)


def board():
    for c in ("dark", "light"):
        parts = [(lambda V, F: (V + [f - 3.5, r - 3.5, 0], F))(*slab(.4985, .4985, .06, .007)) for f in range(8) for r in range(8) if ((f + r) % 2 == 0) == (c == "dark")]
        K.obj(c, K.mesh(c, *K.join(parts), [MAT[c]], False))
    b = .34
    parts = []
    for cx, cy, sx, sy in ((0, -4 - b / 2, 4 + b, b / 2), (0, 4 + b / 2, 4 + b, b / 2), (-4 - b / 2, 0, b / 2, 4), (4 + b / 2, 0, b / 2, 4)):
        V, F = slab(sx, sy, .19, .022)
        parts.append((V + [cx, cy, .012], F))
    K.obj("frame", K.mesh("frame", *K.join(parts), [MAT["frame"]], False))
    K.obj("table", K.mesh("table", [(-30, -30, -.17), (30, -30, -.17), (30, 12, -.17), (-30, 12, -.17)], [(0, 1, 2, 3)], [MAT["table"]]))
    x = np.linspace(-13, 13, 900)
    y = 9.5 + .30 * np.sin(x * 5.1 + 1.2 * np.sin(x * 1.3)) + .12 * np.sin(x * 11 + 2)
    V = np.concatenate([np.stack([x, y + .1 * z, np.full(900, z)], 1) for z in (-.2, 4, 12)])
    K.obj("curtain", K.mesh("curtain", V, K.grid_faces(3, 900), [MAT["curtain"]]))


def pieces():
    for row, line in enumerate(P.FEN.split()[0].split("/")):
        f = 0
        for ch in line:
            if ch.isdigit():
                f += int(ch)
                continue
            q = "abcdefgh"[f] + str(8 - row)
            f += 1
            if q == "d1":
                continue
            k = ch.lower()
            if k not in _me:
                _me[k] = read(KIND[k])
            n = KIND[k] + ("w" if ch.isupper() else "b")
            if n not in _me:
                _me[n] = K.mesh(n, *_me[k], [MAT["ivory" if ch.isupper() else "black"]])
            o = K.obj(f"{ch}_{q}", _me[n], (*P.sq(q), .001))
            o.scale = (SXY, SXY, SZ)
            o.rotation_euler = (0, 0, {"k": .12, "n": math.pi * .93, "b": .6 if ch.isupper() else 2.2}.get(k, .3 * f))


class Rook:
    def __init__(s):
        s.root = K.obj("rook", None)
        s.root.rotation_mode = "QUATERNION"
        V, F = read("rook")
        a = math.radians(0)
        s.V = V * [1, 1, HZ]
        s.tower = K.obj("tower", K.mesh("tower", s.V, F, [MAT["ivory"]]), parent=s.root)
        # collar, circlet
        g = []
        g.append(K.lathe([(.212, .925), (.236, .918), (.252, .930), (.256, .945), (.246, .958), (.250, .966), (.244, .978), (.225, .982), (.212, .975)], 128))
        zb, zt = 1.150, 1.262
        pr = [(.286, zb), (.312, zb - .004), (.320, zb + .008), (.312, zb + .020), (.304, zb + .026), (.306, zb + .050), (.306, zt - .050), (.304, zt - .026), (.312, zt - .020), (.320, zt - .008), (.312, zt + .004), (.284, zt)]
        g.append(K.lathe(pr, 160))
        # a tunic under the cloak: closed while he walks and spins, it opens in front when he sits and shows the ivory
        s.rz = np.linspace(.115, .925, 40)
        rr = np.hypot(s.V[:, 0], s.V[:, 1])
        s.rr = np.array([rr[abs(s.V[:, 2] - z) < .022].max() for z in s.rz])
        edge = np.minimum(s.rz - .115, 9.0)[:, None] + np.zeros(140)
        s.robe = K.obj("robe", K.mesh("robe", np.zeros((40 * 140, 3)) + np.arange(40 * 140)[:, None], K.grid_faces(40, 140), [MAT["cloak"]], uv=np.stack([edge.ravel(), np.tile(np.linspace(0, 1.9, 140), 40)], 1)), parent=s.root)
        V, F = K.lathe([(.034, -.02), (.042, 0), (.037, .012), (.041, .03), (.052, .09), (.057, .15), (.052, .215), (.063, .23), (.059, .24)], 40)
        s.greaves = [K.obj(f'greave{i}', K.mesh('greave', V * [1.1, 1.2, 1], F, [MAT['gold']])) for i in range(2)]
        s.hose = K.obj('hose', K.mesh('hose', *K.tubes(np.zeros((2, 30, 3)) + np.linspace(0, 1, 30)[:, None], .05, 24), [MAT['cloak']]))      # the leg above the boot
        s.boots = [K.obj(f"boot{i}", K.mesh("boot", *boot(sg), [MAT["gold"]])) for i, sg in enumerate((-1, 1))]
        K.obj("bands", K.mesh("bands", *K.join(g), [MAT["gold"]]), parent=s.root)
        # beads and a pointed plate in front (+y)
        ball = K.lathe([(math.sin(q), -math.cos(q)) for q in np.linspace(0, math.pi, 9)], 12)
        parts = [(ball[0] * [.012, .012, .016] + [.311 * math.sin(q), .311 * math.cos(q), (zb + zt) / 2], ball[1]) for q in np.linspace(0, 2 * math.pi, 40, endpoint=False)]
        n, m = 25, 17                                    # the plate: a leaf that follows the ring
        u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(0, 1, m), indexing="ij")
        q = u * .42 * (1 - v ** 1.7)
        r = .322 + .034 * (1 - abs(u)) * (1 - v * .6) + .012 * v
        parts.append((np.stack([r * np.sin(q), r * np.cos(q), zb - .02 + (.03 + .21 * v) * (1 - .15 * abs(u))], -1).reshape(-1, 3), K.grid_faces(n, m)))
        K.obj("beads", K.mesh("beads", *K.join(parts), [MAT["gold"]]), parent=s.root)
        # the clasps on the chest, and a chain between them
        parts, bl = [], K.lathe([(math.sin(q), -math.cos(q)) for q in np.linspace(0, math.pi, 17)], 28)
        for z, y, r in ((.835, .278, .044), (.60, .376, .034)):
            for a, b in ((1, .45), (.72, .75), (.36, 1.05)):
                parts.append((bl[0] * [r * a * 1.35, r * .40 * b, r * a] + [0, y, z], bl[1]))
            q = np.linspace(0, 2 * math.pi, 14, endpoint=False)
            parts += [(bl[0] * r * .15 + [r * 1.17 * math.cos(v), y + r * .13, z + r * .87 * math.sin(v)], bl[1]) for v in q]
        for w in np.linspace(0, 1, 15):                  # a short chain from the upper to the lower
            parts.append((bl[0] * [.0085, .0065, .0105] + [0, .300 + .085 * w, .795 - .165 * w], bl[1]))
        K.obj("clasps", K.mesh("clasps", *K.join(parts), [MAT["gold"]]), parent=s.root)
        # horns: a tall lyre that bends back, ringed at the root
        parts = []
        for sg in (-1, 1):
            c = K.spline([(.285, .03, 1.185), (.355, .06, 1.215), (.440, .085, 1.300), (.475, .075, 1.44), (.440, .025, 1.60), (.372, -.055, 1.755), (.330, -.150, 1.885), (.335, -.235, 1.965)], 22)
            w = np.linspace(0, 1, len(c))
            rad = .054 * (1 - w) ** .80 + .0015
            rad = rad * (1 + .085 * np.sin(w * 105) * np.clip(1 - w * 1.5, 0, 1)) + .012 * np.exp(-(w / .045) ** 2)
            parts.append(K.tubes((c * [sg, 1, 1])[None], rad[None], 28))
        K.obj("horns", K.mesh("horns", *K.join(parts), [MAT["goldh"]]), parent=s.root)
        s.hands = {sg: K.obj(f"hand{sg}", K.mesh("hand", *gauntlet(sg), [MAT["gold"]])) for sg in (-1, 1)}
        s.sleeve = K.obj("sleeves", K.mesh("sleeves", *K.tubes(np.zeros((2, 40, 3)) + np.linspace(0, 1, 40)[:, None], .05, 24), [MAT["cloak"]]))
        d = np.load(P.BUILD / "cloak_mesh.npz")
        s.S = np.load(P.BUILD / "cloak_sit.npy")
        s.C = np.load(P.BUILD / "cloak.npy", mmap_mode="r")
        s.cloak = K.obj("cloak", K.mesh("cloak", d["V"], d["F"], [MAT["cloak"]], uv=d["uv"]))
        m = s.cloak.modifiers.new("s", "SUBSURF")
        m.levels = m.render_levels = 1
        m = s.cloak.modifiers.new("t", "SOLIDIFY")
        m.thickness, m.offset = .009, 0

    def set(s, t):
        s.root.matrix_world = Matrix(P.frame(t))
        x = min(t * P.FPS, len(s.C) - 1.001)
        i, f = int(x), x - int(x)
        V = s.C[i] * (1 - f) + s.C[min(i + 1, len(s.C) - 1)] * f
        w = .80 * float(P.span(t, P.TURN[0] - .02, P.TURN[1] + .02)) + .20 * float(P.span(t, P.SIT, P.SIT + .8))
        if w > 0:
            V = V * (1 - w) + (s.S + P.pose(t)["p"]) * w
        V = P.swirl(t, V)
        s.cloak.data.vertices.foreach_set("co", V.astype(np.float32).ravel())
        s.cloak.data.update()
        fwd = P.frame(t)[:3, 1]
        n = float(P.span(t, P.GRIP, P.GO + .2) - P.span(t, P.TURN[1] - .05, P.SIT))      # while he walks the foot of the rook is drawn in under the cloak
        for o, f in zip(s.boots, P.feet(t)):
            o.matrix_world = Matrix.Translation(f[:3]) @ Matrix.Rotation(f[4], 4, 'Z') @ Matrix.Rotation(f[3], 4, 'X')
        L = []
        for o, sd, f in zip(s.greaves, (-1, 1), P.feet(t)):
            an = np.array(s.boots[(sd + 1) // 2].matrix_world @ Vector((0, -.014, .10)))
            z = K.unit(P.world(t, (sd * .12, .02, .56)) - an)
            x = K.unit(np.cross([-math.sin(f[4]), math.cos(f[4]), 0], z))
            M = np.eye(4)
            M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, np.cross(z, x), z, an
            o.matrix_world = Matrix(M)
            v = np.linspace(0, 1, 30)[:, None]
            hip = P.world(t, (sd * .12, .02, .56))
            c = (an + z * .17) * (1 - v) + hip * v
            L.append(c)
        rad = .060 + .022 * v[:, 0] + .0035 * np.sin(v[:, 0] * 44) + .002 * np.sin(v[:, 0] * 71 + 1)
        s.hose.data.vertices.foreach_set("co", K.tubes(np.array(L), np.array([rad, rad]), 24)[0].astype(np.float32).ravel())
        s.hose.data.update()
        k = 1 - .45 * n * (1 - P.ease((s.V[:, 2] - .12) / .5))
        kz = 1 - .45 * n * (1 - P.ease((s.rz - .12) / .5))
        gap = math.radians(.5 + 40 * float(P.span(t, P.SIT - .30, P.SIT + .40)))
        q = np.linspace(gap, 2 * math.pi - gap, 140)
        r = (s.rr * kz + .016)[:, None] * (1 + .022 * np.sin(q * 18) * P.clamp((.8 - s.rz) / .3)[:, None])
        s.robe.data.vertices.foreach_set("co", np.stack([r * np.sin(q), r * np.cos(q), np.broadcast_to(s.rz[:, None], r.shape)], -1).astype(np.float32).ravel())
        s.robe.data.update()
        V = s.V * np.stack([k, k, np.ones_like(k)], 1)
        V[:, 2] = np.maximum(V[:, 2], .16 * n)
        s.tower.data.vertices.foreach_set("co", V.astype(np.float32).ravel())
        s.tower.data.update()
        C, u = [], np.linspace(0, 1, 40)
        for sg in (-1, 1):
            h, e = P.arm(t, sg)
            c = K.spline([P.world(t, q) for q in (P.SHOULDER * [sg * .8, 1, 1], e, e + (h - e) * .30)], 40)
            C.append(c[np.linspace(0, len(c) - 1, 40).astype(int)])
        rad = .066 - .012 * u + .004 * np.sin(u * 34 + 1) + .003 * np.sin(u * 61)
        s.sleeve.data.vertices.foreach_set("co", K.tubes(np.array(C), np.array([rad, rad]), 24)[0].astype(np.float32).ravel())
        s.sleeve.data.update()
        for sg, o in s.hands.items():
            h, e = P.arm(t, sg)
            h, e = P.world(t, h), P.world(t, e)
            z = K.unit(h - e)
            g = K.unit(fwd - (fwd @ z) * z)              # the bundle runs through the fist the way he looks
            M = np.eye(4)
            M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = np.cross(g, z), g, z, h
            o.matrix_world = Matrix(M)


def boot(sg):
    """an armoured shoe: heel on the ground at the origin, the toe towards +y; overlapping lames, a slim point, a flared greave"""
    parts = []
    L, n = .235, 40
    q = np.linspace(0, 2 * math.pi, n, endpoint=False)
    # the shoe: rings along y, each lame a little wider at its front edge
    v = np.linspace(0, 1, 81)
    y = -.055 + v * L
    w = np.interp(v, [0, .06, .2, .45, .62, .8, .93, 1], [.020, .037, .044, .049, .050, .036, .016, .002])
    h = np.interp(v, [0, .06, .2, .35, .55, .8, .93, 1], [.050, .088, .105, .100, .066, .040, .024, .012])
    lame = np.where(v > .28, 1 + .085 * (1 - ((v - .28) * 9.7) % 1), 1.0)
    w, h = w * lame, h * (1 + (lame - 1) * .9)
    bend = sg * .012 * v ** 2
    up = .014 * np.clip((v - .8) / .2, 0, 1) ** 2        # the point rises a little
    c, s_ = np.cos(q), np.sin(q)
    ex = np.sign(c) * np.abs(c) ** .85
    ez = np.where(s_ > 0, np.abs(s_) ** 1.05, -.10 * np.abs(s_) ** .3)
    R = np.stack([bend[:, None] + w[:, None] * ex, np.broadcast_to(y[:, None], (81, n)), .010 + up[:, None] + h[:, None] * ez], -1)
    parts.append((R.reshape(-1, 3), K.grid_faces(81, n, True)))
    parts.append((R.reshape(-1, 3) * [1.05, 1.02, 0] + [0, 0, .0015 + 0], K.grid_faces(81, n, True)))
    parts[-1][0][:, 2] = np.where(np.sin(np.tile(q, 81)) > 0, .010, .001) + np.repeat(up, n) * .8
    # ankle and greave
    V, F = K.lathe([(.040, .096), (.046, .101), (.047, .107), (.040, .112)], 40)
    parts.append((V * [1, 1.08, 1] + [0, -.012, 0], F))
    ball = K.lathe([(math.sin(a), -math.cos(a)) for a in np.linspace(0, math.pi, 12)], 16)
    for a in (-1, 1):
        parts.append((ball[0] * [.007, .013, .013] + [a * .041, -.012, .090], ball[1]))
    V, F = K.join(parts)
    return V * [1.18, 1.18, 1.05], F


def gauntlet(sg):
    """an armoured fist round a bundle that runs along y; the arm comes along +z, the bundle passes at the origin"""
    k = 1.36
    parts = []
    # the cuff: three overlapping lames, flared towards the elbow
    for z0, r0, r1, l in ((-.235, .070, .056, .085), (-.165, .060, .046, .072), (-.108, .047, .036, .060)):
        V, F = K.lathe([(r1 * .8, z0 + l * .99), (r1, z0 + l), (r1 + .004, z0 + l - .006), ((r0 + r1) / 2, z0 + l * .5), (r0, z0 + .012), (r0 + .007, z0 + .006), (r0 + .006, z0 - .003), (r0 - .004, z0 - .002)], 40)
        parts.append((V * [1, .92, 1], F))
    # back of the hand
    ball = K.lathe([(math.sin(q), -math.cos(q)) for q in np.linspace(0, math.pi, 22)], 32)
    parts.append((ball[0] * [.036, .052, .050] + [sg * .006, 0, -.050], ball[1]))
    parts.append((ball[0] * [.020, .054, .036] + [sg * .036, 0, -.022], ball[1]))
    # fingers: plates that overlap, closed round the bundle
    for i, y in enumerate((-.042, -.0145, .0135, .040)):
        q = np.radians(np.linspace(-15, 250, 60))
        r = .030 - .003 * abs(i - 1.3) / 1.5
        c = np.stack([sg * r * np.cos(q), np.full(60, y), r * np.sin(q) * 1.08], 1)
        w = np.linspace(0, 1, 60)
        rad = .0158 * (1.06 - .16 * ((w * 3) % 1)) * (1 - .22 * w ** 4)
        rad[-3:] *= [.85, .6, .2]
        parts.append(K.tubes(c[None], rad[None], 16))
        parts.append((ball[0] * [.0145, .0135, .0150] + [sg * (r + .013), y, .002], ball[1]))       # knuckle
    c = K.spline([(sg * -.004, -.042, -.062), (sg * -.034, -.052, -.034), (sg * -.046, -.040, .000), (sg * -.036, -.018, .034)], 14)
    parts.append(K.tubes(c[None], (.0180 * (1 - .35 * np.linspace(0, 1, len(c)) ** 2))[None], 14))
    V, F = K.join(parts)
    return V * k, F


# ---- light, camera, picture ----------------------------------------------------------------------------------------------------
def light(name, kind, col, power, loc=(0, 0, 5), to=(0, 0, 0), size=1.0, size_y=None, **k):
    L = bpy.data.lights.new(name, kind)
    L.energy, L.color = power, col
    if kind == "AREA":
        L.shape, L.size, L.size_y = "RECTANGLE", size, size_y or size
    elif kind in ("POINT", "SPOT"):
        L.shadow_soft_size = size
    for a, b in k.items():
        setattr(L, a, b)
    o = K.obj(name, L)
    o.visible_camera = False
    aim(o, loc, to)
    return o


def aim(o, loc, to):
    o.location = Vector(loc)
    o.rotation_euler = (Vector(to) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()


def reset(w, h, spp):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _me.clear()
    MAT.clear()
    s = bpy.context.scene
    s.render.engine, s.cycles.device = "CYCLES", "CPU"
    s.render.threads_mode, s.render.threads = "FIXED", threads()
    c = s.cycles
    c.samples, c.use_adaptive_sampling, c.adaptive_threshold, c.adaptive_min_samples = spp, True, .035, max(6, spp // 3)
    c.use_denoising, c.denoiser, c.denoising_input_passes = True, "OPENIMAGEDENOISE", "RGB_ALBEDO_NORMAL"
    c.denoising_prefilter, c.denoising_quality = "FAST", "BALANCED"
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces = 2, 1, 2, 0, 3
    c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_indirect, c.blur_glossy, c.use_light_tree = 3.0, .5, True
    s.render.use_persistent_data = True
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = w, h, 100
    s.view_settings.view_transform = "Raw"
    im = s.render.image_settings
    im.media_type = "MULTI_LAYER_IMAGE"
    im.file_format, im.color_depth, im.exr_codec = "OPEN_EXR_MULTILAYER", "16", "DWAA"
    s.view_layers[0].use_pass_z = True
    materials()
    return s


class Stage:
    def __init__(s, w, h, spp):
        s.sc = reset(w, h, spp)
        board()
        pieces()
        s.rook = Rook()
        W = (1, .985, .965)
        s.back = light("back", "AREA", W, 1900, (0, 11, 5.6), (0, .5, .2), 10, 1.6)              # long strip behind: the edges, the shine on the board
        s.left = light("left", "AREA", W, 650, (-7.5, 1.5, 3.4), (0, 0, .4), 1.0, 7)
        s.right = light("right", "AREA", W, 560, (7.5, 2.5, 3.0), (0, 0, .4), 1.0, 7)
        s.spot = light("spot", "SPOT", W, 1500, size=.35, spot_size=math.radians(24), spot_blend=.9)   # the follow spot of the opera house
        s.fill = light("fill", "AREA", W, 75, size=2.4)
        s.cur = light("cur", "AREA", W, 60, (0, 6, 9), (0, 9.6, 1.5), 9, 1)
        s.g = {k: light(f"g{k}", "POINT", (.05, 1, .28), 5, size=.05) for k in (-1, 1)}
        s.trail = light("trail", "AREA", (.05, 1, .27), 10, size=1.5, size_y=3.0)
        s.halo = light("halo", "AREA", (.12, 1, .33), 0, size=2.4, size_y=1.6)
        s.knots = [K.obj(f'knot{i}', K.mesh('knot', *K.lathe([(.030 * math.sin(q), -.030 * math.cos(q)) for q in np.linspace(0, math.pi, 13)], 16), [MAT['strand']])) for i in range(2)]
        for o in s.knots:
            o.visible_shadow = False
            for a, v in (('on', 1.7), ('au', .35)):
                o.data.attributes.new(a, 'FLOAT', 'POINT').data.foreach_set('value', np.full(len(o.data.vertices), v, np.float32))
        s.gold = light("goldl", "POINT", (1, .62, .22), 0, size=.12)
        x, y = P.sq("d8")
        s.seat = K.obj("seat", K.mesh("seat", [(x - .492, y - .492, .0015), (x + .492, y - .492, .0015), (x + .492, y + .492, .0015), (x - .492, y + .492, .0015)], [(0, 1, 2, 3)], [MAT["seat"]]))
        for o in (s.trail, s.halo, *s.g.values()):
            o.visible_glossy = False
        s.th = None
        c = bpy.data.cameras.new("c")
        c.sensor_fit, c.sensor_height = "VERTICAL", 24
        c.dof.use_dof = True
        s.cam = K.obj("cam", c)
        s.sc.camera = s.cam

    def set(s, t, cam=None):
        s.rook.set(t)
        X, R, L, G = S.threads(t)
        V, F = K.tubes(X, R, 6)
        if s.th is None:
            me = K.mesh("strands", V, F, [MAT["strand"]])
            for a in ("on", "au"):
                me.attributes.new(a, "FLOAT", "POINT")
            s.th = K.obj("strands", me)
            s.th.visible_shadow = False
        me = s.th.data
        me.vertices.foreach_set("co", V.astype(np.float32).ravel())
        me.attributes["on"].data.foreach_set("value", np.repeat(L.ravel(), 6).astype(np.float32))
        me.attributes["au"].data.foreach_set("value", np.repeat(G.astype(np.float32), S.K * 6))
        me.update()
        p = P.world(t, (0, 0, .8))
        aim(s.spot, (p[0] + .7, min(p[1] + 1.6, 4.6), 7.5), (p[0], p[1] - .1, .3))
        on = float(P.span(t, P.GRIP - .05, P.GRIP + .5))
        end = float(P.span(t, P.STEPS[-1], P.SIT + .4))
        eye, to, fov, foc = cam or P.camera(t)
        aim(s.fill, (eye[0] - 2.4, eye[1] + .6, 3.6), (p[0], p[1], .6))
        for k, o in s.g.items():
            h, _ = P.arm(t, k)
            o.location = Vector(S.grab(t, k) + np.array([k * .03, -.14, .05]))
            o.data.energy = 1.1 * on * (1 + 2.0 * S.flare(t))
        aim(s.trail, (p[0], p[1] - 1.9, .55), (p[0], p[1] - 1.7, 0))
        kn = float(P.span(t, P.TURN[0] - .03, P.TURN[0] + .10) - P.span(t, P.TURN[1] - .10, P.TURN[1] + .06))     # while no hand is there, a small star holds the bundle
        for o, k in zip(s.knots, (-1, 1)):
            o.location, o.scale, o.hide_render = Vector(S.grab(t, k)), (max(.01, kn),) * 3, kn < .02
        s.trail.data.energy = 4 * on * (1 - end)
        aim(s.halo, (p[0], 4.4, 1.9), (p[0], p[1], .7))
        s.halo.data.energy = 22 * end
        s.gold.location = (p[0], 3.5 - .62, .30)
        s.gold.data.energy = 1.6 * float(P.span(t, P.SIT - 1 / P.FPS, P.SIT + .30))
        MAT["seat"].node_tree.nodes["k"].outputs[0].default_value = .8 * float(P.span(t, P.SIT - 1 / P.FPS, P.SIT + .30))
        aim(s.cam, eye, to)
        c = s.cam.data
        c.angle_y = math.radians(fov)
        c.dof.focus_distance, c.dof.aperture_fstop = foc, .36

    def shoot(s, path):
        s.sc.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
