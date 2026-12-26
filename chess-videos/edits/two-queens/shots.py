"""The full 3D shots (Cycles), one linear exr per frame, resumable.

shots.py A|B|C test 88.5,92,97 [scale spp]        shots.py A|B|C film scale spp [step]"""
import math
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

import plan as P
import world as W
from plan import b_of, t_of

clamp = lambda u: min(1.0, max(0.0, u))
smooth = lambda u: clamp(u) ** 2 * (3 - 2 * clamp(u))
lerp = lambda a, b, u: np.asarray(a, float) * (1 - u) + np.asarray(b, float) * u
io = lambda u, p=2.2: clamp(u) ** p / (clamp(u) ** p + (1 - clamp(u)) ** p + 1e-12)
SPAN = dict(A=(P.CUT_A, P.CUT_B), B=(P.CUT_C, P.CUT_D), C=(P.CUT_E, P.END))
RN = 1536                                               # picture of the rain rings: whole slab


def frames(s):
    a, b = SPAN[s]
    f0 = 0 if a == P.B0 else math.ceil(t_of(a) * P.FPS - 1e-6)
    return range(f0, min(P.NF, math.ceil(t_of(b) * P.FPS - 1e-6)))


def fresh(node, old, buf):
    """a new picture for every frame: Cycles keeps an old one even when its pixels change"""
    n = buf.shape[0]
    im = bpy.data.images.new(node, n, n, alpha=False, float_buffer=True)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(buf.ravel())
    im.update()
    m = bpy.data.materials.get("stone")
    if m and node in m.node_tree.nodes:
        m.node_tree.nodes[node].image = im
        if old:
            bpy.data.images.remove(old)
    return im


# ---- rain rings on the stone ------------------------------------------------------------------------------------------------
class Rings:
    def __init__(s, seed, box, rate, clock):
        """box: x0, y0, x1, y1 where drops fall; rate a second; clock(t) -> how far the rain has fallen"""
        r = np.random.default_rng(seed)
        s.clock = clock
        n = int(rate * 14)
        s.t = np.sort(r.uniform(-2, 12, n))
        s.x, s.y, s.a = r.uniform(box[0], box[2], n), r.uniform(box[1], box[3], n), r.uniform(.5, 1.2, n)
        s.extra = []
        s.buf = np.ones((RN, RN, 4), np.float32)
        s.buf[..., :3] = .5
        s.img = fresh("ripple", None, s.buf)

    def draw(s, t):
        q = s.clock(t)
        h = np.zeros((RN, RN), np.float32)
        k = RN / 9
        ev = [(q - a, x, y, g, 1.0) for a, x, y, g in zip(s.t, s.x, s.y, s.a) if 0 < q - a < .85] + [(t - a, x, y, g, z) for a, x, y, g, z in s.extra if 0 < t - a < 1.8]
        for d, x, y, g, z in ev:
            R = (.05 + .62 * d ** .8) * z
            w = .020 * z + .018 * d
            m = int((R + 4 * w) * k) + 2
            cx, cy = (x + .5) * k, (y + .5) * k
            x0, x1, y0, y1 = max(0, int(cx) - m), min(RN, int(cx) + m + 1), max(0, int(cy) - m), min(RN, int(cy) + m + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            e = (np.hypot(xx - cx, yy - cy) / k - R) / w
            h[y0:y1, x0:x1] += g * (1 - d / (.85 if z == 1.0 else 1.8)) ** 1.5 * np.exp(-e * e / 5) * np.cos(e * 2.1)
        s.buf[..., :3] = (.5 + .16 * h)[..., None]
        s.img = fresh("ripple", s.img, s.buf)


class Glow:
    """squares that shine from inside: {square: (r, g, b)}"""
    def __init__(s):
        s.n = 360
        s.img = fresh("glow", None, np.zeros((s.n, s.n, 4), np.float32))
        s.y, s.x = (np.mgrid[:s.n, :s.n].astype(np.float32) + .5) / 40 - .5

    def draw(s, d):
        b = np.zeros((s.n, s.n, 4), np.float32)
        for q, c in d.items():
            x, y = W.sq(q)
            e = np.maximum(np.abs(s.x - x), np.abs(s.y - y))
            v = np.clip((.49 - e) / .05, 0, 1) * (.38 + .62 * np.exp(-((s.x - x) ** 2 + (s.y - y) ** 2) / .16)) + .08 * np.exp(-np.maximum(0, e - .47) / .16) * (e > .47)
            b[..., :3] += v[..., None] * np.asarray(c, np.float32)
        s.img = fresh("glow", s.img, b)


def put(e, loc, rot=None):
    e.location = loc
    if rot is not None:
        e.rotation_mode = "QUATERNION"
        e.rotation_quaternion = rot


def hide(e, v):
    for o in e.children_recursive:
        o.hide_render = v


def strength(m, seen, give):
    t = W.MAT[m].node_tree
    add = next(n for n in t.nodes if n.type == "MATH" and n.operation == "ADD")
    add.inputs[0].links[0].from_node.inputs[1].default_value = give
    add.inputs[1].links[0].from_node.inputs[1].default_value = seen


def setup(pos, skip=(), rose=True):
    return {q: W.piece(p, W.sq(q), name=q) for q, p in pos.items() if q not in skip}


def names(pos):
    import chess
    return {chess.square_name(q): p for q, p in pos.items()}


def lie_petals(n, box, seed, avoid=()):
    rng = np.random.default_rng(seed)
    ms = [W.mesh(f"fallen{k}", *W.petal_mesh(.21, (.18, .16, .20)[k], (.035, .05, .03)[k], (.03, .02, .05)[k], k), W.MAT["petal"]) for k in range(3)]
    i = 0
    while i < n:
        x, y = rng.uniform(box[0], box[2]), rng.uniform(box[1], box[3])
        if any(math.hypot(x - a, y - b) < r for a, b, r in avoid):
            continue
        o = W.obj(f"fp{i}", ms[rng.integers(3)], (x, y, .012))
        o.scale = [rng.uniform(.75, 1.15)] * 3
        o.rotation_euler = (rng.normal(0, .10), rng.normal(0, .10), rng.uniform(0, 6.28))
        i += 1


# ---- A: face to face, and the black queen falls ------------------------------------------------------------------------------
class A:
    fast = [(P.FALL + .3, P.FALL + 1.6)]

    def __init__(s):
        g, _ = P.game()
        pos = names(g[44]["after"])
        s.e = setup(pos)
        hide(s.e["b7"], False)
        s.rings = Rings(5, (-.4, 3, 5, 8.4), 34, lambda t: rain_clock(t))
        s.rings.extra = [(t_of(P.FALL) + .52, 2.25, 5.85, 2.2, 1.7), (t_of(P.FALL) + .57, 2.0, 5.4, 1.5, 1.2), (t_of(89), 1.5, 6.5, 1.0, 1.4)]
        s.stone = W.slab(s.rings.img)
        s.sky = W.sky(.75, 205)
        W.area("key", (4.6, 2.6, 6.5), (1.6, 5.8, .6), 2.0, 2.0, (1, .87, .85), 190)
        W.area("rimR", (6.5, 10.0, 3.2), (1.6, 5.6, .7), 1.6, 5, (.36, .15, 1), 420)
        W.area("rimL", (-4.0, 7.5, 2.8), (1.6, 5.6, .7), 1.6, 5, (1, .10, .32), 360)
        s.glow = W.point("vg", (1.5, 4.5, .9), (.30, .06, 1), 4, .12)
        s.pg = W.point("pg", (1.5, 6.5, 1.0), (1, .05, .28), 4, .12)
        s.cam = W.camera((0, 0, 1), (1, 1, 1), 38, 1.0, 3)
        lie_petals(10, (.1, 3.2, 3.4, 8.3), 3, [(1.5, 6.5, .75), (1.5, 4.5, .55), (2.1, 5.6, .75), (.5, 4.5, .4)])

    def at(s, t):
        b = b_of(t)
        u = io((b - 87.75) / 1.25, 2.0)                  # c7 -> b7
        put(s.e["b7"], (2.5 - u, 6.5, 0))
        # the fall: hinge at the edge of the foot, slow at first; she comes down at the white queen's feet
        d = t - t_of(P.FALL)
        ang, slide = 0.0, 0.0
        if d > 0:
            T = .56
            ang = math.radians(2) * smooth(d / .12) + math.radians(84) * clamp(d / T) ** 2.6
            if d > T:
                q = d - T
                ang = math.radians(86) - math.radians(7) * abs(math.sin(q * 11)) * math.exp(-q * 7)
                slide = .07 * (1 - math.exp(-q * 5))
        fall = Vector((.50, .866, 0))
        ax = Vector((-fall.y, fall.x, 0))
        M = Matrix.Translation(Vector((1.5, 4.5, 0)) + fall * (.40 + slide)) @ Matrix.Rotation(ang, 4, ax) @ Matrix.Translation(-fall * .40)
        if d > .56:
            M = M @ Matrix.Rotation(.30 * (1 - math.exp(-(d - .56) * 3)), 4, "Z")
        q = s.e["b5"]
        q.rotation_mode = "QUATERNION"
        q.location, q.rotation_quaternion = M.to_translation(), M.to_quaternion()
        k = 1 - smooth((d - .10) / .85)                  # her light goes out
        f = math.exp(-((b % 1) * 2.4)) if b < 93 or b > 96 else .25
        strength("viol", .05 + 2.6 * k, .5 + 24 * k * (.8 + .4 * f) * (1 - .6 * clamp(d / .5)))
        s.glow.data.energy = 4 * k * (1 - .7 * clamp(d / .5))
        s.glow.location = (1.5 + .5 * clamp(d / .6), 4.5 + .8 * clamp(d / .6), .9 - .4 * clamp(d / .6))
        strength("pink", 2.6 + .5 * f, 17 * (.85 + .4 * f))
        s.pg.location = (2.5 - u, 6.5, 1.0)
        # camera
        p = smooth((b - 88) / 8)
        e = smooth((b - 96) / 3.4)
        c = lerp(lerp((3.55, 1.95, 1.42), (3.22, 2.42, 1.12), p), (3.42, 2.20, 1.30), e)
        a = lerp(lerp((1.60, 5.04, .98), (1.48, 5.15, .92), p), (2.02, 5.30, .84), e)
        d1 = max(0, d - .54)
        sh = .012 * math.exp(-d1 * 9) * math.sin(d1 * 60) if d > .54 else 0
        W.aim(s.cam, c + (0, 0, sh), a + (0, 0, sh), .6)
        s.cam.data.angle = math.radians(57 - 3 * p + 3.5 * e)
        foc = lerp((1.7, 5.0, .9), (1.5, 6.1, .9), smooth((b - 95) / 3))
        s.cam.data.dof.focus_distance = float(np.linalg.norm(foc - c))
        s.cam.data.dof.aperture_fstop = .62
        s.rings.draw(t)


# ---- B: the mate that was not played -------------------------------------------------------------------------------------------
class B:
    fast = [(111.35, 112.6)]

    def __init__(s):
        g, _ = P.game()
        pos = names(g[47]["after"])                      # 24...Rxe8
        s.e = setup(pos)
        s.rings = Rings(6, (3, 5, 8.4, 8.4), 0, lambda t: 0)
        s.rings.extra = [(t_of(112), 4.5, 7.5, 2.0, 1.8), (t_of(112) + .05, 4.5, 7.5, 1.2, 1.1)]
        s.gl = Glow()
        W.slab(s.rings.img, 1.0, s.gl.img, .50)
        s.sky = W.sky(.80, 20, (.62, .80, 1.18), .30)
        W.area("key", (2.0, 12.5, 7.0), (5.6, 7.0, .3), 2.4, 2.4, (.78, .88, 1), 520)
        W.area("rimR", (13.5, 6.2, 3.2), (6.2, 7.3, .8), 1.8, 5, (.55, .72, 1), 560)
        W.area("rimL", (-3.5, 4.5, 3.4), (5.0, 7.2, .8), 1.8, 5, (.70, .80, 1), 460)
        strength("viol", 1.0, 5)
        s.cam = W.camera((0, 0, 1), (1, 1, 1), 38, 1.0, 3)

    def at(s, t):
        b = b_of(t)
        u = clamp((b - 111.15) / .85) ** 2.1
        y = .5 + 7.0 * u
        put(s.e["e1"], (4.5, y, .02 * math.sin(math.pi * u)))
        d = t - t_of(112)
        r = s.e["e8"]
        if d > -.02:                                     # the black rook is thrown over the edge
            v = max(0, d + .02)
            r.rotation_mode = "XYZ"
            r.location = (4.5 + .9 * v, 7.5 + 4.4 * v, .5 * v - 4.9 * v * v * (v > .22) + .18 * min(v, .3))
            r.rotation_euler = (-5.2 * v, -1.4 * v, .8 * v)
            hide(r, v > .75)
        g = smooth((b - 112) / .35)
        pul = .72 + .28 * math.exp(-(b % 1) * 2.5)
        d2 = {f"e{r}": np.array((1, .030, .055)) * .55 * smooth((b - 108.8 - .16 * r) / .8) * (1 - .82 * g) for r in range(2, 9)}
        if d > 0:
            for i, (q, a) in enumerate((("e8", 1.15), ("f8", 1.5), ("g8", 1.9), ("h8", 1.5))):
                d2[q] = np.array((1, .020, .030)) * a * .62 * pul * smooth((d - .045 * i) / .13)
            for q, on in (("f7", 112.7), ("g7", 113.0), ("h7", 113.3)):                # his own pawns are the prison
                d2[q] = np.array((.42, .62, 1.0)) * .85 * smooth((b - on) / .4)
        s.gl.draw(d2)
        p = smooth((b - 108) / 4)
        e = smooth((b - 112) / 4.2)
        c = lerp((2.55, 12.75, 2.42), (2.80, 12.25, 2.20), p)
        a = lerp((5.52, 7.0, .98), (5.60, 7.1, .98), p)
        c, a = lerp(c, (3.15, 11.75, 2.02), e), lerp(a, (5.72, 7.2, 1.00), e)
        sh = .030 * math.exp(-d * 9) * math.sin(d * 55) if d > 0 else 0
        W.aim(s.cam, c + (0, 0, sh), a + (0, 0, sh), -.6)
        s.cam.data.angle = math.radians(54.5 - 1.5 * p - 1.5 * e)
        foc = lerp((5.2, 7.5, .6), (5.9, 7.5, .8), g)
        s.cam.data.dof.focus_distance = float(np.linalg.norm(foc - c))
        s.cam.data.dof.aperture_fstop = .55
        s.rings.draw(t)


# ---- C: she is alone ------------------------------------------------------------------------------------------------------------
class C:
    fast = []

    def __init__(s):
        s.q = W.piece("Q", (4.5, 3.5), with_rose=False, name="Q")
        W.rose("rose", (3.93, 2.86, 0), .27, 60, 24, .95, drops=170)
        s.rings = Rings(7, (1.5, 1, 7.5, 8), 46, lambda t: rain_clock(t))
        W.slab(s.rings.img)
        W.sky(.62, 281)
        W.area("key", (1.2, -.8, 5.5), (4.3, 3.1, .5), 1.6, 1.6, (1, .88, .85), 170)
        W.area("rimR", (9.0, 7.5, 3.0), (4.5, 3.5, .7), 1.4, 5, (.36, .15, 1), 330)
        W.area("rimL", (-.5, 8.0, 2.6), (4.5, 3.5, .7), 1.4, 5, (1, .10, .32), 330)
        s.pg = W.point("pg", (4.5, 3.5, 1.0), (1, .05, .28), 3, .12)
        s.cam = W.camera((0, 0, 1), (1, 1, 1), 36, 1.0, 3)
        lie_petals(26, (1.6, .8, 7.6, 7.8), 5, [(4.5, 3.5, .55), (3.9, 2.8, .55), (4.3, 1.2, .5)])

    def at(s, t):
        b = b_of(t)
        f = math.exp(-((b % 1) * 2.4))
        strength("pink", 2.2 + .4 * f, 11.5 * (.85 + .4 * f))
        p = clamp((b - P.CUT_E) / (P.END - P.CUT_E))
        p = 1 - (1 - p) ** 1.6
        c = lerp((3.42, -.55, .66), (3.58, -.12, .62), p)
        a = lerp((4.26, 3.4, .98), (4.24, 3.4, .94), p)
        W.aim(s.cam, c, a, 0)
        s.cam.data.angle = math.radians(41)
        s.cam.data.dof.focus_distance = float(np.linalg.norm(np.array((4.3, 3.15, .6)) - c))
        s.cam.data.dof.aperture_fstop = .5
        s.rings.draw(t)


_RC = None


def rain_clock(t):
    """seconds of rain that have fallen: it slows down to a breath in the three silent beats before the fall, and stands still in the line that was not played"""
    global _RC
    if _RC is None:
        n = P.NF * 4 + 400
        x = np.arange(-200, n) / (P.FPS * 4)
        b = np.array([b_of(v) for v in x])
        S = np.vectorize(smooth)
        v = 1 - .90 * S((b - 92.6) / .8) * (1 - S((b - 95.8) / .3)) - .975 * S((b - 100.9) / .35) * (1 - S((b - 119.8) / .3))
        _RC = x, np.cumsum(v) / (P.FPS * 4), v
    return float(np.interp(t, _RC[0], _RC[1]))


def rain_speed(t):
    rain_clock(0)
    return float(np.interp(t, _RC[0], _RC[2]))


def scene(k, scale, spp):
    s = W.reset(int(round(P.W * scale / 2)) * 2, int(round(P.H * scale / 2)) * 2, spp)
    o = dict(A=A, B=B, C=C)[k]()
    s.render.use_motion_blur = False
    return s, o


def exposure(o, t, h, j, n):
    o.at(t + h * ((j + .5) / n - .5))


def main():
    k, mode = sys.argv[1], sys.argv[2]
    if mode == "still":                                  # full size, where film.py still finds it
        s, o = scene(k, 1.0, int(sys.argv[4]))
        for b in sys.argv[3].split(","):
            f = int(round(t_of(float(b)) * P.FPS))
            o.at(f / P.FPS)
            (P.BUILD / "stills" / k).mkdir(parents=True, exist_ok=True)
            W.shoot(P.BUILD / "stills" / k / f"{f:04d}.exr")
        return
    if mode == "test":
        scale, spp = float(sys.argv[4]) if len(sys.argv) > 4 else .4, int(sys.argv[5]) if len(sys.argv) > 5 else 16
        s, o = scene(k, scale, spp)
        for b in sys.argv[3].split(","):
            t0 = time.time()
            o.at(t_of(float(b)))
            f = P.BUILD / f"test_{k}_{float(b):06.2f}.exr"
            W.shoot(f)
            import cv2
            cv2.imwrite(str(f)[:-3] + "png", (W.tone(W.exr(f)[..., :3]) * 255).astype(np.uint8)[..., ::-1])
            print(f.name, "%.1f s" % (time.time() - t0), flush=True)
        return
    scale, spp = float(sys.argv[3]), int(sys.argv[4])
    step = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    d = P.BUILD / ("film" if mode == "film" else mode) / k
    d.mkdir(parents=True, exist_ok=True)
    fr = [f for f in frames(k)[::step] if not (d / f"{f:04d}.exr").exists()]
    if not fr:
        return
    s, o = scene(k, scale, spp)
    t0 = time.time()
    for i, f in enumerate(fr):
        t = f / P.FPS
        b = b_of(t)
        n = 4 if any(a <= b <= z for a, z in o.fast) else 1      # shutter 180 degrees: the average of n moments
        s.cycles.samples = max(6, int(spp / n * 1.5)) if n > 1 else spp
        s.cycles.seed = f
        if n == 1:
            exposure(o, t, 0, 0, 1)
            W.shoot(d / "tmp.exr")
        else:
            acc = 0
            for j in range(n):
                exposure(o, t, .5 / P.FPS, j, n)
                W.shoot(d / "sub.exr")
                acc = acc + W.exr(d / "sub.exr")[..., :3] / n
            import OpenEXR
            OpenEXR.File({"compression": OpenEXR.DWAA_COMPRESSION, "type": OpenEXR.scanlineimage}, {"RGB": acc.astype(np.float16)}).write(str(d / "tmp.exr"))
        (d / "tmp.exr").rename(d / f"{f:04d}.exr")
        if i % 5 == 4:
            print(k, i + 1, "of", len(fr), "%.1f s a frame" % ((time.time() - t0) / (i + 1)), flush=True)


if __name__ == "__main__":
    main()
