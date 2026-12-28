"""Everything that is lit in 3D, rendered once with Mitsuba (environment of edits/photo_set) into build/edits/merry-chessmas/bake.

bake.py pieces | plates | box | extras | trees      our own Staunton set in cold and in warm light, with and without Santa hats (felt cone,
fur rim and bobble made of real strands), the two boards, the present, the star, bulbs and baubles, snowy firs."""
import math
import os
import sys
import time
from pathlib import Path

for f in ("20", "18", "17"):
    if os.path.exists(f"/usr/lib/x86_64-linux-gnu/libLLVM-{f}.so"):
        os.environ.setdefault("DRJIT_LIBLLVM_PATH", f"/usr/lib/x86_64-linux-gnu/libLLVM-{f}.so")
        break
import cv2
import drjit as dr
import mitsuba as mi
import numpy as np

mi.set_variant("llvm_ad_rgb")
dr.set_thread_count(int(os.environ.get("PHOTO_THREADS", "2")))
mi.set_log_level(mi.LogLevel.Error)
from mitsuba import ScalarTransform4f as M              # noqa: E402
from pyoidn import denoise                              # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MESH = ROOT / "build/edits/photo_set/mesh"
OUT = ROOT / "build/edits/merry-chessmas/bake"
TMP = OUT / "geo"
KINDS = ("pawn", "knight", "bishop", "rook", "queen", "king")
U, PITCH = 320, 24
rgb = lambda *v: dict(type="rgb", value=list(v) if len(v) > 1 else [v[0]] * 3)
V = lambda *a: np.array(a, float)
nrm = lambda v: v / np.linalg.norm(v)


# ---- materials ------------------------------------------------------------------------------------------------------------
BLACK = dict(type="principled", base_color=rgb(.016), roughness=.23, specular=.5, clearcoat=.9, clearcoat_gloss=.92)
WHITE = dict(type="principled", base_color=rgb(.76, .75, .72), roughness=.30, specular=.45, clearcoat=.45, clearcoat_gloss=.88)
FELT = dict(type="twosided", b=dict(type="principled", base_color=rgb(.62, .010, .018), roughness=.75, specular=.25, sheen=1.0, sheen_tint=.6))
FUR = dict(type="twosided", b=dict(type="diffuse", reflectance=rgb(.86, .85, .83)))
GOLD = dict(type="twosided", b=dict(type="principled", base_color=rgb(.95, .58, .13), metallic=.85, roughness=.28, specular=.6))
TRIM = dict(type="twosided", b=dict(type="principled", base_color=rgb(1.0, .66, .16), metallic=.35, roughness=.26, specular=.7, clearcoat=.6, clearcoat_gloss=.9))
SATIN = dict(type="twosided", b=dict(type="principled", base_color=rgb(.92, .52, .10), metallic=.25, roughness=.35, specular=.6, sheen=.5))


# ---- meshes ---------------------------------------------------------------------------------------------------------------
def ply(name, v, f, uv=None, n=None):
    TMP.mkdir(parents=True, exist_ok=True)
    v, f = np.asarray(v, "<f4"), np.asarray(f, "<i4")
    if n is None:
        n = np.zeros_like(v)
        q = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        for i in range(3):
            np.add.at(n, f[:, i], q)
        n /= np.maximum(1e-12, np.linalg.norm(n, axis=1, keepdims=True))
    cols, names = [v, n.astype("<f4")], ["x", "y", "z", "nx", "ny", "nz"]
    if uv is not None:
        cols.append(np.asarray(uv, "<f4"))
        names += ["u", "v"]
    p = TMP / f"{name}.ply"
    with open(p, "wb") as h:
        h.write(("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(v)}\n" + "".join(f"property float {a}\n" for a in names) +
                 f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        h.write(np.hstack(cols).astype("<f4").tobytes())
        a = np.empty(len(f), dtype=[("n", "u1"), ("i", "<i4", 3)])
        a["n"], a["i"] = 3, f
        h.write(a.tobytes())
    return str(p)


def grid_faces(a, b, wrap=False):
    i, j = np.meshgrid(np.arange(a - 1), np.arange(b if wrap else b - 1), indexing="ij")
    j2 = (j + 1) % b
    p, q, r, s = i * b + j, i * b + j2, (i + 1) * b + j2, (i + 1) * b + j
    return np.vstack([np.c_[p.ravel(), q.ravel(), r.ravel()], np.c_[p.ravel(), r.ravel(), s.ravel()]])


def frames(P):
    """tangent, normal, binormal without twist along a curve"""
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    a = V(1, 0, 0) if abs(T[0] @ V(1, 0, 0)) < .9 else V(0, 1, 0)
    N = [nrm(a - (a @ T[0]) * T[0])]
    for k in range(1, len(P)):
        n = N[-1] - (N[-1] @ T[k]) * T[k]
        N.append(nrm(n))
    N = np.array(N)
    return T, N, np.cross(T, N)


def tube(name, P, r, seg=48, warp=None, uvs=1.0):
    P = np.asarray(P, float)
    r = np.broadcast_to(np.asarray(r, float), (len(P),))
    T, N, B = frames(P)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    R = r[:, None] * (np.ones((len(P), seg)) if warp is None else warp(np.linspace(0, 1, len(P))[:, None], a[None]))
    v = P[:, None] + R[..., None] * (np.cos(a)[None, :, None] * N[:, None] + np.sin(a)[None, :, None] * B[:, None])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    uv = np.dstack([np.broadcast_to(a / 2 / np.pi, (len(P), seg)), np.broadcast_to(s[:, None] * uvs, (len(P), seg))])
    return ply(name, v.reshape(-1, 3), grid_faces(len(P), seg, True), uv.reshape(-1, 2))


def strands(name, root, d, length, rad, rng, curl=.35):
    """fur: 4-point b-splines that start inside the surface and bend at random"""
    n = len(root)
    k = rng.normal(0, curl, (n, 3)) + V(0, 0, -.25)
    L = length * rng.uniform(.55, 1.15, n)[:, None]
    p = [root - d * L * .4, root, root + (d + k * .35) * L * .55, root + (d + k) * L, root + (d + k * 1.5) * L * 1.35]
    q = np.stack(p, 1)
    r = np.array([1, 1, .9, .55, .2]) * rad
    TMP.mkdir(parents=True, exist_ok=True)
    f = TMP / f"{name}.txt"
    with open(f, "w") as h:
        for c in q:
            h.write("".join("%.5f %.5f %.5f %.5f\n" % (*x, w) for x, w in zip(c, r)) + "\n")
    return dict(type="bsplinecurve", filename=str(f), bsdf=FUR)


def cross(name, a, b, lx, lz, h):
    """flared cross, 2 h deep"""
    o = [(-a, a), (-b, lz), (b, lz), (a, a), (lx, b), (lx, -b), (a, -a), (b, -lz), (-b, -lz), (-a, -a), (-lx, -b), (-lx, b)]
    v, f = [], []
    k = .82                                             # bevel
    for s in (-1, 1):
        for i in range(12):
            (x0, z0), (x1, z1) = o[i], o[(i + 1) % 12]
            for t in ([(0, s * h * 1.25, 0), (x0 * k, s * h, z0 * k), (x1 * k, s * h, z1 * k)], [(x0 * k, s * h, z0 * k), (x0, s * h * .5, z0), (x1, s * h * .5, z1)], [(x0 * k, s * h, z0 * k), (x1, s * h * .5, z1), (x1 * k, s * h, z1 * k)]):
                f.append([len(v), len(v) + 1, len(v) + 2])
                v += t
    for i in range(12):
        (x0, z0), (x1, z1) = o[i], o[(i + 1) % 12]
        for t in ([(x0, -h * .5, z0), (x0, h * .5, z0), (x1, h * .5, z1)], [(x0, -h * .5, z0), (x1, h * .5, z1), (x1, -h * .5, z1)]):
            f.append([len(v), len(v) + 1, len(v) + 2])
            v += t
    return ply(name, np.array(v), np.array(f))


# ---- Santa hat ------------------------------------------------------------------------------------------------------------
# rim centre (x, y, z), radius, height, lean of the rim (degrees, to the right), side the tip falls to
HAT = dict(pawn=((0, 0, .600), .148, .30, -8, 1), knight=((.015, .0, .745), .135, .30, 14, 1), bishop=((0, 0, .690), .176, .34, -8, 1), rook=((0, 0, .800), .245, .34, -7, 1),
           queen=((.01, .07, .850), .165, .36, -5, 1), king=((.03, .235, .775), .215, .40, 6, 1))


def hat(kind):
    (cx, cy, cz), R, h, lean, side = HAT[kind]
    rng = np.random.default_rng(KINDS.index(kind) + 3)
    a = math.radians(lean)
    up, rt = V(math.sin(a), 0, math.cos(a)), V(math.cos(a), 0, -math.sin(a))
    c = V(cx, cy, cz)
    fr = V(0, -1, 0)
    t = np.linspace(0, 1, 70)[:, None]
    p = [c - up * .01, c + up * h * .75, c + up * h * 1.18 + rt * side * R * .55, c + up * h * .62 + rt * side * R * 1.42 + fr * R * .35]
    P = (1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1] + 3 * t * t * (1 - t) * p[2] + t ** 3 * p[3]
    r = R * (1 - t[:, 0]) ** .78 * .985 + .020
    ph = rng.uniform(0, 6.28, 4)

    def warp(s, q):
        b = np.exp(-((s - .52) / .20) ** 2)
        return (1 + .10 * b * np.sin(s * 34 + ph[0] + 1.2 * np.cos(q + ph[1])) * (.6 + .4 * np.cos(q)) + .030 * np.sin(3 * q + s * 9 + ph[2]) * np.sin(np.pi * s) + .018 * np.sin(5 * q - s * 14 + ph[3]) * np.sin(np.pi * s))
    d = dict(cone=dict(type="ply", filename=tube(f"hat_{kind}", P, r, 96, warp), bsdf=FELT))
    # rim
    k = .030 + .115 * R
    q = np.linspace(0, 2 * np.pi, 97)
    y = nrm(np.cross(up, rt))
    ring = c + (np.cos(q)[:, None] * rt + np.sin(q)[:, None] * y) * (R + .006) + up * k * .55
    d["rim"] = dict(type="ply", filename=tube(f"rim_{kind}", ring, k * .80, 24), bsdf=FUR)
    n = int(5200 * R / .15)
    q, w = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)
    o = np.cos(q)[:, None] * rt + np.sin(q)[:, None] * y
    dd = np.cos(w)[:, None] * o + np.sin(w)[:, None] * up
    d["rimfur"] = strands(f"rimfur_{kind}", c + o * (R + .006) + up * k * .55 + dd * k * .78, dd, .030, .0024, rng)
    # bobble
    b, rb = P[-1] + V(0, 0, -.012), .040 + .085 * R
    d["bob"] = dict(type="sphere", center=b.tolist(), radius=rb * .86, bsdf=FUR)
    dd = rng.normal(0, 1, (3000, 3))
    dd /= np.linalg.norm(dd, axis=1, keepdims=True)
    d["bobfur"] = strands(f"bobfur_{kind}", b + dd * rb * .84, dd, .028, .0023, rng)
    if kind == "king":                                  # only the kings wear gold: a tall cross in front of the hat and a band round the crown
        d["cross"] = dict(type="ply", filename=cross("kcross", .040, .076, .160, .190, .036), to_world=M().translate([0, -.02, 1.02]), bsdf=TRIM)
        q = np.linspace(0, 2 * np.pi, 97)
        d["band"] = dict(type="ply", filename=tube("kband", np.c_[.296 * np.cos(q), .296 * np.sin(q), np.full(97, .737)], .022, 20), bsdf=TRIM)
    return d


# ---- light ----------------------------------------------------------------------------------------------------------------
def lamp(o, t, a, b, e):
    up = [0, 0, 1] if math.hypot(o[0] - t[0], o[1] - t[1]) > 1e-3 else [0, 1, 0]
    return dict(type="rectangle", to_world=M().look_at(origin=list(o), target=list(t), up=up) @ M().scale([a, b, 1]), emitter=dict(type="area", radiance=rgb(*e)))


LIGHT = dict(
    cold_w=[((2.6, -4.8, 4.6), 1.5, 1.5, (4.7, 6.0, 7.8)), ((-3.4, 1.4, 2.0), .5, 2.0, (4, 7, 12)), ((0, 1.8, 5.0), 1.2, .7, (3, 4, 6))],
    cold_b=[((3.2, -3.4, 3.8), 1.3, 1.5, (9, 12, 16)), ((-3.6, .8, 1.6), .45, 2.2, (14, 23, 36)), ((3.4, 2.0, 1.4), .38, 2.0, (13, 18, 25)), ((-2.4, -4.4, 1.0), .5, 1.6, (1.8, 2.6, 4))],
    warm_w=[((-2.0, -5.2, 4.4), 1.5, 1.5, (8.6, 7.6, 6.0)), ((3.6, .6, 1.8), .45, 2.0, (9, 4.0, 2.4)), ((-3.6, 1.6, 1.4), .40, 2.0, (4, 7, 4)), ((0, 1.6, 5.0), 1.2, .7, (6, 5, 3.6))],
    warm_b=[((-3.2, -3.6, 3.8), 1.3, 1.5, (14, 12, 9)), ((3.6, .9, 1.6), .45, 2.2, (36, 15, 8)), ((-3.4, 1.8, 1.4), .38, 2.0, (13, 20, 11)), ((2.4, -4.4, 1.2), .5, 1.6, (3.4, 2.9, 2.2))])
ENV = dict(cold_w=(.075, .115, .20), cold_b=(.03, .048, .085), warm_w=(.13, .115, .095), warm_b=(.055, .048, .038))


def lights(key, aim):
    d = dict(env=dict(type="constant", radiance=rgb(*ENV[key])))
    for i, (o, a, b, e) in enumerate(LIGHT[key]):
        d[f"l{i}"] = lamp((o[0], o[1], o[2] + aim), (0, 0, aim), a, b, e)
    return d


def srgb(x):
    return np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 1e-9, None) ** (1 / 2.4) - .055)


def shade(l, contrast=.45):
    l = l / (1 + .22 * l) * 1.22
    v = srgb(np.clip(l, 0, 1))
    return np.clip(v + contrast * (v - .5) * v * (1 - v) * 2, 0, 1)


def ortho(cx, cz, w, h, pitch, D=60.):
    """long lens; the picture is w x h units, its middle at (cx, 0, cz)"""
    p = math.radians(pitch)
    fw, up = V(0, math.cos(p), -math.sin(p)), [0, math.sin(p), math.cos(p)]
    t = V(cx, 0, cz)
    return dict(o=(t - fw * D).tolist(), t=t.tolist(), up=up, fov=2 * math.degrees(math.atan(h / 2 / D)))


def shoot(d, c, W, H, spp, depth=6, seed=0):
    sensor = dict(type="perspective", fov=c["fov"], fov_axis="y", near_clip=.05, far_clip=400., to_world=M().look_at(origin=c["o"], target=c["t"], up=c["up"]),
                  film=dict(type="hdrfilm", width=W, height=H, pixel_format="rgb", rfilter=dict(type="box")), sampler=dict(type="independent", sample_count=16))
    s = mi.load_dict(dict(d, type="scene", sensor=sensor))
    it = mi.load_dict(dict(type="aov", aovs="al:albedo,nn:sh_normal", img=dict(type="path", max_depth=depth, hide_emitters=True)))
    a = np.array(mi.render(s, integrator=it, spp=spp, seed=seed)).astype(np.float32)
    col, alb, n = a[..., :3], a[..., 3:6], a[..., 6:9]
    f = lambda x: np.ascontiguousarray(np.nan_to_num(x).astype(np.float32))
    col = denoise(f(np.clip(col, 0, 60)), albedo=f(np.clip(alb, 0, 1)), normal=f(n), hdr=True)
    # coverage: the same shapes, all white, and what the sky adds behind them is taken off again
    e = {k: dict(v, bsdf=dict(type="diffuse", reflectance=rgb(1.))) for k, v in d.items() if isinstance(v, dict) and "bsdf" in v}
    s = mi.load_dict(dict(e, type="scene", sensor=sensor))
    al = np.clip(np.array(mi.render(s, integrator=mi.load_dict(dict(type="aov", aovs="al:albedo")), spp=48, seed=seed + 1)).astype(np.float32)[..., -1], 0, 1)
    sky = np.array(d["env"]["radiance"]["value"], np.float32)
    return np.clip(col - (1 - al)[..., None] * sky, 0, None), al, alb


def save(name, col, al, gain=1.0, contrast=.45):
    """straight alpha, sRGB; pixels outside keep the edge colour"""
    v = shade(np.clip(col / np.maximum(al, 1 / 64)[..., None] * gain, 0, 40), contrast)
    g = np.round(v * 255).astype(np.uint8)
    m = (al > .5).astype(np.uint8)
    if m.any() and not m.all():
        _, lab = cv2.distanceTransformWithLabels(1 - m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros((lab.max() + 1, 3), np.uint8)
        lut[lab[m > 0]] = g[m > 0]
        g = np.where(m[..., None] > 0, g, lut[lab])
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / f"{name}.png"), np.dstack([g[..., ::-1], np.round(al * 255).astype(np.uint8)]), [cv2.IMWRITE_PNG_COMPRESSION, 1])


# ---- pieces ---------------------------------------------------------------------------------------------------------------
def verts(k):
    f = open(MESH / f"{k}.ply", "rb")
    n = 0
    while True:
        s = f.readline().decode().strip()
        if s.startswith("element vertex"):
            n = int(s.split()[-1])
        if s == "end_header":
            break
    return np.frombuffer(f.read(n * 24), "<f4").reshape(n, 6)[:, :3]


YAW = dict(knight=24)


def body(k, col):
    return dict(type="ply", filename=str(MESH / f"{k}_c.ply"), to_world=M().rotate([0, 0, 1], YAW.get(k, 0)), bsdf=BLACK if col == "b" else WHITE)


def pieces(only=None, spp=128):
    GAIN = dict(cold_w=1.12, cold_b=1.35, warm_w=.92, warm_b=1.25)
    p = math.radians(PITCH)
    for k in only or KINDS:
        top = verts(k + "_c")[:, 2].max()
        # the same picture frame for all four versions of a kind
        hi, lo, wd = (top + (.46 if k in ("rook", "queen") else .34)) * math.cos(p) + .20 * math.sin(p), -.36 * math.sin(p) - .06, .50
        W, H = int(2 * wd * U), int(math.ceil((hi - lo) * U))
        c = ortho(0, (hi + lo) / 2 / math.cos(p), 2 * wd, H / U, PITCH)
        np.save(OUT / f"foot_{k}.npy", V(W / 2, H / 2 + (hi + lo) / 2 * U, U))
        ht = hat(k)
        for col in "wb":
            for lt in ("cold", "warm"):
                q = f"{lt}_{col}"
                L = lights(q, top * .5)
                a, al, _ = shoot(dict(L, p=body(k, col)), c, W, H, spp)
                save(f"{q}_{k}", a, al, GAIN[q])
            a, al, _ = shoot(dict(L, p=body(k, col), **ht), c, W, H, spp)
            save(f"hat_{col}_{k}", a, al, GAIN[q] * (1 if col == "w" else .62))
            if col == "b":                              # the hat must look the same on both sides: take the body from the darker light
                a2, al2, _ = shoot(dict(lights("warm_w", top * .5), p=body(k, col), **ht), c, W, H, spp)
                blk = {n: dict(v, bsdf=dict(type="diffuse", reflectance=rgb(1.))) for n, v in ht.items()}
                _, _, m = shoot(dict(L, p=dict(body(k, col), bsdf=dict(type="diffuse", reflectance=rgb(0.))), **blk), c, W, H, 48)
                m = np.clip(m[..., :1], 0, 1)
                save(f"hat_{col}_{k}", a * GAIN["warm_b"] * (1 - m) + a2 * GAIN["warm_w"] * m, al)
                np.save(OUT / f"hatmask_b_{k}.npy", (m[..., 0] * 255).astype(np.uint8))
            else:
                blk = {n: dict(v, bsdf=dict(type="diffuse", reflectance=rgb(1.))) for n, v in ht.items()}
                _, _, m = shoot(dict(L, p=dict(body(k, col), bsdf=dict(type="diffuse", reflectance=rgb(0.))), **blk), c, W, H, 48)
                np.save(OUT / f"hatmask_w_{k}.npy", (np.clip(m[..., 0], 0, 1) * 255).astype(np.uint8))
        print(k, W, H, flush=True)


# ---- the present ----------------------------------------------------------------------------------------------------------
def paper_tex():
    """red wrapping paper with small gold and white snow crystals, sRGB"""
    n = 700
    a = np.zeros((n, n, 3), np.float32) + np.array([.80, .055, .085], np.float32)
    im = (a * 255).astype(np.uint8)
    rng = np.random.default_rng(5)
    for j in range(4):
        for i in range(4):
            x, y = (i + .3 + (j % 2) * .5) * n / 4 % n, (j + .5) * n / 4
            r, col = (44, (255, 214, 120)) if j % 2 else (32, (255, 236, 232))
            for q in range(6):
                t = q * math.pi / 3 + rng.uniform(0, .5) * 0
                e = (x + r * math.cos(t), y + r * math.sin(t))
                cv2.line(im, (int(x * 16), int(y * 16)), (int(e[0] * 16), int(e[1] * 16)), col, 7, cv2.LINE_AA, 4)
                for s in (-1, 1):
                    m = (x + r * .55 * math.cos(t), y + r * .55 * math.sin(t))
                    g = (m[0] + r * .38 * math.cos(t + s * .9), m[1] + r * .38 * math.sin(t + s * .9))
                    cv2.line(im, (int(m[0] * 16), int(m[1] * 16)), (int(g[0] * 16), int(g[1] * 16)), col, 5, cv2.LINE_AA, 4)
    p = OUT / "paper.png"
    cv2.imwrite(str(p), im[..., ::-1])
    return dict(type="twosided", b=dict(type="principled", base_color=dict(type="bitmap", filename=str(p)), roughness=.32, specular=.5, clearcoat=.5, clearcoat_gloss=.85))


def strip(name, P, side, w):
    """ribbon: a curve with a width along 'side' (one vector or one per point)"""
    P = np.asarray(P, float)
    side = np.broadcast_to(np.asarray(side, float), P.shape)
    w = np.broadcast_to(np.asarray(w, float), (len(P),))
    s = np.linspace(-1, 1, 9)
    T = np.gradient(P, axis=0)
    n = np.cross(T, side)
    n /= np.maximum(1e-9, np.linalg.norm(n, axis=1, keepdims=True))
    v = P[:, None] + side[:, None] * (s[None, :, None] * w[:, None, None] / 2) + n[:, None] * (.06 * w[:, None, None] * (1 - s[None, :, None] ** 2))
    return ply(name, v.reshape(-1, 3), grid_faces(len(P), 9))


def bow(z):
    d = {}
    t = np.linspace(0, 1, 60)
    k = 0
    for ang, L, h, w in ((-8, .36, .26, .16), (172, .36, .26, .16), (52, .27, .30, .14), (232, .27, .30, .14), (112, .27, .30, .14), (292, .27, .30, .14)):
        a = math.radians(ang)
        o, s = V(math.cos(a), math.sin(a), 0), V(-math.sin(a), math.cos(a), 0)
        q = 2 * np.pi * t
        x = L * (1 - np.cos(q)) / 2
        y = h * (.55 * (1 - np.cos(q)) / 2 - .46 * np.sin(q) * np.sin(q / 2))
        P = o * x[:, None] + V(0, 0, 1) * (y + z + .01)[:, None]
        d[f"bow{k}"] = dict(type="ply", filename=strip(f"bow{k}_{int(z * 1000)}", P, s, w * (.45 + .55 * np.sin(np.pi * t) ** .6)), bsdf=GOLD)
        k += 1
    for ang in (-28, 205):
        a = math.radians(ang)
        o, s = V(math.cos(a), math.sin(a), 0), V(-math.sin(a), math.cos(a), 0)
        P = o * (.40 * t)[:, None] + V(0, 0, 1) * (z + .018 + .05 * np.sin(np.pi * t * 1.5) ** 2)[:, None]
        d[f"bow{k}"] = dict(type="ply", filename=strip(f"bow{k}_{int(z * 1000)}", P, s, .11), bsdf=GOLD)
        k += 1
    d["knot"] = dict(type="sphere", to_world=M().translate([0, 0, z + .05]) @ M().scale([.065, .065, .055]), bsdf=GOLD)
    return d


BW, BH, RB = .40, .66, .075                             # half width, height, half width of the ribbon
BYAW = 24


def quad(T, bs, w, h):
    """panel: w wide, h high, standing on its lower edge at the origin of T, facing -y"""
    return dict(type="cube", to_world=T @ M().translate([0, 0, h / 2]) @ M().scale([w / 2, .008, h / 2]), bsdf=bs)


def present(paper, fold=1.0, lid=0.0, tilt=0.0, bowed=True, glow=0.0, queen=None, lidon=True):
    """fold 0: the paper lies open, 1: closed; lid: height of the lid above its place"""
    R = M().rotate([0, 0, 1], BYAW)
    d = {}
    for i in range(4):
        f = min(1, max(0, fold * 1.45 - .15 * i))
        f = f * f * (3 - 2 * f)
        T = R @ M().rotate([0, 0, 1], 90 * i) @ M().translate([0, -BW, 0]) @ M().rotate([1, 0, 0], 92 * (1 - f))
        d[f"s{i}"] = quad(T, paper, 2 * BW, BH)
        d[f"r{i}"] = dict(type="cube", to_world=T @ M().translate([0, -.010, BH / 2]) @ M().scale([RB, .006, BH / 2]), bsdf=SATIN)
    if lidon:
        T = R @ M().translate([0, 0, BH + lid]) @ M().rotate([0, 1, 0], tilt)
        d["lid"] = dict(type="cube", to_world=T @ M().translate([0, 0, -.04]) @ M().scale([BW + .035, BW + .035, .075]), bsdf=paper)
        for i, (a, b) in enumerate(((RB, BW + .042), (BW + .042, RB))):
            d[f"lr{i}"] = dict(type="cube", to_world=T @ M().translate([0, 0, -.04]) @ M().scale([a, b, .082]), bsdf=SATIN)
        for k, v in bow(.045).items():
            d[k] = dict(v, to_world=T @ v["to_world"] if "to_world" in v else T)
    if glow:
        d["glow"] = dict(type="rectangle", to_world=R @ M().translate([0, 0, BH * .72]) @ M().scale([BW * .8, BW * .8, 1]), emitter=dict(type="area", radiance=rgb(26 * glow, 16 * glow, 5 * glow)))
    if queen:
        d["q"] = dict(body("queen", "b"), to_world=M().scale(queen))
    return d


def box(spp=96):
    paper = paper_tex()
    p = 34
    w, hi, lo = 1.40, 1.75, -.85
    W, H = int(2 * w * U), int((hi - lo) * U)
    c = ortho(0, (hi + lo) / 2 / math.cos(math.radians(p)), 2 * w, H / U, p)
    np.save(OUT / "foot_box.npy", V(W / 2, H / 2 + (hi + lo) / 2 * U, U))
    L = lights("cold_w", .4)
    L["env"] = dict(type="constant", radiance=rgb(.12, .13, .18))
    L["l0"] = lamp((2.6, -4.8, 5.0), (0, 0, .4), 1.6, 1.6, (8.5, 8.4, 8.6))
    N = 16
    for i in range(N):                                  # wrapping
        u = i / (N - 1)
        f = min(1, u / .62)
        l = max(0., 1 - max(0, (u - .30) / .62)) ** 1.6 * 1.0 if u < .92 else 0
        d = present(paper, f, l, tilt=14 * l, queen=1 - .34 * min(1, u / .5), lidon=u > .28)
        a, al, _ = shoot(dict(L, **d), c, W, H, spp)
        save(f"wrap_{i:02d}", a, al, .74)
        print("wrap", i, flush=True)
    for i, (l, g, t) in enumerate(((0, 0, 0), (.035, .5, 3), (.075, .9, -4), (.13, 1.3, 2))):
        a, al, _ = shoot(dict(L, **present(paper, 1, l, t, glow=g)), c, W, H, spp)
        save(f"box_{i}", a, al, .74)
        print("box", i, flush=True)


def lid(spp=64):
    c = ortho(0, (1.75 - .85) / 2 / math.cos(math.radians(34)), 2.8, 2.6, 34)
    L = lights("warm_w", .4)
    d = {k: v for k, v in present(paper_tex(), 1, 0).items() if k[:3] in ("lid", "lr0", "lr1", "bow", "kno")}
    a, al, _ = shoot(dict(L, **d), c, int(2.8 * U), int(2.6 * U), spp)
    save("lid", a, al, .74)


# ---- star, bulbs, baubles ---------------------------------------------------------------------------------------------------
BULB = dict(red=(.75, .015, .02), gold=(.95, .52, .06), green=(.02, .50, .10), blue=(.03, .20, .80))


def extras():
    a = np.arange(10) * math.pi / 5 + math.pi / 2
    r = np.where(np.arange(10) % 2 == 0, .5, .215)
    o = np.c_[r * np.cos(a), np.zeros(10), r * np.sin(a)]
    v, f = [], []
    for s in (-1, 1):                                   # flat facets: every triangle has its own corners
        for i in range(10):
            t = [o[i], o[(i + 1) % 10], V(0, s * .15, 0)]
            f.append([len(v), len(v) + 1, len(v) + 2] if s < 0 else [len(v) + 1, len(v), len(v) + 2])
            v += t
    p = ply("star", np.array(v), np.array(f))
    au = dict(type="twosided", b=dict(type="principled", base_color=rgb(1.0, .60, .12), metallic=.9, roughness=.36, specular=.6))
    W = 420
    L = dict(env=dict(type="constant", radiance=rgb(.42, .32, .20)), a=lamp((-3.2, -4, 2.6), (0, 0, 0), 1.7, 1.7, (15, 13, 9)), b=lamp((3.6, -3.4, 1.0), (0, 0, 0), .9, 1.8, (10, 6.4, 3)), e=lamp((.6, -3.4, -3.4), (0, 0, 0), 1.4, 1.2, (4.5, 2.6, 1.1)), g=lamp((.6, -5, 3.6), (0, 0, 0), 1.1, 1.1, (9, 8, 6)))
    for i in range(13):
        y = -60 + 10 * i
        c, al, _ = shoot(dict(L, s=dict(type="ply", filename=p, to_world=M().rotate([0, 0, 1], y), bsdf=au)), ortho(0, 0, 1.15, 1.15, 0), W, W, 96)
        save(f"star_{i:02d}", c, al, .85)
    L = lights("warm_w", 0)
    t = np.linspace(0, 1, 50)
    prof = np.c_[.5 * np.sin(np.pi * t) ** .75 * (1 - .42 * t), t]                                                  # C9 bulb, points up
    for n, col in BULB.items():
        m = dict(type="principled", base_color=rgb(*col), roughness=.12, specular=.7, clearcoat=1.0, clearcoat_gloss=.97)
        q = tube(f"bulb_{n}", np.c_[np.zeros(50), np.zeros(50), t * .72 - .16], np.maximum(.002, prof[:, 0] * .52), 48)
        s = tube("socket", [[0, 0, -.42], [0, 0, -.30], [0, 0, -.12], [0, 0, -.08]], [.10, .13, .13, .10], 32)
        e = dict(type="twosided", b=dict(type="principled", base_color=rgb(.012, .06, .03), roughness=.5))
        c, al, _ = shoot(dict(L, b=dict(type="ply", filename=q, bsdf=dict(type="twosided", b=m)), s=dict(type="ply", filename=s, bsdf=e)), ortho(0, .07, 1.2, 1.2, 20), 160, 160, 128)
        save(f"bulb_{n}", c, al, .95)
        cap = tube("cap", [[0, 0, .36], [0, 0, .37], [0, 0, .47], [0, 0, .48]], [.02, .11, .11, .02], 32)
        c, al, _ = shoot(dict(L, b=dict(type="sphere", radius=.40, bsdf=m), s=dict(type="ply", filename=cap, bsdf=GOLD)), ortho(0, .03, 1.0, 1.0, 40), 160, 160, 128)
        save(f"ball_{n}", c, al, .95)
    print("extras", flush=True)


# ---- the two boards, from straight above ------------------------------------------------------------------------------------
def fbm(n, seed, base=4, octs=6, gain=.55):
    r = np.random.default_rng(seed)
    a, k = np.zeros((n, n), np.float32), 1.0
    for o in range(octs):
        m = base * 2 ** o
        if m > n:
            break
        a += k * cv2.resize(cv2.copyMakeBorder(r.normal(0, 1, (m, m)).astype(np.float32), 2, 2, 2, 2, cv2.BORDER_WRAP), (n, n), interpolation=cv2.INTER_CUBIC)
        k *= gain
    return a / a.std()


def cracks(n, seed, cells, wob):
    """ridges between warped cells, 0..1"""
    r = np.random.default_rng(seed)
    q = np.full((n, n), 255, np.uint8)
    p = r.integers(0, n, (cells, 2))
    q[p[:, 1], p[:, 0]] = 0
    _, lab = cv2.distanceTransformWithLabels(q, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    e = (cv2.morphologyEx(lab.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0).astype(np.float32)
    y, x = np.mgrid[:n, :n].astype(np.float32)
    return cv2.remap(e, x + wob * fbm(n, seed + 1, 6), y + wob * fbm(n, seed + 2, 6), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


TN = 2000                                               # board texture: 250 px a square


def squares(kind):
    j, i = np.mgrid[:TN, :TN] // 250
    dark = (i + j) % 2 == 1                             # h1 top left is a light square
    y, x = np.mgrid[:TN, :TN] % 250
    e = np.minimum(np.minimum(x, 249 - x), np.minimum(y, 249 - y)).astype(np.float32)
    lin = lambda *c: np.array(c, np.float32)
    if kind == "a":
        f, g = fbm(TN, 1, 5), fbm(TN, 2, 24)
        a = np.where(dark[..., None], lin(.066, .185, .37), lin(.62, .76, .90))
        a = a * (1 + (.13 * f + .05 * g)[..., None] * np.where(dark[..., None], 1.3, .5))
        c = cv2.GaussianBlur(cracks(TN, 5, 60, 26), (0, 0), .8) * np.clip(.35 + .5 * fbm(TN, 9, 5), 0, 1)
        fr = np.exp(-e / np.clip(15 + 8 * f, 5, 34)) * np.clip(.55 + .35 * g + .3 * fbm(TN, 11, 90), 0, 1.2)            # frost creeps in from the edges
        m = np.clip(.50 * c * np.where(dark, 1, .5) + .62 * fr + .16 * np.clip(fbm(TN, 21, 12) - .9, 0, 2) * np.clip(1 + .8 * fbm(TN, 22, 160), 0, 3), 0, .92)[..., None]
        a = a * (1 - m) + lin(.80, .90, .98) * m
    else:
        # lacquered wood: grain along x, a little gold line round every square
        y2, x2 = np.mgrid[:TN, :TN].astype(np.float32)
        g = cv2.remap(fbm(TN, 31, 4, 8), ((x2 * .05 + 40 * (i % 3)) % TN).astype(np.float32), ((y2 * .9 + 18 * fbm(TN, 32, 3, 3)) % TN).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        a = np.where(dark[..., None], lin(.008, .125, .050), lin(.78, .68, .50))
        a = a * (1 + .10 * g[..., None] * np.where(dark[..., None], 1.5, .55))
        k = np.exp(-((e - 9) / 1.6) ** 2)[..., None] * np.where(dark[..., None], .55, .0)
        a = a * (1 - k) + lin(.80, .52, .16) * k
        a = a * (1 - .5 * np.exp(-e / 1.6)[..., None])
    v = np.round(srgb(np.clip(a, 0, 1)) * 255).astype(np.uint8)
    v = v[::-1]                                         # v runs upwards
    p = OUT / f"tex_{kind}.png"
    cv2.imwrite(str(p), v[..., ::-1])
    return dict(type="bitmap", filename=str(p))


def snow(name, seed, dens, width=.46, off=.20, hgt=.20):
    """snow lying on the frame: a height field, only where there is some"""
    n = 1100
    s = np.linspace(-.94, 8.94, n)
    x, y = np.meshgrid(s, s)
    d = np.maximum(np.abs(x - 4), np.abs(y - 4)) - 4    # distance outside the squares
    q = np.hypot(np.maximum(np.abs(x - 4) - 4.0, 0), np.maximum(np.abs(y - 4) - 4.0, 0))
    d = np.where(d > 0, q, d)
    f1, f2, f3 = (fbm(n, seed + i, b) for i, b in ((0, 9), (1, 26), (2, 90)))
    w = width * (1 + .30 * f1)
    prof = 1 - ((d - off) / np.maximum(.05, w * .72)) ** 2
    h = np.where(prof > 0, np.sqrt(np.maximum(prof, 0)), prof) * hgt * (1 + .12 * f2) + .0022 * f3 + .006 * f2 + (dens - 1) * .35 + .10 * (f1 * (1.6 - dens))
    h = np.where(d < -.34, -1, h)
    h = cv2.GaussianBlur(h.astype(np.float32), (0, 0), 4.0) + .0011 * fbm(n, seed + 7, 260, 2)
    f = grid_faces(n, n)
    v = np.dstack([x, 8 - y, h]).reshape(-1, 3)
    keep = (v[f][:, :, 2] > -.02).all(1)
    f = f[keep][:, ::-1]
    used = np.unique(f)
    m = np.zeros(len(v), int)
    m[used] = np.arange(len(used))
    return dict(type="ply", filename=ply(name, v[used], m[f]), bsdf=dict(type="twosided", b=dict(type="principled", base_color=rgb(.90, .92, .95), roughness=.6, specular=.3, sheen=.4)))


def candy():
    """the frame: one round stick per side, red and white with a thin green line"""
    n = 512
    y, x = np.mgrid[:n, :n] / n
    s = (y + x) % 1.0
    a = np.ones((n, n, 3), np.float32) * np.array([.93, .90, .86], np.float32)
    a[(s < .46)] = (.74, .012, .030)
    a[(s > .66) & (s < .74)] = (.74, .03, .04)
    a = cv2.GaussianBlur(np.tile(a, (3, 3, 1)), (0, 0), 1.5)[n:2 * n, n:2 * n]
    p = OUT / "candy.png"
    cv2.imwrite(str(p), np.round(srgb(a) * 255).astype(np.uint8)[..., ::-1])
    m = dict(type="twosided", b=dict(type="principled", base_color=dict(type="bitmap", filename=str(p)), roughness=.16, specular=.6, clearcoat=1.0, clearcoat_gloss=.95))
    r, o = .165, .215
    c = [(-o, -o), (8 + o, -o), (8 + o, 8 + o), (-o, 8 + o)]
    P = []
    R = .22
    for k in range(4):                                  # rounded corners, one closed stick
        p0, p1, p2 = V(*c[k - 1]), V(*c[k]), V(*c[(k + 1) % 4])
        a, b = p1 + nrm(p0 - p1) * R, p1 + nrm(p2 - p1) * R
        t = np.linspace(0, 1, 24)[:, None]
        P.append((1 - t) ** 2 * a + 2 * t * (1 - t) * p1 + t * t * b)
        q = p2 + nrm(p1 - p2) * R
        P.append(b + (q - b) * np.linspace(0, 1, 180)[1:-1, None])
    P = np.vstack(P)
    P = np.vstack([P, P[:1]])
    return dict(type="ply", filename=tube("candy", np.c_[P, np.full(len(P), .13)], r, 48, uvs=1.55), bsdf=m)


PU, PM = 232, .95                                       # plate: px a square, margin in squares


def plates(which="ab", spp=64):
    S = 8 + 2 * PM
    N = int(S * PU)
    c = dict(o=[4, 4, 80], t=[4, 4, 0], up=[0, 1, 0], fov=2 * math.degrees(math.atan(S / 2 / 80)))
    for k in which:
        sl = dict(type="rectangle", to_world=M().translate([4, 4, 0]) @ M().scale([4, 4, 1]), bsdf=dict(type="principled", base_color=squares(k), roughness=.30 if k == "a" else .34, specular=.35, clearcoat=.35, clearcoat_gloss=.8))
        d = dict(board=sl)
        if k == "a":
            navy = dict(type="principled", base_color=rgb(.020, .055, .13), roughness=.4, specular=.4)
            for i, (x, y, a, b) in enumerate(((4, -.2, 4.4, .2), (4, 8.2, 4.4, .2), (-.2, 4, .2, 4.4), (8.2, 4, .2, 4.4))):
                d[f"f{i}"] = dict(type="cube", to_world=M().translate([x, y, .02]) @ M().scale([a, b, .10]), bsdf=navy)
            d["snow"] = snow("snow_a", 41, .97, .42, .24, .24)
            L = dict(env=dict(type="constant", radiance=rgb(.13, .19, .32)), k=lamp((15, 17, 7.5), (4, 4, 0), 1.6, 1.6, (118, 145, 186)), r=lamp((-6, -2, 5), (4, 4, 0), 1.5, 3, (8, 15, 30)))
            g = .47
        else:
            d["base"] = dict(type="cube", to_world=M().translate([4, 4, -.06]) @ M().scale([4.22, 4.22, .05]), bsdf=dict(type="diffuse", reflectance=rgb(.03, .008, .008)))
            d["candy"] = candy()
            d["snow"] = snow("snow_b", 55, .62, .40, .26, .26)
            L = dict(env=dict(type="constant", radiance=rgb(.34, .30, .25)), k=lamp((-5, 15, 10), (4, 4, 0), 2.4, 2.4, (92, 78, 56)), r=lamp((15, 0, 6), (4, 4, 0), 1.5, 3, (26, 9, 5)))
            g = .50
        a, al, _ = shoot(dict(L, **d), c, N, N, spp)
        save(f"plate_{k}", a, al, g)
        print("plate", k, N, a[N // 2 - 100:N // 2 + 100, N // 2 - 100:N // 2 + 100].mean((0, 1)), flush=True)


# ---- firs -----------------------------------------------------------------------------------------------------------------
def fir(seed, h=3.2):
    rng = np.random.default_rng(seed)
    root, dirs, ln = [], [], []
    sn = {}
    z, k = .22, 0
    while z < h * .985:
        u = z / h
        L = (1 - u) ** .85 * h * .30 + .03
        nb = int(7 + 7 * (1 - u))
        a0 = rng.uniform(0, 6.28)
        for i in range(nb):
            a = a0 + i * 6.283 / nb + rng.normal(0, .14)
            l = L * rng.uniform(.78, 1.12)
            o = V(math.cos(a), math.sin(a), 0)
            m = max(4, int(l * 60))
            t = np.linspace(.06, 1, m)[:, None]
            P = V(0, 0, z) + o * l * t + V(0, 0, 1) * (-.40 * l * t + .22 * l * t ** 2.4)          # boughs hang, tips rise
            s = V(-o[1], o[0], 0)
            for sg in (-1, 1):                          # twigs left and right of the bough
                w = (.34 * l * (1 - t) ** .7 + .035)
                for q in range(9):
                    g = rng.uniform(.15, 1, (m, 1))
                    root.append(P + s * sg * w * g * .8 + o * w * g * .5 + V(0, 0, -.10) * w * g)
                    v = s * sg * rng.uniform(.1, 1, (m, 1)) + o * rng.uniform(.3, 1, (m, 1)) + rng.normal(0, .30, (m, 3)) + V(0, 0, -.15)
                    dirs.append(v / np.linalg.norm(v, axis=1, keepdims=True))
                    ln.append(np.full(m, .055 + .02 * (1 - u)))
            if rng.random() < .8:                      # snow lies on the outer half
                c = P[int(m * .55)] + V(0, 0, .022)
                e = math.degrees(a)
                sn[f"n{k}"] = dict(type="sphere", to_world=M().translate(c.tolist()) @ M().rotate([0, 0, 1], e) @ M().rotate([0, 1, 0], 14) @ M().scale([l * .30, l * .070 + .014, .014 + .014 * l]), bsdf=SNOW)
                c = P[int(m * .86)] + V(0, 0, .015)
                sn[f"m{k}"] = dict(type="sphere", to_world=M().translate(c.tolist()) @ M().rotate([0, 0, 1], e) @ M().scale([l * .14, l * .060 + .010, .011 + .010 * l]), bsdf=SNOW)
                k += 1
        z += .088 * h / 3.2 * (1.25 - .65 * u)
    root, dirs, ln = np.vstack(root), np.vstack(dirs), np.concatenate(ln)
    f = TMP / f"fir_{seed}.txt"
    TMP.mkdir(parents=True, exist_ok=True)
    q = np.stack([root + dirs * ln[:, None] * a for a in (-.33, 0, .5, 1, 1.33)], 1)
    with open(f, "w") as g:
        g.write("\n".join("".join("%.4f %.4f %.4f %.4f\n" % (*x, w) for x, w in zip(c, (.0048, .0048, .0045, .0032, .002))) for c in q))
    d = dict(needles=dict(type="bsplinecurve", filename=str(f), bsdf=dict(type="twosided", b=dict(type="diffuse", reflectance=rgb(.030, .085, .070)))),
             trunk=dict(type="cylinder", p0=[0, 0, 0], p1=[0, 0, h * .9], radius=.05, bsdf=dict(type="twosided", b=dict(type="diffuse", reflectance=rgb(.06, .035, .02)))))
    print("fir", seed, len(root), "needles", flush=True)
    return dict(d, **sn)


SNOW = dict(type="principled", base_color=rgb(.86, .90, .95), roughness=.7, specular=.2)


def trees(spp=48):
    h = 3.2
    W, H = 720, 1080
    for s in (1, 2, 3):
        L = dict(env=dict(type="constant", radiance=rgb(.055, .085, .16)), k=lamp((4.5, 1.0, 6.5), (0, 0, 1.6), 1.2, 1.2, (34, 46, 66)), r=lamp((-5, -4, 3), (0, 0, 1.6), 1.6, 1.6, (1.6, 2.6, 5)))
        a, al, _ = shoot(dict(L, **fir(s, h)), ortho(0, h / 2, 2.25, h * 1.05, 6), W, H, spp)
        save(f"fir_{s}", a, al, .95)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    w = sys.argv[1]
    if w == "pieces":
        pieces(sys.argv[2].split(",") if len(sys.argv) > 2 else None, int(sys.argv[3]) if len(sys.argv) > 3 else 128)
    elif w == "plates":
        plates(*(sys.argv[2:3] or ["ab"]), *[int(v) for v in sys.argv[3:4]])
    else:
        globals()[w](*[int(v) for v in sys.argv[2:3]])
    print(w, "%.0f s" % (time.time() - t), flush=True)
