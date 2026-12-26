"""The photographs: the shared Staunton set (edits/photo_set) under one spotlight, the black bishops with a red ruff.

Runs in build/edits/photo_set/venv.   photo.py sprites | duo [--frames 0,10,..] [--spp 12] [--size 1080x1920]
Output: build/edits/two-fools/sprites, duo/<frame + 100>.png: 16 bit, sqrt(L / 4), channels (matte, green, red)
"""
import argparse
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P                                        # noqa: E402

MESH = P.ROOT / "build/edits/photo_set/mesh"
LMAX = 4.0
KINDS = ("pawn", "knight", "bishop", "rook", "queen", "king")
rgb = lambda *v: dict(type="rgb", value=list(v) if len(v) == 3 else v[0])
BLACK = dict(type="principled", base_color=rgb(.014), roughness=.23, specular=.5, clearcoat=.9, clearcoat_gloss=.92)
WHITE = dict(type="principled", base_color=rgb(.74), roughness=.30, specular=.45, clearcoat=.45, clearcoat_gloss=.88)
# the large ruff: thin matte linen that lets some light through
LINEN = dict(type="principledthin", base_color=rgb(.58, .013, .011), roughness=.95, diff_trans=.75, spec_trans=0., eta=1.05, sheen=.5, sheen_tint=1.0, flatness=.4)
SOLID = dict(type="principled", base_color=rgb(.003), roughness=.22, specular=.20, clearcoat=.30, clearcoat_gloss=.90)               # the large bishops: deep black
CLOTH = dict(type="twosided", bsdf=dict(type="principled", base_color=rgb(.62, .014, .012), roughness=.62, specular=.25, sheen=.6, sheen_tint=1.0))
_v = {}


def verts(k):
    if k not in _v:
        f = open(MESH / f"{k}.ply", "rb")
        n = 0
        while True:
            s = f.readline().decode().strip()
            if s.startswith("element vertex"):
                n = int(s.split()[-1])
            if s == "end_header":
                break
        _v[k] = np.frombuffer(f.read(n * 24), "<f4").reshape(n, 6)[:, :3]
    return _v[k]


def write(p, V, F):
    N = np.zeros_like(V)
    f = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for j in range(3):
        np.add.at(N, F[:, j], f)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    with open(p, "wb") as h:
        h.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\n"
                 f"property float nz\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        h.write(np.hstack([V, N]).astype("<f4").tobytes())
        g = np.empty(len(F), dtype=[("n", "u1"), ("v", "<i4", 3)])
        g["n"], g["v"] = 3, F
        h.write(g.tobytes())


def ruff(name, z, r0, r1, amp, n, layers):
    """pleated collar: a strip of cloth in figure-of-eight folds round the neck; written once as a mesh"""
    p = P.BUILD / f"mesh/{name}.ply"
    p.parent.mkdir(parents=True, exist_ok=True)
    nt, nr = n * 28, 10
    V, F = [], []
    for q, (dz, k, ph) in enumerate(layers):
        o = len(V)
        a = np.linspace(0, 2 * np.pi, nt, endpoint=False)
        for j in range(nr + 1):
            s = j / nr
            w = n * a + ph
            r = r0 + (r1 * k - r0) * s + .010 * s * np.cos(2 * w)
            t = a - .60 / n * s ** .5 * np.sin(2 * w)   # the folds bulge: loops, not a sine
            zz = z + dz + amp * s ** .6 * np.sin(w) - .040 * s * s
            V += np.stack([r * np.cos(t), r * np.sin(t), zz], 1).tolist()
        for j in range(nr):
            for i in range(nt):
                i2 = (i + 1) % nt
                a0, a1, b0, b1 = o + j * nt + i, o + j * nt + i2, o + (j + 1) * nt + i, o + (j + 1) * nt + i2
                F += [(a0, b0, b1), (a0, b1, a1)]
    write(p, np.array(V, "<f4"), np.array(F, "<i4"))
    return p




def ruff_soft():
    """the large ruff: fine round folds, a little uneven, as if starched by hand; the cloth is gathered at the neck"""
    p = P.BUILD / "mesh/ruff_soft.ply"
    p.parent.mkdir(parents=True, exist_ok=True)
    n, nr, r0, r1, z, amp = 29, 30, .118, .312, .932, .031
    nt = n * 44
    r_ = np.random.default_rng(8)
    a = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    wob = lambda k, s: sum(r_.normal(0, s) * np.sin(q * a + r_.uniform(0, 6.28)) for q in range(2, k))
    w = n * a + wob(9, .10)                             # folds of slightly different width
    am, rr, dz = 1 + wob(12, .035), 1 + wob(14, .008), wob(7, .0022)
    V, F = [], []
    for j in range(nr + 1):
        s = j / nr
        g = np.sin(np.pi / 2 * min(1, s * 1.25)) ** .9  # full depth soon after the neck
        edge = .004 * max(0, (s - .82) / .18) ** 2      # the hem turns up a little
        t = a - .60 / n * g * np.sin(2 * w)
        r = r0 + (r1 * rr - r0) * s
        zz = z + dz * s + am * amp * g * np.sin(w) - .080 * s ** 1.4 + edge
        V.append(np.stack([r * np.cos(t), r * np.sin(t), zz], 1))
    V = np.concatenate(V).astype("<f4")
    i = np.arange(nt)
    i2 = (i + 1) % nt
    for j in range(nr):
        o, u = j * nt, (j + 1) * nt
        F += [np.stack([o + i, u + i, u + i2], 1), np.stack([o + i, u + i2, o + i2], 1)]
    write(p, V, np.concatenate(F).astype("<i4"))
    return p


RUFF_C = lambda: ruff("ruff_c", .450, .13, .325, .040, 13, [(0, 1.0, 0)])


def ply(p, T, b):
    return dict(type="ply", filename=str(p), to_world=T, bsdf=b)


def lamp(o, t, a, b, e):
    return dict(type="rectangle", to_world=M().look_at(origin=list(o), target=list(t), up=[0, .01, 1]) @ M().scale([a, b, 1]), emitter=dict(type="area", radiance=rgb(e)),
                bsdf=dict(type="diffuse", reflectance=rgb(0.)))


def sensor(c, W, H):
    return dict(type="perspective", fov=c["fov"], fov_axis="y", near_clip=.05, far_clip=300., to_world=M().look_at(origin=list(c["o"]), target=list(c["t"]), up=list(c.get("up", (0, 0, 1)))),
                film=dict(type="hdrfilm", width=W, height=H, pixel_format="rgb", rfilter=dict(type="box")), sampler=dict(type="independent", sample_count=16))


def beauty(d, c, W, H, spp, seed=0, depth=6):
    s = mi.load_dict(dict(d, type="scene", sensor=sensor(c, W, H)))
    it = dict(type="aov", aovs="nn:sh_normal,al:albedo", img=dict(type="path", max_depth=depth, hide_emitters=True))
    a = np.array(mi.render(s, integrator=mi.load_dict(it), spp=spp, seed=seed)).astype(np.float32)
    q = lambda x, hi: np.ascontiguousarray(np.clip(np.nan_to_num(x), 0, hi))
    k = a.shape[-1] - 6
    return denoise(q(a[..., :3], 60), albedo=q(a[..., k + 3:k + 6], 1), normal=np.ascontiguousarray(a[..., k:k + 3]), hdr=True)


def matte(d, c, W, H, spp=24):
    """coverage of the shapes in d"""
    e = {k: (dict(v, bsdf=dict(type="diffuse", reflectance=rgb(1.))) if isinstance(v, dict) and "bsdf" in v else v) for k, v in d.items()}
    s = mi.load_dict(dict(e, type="scene", sensor=sensor(c, W, H)))
    a = np.array(mi.render(s, integrator=mi.load_dict(dict(type="aov", aovs="al:albedo")), spp=spp)).astype(np.float32)
    return np.clip(a[..., -1], 0, 1)


def save(p, l, m):
    p.parent.mkdir(parents=True, exist_ok=True)
    e = lambda x: np.round(np.sqrt(np.clip(x, 0, LMAX) / LMAX) * 65535)
    v = np.stack([np.round(m * 65535), e(l[..., 1]), e(l[..., 0])], -1).astype(np.uint16)
    t = str(p) + ".tmp.png"
    cv2.imwrite(t, v, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    os.replace(t, p)


# ---- board sprites: every piece alone, a little from above, the light above and just in front of it --------------------------------
LIGHT = dict(                                           # (position, half width, half height, radiance)
    w=[((-1.0, -3.1, 5.6), 1.2, 1.2, 12.5), ((0, 1.6, 5.0), 1.2, .7, 6), ((3.2, .6, 1.8), .4, 1.8, 2.2)],
    b=[((-1.0, -2.8, 5.2), 1.2, 1.2, 15), ((3.4, 1.0, 1.9), .42, 2.1, 25), ((-3.4, 1.0, 1.9), .42, 2.1, 25), ((-1.6, -4.6, 1.2), .5, 1.6, 2.6)])
ENV = dict(w=.10, b=.030)


def sprites(U=300, spp=160, pitch=16, only=None):
    out = P.BUILD / "sprites"
    p, m = math.radians(pitch), .08
    col = RUFF_C()
    for c in "wb":
        for k in KINDS:
            if only and f"{c}_{k}" not in only:
                continue
            v = verts(k + "_c")
            top = v[:, 2].max()
            up, fw = np.array([0, math.sin(p), math.cos(p)]), np.array([0, math.cos(p), -math.sin(p)])
            T = M().rotate([0, 0, 1], 22 if k == "knight" else 28 if k == "bishop" else 0)
            q = v[::5] @ np.array(T.matrix)[:3, :3].T
            hi, lo, wd = (q @ up).max() + m, (q @ up).min() - m, np.abs(q[:, 0]).max() + m
            H, W, D = int(math.ceil((hi - lo) * U)), int(math.ceil(2 * wd * U)), 60.
            mid = up * (hi + lo) / 2
            cam = dict(o=(mid - fw * D).tolist(), t=mid.tolist(), up=up.tolist(), fov=2 * math.degrees(math.atan((hi - lo) / 2 / D)))
            d = dict(env=dict(type="constant", radiance=rgb(ENV[c])))
            for i, (o, a, b, e) in enumerate(LIGHT[c]):
                d[f"l{i}"] = lamp((o[0], o[1], o[2] + top * .3), (0, 0, top * .5), a, b, e)
            o = dict(p=ply(MESH / f"{k}_c.ply", T, BLACK if c == "b" else WHITE))
            if c == "b" and k == "bishop":
                o["ruff"] = ply(col, T, CLOTH)
            l, a = beauty(dict(d, **o), cam, W, H, spp), matte(o, cam, W, H, 64)
            save(out / f"{c}_{k}.png", l / np.maximum(a, 1 / 64)[..., None], a)
            np.save(out / f"{c}_{k}.npy", np.array([W / 2, H / 2 + (mid @ up) * U, U]))
            print(c, k, W, H, flush=True)


# ---- the two bishops ---------------------------------------------------------------------------------------------------------------
ease = lambda u: (lambda v: v * v * (3 - 2 * v))(min(1., max(0., u)))
SIDE = .425                                             # half the distance between them = half a square of the floor


def bow(t):
    """angle of the bow: down on beat 3, up again"""
    a, b = P.t_of(3), P.t_of(3.55)
    if t < a:
        return ease((t - a + .36) / .36) ** 1.4
    return 1.0 if t < b else 1 - ease((t - b) / .42)


def duo_scene(i):
    t = (i + .5) / P.FPS
    cam = dict(o=(0, -9.4, .95), t=(0, 0, .985), fov=18.3)
    pr = ruff_soft()
    d = dict(env=dict(type="constant", radiance=rgb(.0015)))
    tex = P.BUILD / "mesh/floor.png"
    if not tex.exists():
        n = 2048
        y, x = np.mgrid[:n, :n]
        g = np.where((x // 128 + y // 128) % 2 == 0, .46, .13)
        r = np.random.default_rng(3)
        g = g * (1 + .035 * cv2.GaussianBlur(r.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 2) * 5)
        g *= np.exp(-np.maximum(0, (n / 2 - 200 - y) / 330.) ** 1.3) * np.exp(-np.maximum(0, (np.abs(x - n / 2) - 230) / 260.) ** 1.5)
        cv2.imwrite(str(tex), np.clip(g * 255, 0, 255).astype(np.uint8))
    s = SIDE * 2 * 8                                    # 16 squares each way, a line of the grid runs between the bishops
    d["floor"] = dict(type="rectangle", to_world=M().translate([0, SIDE * 1.0, 0]) @ M().scale([s, s, 1]),
                      bsdf=dict(type="principled", base_color=dict(type="bitmap", filename=str(tex), raw=True, filter_type="bilinear"), roughness=.42, specular=.30))
    d["spot"] = dict(type="spot", to_world=M().look_at(origin=[0, -1.5, 9.0], target=[0, -.05, 0], up=[0, 1, 0]), intensity=rgb(250.), cutoff_angle=8.6, beam_width=6.6)
    d["top"] = lamp((0, -2.2, 5.2), (0, 0, .8), .40, .40, 11.0)
    d["left"] = lamp((-3.3, 1.7, 1.5), (0, 0, .75), .36, 1.8, 36)
    d["right"] = lamp((3.3, 1.7, 1.5), (0, 0, .75), .36, 1.8, 36)
    d["face"] = lamp((-1.5, -5.5, 2.6), (0, 0, .8), .30, .9, 3.0)
    fr = {}
    for n, sg in enumerate((-1, 1)):
        yaw = -75 - sg * 34 * (t - .9)                  # they turn towards each other, the cut in the hat passes the front at the bow
        a = 21 * bow(t - .02 * n)
        T = M().translate([sg * SIDE, -.33, 0]) @ M().rotate([1, 0, 0], a) @ M().translate([0, .33, 0]) @ M().rotate([0, 0, 1], yaw)
        fr[f"b{n}"] = ply(MESH / "bishop.ply", T, SOLID)
        fr[f"r{n}"] = ply(pr, T, LINEN)
    return dict(d, **fr), fr, d["floor"], cam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--frames")
    ap.add_argument("--only")
    ap.add_argument("--spp", type=int, default=12)
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--out", default="duo")
    ap.add_argument("--limit", type=float, default=1e9)
    a = ap.parse_args()
    if a.what == "sprites":
        return sprites(only=a.only.split(",") if a.only else None)
    W, H = (int(v) for v in a.size.split("x"))
    fr = [int(v) for v in a.frames.split(",")] if a.frames else range(*P.DUO)
    t0, n = time.time(), 0
    for i in fr:
        f = P.BUILD / a.out / f"{i + 100:04d}.png"
        if f.exists() and not a.frames:
            continue
        if time.time() - t0 > a.limit:                  # give the lock back to the other films, the next call goes on
            print("more")
            return
        s, front, floor, c = duo_scene(i)
        save(f, beauty(s, c, W, H, a.spp), matte(dict(front, floor=floor), c, W, H, 16))
        n += 1
        print("duo", i, "%.1f s a frame" % ((time.time() - t0) / n), flush=True)
    print("complete")


if __name__ == "__main__":
    main()
