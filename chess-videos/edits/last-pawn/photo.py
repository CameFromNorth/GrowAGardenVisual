"""The photographs of last-pawn (Mitsuba, shared Staunton set), one picture per light.   Runs in build/edits/photo_set/venv.

photo.py sprites                            board pieces in six lights: t own flame, l r b f flames of the neighbours, a ambient
photo.py Solo|Rook|Bishop|Brother [--spp 12] [--size 810x1440] [--frames ..]   -> plates/<shot>/<frame>_<light>.png, 16 bit, sqrt(L / 4)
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

mi.set_variant("llvm_ad_mono")
dr.set_thread_count(int(os.environ.get("PHOTO_THREADS", "2")))
mi.set_log_level(mi.LogLevel.Error)
from mitsuba import ScalarTransform4f as M              # noqa: E402
from pyoidn import denoise                              # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shots as S                                       # noqa: E402

BUILD, LMAX = S.BUILD, 4.0
rgb = lambda v: dict(type="rgb", value=v)
BLACK = dict(type="principled", base_color=rgb(.020), roughness=.25, specular=.5, clearcoat=.9, clearcoat_gloss=.90)
WHITE = dict(type="principled", base_color=rgb(.74), roughness=.30, specular=.45, clearcoat=.45, clearcoat_gloss=.88)
_v = {}


def verts(k):
    if k not in _v:
        f = open(BUILD / f"mesh/{k}.ply", "rb")
        n = 0
        while True:
            s = f.readline().decode().strip()
            if s.startswith("element vertex"):
                n = int(s.split()[-1])
            if s == "end_header":
                break
        _v[k] = np.frombuffer(f.read(n * 24), "<f4").reshape(n, 6)[:, :3]
    return _v[k]


def dif(v):
    return dict(type="diffuse", reflectance=rgb(v))


def piece(k, col, T):
    return dict(type="ply", filename=str(BUILD / f"mesh/{k}.ply"), to_world=T, bsdf=BLACK if col == "b" else WHITE)


def ball(p, r, e):
    return dict(type="sphere", center=[float(v) for v in p], radius=r, emitter=dict(type="area", radiance=rgb(e)))


def flame(p, name, power=1.0):
    """the light of a flame whose wick ends at p: three glowing balls, so that shadows are soft and the lacquer mirrors something long"""
    x, y, z = p
    return {f"{name}{i}": ball((x, y, z + h), r, 30. * power) for i, (h, r) in enumerate(((.045, .052), (.13, .066), (.225, .042)))}


def points(p, r, e, n=5):
    """light in front of a sprite, with no body that the camera could see"""
    return {f"p{k}": dict(type="point", position=[p[0], p[1], p[2] + .24 * (2 * (k + .5) / n - 1)], intensity=rgb(e * math.pi * r * r / n)) for k in range(n)}


def lamp(o, t, a, b, e):
    return dict(type="rectangle", to_world=M().look_at(origin=list(o), target=list(t), up=[0, 0, 1]) @ M().scale([a, b, 1]), emitter=dict(type="area", radiance=rgb(e)))


def noise(seed, n, scales):
    r = np.random.default_rng(seed)
    a = np.zeros((n, n), np.float32)
    for s, k in scales:
        q = r.normal(0, 1, (n, n)).astype(np.float32)
        q = cv2.GaussianBlur(np.tile(q, (3, 3)), (0, 0), s)[n:2 * n, n:2 * n]
        a += k * (q - q.mean()) / q.std()
    return a / a.std()


_tex = {}


def bitmap(name, a, scale):
    if name not in _tex:
        _tex[name] = mi.Bitmap(np.clip(a, 0, 1).astype(np.float32)[..., None])
    return dict(type="bitmap", bitmap=_tex[name], raw=True, to_uv=M().scale([scale, scale, 1]))


_n = {}


def room():
    """old plaster wall, polished chequered floor; the pawn stands in the middle of a light square"""
    if not _n:
        _n["relief"] = .5 + .13 * noise(5, 1024, ((1.3, .035), (5, .06), (40, .5), (120, 1.0)))
        _n["stain"] = .40 + .040 * noise(8, 1024, ((40, .8), (120, 1.4), (7, .25), (1.5, .25)))
        _n["worn"] = .27 + .035 * noise(9, 1024, ((3, .5), (30, 1.0)))
    wall = dict(type="bumpmap", scale=.55, arbitrary=bitmap("relief", _n["relief"], 10), bsdf=dict(type="diffuse", reflectance=bitmap("stain", _n["stain"], 8)))
    floor = dict(type="principled", base_color=dict(type="checkerboard", color0=rgb(.33), color1=rgb(.022), to_uv=M().scale([30, 30, 1])), roughness=bitmap("worn", _n["worn"], 9), specular=.55, clearcoat=.35, clearcoat_gloss=.6)
    return dict(floor=dict(type="rectangle", to_world=M().translate([.5, .5, 0]) @ M().scale([30, 30, 1]), bsdf=floor),
                wall=dict(type="rectangle", to_world=M().translate([0, S.WALL, 0]) @ M().rotate([1, 0, 0], 90) @ M().scale([30, 30, 1]), bsdf=wall))


def standing(name, kind, T=None):
    """a black piece with a wick on its top"""
    T = M(T) if T is not None else M()
    z = S.TOP[kind]
    return {name: piece(kind, "b", T), name + "w": dict(type="cylinder", p0=[0, 0, z - .02], p1=[0, 0, z + S.WICK], radius=.0085, to_world=T, bsdf=dif(.02))}


def edge():
    """rims for the black pieces: two strips behind them that never shine on the wall, one weak light from the front"""
    y = S.WALL - .10
    return dict(e0=lamp((-2.3, y, 1.0), (-2.3, y - 1, .95), .40, 1.0, 11.0), e1=lamp((2.3, y, 1.0), (2.3, y - 1, .95), .40, 1.0, 11.0), e2=lamp((0, -5.5, 6.0), (0, -.6, .3), 1.3, .8, .55))


def _sensor(c, W, H, near=.05, lens=.045):
    o, t = np.array(c["o"], float), np.array(c["t"], float)
    q = dict(type="perspective") if not lens else dict(type="thinlens", aperture_radius=lens, focus_distance=float(np.linalg.norm(t - o)))
    return dict(q, fov=c["fov"], fov_axis="y", near_clip=near, far_clip=300., to_world=M().look_at(origin=list(c["o"]), target=list(c["t"]), up=list(c.get("up", (0, 0, 1)))),
                film=dict(type="hdrfilm", width=W, height=H, pixel_format="luminance", rfilter=dict(type="box")), sampler=dict(type="independent", sample_count=16))


def _to(params, key, D):
    """move a sphere or a cylinder by the matrix D"""
    k = key + ".to_world"
    params[k] = mi.Transform4f(mi.ScalarTransform4f(D @ np.array(params[k].matrix).reshape(4, 4)))


def beauty(d, c, W, H, spp, depth=5, lens=.045, moves=None):
    """one denoised picture.  moves = matrices of the falling piece at several instants (motion blur) and its flame's way"""
    s = mi.load_dict(dict(d, type="scene", sensor=_sensor(c, W, H, lens=lens)), optimize=not moves)                     # optimize would melt all meshes into one
    it = mi.load_dict(dict(type="aov", aovs="nn:sh_normal,al:albedo", img=dict(type="path", max_depth=depth)))
    a, n = 0, len(moves) if moves else 1
    if n > 1:
        params = mi.traverse(s)
        name = {k: next(q for q in params.keys() if q.startswith("dead.") and q.endswith(k)) for k in ("positions", "normals")}
        v, w = (np.array(params[name[k]]).reshape(-1, 3) for k in ("positions", "normals"))
        last = moves[0]
    for k in range(n):
        if k:
            (A, f), (B, g) = last, moves[k]
            Q = B @ np.linalg.inv(moves[0][0])
            for k_, x in (("positions", v @ Q[:3, :3].T + Q[:3, 3]), ("normals", w @ Q[:3, :3].T)):
                x = np.ascontiguousarray(x, np.float32)
                params[name[k_]] = type(params[name[k_]])(x if hasattr(params[name[k_]], "shape") and len(params[name[k_]].shape) == 2 else x.ravel())
            _to(params, "deadw", B @ np.linalg.inv(A))
            if f is not None:
                T = np.eye(4)
                T[:3, 3] = g - f
                for j in range(3):
                    _to(params, f"v{j}", T)
            params.update()
            last = moves[k]
        q = np.array(mi.render(s, integrator=it, spp=max(1, round(spp / n)), seed=k)).astype(np.float32)
        q[..., 0] = np.clip(q[..., 0], 0, 40)
        a = a + q / n
    three = lambda x: np.ascontiguousarray(np.repeat(np.clip(x, 0, 60)[..., None], 3, -1))
    return denoise(three(a[..., 0]), albedo=three(np.clip(a[..., -1], 0, 1)), normal=np.ascontiguousarray(a[..., 1:4]), hdr=True)[..., 0]


def matte(d, c, W, H, spp=64):
    e = {k: dict(v, bsdf=dif(1.0)) for k, v in d.items()}
    cam = dict(type="perspective", fov=c["fov"], fov_axis="y", near_clip=.05, far_clip=300., to_world=M().look_at(origin=list(c["o"]), target=list(c["t"]), up=list(c.get("up", (0, 0, 1)))),
               film=dict(type="hdrfilm", width=W, height=H, pixel_format="luminance", rfilter=dict(type="box")), sampler=dict(type="independent", sample_count=16))
    s = mi.load_dict(dict(e, type="scene", sensor=cam))
    a = np.array(mi.render(s, integrator=mi.load_dict(dict(type="aov", aovs="al:albedo")), spp=spp)).astype(np.float32)
    return np.clip(a[..., -1], 0, 1)


def save(p, l):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = str(p) + ".tmp.png"
    cv2.imwrite(t, np.round(np.sqrt(np.clip(l, 0, LMAX) / LMAX) * 65535).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    os.replace(t, p)


def sprites(U=280, spp=128, pitch=16, only=""):
    """compact pieces from the front, a little from above; the same picture in six lights"""
    p, m = math.radians(pitch), .06
    up, fw = np.array([0, math.sin(p), math.cos(p)]), np.array([0, math.cos(p), -math.sin(p)])
    for col in "wb":
        for k in S.KINDS:
            v = verts(k + "_c")
            top = float(v[:, 2].max())
            T = M().rotate([0, 0, 1], 22 if k == "knight" else 0)
            q = v[::5] @ np.array(T.matrix)[:3, :3].T
            hi, lo, wd = (q @ up).max() + m, (q @ up).min() - m, np.abs(q[:, 0]).max() + m
            H, W, D = int(math.ceil((hi - lo) * U)), int(math.ceil(2 * wd * U)), 60.
            mid = up * (hi + lo) / 2
            c = dict(o=(mid - fw * D).tolist(), t=mid.tolist(), up=up.tolist(), fov=2 * math.degrees(math.atan((hi - lo) / 2 / D)))
            o = dict(p=piece(k + "_c", col, T))
            h = top * .5 + .45                          # height of the neighbours' flames
            light = dict(t=dict(e=ball((0, 0, top + .17), .070, 26.)), l=dict(e=ball((-1.20, -.25, h), .17, 13.)), r=dict(e=ball((1.20, -.25, h), .17, 13.)),
                         b=dict(e=ball((0, 1.25, h + .25), .20, 20.)), f=points((0, -1.45, h + .10), .17, 13.), a=dict(e=dict(type="constant", radiance=rgb(.55))))
            a = matte(o, c, W, H)
            cv2.imwrite(str(BUILD / f"sprites/{col}_{k}_m.png"), np.round(a * 255).astype(np.uint8))
            for n, e in light.items():
                if only and n not in only:
                    continue
                save(BUILD / f"sprites/{col}_{k}_{n}.png", beauty(dict(e, **o), c, W, H, spp, lens=0) / np.maximum(a, 1 / 64))
            np.save(BUILD / f"sprites/{col}_{k}.npy", np.array([W / 2, H / 2 + (mid @ up) * U, U, top]))
            print(col, k, W, H, flush=True)


def shadows(U=300):
    """outlines of the tall pieces, for the shadows on the wall"""
    for k in S.KINDS:
        v = verts(k)
        T = M().rotate([0, 0, 1], 22 if k == "knight" else 0)
        w, h = float(np.abs((v[::5] @ np.array(T.matrix)[:3, :3].T)[:, 0]).max()) + .05, float(v[:, 2].max()) + .05
        c = dict(o=[0, -80, h / 2], t=[0, 0, h / 2], fov=2 * math.degrees(math.atan(h / 2 / 80)))
        a = matte(dict(p=piece(k, "b", T)), c, int(2 * w * U), int(h * U), 32)
        cv2.imwrite(str(BUILD / f"sprites/sil_{k}.png"), np.round(a * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--frames")
    ap.add_argument("--spp", type=int, default=12)
    ap.add_argument("--size", default="810x1440")
    ap.add_argument("--out")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    if a.what == "sprites":
        return sprites(only=a.frames or "")
    if a.what == "shadows":
        return shadows()
    W, H = (int(v) for v in a.size.split("x"))
    sh, me = getattr(S, a.what), sys.modules[__name__]
    fr = [int(v) for v in a.frames.split(",")] if a.frames else range(sh.N)
    d = Path(a.out) if a.out else BUILD / "plates" / a.what
    t0, n = time.time(), 0
    for i in fr:
        for p in sh.PASSES:
            f = d / f"{i:03d}_{p}.png"
            if (f.exists() and not a.redo) or (p == "v" and i >= sh.OUT):
                continue
            m, q = S.sub(i, sh.N), .7 if p == "r" and sh.N > 1 else 1.0                      # the soft edge light is rendered smaller
            mv = None
            if m > 1:
                mv = []
                for k in range(m):
                    t = sh.time(i, k)
                    g = sh.wick(t)
                    mv.append((sh.matrix(t), np.array([g[0], g[1], max(.10, g[2] + .05)]) if p == "v" else None))
            save(f, beauty(sh.build(me, i, p), sh.CAM, int(W * q), int(H * q), max(a.spp, m), moves=mv))
            n += 1
        print(a.what, i, "%.1f s a picture" % ((time.time() - t0) / max(1, n)), flush=True)


if __name__ == "__main__":
    main()
