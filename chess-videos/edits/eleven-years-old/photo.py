"""The photographs: Mitsuba scenes with the shared Staunton set (edits/photo_set), black and white, linear light on disk.

Runs in build/edits/photo_set/venv.   photo.py sprites | <shot> [--frames 0,10,..] [--spp 14] [--size 1080x1920]
Output: build/edits/eleven-years-old/plates/<shot>/<frame>.png   16 bit, sqrt(L / 4)      <frame>_m.png  matte of what stands in front of the type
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

BUILD = S.BUILD
LMAX = 4.0
rgb = lambda v: dict(type="rgb", value=v)
BLACK = dict(type="principled", base_color=rgb(.014), roughness=.23, specular=.5, clearcoat=.9, clearcoat_gloss=.92)
WHITE = dict(type="principled", base_color=rgb(.74), roughness=.30, specular=.45, clearcoat=.45, clearcoat_gloss=.88)
_v = {}


def verts(k):
    if k not in _v:
        f = open(S.MODEL / f"mesh/{k}.ply", "rb")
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


def lamp(o, t, a, b, e):
    up = [0, 0, 1] if math.hypot(o[0] - t[0], o[1] - t[1]) > 1e-3 else [0, 1, 0]
    return dict(type="rectangle", to_world=M().look_at(origin=list(o), target=list(t), up=up) @ M().scale([a, b, 1]), emitter=dict(type="area", radiance=rgb(e)))


def box(x0, x1, y0, y1, z0, z1, b):
    return dict(type="cube", to_world=M().translate([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]) @ M().scale([(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2]), bsdf=b)


def piece(k, col, T):
    return dict(type="ply", filename=str(S.MODEL / f"mesh/{k}.ply"), to_world=T, bsdf=BLACK if col == "b" else WHITE)


def tex(a, name, raw=True):
    p = BUILD / "tex"
    p.mkdir(exist_ok=True)
    f = p / f"{name}.png"
    if not f.exists():
        cv2.imwrite(str(f) + ".tmp.png", a() if callable(a) else a)
        os.replace(str(f) + ".tmp.png", f)
    return dict(type="bitmap", filename=str(f), raw=raw, filter_type="bilinear", wrap_mode="mirror")


def sensor(c, W, H, fmt="luminance"):
    d = dict(type="perspective", fov=c["fov"], fov_axis="y", near_clip=.05, far_clip=300., to_world=M().look_at(origin=list(c["o"]), target=list(c["t"]), up=list(c.get("up", (0, 0, 1)))),
             film=dict(type="hdrfilm", width=W, height=H, pixel_format=fmt, rfilter=dict(type="box")), sampler=dict(type="independent", sample_count=16))
    if c.get("f"):
        d.update(type="thinlens", aperture_radius=c["f"], focus_distance=c["focus"])
    return d


IM = dict(type="aov", aovs="al:albedo")


def beauty(d, c, W, H, spp, seed=0, depth=6):
    s = mi.load_dict(dict(d, type="scene", sensor=sensor(c, W, H)))
    it = dict(type="aov", aovs="nn:sh_normal,al:albedo", img=dict(type="path", max_depth=depth, hide_emitters=True))
    a = np.array(mi.render(s, integrator=mi.load_dict(it), spp=spp, seed=seed)).astype(np.float32)
    three = lambda x: np.ascontiguousarray(np.repeat(np.clip(x, 0, 60)[..., None], 3, -1))
    return denoise(three(a[..., 0]), albedo=three(np.clip(a[..., -1], 0, 1)), normal=np.ascontiguousarray(a[..., 1:4]), hdr=True)[..., 0]


def matte(d, c, W, H, spp=24):
    """coverage of the shapes in d (their albedo is replaced by 1)"""
    e = {k: (dict(v, bsdf=dif(1.0)) if isinstance(v, dict) and "bsdf" in v else v) for k, v in d.items()}
    s = mi.load_dict(dict(e, type="scene", sensor=sensor(c, W, H)))
    a = np.array(mi.render(s, integrator=mi.load_dict(IM), spp=spp)).astype(np.float32)
    return np.clip(a[..., -1], 0, 1)


def save(p, l, m=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    v = np.round(np.sqrt(np.clip(l, 0, LMAX) / LMAX) * 65535).astype(np.uint16)
    t = str(p) + ".tmp.png"
    cv2.imwrite(t, v, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if m is not None:
        cv2.imwrite(str(p)[:-4] + "_m.png", np.round(m * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    os.replace(t, p)


# ---- board sprites: every piece alone, seen from the front, a little from above ------------------------------------------
SPRITE_LIGHT = dict(                                    # (position, half width, half height, radiance)
    w=[((-1.9, -5.4, 4.4), 1.5, 1.5, 8.2), ((0, 1.6, 5.0), 1.2, .7, 5)],
    b=[((-3.2, -3.4, 3.6), 1.3, 1.5, 13), ((3.6, 1.0, 1.6), .42, 2.2, 26), ((-3.4, 2.0, 1.2), .35, 2.0, 17), ((2.4, -4.4, 1.0), .5, 1.6, 3.0)],
    r=[((-3.0, 1.6, 2.2), .55, 2.2, 34), ((3.0, 1.6, 1.8), .55, 2.2, 34), ((-1.8, -4.2, 3.8), 1.1, 1.1, 5.0)])
SPRITE_ENV = dict(w=.10, b=.035, r=.02)


def sprites(suffix="_c", U=300, sets="wbr", spp=160, pitch=16):
    """w white, b black, r black with bright edges (for the blackboard)"""
    out = BUILD / "sprites"
    out.mkdir(exist_ok=True)
    p, m = math.radians(pitch), .08
    for col in sets:
        for k in S.KINDS:
            v = verts(k + suffix)
            top, rad = v[:, 2].max(), np.hypot(v[:, 0], v[:, 1]).max()
            up = np.array([0, math.sin(p), math.cos(p)])
            fw = np.array([0, math.cos(p), -math.sin(p)])
            yaw = 22 if k == "knight" else 0
            T = M().rotate([0, 0, 1], yaw)
            q = v[::5] @ np.array(T.matrix)[:3, :3].T
            hi, lo, wd = (q @ up).max() + m, (q @ up).min() - m, np.abs(q[:, 0]).max() + m
            H, W = int(math.ceil((hi - lo) * U)), int(math.ceil(2 * wd * U))
            D = 60.
            mid = up * (hi + lo) / 2
            c = dict(o=(mid - fw * D).tolist(), t=mid.tolist(), up=up.tolist(), fov=2 * math.degrees(math.atan((hi - lo) / 2 / D)))
            d = dict(env=dict(type="constant", radiance=rgb(SPRITE_ENV[col])))
            for i, (o, a, b, e) in enumerate(SPRITE_LIGHT[col]):
                d[f"l{i}"] = lamp((o[0], o[1], o[2] + top * .3), (0, 0, top * .5), a, b, e)
            o = dict(p=piece(k + suffix, "w" if col == "w" else "b", T))
            l, a = beauty(dict(d, **o), c, W, H, spp), matte(o, c, W, H, 64)
            save(out / f"{col}_{k}{suffix}.png", l / np.maximum(a, 1 / 64), a)
            np.save(out / f"{col}_{k}{suffix}.npy", np.array([W / 2, H / 2 + (mid @ up) * U, U]))      # foot of the axis in the picture, px per unit
            print(col, k, W, H, "%.2f %.2f" % (top, rad), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--frames")
    ap.add_argument("--spp", type=int, default=14)
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    if a.what == "sprites":
        return sprites(*([a.out] if a.out is not None else []))
    W, H = (int(v) for v in a.size.split("x"))
    sh = getattr(S, a.what)
    fr = [int(v) for v in a.frames.split(",")] if a.frames else S.keys(sh)[::a.step]
    d = Path(a.out) if a.out else BUILD / "plates" / a.what
    t0, n = time.time(), 0
    for i in fr:
        if (d / f"{i:05d}.png").exists() and not a.redo:
            continue
        for tag, sc, front, c in sh.build(sys.modules[__name__], i):
            save(d / f"{i:05d}{tag}.png", beauty(sc, c, W, H, a.spp, seed=0, depth=sh.DEPTH), matte(front, c, W, H) if front else None)
        n += 1
        print(a.what, i, "%.1f s a frame" % ((time.time() - t0) / n), flush=True)


if __name__ == "__main__":
    main()
