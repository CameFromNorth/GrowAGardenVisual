"""The photographs: Mitsuba scenes with the shared Staunton set (edits/photo_set), black and white, linear light on disk.

Runs in build/edits/photo_set/venv.   photo.py <shot> [--frames 0,10,..] [--spp 14] [--size 1080x1920]
Output: build/edits/tate-1997/plates/<shot>/<frame>.png   16 bit, sqrt(L / 4)      <frame>_k.png  the second light of the first picture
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
WHITE = dict(type="principled", base_color=rgb(.47), roughness=.30, specular=.45, clearcoat=.45, clearcoat_gloss=.88)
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


def lamp(o, t, a, b, e):
    up = [0, 0, 1] if math.hypot(o[0] - t[0], o[1] - t[1]) > 1e-3 else [0, 1, 0]
    return dict(type="rectangle", to_world=M().look_at(origin=list(o), target=list(t), up=up) @ M().scale([a, b, 1]), emitter=dict(type="area", radiance=rgb(e)))


def box(x0, x1, y0, y1, z0, z1, b):
    return dict(type="cube", to_world=M().translate([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]) @ M().scale([(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2]), bsdf=b)


def piece(k, col, T, d="mesh"):
    return dict(type="ply", filename=str(BUILD / d / f"{k}.ply"), to_world=T, bsdf=BLACK if col == "b" else WHITE)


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


def cone(r0, r1, h, name):
    """an open truncated cone: mouth of radius r0 at z = 0, neck r1 at z = h"""
    p = BUILD / f"tex/{name}.ply"
    if not p.exists():
        n = 160
        an = np.linspace(0, 2 * np.pi, n, endpoint=False)
        prof = [(r0, 0), (r0 * .99, .03 * h), (r0 * .80, .38 * h), (r0 * .50, .74 * h), (r1 * 1.6, .93 * h), (r1, h)]
        v = np.array([(r * np.cos(q), r * np.sin(q), z) for r, z in prof for q in an])
        f = [(k * n + a, k * n + (a + 1) % n, (k + 1) * n + (a + 1) % n, (k + 1) * n + a) for k in range(len(prof) - 1) for a in range(n)]
        with open(str(p) + ".tmp", "w") as o:
            o.write(f"ply\nformat ascii 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\nelement face {2 * len(f)}\nproperty list uchar int vertex_index\nend_header\n")
            o.writelines("%.5f %.5f %.5f\n" % tuple(q) for q in v)
            o.writelines("3 %d %d %d\n3 %d %d %d\n" % (a, b, c, a, c, d) for a, b, c, d in f)
        os.replace(str(p) + ".tmp", p)
    return str(p)


def picture(subs, W, H, spp, depth=6):
    """light, averaged over the scenes in subs = [(scene, camera)]"""
    it = mi.load_dict(dict(type="aov", aovs="nn:sh_normal,al:albedo", img=dict(type="path", max_depth=depth, hide_emitters=True)))
    acc = 0
    for j, (d, c) in enumerate(subs):
        s = mi.load_dict(dict(d, type="scene", sensor=sensor(c, W, H)))
        acc = acc + np.clip(np.array(mi.render(s, integrator=it, spp=max(4, spp // len(subs)), seed=j)).astype(np.float32), -60, 60) / len(subs)
    three = lambda x: np.ascontiguousarray(np.repeat(np.clip(x, 0, 60)[..., None], 3, -1))
    return denoise(three(acc[..., 0]), albedo=three(np.clip(acc[..., -1], 0, 1)), normal=np.ascontiguousarray(acc[..., 1:4]), hdr=True)[..., 0]


def save(p, l, m=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    v = np.round(np.sqrt(np.clip(l, 0, LMAX) / LMAX) * 65535).astype(np.uint16)
    t = str(p) + ".tmp.png"
    cv2.imwrite(t, v, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if m is not None:
        cv2.imwrite(str(p)[:-4] + "_m.png", np.round(m * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    os.replace(t, p)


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
    W, H = (int(v) for v in a.size.split("x"))
    sh = getattr(S, a.what)
    fr = [int(v) for v in a.frames.split(",")] if a.frames else S.keys(sh)[::a.step]
    d = Path(a.out) if a.out else BUILD / "plates" / a.what
    t0, n = time.time(), 0
    me = sys.modules[__name__]
    for i in fr:
        if (d / f"{i:05d}.png").exists() and not a.redo:
            continue
        fast = a.what == "Fall" and -7 < i - int(S.P.f_of(S.P.CRASH)) < 1
        parts = [list(sh.build(me, i + (k + .5) / 9 * .6 - .3)) for k in range(9)] if fast else [list(sh.build(me, i))]
        for n_, (tag, *_) in reversed(list(enumerate(parts[0]))):
            save(d / f"{i:05d}{tag}.png", picture([q[n_][1:] for q in parts], W, H, a.spp, sh.DEPTH))
        n += 1
        print(a.what, i, "%.1f s a frame" % ((time.time() - t0) / n), flush=True)


if __name__ == "__main__":
    main()
