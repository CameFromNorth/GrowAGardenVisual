"""The photographs: Mitsuba scenes with the shared Staunton set (edits/photo_set), black and white, linear light on disk.

Runs in build/edits/photo_set/venv.   photo.py <shot> [--frames 0,10,..] [--spp 14] [--size 1080x1920]
Output: build/edits/gold-coins/plates/<shot>/<frame>.png   16 bit, sqrt(L / 4)      <frame>_m.png  matte of what stands in front of the type      <frame>c.png  matte of the gold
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
GOLD = dict(type="principled", base_color=rgb(.62), metallic=1.0, roughness=.27, specular=.5)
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


def piece(k, col, T):
    return dict(type="ply", filename=str(BUILD / f"mesh/{k}.ply"), to_world=T, bsdf=BLACK if col == "b" else WHITE)


def coin(T):
    """a coin with a raised rim and a small crown on it, turned out of one profile"""
    p = BUILD / "mesh/coin.ply"
    if not p.exists():
        import shots
        R, h = shots.Coins.R, shots.Coins.THICK / 2
        prof = [(0, .62), (.30, .62), (.34, .80), (.42, .80), (.46, .62), (.80, .62), (.84, 1.0), (.96, 1.0), (1.0, .86)]
        prof = [(r * R, z * h) for r, z in prof] + [(r * R, -z * h) for r, z in prof[::-1]]
        n, V, F = 96, [], []
        for a, b in zip(prof, prof[1:]):
            dr, dz = b[0] - a[0], b[1] - a[1]
            l = math.hypot(dr, dz)
            if l == 0:
                continue
            o = len(V)
            for k in range(n):
                c, s = math.cos(2 * math.pi * k / n), math.sin(2 * math.pi * k / n)
                for r, z in (a, b):
                    V.append((r * c, r * s, z, -dz / l * c, -dz / l * s, dr / l))
            for k in range(n):
                p0, p1, q0, q1 = o + 2 * k, o + 2 * k + 1, o + 2 * ((k + 1) % n), o + 2 * ((k + 1) % n) + 1
                F += [(p0, p1, q1), (p0, q1, q0)]
        V = np.array(V, "<f4")
        with open(str(p) + ".tmp", "wb") as f:
            f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(V) + "".join("property float %s\n" % q for q in ("x", "y", "z", "nx", "ny", "nz")) +
                     "element face %d\nproperty list uchar int vertex_indices\nend_header\n" % len(F)).encode())
            f.write(V.tobytes())
            f.write(np.array([(3, *q) for q in F], dtype=[("n", "u1"), ("a", "<i4"), ("b", "<i4"), ("c", "<i4")]).tobytes())
        os.replace(str(p) + ".tmp", p)
    return dict(type="ply", filename=str(p), to_world=T, bsdf=dict(type="twosided", b=GOLD))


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


_sc = {}


def grouped(d):
    """the same piece more than once: one mesh, many instances (loading is most of the work)"""
    n = {}
    for k, v in d.items():
        if isinstance(v, dict) and v.get("type") == "ply":
            n.setdefault((v["filename"], str(v["bsdf"])), []).append(k)
    out = dict(d)
    for i, ks in enumerate(n.values()):
        if len(ks) > 1:
            v = d[ks[0]]
            out = dict({f"grp{i}": dict(type="shapegroup", m=dict(type="ply", filename=v["filename"], bsdf=v["bsdf"]))}, **out)
            for k in ks:
                out[k] = dict(type="instance", to_world=d[k]["to_world"], g=dict(type="ref", id=f"grp{i}"))
    return out


def scene(d, key):
    """the last scene of each kind stays loaded; only the camera moves"""
    kind, q = key
    if kind not in _sc or _sc[kind][0] != q:
        _sc[kind] = (q, mi.load_dict(dict(grouped(d), type="scene")))
    return _sc[kind][1]


def beauty(d, c, W, H, spp, seed=0, depth=6, key=None):
    s = scene(d, key)
    it = dict(type="aov", aovs="nn:sh_normal,al:albedo", img=dict(type="path", max_depth=depth, hide_emitters=True))
    a = np.array(mi.render(s, sensor=mi.load_dict(sensor(c, W, H)), integrator=mi.load_dict(it), spp=spp, seed=seed)).astype(np.float32)
    three = lambda x: np.ascontiguousarray(np.repeat(np.clip(x, 0, 60)[..., None], 3, -1))
    return denoise(three(a[..., 0]), albedo=three(np.clip(a[..., -1], 0, 1)), normal=np.ascontiguousarray(a[..., 1:4]), hdr=True)[..., 0]


def matte(d, c, W, H, spp=24, key=None, only=None):
    """coverage of the shapes in d (their albedo is replaced by 1; by 0 if they are not in only)"""
    e = {k: (dict(v, bsdf=dif(1.0 if only is None or k in only else 0.0)) if isinstance(v, dict) and "bsdf" in v else v) for k, v in d.items()}
    s = scene(e, key)
    a = np.array(mi.render(s, sensor=mi.load_dict(sensor(c, W, H)), integrator=mi.load_dict(IM), spp=spp)).astype(np.float32)
    return np.clip(a[..., -1], 0, 1)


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
    for i in fr:
        if (d / f"{i:05d}.png").exists() and not a.redo:
            continue
        for tag, sc, front, c in sh.build(sys.modules[__name__], i):
            q = sh.still(i)                                 # frames with the same value show the same things
            if tag == "c":                                  # where the gold is seen
                cv2.imwrite(str(d / f"{i:05d}c.png"), np.round(matte(sc, c, W, H, 16, ("c", q), front) * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
                continue
            save(d / f"{i:05d}{tag}.png", beauty(sc, c, W, H, a.spp, seed=0, depth=sh.DEPTH, key=(tag, q)), matte(front, c, W, H, 16, ("m" + tag, q)) if front else None)
        n += 1
        print(a.what, i, "%.1f s a frame" % ((time.time() - t0) / n), flush=True)


if __name__ == "__main__":
    main()
