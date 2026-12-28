"""The photographs in colour (Mitsuba, the shared Staunton set): gold pieces for the board, the hall of the first and last picture, the golden queen.

Runs in build/edits/photo_set/venv.   photo.py sprites | Hall | Crown  [--frames 0,4,..] [--size 1080x1920] [--spp 48]
Output: build/edits/golden-pawn/sprites/g_<piece>.png, plates/<shot>/<frame>.png     16 bit BGR, sqrt(L / 8)"""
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

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "build/edits/golden-pawn"
FINE, LITE = ROOT / "build/edits/queen-for-king/mesh", ROOT / "build/edits/money-carlsen/mesh"
rgb = lambda *v: dict(type="rgb", value=list(v) if len(v) > 1 else v[0])
GOLD = dict(type="roughconductor", distribution="ggx", alpha=.16, eta=rgb(.143, .375, 1.442), k=rgb(3.983, 2.386, 1.603), specular_reflectance=rgb(1.0, .93, .80))
BLACK = dict(type="principled", base_color=rgb(.010, .013, .022), roughness=.24, specular=.5, clearcoat=.9, clearcoat_gloss=.92)
LMAX = 8.0


def lamp(o, t, a, b, e):
    up = [0, 0, 1] if math.hypot(o[0] - t[0], o[1] - t[1]) > 1e-3 else [0, 1, 0]
    return dict(type="rectangle", to_world=M().look_at(origin=list(o), target=list(t), up=up) @ M().scale([a, b, 1]), emitter=dict(type="area", radiance=rgb(*e)))


def ply(p, bsdf, T):
    return dict(type="ply", filename=str(p), to_world=T, bsdf=bsdf)


def sensor(c, W, H):
    d = dict(type="perspective", fov=c["fov"], fov_axis="y", near_clip=.05, far_clip=300., to_world=M().look_at(origin=list(c["o"]), target=list(c["t"]), up=list(c.get("up", (0, 0, 1)))),
             film=dict(type="hdrfilm", width=W, height=H, pixel_format="rgb", rfilter=dict(type="box")), sampler=dict(type="independent", sample_count=16))
    if c.get("f"):
        d.update(type="thinlens", aperture_radius=c["f"], focus_distance=c["focus"])
    return d


def beauty(d, c, W, H, spp, hide, depth=6, seed=0):
    s = mi.load_dict(dict(d, type="scene", sensor=sensor(c, W, H)))
    it = mi.load_dict(dict(type="aov", aovs="nn:sh_normal,al:albedo", img=dict(type="path", max_depth=depth, hide_emitters=hide)))
    a = np.array(mi.render(s, integrator=it, spp=spp, seed=seed)).astype(np.float32)
    q = lambda x: np.ascontiguousarray(x)
    return denoise(q(np.clip(a[..., :3], 0, 40)), albedo=q(np.clip(a[..., -3:], 0, 1)), normal=q(a[..., -6:-3]), hdr=True)


def matte(p, T, c, W, H):
    s = mi.load_dict(dict(type="scene", p=ply(p, dict(type="diffuse", reflectance=rgb(1.)), T), sensor=sensor(c, W, H)))
    a = np.array(mi.render(s, integrator=mi.load_dict(dict(type="aov", aovs="al:albedo")), spp=48)).astype(np.float32)
    return np.clip(a[..., -1], 0, 1)


def save(p, l):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p) + ".tmp.png", np.round(np.sqrt(np.clip(l, 0, LMAX) / LMAX) * 65535).astype(np.uint16)[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    os.replace(str(p) + ".tmp.png", p)


def front(k, pitch, U):
    """camera, size and foot of a piece seen from the front, `pitch` degrees from above"""
    f = open(FINE / f"{k}_c.ply", "rb")
    n = 0
    while True:
        s = f.readline().decode().strip()
        n = int(s.split()[-1]) if s.startswith("element vertex") else n
        if s == "end_header":
            break
    v = np.frombuffer(f.read(n * 24), "<f4").reshape(n, 6)[::5, :3]
    p, m = math.radians(pitch), .08
    up, fw = np.array([0, math.sin(p), math.cos(p)]), np.array([0, math.cos(p), -math.sin(p)])
    T = M().rotate([0, 0, 1], 22 if k == "knight" else 0)
    q = v @ np.array(T.matrix)[:3, :3].T
    hi, lo, wd = (q @ up).max() + m, (q @ up).min() - m, np.abs(q[:, 0]).max() + m
    H, W = int(math.ceil((hi - lo) * U)), int(math.ceil(2 * wd * U))
    mid = up * (hi + lo) / 2
    return dict(o=(mid - fw * 60).tolist(), t=mid.tolist(), up=up.tolist(), fov=2 * math.degrees(math.atan((hi - lo) / 120))), W, H, np.array([W / 2, H / 2 + (mid @ up) * U, U]), T, v[:, 2].max()


def sprites(spp=160):
    for k in ("pawn", "queen", "bishop", "rook", "knight"):
        c, W, H, foot, T, top = front(k, 16, 300)
        L = [((-2.6, -4.6, 3.6), 1.1, 1.7, (9, 8.6, 8)), ((3.4, -.6, 1.8), .45, 2.2, (13, 10, 6)), ((-3.2, 2.2, 1.4), .35, 2.0, (6, 8, 13)), ((.3, .8, 5.2), 1.5, 1.0, (9, 8.4, 7.4)), ((1.6, -5.0, .6), .9, .5, (2.4, 1.6, .8))]
        d = dict(env=dict(type="constant", radiance=rgb(.10, .09, .10)), p=ply(FINE / f"{k}_c.ply", GOLD, T))
        for i, (o, a, b, e) in enumerate(L):
            d[f"l{i}"] = lamp((o[0], o[1], o[2] + top * .3), (0, 0, top * .5), a, b, e)
        l, a = beauty(d, c, W, H, spp, True), matte(FINE / f"{k}_c.ply", T, c, W, H)
        save(B / f"sprites/g_{k}.png", l / np.maximum(a, 1 / 64)[..., None])
        cv2.imwrite(str(B / f"sprites/g_{k}_m.png"), np.round(a * 255).astype(np.uint8))
        np.save(B / f"sprites/g_{k}.npy", foot)
        print(k, W, H, flush=True)


def wall_tex(name, crown):
    """the lit wall: a warm pool of light, in the first picture with the shadow of a queen in it"""
    p = B / "tex" / f"{name}.exr"
    if p.exists():
        return str(p)
    n, m = 1200, 1600                                   # 9 x 12 units, floor at the lower edge
    y, x = np.mgrid[:m, :n].astype(np.float32)
    X, Z = (x / n - .5) * 9, (1 - y / m) * 12
    r = np.hypot(X / 1.0, (Z - (2.3 if crown else 1.9)) / 1.22)
    v = .80 / (1 + (r / (1.95 if crown else 1.75)) ** 3.4)
    if crown:
        c, W, H, foot, T, top = front("queen", 0, 300)
        a = matte(FINE / "queen_c.ply", T, c, W, H)
        s = 3.5 * m / 12 / 300                          # the shadow is 3.5 times as tall as she is
        sh = cv2.warpAffine(a, np.float32([[s, 0, n / 2 - s * foot[0]], [0, s, m + .1 * m / 12 - s * foot[1]]]), (n, m))
        soft = cv2.GaussianBlur(sh, (0, 0), 7)
        far = cv2.GaussianBlur(sh, (0, 0), 16)
        w = np.clip(Z / 6, 0, 1)
        v = v * (1 - .97 * (soft * (1 - w) + far * w))
    v = v[::-1]
    col = np.stack([v + .004, v ** 1.22 * .50 + .008, v ** 1.6 * .10 + .024], -1)
    mi.Bitmap(col.astype(np.float32)).write(str(p))
    return str(p)


def hall(name, crown, gain):
    WALL = 4.2
    return dict(env=dict(type="constant", radiance=rgb(.010, .016, .034)),
                wall=dict(type="rectangle", to_world=M().translate([0, WALL, 6]) @ M().rotate([1, 0, 0], 90) @ M().scale([4.5, 6, 1]),
                          emitter=dict(type="area", radiance=dict(type="bitmap", filename=wall_tex(name, crown), raw=True, filter_type="bilinear", to_uv=M().scale([1, 1, 1])))),
                back=dict(type="rectangle", to_world=M().translate([0, WALL + .05, 0]) @ M().rotate([1, 0, 0], 90) @ M().scale([40, 40, 1]), bsdf=dict(type="diffuse", reflectance=rgb(.03, .05, .12))),
                floor=dict(type="rectangle", to_world=M().scale([40, 40, 1]), bsdf=dict(type="principled", base_color=rgb(.012, .022, .055), roughness=.17, specular=.6)))


class Hall:
    """he, small, in front of the shadow of what he will be; the others stand around in the dark and look past him"""
    A, N, STEP = -60, 84, 12                                             # frames 0..: the first picture; the last picture is the end of the same path
    @staticmethod
    def scene(i):
        u = i / 60
        c = dict(o=(.16 - .16 * u, -9.6 + .34 * u, .98), t=(0, 0, 1.93), fov=33., f=.045, focus=9.4 - .34 * u)
        P_ = lambda k, x, y, s, r=0: ply(LITE / f"{k}.ply", BLACK, M().translate([x, y, 0]) @ M().rotate([0, 0, 1], r) @ M().scale(s))
        d = dict(hall("hall", True, 1), he=ply(LITE / "pawn.ply", GOLD, M().translate([0, -.9, 0]) @ M().scale(1.04)),
                 a=P_("rook", -1.62, .9, 1.55), b=P_("bishop", 1.66, .8, 1.5, 200), c=P_("knight", -1.02, -4.6, .92, 250), e=P_("pawn", 1.10, -4.9, 1.0, 20),
                 key=lamp((-1.9, -5.2, 4.2), (0, -.9, .8), .55, .75, (40, 32, 21)), rimr=lamp((4.4, 1.2, 3.0), (.6, -1.5, 1.0), .35, 2.2, (4.0, 6.2, 11)), riml=lamp((-4.4, .6, 3.2), (-.6, -1.5, 1.0), .35, 2.2, (4.0, 6.2, 11)))
        return d, c


class Crown:
    """he became a queen"""
    A, N, STEP = 0, 48, 6
    @staticmethod
    def scene(i):
        u = i / 60
        an = math.radians(-9 + 15 * u)
        D = 8.6 - .9 * u
        c = dict(o=(D * math.sin(an), -D * math.cos(an), .72 + .1 * u), t=(0, 0, 1.52), fov=33., f=.05, focus=D - .3)
        P_ = lambda k, x, y, s, r=0: ply(LITE / f"{k}.ply", BLACK, M().translate([x, y, 0]) @ M().rotate([0, 0, 1], r) @ M().scale(s))
        d = dict(hall("glow", False, 1), she=ply(FINE / "queen_c.ply", GOLD, M().rotate([0, 0, 1], 14) @ M().scale(2.15)),
                 a=P_("king", -1.55, 1.9, 1.15), b=P_("rook", 1.6, 1.8, 1.15),
                 key=lamp((-2.6, -4.6, 4.4), (0, 0, 1.2), .8, 1.3, (20, 17, 13)), rimr=lamp((3.8, .8, 3.0), (0, 0, 1.2), .35, 2.4, (14, 13, 14)), riml=lamp((-3.9, 1.6, 2.2), (0, 0, 1.1), .3, 2.2, (6, 8, 13)),
                 low=lamp((2.4, -5.0, .8), (0, 0, 1.0), .5, 1.0, (4, 2.6, 1.2)))
        return d, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--frames")
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--spp", type=int, default=48)
    ap.add_argument("--out", default="plates")
    a = ap.parse_args()
    if a.what == "sprites":
        return sprites()
    W, H = (int(v) for v in a.size.split("x"))
    sh = globals()[a.what]
    for i in [int(v) for v in a.frames.split(",")] if a.frames else range(sh.A, sh.N + 1, sh.STEP):
        p = B / a.out / a.what / f"{i:05d}.png"
        if p.exists():
            continue
        t = time.time()
        d, c = sh.scene(i)
        save(p, beauty(d, c, W, H, a.spp, False))
        print(a.what, i, "%.1f s" % (time.time() - t), flush=True)


if __name__ == "__main__":
    main()
