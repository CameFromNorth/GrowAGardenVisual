"""Mitsuba worker: one JSON request per line on stdin -> RGBA PNG on disk + one JSON answer per line on stdout.
Runs in build/edits/photo_set/venv.  Normally you don't call this yourself; use cutout() from __init__.py."""
import json
import math
import os
import sys
from pathlib import Path

for f in ("/usr/lib/x86_64-linux-gnu/libLLVM-20.so", "/usr/lib/x86_64-linux-gnu/libLLVM-18.so", "/usr/lib/x86_64-linux-gnu/libLLVM-17.so"):
    if os.path.exists(f):
        os.environ.setdefault("DRJIT_LIBLLVM_PATH", f)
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

HERE = Path(__file__).resolve().parent
MESH = HERE.parent.parent / "build/edits/photo_set/mesh"
TOP = dict(pawn=.94, knight=1.17, bishop=1.44, rook=1.12, queen=1.69, king=1.95)
TOPC = dict(pawn=.68, knight=.86, bishop=.915, rook=.79, queen=.955, king=1.03)
MAT = dict(black=dict(type="principled", base_color=dict(type="rgb", value=.014), roughness=.23, specular=.5, clearcoat=.9, clearcoat_gloss=.92),
           white=dict(type="principled", base_color=dict(type="rgb", value=.74), roughness=.30, specular=.45, clearcoat=.45, clearcoat_gloss=.88))
# (position relative to the aim point, half width, half height, radiance); camera sits on -y, light sizes in squares
LIGHT = dict(
    studio=[((-3.4, -3.0, 3.6), 1.5, 1.5, 9), ((3.6, 1.8, 1.4), .45, 2.2, 22), ((-3.2, 2.6, 1.2), .30, 2.0, 15), ((2.5, -4, .3), 1.5, 1.5, .8)],
    rim=[((3.2, 2.2, 1.0), .40, 2.4, 30), ((-3.2, 2.2, 1.0), .40, 2.4, 30), ((0, -4.5, 3.5), 1.2, 1.2, .55)],
    flat=[((-2.2, -4.2, 3.6), 2.2, 2.2, 5.5), ((3.4, -1.6, 2.6), .9, 2.0, 6), ((0, 2.6, 3.4), 2.0, .8, 9)],
    top=[((0, -.6, 4.4), 1.0, 1.0, 22), ((0, 3.4, 1.6), 1.6, .8, 7), ((0, -5, .5), 1.5, 1.5, .35)],
    under=[((0, -2.4, -2.0), .9, .9, 13), ((2.8, 2.4, .8), .35, 2.0, 16), ((-2.8, 2.4, .8), .35, 2.0, 16)],
    side=[((-4.0, -.8, 1.2), .9, 1.8, 17), ((3.4, 2.4, 1.0), .25, 2.0, 14)],
)
ENV = dict(studio=.035, rim=.006, flat=.22, top=.012, under=.008, side=.010)
GAIN = dict(black=dict(studio=1.15, rim=.8, flat=1.5, top=1.4, under=1.0, side=1.2), white=dict(studio=.62, rim=.45, flat=.60, top=.55, under=.6, side=.60))


def srgb(x):
    return np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 1e-9, None) ** (1 / 2.4) - .055)


def shade(l, contrast):
    """soft shoulder, then a gentle S curve: hard black-and-white without clipped whites"""
    l = l / (1 + .22 * l) * 1.22
    v = srgb(np.clip(l, 0, 1))
    return np.clip(v + contrast * (v - .5) * v * (1 - v) * 4 * .5, 0, 1)


def run(q):
    kind, col = q["kind"], q["colour"]
    H = int(q["size"])
    W = int(round(H * q["aspect"]))
    cmp = q.get("compact", False)
    top = (TOPC if cmp else TOP)[kind]
    aim = top * .5 if q["aim"] is None else q["aim"]
    view = top * 1.16 + .06 if q["view"] is None else q["view"]
    fov = 2 * math.degrees(math.atan(18 / q["lens"]))                      # lens in mm on a 36 mm high picture
    D = view / 2 / math.tan(math.radians(fov / 2))
    p, r = math.radians(q["pitch"]), math.radians(q["roll"])
    fw = np.array([0, math.cos(p), -math.sin(p)])
    eye = np.array([0, 0, aim]) - fw * D
    up = np.array([0, math.sin(p), math.cos(p)])
    rt = np.array([1., 0, 0])
    up2 = up * math.cos(r) + rt * math.sin(r)
    sensor = dict(type="perspective", fov=fov, fov_axis="y", near_clip=.02, far_clip=200., to_world=M().look_at(origin=eye.tolist(), target=[0, 0, aim], up=up2.tolist()),
                  film=dict(type="hdrfilm", width=W, height=H, pixel_format="luminance_alpha", rfilter=dict(type="box")), sampler=dict(type="independent", sample_count=16))
    # hide_emitters only works on the outermost integrator of the scene
    d = dict(type="scene", integrator=dict(type="aov", aovs="nn:sh_normal", hide_emitters=True, img=dict(type="path", max_depth=5)), sensor=sensor, env=dict(type="constant", radiance=dict(type="rgb", value=ENV[q["light"]])))
    for i, (pos, a, b, e) in enumerate(LIGHT[q["light"]]):
        o = [pos[0], pos[1], pos[2] + aim]
        d[f"l{i}"] = dict(type="rectangle", to_world=M().look_at(origin=o, target=[0, 0, aim], up=[0, 0, 1]) @ M().scale([a, b, 1]), emitter=dict(type="area", radiance=dict(type="rgb", value=e)))
    d["p"] = dict(type="ply", filename=str(MESH / f"{kind}{'_c' if cmp else ''}.ply"), to_world=M().rotate([0, 0, 1], q["yaw"]), bsdf=MAT[col])
    sc = mi.load_dict(d)
    a = np.array(mi.render(sc, spp=int(q["spp"]), seed=int(q.get("seed", 0)))).astype(np.float32)
    lum, al, n = a[..., 0], np.clip(a[..., 1], 0, 1), a[..., -3:]
    c = np.ascontiguousarray(np.repeat(lum[..., None], 3, -1))
    if q["denoise"]:
        c = denoise(c, albedo=np.ascontiguousarray(np.repeat((al * (.75 if col == "white" else .1))[..., None], 3, -1).astype(np.float32)), normal=np.ascontiguousarray(n), hdr=True)
    lum = c[..., 0] / np.maximum(al, 1 / 64) * GAIN[col][q["light"]] * q["gain"]
    v = shade(np.clip(lum, 0, 30), q["contrast"])
    g = np.round(v * 255).astype(np.uint8)
    im = np.dstack([g, g, g, np.round(al * 255).astype(np.uint8)])
    # pixels just outside the piece keep the edge colour, so resizing leaves no dark or light fringe
    m = (al > .5).astype(np.uint8)
    if m.any() and not m.all():
        _, lab = cv2.distanceTransformWithLabels(1 - m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(lab.max() + 1, np.uint8)
        lut[lab[m > 0]] = g[m > 0]
        e = np.where(m > 0, g, lut[lab])
        im[..., 0] = im[..., 1] = im[..., 2] = e
    tmp = q["out"] + ".tmp.png"
    cv2.imwrite(tmp, im, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    os.replace(tmp, q["out"])

    def px(z, x=0.0):
        v_ = np.array([x, 0, z]) - eye
        f = H / 2 / math.tan(math.radians(fov / 2))
        rt2 = rt * math.cos(r) - up * math.sin(r)
        k = f / (v_ @ fw)
        return [W / 2 + (v_ @ rt2) * k, H / 2 - (v_ @ up2) * k]
    return dict(base=px(0), top=px(top), unit=H / 2 / math.tan(math.radians(fov / 2)) / D, w=W, h=H)


if __name__ == "__main__":
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            q = json.loads(line)
            ans = dict(ok=True, **run(q))
            json.dump(ans, open(q["out"][:-4] + ".json", "w"))
        except Exception as x:                          # report, keep serving
            ans = dict(ok=False, error=f"{type(x).__name__}: {x}")
        print("@" + json.dumps(ans), flush=True)
