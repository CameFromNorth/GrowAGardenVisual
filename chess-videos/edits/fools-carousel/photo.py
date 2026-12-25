"""Path tracing (Mitsuba 3, environment of edits/photo_set).   photo.py --beats 12,37 | --frames a,b [--spp N] [--size WxH] [--out dir]

Every picture is saved as linear light: <out>/<name>.npz with rgb (float16) and distance (float16)."""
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
dr.set_thread_count(int(os.environ.get("PHOTO_THREADS", "4")))
mi.set_log_level(mi.LogLevel.Error)
from mitsuba import ScalarTransform4f as M              # noqa: E402
from pyoidn import denoise                              # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assets as A                                      # noqa: E402
import plan as P                                        # noqa: E402
import scene as C                                       # noqa: E402

rgb = lambda *v: dict(type="rgb", value=[float(x) for x in v] if len(v) == 3 else float(v[0]))


def tex(name, raw=True, **k):
    a = np.load(A.TEX / f"{name}.npy").astype(np.float32)[::-1]                                              # row 0 of a bitmap is v = 0: our nearest rank
    a = a[..., None] if a.ndim == 2 else a
    return dict(type="bitmap", bitmap=mi.Bitmap(np.ascontiguousarray(a)), raw=raw, filter_type="bilinear", wrap_mode="clamp", **k)


BRASS = dict(type="twosided", bsdf=dict(type="roughconductor", material="Au", alpha=.16, distribution="ggx", specular_reflectance=rgb(.86, .74, .62)))
GOLD = dict(type="twosided", bsdf=dict(type="roughconductor", material="Au", alpha=.075, distribution="ggx", specular_reflectance=rgb(.98, .93, .84)))
EBONY = dict(type="principled", base_color=rgb(.0075, .0062, .0055), roughness=.26, specular=.50, clearcoat=1.0, clearcoat_gloss=.965)
PORCELAIN = dict(type="principled", base_color=rgb(.86, .795, .690), roughness=.24, specular=.55, clearcoat=1.0, clearcoat_gloss=.970)
VELVET = dict(type="twosided", bsdf=dict(type="principled", base_color=rgb(.24, .0055, .008), roughness=.85, specular=.12, sheen=1.0, sheen_tint=.75))


class World:
    def __init__(self, lo=""):
        self.st, self.grp = {}, {}
        ply = lambda p, b, **k: dict(type="ply", filename=str(p), bsdf=b, **k)
        b = {k: mi.load_dict(v) for k, v in dict(brass=BRASS, gold=GOLD, ebony=EBONY, porcelain=PORCELAIN, velvet=VELVET).items()}
        for k in A.KINDS:
            for c in "wb":
                d = dict(type="shapegroup", body=ply(A.MESH / f"piece_{k}{lo}.ply", b["porcelain" if c == "w" else "ebony"]), ring=ply(A.MESH / f"ring_{k}{lo}.ply", b["brass"]))
                if k == "king":
                    d["cross"] = ply(A.MESH / f"cross{lo}.ply", b["gold"])
                if k == "queen":
                    d["orb"] = ply(A.MESH / f"orb{lo}.ply", b["gold"])
                self.grp[k, c] = mi.load_dict(d)
        self.grp["fool", "b"] = mi.load_dict(dict(type="shapegroup", body=ply(A.MESH / f"piece_knight{lo}.ply", b["ebony"]), ring=ply(A.MESH / f"ring_knight{lo}.ply", b["brass"]),
                                                  ruff=ply(A.MESH / f"ruff{lo}.ply", b["velvet"]), hook=ply(A.MESH / f"hook{lo}.ply", b["gold"])))
        self.grp["bell"] = mi.load_dict(dict(type="shapegroup", bell=ply(A.MESH / f"bell{lo}.ply", b["gold"])))
        h = A.HALF + A.BAND + .02
        top = dict(type="bumpmap", arbitrary=dict(tex("height")), scale=.010,
                   bsdf=dict(type="blendbsdf", weight=tex("brass"), a=dict(type="principled", base_color=tex("colour"), roughness=tex("rough"), specular=.5, clearcoat=.7, clearcoat_gloss=.975),
                             b=dict(type="roughconductor", material="Au", alpha=.17, specular_reflectance=rgb(.86, .74, .60))))
        self.st["board"] = mi.load_dict(dict(type="rectangle", to_world=M().scale([h, h, 1]), bsdf=top))
        self.st["floor"] = mi.load_dict(dict(type="disk", to_world=M().translate([0, 0, -.95]).scale([16, 16, 1]), bsdf=dict(type="principled", base_color=rgb(.030, .011, .007), roughness=.42, specular=.05)))
        self.grp["box"] = mi.load_dict(dict(                # the music box never changes: one group, its tree is built once
            type="shapegroup", rim=ply(A.MESH / f"rim{lo}.ply", dict(type="twosided", bsdf=dict(type="roughconductor", material="Au", alpha=.20, specular_reflectance=rgb(.80, .67, .52)))),
            cups=ply(A.MESH / f"cups{lo}.ply", b["brass"]),
            body=ply(A.MESH / f"body{lo}.ply", dict(type="principled", base_color=rgb(.060, .026, .013), roughness=.42, specular=.4, clearcoat=.3, clearcoat_gloss=.85))))
        pic = lambda n: np.ascontiguousarray(np.load(A.BUILD / f"{n}.npy")[::-1])
        self.cur, self.fri = pic("curtain"), pic("fringe")
        self.glow = {}

    def cloth(self, n, k, level):
        """a panel of curtain or fringe that shines with its baked light; kept for every level that occurs (steps of 4 %)"""
        q = round(math.log(max(level, 1e-3)) / .04)
        if ("t", n, q) not in self.glow:
            a = (self.cur if n == "curtain" else self.fri) * math.exp(q * .04)
            if len(self.glow) > 60:
                self.glow.clear()
            self.glow["t", n, q] = mi.load_dict(dict(type="bitmap", bitmap=mi.Bitmap(np.ascontiguousarray(a.astype(np.float32))), raw=True))
        if (n, k, q) not in self.glow:
            self.glow[n, k, q] = mi.load_dict(dict(type="ply", filename=str(A.MESH / f"{n}{k}.ply"),
                                                   bsdf=dict(type="twosided", bsdf=dict(type="diffuse", reflectance=rgb(.10, .004, .005) if n == "curtain" else rgb(.25, .14, .05))),
                                                   emitter=dict(type="area", sampling_weight=0.0, radiance=self.glow["t", n, q])))
        return self.glow[n, k, q]

    def scene(self, b, W, H, spp, cam=None, crop=None, change=None, men=None):
        L, d = C.light(b), dict(type="scene")
        L.update(change or {})
        d.update(self.st)
        d.update({"g_%s" % ("_".join(k) if isinstance(k, tuple) else k): v for k, v in self.grp.items()})
        d["box"] = dict(type="instance", g=self.grp["box"])
        for n, (k, c, T, B) in enumerate(C.pieces(b) if men is None else men):
            d[f"p{n}"] = dict(type="instance", g=self.grp[k, c], to_world=mi.ScalarTransform4f(T.tolist()))
            if B is not None:
                d[f"bell{n}"] = dict(type="instance", g=self.grp["bell"], to_world=mi.ScalarTransform4f(B.tolist()))

        def soft(o, t, a, h, e, w=1.0):
            return dict(type="rectangle", to_world=M().look_at(origin=o, target=t, up=[0, .01, 1]) @ M().scale([a, h, 1]),
                        emitter=dict(type="area", radiance=rgb(*e), sampling_weight=w), bsdf=dict(type="diffuse", reflectance=rgb(0.)))

        def spot(o, t, e, cut, beam, w):
            return dict(type="spot", to_world=M().look_at(origin=[float(v) for v in o], target=[float(v) for v in t], up=[0, .01, 1]), intensity=rgb(*e), cutoff_angle=cut, beam_width=beam,
                        sampling_weight=w)
        k, r, f = L["key"], L["rim"], L["fill"]
        if k > .002:
            d["key"] = soft(list(L["key_at"]), [0, .3, 0], 1.9, 2.4, (32 * k, 23.2 * k, 14.7 * k), 1.6)
        if r > .002:
            d["rim_l"] = soft([8.5, 8.0, 6.5], [0, 0, .3], 1.5 * L["rim_w"], 3.0, (5.2 * r, 7.6 * r, 12.0 * r), .8)
            if L["rim_r"]:
                d["rim_r"] = soft([-9.5, 7.0, 5.0], [0, 0, .3], .9 * L["rim_w"], 3.0, (4.2 * r, 6.0 * r, 9.5 * r), .4)
        if L["top"] > .002:                             # large soft panel: its sheen lies on the polish and on the black heads
            d["top"] = soft([0, 9.5, 12.5], [0, 0, 0], 4.5, 1.8, tuple(v * L["top"] for v in (3.6, 3.1, 2.5)), .8)
        d["env"] = dict(type="constant", radiance=rgb(.060 * f, .050 * f, .047 * f), sampling_weight=.15)
        bl = np.stack([L["bulbs"] * c for c in (17.0, 8.4, 2.7)], -1)[None].astype(np.float32) + 1e-3
        d["bulbs"] = dict(type="ply", filename=str(A.MESH / "bulbs.ply"), bsdf=dict(type="diffuse", reflectance=rgb(.3)),
                          emitter=dict(type="area", sampling_weight=.55, radiance=dict(type="bitmap", bitmap=mi.Bitmap(np.ascontiguousarray(bl)), raw=True, filter_type="nearest", wrap_mode="clamp")))
        c = cam or C.camera(b)
        eye = math.atan2(c["o"][1], c["o"][0])
        if L["front"] > .002:                           # a dim panel behind the camera: brass and ebony have something to reflect
            f_ = (c["t"] - c["o"]) / np.linalg.norm(c["t"] - c["o"])
            d["front"] = soft((c["o"] - 2.2 * f_ + [0, 0, 1.0]).tolist(), c["t"].tolist(), 2.2, 1.7, tuple(v * L["front"] for v in (1.55, 1.30, .92)), .8)
        for n in range(12):
            w = abs((((n + .5) / 12 * 2 * math.pi - eye) + math.pi) % (2 * math.pi) - math.pi)
            if np.hypot(*c["o"][:2]) > 13.4 and w < math.radians(75):
                continue
            d[f"curtain{n}"] = self.cloth("curtain", n, L["curtain"] * .62)
            d[f"fringe{n}"] = self.cloth("fringe", n, L["curtain"] * .62 * 1.5)
        if L["star"] > .002:                            # the one lamp that stays on the queen
            x, y = L["star_at"]
            g = 620. * L["star"]
            d["star"] = spot([x + .9, y - 1.6, 11], [x, y, .5], (g, .80 * g, .52 * g), 4.4, 3.2, 2.0)
        if L["prison"] > .002:                          # hard and low, from behind the white men to the king
            g = L["prison"]
            d["prison"] = dict(type="projector", to_world=M().look_at(origin=C.LAMP.tolist(), target=C.AIM.tolist(), up=[0, 0, 1]), fov=2 * math.degrees(math.atan(C.SPREAD)), fov_axis="x",
                               irradiance=dict(type="bitmap", bitmap=mi.Bitmap(bars()), raw=True), scale=PRISON * g, sampling_weight=2.4)
            if L["back"]:
                d["back"] = spot(C.BACK, [-2.0, 2.7, .85], (620. * g, 440. * g, 240. * g), 11.0, 8.0, .9)          # behind the fool: his outline, and light in the dust
        if L["edge"] > .002:                            # a small bright panel high behind the fool draws his edge
            d["edge"] = soft(list(L["edge_at"]), [-1.5, 2.5, .9], .55, .55, tuple(v * L["edge"] for v in (120., 88., 50.)), 1.2)
        if L["slide"] > .002:                           # marked squares, thrown on the board by a slide projector
            d["slide"] = dict(type="projector", to_world=M().look_at(origin=[0, 0, 30], target=[0, 0, 0], up=[0, 1, 0]), fov=2 * math.degrees(math.atan(4.2 / 30)), fov_axis="x",
                              irradiance=dict(type="bitmap", bitmap=mi.Bitmap(slide()), raw=True), scale=2000. * L["slide"], sampling_weight=1.3)
        foc = float(np.dot(c["focus"] - c["o"], (c["t"] - c["o"]) / np.linalg.norm(c["t"] - c["o"])))
        d["sensor"] = dict(type="thinlens", fov=c["fov"], fov_axis="y", near_clip=.05, far_clip=200., aperture_radius=c["f"], focus_distance=foc,
                           to_world=M().look_at(origin=c["o"].tolist(), target=c["t"].tolist(), up=[0, 0, 1]),
                           film=dict(type="hdrfilm", width=W, height=H, pixel_format="rgb", rfilter=dict(type="box"),
                                     **(dict(crop_offset_x=crop[0], crop_offset_y=crop[1], crop_width=crop[2], crop_height=crop[3]) if crop else {})), sampler=dict(type="independent", sample_count=spp))
        return mi.load_dict(d, optimize=False)


PRISON = 58.0


def bars(n=768):
    """the slide before the hard lamp: upright bars in a round, soft-edged field"""
    y, x = np.mgrid[:n, :n].astype(np.float32)
    u, v = (x + .5) / n * 2 - 1, (y + .5) / n * 2 - 1
    f = np.abs(((u * C.BARS / 2 + .25) % 1) - .5) * 2   # 0 in the middle of a gap, 1 in the middle of a bar
    g = np.clip((.60 - f) / .10 + .5, 0, 1)
    k = np.clip((-v - .30) / .16, 0, 1)                 # row 0 is up: crown and cross of the king stand above the bars
    g = (g * (1 - k) + .72 * k) * np.clip((1.0 - np.hypot(u, v)) / .16, 0, 1)
    return np.ascontiguousarray((g[..., None] * np.array([1.0, .72, .40], np.float32)).astype(np.float32))


def slide(n=1680):
    """row 0 = +y; 8.4 squares wide: his own men stand on red, the step of the knight is a line of light, the king's square is gold"""
    y, x = np.mgrid[:n, :n].astype(np.float32)
    X, Y = (x + .5) / n * 8.4 - 4.2, 4.2 - (y + .5) / n * 8.4
    im = np.zeros((n, n, 3), np.float32)

    def square(s, col):
        c = C.xy(C.sq(s))
        q = np.maximum(np.abs(X - c[0]), np.abs(Y - c[1]))
        men = np.clip((np.hypot(X - c[0] * 1.02, Y - c[1] * 1.02) - .335) / .03, 0, 1)                        # the men themselves stay white
        return (np.clip((.475 - q) / .01, 0, 1) * (.55 + .45 * np.clip((q - .30) / .17, 0, 1)) * (.10 + .90 * men))[..., None] * np.array(col, np.float32)
    for s in C.OWN:                                     # g2 is a light square, it needs more colour
        im = np.maximum(im, square(s, (1.7, .012, .006) if s == "g2" else (1.7, .050, .022)))
    im = np.maximum(im, square("h1", (2.0, .80, .06)))
    f2, f1, h1 = (C.xy(C.sq(s)) for s in ("f2", "f1", "h1"))
    for a, b in ((f2, f1), (f1, h1)):
        d = (b - a) / np.linalg.norm(b - a)
        s, q = (X - a[0]) * d[0] + (Y - a[1]) * d[1], np.abs((X - a[0]) * d[1] - (Y - a[1]) * d[0])
        m = np.clip((.105 - q) / .025 + .5, 0, 1) * np.clip((s + .085) / .02, 0, 1) * np.clip((np.linalg.norm(b - a) + .085 - s) / .02, 0, 1)
        im = np.maximum(im, m[..., None] * np.array([1.6, .95, .36], np.float32))
    return np.ascontiguousarray(im)


_w = {}


def picture(b, W, H, spp, sub=1, db=0.0, seed=0, depth=5, cam=None, crop=None, change=None, men=None):
    """denoised light and distance at beat b; sub > 1: mean of sub positions within the shutter db (beats)"""
    lo = "_lo" if b < 49 else ""                    # from high above lighter meshes are enough
    if lo not in _w:
        _w.clear()
        _w[lo] = World(lo)
    acc = None
    it = mi.load_dict(dict(type="aov", aovs="nn:sh_normal,al:albedo,dd:depth", img=dict(type="path", max_depth=depth, rr_depth=4)))
    for n in range(sub):
        q = b + (0 if sub == 1 else db * ((n + .5) / sub - .5))
        for c in (P.AGAIN, C.CUT_HIT, C.CUT_CORNER, C.CUT_HIGH, C.CUT_BACK, C.CUT_END):                         # the shutter never stays open over a cut
            q = max(q, c + 1e-4) if b >= c else min(q, c - 1e-4)
        s = _w[lo].scene(q, W, H, spp, cam, crop, change, men)
        a = np.array(mi.render(s, integrator=it, spp=spp, seed=seed * 64 + n)).astype(np.float32)
        a[..., :3] = np.minimum(np.nan_to_num(a[..., :3]), 60)
        acc = a if acc is None else acc + a
    a = acc / sub
    k = a.shape[-1] - 7
    c = np.ascontiguousarray
    l = denoise(c(a[..., :3]), albedo=c(np.clip(a[..., k + 3:k + 6], 0, 1)), normal=c(a[..., k:k + 3]), hdr=True)
    return l, a[..., k + 6]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beats")
    ap.add_argument("--spp", type=int, default=16)
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--out", default="test")
    ap.add_argument("--sub", type=int, default=1)
    a = ap.parse_args()
    W, H = (int(v) for v in a.size.split("x"))
    o = P.BUILD / a.out
    o.mkdir(parents=True, exist_ok=True)
    for b in a.beats.split(","):
        t = time.time()
        l, z = picture(float(b), W, H, max(1, a.spp // a.sub), a.sub, .5 / P.FPS / P.T)
        np.savez(o / f"b{float(b):05.2f}.npz", l=l.astype(np.float16), z=z.astype(np.float16), b=float(b))
        cv2.imwrite(str(o / f"b{float(b):05.2f}.png"), (np.clip(l / (1 + l * .4) * 1.2, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1])
        print(b, "%.1f s" % (time.time() - t), flush=True)


if __name__ == "__main__":
    main()
