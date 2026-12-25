"""The 3D pictures (Mitsuba, luminance).   Runs in build/edits/photo_set/venv:   scene3d.py <shot> [--frames 0,5] [--spp 16] [--s 1.0]
Board: x = files, y = ranks, centre 0, top z = 0, one unit = one square.
Output BUILD/p3/<shot>/<k>.png (16 bit, sqrt(L / 4)), _m matte of board and pieces, _p matte of the pieces; <shot>.json cameras."""
import argparse
import json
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
import plan as P                                        # noqa: E402

G = json.load(open(P.BUILD / "game.json"))
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
rgb = lambda v: dict(type="rgb", value=v)
BLACK = dict(type="principled", base_color=rgb(.012), roughness=.22, specular=.5, clearcoat=.9, clearcoat_gloss=.92)
WHITE = dict(type="principled", base_color=rgb(.80), roughness=.30, specular=.45, clearcoat=.45, clearcoat_gloss=.88)
OVER = 1.12                                             # the plates are larger than the picture: room for shake and punches
clamp = lambda u: min(1.0, max(0.0, u))
mix = lambda a, b, u: tuple(x + (y - x) * u for x, y in zip(a, b))
xy = lambda s: (int(s) % 8 - 3.5, int(s) // 8 - 3.5)


def lamp(o, t, a, b, e):
    up = [0, 0, 1] if math.hypot(o[0] - t[0], o[1] - t[1]) > 1e-3 else [0, 1, 0]
    return dict(type="rectangle", to_world=M().look_at(origin=list(o), target=list(t), up=up) @ M().scale([a, b, 1]), emitter=dict(type="area", radiance=rgb(e)))


def piece(sym, x, y, z=0.0, T=None):
    """symbol and place of a piece"""
    k = KIND[sym.lower()]
    R = M().rotate([0, 0, 1], (-90 if sym.isupper() else 90) if k == "knight" else 20 if k in ("queen", "king") else 0)
    return sym, M().translate([x, y, z]) @ (T @ R if T is not None else R)


def groups(syms):
    """every kind of piece is loaded once, the pieces on the board are instances of it"""
    return {f"g_{'w' if q.isupper() else 'b'}{q.lower()}": dict(type="shapegroup", m=dict(type="ply", filename=str(P.BUILD / "mesh" / f"{KIND[q.lower()]}.ply"), bsdf=WHITE if q.isupper() else BLACK)) for q in syms}


def inst(q, T):
    return dict(type="instance", to_world=T, g=dict(type="ref", id=f"g_{'w' if q.isupper() else 'b'}{q.lower()}"))


def board_tex():
    f = P.BUILD / "checker_a1dark.png"
    if not f.exists():
        n = 256
        a = np.zeros((8 * n, 8 * n), np.float32)
        for j in range(8):
            for i in range(8):
                a[j * n:j * n + n, i * n:i * n + n] = .012 if (i + j) % 2 == 0 else .74             # row 0 of the picture is the first rank: a1 dark, h1 light
        r = np.random.default_rng(3)
        a *= 1 + .02 * cv2.GaussianBlur(r.normal(0, 1, a.shape).astype(np.float32), (0, 0), 2) / .14
        cv2.imwrite(str(f), np.clip(a * 65535, 0, 65535).astype(np.uint16))
    return dict(type="bitmap", filename=str(f), raw=True, filter_type="bilinear")


def cube(x0, x1, y0, y1, z0, z1, b):
    return dict(type="cube", to_world=M().translate([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]) @ M().scale([(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2]), bsdf=b)


def set_board():
    return dict(squares=dict(type="rectangle", to_world=M().translate([0, 0, 0]) @ M().scale([4, 4, 1]),
                         bsdf=dict(type="principled", base_color=board_tex(), roughness=.20, specular=.5, clearcoat=.6, clearcoat_gloss=.93)),
                slab=cube(-4.16, 4.16, -4.16, 4.16, -.40, -.004, dict(type="principled", base_color=rgb(.010), roughness=.25, specular=.5, clearcoat=.5, clearcoat_gloss=.9)))


def light(kind, c):
    """softboxes round the point c"""
    x, y = c
    if kind == "day":
        return dict(env=dict(type="constant", radiance=rgb(.34)), key=lamp((x - 4.5, y - 4.5, 6.5), (x, y, .6), 2.0, 2.0, 11.), rim=lamp((x + 1.5, y + 6.0, 3.6), (x, y, .8), .7, 2.6, 15.),
                    side=lamp((x + 6.0, y - 1.5, 2.4), (x, y, .8), .5, 2.4, 11.))
    if kind == "hero":                                  # hard light from the side and behind: the drop
        return dict(env=dict(type="constant", radiance=rgb(.055)), key=lamp((x - 2.3, y - 5.6, 4.0), (x, y, 1.0), .9, 1.5, 21.), rim=lamp((x - 5.0, y + 3.8, 3.6), (x, y, .9), .55, 2.6, 34.),
                    side=lamp((x + 5.2, y + 4.4, 2.6), (x, y, .8), .5, 2.4, 30.), top=lamp((x, y, 8.), (x, y, 0), 1.2, 1.2, 6.))
    if kind == "night":
        return dict(env=dict(type="constant", radiance=rgb(.035)), key=lamp((x + 4.6, y - 1.0, 5.2), (x, y, .5), 1.1, 1.1, 21.), rim=lamp((x - 4.4, y + 3.2, 2.8), (x, y, .7), .45, 2.4, 34.),
                    rim2=lamp((x + 3.0, y + 6.0, 3.0), (x, y, .7), .5, 2.4, 20.), front=lamp((x + 1.0, y - 7.0, 1.6), (x, y, .7), .7, 1.6, 7.))
    if kind == "night2":                                # the same for a camera that looks from the eighth rank to the h file
        return dict(env=dict(type="constant", radiance=rgb(.035)), key=lamp((x - 1.5, y + 7.5, 6.5), (x, y, .5), 1.1, 1.1, 24.), rim=lamp((x + 5.0, y + 1.6, 3.0), (x, y, .7), .5, 2.4, 34.),
                    rim2=lamp((x - 3.4, y - 4.8, 3.2), (x, y, .7), .5, 2.4, 26.))
    raise KeyError(kind)


def put(pos, skip=(), hop=None, extra=None):
    d = {}
    for s, q in pos.items():
        if int(s) in skip:
            continue
        x, y = xy(s)
        z, T = hop(int(s), x, y) if hop else (0.0, None)
        d[f"p{s}"] = piece(q, x, y, z, T)
    d.update(extra or {})
    return d


def hopper(t, src, amp=.16):
    """the board jumps when something heavy lands on src at t = 0 (seconds)"""
    sx, sy = xy(src)

    def f(s, x, y):
        r = math.hypot(x - sx, y - sy)
        if src == H6 and s == H7 and t > 0:             # the black king is thrown back, rocks and comes to rest
            th = 15 * math.exp(-t / .19) * math.sin(2 * math.pi * t / .34)
            e = .40 if th > 0 else -.40
            return .05 * math.exp(-t / .08) * math.sin(math.pi * clamp(t / .16)), M().translate([0, e, 0]) @ M().rotate([1, 0, 0], -th) @ M().translate([0, -e, 0])
        u = (t - .012 * r) / .22
        if s == src or not 0 < u < 1:
            return 0.0, None
        a = amp * math.exp(-r / 3.2)
        k = 4 * u * (1 - u)
        return a * k, M().rotate([-(y - sy), x - sx, 0] if r > .1 else [1, 0, 0], 9 * a / .16 * math.sin(2 * math.pi * u) * (1 - u))
    return f


H6, H7, H8, F7, F5, C8 = 47, 55, 63, 53, 37, 58


def drop_z(t, h=4.2, d=.115):
    """height of a piece that is slammed on the board at t = 0"""
    if t < 0:
        return h * min(1.0, (-t / d)) ** 1.35
    u = t / .15
    return .10 * 4 * u * (1 - u) if u < 1 else 0.0


# ---- shots: first and last frame (film), landing beat; at(t) -> objects, camera ------------------------------------------------
class Shot:
    light, fov, spp, c = "hero", 31., 12, (3.5, 1.6)

    def __init__(s, name, f0, f1, beat):
        s.name, s.f0, s.f1, s.beat = name, int(round(f0)), int(round(f1)), beat
        s.t = lambda f: (f / P.FPS - P.t_of(beat)) if beat is not None else 0.0


def _slam(sh, pos, dst, sym, t, **k):
    return put(pos, skip=(dst,), hop=hopper(t, dst), extra=dict(hero=piece(sym, *xy(dst), drop_z(t))), **k)


class A(Shot):                                          # low, from the front right: she lands in front of him
    def at(s, f):
        t = s.t(f)
        u = clamp(t / .66)
        an = math.radians(-46 + 7 * u)
        D = 5.6 - .5 * u
        tg = (3.55, 1.80, 1.02)
        return _slam(s, G["99"]["after"], H6, "Q", t), dict(o=(tg[0] + D * math.cos(an), tg[1] + D * math.sin(an), .42 + .05 * u), t=tg)


class B(Shot):                                          # profile, face to face
    def at(s, f):
        t = s.t(f)
        u = clamp(t / .66)
        return _slam(s, G["99"]["after"], H6, "Q", t), dict(o=(9.3 - .45 * u, 1.35 + .7 * u, .80), t=(3.5, 2.0, 1.12))


class C(Shot):                                          # from above: she falls away from the lens
    fov, c = 30., (3.0, 1.2)

    def at(s, f):
        t = s.t(f)
        u = clamp(t / .66)
        return put(G["99"]["after"], skip=(H6,), hop=hopper(t, H6), extra=dict(hero=piece("Q", *xy(H6), drop_z(t, 8.5, .15)))), \
            dict(o=(2.9, -2.9 - .4 * (1 - u), 11.6 - .5 * u), t=(2.55, 1.25, 0), up=(0, 1, 0))


class M1(Shot):                                         # not played: 51.Rh8 mate, over the rook to the king
    light, c = "night", (3.4, 2.4)

    def at(s, f):
        t = s.t(f)
        u = clamp(t / .66)
        return _slam(s, G["Rh8"]["after"], H8, "R", t), dict(o=(5.15 - .22 * u, 7.1 - .25 * u, 1.72), t=(3.32, 2.3, .96))


class M2(Shot):                                         # not played: 51.Rxf7 mate, along the seventh rank
    light, c = "night2", (2.4, 2.6)

    def at(s, f):
        t = s.t(f)
        u = clamp(t / .66)
        return _slam(s, G["Rxf7"]["after"], F7, "R", t), dict(o=(-2.75 + .2 * u, 6.75 - .16 * u, 1.45), t=(2.5, 2.5, .92))


class K(Shot):                                          # he tips his king: the final position of the game
    light = "day"

    def at(s, f):
        t = s.t(f)
        a = 92.0
        if t < 0:
            th = a * math.exp(5.2 * t) if t > -1.2 else 0.0
        else:
            th = a - 8 * abs(math.sin(math.pi * t / .20)) * math.exp(-t / .09)
        r = .40
        x, y = xy(H7)
        T = M().rotate([0, 0, 1], -24) @ M().translate([0, r, 0]) @ M().rotate([1, 0, 0], -th) @ M().translate([0, -r, 0])
        u = clamp((f - s.f0) / (s.f1 - s.f0))
        return put(G["99"]["after"], skip=(H7,), extra=dict(kk=piece("k", x, y, 0, T))), dict(o=(13.6 - .3 * u, 2.1 + .3 * u, 1.25), t=(3.5, 2.92, 1.30))


class Z(Shot):                                          # the queen alone on h6
    spp, light = 64, "hero"

    def at(s, f):
        an, k = math.radians(-46), .19                  # she stands a little to the right of the middle
        tg = (3.5 + k * math.sin(an), 1.5 - k * math.cos(an), 1.33)
        return dict(hero=piece("Q", *xy(H6))), dict(o=(tg[0] + 4.9 * math.cos(an), tg[1] + 4.9 * math.sin(an), .50), t=tg)


class Q0(Z):                                            # first frame: the same picture with the black queen
    light = "day"

    def at(s, f):
        d, c = Z.at(s, f)
        return dict(hero=piece("q", *xy(H6))), c


class L(Shot):                                          # his king on h1, alone in the dark
    spp, light, c = 64, "lone", (3.5, -3.5)

    def at(s, f):
        return dict(hero=piece("K", *xy(7))), dict(o=(3.5, -9.2, 1.0), t=(3.5, -3.5, 1.02))


r_ = lambda b: P.fr(b)
SHOTS = dict(A=A("A", r_(19) - 1, r_(20.5) - 1, 19), B=B("B", r_(20.5) - 5, r_(22) - 5, 20.5), C=C("C", r_(22) - 5, r_(23.5), 22), M1=M1("M1", r_(28.5) - 4, r_(30) + 1, 28.5),
             M2=M2("M2", r_(38) - 4, r_(39.5) + 1, 38), K=K("K", r_(43), r_(45.1), 44.5), Z=Z("Z", 0, 0, None), Q0=Q0("Q0", 0, 0, None), L=L("L", 0, 0, None))


def lights(sh):
    if sh.light == "lone":
        x, y = sh.c
        return dict(env=dict(type="constant", radiance=rgb(.006)), a=lamp((x - 3.4, y + 2.4, 2.6), (x, y, 1), .35, 2.2, 22.), b=lamp((x + 3.4, y + 2.4, 2.6), (x, y, 1), .35, 2.2, 14.),
                    top=lamp((x, y - 1.2, 6.5), (x, y, .8), .7, .7, 13.))
    return light(sh.light, sh.c)


def sensor(c, W, H, fov):
    return dict(type="perspective", fov=2 * math.degrees(math.atan(math.tan(math.radians(fov / 2)) * OVER)), fov_axis="y", near_clip=.05, far_clip=200.,
                to_world=M().look_at(origin=list(c["o"]), target=list(c["t"]), up=list(c.get("up", (0, 0, 1)))),
                film=dict(type="hdrfilm", width=W, height=H, pixel_format="luminance_alpha", rfilter=dict(type="box")), sampler=dict(type="independent", sample_count=16))


MATTE = dict(type="aov", aovs="al:albedo,pp:position", img=dict(type="path", max_depth=1, hide_emitters=True))
BEAUTY = dict(type="aov", aovs="nn:sh_normal,al:albedo", img=dict(type="path", max_depth=5, hide_emitters=True))
three = lambda x: np.ascontiguousarray(np.repeat(np.clip(x, 0, 60)[..., None], 3, -1))
_sc = {}


def scene(sh, ob, c, W, H):
    """two scenes per shot (the picture; the same without lamps for the mattes); only camera and pieces are moved from frame to frame"""
    if _sc.get("key") != (sh.name, W, H):
        base = dict(set_board(), **groups({q for q, _ in ob.values()}), **{k: inst(*v) for k, v in ob.items()}, cam=sensor(c, W, H, sh.fov), type="scene")
        _sc.update(key=(sh.name, W, H), a=mi.load_dict(dict(base, **lights(sh))), b=mi.load_dict(base), ia=mi.load_dict(BEAUTY), ib=mi.load_dict(MATTE))
        _sc.update(pa=mi.traverse(_sc["a"]), pb=mi.traverse(_sc["b"]))
        return
    for p in (_sc["pa"], _sc["pb"]):
        for k, (q, T) in ob.items():
            p[f"{k}.to_world"] = mi.Transform4f(T.matrix)
        p["cam.to_world"] = mi.Transform4f(M().look_at(origin=list(c["o"]), target=list(c["t"]), up=list(c.get("up", (0, 0, 1)))).matrix)
        p.update()


def render(sh, f, spp, W, H):
    sub = [f]
    if sh.beat is not None and (sh.name != "K" and -.16 < sh.t(f) < .02 or sh.name == "K" and -.30 < sh.t(f) < .03):      # real motion blur while it falls
        k = 4 if sh.name == "K" else 7
        sub = [f + (j + .5) / k * .6 - .3 for j in range(k)]
    acc = mt = 0
    for j, q in enumerate(sub):
        ob, c = sh.at(q)
        scene(sh, ob, c, W, H)
        a = np.array(mi.render(_sc["a"], integrator=_sc["ia"], spp=max(3, spp // len(sub)), seed=j)).astype(np.float32)
        acc = acc + np.concatenate([np.clip(a[..., :1], 0, 40), a[..., 2:6]], -1) / len(sub)
        a = np.array(mi.render(_sc["b"], integrator=_sc["ib"], spp=2 if len(sub) > 1 else 12, seed=j)).astype(np.float32)
        mt = mt + np.stack([np.clip(a[..., 1], 0, 1), np.clip(a[..., -1] * 14, 0, 1)], -1) / len(sub)
    l = denoise(three(acc[..., 0]), albedo=three(np.clip(acc[..., 4], 0, 1)), normal=np.ascontiguousarray(acc[..., 1:4]), hdr=True)[..., 0]
    return l, mt[..., 0] , mt[..., 1], sh.at(f)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--frames")
    ap.add_argument("--spp", type=int)
    ap.add_argument("--s", type=float, default=.70)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--to", default="p3")
    a = ap.parse_args()
    for w in a.what.split(","):
        sh = SHOTS[w]
        d = P.BUILD / a.to / w
        d.mkdir(parents=True, exist_ok=True)
        s = 1.0 if sh.beat is None else a.s
        W, H = int(round(P.W * OVER * s)), int(round(P.H * OVER * s))
        fs = [int(v) for v in a.frames.split(",")] if a.frames else range(sh.f0, sh.f1 + 1)
        t0 = time.time()
        for n, f in enumerate(fs):
            p = d / f"{f:04d}.png"
            if p.exists() and not a.redo:
                continue
            l, m, q, c = render(sh, f, a.spp or sh.spp, W, H)
            cv2.imwrite(str(p)[:-4] + "_m.png", np.round(m * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
            cv2.imwrite(str(p)[:-4] + "_p.png", np.round(q * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
            json.dump(dict(c, fov=sh.fov), open(str(p)[:-4] + ".json", "w"))
            cv2.imwrite(str(p) + ".tmp.png", np.round(np.sqrt(np.clip(l, 0, 4) / 4) * 65535).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])
            os.replace(str(p) + ".tmp.png", p)
            print(w, f, "%.1f s a frame" % ((time.time() - t0) / (n + 1)), flush=True)


if __name__ == "__main__":
    main()
