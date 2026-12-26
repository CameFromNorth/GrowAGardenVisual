"""Look B in daylight (Mitsuba, colour): plaster, charcoal and orange pieces, their true shadows on the board, the first picture.
Runs in build/edits/photo_set/venv.   photo.py sprites | shadows | hook [WxH spp]"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "golden-pawn"))
import photo as G                                       # noqa: E402   the renderer of the finished film
from photo import M, lamp, mi, ply, rgb                 # noqa: E402
import cv2                                              # noqa: E402

B = G.ROOT / "build/edits/pawn-two-looks"
KINDS = ("pawn", "knight", "bishop", "rook", "queen", "king")
plast = lambda c, r=.32, cc=.35: dict(type="principled", base_color=rgb(*c), roughness=r, specular=.45, clearcoat=cc, clearcoat_gloss=.85)
MAT = dict(w=plast((.80, .765, .70), .42, .15), b=plast((.022, .021, .022), .30, .5), o=plast((1.0, .295, .008), .30, .5))
SUN = (.80, .52)                                        # shadow of a point one unit high: to the right and down, in squares


def sprites():
    L = [((-3.4, -3.6, 4.6), 1.3, 1.6, (15, 14.2, 12.6)), ((3.8, .4, 2.2), .5, 2.2, (3.4, 3.6, 4.0)), ((-1.0, 3.2, 3.6), 1.4, .8, (6, 6, 6))]
    for c in "wbo":
        for k in KINDS:
            if c == "o" and k in ("king", "knight"):
                continue
            cam, W, H, foot, T, top = G.front(k, 16, 300)
            d = dict(env=dict(type="constant", radiance=rgb(.42, .43, .45) if c != "b" else rgb(.20, .205, .215)), p=ply(G.FINE / f"{k}_c.ply", MAT[c], T))
            for i, (o, a, b, e) in enumerate(L):
                d[f"l{i}"] = lamp((o[0], o[1], o[2] + top * .3), (0, 0, top * .5), a, b, e)
            l, a = G.beauty(d, cam, W, H, 128, True), G.matte(G.FINE / f"{k}_c.ply", T, cam, W, H)
            G.save(B / f"sprites/{c}_{k}.png", l / np.maximum(a, 1 / 64)[..., None])
            cv2.imwrite(str(B / f"sprites/{c}_{k}_m.png"), np.round(a * 255).astype(np.uint8))
            np.save(B / f"sprites/{c}_{k}.npy", foot)
            print(c, k, flush=True)


def flat(k, U, half, sun, spread=.055, n=20, yaw=0, mesh=None):
    """the shadow of a piece seen from straight above: the mesh pressed onto the floor along the light, averaged over the disc of the sun"""
    N = int(2 * half * U)
    c = dict(o=(0, 0, 200), t=(0, 0, 0), up=(0, 1, 0), fov=2 * math.degrees(math.atan(half / 200)))
    acc = 0
    for j in range(n):
        r, a = spread * math.sqrt((j + .5) / n), j * 2.39996
        s = np.eye(4)
        s[0, 2], s[1, 2], s[2, 2] = sun[0] + r * math.cos(a), -sun[1] + r * math.sin(a), .001
        T = mi.ScalarTransform4f(s) @ M().rotate([0, 0, 1], yaw)
        acc = acc + G.matte(mesh or G.FINE / f"{k}_c.ply", T, c, N, N) / n
    return acc


def shadows():
    for k in KINDS:
        a = flat(k, 150, 2.0, SUN, yaw=22 if k == "knight" else 0)
        cv2.imwrite(str(B / f"sprites/s_{k}.png"), np.round(a * 255).astype(np.uint8))
        print("shadow", k, a.shape, flush=True)


def hook(W=1080, H=1920, spp=64):
    """a bright room, the sun behind him: he throws the shadow of a queen"""
    sun = (.36, 1.95)
    half, U = 9.0, 170
    N = int(2 * half * U)
    fl = np.zeros((N, N), np.float32)

    def put(a, x, y):
        n = a.shape[0]
        x0, y0 = int((x + half) * U - n / 2), int((half - y) * U - n / 2)
        X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(N, x0 + n), min(N, y0 + n)
        fl[Y0:Y1, X0:X1] = np.maximum(fl[Y0:Y1, X0:X1], a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0])
    P0 = (-.16, .1)
    s = 1.30                                            # she is half as large again as he is
    q = flat("queen", int(U * s), 3.4, sun, .045)
    put(q, *P0)
    others = [("king", -1.60, 1.70, .86, "w"), ("rook", 1.58, 1.85, .96, "b"), ("knight", 3.35, .2, 1.0, "w"), ("pawn", -3.1, .2, 1.0, "b")]
    for k, x, y, z, c in others:
        put(flat(k, int(U * z), 6.6, sun, .05, mesh=G.LITE / f"{k}.ply"), x, y)
    y_, x_ = np.mgrid[:N, :N].astype(np.float32) / N
    base = np.array([.88, .765, .60], np.float32) * (1 - .0 * x_[..., None])
    tex = base * (1 - fl[..., None] * np.array([.64, .585, .50], np.float32))
    mi.Bitmap(tex.astype(np.float32)).write(str(B / "tex/floor.exr"))
    d = dict(env=dict(type="constant", radiance=rgb(.80, .81, .83)),
             floor=dict(type="rectangle", to_world=M().scale([half, half, 1]), bsdf=dict(type="diffuse", reflectance=dict(type="bitmap", filename=str(B / "tex/floor.exr"), raw=True, to_uv=M().translate([0, 1, 0]) @ M().scale([1, -1, 1])))),
             far=dict(type="rectangle", to_world=M().translate([0, 0, -.004]) @ M().scale([60, 60, 1]), bsdf=dict(type="diffuse", reflectance=rgb(.88, .765, .60))),
             he=ply(G.LITE / "pawn.ply", MAT["o"], M().translate([*P0, 0]) @ M().scale(.98)),
             key=lamp((-3.4, 9.5, 9.0), (0, 0, 0), 2.2, 2.2, (11, 10.2, 8.8)), fill=lamp((-5.0, -5.0, 5.0), (0, 1, .8), 1.6, 1.6, (6.0, 5.8, 5.6)))
    for n, (k, x, y, z, c) in enumerate(others):
        d[f"o{n}"] = ply(G.LITE / f"{k}.ply", MAT[c], M().translate([x, y, 0]) @ M().scale(z))
    c = dict(o=(0, -8.2, 6.0), t=(0, .62, .62), fov=33.)
    G.save(B / "plates/hook.png", G.beauty(d, c, W, H, spp, False))


if __name__ == "__main__":
    a = sys.argv[2:]
    dict(sprites=sprites, shadows=shadows, hook=lambda: hook(*(int(v) for v in a[0].split("x")), int(a[1])) if a else hook())[sys.argv[1]]()
