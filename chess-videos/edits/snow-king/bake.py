"""Patterns once and for all: the unrolled stairs as two pictures. bake.py"""
import sys

import bpy
import cv2
import numpy as np

import plan as P
import world as W

T = P.BUILD / "tex"


def stairs(k=232):
    """a flat sheet that carries the place of every point of the stairs, seen straight from above"""
    w, h = int(W.TW * k), int(W.TH * k)
    n = 1600
    v = np.linspace(0, W.TH, n)
    r = np.floor(v / (1 + W.R) + 1e-9)
    e = v - r * (1 + W.R)                               # first the riser of rank r, then its tread
    y, z = r + np.maximum(0, e - W.R), (r - 1) * W.R + np.minimum(e, W.R)
    X, V = np.meshgrid((-.5, W.TW - .5), v, indexing="ij")
    pos = np.stack([X, np.broadcast_to(y, X.shape), np.broadcast_to(z, X.shape)], -1).reshape(-1, 3)
    up = np.broadcast_to((e > W.R) * 1.0, X.shape).ravel()
    pic = {}
    for name in ("light", "dark", "kerb", "height"):
        s = W.reset(w, h, 12)
        s.cycles.use_denoising, s.cycles.max_bounces = False, 0
        N = W.Nodes("m")
        a, b, al = W.STONES["light" if name == "height" else name]
        c, hh = W.stone(N, N.n("ShaderNodeAttribute", "Vector", sets=dict(attribute_name="p0")), N.n("ShaderNodeAttribute", "Fac", sets=dict(attribute_name="n0")), a, b, al)
        N.out(N.n("ShaderNodeEmission", Color=hh if name == "height" else c))
        me = W.mesh("sheet", np.stack([X, V, X * 0], -1).reshape(-1, 3), W.grid_faces(2, n), (N.mat,), False)
        me.attributes.new("p0", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", pos.astype(np.float32).ravel())
        me.attributes.new("n0", "FLOAT", "POINT").data.foreach_set("value", up.astype(np.float32))
        W.obj("sheet", me)
        c = W.camera()
        c.data.type, c.data.ortho_scale = "ORTHO", W.TH
        W.point_at(c, (W.TW / 2 - .5, W.TH / 2, 5), (W.TW / 2 - .5, W.TH / 2, 0))
        c.rotation_mode, c.rotation_euler = "XYZ", (0, 0, 0)
        W.shoot(T / "tmp")
        import OpenEXR
        pic[name] = next(np.stack([q.channels[q.name() + "." + x].pixels for x in "RGB"], -1) for q in OpenEXR.File(str(T / "tmp.exr"), separate_channels=True).parts if q.name().endswith("Combined")).astype(np.float32)
        print("BAKE", name, pic[name].shape, pic[name].mean(), flush=True)
    (T / "tmp.exr").unlink()
    x = (np.arange(w) + .5) / k - .5
    ra = np.floor((h - np.arange(h) - .5) / k / (1 + W.R))
    f = np.floor(x)
    lt = ((f[None] + ra[:, None]) % 2 == 1)[..., None]
    a = np.where(lt, pic["light"], pic["dark"])
    a = np.where(((x < 0) | (x > 8))[None, :, None], pic["kerb"], a)
    a = np.where(a <= .0031308, a * 12.92, 1.055 * np.maximum(a, 1e-6) ** (1 / 2.4) - .055)
    cv2.imwrite(str(T / "stairs.png"), np.clip(a[..., ::-1] * 255 + .5, 0, 255).astype(np.uint8))
    cv2.imwrite(str(T / "height.png"), np.clip(pic["height"][..., 0] * 65535 / 1.1, 0, 65535).astype(np.uint16))


if __name__ == "__main__":
    T.mkdir(parents=True, exist_ok=True)
    for j in sys.argv[1:] or ("stairs",):
        globals()[j]()
