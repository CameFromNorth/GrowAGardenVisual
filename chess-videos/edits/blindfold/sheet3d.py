"""The hospital sheet: white linen with soft folds in low window light (photo set environment) -> art/sheet.png"""
import math

import numpy as np

import portrait as P
from portrait import ART, B, M, cv2, mi

W, H = 1500, 2400


def folds(h=900, w=563):
    import weave as Wv
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    X, Y = X / w * 1.0, Y / h * 1.6
    g = np.zeros((h, w), np.float32)
    r = np.random.default_rng(8)
    for i in range(17):                                 # long folds that fade out along their way
        a = r.uniform(-.65, .65) + (math.pi / 2 if r.random() < .35 else 0) + .5
        c, s = math.cos(a), math.sin(a)
        u, v = (X - r.uniform(0, 1)) * c + (Y - r.uniform(0, 1.6)) * s, -(X - r.uniform(0, 1)) * s + (Y - r.uniform(0, 1.6)) * c
        u = u + .05 * Wv.vn(h, w, 210, 50 + i) + .012 * Wv.vn(h, w, 60, 90 + i)
        wd = r.uniform(.020, .060)
        amp = r.uniform(.35, 1.0) * wd * .42
        g += amp * np.exp(-(u / wd) ** 2) * np.exp(-(v / r.uniform(.3, .8)) ** 2) - .5 * amp * np.exp(-((u - 1.5 * wd) / wd) ** 2) * np.exp(-(v / .5) ** 2)
    g += .010 * Wv.vn(h, w, 260, 5) + .0032 * Wv.vn(h, w, 75, 6) + .0009 * Wv.vn(h, w, 22, 7)
    return cv2.GaussianBlur(g, (0, 0), 1.6)


if __name__ == "__main__":
    g = folds()
    h, w = g.shape
    y, x = np.mgrid[0:h, 0:w]
    V = np.c_[(x / (w - 1)).ravel() - .5, .8 - (y / (h - 1) * 1.6).ravel(), g.ravel()]
    gx, gy = np.gradient(g, axis=1) * (w - 1), -np.gradient(g, axis=0) * (h - 1) / 1.6
    N = np.stack([-gx, -gy, np.ones_like(g)], -1).reshape(-1, 3)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    i = np.arange(h * w).reshape(h, w)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    P.ply(B / "cloth/sheet.ply", V, N, np.c_[V[:, 0] + .5, V[:, 1] + .8], np.vstack([np.c_[a, b, c], np.c_[a, c, d]]))
    s = 5.2
    tr = M().scale([s, s, 1])
    bs = dict(type="bumpmap", arbitrary=dict(type="bitmap", filename=str(ART / "gauze_h.png"), raw=True, wrap_mode="repeat", to_uv=tr), scale=.00055, bsdf=dict(type="diffuse", reflectance=dict(type="rgb", value=.86)))
    cam = dict(type="orthographic", near_clip=.1, far_clip=20., to_world=M().look_at(origin=[0, 0, 5], target=[0, 0, 0], up=[0, 1, 0]) @ M().scale([.495, .495, 1]),
               film=dict(type="hdrfilm", width=W, height=H, pixel_format="luminance_alpha", rfilter=dict(type="box")), sampler=dict(type="independent", sample_count=16))
    L = dict(l0=dict(type="rectangle", to_world=M().look_at(origin=[-3.2, 2.6, 1.7], target=[0, 0, 0], up=[0, 0, 1]) @ M().scale([.8, 1.0, 1]), emitter=dict(type="area", radiance=dict(type="rgb", value=17))))
    v, al = P.shoot(dict(sheet=dict(type="ply", filename=str(B / "cloth/sheet.ply"), bsdf=dict(type="twosided", bsdf=bs))), cam, L, 64, env=.30, gain=1.0, contrast=.4)
    cv2.imwrite(str(ART / "sheet.png"), (v * 255).astype(np.uint8))
    print("sheet", v.mean(), v.min(), v.max())
