"""The puppeteer: a tall black king whose cross is a wooden marionette control.
Run with the photo set's environment:  build/edits/photo_set/venv/bin/python edits/puppet-king/giant.py
Writes build/edits/puppet-king/art/giant_{bar,body,lit}.png (same camera) + giant.json (pixel positions of the string holes)."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "photo_set"))
import render as R                                      # noqa: E402  (sets up Mitsuba)
import solids as S                                      # noqa: E402
import cv2                                              # noqa: E402
import mitsuba as mi                                    # noqa: E402
from mitsuba import ScalarTransform4f as M              # noqa: E402

ART = HERE.parent.parent / "build/edits/puppet-king/art"
ART.mkdir(parents=True, exist_ok=True)
BAR_Y, BAR_L, POST_T = 2.02, .74, 2.36                  # crossbar height, half length, top of the post
HOLES = [(-.70, BAR_Y), (-.40, BAR_Y), (0.0, BAR_Y), (.40, BAR_Y), (.70, BAR_Y)]


def rbox(x, y, z, a, b, c, r):
    qx, qy, qz = np.abs(x) - a + r, np.abs(y) - b + r, np.abs(z) - c + r
    return np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2) + np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0) - r


def mesh_from(fn, lo, hi, res, sig):
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    ax = [np.arange(a, b, 1 / res) for a, b in zip(lo, hi)]
    g = fn(*np.meshgrid(*ax, indexing="ij")).astype(np.float32)
    g = gaussian_filter(g, sig * res)
    v, f, n, _ = marching_cubes(g, 0.0, spacing=(1 / res,) * 3)
    v += np.array(lo)
    n = -n / np.maximum(1e-9, np.linalg.norm(n, axis=1, keepdims=True))
    e = 2e-3
    k = np.random.default_rng(0).integers(0, len(v), 400)
    d = fn(*(v[k] + n[k] * e * 8).T) - fn(*(v[k] - n[k] * e * 8).T)
    if np.median(d) < 0:
        n = -n
    V, N = v[:, [0, 2, 1]].astype("<f4"), n[:, [0, 2, 1]].astype("<f4")
    fnn = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
    if (fnn * N[f[:, 0]]).sum(1).mean() < 0:
        f = f[:, ::-1]
    return V, N, f


def save(name, V, N, f):
    p = ART / f"{name}.ply"
    with open(p, "wb") as h:
        h.write(("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(V)}\n" + "".join(f"property float {a}\n" for a in ("x", "y", "z", "nx", "ny", "nz")) +
                 f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        h.write(np.hstack([V, N]).tobytes())
        a = np.empty(len(f), dtype=[("n", "u1"), ("i", "<i4", 3)])
        a["n"], a["i"] = 3, f
        h.write(a.tobytes())
    return p


def bar_sdf(x, y, z):
    taper = 1 - .10 * np.clip(np.abs(x) / BAR_L, 0, 1) ** 2
    d1 = rbox(x, (y - BAR_Y) / taper, z / taper, BAR_L, .082, .060, .030) * .9
    for hx, _ in HOLES:                                 # turned grooves where the strings are tied
        if hx:
            d1 = np.maximum(d1, .013 * np.exp(-((x - hx) / .030) ** 2) + d1)
    d2 = rbox(x, y - (1.60 + POST_T) / 2, z, .070, (POST_T - 1.60) / 2, .052, .026)
    d = np.minimum(d1, d2)
    k = .02                                             # small weld between post and bar
    h = np.clip(.5 + .5 * (d2 - d1) / k, 0, 1)
    d = d2 * (1 - h) + d1 * h - k * h * (1 - h)
    hole = np.sqrt(x ** 2 + (y - POST_T + .075) ** 2) - .022
    return np.maximum(d, -hole)


def grain(p, along):
    """dark walnut: growth rings and long fibres, as a grey value per vertex"""
    r = np.random.default_rng(5)
    a, b, c = p[:, along], p[:, 2 if along == 0 else 0], p[:, 1]
    q = np.hypot(b + .30, c + .55) + .016 * np.sin(a * 4.2 + b * 7) + .006 * np.sin(a * 11 + 2)
    v = (q * 15) % 1.0                                  # early wood rises slowly, late wood ends sharply
    v = v ** 2.2
    f = np.zeros(len(p))
    for i in range(40):
        k = r.uniform(60, 520)
        f += np.sin(b * k * r.uniform(-1, 1) + c * k * r.uniform(-1, 1) + a * r.uniform(-2.2, 2.2) + r.uniform(0, 7)) / 40 ** .5
    return np.clip(.105 * (1 - .62 * v) + .020 * f * (1 - .4 * v), .012, .3).astype(np.float32)


def scene(parts, lights, env, cam, W, H):
    eye, tgt, up, fov = cam
    d = dict(type="scene", integrator=dict(type="aov", aovs="nn:sh_normal", hide_emitters=True, img=dict(type="path", max_depth=6)),
             sensor=dict(type="perspective", fov=fov, fov_axis="y", near_clip=.02, far_clip=200., to_world=M().look_at(origin=eye, target=tgt, up=up),
                         film=dict(type="hdrfilm", width=W, height=H, pixel_format="luminance_alpha", rfilter=dict(type="box")), sampler=dict(type="independent", sample_count=16)),
             env=dict(type="constant", radiance=dict(type="rgb", value=env)))
    for i, (pos, tg, a, b, e) in enumerate(lights):
        d[f"l{i}"] = dict(type="rectangle", to_world=M().look_at(origin=pos, target=tg, up=[0, 0, 1]) @ M().scale([a, b, 1]), emitter=dict(type="area", radiance=dict(type="rgb", value=e)))
    d.update(parts)
    return mi.load_dict(d)


def shoot(sc, spp, gain, contrast=.6):
    a = np.array(mi.render(sc, spp=spp)).astype(np.float32)
    al = np.clip(a[..., 1], 0, 1)
    c = R.denoise(np.ascontiguousarray(np.repeat(a[..., :1], 3, -1)), normal=np.ascontiguousarray(a[..., -3:]), albedo=np.ascontiguousarray(np.repeat(al[..., None] * .3, 3, -1)), hdr=True)
    v = R.shade(np.clip(c[..., 0] / np.maximum(al, 1 / 64) * gain, 0, 30), contrast)
    g = np.round(v * 255).astype(np.uint8)
    return np.dstack([g, g, g, np.round(al * 255).astype(np.uint8)])


if __name__ == "__main__":
    q = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    W, H, spp = int(1500 * q), int(2700 * q), int(sys.argv[2]) if len(sys.argv) > 2 else 64
    # meshes
    if not (ART / "bar.ply").exists() or "--mesh" in sys.argv:
        save("bar", *mesh_from(bar_sdf, (-BAR_L - .05, 1.55, -.12), (BAR_L + .05, POST_T + .06, .12), 260, .0025))
        F = S.FE[0].copy()
        F[6] = (99, 0, 0, 0, 0, 0)                      # the tall king without his own cross
        p = S.profiles()[6]
        T = S._poly(np.vstack([p, p[::-1] * [-1, 1]]), np.arange(S.RW) / S.GR, np.arange(S.YH) / S.GR - S.Y0)
        Z = np.zeros((2, 2), np.float32)
        from scipy.ndimage import gaussian_filter
        from skimage.measure import marching_cubes
        res = 300
        xs, ys = np.arange(-.47, .47, 1 / res), np.arange(-.03, 1.80, 1 / res)
        g = gaussian_filter(S.volume(T, Z, Z, F, 6, xs, ys, xs), .0022 * res)
        g = np.maximum(g, -ys[None, :, None])
        v, f, n, _ = marching_cubes(g, 0.0, spacing=(1 / res,) * 3)
        v += np.array([xs[0], ys[0], xs[0]])
        n = n / np.maximum(1e-9, np.linalg.norm(n, axis=1, keepdims=True))
        if (n * (v - [0, .4, 0])).sum(1).mean() < 0:
            n = -n
        V, N = v[:, [0, 2, 1]].astype("<f4"), n[:, [0, 2, 1]].astype("<f4")
        fn = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
        save("kingbody", V, N, f[:, ::-1] if (fn * N[f[:, 0]]).sum(1).mean() < 0 else f)
    # camera: low, looking up at him
    pitch, lens, aim, view = math.radians(-13), 34, 1.18, 2.95
    fov = 2 * math.degrees(math.atan(18 / lens))
    D = view / 2 / math.tan(math.radians(fov / 2))
    fw = np.array([0, math.cos(pitch), -math.sin(pitch)])
    eye = np.array([0, 0, aim]) - fw * D
    up = np.array([0, math.sin(pitch), math.cos(pitch)])
    cam = (eye.tolist(), [0, 0, aim], up.tolist(), fov)
    wood = mi.load_dict(dict(type="ply", filename=str(ART / "bar.ply"), bsdf=dict(type="principled", base_color=dict(type="mesh_attribute", name="vertex_g"), roughness=.38, specular=.45, clearcoat=.35, clearcoat_gloss=.55)))
    t = mi.traverse(wood)
    P, ix = np.array(t["positions"]).reshape(-1, 3), np.array(t["position_index"])
    P = P[ix] if len(ix) else P
    assert len(P) == wood.vertex_count(), (len(P), wood.vertex_count())
    post = (np.abs(P[:, 0]) < .078) & (np.abs(P[:, 2] - BAR_Y) > .075)
    wood.add_attribute("vertex_g", mi.TensorXf(np.where(post, grain(P, 2), grain(P, 0)).astype(np.float32).reshape(-1, 1)))
    body = dict(type="ply", filename=str(ART / "kingbody.ply"), bsdf=R.MAT["black"])
    B = [0, 0, BAR_Y]
    key = [((-1.9, -1.9, BAR_Y + 1.5), B, .40, .40, 62), ((2.2, -.7, BAR_Y + .5), B, .22, .6, 26), ((0, 1.5, BAR_Y + 1.2), B, 1.0, .22, 40), ((.4, -3.0, BAR_Y - 1.2), B, .5, .5, 1.6)]
    rim = [((3.0, 2.4, 1.6), [0, 0, 1.0], .38, 2.6, 34), ((-3.0, 2.4, 1.6), [0, 0, 1.0], .38, 2.6, 34), ((-2.6, -3.2, 3.4), [0, 0, 1.2], .8, .8, 6.5), ((.9, -4.5, .2), [0, 0, 1.2], .5, .9, 1.6)]
    im = shoot(scene(dict(bar=wood), key, .015, cam, W, H), spp, 1.25)
    cv2.imwrite(str(ART / "giant_bar.png"), im)
    im = shoot(scene(dict(body=body), rim, .006, cam, W, H), spp, 1.05)
    cv2.imwrite(str(ART / "giant_body.png"), im)

    def px(x, z, y=-.06):
        v = np.array([x, y, z]) - eye
        f = H / 2 / math.tan(math.radians(fov / 2))
        k = f / (v @ fw)
        return [W / 2 + v[0] * k, H / 2 - (v @ up) * k]
    json.dump(dict(w=W, h=H, holes=[px(x, z) for x, z in HOLES], bar_mid=px(0, BAR_Y), post_top=px(0, POST_T), dome=px(0, 1.62), collar=px(0, 1.1), foot=px(0, 0),
                   bar_half=px(0, BAR_Y - .08)[1] - px(0, BAR_Y)[1]), open(ART / "giant.json", "w"), indent=1)
    print(open(ART / "giant.json").read())
