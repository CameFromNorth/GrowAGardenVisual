"""The hero picture: a white knight with the simulated gauze over his eyes (Mitsuba, photo set environment).
portrait.py hook [scale] [spp]   |   portrait.py fall [scale] [spp] [first last step]"""
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "photo_set"))
os.environ.setdefault("PHOTO_THREADS", "3")
import render as R                                      # noqa: E402  (sets up Mitsuba, mono)
import cv2                                              # noqa: E402
import mitsuba as mi                                    # noqa: E402
from mitsuba import ScalarTransform4f as M              # noqa: E402
from scipy.ndimage import zoom                          # noqa: E402

B = HERE.parent.parent / "build/edits/blindfold"
ART = B / "art"
W, H = 1080, 1920


def ply(path, V, N, T, F):
    with open(path, "wb") as h:
        h.write(("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(V)}\n" + "".join(f"property float {a}\n" for a in ("x", "y", "z", "nx", "ny", "nz", "u", "v")) +
                 f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        h.write(np.hstack([V, N, T]).astype("<f4").tobytes())
        a = np.empty(len(F), dtype=[("n", "u1"), ("i", "<i4", 3)])
        a["n"], a["i"] = 3, F
        h.write(a.tobytes())


def sheet(P, nu, nv, uv, path, up=4):
    """simulated strip -> smooth, finer mesh with texture coordinates (y up -> z up)"""
    g = P.reshape(nu, nv, 3)
    t = uv.reshape(nu, nv, 2)
    gu = np.linspace(0, nu - 1, (nu - 1) * up + 1)
    gv = np.linspace(0, nv - 1, (nv - 1) * up + 1)
    from scipy.interpolate import RectBivariateSpline
    a, b = np.arange(nu), np.arange(nv)
    from scipy.ndimage import gaussian_filter
    g = np.stack([gaussian_filter(g[..., c], .7, mode="nearest") for c in range(3)], -1)
    Q = np.stack([RectBivariateSpline(a, b, g[..., c], kx=min(3, nu - 1), ky=min(3, nv - 1), s=0)(gu, gv) for c in range(3)], -1)
    Tx = np.stack([RectBivariateSpline(a, b, t[..., c], kx=1, ky=1)(gu, gv) for c in range(2)], -1)
    Q = Q[..., [0, 2, 1]]
    n = np.cross(np.gradient(Q, axis=0), np.gradient(Q, axis=1))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    m, k = len(gu), len(gv)
    i = np.arange(m * k).reshape(m, k)
    A, Bb, C, D = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    F = np.vstack([np.c_[A, Bb, C], np.c_[A, C, D]])
    ply(path, Q.reshape(-1, 3), n.reshape(-1, 3), Tx.reshape(-1, 2), F)


THREAD = .0046                                          # thread spacing in squares; the tile holds 64 threads


def gauze(op=.93, base=.93):
    s = 1 / (64 * THREAD)
    tr = M().scale([s, s, 1])
    bm = lambda f: dict(type="bitmap", filename=str(ART / f), raw=True, wrap_mode="repeat", to_uv=tr)
    d = dict(type="diffuse", reflectance=dict(type="rgb", value=base))
    d = dict(type="bumpmap", arbitrary=bm("gauze_h.png"), scale=.0034, bsdf=d)
    return dict(type="mask", opacity=bm("gauze_op.png"), nested=dict(type="twosided", bsdf=d))


def knot_mesh(c, path, seed=2):
    """the tied knot: a small crumpled ball of cloth"""
    r = np.random.default_rng(seed)
    a, b = np.linspace(0, np.pi, 90), np.linspace(0, 2 * np.pi, 180)
    A, Bb = np.meshgrid(a, b, indexing="ij")
    d = np.stack([np.sin(A) * np.cos(Bb), np.sin(A) * np.sin(Bb), np.cos(A)], -1)
    rad = np.ones(A.shape)
    for _ in range(16):
        k = r.normal(size=3)
        k /= np.linalg.norm(k)
        f = r.uniform(4, 11)
        rad += .055 * np.sin((d @ k) * f + r.uniform(0, 6))
    rad += .11 * np.abs(np.sin(d[..., 0] * 6 + d[..., 2] * 5 + 1)) ** .6
    Q = np.asarray(c)[[0, 2, 1]] + d * rad[..., None] * np.array([.036, .034, .050])
    n = np.cross(np.gradient(Q, axis=0), np.gradient(Q, axis=1))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    n *= np.sign((n * d).sum(-1, keepdims=True) + 1e-9)
    m, k = A.shape
    i = np.arange(m * k).reshape(m, k)
    q = [i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]]
    q = [x.ravel() for x in q]
    ply(path, Q.reshape(-1, 3), n.reshape(-1, 3), np.stack([Bb * .036, A * .036], -1).reshape(-1, 2), np.vstack([np.c_[q[0], q[1], q[2]], np.c_[q[0], q[2], q[3]]]))


def camera(aim=(-.035, .895), view=1.24, lens=66, yaw=11, pitch=1, w=W, h=H):
    fov = 2 * math.degrees(math.atan(18 / lens))
    D = view / 2 / math.tan(math.radians(fov / 2))
    a, p = math.radians(yaw), math.radians(pitch)
    fw = np.array([math.sin(a) * math.cos(p), math.cos(a) * math.cos(p), -math.sin(p)])
    t = np.array([aim[0], 0, aim[1]])
    e = t - fw * D
    return dict(type="perspective", fov=fov, fov_axis="y", near_clip=.02, far_clip=100., to_world=M().look_at(origin=e.tolist(), target=t.tolist(), up=[0, 0, 1]),
                film=dict(type="hdrfilm", width=w, height=h, pixel_format="luminance_alpha", rfilter=dict(type="box")), sampler=dict(type="independent", sample_count=16))


def lights(k=1.0):
    A = [0, 0, .85]
    L = [((-2.6, -1.1, 1.9), A, .30, .65, 23 * k), ((2.5, 1.3, 1.5), A, .16, 1.5, 34 * k), ((-1.2, 2.4, 1.6), A, .18, 1.2, 15 * k), ((.9, -3.2, .2), A, .5, .5, .50 * k)]
    return {f"l{i}": dict(type="rectangle", to_world=M().look_at(origin=list(p), target=t, up=[0, 0, 1]) @ M().scale([a, b, 1]), emitter=dict(type="area", radiance=dict(type="rgb", value=e)))
            for i, (p, t, a, b, e) in enumerate(L)}


KNIGHT = dict(type="principled", base_color=dict(type="rgb", value=.36), roughness=.24, specular=.5, clearcoat=.6, clearcoat_gloss=.90)


EYE = (-.176, -.106, .866)                              # where the light sits under the bandage (x, y towards us, z)


def eyelight(p=60):
    return dict(eye=dict(type="sphere", center=list(EYE), radius=.024, emitter=dict(type="area", radiance=dict(type="rgb", value=p))))


def shoot(parts, cam, lt, spp, gain=1.0, contrast=.7, env=.012):
    d = dict(type="scene", integrator=dict(type="aov", aovs="nn:sh_normal", hide_emitters=True, img=dict(type="path", max_depth=14)), sensor=cam,
             env=dict(type="constant", radiance=dict(type="rgb", value=env)), **lt, **parts)
    a = np.array(mi.render(mi.load_dict(d), spp=spp)).astype(np.float32)
    al = np.clip(a[..., 1], 0, 1)
    c = R.denoise(np.ascontiguousarray(np.repeat(a[..., :1], 3, -1)), normal=np.ascontiguousarray(a[..., -3:]), albedo=np.ascontiguousarray(np.repeat(al[..., None] * .6, 3, -1)), hdr=True)
    lum = c[..., 0] * .35 + a[..., 0] * .65 if spp >= 128 else c[..., 0] * .7 + a[..., 0] * .3       # keep the real thread detail
    v = R.shade(np.clip(lum / np.maximum(al, 1 / 64) * gain, 0, 30), contrast)
    return v.astype(np.float32), al


def cloth_parts(z, name="w"):
    out = {}
    sheet(z["P"], int(z["nu"]), int(z["nv"]), z["uv"], B / f"cloth/{name}.ply")
    out["wrap"] = dict(type="ply", filename=str(B / f"cloth/{name}.ply"), bsdf=gauze())
    for k in range(2):
        if f"t{k}_P" in z:
            sheet(z[f"t{k}_P"], int(z[f"t{k}_nu"]), int(z[f"t{k}_nv"]), z[f"t{k}_uv"], B / f"cloth/{name}_t{k}.ply")
            out[f"tail{k}"] = dict(type="ply", filename=str(B / f"cloth/{name}_t{k}.ply"), bsdf=gauze())
    if "knot" in z:
        knot_mesh(z["knot"], B / f"cloth/{name}_k.ply")
        out["knot"] = dict(type="ply", filename=str(B / f"cloth/{name}_k.ply"), bsdf=gauze(1))
    return out


if __name__ == "__main__":
    import time
    mode = sys.argv[1]
    q = float(sys.argv[2]) if len(sys.argv) > 2 else .5
    spp = int(sys.argv[3]) if len(sys.argv) > 3 else 48
    kn = dict(knight=dict(type="ply", filename=str(R.MESH / "knight.ply"), bsdf=KNIGHT))
    t = time.time()
    if mode == "hook":
        z = np.load(B / "cloth/wrap.npz")
        parts = {**kn, **cloth_parts(z)}
        cam = camera(w=int(W * q), h=int(H * q))
        v, al = shoot(parts, cam, lights(), spp)
        e, _ = shoot(parts, cam, eyelight(), spp, env=0, gain=1.0, contrast=0)
        cv2.imwrite(str(ART / "hook.png"), np.dstack([v * 255, e * 255, v * 255, al * 255]).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 2])   # B,R = light, G = the eye
    if mode == "close":                                 # the gauze over his eye, six times closer
        z = np.load(B / "cloth/wrap.npz")
        parts = {**kn, **cloth_parts(z)}
        cam = camera(aim=(EYE[0] + .012, EYE[2]), view=.205, w=int(W * q), h=int(H * q))
        v, al = shoot(parts, cam, lights(), spp)
        e, _ = shoot(parts, cam, eyelight(), spp, env=0, contrast=0)
        cv2.imwrite(str(ART / "close.png"), np.dstack([v * 255, e * 255, v * 255, al * 255]).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if mode == "after":                                 # the end: no bandage over the eyes any more
        z = np.load(B / "cloth/fall.npz")
        os.environ["AFTER"] = "1"
    if mode in ("fall", "after"):
        z = np.load(B / "cloth/fall.npz")
        a, b = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0 if mode == "fall" else int(z["n"]) - 1, int(z["n"]))
        st = int(sys.argv[6]) if len(sys.argv) > 6 else 1
        (ART / "drop").mkdir(exist_ok=True)
        cam = camera(w=int(W * q), h=int(H * q))
        L = z["L"]
        nu, nv = int(z["nu"]), int(z["nv"])
        for f in range(a, b, st):
            out = ART / (f"drop/{f:03d}.png" if mode == "fall" else "after.png")
            if out.exists() and "--force" not in sys.argv:
                continue
            c = dict(knot=z["knot"][f])
            parts = dict(kn)
            for k in range(3):                          # one mesh per turn of the bandage: they have come apart
                m = np.floor(L.reshape(nu, nv)[:, 0]) == k
                g = z["P"][f].reshape(nu, nv, 3)[m]
                if len(g) > 6:
                    sheet(g.reshape(-1, 3), len(g), nv, z["uv"].reshape(nu, nv, 2)[m].reshape(-1, 2), B / f"cloth/f{k}.ply", up=3)
                    parts[f"w{k}"] = dict(type="ply", filename=str(B / f"cloth/f{k}.ply"), bsdf=gauze())
            for k in range(2):
                d = z["dims"][k]
                sheet(z[f"T{k}"][f], int(d[0]), int(d[1]), z[f"uv{k}"], B / f"cloth/ft{k}.ply", up=3)
                parts[f"tail{k}"] = dict(type="ply", filename=str(B / f"cloth/ft{k}.ply"), bsdf=gauze())
            knot_mesh(c["knot"], B / "cloth/fk.ply")
            parts["knot"] = dict(type="ply", filename=str(B / "cloth/fk.ply"), bsdf=gauze(1))
            v, al = shoot(parts, cam, lights(), spp)
            e, _ = shoot(parts, cam, eyelight(), max(16, spp // 2), env=0, contrast=0)
            cv2.imwrite(str(out) + ".tmp.png", np.dstack([v * 255, e * 255, v * 255, al * 255]).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 2])
            os.replace(str(out) + ".tmp.png", out)
            print(f, round(time.time() - t, 1), "s", flush=True)
    print(mode, round(time.time() - t, 1), "s")
