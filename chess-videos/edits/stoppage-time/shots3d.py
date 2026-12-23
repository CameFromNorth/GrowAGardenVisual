"""Photo-real pictures (Mitsuba, environment of edits/photo_set).  build/edits/photo_set/venv/bin/python shots3d.py rook|eye [scale] [spp]
Every light is a picture of its own (linear light, float16), so the film can switch them one by one."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "photo_set"))
os.environ.setdefault("PHOTO_THREADS", "2")
import render as R                                      # noqa: E402  (sets up Mitsuba, mono)
import cv2                                              # noqa: E402
import mitsuba as mi                                    # noqa: E402
from mitsuba import ScalarTransform4f as M              # noqa: E402

ART = HERE.parent.parent / "build/edits/stoppage-time/art"
ART.mkdir(parents=True, exist_ok=True)


def rect(pos, tgt, a, b, e):
    return dict(type="rectangle", to_world=M().look_at(origin=list(pos), target=list(tgt), up=[0, 0, 1]) @ M().scale([a, b, 1]), emitter=dict(type="area", radiance=dict(type="rgb", value=e)))


def camera(eye, tgt, fov, w, h):
    return dict(type="perspective", fov=fov, fov_axis="y", near_clip=.005, far_clip=200., to_world=M().look_at(origin=list(eye), target=list(tgt), up=[0, 0, 1]),
                film=dict(type="hdrfilm", width=w, height=h, pixel_format="luminance_alpha", rfilter=dict(type="box")), sampler=dict(type="independent", sample_count=16))


def shoot(parts, cam, lights, spp, env=0.0, depth=6, aov=None):
    d = dict(type="scene", integrator=dict(type="aov", aovs="nn:sh_normal,pp:position", hide_emitters=True, img=dict(type="path", max_depth=depth)), sensor=cam, **parts,
             **{f"l{i}": x for i, x in enumerate(lights)})
    if env:
        d["env"] = dict(type="constant", radiance=dict(type="rgb", value=env))
    a = np.array(mi.render(mi.load_dict(d), spp=spp)).astype(np.float32)
    al = np.clip(a[..., 1], 0, 1)
    n = np.ascontiguousarray(a[..., 2:5])
    c = R.denoise(np.ascontiguousarray(np.repeat(a[..., :1], 3, -1)), normal=n, albedo=np.ascontiguousarray(np.repeat(al[..., None] * .5, 3, -1)), hdr=True)
    return c[..., 0] / np.maximum(al, 1 / 64), al, n, a[..., 5:8]


def project(eye, tgt, fov, w, h, p):
    eye, tgt = np.array(eye, float), np.array(tgt, float)
    fw = (tgt - eye) / np.linalg.norm(tgt - eye)
    rt = np.cross(fw, [0, 0, 1.])
    rt /= np.linalg.norm(rt)
    up = np.cross(rt, fw)
    v = np.asarray(p, float) - eye
    f = h / 2 / math.tan(math.radians(fov / 2))
    return [w / 2 + v @ rt / (v @ fw) * f, h / 2 - v @ up / (v @ fw) * f]


# ------------------------------------------------------------------ the scorer: a white rook, porcelain
PORCELAIN = dict(type="principled", base_color=dict(type="rgb", value=.80), roughness=.30, specular=.5, clearcoat=.9, clearcoat_gloss=.93)


def passes(name, tr, L, eye, tgt, fov, w, h, spp, head, **more):
    """one picture per light, plus "sky": the even light of a whole stadium"""
    parts = dict(r=dict(type="ply", filename=str(R.MESH / "rook.ply"), to_world=tr, bsdf=PORCELAIN))
    out = {}
    for k, l in dict(L, sky=[]).items():
        v, al, n, _ = shoot(parts, camera(eye, tgt, fov, w, h), l, spp, env=1.0 if k == "sky" else 0.0)
        out[k] = v.astype(np.float16)
        print(name, k, round(float(np.percentile(v[al > .5], 98)), 2), flush=True)
    np.savez(ART / f"{name}.npz", alpha=al.astype(np.float16), foot_px=project(eye, tgt, fov, w, h, (0, 0, 0)), head_px=project(eye, tgt, fov, w, h, head), ppu=h / 2 / math.tan(math.radians(fov / 2)), **out, **more)


def rook(q, spp):
    """against the floodlights"""
    w, h = int(1000 * q), int(1500 * q)
    A = [0, 0, .62]
    L = dict(left=[rect((-1.75, 1.05, .85), A, .16, 1.35, 30)], right=[rect((1.75, 1.05, .85), A, .16, 1.35, 30)], top=[rect((0, 1.7, 2.35), A, .9, .22, 26)], front=[rect((-1.7, -2.6, 2.1), A, .55, .55, 6)])
    passes("rook", M().rotate([0, 0, 1], 12), L, (.0, -3.0, .16), (0, 0, .60), 26, w, h, spp, (0, 0, 1.12))


RUN = dict(eye=(-.80, -2.45, .36), tgt=(.02, .10, .60), fov=32)                # from the rook's foot; the camera of the shot stands at the same place
LEANS = [-5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15, 17]


def run(q, spp):
    """the rook before and in the shot, seen from behind his shoulder: he leans back, then into it; the light in front of him burns on his edges"""
    w, h = int(1100 * q), int(1500 * q)
    A = [0, .1, .6]
    L = dict(left=[rect((-1.5, 1.5, .9), A, .16, 1.4, 30)], right=[rect((1.9, .9, .9), A, .16, 1.4, 30)], up=[rect((.3, 1.9, 2.4), A, .9, .22, 26)],
             front=[rect((1.9, -2.6, 2.1), A, .5, .5, 6)], ball=[dict(type="sphere", center=[.10, 1.05, .16], radius=.10, emitter=dict(type="area", radiance=dict(type="rgb", value=110.0)))])
    for i, a in enumerate(LEANS):
        r = math.radians(a)
        passes(f"run{i:02d}", M().rotate([1, 0, 0], -a) @ M().rotate([0, 0, 1], 12), L, RUN["eye"], RUN["tgt"], RUN["fov"], w, h, spp, (0, 1.12 * math.sin(r), 1.12 * math.cos(r)), lean=a)


# ------------------------------------------------------------------ the knight's eye, very close
EX, EY, TH = -.152, .862, .50                           # place in the side view, tilt of the lids
RB = .060                                               # radius of the eyeball


def head(res=2600, x0=-.335, x1=-.005, y0=.700, y1=1.035):
    """side of the knight's head as a height field z(x, y), carved anew around the eye"""
    import solids as S
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    X, Y = np.meshgrid(np.arange(x0, x1, 1 / res), np.arange(y0, y1, 1 / res))
    big = S._poly(S.knight_outline(), np.arange(x0 - .05, x1 + .05, 1 / 500), np.arange(y0 - .05, y1 + .05, 1 / 500))
    s = cv2.remap(cv2.GaussianBlur(big, (0, 0), 1.2), ((X - x0 + .05) * 500).astype(np.float32), ((Y - y0 + .05) * 500).astype(np.float32), cv2.INTER_CUBIC)
    hw = .155 - .060 * np.clip((Y - .45) / .55, 0, 1) - .030 * np.clip((-.14 - X) / .2, 0, 1)
    e = np.clip(-s / .085, 0, 1)
    h = gaussian_filter(hw * np.sqrt(np.clip(1 - (1 - e) ** 2, 0, 1)), 11, mode="nearest")
    ca, sa = math.cos(TH), math.sin(TH)
    u, v = (X - EX) * ca + (Y - EY) * sa, -(X - EX) * sa + (Y - EY) * ca
    v = v + 1.6 * u * u                                 # the opening hangs a little at both ends
    a = .0500
    t = np.clip(1 - (u / a) ** 2, 0, 1)
    up, lo = .0190 * t ** .60, .0205 * t ** .85          # the upper lid is flatter: a hard look
    inside = (v < up) & (v > -lo) & (np.abs(u) < a)
    q = (distance_transform_edt(~inside) - distance_transform_edt(inside)) / res
    q = gaussian_filter(q, 1.5)
    top = 1 / (1 + np.exp(-v / .006))
    g = np.zeros_like(h)
    g += .0068 * np.exp(-((q - .0060) / .0052) ** 2) * (1 + .5 * top)                       # lids stand out
    g -= .0060 * np.exp(-((q - .0205 - .004 * top) / .0050) ** 2) * (.45 + .75 * top)        # crease behind them
    g += .0120 * np.exp(-(((v - .062 + 2.2 * u * u) / .017) ** 2 + ((u + .008) / .075) ** 2))       # brow
    g -= .0050 * np.exp(-(((v + .055) / .016) ** 2 + ((u - .004) / .050) ** 2))              # hollow under the eye
    g += .0085 * np.exp(-(((v + .095 - .25 * u) / .024) ** 2 + ((u - .02) / .11) ** 2))      # cheekbone
    r = np.random.default_rng(4)
    for i in range(7):                                  # a few folds that run from the corners
        an = r.uniform(-.5, .5) + (0 if i % 2 else math.pi)
        c = np.array([a * 1.05 * (1 if i % 2 == 0 else -1), .004 * r.normal()])
        dx, dy = u - c[0], v - c[1]
        al, ac = dx * math.cos(an if i % 2 else an + math.pi) + dy * math.sin(an if i % 2 else an + math.pi), -dx * math.sin(an) + dy * math.cos(an)
        al = np.abs(dx)
        g -= .0014 * np.exp(-((ac + 5 * al * al * r.normal(0, .3)) / .0016) ** 2) * np.exp(-((al - .012) / .016) ** 2)
    # the eyeball sits along the local normal, the lids are wrapped around it
    j, i = np.unravel_index(np.argmin((X - EX) ** 2 + (Y - EY) ** 2), X.shape)
    k = 60
    hx, hy = (h[j, i + k] - h[j, i - k]) / (X[j, i + k] - X[j, i - k]), (h[j + k, i] - h[j - k, i]) / (Y[j + k, i] - Y[j - k, i])
    nn = np.array([-hx, -hy, 1.0]) / math.sqrt(hx * hx + hy * hy + 1)
    c = np.array([X[j, i], Y[j, i], h[j, i]]) - nn * (RB - .0075)
    d2 = RB ** 2 - (X - c[0]) ** 2 - (Y - c[1]) ** 2
    zb = np.where(d2 > 0, c[2] + np.sqrt(np.maximum(d2, 0)), -1)
    lid = zb + .0066 * np.clip(1 - ((q - .0066) / .0105) ** 2, -3, 1) - .0010
    z = h + g
    w = .0022
    z = np.where((zb > 0) & (q > -.002) & (q < .030), w * np.logaddexp(z / w, lid / w), z)
    z = np.where((zb > 0) & (q > 0), w * np.logaddexp(z / w, (zb + .0022 * np.clip(q / .004, 0, 1)) / w), z)      # nowhere may the ball show through
    cav = np.clip(-q / .0013, 0, 1)
    z = gaussian_filter(z, .8)
    z = z - .050 * cav * cav * (3 - 2 * cav)
    fine = gaussian_filter(r.normal(size=z.shape), 1.0) * 5e-5 + gaussian_filter(r.normal(size=z.shape), 6) * 4e-4      # the lacquer is not perfect
    z = z + fine * (1 - cav)
    z = np.where(s > -.0006, np.nan, z)
    return X, Y, z, c, nn


def field_ply(path, X, Y, z):
    h, w = z.shape
    ok = np.isfinite(z)
    zz = np.where(ok, z, 0)
    gy, gx = np.gradient(zz, X[0, 1] - X[0, 0])
    n = np.stack([-gx, -np.ones_like(zz), -gy], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    V = np.stack([X, -zz, Y], -1).reshape(-1, 3).astype("<f4")
    i = np.arange(h * w).reshape(h, w)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    F = np.vstack([np.c_[a, d, c], np.c_[a, c, b]])
    F = F[ok.ravel()[F].all(1)]
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(V)}\n" + "".join(f"property float {k}\n" for k in ("x", "y", "z", "nx", "ny", "nz")) +
                 f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        f.write(np.hstack([V, n.reshape(-1, 3).astype("<f4")]).tobytes())
        t = np.empty(len(F), dtype=[("n", "u1"), ("i", "<i4", 3)])
        t["n"], t["i"] = 3, F
        f.write(t.tobytes())


def eye(q, spp):
    X, Y, z, cc, nn = head()
    field_ply(ART / "head.ply", X, Y, z)
    Rb = RB
    c = [cc[0], -cc[2], cc[1]]
    z0 = cc[2] + nn[2] * Rb
    w, h = int(1080 * q), int(1920 * q)
    ya = math.radians(9)
    D, fov = 1.5, 2 * math.degrees(math.atan(.245 / 2 / 1.5))
    tgt = (EX + .004, -z0, EY - .004)
    e = (tgt[0] - D * math.sin(ya), tgt[1] - D * math.cos(ya), tgt[2] + .02)
    skin = dict(type="principled", base_color=dict(type="rgb", value=.50), roughness=.34, specular=.5, clearcoat=.35, clearcoat_gloss=.8)
    ball = dict(type="principled", base_color=dict(type="rgb", value=.0), roughness=.05, specular=.55, clearcoat=1.0, clearcoat_gloss=1.0)
    hd = dict(type="ply", filename=str(ART / "head.ply"), bsdf=dict(type="twosided", bsdf=skin))
    parts = dict(head=hd, ball=dict(type="sphere", center=c, radius=Rb, bsdf=ball))
    A = [EX, -z0, EY]
    # two floodlight banks: grids of small lamps, they show as a pattern on the wet eyeball
    bank = lambda cx, cy, cz, nx, nz, s, p: [rect((cx + (i - (nx - 1) / 2) * s, cy, cz + (k - (nz - 1) / 2) * s), A, s * .30, s * .30, p) for i in range(nx) for k in range(nz)]
    L = dict(side=[rect((-1.5, -.55, 1.55), A, .16, .5, 26)], rim=[rect((1.2, -.10, 1.25), A, .10, .7, 42)], top=[rect((-.1, -.35, 2.1), A, .40, .10, 24)], fill=[rect((.5, -2.2, .5), A, .5, .5, 1.6)],
             bank=bank(-.55, -1.05, 1.62, 6, 4, .062, 60) + bank(.62, -1.15, 1.50, 5, 3, .055, 45))
    cam = camera(e, tgt, fov, w, h)
    out = {}
    for k, l in L.items():
        v, al, n, p = shoot(parts, cam, l, spp, depth=5)
        out[k] = v.astype(np.float16)
        print("eye", k, round(float(np.percentile(v[al > .5], 95)), 2), flush=True)
    onball = (np.abs(np.linalg.norm(p - np.array(c), axis=-1) - Rb) < 6e-4) & (al > .5)
    m = cv2.GaussianBlur(onball.astype(np.float32), (0, 0), .8)
    # the iris: a circle on the eyeball that looks at us and a little towards the goal (his left)
    look = np.array([-.17, -1.0, .075])
    look /= np.linalg.norm(look)
    ax1 = np.cross(look, [0, 0, 1.])
    ax1 /= np.linalg.norm(ax1)
    ax2 = np.cross(ax1, look)
    ri = .0230
    P = lambda a, r: (np.array(c) + look * math.sqrt(Rb * Rb - r * r) + (ax1 * math.cos(a) + ax2 * math.sin(a)) * r)
    ring = [project(e, tgt, fov, w, h, P(a, ri)) for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)]
    np.savez(ART / "eye.npz", alpha=al.astype(np.float16), ball=m.astype(np.float16), ring=np.array(ring), centre=project(e, tgt, fov, w, h, np.array(c) + look * Rb), **out)


if __name__ == "__main__":
    import time
    t = time.time()
    q = float(sys.argv[2]) if len(sys.argv) > 2 else .5
    spp = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    dict(rook=rook, eye=eye, run=run)[sys.argv[1]](q, spp)
    print(sys.argv[1], round(time.time() - t, 1), "s")
