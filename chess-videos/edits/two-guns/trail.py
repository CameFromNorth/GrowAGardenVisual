"""Blue fire that is born on him (battlements, boots), stays behind in the still air and ties the run together.  One simulation per scene, in the picture plane.
python trail.py [scene ...]  ->  build/edits/two-guns/fire/<scene>.npz"""
import hashlib
import sys

import cv2
import numpy as np

import match as A
import moves as M
import plan as P
from fire import Gas
from squad import times
from stadium import Cam, vn

DIR = P.BUILD / "fire"
W_, H_ = 270, 480
J = A.J
# scene: how strong it burns (a number or a curve over the beats)
BURN = dict(hook=.62, go=1.0, hop=1.0, chase=1.0, duel=.95, cut1=1.0, under=1.0, feet=1.0, tunnel=.9, cut2=1.0, step=.9, cut3=1.0, spin=1.0, cut4=1.1, lob=1.0, cut5=1.1, smoke=.45, past=1.0,
            held=lambda b: .30 + .95 * A.ramp(b, 137.14, 137.32), up=1.1, turn=1.0, slow=.9, inside=.8, land=1.1, above=.55)
STILL = ("land", "held", "hook", "smoke", "turn", "slow")                                   # here the air goes with the camera, the fire rises freely
UP = dict(land=1.5, held=1.5, hook=1.0, smoke=1.0, above=.0)


def camera(b, shot):
    e, t, f, r = A.CAMS[shot](b)
    return Cam(e, t, f, roll=r)


def body(b, shot):
    R, r = A.CASTS[shot]["hero"](b)
    return M.fk(R, r)


def sources(b, shot):
    """places of birth: (point, radius, strength)"""
    q, F = body(b, shot)
    h, f = q[J["Head"]], F[J["Head"]]
    top = 2.0 - M.bones("rook")[J["Head"], 2] - .02
    out = [(h + f @ np.array([.105 * np.cos(a), .105 * np.sin(a), top]), .055, 1.0) for a in np.arange(6) * np.pi / 3] + [(h + f @ np.array([0, 0, top - .01]), .085, .9)]
    for s in () if shot in ("turn", "slow") else ("Left", "Right"):
        a, t = q[J[s + "Foot"]], q[J[s + "ToeBase"]]
        out += [(a + (t - a) * k, .055, .85 if shot not in ("hook", "smoke") else .45) for k in (0, .5, 1.0)]
    return out


def mask(cam, src, v):
    m = np.zeros((H_, W_), np.float32)
    p, d = cam.px([s[0] for s in src])
    for (x, y), z, (_, r, g) in zip(p, d, src):
        if z < .15:
            continue
        rr = r * cam.f / z / 4
        if rr > 90 or not (-90 < x / 4 < W_ + 90 and -90 < y / 4 < H_ + 90):
            continue
        c = np.zeros_like(m)
        cv2.circle(c, (int(x * 4), int(y * 4)), int(max(1.0, rr) * 16), g * v, -1, cv2.LINE_AA, 4)
        m = np.maximum(m, c)
    return np.clip(cv2.GaussianBlur(m, (0, 0), 1.2) * 1.15, 0, 1.1)


def sim(shot):
    f0, bs = times(shot)
    v = BURN[shot]
    v = v if callable(v) else (lambda b, v=v: v)
    slow = A.SLOW.get(shot, 1.0)
    g = Gas(H_, W_, seed=len(shot) * 3 + ord(shot[0]))
    X, Y = np.meshgrid(np.arange(W_, dtype=np.float32), np.arange(H_, dtype=np.float32))
    N = np.clip(.5 + .55 * vn(1500, 1500, (54, 5.5), 90) + .32 * vn(1500, 1500, (26, 2.8), 91), 0, 1)
    out, w, way = [], np.zeros(2), 0.0
    warm = 14
    for k, b in enumerate([bs[0]] * warm + bs):
        b1 = bs[min(len(bs) - 1, max(0, k - warm) + 1)]
        mid = body(b, shot)[0][J["Spine1"]]
        a, z = camera(b, shot).px([mid])[0][0], camera(b1, shot).px([mid])[0][0]
        if b1 > b and shot not in STILL:
            w = np.clip((z - a) / 4, -34, 34)
        dt = 1 / slow
        sub = int(np.clip(np.ceil(np.hypot(*w) / 6), 2, 6))
        g.wind = (float(w[0]) / sub, float(w[1]) / sub)
        sp0 = min(1.0, np.hypot(*w) / 14)
        for j in range(sub):
            e = b + (b1 - b) * j / sub if k >= warm else b
            src = mask(camera(e, shot), sources(e, shot), v(e))
            q = 2 / sub * dt
            g.step(src, force=(0, -.36 * UP.get(shot, 1.0)), curl=.46, c0=.034 + .026 * sp0, c1=.24, dt=q)
        u = np.array([w[0], w[1] - 5.0 * dt])
        sp = float(np.hypot(*u))
        way += sp
        u = u / max(sp, 1e-6)
        p, q_ = X * u[0] + Y * u[1], -X * u[1] + Y * u[0]
        f = cv2.remap(N, ((q_ + 640) % 1490).astype(np.float32), ((p - way) % 1490).astype(np.float32), cv2.INTER_LINEAR)
        if k >= warm:
            out.append((np.clip(g.T * (.36 + .98 * f), 0, 1) * 255).astype(np.uint8))
    DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DIR / f"{shot}.npz", a=np.stack(out), f0=f0, h=sign(shot))
    return shot, len(out)


def sign(shot):
    """changes when the acting or the camera of this scene changes"""
    f0, bs = times(shot)
    a = np.concatenate([np.concatenate([p for p, _, _ in sources(b, shot)] + [np.ravel(x) for x in A.CAMS[shot](b)]) for b in bs[::3]])
    v = BURN[shot]
    return hashlib.md5(np.round(a, 3).astype(np.float32).tobytes() + repr([v(b) for b in bs[::3]] if callable(v) else v).encode()).hexdigest()


def fresh(shot):
    p = DIR / f"{shot}.npz"
    return p.exists() and str(np.load(p)["h"]) == sign(shot)


if __name__ == "__main__":
    import multiprocessing as mp
    import time
    t = time.time()
    todo = [s for s, _, _ in A.SHOTS if s in BURN and (len(sys.argv) < 2 or s in sys.argv[1:]) and not fresh(s)]
    with mp.get_context("spawn").Pool(4) as pool:
        for s, n in pool.imap_unordered(sim, todo):
            print(s, n, "%.0f s" % (time.time() - t), flush=True)
