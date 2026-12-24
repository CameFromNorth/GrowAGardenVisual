"""Short inserts from two-guns for other films: no clock, no row, no board, no words.  Everything lands in build/edits/two-guns/clips.
python clips.py guns                    two see-through guns that build up out of board squares, PNG with alpha
python clips.py sheet <clip> [n]        one contact sheet
python clips.py render <clip>           1080 x 1920, 30 fps, crf 8"""
import math
import sys

import cv2
import numpy as np

import match as A
import play
import plan as PL

V, OUT = A.V, PL.BUILD / "clips"


# ------------------------------------------------------------------ the guns
def guns():
    import toon
    from stadium import Cam
    G = play.Play.__new__(play.Play)
    G.arm("w")
    blue = G.arms["b"] = type(G.arms["w"])("w")         # the same gun, its colours changed over: blue with porcelain
    p = toon.static(blue).pal
    a, m = p[toon.ACCENT].copy(), p[toon.METAL].copy()
    p[toon.METAL] = p[toon.FRAME] = p[toon.GRIP] = a
    p[toon.ACCENT] = m
    cam = Cam(V(0, -12, 0) / A.S, V(0, 0, 0), 10, f=12000)
    R3 = np.stack([cam.f * cam.rt + cam.cx * cam.fw, -cam.f * cam.up + cam.cy * cam.fw, cam.fw])
    G.matrix = lambda b, shot: np.c_[R3, -R3 @ (cam.eye * A.S)]
    s = math.sqrt(.5)
    for name, which, y, z, box in (("gun1", "w", V(0, 0, 1), V(1, 0, 0), (100, 340, 980, 1660)), ("gun2", "b", V(s, 0, s), V(-s, 0, s), (0, 400, 1080, 1760))):
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        M_ = np.c_[np.stack([np.cross(y, z), y, z], 1), -y * .5]
        x0, y0, x1, y1 = box
        for i in range(13):
            pr = 1.0 if i == 12 else .06 + .92 * (i / 11) ** .92
            rgb, cov, gl = G.ghost(cam, (which, M_, pr, 0.0, A.ramp(i, 6, 12), 0.0, False), 0, "", 1080, 1920)
            if which == "b":
                rgb, cov = rgb * .74, cov * .74
            g = np.clip(gl, 0, 255)
            ag = np.clip(g.max(-1) / 255, 0, 1)
            al = 1 - (1 - cov) * (1 - ag)
            c = (rgb + g * (1 - cov[..., None])) / np.maximum(al, 1e-3)[..., None]
            o = np.dstack([np.clip(c, 0, 255), al * 255])[y0:y1, x0:x1]
            cv2.imwrite(str(d / f"{i:02d}.png"), np.round(o).astype(np.uint8)[..., [2, 1, 0, 3]])
        q, _ = cam.px(np.array([M_[:, 3], M_[:, 3] + y]) / A.S)
        print(name, "13 pictures", (x1 - x0, y1 - y0), "grip end", (q[0] - [x0, y0]).round().astype(int).tolist(), "muzzle", (q[1] - [x0, y0]).round().astype(int).tolist())


# ------------------------------------------------------------------ the clips.  first picture of the clip = 0; EXTRA pictures more at both ends
EXTRA, SPF = 4, 1 / PL.FPS / PL.BEAT
G, M, posed, along, run, ramp, blend, full, key = A.G, A.M, A.posed, A.along, A.run, A.ramp, A.blend, A.full, A.key
STRIP = (760, 1160)                                     # where the action lies in the eyes, knight, bishop and lob
WORK = OUT / "_work"


def alone(name, a, z, cast=None, cam=None, light=None, **look):
    """only this scene, perhaps with another camera and longer"""
    A.SHOTS[:] = [(name, a, z)]
    if cast:
        A.CASTS[name] = cast
    if cam:
        A.CAMS[name] = cam
    if light:
        A.LIGHT[name] = light
    play.LOOK[name] = {**play.LOOK.get(name, {}), **look}


def eyes():
    """shut and dark; then they blaze up"""
    f = lambda b: posed(x=9.6, y=5.0, yaw=0, pitch=4, sp=6, hp=-4, la=12, ra=12, La=20, Ra=20, Le=20, Re=20, fist=90)
    q, F = M.fk(*f(104))
    e = q[A.J["Head"]] + F[A.J["Head"]] @ V(0, .13, .146)
    alone("eyes", 103.3, 106.6, dict(hero=f), lambda b: (e + V(.03, .98 - .12 * ramp(b, 103.7, 105.6), .02), e, 33, -2.5 + 2.5 * ramp(b, 103.7, 105.5)), ink=0, rush=0, bk=14)
    A.eyes = lambda n, b, shot: (.10 + 1.12 * ramp(b, 103.96, 104.05), 0, 0)
    return 104.0 - 8 * SPF, 30


def knight():
    """he slides through under the knight, who flies stretched out like a horse over a fence"""
    A.WAY["under"] = [(119.0, (9.6, 3.6)), (119.62, (9.6, 7.0)), (120.0, (9.6, 9.0)), (120.5, (9.6, 11.1)), (121.0, (9.6, 13.0)), (122.3, (9.6, 18.4))]
    A.WAY["e7"] = [(119.0, (9.45, 14.6)), (119.55, (9.5, 11.9)), (120.0, (9.55, 9.1)), (120.45, (9.58, 6.7)), (120.8, (9.6, 5.6)), (122.3, (9.6, 5.2))]

    def e7(b):
        p, yaw, d = along(b, "e7")
        u = min(1, max(0, (b - 119.42) / 1.02))
        a = full(yaw=180, pitch=64, sp=-4, hp=-58, lf=-22, la=6, lk=26, lp=46, rf=30, ra=8, rk=84, rp=40, Lf=128, La=10, Le=66, Rf=104, Ra=10, Re=96, fist=60)
        z = full(yaw=180, pitch=78, sp=-10, hp=-52, lf=-30, la=8, lk=40, lp=46, rf=-12, ra=8, rk=60, rp=44, Lf=150, La=14, Le=30, Rf=134, Ra=14, Re=40, fist=30)
        air = posed(**{**blend(a, z, A.sm(u)), "kind": "knight", "x": p[0], "y": p[1], "z": .98 + 2.3 * u * (1 - u)})
        q = M.mix(run("knight", d, p, yaw, pitch=22, arms=1.5), air, ramp(b, 119.36, 119.50))
        down = A.low(posed(**{**full(yaw=196, pitch=84, roll=26, sp=6, hp=-20, lf=10, la=16, lk=70, rf=30, ra=14, rk=50, Lf=150, La=40, Le=40, Rf=120, Ra=50, Re=50, fist=20), "kind": "knight", "x": p[0], "y": p[1], "z": .3}), "knight", 9)
        return M.mix(q, down, ramp(b, 120.42, 120.62))
    alone("under", 119.4, 122.3, dict(hero=A.hero_under, e7=e7),
          lambda b: (V(9.6 + 5.55, float(key(b, "kcy", [(119.4, 8.5), (120.0, 9.1), (120.6, 10.5), (122.2, 16.0)])), .95), V(9.6, float(key(b, "kcy", [])) + .15, 1.02), 80, 1.5 * math.sin(b * 3)), rush=.75, bk=6)
    return 120.0 - 5 * SPF, 42


def bishop():
    """the tackle seen square on: he flies through the whole strip, the rook turns round him"""
    A.WAY["b7"] = [(129.2, (5.2, 4.9)), (129.6, (7.4, 7.0)), (129.80, (8.5, 8.05)), (130.0, (9.6, 9.05)), (130.3, (11.0, 10.35)), (130.8, (12.3, 11.55)), (131.6, (12.7, 11.9))]
    A.WAY["spinout"] = [(130.2, (10.05, 7.55)), (130.40, (10.05, 8.6)), (130.75, (9.75, 10.3)), (131.6, (8.0, 13.6))]
    fly = {**A.FLY, "roll": 18, "pitch": 74, "rf": 24, "ra": 20, "rk": 30, "lf": -14}

    def b7(b):
        p, yaw, d = along(b, "b7")
        z = .92 - .62 * A.sm((b - 129.95) / .40)
        q = M.mix(run("bishop", d, p, yaw, pitch=28), posed(**{**fly, "kind": "bishop", "x": p[0], "y": p[1], "yaw": yaw, "z": z}), ramp(b, 129.44, 129.58))
        return A.low(q, "bishop", .30)
    c, n = V(9.45, 8.35, 0), V(-.707, .707, 0)
    slide = lambda b: V(-.707, -.707, 0) * float(key(b, "bcs", [(129.4, .55), (130.0, .05), (130.6, -.1), (131.4, -.2)])) + V(-.45, 1.1, 0) * ramp(b, 130.35, 131.4)
    alone("spin", 129.4, 131.6, dict(hero=A.hero_spin, b7=b7), lambda b: (c + n * 5.35 + slide(b) + V(0, 0, .80), c + slide(b) + V(0, 0, .98), 80, 0), rush=.6, bk=6)
    return 130.0 - 6 * SPF, 30


def lob():
    """the ball goes a hand's breadth over his head; the rook is already past him"""
    A.WAY["lob"] = [(132.3, (9.65, 5.6)), (132.72, (9.72, 7.5)), (133.0, (10.28, 8.8)), (133.25, (10.42, 10.1)), (133.5, (10.05, 11.4)), (134.5, (9.7, 16.0))]
    A.WAY["a7"] = [(132.3, (9.62, 10.3)), (132.65, (9.62, 9.45)), (133.0, (9.62, 9.2)), (133.7, (9.62, 9.0)), (134.5, (9.62, 8.95))]

    def light(b):
        y = float(key(b, "lby", [(132.4, 6.9), (132.62, 7.75), (133.0, 9.15), (133.42, 11.15), (134.4, 15.6)]))
        z = float(key(b, "lbz", [(132.4, .35), (132.62, .75), (132.82, 1.95), (133.0, 2.32), (133.2, 2.08), (133.42, 1.42), (133.62, 1.72), (133.85, 1.62), (134.1, 1.30), (134.4, 1.02)]))
        return V(9.75, y, z), .215
    alone("lob", 132.35, 134.6, dict(hero=A.hero_lob, a7=A.a7), lambda b: (V(9.7 + 5.15, float(key(b, "lcy", [(132.4, 8.0), (133.0, 9.0), (133.5, 10.7), (134.5, 14.9)])), 1.55), V(9.7, float(key(b, "lcy", [])) + .1, 1.72), 80, 0), light, rush=.5, bk=6)
    play.Play.TAIL["lob"] = .34
    return 133.0 - 6 * SPF, 30


CLIPS = dict(eyes=eyes, knight=knight, bishop=bishop, lob=lob)


def setup(name):
    import squad
    import trail
    PL.BUILD, squad.DIR, trail.DIR = WORK / name, WORK / name / "squad", WORK / name / "fire"
    PL.COUNT = []
    b0, n = CLIPS[name]()
    return A.frame(b0) - EXTRA, n + 2 * EXTRA


def prepare(name):
    """cloth and fire for this clip"""
    import squad
    import trail
    f0, n = setup(name)
    for s, a, z in A.SHOTS:
        for m in A.CASTS[s]:
            squad.baked(m, s)
        if s in trail.BURN:
            trail.sim(s)
    return f0, n


class Stage:
    """only what the pictures of play.py need of the film's stage"""

    def __init__(s):
        import low
        import stadium as S
        from fast import Layer
        p = S.pitch()
        s.grass = Layer(np.dstack([p, np.full(p.shape[:2], 255, np.uint8)]), True, 5)
        s.seats, s.ring, s.lamps = S.seats(), S.ring_board(), S.lamps()
        s.low = low.Low(s)


P_ = None


def init(name):
    global P_
    cv2.setNumThreads(1)
    setup(name)
    P_ = play.Play(Stage())


def one(a):
    i, w, h = a
    x = P_.picture(i, w, h)
    r = np.random.default_rng(i)                        # half a step of noise, so that dark gradients do not band
    return np.clip(x + r.uniform(-.5, .5, x.shape[:2])[..., None] + .5, 0, 255).astype(np.uint8)


def sheet(name, n=10):
    f0, m = prepare(name)
    init(name)
    pick = np.linspace(EXTRA, m - EXTRA - 1, n).round().astype(int)
    ims = []
    for j in pick:
        x = one((f0 + int(j), 540, 960))
        x = x[STRIP[0] // 2:STRIP[1] // 2] if name in ("eyes", "knight", "bishop", "lob") else cv2.resize(x, (270, 480), interpolation=cv2.INTER_AREA)
        x = x.copy()
        cv2.putText(x, str(int(j) - EXTRA), (4, x.shape[0] - 6), 0, .5, (255, 255, 0), 1, cv2.LINE_AA)
        ims.append(x)
    c = 3 if ims[0].shape[1] > 300 else 8
    while len(ims) % c:
        ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(str(WORK / f"sheet_{name}.png"), np.vstack([np.hstack(ims[k:k + c]) for k in range(0, len(ims), c)])[..., ::-1])


def render(name):
    import multiprocessing as mp
    import subprocess
    import time
    f0, n = prepare(name)
    out = OUT / f"{name}.mp4"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709",
                          "-color_trc", "bt709", "-c:v", "libx264", "-preset", "slow", "-crf", "7", "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    t = time.time()
    with mp.get_context("spawn").Pool(4, init, (name,)) as pool:
        for x in pool.imap(one, [(f0 + j, 1080, 1920) for j in range(n)], chunksize=2):
            p.stdin.write(x.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    print(out, n, "pictures, the clip proper is", EXTRA, "to", n - EXTRA - 1, "%.0f s" % (time.time() - t), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "guns":
        guns()
    elif sys.argv[1] == "sheet":
        sheet(sys.argv[2], *(int(x) for x in sys.argv[3:]))
    else:
        render(sys.argv[2])
