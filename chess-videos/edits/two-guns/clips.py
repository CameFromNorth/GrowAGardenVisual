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
A.LIGHT0 = dict(A.LIGHT)                                 # as in the film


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
    e = q[A.J["Head"]] + F[A.J["Head"]] @ V(0, .13, .108)
    alone("eyes", 103.3, 106.6, dict(hero=f), lambda b: (e + V(.03, .98 - .12 * ramp(b, 103.7, 105.6), .02), e, 33, -2.5 + 2.5 * ramp(b, 103.7, 105.5)), ink=0, rush=0, bk=14)
    A.eyes = lambda n, b, shot: (.10 + 1.12 * ramp(b, 103.96, 104.05), 0, 0)
    full_ = play.Play.drawn

    def drawn(s, *a):                                   # they blaze, but one still sees that they are eyes
        c, al, d, g = full_(s, *a)
        return c, al, d, g * (.55 + .35 * math.exp(-max(0, a[1] - 104) * PL.BEAT / .25))
    play.Play.drawn = drawn
    return 104.0 - 8 * SPF, 30


def knight():
    """he slides through under the knight, who flies stretched out like a horse over a fence"""
    A.WAY["under"] = [(119.0, (9.6, .6)), (119.62, (9.6, 4.0)), (120.0, (9.6, 6.0)), (120.5, (9.6, 8.1)), (121.0, (9.6, 10.0)), (122.3, (9.6, 15.2))]
    A.WAY["e7"] = [(119.0, (9.45, 11.6)), (119.55, (9.5, 8.9)), (120.0, (9.55, 6.1)), (120.45, (9.58, 3.7)), (120.8, (9.6, 2.6)), (122.3, (9.6, 2.2))]

    def e7(b):
        p, yaw, d = along(b, "e7")
        u = min(1, max(0, (b - 119.42) / 1.02))
        a = full(yaw=180, pitch=64, sp=-4, hp=-58, lf=-22, la=6, lk=26, lp=46, rf=30, ra=8, rk=84, rp=40, Lf=128, La=10, Le=66, Rf=104, Ra=10, Re=96, fist=60)
        z = full(yaw=180, pitch=78, sp=-10, hp=-52, lf=-30, la=8, lk=40, lp=46, rf=-12, ra=8, rk=60, rp=44, Lf=150, La=14, Le=30, Rf=134, Ra=14, Re=40, fist=30)
        air = posed(**{**blend(a, z, A.sm(u)), "kind": "knight", "x": p[0], "y": p[1], "z": .92 + 1.75 * u * (1 - u)})
        q = M.mix(run("knight", d, p, yaw, pitch=22, arms=1.5), air, ramp(b, 119.36, 119.50))
        down = A.low(posed(**{**full(yaw=196, pitch=84, roll=26, sp=6, hp=-20, lf=10, la=16, lk=70, rf=30, ra=14, rk=50, Lf=150, La=40, Le=40, Rf=120, Ra=50, Re=50, fist=20), "kind": "knight", "x": p[0], "y": p[1], "z": .3}), "knight", 9)
        return M.mix(q, down, ramp(b, 120.42, 120.62))
    alone("under", 119.4, 122.3, dict(hero=A.hero_under, e7=e7),
          lambda b: (V(9.6 + 5.55, float(key(b, "kcy", [(119.4, 5.4), (120.0, 6.1), (120.6, 7.9), (121.2, 10.6), (122.3, 14.9)])), .95), V(9.6, float(key(b, "kcy", [])) + .15, 1.02), 80, 1.5 * math.sin(b * 3)), lambda b: (A.LIGHT0["under"](b)[0], .215), rush=.75, bk=6)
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
    n = V(-.707, .707, 0)
    T = lambda b: V(*key(b, "bct", [(129.4, (9.05, 7.95)), (130.0, (9.42, 8.32)), (130.35, (9.62, 8.75)), (130.75, (9.45, 10.2)), (131.6, (7.95, 13.3))]), 0)
    cam = lambda b: (T(b) + n * float(key(b, "bcd", [(129.4, 5.35), (130.1, 5.35), (130.7, 6.15), (131.6, 6.2)])) + V(0, 0, .80), T(b) + V(0, 0, .98), 80, 0)

    def light(b):                                       # always large enough to be the ball and not a point of light
        p, e = A.LIGHT0["spin"](b)[0], cam(b)[0]
        return p, max(.235, 44 * np.linalg.norm(p - e) * math.tan(math.radians(40)) / 960)
    alone("spin", 129.4, 131.6, dict(hero=A.hero_spin, b7=b7), cam, light, rush=.6, bk=6)
    return 130.0 - 6 * SPF, 30


def lob():
    """the ball goes a hand's breadth over his head; the rook is already past him"""
    A.WAY["lob"] = [(132.3, (9.65, 5.6)), (132.72, (9.72, 7.5)), (133.0, (10.28, 8.8)), (133.25, (10.42, 10.1)), (133.5, (10.05, 11.4)), (134.5, (9.7, 16.0))]
    A.WAY["a7"] = [(132.3, (9.62, 10.3)), (132.65, (9.62, 9.45)), (133.0, (9.62, 9.2)), (133.7, (9.62, 9.0)), (134.5, (9.62, 8.95))]

    def light(b):
        y = float(key(b, "lby", [(132.4, 6.9), (132.62, 7.75), (133.0, 9.15), (133.42, 11.35), (133.7, 12.95), (134.5, 16.75)]))
        z = float(key(b, "lbz", [(132.4, .35), (132.62, .75), (132.82, 1.95), (133.0, 2.32), (133.2, 2.08), (133.42, 1.42), (133.62, 1.72), (133.85, 1.62), (134.1, 1.30), (134.4, 1.02)]))
        return V(9.75, y, z), .215
    alone("lob", 132.35, 134.6, dict(hero=A.hero_lob, a7=A.a7), lambda b: (V(9.7 + 5.15, float(key(b, "lcy", [(132.4, 8.0), (133.0, 9.0), (133.5, 10.7), (134.5, 14.9)])), 1.55), V(9.7, float(key(b, "lcy", [])) + .1, 1.72), 80, 0), light, rush=.5, bk=6)
    play.Play.TAIL["lob"] = .34
    return 133.0 - 6 * SPF, 30


# ------------------------------------------------------------------ the volley, on the beats 144 to 148 of the new film (picture 0 = beat 144)
HIT1, HIT2, NET, LAST = 0, 24, 54, 78
# picture -> beat of two-guns, scene by scene: (from picture, to picture, from beat, to beat)
WARP = [(-9, 0, 139.54, 140.0), (0, 5, 140.001, 140.236), (5, 24, 141.02, 142.49), (24, 29, 142.501, 142.736), (29, 45, 142.745, 143.41), (45, 54, 143.425, 143.995), (54, 63, 144.0, 144.44), (63, 90, 144.76, 146.08)]
F0 = 2000                                               # any even number: the picture numbers of play.py must not be negative


class View:
    """match.py, seen through another clock"""

    def __getattr__(s, n):
        return getattr(A, n)

    @staticmethod
    def beat(i):
        n = i - F0
        a, z, b0, b1 = next((w for w in WARP if w[0] <= n < w[1]), WARP[-1] if n > 0 else WARP[0])
        return b0 + (b1 - b0) * (n - a) / (z - a)

    @classmethod
    def frame(c, b):
        return next(i for i in range(F0 - 9, F0 + 90) if c.beat(i) >= b - 1e-6)


class Retimed:
    """a baked man on that clock; his pictures lie between two baked ones"""
    n = 10 ** 9

    def __init__(s, k, f0, shot):
        s.k, s.f0, s.span = k, f0, A.span(shot)

    def __getattr__(s, n):
        return getattr(s.k, n)

    def at(s, j, near=None):
        b = min(max(View.beat(j), s.span[0]), s.span[1])
        return s.k.at(min(max(PL.T(b) * PL.FPS - s.f0, 0), s.k.n - 1), near)

    def before(s, j):
        return j - 1


def volley():
    keep = ("lock", "strike1", "turn", "strike2", "slow", "inside")
    A.SHOTS[:] = [x for x in A.SHOTS if x[0] in keep] + [("ropes", 144.75, 146.4)]
    A.LIGHT["inside"] = lambda b: (A.LIGHT0["inside"](b)[0], .215 if b < PL.NET else .17)           # far away, yet it must be the ball, not a light
    return None, LAST


def retime():
    """after cloth and fire are made: play.py gets the other clock"""
    import squad
    play.A = View()
    real = squad.baked

    def baked(n, shot, make=False):
        k, f0 = real(n, shot, make=make)
        return Retimed(k, f0, shot), 0
    squad.baked = baked
    fire0 = play.Play.fire

    def fire(s, i, shot):
        return fire0(s, int(round(PL.T(View.beat(i)) * PL.FPS)), shot)
    play.Play.fire = fire


CLIPS = dict(eyes=eyes, knight=knight, bishop=bishop, lob=lob, volley=volley)


def setup(name):
    import squad
    import trail
    PL.BUILD, squad.DIR, trail.DIR = WORK / name, WORK / name / "squad", WORK / name / "fire"
    PL.COUNT = []
    b0, n = CLIPS[name]()
    return (F0 if b0 is None else A.frame(b0)) - EXTRA, n + 2 * EXTRA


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
    if name == "volley":
        retime()
    P_ = play.Play(Stage())


def one(a):
    i, w, h = a
    x = P_.picture(i, w, h)
    k = i - F0 - NET
    if isinstance(play.A, View) and 0 <= k < 12:        # white light when it hits the net
        f = .97 if k == 0 else .80 * math.exp(-(k - 1) / PL.FPS / .11)
        x = x * (1 - f) + 255 * f
    r = np.random.default_rng(i)                        # half a step of noise, so that dark gradients do not band
    return np.clip(x + r.uniform(-.5, .5, x.shape[:2])[..., None] + .5, 0, 255).astype(np.uint8)


def sheet(name, n=10):
    f0, m = prepare(name)
    init(name)
    pick = np.linspace(EXTRA, m - EXTRA - 1, n).round().astype(int) if name != "volley" else np.array([-3, 0, 1, 2, 3, 4, 8, 12, 16, 21, 24, 25, 27, 28, 31, 40, 47, 52, 57, 70]) + EXTRA
    ims = []
    for j in pick:
        x = one((f0 + int(j), 540, 960))
        x = x[STRIP[0] // 2:STRIP[1] // 2] if name in ("eyes", "knight", "bishop", "lob") else cv2.resize(x, (270, 480), interpolation=cv2.INTER_AREA)
        x = x.copy()
        cv2.putText(x, str(int(j) - EXTRA), (4, x.shape[0] - 6), 0, .5, (255, 255, 0), 1, cv2.LINE_AA)
        ims.append(x)
    c = 3 if ims[0].shape[1] > 300 else 7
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
    with mp.get_context("spawn").Pool(1, init, (name,)) as pool:
        for x in pool.imap(one, [(f0 + j, 1080, 1920) for j in range(n)], chunksize=2):
            p.stdin.write(x.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    print(out, n, "pictures, the clip proper is", EXTRA, "to", n - EXTRA - 1, "%.0f s" % (time.time() - t), flush=True)


def chunk(name, k, part=0, of=1):
    """the next k pictures that are missing among every of-th one; says how many are left"""
    d = WORK / name / "frames"
    d.mkdir(parents=True, exist_ok=True)
    f0, n = setup(name)
    todo = [j for j in range(part, n, of) if not (d / f"{j:03d}.png").exists()]
    if todo:
        init(name)
        for j in todo[:k]:
            cv2.imwrite(str(d / f"tmp{part}.png"), one((f0 + j, 1080, 1920))[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
            (d / f"tmp{part}.png").rename(d / f"{j:03d}.png")
    print("left", max(0, len(todo) - k), flush=True)


def encode(name):
    import subprocess
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", str(WORK / name / "frames/%03d.png"), "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-c:v", "libx264", "-preset", "slow", "-crf", "7", "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", str(OUT / f"{name}.mp4")], check=True)


if __name__ == "__main__":
    if sys.argv[1] == "chunk":
        chunk(sys.argv[2], *map(int, sys.argv[3:]))
    elif sys.argv[1] == "encode":
        encode(sys.argv[2])
    elif sys.argv[1] == "guns":
        guns()
    elif sys.argv[1] == "sheet":
        sheet(sys.argv[2], *(int(x) for x in sys.argv[3:]))
    else:
        render(sys.argv[2])
