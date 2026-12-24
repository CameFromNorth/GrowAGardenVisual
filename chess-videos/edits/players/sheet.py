"""The character sheet: stills of the players.      sheet.py [names] [--scale .5]   -> build/edits/players/sheet/<name>.png"""
import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raster as RA                                     # noqa: E402
import toon as T                                        # noqa: E402
from body import BUILD, J                               # noqa: E402
from players import Player                              # noqa: E402
from poses import pose, turn, unit                      # noqa: E402

W, H = 1080, 1920
OUT = BUILD / "sheet"
NAVY, MID, GLOW = np.array([.012, .020, .055]), np.array([.045, .095, .26]), np.array([.16, .40, 1.0])


def frame(fwd, up):
    """body frame from the direction of the chest and of the spine"""
    u = unit(up)
    f = unit(np.asarray(fwd, float) - np.dot(fwd, u) * u)
    return np.stack([np.cross(f, u), f, u], 1)


def night(w, h, cx=.5, cy=.42, power=1.0, lamps=((.16, .10), (.84, .08)), beams=True, seed=3):
    """night, a glow behind the figure, floodlights with their beams"""
    y, x = np.mgrid[:h, :w].astype(np.float32)
    s = h / 1920
    d = np.hypot((x / w - cx) * .62, y / h - cy)
    g = np.exp(-(d / .34) ** 2)[..., None]
    im = NAVY * (1.25 - .7 * (y / h)[..., None]) + MID * g * 1.25 * power + GLOW * np.exp(-(d / .17) ** 2)[..., None] * .20 * power
    r = np.random.default_rng(seed)
    for lx, ly in lamps:
        X, Y = lx * w, ly * h
        if beams:
            a = np.arctan2(y - Y, x - X)
            q = np.hypot(x - X, y - Y) / h
            b = sum(np.exp(-((a - r.uniform(.2, 2.9)) / r.uniform(.02, .06)) ** 2) * r.uniform(.3, 1) for _ in range(7))
            im += GLOW * (b * np.exp(-q * 2.4) * .13 * power)[..., None]
        for i in range(-3, 4):
            for j in range(-2, 3):
                p = np.hypot(x - X - i * 21 * s, y - Y - j * 21 * s)
                im += np.array([.80, .90, 1.0]) * (np.clip(7.5 * s - p + .5, 0, 1) + .10 * np.exp(-(p / (26 * s)) ** 2))[..., None]
        q = np.hypot(x - X, y - Y)
        im += GLOW * (.42 * np.exp(-(q / (190 * s)) ** 1.1))[..., None]
    return im.astype(np.float32)


def pitch(P, w, h, scale, im, z=0.0, light=1.0, sq=1.6):
    """the ground: dark chess squares and white lines, fading into the night"""
    R = np.linalg.inv(np.asarray(P)[:, :3])
    C = T.eye_point(P)
    y, x = np.mgrid[:h, :w].astype(np.float64)
    d = np.stack([(x + .5) / scale, (y + .5) / scale, np.ones_like(x)], -1) @ R.T
    t = (z - C[2]) / np.where(np.abs(d[..., 2]) < 1e-9, 1e-9, d[..., 2])
    X, Y = C[0] + t * d[..., 0], C[1] + t * d[..., 1]
    m = (t > 0) & (t < 60)
    dist = np.where(m, np.hypot(X, Y), 99)
    c = ((np.floor(X / sq) + np.floor(Y / sq)) % 2)[..., None]
    base = np.array([.050, .085, .20]) * (1 - c) + np.array([.085, .15, .36]) * c
    line = np.minimum(np.abs(X / sq - np.round(X / sq)), np.abs(Y / sq - np.round(Y / sq))) * sq
    base = base + np.array([.10, .20, .50]) * np.exp(-(line / .012) ** 2)[..., None] * .5
    f = (np.exp(-(dist / 5.2) ** 2) * light)[..., None]
    k = (m * np.clip((dist < 40) * np.exp(-dist / 14), 0, 1))[..., None]
    return (im * (1 - k) + k * (NAVY + base * f * 1.5)).astype(np.float32), X, Y, m


def shadow(im, X, Y, m, V, key, z=0.0, k=.62):
    """what the floodlight throws on the ground"""
    key = np.asarray(key, float)
    p = V - (V[:, 2:] - z) / key[2] * key
    lo = p[:, :2].min(0) - .1
    n = 240
    q = ((p[:, :2] - lo) * n).astype(int)
    g = np.zeros((q[:, 1].max() + 40, q[:, 0].max() + 40), np.float32)
    g[q[:, 1] + 8, q[:, 0] + 8] = 1
    g = cv2.GaussianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((9, 9))), (0, 0), 2.0)
    s = cv2.remap(g, ((X - lo[0]) * n + 8).astype(np.float32), ((Y - lo[1]) * n + 8).astype(np.float32), cv2.INTER_LINEAR, borderValue=0) * m
    return im * (1 - k * np.clip(s * 1.3, 0, 1))[..., None]


def speed(im, cx, cy, n=150, seed=1, power=.8, r0=.30):
    """lines of speed towards a point"""
    h, w = im.shape[:2]
    r = np.random.default_rng(seed)
    L = np.zeros((h, w), np.float32)
    for _ in range(n):
        a, q, l, t = r.uniform(0, 2 * np.pi), r.uniform(r0, .62), r.uniform(.25, .8), r.uniform(.0010, .0042)
        c = np.array([cx * w, cy * h])
        d = np.array([math.cos(a), math.sin(a)])
        p, e = c + d * q * h, c + d * (q + l) * h
        o = np.array([-d[1], d[0]]) * t * h * (1 + l)
        cv2.fillPoly(L, [np.round(np.array([p, e + o, e - o]) * 16).astype(np.int32)], float(r.uniform(.25, 1)), cv2.LINE_AA, 4)
    return im + L[..., None] * np.array([.22, .48, 1.0], np.float32) * power


def finish(im):
    h, w = im.shape[:2]
    b = cv2.GaussianBlur(np.clip(im - .82, 0, None), (0, 0), 14 * h / 1920)
    im = np.clip(im + .55 * b, 0, 1)
    r = np.random.default_rng(1)
    return np.clip(im * 255 + r.normal(0, 1.3, im.shape[:2])[..., None], 0, 255).astype(np.uint8)


# ---- the poses ------------------------------------------------------------------------------------------------------------------------------
def stand(r):
    return pose(r, hips=(-8, 0, 3), spine=(6, -3, -4), chest=(5, -2, -2), look=(.05, 1, -.02), larm=((-.42, -.02, -1), (-.10, .32, -1)), rarm=((.46, -.05, -1), (.16, .30, -1)),
                lleg=((-.20, .10, -1), (-.12, -.04, -1)), rleg=((.12, .02, -1), (.10, -.10, -1)), lfoot=(-.34, 1, 0), rfoot=(.30, 1, 0), shrug=(4, 4))


def sprint(r):
    return pose(r, hips=(14, 20, -4), spine=(-16, 8, 2), chest=(-16, 6, 0), look=(.04, 1, -.10), larm=((-.60, -.74, -.16), (-.16, .10, -1)), rarm=((.46, .56, -.68), (-.34, .74, .52)),
                lleg=((-.08, .96, .16), (-.04, .52, -.86)), rleg=((.12, -.50, -.86), (.04, -.96, -.02)), lfoot=(-.06, .72, .68), rfoot=(.05, -.55, -.85), shrug=(6, 10))


def volley(r):
    """flat in the air on his right side, chest to the goal, the left leg cocked"""
    B = frame((.02, 1, .12), (.94, -.04, .20))
    return pose(r, hips=B, spine=(-12, 6, 12), chest=(-16, 8, 8), look=(-.34, .92, .30), larm=((.42, .10, .90), (.05, .62, .78)), rarm=((.66, .30, -.68), (.74, .52, -.42)),
                lleg=((-.60, -.10, .79), (.10, -.80, .60)), rleg=((-.95, .22, -.20), (-.93, -.22, -.28)), lfoot=(-.05, -.42, .90), rfoot=(-.82, -.10, -.56))


def slide(r):
    """low over the ground: right leg stretched, left leg folded under, right hand behind him"""
    B = frame((.10, .72, .70), (-.10, -.72, .69))
    return pose(r, hips=B, spine=(12, 16, 0), chest=(10, 12, 0), look=(.0, 1, .0), larm=((-.86, .05, .40), (-.62, .55, .55)), rarm=((.62, -.55, -.56), (.42, -.30, -.86)),
                lleg=((-.80, .60, -.02), (.90, .42, -.12)), rleg=((.12, .98, .10), (.05, 1, .04)), lfoot=(.75, .62, -.20), rfoot=(.05, .28, .96))


def dive(r):
    B = frame((-.10, 1, -.05), (.90, .16, .42))
    return pose(r, hips=B, spine=(6, 0, 10), chest=(8, -6, 8), look=(.62, .70, .36), larm=((.72, .42, .56), (.86, .36, .36)), rarm=((.92, .34, .16), (.93, .30, .20)),
                lleg=((-.70, .28, .10), (-.62, -.62, -.42)), rleg=((-.93, -.10, -.34), (-.88, -.34, -.34)), lfoot=(-.45, -.45, -.76), rfoot=(-.85, -.25, -.45),
                lhand=((.80, .42, .42), (-.30, -.20, .92)), rhand=((.92, .36, .08), (.10, -.55, .82)))


def drop(pl, R, root, z=0.0):
    """put the lowest point of the figure on the ground"""
    V = pl.part("", pl.duals(R, root))
    return root + [0, 0, z - V[:, 2].min()]


def shot(players, P, light, scale, bg, eyes=None, **k):
    L = T.render(players, P, light, size=(W, H), scale=scale, eyes=eyes, **k)
    return T.compose(L, bg), L


def scene_a(s):
    """the hero, front and back"""
    w, h = int(W * s), int(H * s)
    p = Player("rook", "w", "g3")
    R = stand(p.rest)
    root = drop(p, R, p.rest[0].copy())
    key, rim = (.72, .48, .66), (-.62, -.70, .35)
    f = p.bake(R, root, hands=("fist", "fist"), wind=(-3.4, -1.6, 0), gust=.6, hold=22)
    P = RA.camera((0, 5.2, .92), (.02, 0, 1.04), 3420, (W, H))
    Rb = R.copy()
    Rb[0] = turn(176, 0, 0) @ R[0]
    b = p.bake(Rb, root * [-1, -1, 1], hands=("fist", "fist"), wind=(-3.4, 1.6, 0), gust=.6, hold=22)
    im = night(w, h, .5, .40, 1.15, ((.10, .050), (.90, .050)))
    im, X, Y, m = pitch(P, w, h, s, im, light=1.2)
    for q, d in ((f, (.315, .32, 0)), (b, (-.44, -.95, 0))):
        q.move = np.array(d, float)
        im = shadow(im, X, Y, m, q.at(0)["skin"], key)
    return shot([(b, 0), (f, 0)], P, dict(key=key, rim=rim), s, im)[0]


def scene_b(s):
    """sprint, low camera"""
    w, h = int(W * s), int(H * s)
    p = Player("rook", "w", "g3")
    R = sprint(p.rest)
    root = p.rest[0] + [0, 0, -.06]
    b = p.bake(R, root, hands=("run", "run"), wind=(0, -8.5, .6), gust=.35, hold=26)
    P = RA.camera((-1.02, 2.06, .36), (.03, .14, 1.08), 1640, (W, H), roll=math.radians(8))
    im = speed(night(w, h, .50, .38, 1.35, ((.10, .07), (.90, .10)), beams=False), .5, .36, 170, 4, .55)
    im, X, Y, m = pitch(P, w, h, s, im, light=1.0)
    im = shadow(im, X, Y, m, b.at(0)["skin"], (-.35, .45, .85))
    return shot([(b, 0)], P, dict(key=(-.70, .50, .62), rim=(.72, -.62, .30)), s, im)[0]


def scene_c(s):
    """in the air, the left leg cocked"""
    w, h = int(W * s), int(H * s)
    p = Player("rook", "w", "g3")
    R = volley(p.rest)
    b = p.bake(R, np.array([0, 0, 1.55]), hands=("spread", "spread"), wind=(1.5, -3.0, 2.0), gust=.5, hold=26)
    P = RA.camera((.50, 2.55, .62), (-.02, 0, 1.53), 1600, (W, H), roll=math.radians(-40))
    im = speed(night(w, h, .52, .46, 1.5, ((.86, .08),), beams=True, seed=8), .55, .46, 130, 7, .45, .34)
    return shot([(b, 0)], P, dict(key=(.62, .55, .62), rim=(-.60, -.62, .45)), s, im, eyes=[(1.1, -.3, .2)])[0]


def scene_d(s):
    """the black queen slides in"""
    w, h = int(W * s), int(H * s)
    p = Player("queen", "b", "b2")
    R = slide(p.rest)
    root = drop(p, R, np.array([0, 0, .3]))
    b = p.bake(R, root, hands=("claw", "open"), wind=(0, -6.0, .4), gust=.4, hold=26)
    P = RA.camera((.46, 2.18, .26), (.02, .10, .66), 1500, (W, H), roll=math.radians(7))
    im = night(w, h, .50, .42, 1.5, ((.12, .10), (.88, .07)))
    im, X, Y, m = pitch(P, w, h, s, im, light=1.35)
    im = shadow(im, X, Y, m, b.at(0)["skin"], (-.35, .35, .85))
    return shot([(b, 0)], P, dict(key=(-.60, .55, .62), rim=(.70, -.60, .40)), s, im)[0]


def scene_e(s):
    """the goalkeeper"""
    w, h = int(W * s), int(H * s)
    p = Player("king", "b", "g8")
    R = dive(p.rest)
    b = p.bake(R, np.array([0, 0, 1.25]), hands=("spread", "spread"), wind=(-4.5, -1.0, -.5), gust=.4, hold=26)
    P = RA.camera((1.15, 3.0, .75), (.20, .1, 1.40), 1560, (W, H), roll=math.radians(-26))
    im = speed(night(w, h, .50, .45, 1.4, ((.14, .08),), seed=5), .42, .42, 120, 9, .40, .36)
    return shot([(b, 0)], P, dict(key=(.45, .70, .55), rim=(-.62, -.60, .50)), s, im)[0]


def hip(r):
    """weight on one leg, one hand on the hip"""
    return pose(r, hips=(10, 0, 5), spine=(-8, -4, -7), chest=(-4, -2, -3), look=(.10, 1, -.02), larm=((-.40, .02, -1), (-.08, .22, -1)), rarm=((.72, -.34, -.62), (-.70, .42, -.46)),
                lleg=((-.26, .06, -1), (-.20, -.06, -1)), rleg=((.05, .06, -1), (.06, -.06, -1)), lfoot=(-.45, 1, 0), rfoot=(.25, 1, 0), shrug=(2, 8), rhand=((-.60, .10, -.60), (.2, .9, .2)))


def ready(r):
    """the goalkeeper pulls at his gloves"""
    return pose(r, hips=(-6, 2, 0), spine=(4, 0, 0), chest=(4, 2, 0), look=(-.10, 1, -.06), larm=((-.46, .22, -.92), (.72, .62, .30)), rarm=((.46, .16, -.92), (-.66, .66, .12)),
                lleg=((-.24, .08, -1), (-.16, -.04, -1)), rleg=((.24, .02, -1), (.16, -.10, -1)), lfoot=(-.40, 1, 0), rfoot=(.40, 1, 0))


def proud(r):
    return pose(r, hips=(12, -3, 0), spine=(-4, -5, 0), chest=(-4, -3, 0), look=(-.62, .80, -.10), larm=((-.52, -.10, -1), (-.20, .24, -1)), rarm=((.52, -.10, -1), (.22, .24, -1)),
                lleg=((-.22, .10, -1), (-.14, -.02, -1)), rleg=((.20, -.04, -1), (.12, -.14, -1)), lfoot=(-.35, 1, 0), rfoot=(.45, 1, 0), shrug=(6, 6))


def calm(r):
    return pose(r, hips=(-10, 0, -3), spine=(6, 2, 4), chest=(4, 2, 2), look=(-.06, 1, -.04), larm=((-.34, -.14, -1), (.16, .34, -1)), rarm=((.34, -.14, -1), (-.16, .36, -1)),
                lleg=((-.10, .04, -1), (-.10, -.06, -1)), rleg=((.18, .12, -1), (.10, -.02, -1)), lfoot=(-.25, 1, 0), rfoot=(.35, 1, 0))


def small(r):
    """ready to jump"""
    return pose(r, hips=(-14, 22, 0), spine=(8, 8, 0), chest=(6, 4, 0), look=(.10, 1, .10), larm=((-.62, .10, -.78), (.30, .66, -.30)), rarm=((.62, -.20, -.74), (.22, .66, -.62)),
                lleg=((-.42, .52, -.74), (-.10, -.40, -.92)), rleg=((.46, .06, -.88), (.20, -.52, -.84)), lfoot=(-.40, 1, 0), rfoot=(.50, 1, 0))


def crossed(r):
    """arms over the chest"""
    return pose(r, hips=(4, -2, 0), spine=(-2, -3, 0), chest=(0, -2, 0), look=(.0, 1, -.10), larm=((-.40, .42, -.86), (.86, .34, .20)), rarm=((.40, .48, -.84), (-.88, .28, .06)),
                lleg=((-.20, .06, -1), (-.14, -.06, -1)), rleg=((.20, .02, -1), (.14, -.10, -1)), lfoot=(-.40, 1, 0), rfoot=(.40, 1, 0), shrug=(6, 6))


def team(crew, side, s, eye, tgt, f, seed=6, key=(.66, .55, .66), rim=(-.62, -.70, .35), glow=1.35):
    """crew: (kind, square, pose, (x, y), turned, hands)"""
    w, h = int(W * s), int(H * s)
    P = RA.camera(eye, tgt, f, (W, H))
    im = night(w, h, .5, .36, glow, ((.10, .050), (.90, .050)), seed=seed)
    im, X, Y, m = pitch(P, w, h, s, im, light=1.25)
    qs = []
    for kind, sq, f_, (x, y), yaw, hands in crew:
        p = Player(kind, side, sq)
        R = f_(p.rest)
        R[0] = turn(yaw, 0, 0) @ R[0]
        q = p.bake(R, drop(p, R, p.rest[0].copy()), hands=hands, wind=(-3.0, -1.2, 0), gust=.6, hold=20)
        q.move = np.array([x, y, 0.0])
        im = shadow(im, X, Y, m, q.at(0)["skin"], key)
        qs.append((q, 0))
    return shot(qs, P, dict(key=key, rim=rim), s, im)[0]


def scene_f(s):
    """White"""
    rel, fist = ("relaxed", "relaxed"), ("fist", "fist")
    return team([("bishop", "f6", calm, (1.16, -1.55), -8, rel), ("knight", "c3", proud, (-1.12, -1.55), 14, fist), ("king", "g1", ready, (.60, -.78), -4, ("half", "half")), ("queen", "h5", hip, (-.60, -.80), 4, rel),
                 ("rook", "g3", stand, (.0, .12), 0, fist), ("bishop", "d3", crossed, (.12, -2.5), 0, rel)], "w", s, (0, 4.75, .80), (0, 0, 1.06), 2650)


def scene_g(s):
    """Black's wall of eight on one line, seen along the line"""
    fist, rel = ("fist", "fist"), ("relaxed", "relaxed")
    men = [("pawn", "a7", crossed), ("bishop", "b7", stand), ("pawn", "c7", crossed), ("pawn", "d7", stand), ("knight", "e7", crossed), ("pawn", "f7", small), ("pawn", "g7", crossed), ("pawn", "h7", hip)]
    crew = [(k, q, f, (-.98 * i, -.62 * i - .05 * (i % 2)), -14, rel if f is hip else fist) for i, (k, q, f) in enumerate(men)]
    return team(crew, "b", s, (.95, 2.55, .74), (-.62, -.40, 1.12), 1900, key=(.30, .75, .62), rim=(-.70, -.62, .35), glow=1.6)


SCENES = {"1_hero_front_back": scene_a, "2_hero_sprint": scene_b, "3_hero_volley": scene_c, "4_white": scene_f, "5_black_wall": scene_g, "6_queen_tackle": scene_d, "7_keeper_dive": scene_e}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for n, f in SCENES.items():
        if a.names and not any(n.startswith(q) for q in a.names):
            continue
        t = time.time()
        im = finish(f(a.scale))
        cv2.imwrite(str(OUT / f"{n}.png"), im[..., ::-1])
        print(n, "%.1f s" % (time.time() - t), flush=True)
