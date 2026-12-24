"""two-guns: the film as a football match.  One white rook against the eight men of Black's seventh rank; the pieces are people.
Every scene: who plays (place and pose at a beat), where the light is, where the camera stands.  Pictures: play.py.   python match.py = who comes too close to whom"""
import math

import numpy as np

import moves as M
import plan as PL
import stage as G
from moves import J, posed
from stadium import Cam as Cam_
from stage import CROUCH, FLY, GH, GUARD, GW, GX, GY, KNEES, NECK, NONE, P, RB, S, SLIDE, SPINE, STARE, V, WALL, WAY, along, beat, blend, dribble, frame, full, key, ramp, run, runs, sec, sm  # noqa: F401

KIND = dict(hero=("rook", True), a7=("pawn_tall", False), b7=("bishop", False), c7=("pawn_barrel", False), d7=("pawn", False), e7=("knight", False), f7=("pawn_small", False), g7=("pawn_bull", False), h7=("pawn_lank", False),
            king=("king", False), queen=("queen", False), bishop=("bishop", True), wking=("king", True))
SQUARE = dict(hero="g3", king="g8", queen="b2", bishop="f6", wking="g1") | {q: q for q in PL.MEN}
SHOTS, CASTS, CAMS, LIGHT = [], {}, {}, {}


def scene(name, a, z, cast, cam, light=None):
    SHOTS.append((name, a, z))
    CASTS[name], CAMS[name], LIGHT[name] = cast, cam, light


def shot_at(b):
    return next((n for n, a, z in SHOTS if a <= b < z), None)


def span(shot):
    return next((a, z) for n, a, z in SHOTS if n == shot)


def low(pose, kind, under=.30):
    """whoever comes down lies on the grass, not in it"""
    return M.on_ground(pose, kind=kind) if pose[1][2] < under else pose


# ================================================================== the hook: one rook, eight defenders
def hero_stand(b, y=5.4):
    s = .5 + .5 * math.sin(b * .9)
    return posed(x=9.6, y=y, yaw=0, pitch=3, sp=5 + 1.5 * s, hp=4 - 2 * s, lf=2, la=13, lk=3, rf=-3, ra=14, rk=4, rr=14, lr=12, Lf=2, La=19 + s, Le=20, Rf=0, Ra=19 + s, Re=24, fist=88)


def hook_cam(b):
    """b: beats after the start of the film (the end of the film runs into 0)"""
    k = max(-1.0, min(1.0, b / 2))
    return V(9.42 - .06 * k, 2.55 + .30 * k, .42), V(9.60, 5.4, 1.36 - .02 * k), 50, -3 + 1.2 * k


scene("hook", 76, 78, dict(hero=hero_stand), lambda b: hook_cam(b - 76), lambda b: (V(9.98, 5.62, RB), RB))

ROW = {n: 6.98 + .75 * i for i, n in enumerate(PL.MEN)}


def man(n, y=13.0, **kw):
    """one of the eight in the wall"""
    k = PL.MEN.index(n)

    def f(b):
        s = math.sin(b * 1.1 + k * 1.9)
        return posed(kind=KIND[n][0], x=ROW[n], y=y + .05 * math.sin(k * 2.3), yaw=180 + 5 * math.sin(k * 3.1), **{**WALL, "hp": -4 + 2 * s, "hy": 6 * math.sin(k * 1.7), "Le": 22 + 14 * (k % 3), "Rf": 8 - 10 * (k % 2), **kw})
    return f


def goalie(b, x=9.6, y=18.6):
    return posed(kind="king", x=x, y=y, yaw=180, **GUARD)


def wall_cam(b):
    k = (b - 78) / 2
    return V(5.35 + 1.25 * k, 10.75 - .10 * k, 1.02 - .10 * k), V(9.1 + .5 * k, 13.35, 1.12), 52 - 3 * k, 5 - 4 * k


scene("wall", 78, 80, {**{n: man(n) for n in PL.MEN}, "king": goalie}, wall_cam)


# ================================================================== 17.Bf6: the bishop takes aim
def archer(b):
    """he draws an invisible bow along the diagonal: the front arm straight, the other hand back at the cheek"""
    k = ramp(b, 96.55, 97.0)
    return posed(kind="bishop", x=5.2, y=6.0, yaw=-128, pitch=3, sp=2, st=20 * k, hy=66 * k, hp=2, lf=14, la=22, lk=16, rf=-16, ra=20, rk=10, rp=6, Lf=30 * (1 - k), La=22 + 66 * k, Le=24 * (1 - k), Rf=40 * (1 - k) + 14 * k, Ra=20 + 62 * k, Re=30 + 104 * k, Rt=-34 * k, fist=40)


scene("aim", 96.72, 97.72, dict(bishop=archer), lambda b: (V(7.15 - .20 * sec(b, 96.72), 8.75, 1.20), V(5.60, 6.35, 1.58), 40, 6 - 5 * ramp(b, 96.72, 97.7)))


# ================================================================== 17...Qxb2: if the rook leaves, the goal is open
def queen_look(b):
    k = ramp(b, 98.9, 99.7)
    return posed(kind="queen", x=9.6, y=9.0, yaw=14, pitch=2, sp=4, st=-6, hp=6 - 2 * k, hy=-34 + 30 * k, hr=9 * k, la=9, ra=9, Lf=-10, La=24, Le=70, Rf=6, Ra=18, Re=16, fist=50)


scene("queen", 98.5, 100.5, dict(queen=queen_look), lambda b: (V(9.62 - .05 * sec(b, 98.5), 10.62 - .34 * ramp(b, 98.5, 100.6), 1.66), V(9.58, 9.0, 1.86), 44, -5 + 5 * ramp(b, 98.5, 100.4)))
WAY["off"] = [(100.0, (9.72, 12.4)), (101.02, (9.72, 12.4)), (101.2, (9.35, 12.5)), (101.45, (7.9, 12.9)), (101.9, (4.6, 13.4))]
WAY["comes"] = [(100.5, (11.9, 9.2)), (101.5, (11.55, 9.7)), (104.0, (10.55, 11.9))]


def hero_off(b):
    """he stands before the goal; then he leaves"""
    p, yaw, d = along(b, "off")
    s = posed(x=p[0], y=p[1], yaw=6, pitch=4, sp=5, hp=2, la=13, ra=14, lk=6, rk=6, Lf=0, La=22, Le=22, Rf=0, Ra=22, Re=22, fist=80)
    return M.mix(s, run("rook", d, p, yaw, pitch=22, phase=.2), ramp(b, 100.98, 101.12))


def wking_alone(b):
    k = ramp(b, 101.3, 101.7)
    return posed(kind="king", x=9.70, y=18.5, yaw=180, pitch=2, sp=4, hp=-4, hy=26 * k * math.sin((b - 101.3) * 2.6), la=8, ra=8, Lf=6, La=12 + 16 * k, Le=16 + 20 * k, Rf=6, Ra=12 + 16 * k, Re=16 + 20 * k)


scene("open", 100.5, 104, dict(hero=hero_off, wking=wking_alone, queen=lambda b: run("queen", along(b, "comes")[2], along(b, "comes")[0], 6, take="141_03", t0=1.05, period=.62, pitch=3, legs=.62, arms=.7, stride=.62)),
      lambda b: (V(9.75 - .10 * ramp(b, 100.5, 104), 8.75 + 2.05 * ramp(b, 100.9, 104.6), 1.05 - .15 * ramp(b, 100.5, 104)), V(9.70, 16.0, 1.72 - .25 * ramp(b, 101, 104)), 58 - 12 * ramp(b, 101.0, 104.2), -4 + 5 * ramp(b, 100.5, 104)))


# ================================================================== time stops: he could end it now; he wanted all eight
def hero_eyes(b):
    k = ramp(b, 104.0, 104.12)
    return posed(x=9.6, y=5.0, yaw=4, pitch=6, sp=8, hp=20 - 14 * k, hy=-6 + 3 * k, hr=5, la=12, ra=12, Lf=0, La=20, Le=20, Rf=0, Ra=20, Re=20, fist=90)


scene("eyes", 104, 106, dict(hero=hero_eyes), lambda b: (V(9.70, 6.10 - .20 * ramp(b, 104, 106.3), 1.74), V(9.60, 5.10, 1.835), 34, -9 + 5 * ramp(b, 104, 106)))


def pan_cam(b):
    x = float(key(b, "pan", [(108.0, 12.55), (108.12, 12.23), (110.0, 7.0), (110.2, 6.9)]))
    return V(x - .55, 11.25, 1.40), V(x + .10, 13.0, 1.72), 42, -4


scene("eight", 107.95, 110.2, {n: man(n, hp=0) for n in PL.MEN}, pan_cam)

WAY["go"] = [(110.2, (9.4, 1.5)), (110.42, (9.4, 1.55)), (110.62, (9.42, 2.5)), (111.2, (9.5, 6.4))]


def hero_go(b):
    p, yaw, d = along(b, "go")
    k = ramp(b, 110.36, 110.50)
    return M.mix(posed(x=p[0], y=p[1], yaw=0, **CROUCH), run("rook", d, p, yaw, pitch=34, phase=.1), k)


scene("go", 110.2, 111.1, {"hero": hero_go, **{n: man(n, 12.0) for n in PL.MEN}}, lambda b: (V(9.98 + .12 * sec(b, 110.2), .02 + .55 * ramp(b, 110.4, 111.1), .24), V(9.44, along(b, "go")[0][1] * .6 + 2.6, 1.12), 68, -7 + 5 * ramp(b, 110.3, 111)),
      lambda b: (dribble(b, "go", .2), RB))

# ================================================================== 1  g7: the pawn slides, he hops over
WAY["hop"] = [(110.9, (8.95, 2.2)), (111.75, (9.10, 6.45)), (112.02, (9.32, 8.0)), (112.3, (9.52, 9.55)), (112.95, (9.62, 13.2))]
WAY["g7"] = [(110.9, (2.6, 7.2)), (111.45, (6.0, 7.72)), (111.80, (7.95, 7.86)), (112.10, (9.62, 7.90)), (112.45, (11.0, 7.92)), (113, (11.8, 7.94))]


def hero_hop(b):
    p, yaw, d = along(b, "hop")
    R, r = run("rook", d, p, yaw * .8, pitch=20, phase=.28)
    k = math.sin(math.pi * min(1, max(0, (b - 111.74) / .56)))
    hop = posed(yaw=yaw * .6 - 8, pitch=14, roll=14, sp=16, hp=-20, lf=98, la=14, lk=102, lp=20, rf=34, ra=10, rk=120, rp=40, Lf=-46, La=64, Le=56, Rf=50, Ra=64, Re=66, x=p[0], y=p[1], z=1.0)
    R, r = M.mix((R, r), (hop[0], V(p[0], p[1], r[2])), sm(k * 1.35) * .88)
    r[2] += .72 * k
    return R, r


def g7(b):
    p, yaw, d = along(b, "g7")
    return M.mix(run("pawn_bull", d, p, yaw, pitch=26), low(posed(kind="pawn_bull", x=p[0], y=p[1], yaw=yaw + 8, **SLIDE), "pawn_bull", 9), ramp(b, 111.32, 111.52))


def light_hop(b):
    q = dribble(b, "hop", .1)
    k = math.sin(math.pi * min(1, max(0, (b - 111.72) / .58)))
    p = along(b, "hop")[0]
    return q * (1 - k) + V(p[0] + .10, p[1] + .92, RB + .74) * k, RB


def hop_cam(b):
    h = along(b, "hop")[0]
    up = math.sin(math.pi * min(1, max(0, (b - 111.74) / .56)))
    return V(h[0] + key(b, "hx", [(111.1, .45), (111.9, .22), (112.9, -.25)]), h[1] + key(b, "hy", [(111.1, 3.1), (111.7, 2.35), (112.3, 2.2), (112.9, 1.65)]), .27), V(h[0] + .02, h[1], 1.10 + .30 * up), 73, key(b, "hr", [(111.1, -6), (111.8, 0), (112.05, 11), (112.9, 4)])


scene("hop", 111.1, 112.85, dict(hero=hero_hop, g7=g7), hop_cam, light_hop)

# ================================================================== the keeper on his line: left, right, left, right with every move of the king
KING = [(113, 1), (117, 0), (119, 1), (121, 0), (123, 1), (124.75, 0), (126.25, 1), (127.75, 0), (129.25, 1), (130.75, 0), (132.25, 1), (133.75, 0), (135.25, 1)]            # 1: to h8 = right


def keeper(b, y=18.5):
    L, to = min(KING, key=lambda q: abs(q[0] - b))
    w = min(.34, .24 + .10 * (L < 124))
    x0, x1 = (9.15, 10.35) if to else (10.35, 9.15)
    u = min(1, max(0, (b - (L - w)) / w))
    side = 1 if to else -1
    down = dict(GUARD, pitch=30, sp=20, lf=62, rf=62, lk=84, rk=84, la=30, ra=30, La=60, Ra=60, Lf=24, Rf=24, fist=5)
    air = dict(GUARD, pitch=10, sp=8, roll=9 * side, lf=20, rf=20, lk=40, rk=40, la=30 + 14 * (side < 0), ra=30 + 14 * (side > 0), lp=34, rp=34, La=96, Ra=96, Lf=10, Rf=10, Le=30, Re=30, fist=5)
    k = math.sin(math.pi * u) ** .8
    land = math.exp(-max(0, b - L) * P.BEAT / .16) * (b >= L)
    a = blend(blend(GUARD, down, max(land, 1 - ramp(b, L - w - .16, L - w - .02) if b < L - w and False else land)), air, k)
    R, r = posed(kind="king", x=x0 + (x1 - x0) * u, y=y, yaw=180, **a)
    r[2] += .42 * k
    return R, r


def keep_cam(i):
    """every time a little nearer"""
    L, to = KING[i]
    d = 3.35 - .95 * (i / 12) ** .8

    def f(b):
        x = keeper(b)[1][0]
        return V(9.75 + .35 * (x - 9.75), 18.5 - d, .62 + .35 * i / 12), V(9.75 + .62 * (x - 9.75), 18.5, 1.42 + .16 * (i / 12)), 60, (-7 if to else 7) * (1 - .4 * ramp(b, L, L + .3))
    return f


# ================================================================== 2  f7: shoulder to shoulder, the pawn bounces off
WAY["chase"] = [(113.2, (9.0, 3.8)), (113.9, (9.1, 7.0)), (114.4, (9.35, 9.4)), (115.0, (9.2, 12.2))]
WAY["f7in"] = [(113.2, (14.6, 13.6)), (113.9, (13.0, 12.4)), (114.5, (11.4, 12.4)), (115.0, (10.4, 13.6))]
scene("chase", 113.35, 114.9, dict(hero=lambda b: runs(b, "chase", pitch=22, phase=.05), f7=lambda b: runs(b, "f7in", "pawn_small", pitch=20), king=lambda b: goalie(b, 10.3)),
      lambda b: (along(b, "chase")[0][0] * V(1, 0, 0) + V(key(b, "chx", [(113.35, .62), (114.2, -.45), (114.9, -.62)]), along(b, "chase")[0][1] - 2.0, .48), V(along(b, "chase")[0][0] + .35, along(b, "chase")[0][1] + 3.0, 1.55), 76, key(b, "chr", [(113.35, 6), (114.1, -6), (114.9, 3)])),
      lambda b: (dribble(b, "chase", .3, .75), RB))

WAY["duel"] = [(114.7, (9.30, 3.4)), (115.40, (9.38, 6.7)), (115.6, (9.24, 7.65)), (116.0, (9.55, 9.6)), (116.2, (9.72, 10.6)), (117.0, (9.62, 14.4))]
WAY["f7"] = [(114.7, (10.55, 3.6)), (115.40, (9.98, 6.8)), (115.6, (10.12, 7.75)), (115.98, (10.10, 9.66)), (116.3, (11.4, 10.7)), (116.6, (12.3, 11.4)), (117.0, (12.8, 11.7))]


def hero_duel(b):
    q = runs(b, "duel", pitch=20, phase=.1)
    k = max(math.exp(-((b - 115.42) / .09) ** 2) * .7, math.exp(-((b - 115.98) / .13) ** 2))
    q = M.lean(q, 0, 17 * k, foot=False)
    return M.bend(q, SPINE, roll=16 * k, twist=-26 * k)


def f7(b):
    p, yaw, d = along(b, "f7")
    if b < 115.98:
        q = run("pawn_small", d, p, along(b, "duel")[1], pitch=16, phase=.6)
        k = max(math.exp(-((b - 115.45) / .10) ** 2) * .8, ramp(b, 115.8, 115.98))
        q = M.lean(q, 0, -20 * k, foot=False, kind="pawn_small")
        return M.bend(q, SPINE, roll=-14 * k, twist=18 * k)
    y = [(115.98, full(yaw=6, pitch=6, roll=16, sp=-6, sr=26, st=20, hp=-8, hr=26, lf=20, la=18, lk=40, rf=-26, ra=10, rk=50, rp=30, Lf=40, La=96, Le=30, Rf=30, Ra=60, Re=50, x=10.12, y=9.66, z=.92)),
         (116.12, full(yaw=-30, pitch=-16, roll=44, sp=-10, sr=22, st=30, hp=-6, hr=30, lf=44, la=26, lk=30, rf=20, ra=34, rk=60, rp=30, Lf=70, La=120, Le=16, Rf=-20, Ra=96, Re=24, x=10.75, y=10.2, z=1.12)),
         (116.36, full(yaw=-96, pitch=-30, roll=66, sp=10, sr=10, st=10, hp=10, hr=10, lf=60, la=20, lk=50, rf=40, ra=30, rk=80, rp=30, Lf=60, La=130, Le=30, Rf=-30, Ra=100, Re=30, x=11.65, y=10.9, z=.72)),
         (116.62, full(yaw=-150, pitch=-60, roll=80, sp=22, sr=0, st=0, hp=16, hr=0, lf=50, la=14, lk=70, rf=30, ra=20, rk=60, rp=30, Lf=50, La=110, Le=40, Rf=-20, Ra=90, Re=40, x=12.35, y=11.4, z=.26)),
         (117.0, full(yaw=-190, pitch=-78, roll=84, sp=20, sr=0, st=0, hp=10, hr=0, lf=30, la=10, lk=50, rf=24, ra=16, rk=40, rp=30, Lf=40, La=100, Le=40, Rf=-10, Ra=80, Re=40, x=12.8, y=11.7, z=.20))]
    return low(M.keyed("f7k", b, y, kind="pawn_small"), "pawn_small")


def duel_cam(b):
    h, q = along(b, "duel")[0], along(b, "f7")[0]
    m = h * .5 + q * .5 if b < 115.98 else h + (h * 0 + V(.22, 0)) * ramp(b, 115.98, 116.4)
    m = m + (V(.25, 0) * math.exp(-max(0, b - 115.98) / .3) if b > 115.98 else 0)
    return V(m[0] - .25, h[1] + key(b, "dy", [(114.9, 3.0), (115.6, 2.35), (116.1, 2.1), (116.85, 1.75)]), .40), V(m[0], h[1], 1.10), 64, key(b, "dr", [(114.9, 5), (115.5, -4), (116.0, -9), (116.25, 8), (116.85, 2)])


scene("duel", 114.9, 116.85, dict(hero=hero_duel, f7=f7), duel_cam, lambda b: (dribble(b, "duel", .6, .7), RB))

# ================================================================== he cuts back (every second capture goes home to g7)
WAY["hook1"] = [(117.2, (8.2, 5.6)), (117.75, (9.1, 8.4)), (118.0, (9.9, 9.3)), (118.22, (10.75, 8.7)), (118.9, (11.1, 5.4))]
scene("cut1", 117.35, 118.85, dict(hero=lambda b: runs(b, "hook1", pitch=20, lean=1.5)),
      lambda b: (V(*(along(b, "hook1")[0] * .75 + np.array([9.6, 8.0]) * .25 + [0, -1.15]), 4.7), V(*(along(b, "hook1")[0] * .75 + np.array([9.6, 8.0]) * .25 + [.01, .05]), 0), 68, -14 + 26 * ramp(b, 117.35, 118.85)), lambda b: (dribble(b, "hook1", .1, .6), RB))

# ================================================================== 3  e7: the knight leaps, he slides through under him
WAY["under"] = [(119.1, (9.6, 4.2)), (119.62, (9.6, 7.0)), (120.0, (9.6, 9.0)), (120.45, (9.6, 10.9)), (120.95, (9.6, 12.7))]
WAY["e7"] = [(119.1, (9.52, 14.2)), (119.55, (9.55, 11.9)), (120.0, (9.6, 9.15)), (120.5, (9.62, 6.3)), (121.0, (9.6, 4.0))]


def hero_under(b):
    p, yaw, d = along(b, "under")
    k = ramp(b, 119.42, 119.68) * (1 - ramp(b, 120.42, 120.72))
    under = low(posed(x=p[0], y=p[1], yaw=0, pitch=-52, sp=-16, hp=4, hy=0, lf=46, la=20, lk=132, lp=62, rf=50, ra=22, rk=136, rp=62, Lf=-22, La=86, Le=16, Rf=-26, Ra=90, Re=14, fist=20), "rook", 9)
    return M.mix(run("rook", d, p, yaw, pitch=22), under, k)


def e7(b):
    p, yaw, d = along(b, "e7")
    u = min(1, max(0, (b - 119.58) / .86))
    q = run("knight", d, p, yaw, pitch=18, arms=1.5)
    k = ramp(b, 119.50, 119.66) * (1 - ramp(b, 120.34, 120.5))
    a, z = dict(pitch=26, sp=6, hp=-22, lf=104, la=8, lk=108, lp=30, rf=88, ra=8, rk=118, rp=30, Lf=62, La=20, Le=96, Rf=88, Ra=20, Re=70), dict(pitch=44, sp=2, hp=-34, lf=56, la=8, lk=116, lp=40, rf=20, ra=10, rk=122, rp=44, Lf=112, La=20, Le=30, Rf=96, Ra=20, Re=44)
    air = posed(kind="knight", x=p[0], y=p[1], yaw=yaw, z=1.0, **blend(a, z, sm(u)))
    R, r = M.mix(q, (air[0], q[1]), k)
    return R, r + V(0, 0, 3.5 * u * (1 - u))


scene("under", 119.25, 120.9, dict(hero=hero_under, e7=e7),
      lambda b: (V(6.10, 9.0 + (along(b, "under")[0][1] - 9.0) * .74 + .15, .60), V(9.6, 9.0 + (along(b, "under")[0][1] - 9.0) * .84 + .06, 1.62), 63, key(b, "ur", [(119.25, -5), (120, 4), (120.9, -2)])),
      lambda b: (V(9.62, along(b, "under")[0][1] + 1.02 + .1 * math.sin(b * 9), RB), RB))

# ================================================================== at the grass: his feet, the light, the turn
WAY["feet"] = [(121.2, (9.0, 5.0)), (121.75, (9.1, 8.0)), (122.0, (9.35, 8.95)), (122.2, (10.0, 9.1)), (122.9, (12.6, 8.4))]
scene("feet", 121.35, 122.8, dict(hero=lambda b: runs(b, "feet", pitch=18, lean=1.6)),
      lambda b: (V(along(b, "feet")[0][0] + .85 * (1 - ramp(b, 121.9, 122.3)) + .55, along(b, "feet")[0][1] + 1.45 - .55 * ramp(b, 121.9, 122.3), .15), V(along(b, "feet")[0][0] + .12, along(b, "feet")[0][1] + .1, .50), 66, -6 + 16 * ramp(b, 121.8, 122.2)),
      lambda b: (dribble(b, "feet", .4, .50), RB))

# ================================================================== 4  d7: the light goes through between his legs
WAY["tunnel"] = [(123.1, (9.35, 2.6)), (123.75, (9.40, 6.2)), (124.0, (9.62, 7.7)), (124.25, (10.35, 9.4)), (124.7, (10.75, 12.2))]


def d7(b):
    k, q = ramp(b, 123.86, 124.0), ramp(b, 124.08, 124.42)
    a = blend(full(pitch=20, sp=14, hp=-24, lf=34, la=33, lk=46, lr=18, rf=34, ra=33, rk=46, rr=18, Lf=10, La=66, Le=34, Rf=10, Ra=66, Re=34, fist=6), full(pitch=30, sp=26, hp=30, lf=40, la=36, lk=36, lr=18, rf=40, ra=36, rk=36, rr=18, Lf=46, La=40, Le=20, Rf=46, Ra=40, Re=20, fist=6), k)
    a = blend(a, full(pitch=66, sp=52, hp=64, lf=66, la=34, lk=22, lr=18, rf=66, ra=34, rk=22, rr=18, Lf=86, La=24, Le=10, Rf=86, Ra=24, Re=10, fist=6), q)
    return posed(**{**a, "kind": "pawn", "x": 9.42, "y": 9.6, "yaw": 180})


def light_tunnel(b):
    if b < 123.80:
        return dribble(b, "tunnel", .2, .7), RB
    y = float(key(b, "lty", [(123.80, along(123.80, "tunnel")[0][1] + .75), (124.0, 9.5), (124.16, 11.2), (124.3, 12.6)]))
    return V(9.42, y, RB + .02), RB


scene("tunnel", 123.2, 124.62, dict(hero=lambda b: runs(b, "tunnel", pitch=20, phase=.4), d7=d7), lambda b: (V(9.50 + .05 * sec(b, 123.2), 11.05, .20), V(9.46 + .30 * ramp(b, 124.0, 124.5), 8.6, .92 + .1 * ramp(b, 124, 124.5)), 70, -5 + 6 * ramp(b, 123.2, 124.5)), light_tunnel)

WAY["cut2"] = [(124.8, (8.1, 4.4)), (125.3, (8.9, 6.9)), (125.5, (9.5, 7.7)), (125.7, (10.3, 7.9)), (126.2, (12.6, 7.2))]
scene("cut2", 124.98, 126.1, dict(hero=lambda b: runs(b, "cut2", pitch=22, lean=1.7)),
      lambda b: (V(9.75 + .55 * ramp(b, 125.3, 126.0), 9.75, .34), V(along(b, "cut2")[0][0] + .05, along(b, "cut2")[0][1], 1.12), 60, 8 - 16 * ramp(b, 125.2, 125.8)), lambda b: (dribble(b, "cut2", 0, .6), RB))

# ================================================================== 5  c7: the step-over; the pawn sits down on the wrong side
WAY["step"] = [(126.3, (9.35, 6.9)), (126.62, (9.42, 7.6)), (126.95, (9.40, 8.1)), (127.05, (9.15, 8.5)), (127.25, (8.55, 9.7)), (127.7, (8.2, 12.2))]


def hero_step(b):
    p, yaw, d = along(b, "step")
    s = dict(pitch=22, sp=16, hp=-34, Lf=10, La=58, Le=50, Rf=10, Ra=58, Re=50)
    c = dict(lf=30, la=20, lk=52, rf=30, ra=20, rk=52, rr=0, lr=0)
    k = [(126.36, full(**s, **c, x=p[0], y=p[1], z=.93)),
         (126.50, full(**{**s, "roll": 10, "st": -14, "Lf": 40, "Rf": -30}, lf=26, la=16, lk=54, rf=64, ra=-8, rk=66, rp=20, x=p[0], y=p[1], z=.95)),
         (126.60, full(**{**s, "roll": 16, "st": -22, "Lf": 46, "Rf": -36}, lf=20, la=18, lk=56, rf=62, ra=46, rk=36, rp=10, rr=20, x=p[0], y=p[1], z=.92)),
         (126.70, full(**{**s, "roll": 4, "st": 4, "Lf": 0, "Rf": 0}, lf=38, la=10, lk=62, rf=16, ra=44, rk=54, rr=20, x=p[0], y=p[1], z=.90)),
         (126.80, full(**{**s, "roll": -12, "st": 20, "Lf": -36, "Rf": 44}, lf=66, la=-8, lk=66, lp=20, rf=14, ra=34, rk=58, x=p[0], y=p[1], z=.92)),
         (126.92, full(**{**s, "roll": -18, "st": 26, "Lf": -40, "Rf": 50}, lf=60, la=50, lk=34, lp=10, lr=20, rf=10, ra=20, rk=60, x=p[0], y=p[1], z=.90)),
         (127.02, full(**{**s, "roll": -14, "st": 10, "pitch": 30}, lf=14, la=44, lk=58, rf=20, ra=6, rk=60, x=p[0], y=p[1], z=.88))]
    q = M.keyed("stepk", b, [(t, {n: v for n, v in a.items() if n not in "xyz"}) for t, a in k], x=p[0], y=p[1], z=float(key(b, "stz", [(t, a["z"]) for t, a in k])))
    q = M.on_ground(q)
    return M.mix(q, runs(b, "step", pitch=26, lean=1.2, phase=.3), ramp(b, 127.0, 127.12))


def c7(b):
    k = [(126.36, full(**{**GUARD, "yaw": 180, "la": 24, "ra": 24}, x=9.45, y=9.75)), (126.62, full(**{**GUARD, "yaw": 176, "roll": -20, "la": 34, "ra": 8, "lk": 78, "sr": -10, "La": 70, "Ra": 80}, x=9.85, y=9.72)),
         (126.92, full(**{**GUARD, "yaw": 186, "roll": 22, "ra": 38, "la": 6, "rk": 84, "sr": 12, "La": 90, "Ra": 60}, x=9.75, y=9.70)),
         (127.12, full(yaw=196, pitch=-24, roll=22, sp=20, hp=10, lf=70, la=20, lk=40, rf=60, ra=24, rk=70, Lf=30, La=110, Le=20, Rf=-10, Ra=100, Re=20, fist=6, x=9.95, y=9.72)),
         (127.34, full(yaw=204, pitch=-44, roll=10, sp=34, hp=14, lf=88, la=22, lk=36, rf=80, ra=22, rk=50, Lf=-30, La=60, Le=16, Rf=-40, Ra=60, Re=16, fist=6, x=10.05, y=9.85)),
         (127.7, full(yaw=206, pitch=-46, roll=6, sp=38, hp=4, hy=-40, lf=92, la=24, lk=50, rf=86, ra=22, rk=62, Lf=-40, La=50, Le=14, Rf=-46, Ra=50, Re=14, fist=6, x=10.08, y=9.9))]
    return M.on_ground(M.keyed("c7k", b, k, kind="pawn_barrel", z=.8), kind="pawn_barrel")


def light_step(b):
    p = along(b, "step")[0]
    a = V(9.42, 8.32, RB) if b < 126.62 else V(9.40, 8.62, RB)
    k = ramp(b, 126.96, 127.08)
    return (V(9.42 + .02 * math.sin(b * 20), p[1] + .62, RB)) * (1 - k) + dribble(b, "step", .5, .6) * k, RB


scene("step", 126.42, 127.62, dict(hero=hero_step, c7=c7), lambda b: (V(8.10 - .15 * ramp(b, 126.9, 127.5), 11.75, .40), V(9.52 - .55 * ramp(b, 126.98, 127.5), 8.4, 1.10), 47, 6 - 10 * ramp(b, 126.5, 127.4)), light_step)

WAY["cut3"] = [(127.8, (9.9, 3.4)), (128.3, (9.4, 6.2)), (128.5, (8.8, 7.2)), (128.7, (8.55, 8.3)), (129.2, (9.2, 11.4))]
scene("cut3", 127.92, 129.1, dict(hero=lambda b: runs(b, "cut3", pitch=24, lean=1.5)),
      lambda b: (V(along(b, "cut3")[0][0] * .6 + 9.2 * .4 + .30, along(b, "cut3")[0][1] - 1.95, .40), V(along(b, "cut3")[0][0] * .8 + 9.4 * .2, along(b, "cut3")[0][1] + 2.6, 1.52), 78, -8 + 14 * ramp(b, 128.2, 128.8)), lambda b: (dribble(b, "cut3", .6, .6), RB))

# ================================================================== 6  b7: the bishop comes sliding in on the diagonal, he spins round him
WAY["b7"] = [(129.2, (4.9, 4.4)), (129.55, (7.0, 6.35)), (129.80, (8.35, 7.60)), (130.0, (9.35, 8.52)), (130.25, (10.45, 9.55)), (130.7, (11.6, 10.6))]
WAY["spinout"] = [(130.2, (10.05, 7.55)), (130.40, (10.05, 8.6)), (130.75, (9.75, 10.9))]


def hero_spin(b):
    m = M.take("78_13", 60, "rook")
    t = float(key(b, "spt", [(129.40, .0), (129.62, .20), (129.80, .38), (129.98, .54), (130.12, .72), (130.28, .98), (130.5, 1.40)]))
    R, r = M.sample(m, t)
    o, Z = M.sample(m, 0)[1], M.rz(-M.heading(m, 1.05, 1.40))
    R = R.copy()
    R[0] = Z @ R[0]
    q = Z @ (r - o)
    r = V(8.90 + q[0], 4.95 + q[1] * 1.0, r[2])
    R, r = M.stretch((R, r), M.group(legs=1.10, arms=1.45, spine=1.1, head=1.0))
    R, r = M.bend((R, r), NECK, pitch=-14)
    p, yaw, d = along(b, "spinout")
    return M.mix((R, r), run("rook", d, p, yaw, pitch=22, phase=.45), ramp(b, 130.22, 130.36))


def b7(b):
    p, yaw, d = along(b, "b7")
    return M.mix(run("bishop", d, p, yaw, pitch=26), low(posed(kind="bishop", x=p[0], y=p[1], yaw=yaw + 10, **SLIDE), "bishop", 9), ramp(b, 129.52, 129.70))


def light_spin(b):
    p, y = hero_spin(b)[1], along(b, "spinout")
    a = key(b, "lsa", [(129.4, 10), (129.7, -60), (129.95, -170), (130.2, -300), (130.35, -360)])
    q = V(p[0] - .52 * math.sin(math.radians(a)), p[1] + .52 * math.cos(math.radians(a)), RB)
    k = ramp(b, 130.26, 130.4)
    return q * (1 - k) + dribble(b, "spinout", .2, .7) * k, RB


scene("spin", 129.42, 130.66, dict(hero=hero_spin, b7=b7), lambda b: (V(9.62, key(b, "spy", [(129.42, 9.6), (129.8, 10.75), (130.1, 11.05), (130.66, 11.8)]), .46), V(.35 * 9.6 + .65 * hero_spin(b)[1][0], hero_spin(b)[1][1], key(b, "spz", [(129.42, 1.05), (130.1, 1.08), (130.66, 1.35)])), key(b, "spf", [(129.42, 58), (129.9, 54), (130.66, 72)]),
                                                                 key(b, "spr", [(129.42, 7), (129.9, -5), (130.2, -9), (130.66, 7)])), light_spin)

WAY["cut4"] = [(130.8, (9.6, 2.4)), (131.3, (9.6, 5.2)), (131.5, (9.6, 6.4)), (132.2, (9.6, 10.8))]
scene("cut4", 130.94, 132.12, dict(hero=lambda b: runs(b, "cut4", pitch=24, phase=.2)),
      lambda b: (V(12.35, along(b, "cut4")[0][1] + .15 + .55 * ramp(b, 131, 132.1), .55), V(9.6, along(b, "cut4")[0][1] + .30, 1.12), 58, -9 + 5 * ramp(b, 131, 132)), lambda b: (dribble(b, "cut4", .1, .7), RB))

# ================================================================== 7  a7: the light goes over his head, he goes past him
WAY["lob"] = [(132.3, (9.55, 5.0)), (132.72, (9.50, 7.1)), (133.0, (8.95, 8.5)), (133.25, (8.72, 10.0)), (133.5, (9.25, 11.5)), (133.75, (9.5, 12.9))]
WAY["a7"] = [(132.3, (9.62, 10.6)), (132.65, (9.62, 9.25)), (133.0, (9.62, 8.95)), (133.7, (9.62, 8.85))]


def hero_lob(b):
    p, yaw, d = along(b, "lob")
    q = run("rook", d, p, yaw, pitch=20, phase=.5)
    flick = posed(x=p[0], y=p[1], yaw=yaw, pitch=-12, sp=6, hp=-24, st=-16, lf=2, la=8, lk=16, rf=82, ra=4, rk=44, rp=-8, Lf=54, La=54, Le=40, Rf=-44, Ra=56, Re=30)
    q = M.mix(q, flick, ramp(b, 132.52, 132.66) * (1 - ramp(b, 132.80, 132.94)))
    look = ramp(b, 132.8, 132.95) * (1 - ramp(b, 133.4, 133.55))
    return M.bend(q, NECK, pitch=-24 * look)


def a7(b):
    p, yaw, d = along(b, "a7")
    q = run("pawn_tall", d, p, 180, pitch=16)
    look = blend(full(**GUARD), full(pitch=-10, sp=-18, hp=-64, lf=16, la=20, lk=34, rf=20, ra=20, rk=40, Lf=130, La=30, Le=24, Rf=120, Ra=34, Re=24, fist=6), ramp(b, 132.74, 132.96))
    fall = full(pitch=-62, sp=8, hp=-30, lf=54, la=20, lk=60, rf=46, ra=22, rk=72, Lf=60, La=80, Le=20, Rf=50, Ra=86, Re=20, fist=6)
    a = blend(look, fall, ramp(b, 133.06, 133.40))
    s = posed(**{**a, "kind": "pawn_tall", "x": p[0], "y": p[1], "yaw": 180})
    return M.mix(q, s, ramp(b, 132.56, 132.74))


def light_lob(b):
    if b < 132.62:
        return dribble(b, "lob", .3, .55), RB
    u = min(1.0, (b - 132.62) / .86)
    s0 = dribble(132.62, "lob", .3, .55)
    e = V(9.35, 11.95, .55)
    q = s0 + (e - s0) * u + V(0, 0, 4 * 2.75 * u * (1 - u))
    k = ramp(b, 133.48, 133.6)
    return q * (1 - k) + dribble(b, "lob", .4, .7) * k, RB


scene("lob", 132.42, 133.66, dict(hero=hero_lob, a7=a7), lambda b: (V(5.75, 8.25 + 2.3 * ramp(b, 132.6, 133.7), .50), V(9.4, key(b, "loy", [(132.42, 7.6), (132.75, 8.1), (133.0, 8.7), (133.66, 10.7)]), key(b, "loz", [(132.42, 1.35), (132.95, 1.78), (133.66, 1.30)])), 66, -5 + 8 * ramp(b, 132.5, 133.6)), light_lob)

WAY["cut5"] = [(133.8, (10.6, 3.2)), (134.25, (9.9, 5.9)), (134.5, (9.35, 7.2)), (134.75, (9.5, 8.6)), (135.2, (9.75, 11.3))]
scene("cut5", 133.92, 135.1, dict(hero=lambda b: runs(b, "cut5", pitch=24, lean=1.4, phase=.3)),
      lambda b: (V(9.62, along(b, "cut5")[0][1] + key(b, "c5", [(133.92, 3.4), (134.6, 2.2), (135.1, 1.25)]), .26), V(along(b, "cut5")[0][0], along(b, "cut5")[0][1], 1.18), 74, 9 - 14 * ramp(b, 134.2, 134.9)), lambda b: (dribble(b, "cut5", .5, .55), RB))

HOPS = [(112.85, 113.35), (116.85, 117.35), (118.85, 119.25), (120.9, 121.35), (122.8, 123.2), (124.62, 124.98), (126.1, 126.42), (127.62, 127.92), (129.1, 129.42), (130.66, 130.94), (132.12, 132.42), (133.66, 133.92), (135.1, 135.5)]
for i_, (a_, z_) in enumerate(HOPS):
    scene(f"king{i_}", a_, z_, dict(king=keeper), keep_cam(i_))


# ================================================================== one left.  h7 on one side, the keeper on the other
def h7_wait(b):
    k = ramp(b, 136.6, 137.2)
    return posed(kind="pawn_lank", x=9.45, y=13.0, yaw=180, **{**blend(WALL, GUARD, .25 + .75 * k), "hp": -10, "fist": 90 - 60 * k})


scene("left", 135.5, 137.3, dict(h7=h7_wait, king=lambda b: posed(kind="king", x=10.15, y=15.5, yaw=180, **{**GUARD, "La": 70, "Ra": 70, "lf": 34, "rf": 34, "lk": 44, "rk": 44})),
      lambda b: (V(9.12, 10.55 + .35 * ramp(b, 135.5, 137.3), .55), V(9.62, 13.4, 1.46), 54 - 3 * ramp(b, 135.5, 137.3), -4 + 3 * ramp(b, 135.5, 137.3)))

WAY["grab"] = [(137.2, (9.2, 6.6)), (137.7, (9.4, 9.4)), (138.0, (9.5, 10.7)), (138.5, (9.5, 12.0)), (139.1, (9.5, 12.9))]


def hero_grab(b):
    """he drags the pawn along"""
    p, yaw, d = along(b, "grab")
    q = run("rook", d, p, yaw, pitch=24, phase=.2)
    k = ramp(b, 137.72, 137.95)
    q = M.lean(q, 8 * k, -13 * k, foot=False)
    return M.bend(q, SPINE, roll=-10 * k, twist=16 * k)


def h7_grab(b):
    """he hangs on his left side, both arms round him"""
    h = hero_grab(b)
    p = h[1]
    k = [(137.2, full(**{**GUARD, "yaw": 175}, x=8.1, y=11.6, z=.82)), (137.55, full(yaw=140, pitch=22, sp=20, hp=-20, lf=60, la=10, lk=70, rf=-20, ra=10, rk=40, rp=30, Lf=60, La=50, Le=30, Rf=70, Ra=50, Re=30, x=8.35, y=10.6, z=.84)),
         (137.75, full(yaw=-48, pitch=26, sp=14, hp=4, hy=-20, lf=20, la=20, lk=50, rf=-20, ra=16, rk=40, rp=30, Lf=74, La=6, Le=36, Rf=78, Ra=4, Re=30, x=9.0, y=9.95, z=.92))]
    q = M.keyed("h7g", b, k, kind="pawn_lank")
    drag = posed(kind="pawn_lank", yaw=-42, pitch=34, sp=12, hp=-6, hy=-24, lf=-8, la=16, lk=30, lp=40, rf=-34, ra=14, rk=26, rp=44, Lf=78, La=2, Le=40, Rf=84, Ra=0, Re=34, fist=70, x=p[0] - .47, y=p[1] - .24, z=.90)
    return M.mix(q, drag, ramp(b, 137.72, 137.86))


scene("grab", 137.3, 139.0, dict(hero=hero_grab, h7=h7_grab), lambda b: (V(9.95 + .1 * sec(b, 137.3), hero_grab(b)[1][1] + key(b, "gry", [(137.3, 3.0), (137.8, 2.2), (139, 1.95)]), .48), V(hero_grab(b)[1][0] - .16, hero_grab(b)[1][1], 1.14), 64, key(b, "grr", [(137.3, -4), (137.8, 8), (139, 3)])),
      lambda b: (dribble(b, "grab", .2, .7, .06), RB))


def hero_held(b):
    """held on both sides.  He looks down; then up, and lifts the light with his foot"""
    k, u = ramp(b, 139.72, 139.86), ramp(b, 139.98, 140.10) * (1 - ramp(b, 140.2, 140.34))
    w = math.sin(b * 23) * (1 - k)
    a = full(yaw=0, pitch=16 - 12 * k, roll=2.5 * w, sp=18 - 22 * k, hp=26 - 62 * k, lf=10, la=16, lk=20, rf=8 + 40 * u, ra=16 - 10 * u, rk=22 + 30 * u, rp=-10 * u, Lf=-30, La=56, Le=30, Rf=-30, Ra=56, Re=30, fist=95)
    return posed(x=9.55, y=13.2, **a)


def h7_held(b):
    return posed(kind="pawn_lank", yaw=-62, pitch=24, sp=16, hp=-10, hy=-16, lf=30, la=20, lk=52, rf=-22, ra=16, rk=34, rp=30, Lf=74, La=4, Le=44, Rf=80, Ra=0, Re=30, fist=80, x=8.98 + .02 * math.sin(b * 23), y=12.98)


def king_held(b):
    k = ramp(b, 139.0, 139.3)
    return posed(kind="king", yaw=70, pitch=30, sp=20, hp=-4, hy=14, lf=-24, la=16, lk=30, lp=30, rf=34, ra=20, rk=50, Lf=64, La=10, Le=36, Rf=58, Ra=8, Re=48, fist=60, x=11.0 - .60 * k + .02 * math.sin(b * 21), y=13.10)


LIFT = [(140.02, (9.60, 13.72, RB)), (140.12, (9.60, 13.85, .9)), (140.3, (9.62, 13.95, 2.7)), (140.6, (9.66, 14.0, 5.4)), (140.95, (9.70, 14.0, 7.0))]
scene("held", 139.0, 140.5, dict(hero=hero_held, h7=h7_held, king=king_held), lambda b: (V(9.62, 15.75 - .35 * ramp(b, 139, 140.4), .62), V(9.58, 13.2, 1.22 + .30 * ramp(b, 140.1, 140.5)), 58, 5 - 8 * ramp(b, 139, 140.4)),
      lambda b: (np.asarray(key(b, "lift", LIFT)), RB))

# ================================================================== he goes up; the bass dies
OFF = V(8.95, 13.1, 0)
BALL1 = V(9.72, 13.75, 2.42)                            # where the left leg meets the light
AIR = [
    (140.45, full(yaw=0, pitch=22, sp=18, hp=-40, lf=34, la=10, lk=70, rf=30, ra=10, rk=74, Lf=-58, La=28, Le=34, Rf=-54, Ra=30, Re=34, x=.55, y=.08, z=.80)),
    (140.72, full(yaw=-14, pitch=2, sp=-6, st=8, hp=-34, hy=-10, lf=88, la=-6, lk=98, lp=20, rf=-24, ra=4, rk=14, rp=48, Lf=40, La=70, Le=50, Rf=58, Ra=60, Re=60, x=.42, y=.10, z=1.28)),
    (141.05, full(yaw=-44, pitch=-20, sp=-10, st=14, hp=-22, hy=-10, lf=54, la=10, lk=84, lp=30, rf=-26, ra=8, rr=8, rk=58, rp=50, Lf=10, La=84, Le=40, Rf=30, Ra=76, Re=50, x=.18, y=.14, z=1.72)),
    (141.55, full(yaw=-66, pitch=-48, roll=-4, sp=-12, st=24, hp=12, hy=-6, lf=-12, la=12, lk=96, lp=44, rf=8, ra=16, rr=14, rk=70, rp=46, Lf=30, La=94, Le=22, Rf=-14, Ra=84, Re=34, x=.04, y=.18, z=1.86)),
    (141.84, full(yaw=-70, pitch=-54, roll=-6, sp=-14, st=30, hp=18, hy=-6, lf=-18, la=12, lk=104, lp=46, rf=14, ra=16, rr=14, rk=76, rp=46, Lf=34, La=98, Le=18, Rf=-20, Ra=86, Re=30, x=.02, y=.20, z=1.88)),
    (142.0, full(yaw=-84, pitch=-62, roll=-8, sp=12, st=-6, hp=30, lf=48, la=2, lk=2, lp=44, rf=-24, ra=18, rr=18, rk=100, rp=46, Lf=30, La=96, Le=14, Rf=-34, Ra=84, Re=26, x=.0, y=.22, z=1.88)),
    (142.12, full(yaw=-86, pitch=-64, roll=-10, sp=14, st=-8, hp=30, lf=54, la=2, lk=4, lp=44, rf=-26, ra=20, rr=18, rk=104, rp=46, Lf=30, La=96, Le=16, Rf=-36, Ra=85, Re=28, x=-.05, y=.22, z=1.88)),
    (142.55, full(yaw=-46, pitch=-30, roll=-34, sp=0, sr=-6, st=24, hp=22, hy=14, lf=30, la=8, lk=52, lp=36, rf=-30, ra=40, rr=10, rk=100, rp=46, Lf=30, La=84, Le=30, Rf=-40, Ra=92, Re=26, x=-.04, y=.30, z=1.84)),
    (142.92, full(yaw=-20, pitch=-14, roll=-46, sp=-14, sr=-10, st=30, hp=24, hy=6, hr=10, lf=8, la=4, lk=58, lp=40, rf=-26, ra=70, rk=106, rp=50, Lf=26, La=70, Le=40, Rf=-66, Ra=84, Re=34, x=-.06, y=.36, z=1.76)),
    (143.13, full(yaw=-16, pitch=-12, roll=-50, sp=-18, sr=-10, st=36, hp=26, hy=4, hr=12, lf=4, la=4, lk=62, lp=40, rf=-34, ra=76, rk=116, rp=50, Lf=26, La=68, Le=42, Rf=-70, Ra=82, Re=36, x=-.07, y=.38, z=1.74)),
    (143.25, full(yaw=-2, pitch=0, roll=-60, sp=10, sr=4, st=-16, hp=22, hy=-4, hr=16, lf=-24, la=2, lk=60, lp=36, rf=62, ra=18, rk=6, rp=50, Lf=-14, La=66, Le=40, Rf=-58, Ra=74, Re=40, x=-.08, y=.40, z=1.68)),
    (143.42, full(yaw=26, pitch=14, roll=-62, sp=20, sr=6, st=-30, hp=10, hy=-10, hr=10, lf=-34, la=0, lk=66, lp=36, rf=98, ra=16, rk=16, rp=46, Lf=-40, La=70, Le=40, Rf=-40, Ra=60, Re=50, x=-.10, y=.44, z=1.58)),
    (143.80, full(yaw=60, pitch=20, roll=-54, sp=24, st=-20, hy=-10, lf=-10, la=6, lk=60, lp=30, rf=70, ra=16, rk=50, rp=30, Lf=-20, La=76, Le=40, Rf=10, Ra=70, Re=50, x=-.12, y=.52, z=1.15))]


def hero_air(b):
    for g in (PL.GUN1, PL.GUN2):                        # two pictures of contact
        if g - .012 <= b < g + .10:
            b = g
    if b >= PL.GUN2 + .10:
        b = PL.GUN2 + (b - PL.GUN2 - .10) * .62 + .10
    R, r = M.keyed("air", b, AIR)
    return R, r + OFF


def foot(b, side):
    q, F = M.fk(*hero_air(b))
    f = .35 * q[J[side + "Foot"]] + .65 * q[J[side + "ToeBase"]]
    return f, F[J[side + "Foot"]]


def contact(side):
    f, F = foot(PL.GUN1 if side == "Left" else PL.GUN2, side)
    return f + F @ V(0, .03, .06) + V(-.02, .13, .02)


def leg(b, side):
    """hip and sole of a leg: here the gun lies"""
    q, _ = M.fk(*hero_air(b))
    return q[J[side + "UpLeg"]], q[J[side + "ToeBase"]]


def h7_air(b):
    """the last man: he has lost his grip, the first shot takes him"""
    k = [(140.45, full(yaw=-62, pitch=20, sp=10, hp=-40, lf=30, la=20, lk=52, rf=-22, ra=16, rk=34, rp=30, Lf=110, La=10, Le=30, Rf=116, Ra=8, Re=20, x=8.30, y=12.90, z=.80)), (140.72, full(yaw=-70, pitch=30, sp=14, hp=-50, lf=40, la=20, lk=60, rf=-16, ra=16, rk=40, rp=30, Lf=130, La=12, Le=24, Rf=134, Ra=10, Re=16, x=8.42, y=13.55, z=.74)),
         (141.2, full(yaw=-80, pitch=4, sp=-6, hp=-46, lf=20, la=16, lk=40, rf=-10, ra=16, rk=30, rp=20, Lf=150, La=14, Le=16, Rf=154, Ra=14, Re=10, x=9.95, y=14.35, z=.86)),
         (141.85, full(yaw=122, pitch=-2, sp=-4, hp=-30, lf=30, la=18, lk=60, rf=6, ra=16, rk=50, rp=30, Lf=120, La=30, Le=40, Rf=124, Ra=30, Re=36, x=10.22, y=14.6, z=1.06)),
         (142.06, full(yaw=122, pitch=-10, sp=-10, hp=-34, lf=26, la=22, lk=60, rf=10, ra=20, rk=56, rp=30, Lf=110, La=50, Le=40, Rf=110, Ra=50, Re=36, x=10.25, y=14.65, z=1.12)),
         (142.22, full(yaw=126, pitch=-44, sp=-26, hp=-50, lf=50, la=26, lk=50, rf=40, ra=26, rk=40, rp=30, Lf=90, La=90, Le=10, Rf=90, Ra=90, Re=10, x=10.62, y=14.95, z=1.16)),
         (142.7, full(yaw=130, pitch=-78, sp=-16, hp=-34, lf=60, la=26, lk=50, rf=50, ra=26, rk=40, rp=30, Lf=110, La=100, Le=10, Rf=110, Ra=100, Re=10, x=11.5, y=15.5, z=.78)),
         (143.3, full(yaw=130, pitch=-92, sp=0, hp=-6, lf=20, la=20, lk=30, rf=16, ra=20, rk=26, rp=30, Lf=120, La=80, Le=10, Rf=120, Ra=80, Re=10, x=12.5, y=16.1, z=.24))]
    return low(M.keyed("h7a", b, k, kind="pawn_lank"), "pawn_lank")


def king_air(b):
    """31...Kg8: he throws himself at the first shot"""
    k = [(140.45, full(yaw=70, pitch=10, sp=6, hp=-40, lf=-20, la=16, lk=30, lp=20, rf=30, ra=20, rk=50, Lf=110, La=20, Le=20, Rf=100, Ra=20, Re=30, x=10.6, y=13.4, z=1.0)),
         (141.35, full(**{**GUARD, "yaw": 178}, x=10.2, y=18.4, z=.80)), (141.95, full(**{**GUARD, "yaw": 178, "lf": 60, "rf": 60, "lk": 84, "rk": 84}, x=10.2, y=18.45, z=.70)),
         (142.15, full(yaw=182, pitch=22, roll=-30, sp=14, sr=-14, hp=-24, hy=16, lf=64, la=30, lr=10, lk=92, lp=10, rf=20, ra=30, rk=30, rp=30, Lf=96, La=50, Le=60, Rf=80, Ra=40, Re=60, fist=5, x=10.45, y=18.45, z=.76)),
         (142.45, full(yaw=186, pitch=10, roll=-62, sp=4, sr=-14, hp=-14, hy=20, lf=30, la=12, lk=60, lp=44, rf=-4, ra=18, rk=10, rp=50, Lf=146, La=44, Le=14, Rf=138, Ra=30, Re=28, fist=5, x=10.95, y=18.5, z=1.22)),
         (143.10, full(yaw=188, pitch=4, roll=-80, sp=-6, sr=-12, hp=-12, hy=20, lf=6, la=6, lk=44, lp=50, rf=-10, ra=16, rk=14, rp=50, Lf=164, La=30, Le=6, Rf=156, Ra=26, Re=10, fist=5, x=11.55, y=18.55, z=1.42)),
         (143.38, full(yaw=187, pitch=4, roll=-84, sp=-10, sr=-4, st=-8, hp=-18, hy=-20, lf=10, la=8, lk=52, lp=50, rf=-14, ra=22, rk=26, rp=50, Lf=156, La=36, Le=14, Rf=110, Ra=70, Re=10, fist=5, x=10.85, y=18.55, z=1.40)),
         (143.66, full(yaw=182, pitch=2, roll=-84, sp=-26, sr=16, st=-36, hp=-36, hy=-62, lf=28, la=12, lk=78, lp=50, rf=-24, ra=36, rk=40, rp=50, Lf=110, La=60, Le=40, Rf=10, Ra=156, Re=4, fist=5, x=10.95, y=18.55, z=1.16)),
         (144.10, full(yaw=180, pitch=6, roll=-88, sp=-18, sr=8, st=-24, hp=-24, hy=-62, lf=30, la=10, lk=66, lp=40, rf=0, ra=20, rk=34, rp=40, Lf=90, La=50, Le=40, Rf=24, Ra=140, Re=16, fist=5, x=11.0, y=18.55, z=.34))]
    R, r = M.keyed("kg", b, k, kind="king")
    if shot_at(b) == "inside":                          # the upper hand goes for the light, in front of the lens; it is a finger short
        r = r + V(-1.95, .62, -.42)
        e, t, f, ro = CAMS["inside"](b)
        c = Cam_(e, t, f, ro)
        q = c.px([light_air(b)[0]])[0]
        off = key(b, "gl", [(143.36, 330), (143.50, 215), (143.60, 170), (143.70, 230), (143.85, 420)])
        x, y = q[0][0] - off, q[0][1] + key(b, "gy", [(143.36, 420), (143.52, 120), (143.62, 60), (143.80, 260)])
        v = c.fw + c.rt * ((x - c.cx) / c.f) - c.up * ((y - c.cy) / c.f)
        R, r = M.reach((R, r), "RightHand", c.eye + v * .78, pole=(-.2, .3, 1.0), k=.96, kind="king")
    return R, r


CORNER = V(GX - GW / 2 + .42, GY, GH - .30)             # the top left corner


def light_air(b):
    c1, c2 = contact("Left"), contact("Right")
    if b < 140.95:
        return np.asarray(key(b, "lift", LIFT)), RB
    if b < PL.GUN1:
        return np.asarray(key(b, "l1", [(140.95, (c1[0] + .02, c1[1] + .1, 5.6)), (141.4, (c1[0] + .01, c1[1] + .03, 4.0)), (142.0, c1)])), RB
    if b < 142.10:
        return c1, RB
    hit = V(10.19, 14.47, 2.02)                         # the head of h7
    if b < 142.16:
        return c1 + (hit - c1) * ((b - 142.10) / .06), RB
    if b < PL.GUN2:
        return np.asarray(key(b, "l2", [(142.16, hit), (142.32, (10.05, 14.45, 2.75)), (142.7, (9.95, 14.45, 2.95)), (143.05, (c2[0] + .05, c2[1] + .12, c2[2] + .42)), (143.25, c2)])), RB
    if b < 143.32:
        return c2, RB
    if b < PL.NET:
        x = ((b - 143.32) / (PL.NET - 143.32)) ** .92
        return c2 + (CORNER - c2) * x + V(.30 * x * (1 - x), 0, .8 * x * (1 - x)), RB
    d = (b - PL.NET) * P.BEAT * .5
    out = .62 * (1 - math.exp(-d / .06)) * (1 - .3 * sm((d - .3) / .5))
    return CORNER + V(-.06 * out, .25 + out, .05 * out - .5 * max(0, d - .30) ** 2), RB


scene("up", 140.5, 141.0, dict(hero=hero_air, h7=h7_air, king=king_air), lambda b: (V(9.75, 10.55 + .15 * sec(b, 140.5), .30), V(9.40, 13.4, 1.55 + 1.05 * ramp(b, 140.5, 141)), 66, -6 + 10 * ramp(b, 140.5, 141)), light_air)
scene("silence", 141.0, 141.36, {}, lambda b: (V(9.6, 5, 1), V(9.6, 10, 1), 50, 0))
scene("drum", 141.36, 141.74, {}, lambda b: (V(1.25 - .12 * ramp(b, 141.36, 141.74), .30, -.02), V(0, .30, -.045), 26, 34 - 8 * ramp(b, 141.36, 141.74)))              # six pawns ran into him: six cartridges
scene("gun1", 141.74, 142.36, dict(hero=hero_air, h7=h7_air, king=king_air), lambda b: (V(9.55 - .12 * ramp(b, 141.4, 142.3), 10.25 + .15 * ramp(b, 141.4, 142.3), 1.02), V(9.16, 13.8, 1.90), 57 - 2 * ramp(b, 141.4, 142.0), 9 - 7 * ramp(b, 141.5, 142.3)), light_air)
scene("dive", 142.36, 142.76, dict(king=king_air), lambda b: (V(10.35, 14.9, .72), V(11.05, 18.5, 1.12), 58, -6 + 5 * ramp(b, 142.36, 142.76)), light_air)


def light_turn(b):
    """between us and him, down to his foot"""
    c = light_air(b)[0]
    if b >= PL.GUN2:
        return c, RB
    k = sm((b - 142.95) / .30)
    q = np.asarray(key(b, "lt", [(142.45, (9.60, 14.7, 3.02)), (142.92, (9.58, 14.75, 2.52)), (143.2, (9.60, 14.75, 2.12))]))
    return q * (1 - k) + c * k, RB * 1.15


scene("turn", 142.76, 143.355, dict(hero=hero_air), lambda b: (V(9.40, 16.70 - .25 * ramp(b, 142.7, 143.3), .92), V(9.17, 13.5, 1.90), 60 - 1 * ramp(b, 142.7, 143.3), -11 + 5 * ramp(b, 142.7, 143.3)), light_turn)


def inside_cam(b):
    j = math.exp(-max(0, b - PL.NET) * P.BEAT / .10) * (b >= PL.NET)
    e = key(b, "c5e", [(143.355, (9.85, 20.95, 1.70)), (143.70, (9.65, 21.05, 1.62)), (143.99, (8.9, 21.3, 1.6)), (144.02, (7.9, 22.9, 1.0)), (144.5, (8.3, 23.4, .95))])
    t = key(b, "c5t", [(143.355, (9.62, 15.0, 1.80)), (143.62, (9.2, 15.8, 1.85)), (143.82, (7.9, 17.6, 2.02)), (143.99, (6.75, 18.8, 2.05)), (144.02, (6.7, 20.6, 1.75)), (144.5, (6.6, 20.6, 1.70))])
    w = V(math.sin(b * 190), 0, math.cos(b * 163)) * .07 * j
    return e + w, t + w, key(b, "c5f", [(143.355, 68), (143.99, 74), (144.02, 58), (144.5, 52)]), key(b, "c5r", [(143.355, 8), (143.7, 3), (143.99, -5), (144.02, -5), (144.5, -1)])


scene("inside", 143.355, 144.45, dict(hero=hero_air, king=king_air, h7=h7_air), inside_cam, light_air)
def light_ropes(b):
    return light_air(144.45 + (b - 144.45) * .35)[0], RB


def ropes_cam(b):
    """behind the net, straight at the light that hangs in it"""
    p = light_ropes(b)[0]
    k = ramp(b, 144.45, 145.2)
    return p + V(.16 - .10 * k, 1.34 - .10 * k, .04), p + V(.0, 0, -.01), 48 - 3 * k, -9 + 7 * k


scene("ropes", 144.45, 145.2, {}, ropes_cam, light_ropes)


def hero_knees(b):
    """on his knees, sliding; he lands bent, then the chest goes up and the head back"""
    t = sec(b, 145.2)
    k = sm((t - .02) / .20)
    return posed(**{**blend(dict(yaw=0, pitch=22, sp=24, hp=-6, lf=34, la=17, lk=104, lp=62, rf=38, ra=21, rk=108, rp=62, Lf=-60, La=24, Le=30, Rf=-64, Ra=28, Re=26, fist=95), KNEES, k), "hr": 2.5 * math.sin(t * 9) * k}, x=9.2, y=14.6 + 2.0 * (1 - math.exp(-max(0, t) / .20)))


def knees_cam(b):
    h = hero_knees(b)[1]
    k = ramp(b, 145.2, 145.9)
    return V(h[0] + 1.15 - .45 * k, h[1] + 2.35 - 1.05 * k, .30 + .30 * k), V(h[0] + .02, h[1] - .10 * k, 1.12 + .42 * k), 60, 8 - 5 * k


scene("knees", 145.2, 146, dict(hero=hero_knees), knees_cam)


# ================================================================== smoke from both legs; eight men on the grass
def hero_smoke(b):
    s = math.sin(b * .8)
    return posed(x=9.6, y=13.4, yaw=8, pitch=2, sp=4 + s, hp=10 - s, hy=-6, hr=4, lf=4, la=14, lk=5, lr=10, rf=-6, ra=15, rk=8, rr=14, Lf=4, La=22 + s, Le=22, Rf=-4, Ra=23 + s, Re=26, fist=70)


scene("smoke", 150, 155, dict(hero=hero_smoke), lambda b: (V(10.35 - .28 * sec(b, 150), 16.55 - .10 * sec(b, 150), .34), V(9.62, 13.4, 1.50), 56 - 2 * ramp(b, 150, 155), 5 - 5 * ramp(b, 150, 155)))


ORDER = ["g7", "f7", "e7", "d7", "c7", "b7", "a7", "h7"]                                       # as he beat them
_beaten = {}


def fallen(n):
    """they lie in one line along the way he ran, in the order in which he beat them; every one in his own way"""
    k = ORDER.index(n)

    def f(b):
        if n not in _beaten:
            import poses
            import squad
            _beaten[n] = poses.beaten(squad.player(n), yaw=(8, -14, 20, -10, 12, 160, -18, 0)[k], at=(9.6 + (.16, -.22, .18, -.12, .20, -.16, .14, 0)[k], 1.6 + 1.78 * k))[:2]
        return _beaten[n]
    return f


WAY["leave"] = [(154.5, (9.6, 14.6)), (155.0, (9.6, 14.9)), (158.6, (9.6, 17.6)), (161.5, (9.6, 19.0))]


def walk(b, name="leave"):
    p, yaw, d = along(b, name)
    return run("rook", d, p, yaw, take="141_03", t0=1.05, period=.62, pitch=2, legs=.62, arms=.7, stride=.62)


def above_cam(b):
    """along the line, man after man, up to him"""
    y = float(key(b, "aby", [(155.0, 1.9), (155.25, 2.5), (157.55, 13.6), (158.0, 15.0), (158.6, 16.6)]))
    z = float(key(b, "abz", [(155.0, 5.2), (155.6, 6.3), (157.4, 6.3), (158.6, 7.4)]))
    return V(9.6, y - 1.0, z), V(9.6, y, 0), 62, float(key(b, "abr", [(155.0, -12), (156.6, 4), (158.6, 0)]))


scene("above", 155, 158.6, {**{n: fallen(n) for n in PL.MEN}, "hero": walk}, above_cam)


def hero_away(b):
    return hero_stand(b - 161.5 + 76)


scene("away", 158.6, 161.6, dict(hero=hero_away), lambda b: hook_cam(b - 161.5), lambda b: (V(9.98, 5.62, RB), RB))
SHOTS.sort(key=lambda x: x[1])


# ================================================================== eyes and hands
GUNS = dict(gun1=("Left", 141.92, 142.22, PL.GUN1), turn=("Right", 143.10, 143.36, PL.GUN2))          # leg, from, to, shot


def gun(b, shot, cam):
    """the leg that is a pistol now -> (leg, M 3 x 4, hammer, drum) or None.  Barrel from the hip to the sole, the drum towards the camera"""
    if shot not in GUNS or not GUNS[shot][1] <= b < GUNS[shot][2]:
        return None
    side, a, z, fire = GUNS[shot]
    h, s = leg(b, side)
    d = s - h
    L = np.linalg.norm(d)
    d = d / L
    x = -cam.fw + d * (cam.fw @ d)
    x /= np.linalg.norm(x)
    up = np.cross(x, d)
    if up @ cam.up < 0:
        x, up = -x, -up
    kick = math.exp(-(b - fire) * P.BEAT / .10) if b >= fire else 0
    R = np.stack([x, d, up], 1) @ M.rx(16 * kick)
    k = 1.24 * L
    return side, np.c_[R * k, h - d * (.06 + .10 * kick) * k + up * .02], ramp(b, a, fire - .02) * (b < fire), 1.0 + (b >= fire) * ramp(b, fire + .02, fire + .14)


def cases(b, shot):
    """empty cartridge cases, pawns, in slow motion through the air -> [M 3 x 4]"""
    out = []
    for s_, (side, a, z, fire) in GUNS.items():
        t = (b - fire) * P.BEAT / 2.2
        if t < 0 or shot not in dict(gun1=("gun1", "dive"), turn=("turn",))[s_]:
            continue
        h, s = leg(fire, side)
        r = np.random.default_rng(3 if side == "Left" else 8)
        away = V(-.3, -1.5, 0) if side == "Left" else V(-.5, 1.6, 0)                                  # towards the camera
        for i in range(6):
            p = h + (s - h) * r.uniform(.1, .5) + r.normal(0, .05, 3)
            v = away * r.uniform(.4, 1.3) + V(r.uniform(-1.6, 1.2), 0, r.uniform(1.2, 3.8))
            c = p + v * t - V(0, 0, 4.9 * t * t)
            q = M.rz(r.uniform(0, 360) + 500 * t * r.uniform(.4, 1)) @ M.rx(r.uniform(0, 360) + 900 * t * r.uniform(.5, 1.2) * (1 if i % 2 else -1))
            out.append(np.c_[q * r.uniform(1.4, 2.0), c - q @ V(0, 0, .06) * 1.7])
    return out


def drum(b):
    """close: the drum turns by one pawn, the knight draws back"""
    return np.c_[np.eye(3), V(0, 0, 0)], .15 + .85 * ramp(b, 141.54, 141.66), ramp(b, 141.42, 141.54)


def eyes(n, b, shot):
    """how far open, look to the side, look up"""
    if n == "hero":
        if shot == "eyes":
            return .10 + 1.15 * ramp(b, 103.98, 104.06), 0, .1
        if shot in ("held", "grab"):
            return .55 + .7 * ramp(b, 139.70, 139.84), 0, .9 * ramp(b, 139.70, 139.84)
        if shot in ("up", "gun1"):
            return .95, .1, .2
        if shot == "turn":
            return 1.2, .12, .1
        if shot == "knees":
            return max(.12, 1 - 1.1 * ramp(b, 145.24, 145.4)), 0, .5
        if shot in ("smoke", "hook", "away"):
            return .7, 0, 0
        if shot == "lob":
            return 1.0, 0, .9
        return .85, 0, -.2
    if n == "king":
        return 1.25, -.6 if shot == "inside" else 0, .4 if shot in ("inside", "dive", "up") else -.1
    if n in PL.MEN and shot in ("lob", "tunnel", "duel", "gun1", "step"):
        return 1.3, 0, .9 if shot == "lob" else -.7 if shot == "tunnel" else 0
    if n in PL.MEN and shot == "above":
        return .05, 0, 0
    if n == "queen":
        return .55 + .55 * ramp(b, 98.95, 99.3), 0, 0
    return .9, 0, 0


SLOW = dict(drum=2.2, gun1=2.6, dive=2.2, turn=2.2, inside=1.5, silence=2.6)                            # how much slower than life: for cloth, fire and rain
WIND = dict(hook=(1.6, .5, .1), away=(1.6, .5, .1), smoke=(1.3, .6, .1), wall=(1.0, -.4, 0), queen=(-.9, .3, 0), aim=(-1.0, .5, 0), open=(1.0, 0, 0))


def hands(n, shot):
    if shot == "above" and n in PL.MEN:
        import poses
        return poses.BEATEN[n][1]
    if n == "hero":
        return dict(hook=("fist", "fist"), away=("fist", "fist"), eyes=("fist", "fist"), up=("open", "open"), gun1=("open", "spread"), turn=("spread", "claw"), inside=("open", "spread"), knees=("fist", "fist"), held=("fist", "fist"), smoke=("half", "half"), under=("spread", "spread")).get(shot, ("run", "run"))
    if n == "king":
        return "spread", "spread"
    if n == "bishop":
        return "blade", "half"
    if n in PL.MEN and shot in ("grab", "held"):
        return "claw", "claw"
    if n in PL.MEN and shot in ("wall", "eight", "go", "left"):
        return "fist", "fist"
    return ("spread", "spread") if n in PL.MEN else ("half", "half")


KICKS = [(112.0, .7), (115.42, .5), (116.0, 1.2), (118.0, .5), (120.45, .6), (122.0, .6), (124.0, .7), (125.5, .5), (127.0, .6), (128.5, .5), (130.0, .7), (131.5, .4), (133.0, .5), (133.4, .5), (134.5, .5), (140.70, .8), (142.0, 1.4), (143.25, 1.4)]


def cams(b, shot=None):
    e, t, f, r = CAMS[shot or shot_at(b)](b)
    v = np.zeros(3)
    for i, (q, g) in enumerate(KICKS):
        d = b - q
        if 0 <= d < .5:
            v += g * .07 * math.exp(-d / .10) * V(math.sin(d * 60 + i), .4 * math.sin(d * 47), math.cos(d * 52))
    return np.asarray(e, float) + v, np.asarray(t, float) - v * .4, float(f), float(r) + 6 * float(v[0])


def light(b, shot=None):
    f = LIGHT[shot or shot_at(b)]
    return None if f is None else f(b)


# ================================================================== python match.py: who comes how close to whom (metres between the skins)
LIMBS = [("Hips", "Spine1", .13), ("Spine1", "Neck", .13), ("Neck1", "Head", .07)] + [(s_ + a, s_ + b, r) for s_ in ("Left", "Right") for a, b, r in
         (("UpLeg", "Leg", .085), ("Leg", "Foot", .055), ("Foot", "ToeBase", .045), ("Arm", "ForeArm", .05), ("ForeArm", "Hand", .04), ("Hand", "HandFinger1", .03))]


def limbs(n, b, shot):
    R, r = CASTS[shot][n](b)
    P_, F = M.fk(R, r, KIND[n][0])
    h = P_[J["Head"]]
    return np.array([P_[J[x]] for x, _, _ in LIMBS] + [h + F[J["Head"]] @ V(0, 0, .04)]), np.array([P_[J[y]] for _, y, _ in LIMBS] + [h + F[J["Head"]] @ V(0, 0, .24)]), np.array([q for _, _, q in LIMBS] + [.12])


def gap(A_, B_):
    t = np.linspace(0, 1, 9)
    p, q = A_[0][:, None] + (A_[1] - A_[0])[:, None] * t[None, :, None], B_[0][:, None] + (B_[1] - B_[0])[:, None] * t[None, :, None]
    d = np.linalg.norm(p[:, :, None, None] - q[None, None], axis=-1).min((1, 3)) - A_[2][:, None] - B_[2][None]
    i = np.unravel_index(d.argmin(), d.shape)
    return float(d[i]), i


if __name__ == "__main__":
    nm = [f"{a}-{z}" for a, z, _ in LIMBS] + ["head"]
    for n, lo, hi in SHOTS:
        who = [x for x in CASTS[n]]
        for i, x in enumerate(who):
            for y in who[i + 1:]:
                if n in ("wall", "eight", "go", "above", "held", "grab"):
                    continue
                c = min(((*gap(limbs(x, b, n), limbs(y, b, n)), b) for b in np.arange(lo + 1e-3, hi, .5 / P.FPS / P.BEAT)), key=lambda q: q[0])
                if c[0] < .05:
                    print(f"{n:7s} {x:7s} {y:7s} {c[0]:+.3f} m at {c[2]:.2f}   {nm[c[1][0]]} / {nm[c[1][1]]}")
