"""What stands where, which lamps burn and where the camera is, for any moment of the film (time in beats).  No renderer in here."""
import json
import math

import numpy as np

import plan as P
from assets import HOOK, NB, S

GAME = json.load(open(P.BUILD / "game.json"))           # written by game.py with python-chess, which the renderer's environment lacks
for _m in GAME:
    _m["before"], _m["after"] = ({int(k): v for k, v in _m[q].items()} for q in ("before", "after"))
KIND = dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king")
clamp = lambda u, a=0.0, b=1.0: min(b, max(a, u))
ease = lambda u: (lambda v: v * v * (3 - 2 * v))(clamp(u))
mixv = lambda a, b, u: np.asarray(a, float) * (1 - u) + np.asarray(b, float) * u


def io(u, p=2.2):
    u = clamp(u)
    return u ** p / (u ** p + (1 - u) ** p)


def xy(s):
    """middle of a square; Black's side is near: h1 is far left"""
    return np.array([3.5 - (s & 7), 3.5 - (s >> 3)])


sq = lambda n: (ord(n[0]) - 97) + 8 * (int(n[1]) - 1)
KING, FOOL = xy(sq("h1")), xy(sq("f2"))
OWN = ("g1", "g2", "h2")                                # the prison: his own men
FOOL_WAY = {sq("g8"): 7, sq("f6"): 15, sq("g4"): 25}    # the fool stands here until this ply


# ---- transforms ---------------------------------------------------------------------------------------------------------------------
def Tr(x, y, z):
    M = np.eye(4)
    M[:3, 3] = x, y, z
    return M


def Rot(axis, a):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    M = np.eye(4)
    M[:3, :3] = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
    return M


Sc = np.diag([S, S, S, 1.0])


def is_fool(s, k):
    """is the black knight on square s, before ply k is over, the one with the bell?"""
    return s == sq("f2") or (s in FOOL_WAY and k <= FOOL_WAY[s])


def yaw_of(p, s, fool=False):
    """the knights look to the other side, a little towards the middle; yaw 0 looks along -x"""
    if p == "n":                                        # in profile for the high camera; the fool always looks to the white king
        return math.radians(-14 if fool else {sq("d4"): 180 + 14}.get(s, 14))
    if p == "N":
        return math.radians({sq("b1"): 180 - 16, sq("g1"): 28}.get(s, 16))
    if p in "bB":
        return math.radians(60 + 20 * (s % 3))
    return math.radians(5 * ((s * 5) % 7 - 3))


def dur(i):
    return .24 / P.T if i < 23 else {P.QUEEN: .34, P.SHUT: .42, P.MATE: .50}[i] / P.T


def state(b):
    k = sum(1 for m in GAME if m["land"] <= b)
    pos = GAME[k - 1]["after"] if k else GAME[0]["before"]
    if k < len(GAME) and b > GAME[k]["land"] - dur(k):
        return pos, k, (b - GAME[k]["land"] + dur(k)) / dur(k)
    return pos, None, 0.0


def travel(m, u):
    a, c = xy(m["a"]), xy(m["b"])
    if m["i"] == P.QUEEN:
        return a + (c - a) * u ** 1.6, .10 * math.sin(math.pi * u)
    if m["i"] in (P.MATE, P.SHUT):                      # a real leap: up, over the men, down hard
        h = 1.55 if m["i"] == P.MATE else 1.35
        return a + (c - a) * (.25 * u + .75 * u ** 1.25), h * 4 * u * (1 - u) * (1.12 - .24 * u)
    e = io(u)
    jump = 1.05 if m["piece"] in "nN" else .10 + .05 * np.linalg.norm(c - a)
    return a + (c - a) * e, 4 * e * (1 - e) * jump


# ---- the king who cannot even fall -------------------------------------------------------------------------------------------------------
def _lean():
    """angle over time (s): he sways, tips over his foot towards the pawn on h2 and is caught by it"""
    z = np.linspace(0, 1.75, 200) * S
    r = np.interp(z / S, [0, .10, .21, .40, .74, 1.05, 1.09, 1.14, 1.17, 1.30, 1.44, 1.58, 1.64, 1.75], [.425, .42, .33, .235, .17, .15, .27, .20, .14, .17, .215, .275, .20, .06]) * S
    R = .425 * S
    c, rad = np.array([1.0 - R, .765 * S]), .172 * S    # middle and radius of the pawn's head, seen from the king's edge
    stop = 0
    for a in np.linspace(.1, 1.4, 1300):
        u = -R + r
        h, v = u * math.cos(a) + z * math.sin(a), -u * math.sin(a) + z * math.cos(a)
        if np.min(np.hypot(h - c[0], v - c[1])) <= rad:
            stop = a
            break
    dt, a, w, out, t = 1 / 480, .0, .0, [], 0.0
    while t < 4:
        if t < .30:                                     # he sways first
            a, w = -.050 * math.sin(math.pi * t / .30) ** 2, .55
        else:
            w += 11.0 * math.sin(max(a, .05)) * dt
            a += w * dt
            if a > stop:
                a, w = stop, -w * .27
                if abs(w) < .10:
                    w = 0
        out.append(a)
        t += dt
    return np.array(out), stop


LEAN, LEAN_STOP = _lean()
T_CAUGHT = np.argmax(LEAN >= LEAN_STOP - 1e-3) / 480


def nudge(t):
    """the pawn on h2 is pushed a little when the king falls on it"""
    return .085 * ease(t / .10) if t > 0 else 0.0


def swing(b):
    """swing of the bell, two angles: it answers to every leap of the fool"""
    t, a, c = P.t_of(b), 0.0, 0.0
    for m in GAME:
        if m["piece"] == "n" and is_fool(m["a"], m["i"]):
            d = t - P.t_of(m["land"])
            q = 1.15 if m["i"] == P.MATE else .8
            if d > 0:
                w = 2 * math.pi * 1.95
                a += q * math.exp(-d / (1.9 if m["i"] == P.MATE else 1.0)) * math.sin(w * d)
                c += .30 * q * math.exp(-d / 1.5) * math.sin(w * 1.07 * d + .6)
            elif d > -dur(m["i"]) * P.T:                # in the air it stays behind
                a -= .55 * math.sin(math.pi * clamp(1 + d / (dur(m["i"]) * P.T)))
    return a + .04 * math.sin(2 * math.pi * t * .9), c + .03 * math.sin(2 * math.pi * t * .7 + 1)


LEAD = lambda i: .13 if i == P.SHUT else .05


def pieces(b):
    """[(kind, colour, 4x4 matrix, bell matrix or None)]"""
    pos, k, u = state(b)
    out = []
    done = sum(1 for m in GAME if m["land"] <= b)

    def put(p, s, x, y, z=0.0, extra=None, yaw=None, fool=False):
        M = Tr(x, y, z) @ (extra if extra is not None else np.eye(4)) @ Rot((0, 0, 1), yaw_of(p, s, fool) if yaw is None else yaw) @ Sc
        B = None
        if fool:
            q = swing(b)
            B = M @ Tr(*HOOK) @ Rot((0, 1, 0), q[0]) @ Rot((1, 0, 0), q[1])
        out.append(("fool" if fool else KIND[p.lower()], "w" if p.isupper() else "b", M, B))
    tk = (b - P.FALL) * P.T
    for s, p in pos.items():
        x, y = xy(s)
        fool = p == "n" and is_fool(s, done)
        if k is not None:
            m = GAME[k]
            if s == m["cap"] and P.t_of(m["land"]) - P.t_of(b) < LEAD(k):
                continue                                # already flying, see below
            if s == m["a"]:
                (x, y), z = travel(m, u)
                y0, y1 = yaw_of(p, m["a"], fool), FOOL_LOW if m["i"] == P.MATE else yaw_of(p, m["b"], fool)
                lean = np.eye(4)
                if m["i"] in (P.MATE, P.SHUT, P.QUEEN): # rears up at the start, dives at the end
                    d = xy(m["b"]) - xy(m["a"])
                    lean = Rot((-d[1], d[0], 0), (-.42 * math.cos(math.pi * u) * math.sin(math.pi * u) * 2 if m["i"] != P.QUEEN else .12 * math.sin(math.pi * u)))
                put(p, m["b"], x, y, z, lean, y0 + (y1 - y0) * ease(u), fool)
                continue
            if m["rook"] and s == m["rook"][0]:
                x += (xy(m["rook"][1])[0] - x) * io(clamp(u * 1.25 - .25))
        if p == "K" and tk > 0:
            a = float(LEAN[min(len(LEAN) - 1, int(tk * 480))])
            r = .425 * S * (1 if a >= 0 else -1)
            put(p, s, x, y - r, 0, Rot((1, 0, 0), a) @ Tr(0, r, 0), math.radians(60))
            continue
        if p == "P" and s == sq("h2") and tk > T_CAUGHT:
            y -= nudge(tk - T_CAUGHT)
        if p == "n" and s == sq("f2") and not CUT_HIGH <= b < CUT_BACK and b < CUT_END:
            put(p, s, x, y, fool=True, yaw=FOOL_LOW)    # in profile for the low camera too
            continue
        put(p, s, x, y, fool=fool, yaw=math.radians(-30 if b < CUT_CORNER else 60) if p == "K" and s == sq("h1") else None)          # his cross faces the camera
    for m in GAME:                                      # taken: knocked away, out of the picture
        t = P.t_of(b) - P.t_of(m["land"]) + LEAD(m["i"])  # the blow comes just before the taker stands
        if m["cap"] is None or not 0 <= t < (1.6 if m["i"] == P.SHUT else .75):
            continue
        p = m["before"][m["cap"]]
        x, y = xy(m["cap"])
        h = dict(p=.45, n=.52, b=.6, r=.52, q=.74, k=.8)[p.lower()] * S
        if m["i"] == P.SHUT:                            # the queen tumbles over the edge of the board
            d, v, up, spin = np.array([.34, .94]), 4.3, 1.7, 5.4
        else:
            d = xy(m["b"]) - xy(m["a"])
            d = d / np.linalg.norm(d) * .25 + np.array([1.0 if x > 0 else -1.0, -.12])                        # out to the nearer side
            d /= np.linalg.norm(d)
            v, up, spin = 12.0, 3.4, 12.0
        g = 14.0 if m["i"] == P.SHUT else 16.0
        X, Y = x + d[0] * v * t, y + d[1] * v * t
        z = h + up * t - .5 * g * t * t
        low = .30 * S
        if max(abs(X), abs(Y)) < 4.55 and z < low:
            z = low
        M = Tr(X, Y, z) @ Rot((-d[1], d[0], 0), spin * t) @ Rot((0, 0, 1), 2.4 * t) @ Tr(0, 0, -h) @ Sc
        out.append((KIND[p.lower()], "w" if p.isupper() else "b", M, None))
    return out


# ---- camera ---------------------------------------------------------------------------------------------------------------------------
def orbit(t, dist, az, el):
    """eye at distance dist from t; az = 0: from Black's side, 180: from White's side"""
    a, e = math.radians(az), math.radians(el)
    return np.array([t[0] + dist * math.cos(e) * math.sin(a), t[1] - dist * math.cos(e) * math.cos(a), t[2] + dist * math.sin(e)])


def frame(eye, t, pts, margin=.985):
    """vertical field of view (degrees) that just holds the points in the width of the picture"""
    f = (t - eye) / np.linalg.norm(t - eye)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    q = max(abs(np.dot(p - eye, r)) / np.dot(p - eye, f) for p in pts)
    return 2 * math.degrees(math.atan(q / margin * 16 / 9))


EDGE = 4.40
CORNERS = [np.array([x, y, 0]) for x in (-EDGE, EDGE) for y in (-EDGE + .2, EDGE - .2)]
CUT_HIT, CUT_CORNER, CUT_HIGH, CUT_BACK, CUT_END = 30.0, 34.0, 38.6, 41.2, 44.0
K3 = np.array([KING[0], KING[1], 0])


def high(az, el=54.5, dist=27.0, t=(0, .42, 0)):
    t = np.array(t, float)
    o = orbit(t, dist, az, el)
    return dict(o=o, t=t, fov=frame(o, t, CORNERS), focus=np.array([0, -.4, .4]), f=.05)


FOOL_LOW = math.radians(-74)


def corner(b):
    """beside the king in his corner, looking along his first rank through his own men"""
    u = clamp((b - 34) / 10)
    a = math.radians(10.5 - 7.5 * u)
    D = 3.85 - .50 * ease((b - 34) / 2.4) - .02 * (b - 36)
    o = K3 + D * np.array([-math.cos(a), math.sin(a), 0]) + [0, 0, 1.62 + .16 * u]
    t = K3 + [0.0, -.36, .84]
    q = ease((b - 36.9) / 1.0) if b < CUT_BACK else 1.0  # sharp on the fool when he lands, then on the king
    return dict(o=o, t=t, fov=64.0, focus=mixv([FOOL[0], FOOL[1], 1.0], K3 + [-.05, 0, 1.1], q), f=.024 - .006 * q)


def camera(b):
    """dict(o eye, t target, fov vertical, focus point, f aperture radius)"""
    if b < CUT_HIT:                                     # the whole board, from Black's side, turning with the waltz; then down to the queen
        c = high(1.7 * math.sin(2 * math.pi * b / 24))
        u = ease((b - 26.6) / 3.2)
        if u > 0:
            q = dict(o=np.array([1.25, .35, 1.95]), t=np.array([-2.05, 2.95, .92]), fov=48.0, focus=np.array([-1.5, 2.5, .9]), f=.030)
            v = u ** .8
            o = mixv(c["o"], q["o"], u) + np.array([.0, -.5, -2.0]) * math.sin(math.pi * u)
            c = dict(o=o, t=mixv(c["t"], q["t"], v), fov=c["fov"] * (1 - u) + q["fov"] * u, focus=mixv(c["focus"], q["focus"], v), f=.05 * (1 - u) + q["f"] * u)
        return c
    if b < CUT_CORNER:                                  # low, from outside the first rank
        u = (b - 30) / 4
        o = np.array([-.55 - .75 * u, 7.65 - .15 * u, 1.18 + .12 * u])
        return dict(o=o, t=np.array([-2.75, 3.1, .88]), fov=48.0, focus=np.array([-2.9, 3.5, .9]), f=.030)
    if CUT_HIGH <= b < CUT_BACK:                        # the mate from above, slowly closer
        u = ease((b - CUT_HIGH) / 2.6)
        t = mixv((0, .40, 0), (-.25, .55, 0), u)
        o = orbit(t, 27.0, -2 + 2 * u, 66.0)
        return dict(o=o, t=t, fov=frame(o, mixv((0, .4, 0), t, 0), CORNERS) * (1 - .05 * u), focus=np.array([-2.5, 2.5, .3]), f=.05)
    if b < CUT_END:
        return corner(b)
    u = clamp((b - CUT_END) / 3.6)                      # the fool in the foreground, the king behind him
    o = np.array([-.52 - .15 * u, -2.55 + .25 * u, 1.62])
    return dict(o=o, t=np.array([-2.72, 2.95, .80]), fov=54.0, focus=np.array([-1.72, 2.55, .98]), f=.030)


# ---- light -----------------------------------------------------------------------------------------------------------------------------
LAMP = np.array([-5.30, -1.30, 1.75])                   # the hard lamp beyond the pawns; bars stand before it, their shadows lie across the king and his men
AIM = np.array([-3.10, 3.40, .85])
BARS, SPREAD = 13.0, .235                                # bars across the cone of light, half angle (tan)
BACK = np.array([4.0, -.35, 2.15])                      # behind the fool


def light(b):
    """how bright every lamp is"""
    n = np.arange(NB)
    L = dict(key=1.0, rim=1.0, fill=1.0, curtain=.22, top=.45, rim_w=1.0, star=0.0, star_at=(-1.5, 2.5), prison=0.0, edge=0.0, slide=0.0, key_at=(-9.4, 2.2, 11.0))
    run = .75 + .25 * np.cos(2 * np.pi * (n / 6 - b / 3))                                                       # a slow run round the ring
    L["bulbs"] = run * np.clip((b + .9) * NB / 3.0 - n, 0, 1) if b < 4 else run
    up = ease((b + .6) / 2.2)
    if b < 4:
        for q in ("key", "rim", "fill", "curtain", "top"):
            L[q] *= .22 + .78 * up
    if P.DARK <= b < CUT_HIT:                           # the bulbs go out one after the other, one lamp stays on the queen
        u = ease((b - P.DARK) / 2.4)
        L["bulbs"] = run * np.clip(1 - ((b - P.DARK) * NB / 2.5 - n), 0, 1)
        for q in ("key", "rim", "fill", "curtain", "top"):
            L[q] *= 1 - .955 * u
        L["rim"] *= 1 - ease((b - P.DARK) / 1.0)        # the panel would come into the picture
        L["star"] = .9 * u
        if b > 30 - dur(P.QUEEN):
            L["star_at"] = tuple(travel(GAME[P.QUEEN], (b - 30) / dur(P.QUEEN) + 1)[0])
    if CUT_HIT <= b < CUT_CORNER:
        f = 1 + .9 * math.exp(-(b - 30) / .5) + .35 * math.exp(-max(0, b - 33) / .4) * (b >= 33)
        L.update(key=.62 * f, rim=.55 * f, rim_w=.5, fill=.7, top=.25, curtain=.20, key_at=(3.5, 9.5, 9.5))
    if CUT_CORNER <= b < CUT_HIGH or CUT_BACK <= b:
        h = clamp((b - 35.96) / .05)                    # the hard lamp strikes when the fool lands
        L.update(key=.0, rim=.75 * (1 - h) + 1.0 * h, rim_w=.30, fill=.34, top=.10, curtain=.17, prison=h * (1.0 + .5 * math.exp(-max(0, b - 36) / .5)), edge=.5 + .5 * h, star=.62 * ease((b - 34.15) / .35) if b < 38 else .3)
        q = P.MATE
        L["star_at"] = tuple(travel(GAME[q], clamp((b - 36) / dur(q) + 1))[0])                                 # a follow spot stays on the fool
        L["bulbs"] = run * (.42 + .10 * h)
    if CUT_HIGH <= b < CUT_BACK:
        L.update(key=.46, rim=.10, rim_w=1.0, fill=1.0, top=.0, slide=ease((b - CUT_HIGH) / .5), star=0.0, edge=0.0, prison=.0, key_at=(-9.4, 2.2, 11.0))
    if b >= CUT_END:                                    # the ring starts again, as in the first picture
        L["bulbs"] = run * np.maximum(.10, np.clip((b - CUT_END - .3) * NB / 5.0 - n, 0, 1))
        L.update(prison=.30, star=0.0, edge=.6, rim=1.2, rim_w=.25, key=.06, key_at=(6.5, 7.0, 7.5))
    return L
