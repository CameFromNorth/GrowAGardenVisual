"""What stands where, at beat b: the walk (0-11), the queen's end (36-48), the mate and the pull-back (48-55).
shots.py <out dir> <scale> <spp> <beat,beat,..> [threads]   renders single frames (exr + camera + spark positions)"""
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P                                        # noqa: E402
import world as W                                       # noqa: E402
from world import clamp, smooth, sq                     # noqa: E402

R = np.random.default_rng(4)
rnd = {}


def rand(i, j, k=0):
    """a fixed random number for a square"""
    h = np.sin(np.asarray(i) * 127.1 + np.asarray(j) * 311.7 + k * 74.7) * 43758.5453
    return h - np.floor(h)


def step(u):
    """one square a beat, she never stands quite still"""
    n = np.floor(u)
    v = u - n
    return n + .30 * v + .70 * smooth(v)


# ---------------------------------------------------------------------------------------------- A: the walk
def played(b):
    """beats as they are played: two kicks of the song come early, so do her step and the capture"""
    for n in P.EARLY:
        d = P.EARLY[n] / P.BEAT
        if n - 1 < b < n + 1:
            c = n + d
            return n - 1 + (b - n + 1) / (1 + d) if b < c else n + (b - c) / (1 - d)
    return b


def walk_y(b):
    return step(max(0.0, played(b)))


def walk(w, b):
    y = walk_y(b)
    X, Y = np.meshgrid(np.arange(-11, 12), np.arange(-44, 18), indexing="ij")
    X, Y = X.ravel(), Y.ravel()
    near = Y < y + 7
    d = np.hypot(X, Y - 3.0)
    r0, r1, r2, r3 = (rand(X, Y, k) for k in range(4))
    on = 1.7 + .15 * d + 1.6 * r0                       # beat on which a square wakes up
    e = smooth((b - on) / 3.6)
    ax = np.abs(X)
    path = ax <= 1
    rise = (r1 < .42 + .05 * np.minimum(ax, 8)) & ~path
    up = np.where(ax <= 3, .12 + .22 * (ax - 2) + .42 * r2, .45 * (ax - 2) * (.35 + r2 ** 1.5 * 1.5) + .16 * np.maximum(0, 3 - Y) * r2 ** 1.7)
    up = np.minimum(np.round(up / .12) * .12, 9.5)
    down = -(3 + 14 * r2)
    H_ = np.where(path, 0, np.where(rise, up, down)) * e
    back = y - Y                                        # the road behind her comes apart
    loose = path & (back > 4.5)
    q = smooth((back - 4.5) / 9) * smooth((b - 4) / 4)
    H_ = H_ + loose * q * (r3 - .62) * np.where(r3 > .62, 1.4, 5.0)
    keep = near & ~((~path) & (~rise) & (e > .97) & (r3 < .5)) & ~(loose & (q > .75) & (r0 < .35))
    tilt = np.stack([(r1 - .5), (r2 - .5)], 1) * (.55 * e * (~path & ~rise) + .30 * q * loose)[:, None]
    dark = ((X + Y) % 2 == 0).astype(int)
    n = np.floor(played(max(b, 0)) + 1e-6)              # her steps light the square for a moment
    pulse = np.where((X == 0) & (Y == n) & (n > 0), 1.15 * np.exp(-(played(max(b, 0)) - n) / .30), 0)
    k = keep & ~rise
    A = [(X[k], Y[k], H_[k], np.full(k.sum(), .26), dark[k], tilt[k], pulse[k], np.ones(k.sum()))]
    # what rises: the square of the board itself, a slab of the same stone, on a slim onyx shaft; some have left their shaft and hang in the air, turned to us
    k = keep & rise
    fly = ((r0 < .34) & (ax > 2)) * e * (.35 + .9 * r3)
    bob = .04 * np.sin(b * .8 + 9 * r1) * (fly > 0) * e
    tl = np.stack([.30 * (r3 - .5), -.16 - .34 * r2], 1) * (np.minimum(1, fly * 2))[:, None]
    edge = -(.30 + .80 * r3 ** 2) * e
    A.append((X[k], Y[k], (H_ + fly + bob)[k], np.full(k.sum(), .24), dark[k], tl[k], edge[k], np.ones(k.sum())))
    A.append((X[k], Y[k], (H_ - .255)[k], np.full(k.sum(), 14.0), np.ones(k.sum(), int), 0 * tl[k], .55 * edge[k], np.full(k.sum(), .70)))
    x_, y_, h_, l_, m_, t_, g_, z_ = (np.concatenate(v) for v in zip(*A))
    W.pillars("tiles", x_, y_, h_, l_, m_, g_, [w.M["tile_w"], w.M["tile_b"]], w.tiles.data, t_, z_)
    space = float(smooth((b - 2.5) / 5.5))
    w.sky.default_value = .02 + 1.0 * space
    W.value("vein", 1.0)
    W.value("half", .5)
    w.pieces([])
    g = smooth((b - 3.6) / 7.6) * .97
    gone = lambda a: 3.6 + 7.6 * _inv(a / .97)
    w.q.set((0, y, 0), g, clamp((b - 3.2) / 1.5) * (.55 + .45 * space), lambda f: b - gone(f), lambda a: np.stack([0 * a, y - np.interp(b - a, _B, _Y), 0 * a], -1) * .72)
    dist = 4.6 + .5 * smooth(b / 8) - .3 * smooth((b - 8) / 3)
    z = .50
    w.camera((.0, y + dist, z), (0, y, .98), 40, 0, (0, y + .22, .8), 1.5)
    w.lamp("sun1", (4.5, -6, 5.5), (0, 0, 0), 6.0 * space)
    w.lamp("sun2", (-6, -3.5, 6.0), (0, 0, 0), 4.6 * space)
    w.lamp("back", (-.4, y - 4.6, 5.2), (0, y, .6), 620 + 200 * space)
    w.lamp("rl", (2.5, y - 1.7, 1.5), (0, y, .75), 150 + 10 * space)
    w.lamp("rr", (-2.5, y - 1.7, 1.7), (0, y, .75), 190 + 0 * space)
    w.lamp("top", (.9, y - 1.4, 6.5), (0, y - .1, .2), 520, 26)
    w.lamp("fill", (1.3, y + 3.9, 2.6), (0, y, .7), 4.0)
    w.lamp("abyss", (0, y - 11, -15), (0, y - 9, 0), 5200 * space)
    w.lamp("spot2", (0, 0, 9), (0, 0, 0), 0)
    w.lamp("her", (0, y - .02, .55), (0, y, 0), 0)
    w.extra = dict(space=space, sky=(0., 0.), pts=getattr(w.q, "pts", np.zeros((0, 3))), her=(0, y, .75), beat=b)


_B = np.linspace(-2, 60, 3000)
_Y = np.array([walk_y(q) for q in _B])


def _inv(v):
    v = np.clip(v, 0, 1)
    return .5 - np.sin(np.arcsin(1 - 2 * v) / 3)


# ---------------------------------------------------------------------------------------------- the real board in space
def position(ply):
    """pieces after this ply"""
    import chess
    import chess.pgn
    b = (g := chess.pgn.read_game(open(P.PGN))).board()
    for i, m in enumerate(g.mainline_moves(), 1):
        if i > ply:
            break
        b.push(m)
    return {chess.square_name(s): ("w" if p.color else "b") + p.symbol().lower() for s, p in b.piece_map().items()}


def turn(k):
    return {"bn": math.pi, "wn": 0.0}.get(k, 0.0)


def board(w, b, glow, lift, north=99):
    """8 x 8 true squares on hanging pillars, and loose squares of a larger board that has come apart round it"""
    X, Y = np.meshgrid(np.arange(-13, 13), np.arange(-13, 13), indexing="ij")
    X, Y = X.ravel(), Y.ravel()
    inn = (X >= -4) & (X < 4) & (Y >= -4) & (Y < 4)
    x, y = X + .5, Y + .5
    r0, r1, r2, r3 = (rand(X + 40, Y + 9, k) for k in range(4))
    far = np.maximum(np.maximum(-4 - X, X - 3), np.maximum(-4 - Y, Y - 3))              # rings outside the board
    keep = inn | ((r0 < .62 * np.exp(-(far - 1) / 3.2)) & (Y < north) & ((X != 4) | (north > 9)))
    H_ = np.where(inn, 0, -(.5 + 1.1 * far * r1 + .35 * far))
    H_ = H_ + np.where(inn, lift(x, y), 2.2 * lift(x, y))
    L = np.where(inn, .55 + 3.6 * r2 ** 2.2, .30 + 1.6 * r2 ** 4)
    tilt = np.stack([r1 - .5, r2 - .5], 1) * (.50 * ~inn)[:, None]
    mi = ((X + Y) % 2 == 0).astype(int)                 # a1 is dark
    g = np.where(inn, glow(x, y), .7 * glow(x, y))
    k = keep
    W.pillars("tiles", x[k], y[k], H_[k], L[k], mi[k], g[k], [w.M["tile_w"], w.M["tile_b"]], w.tiles.data, tilt[k])


def stand(pos, lift, skip=()):
    out = []
    for s, k in pos.items():
        if s not in skip:
            x, y = sq(s)
            out.append((k, (x, y, float(lift(np.array([x]), np.array([y]))[0])), turn(k)))
    return out


F3, F6, D6, E7, D8 = (sq(s) for s in ("f3", "f6", "d6", "e7", "d8"))


def queen_y(b):
    """f3 to f6: her steps land on 38, 39, 40"""
    return F3[1] + step(clamp(b - 37, 0, 3))


KN = P.HITB(42)                                         # the knight lands
flat = lambda x, y: np.zeros_like(x)


def knight(b):
    """g8 to f6 through the air"""
    a, c = sq("g8"), F6
    u = clamp((b - KN + .78) / .78)
    e = u ** 2.1 / (u ** 2.1 + (1 - u) ** 2.1)
    p = a + (c - a) * e
    return (float(p[0]), float(p[1]), 4 * e * (1 - e) * .78)


HALF = .5 / P.FPS / P.BEAT                              # half a frame, in beats


def last(w, b):
    """36-44: her three steps, the knight, her end"""
    y = queen_y(b)
    n = clamp(math.floor(b + 1e-6), 37, 40)
    puls = 1.25 * math.exp(-max(0, b - n) / .9) if b >= 38 else 0
    fade = 1 - smooth((b - KN) / 1.2)
    sqg = lambda x, yy: np.where((np.abs(x - F6[0]) < .1) & (np.abs(yy - (F3[1] + n - 37)) < .1), .55 + .75 * puls, 0) * (b >= 37.9) * fade
    W.value("vein", .45)
    board(w, b, sqg, flat)
    it = stand(position(42), flat, ("f3", "g8"))
    kn = knight(b)
    it.append(("bn", kn, turn("bn")))
    mv = KN - .80 < b < KN + .03
    w.pieces(it, (len(it) - 1, knight(b - HALF), knight(b + HALF)) if mv else None)
    her = (F6[0], y, 0)
    g = .90 + .06 * smooth((b - 36) / 4)
    m = (b - KN + .55) / .55                            # she goes from the crown down while the knight comes in
    thin = 1 - float(smooth((b - KN - .1) / 1.5))
    w.q.set(her, max(g, m), 1.35 if m < 1 else 0, lambda f: np.where(f < .90, 1.0 + 7 * (1 - f) * (f * 7919 % 1), (g - f) * 66) * (thin > 0), lambda a: np.stack([0 * a, np.minimum(y - np.interp(b - a, _B2, _Y2), 3), 0 * a], -1) * .8, m if m > 0 else -1.0, thin)
    w.sky.default_value = 1.0
    c = np.array([-1.02, 5.4, .70]) + np.array([.10, -.30, .05]) * smooth((b - 36) / 6) + np.array([-.25, .5, .15]) * smooth((b - KN) / 2.2)
    if b < 39:                                          # f3 to f5: we wait on g6, she comes towards us
        c = np.array([2.92, 1.45, .50]) + np.array([.10, .45, .06]) * (.35 * clamp((b - 36) / 3) + .65 * smooth((b - 36.3) / 2.7)) + np.array([-.16, -.30, -.05]) * (1 - smooth((b - 36) / 1.6))
        w.camera(c, (F6[0] + .06, y, .90 + .15 * smooth((b - 37) / 2)), 43, 0, (F6[0], y + .1, .75), 1.8)
    else:
        c = c + np.array([.34, .10, 0]) * (1 - smooth((b - 39) / 1.2))
        w.camera(c, (F6[0], y, .86), 27, 0, (F6[0], y + .1, .75), 1.6)
    w.lamp("back", (3.2, -3.6, 6.0), (F6[0], y, .6), 700)
    w.lamp("rl", (4.4, y - .9, 1.7), (F6[0], y, .75), 80)
    w.lamp("rr", (-1.2, y - 1.6, 1.8), (F6[0], y, .75), 80)
    w.lamp("top", (1.2, y + .8, 6.5), (F6[0], y, .2), 380, 24)
    w.lamp("fill", (.2, 6.5, 3.0), (F6[0], y, .7), 24)
    w.lamp("abyss", (0, -6, -14), (0, -2, 0), 4200)
    w.lamp("spot2", (0, 0, 9), (0, 0, 0), 0)
    w.lamp("sun1", (5, -9, 4.2), (0, 0, 0), 1.6)
    w.lamp("sun2", (-7, -6, 3.0), (0, 0, 0), 1.2)
    w.lamp("her", (F6[0], y, .55), (0, 0, 0), 9 * (1 - clamp(m)) + (60 * math.exp(-max(0, b - KN + .1) / .35) if b > KN - .1 else 0))
    w.extra = dict(space=1.0, sky=(24., 2.) if b < 39 else (-34., -4.), pts=np.zeros((0, 3)), her=(F6[0], y, .75), beat=b)


def heir(b):
    return smooth((b - 44.7) / 2.4)


def bishop(w, b):
    """44-47: he takes over her light"""
    k = heir(b)
    W.value("vein", .35)
    W.value("heir", k)
    board(w, b, lambda x, y: np.where((np.abs(x - D6[0]) < .1) & (np.abs(y - D6[1]) < .1), 1.25 * k, 0), flat)
    w.pieces([(("heir" if s_[0] == "wb" else s_[0]), *s_[1:]) for s_ in stand(position(44), flat)])
    w.q.set((0, 0, -50), 1.0, 0, lambda f: 0 * f - 1, lambda a: a)
    w.sky.default_value = 1.0
    u = (b - 44) / 3
    c = np.array([-2.15, -.62, .62]) + np.array([.22, .22, .10]) * u
    w.camera(c, (D6[0] + .08, D6[1] + .60, .86), 49, 0, (D6[0], D6[1] - .2, .6), 2.0)
    w.lamp("back", (2.6, 7.5, 5.5), (0, 1.5, .3), 900)
    w.lamp("rl", (-4.8, 4.6, 2.2), (-.5, 1.5, .5), 130)
    w.lamp("rr", (4.6, 3.8, 2.2), (-.5, 1.5, .5), 170)
    w.lamp("top", (D6[0] + .3, D6[1] - .6, 6), (D6[0], D6[1], .2), 520, 16)
    w.lamp("fill", (-4, -5, 4), (-.5, 1.5, .4), 20)
    w.lamp("abyss", (0, 2, -14), (0, 1, 0), 5200)
    w.lamp("spot2", (0, 0, 9), (0, 0, 0), 0)
    w.lamp("sun1", (5, 9, 4.2), (0, 0, 0), .8)
    w.lamp("sun2", (-7, 6, 3.0), (0, 0, 0), .7)
    w.lamp("her", (D6[0] - .35, D6[1] - .45, .75), (0, 0, 0), 5 * k)
    w.extra = dict(space=1.0, sky=(214., -3.), pts=np.zeros((0, 3)), her=(*D6, .6), beat=b)


_B2 = np.linspace(20, 60, 3000)
_Y2 = np.array([queen_y(q) for q in _B2])


def ring(b):
    """radius of the wave from e7, in squares"""
    return 0 if b < 50 else 3.6 * (b - 50) ** 1.05


TOP = dict(z=21.38, y=1.862, fov=43.6)                  # straight above: the 3D board lies exactly on the flat board of flat.final()


def glide(b):
    u = clamp((b - 47.12) / .88)
    e = u ** 2.4 / (u ** 2.4 + (1 - u) ** 2.4)
    p = D6 + (E7 - D6) * e
    return (float(p[0]), float(p[1]), 4 * e * (1 - e) * .05)


def mate(w, b):
    """47 to the end: he goes to e7"""
    rr, live = ring(b), math.exp(-max(0, b - 50) / 1.3) if b >= 50 else 0
    dist = lambda x, y: np.hypot(x - E7[0], y - E7[1])
    lift = lambda x, y: .34 * live * np.exp(-((dist(x, y) - rr) / .75) ** 2) * (dist(x, y) > .4)
    hit = float(b >= 48 - HALF)

    def glow(x, y):
        d = dist(x, y)
        g = 1.5 * hit * (d < .3)
        g = g + (1.1 * live ** .5 * np.exp(-((d - rr) / .55) ** 2) if b >= 50 else 0) * (d > .3)
        king = np.hypot(x - D8[0], y - D8[1])
        return g + .62 * hit * (king < .3)
    u = smooth((b - 50) / 2.7)
    W.value("vein", .25)
    W.value("heir", 1.0)
    board(w, b, glow, lift, 5)
    it = [(("heir" if q[0] == "wb" else q[0]), *q[1:]) for q in stand(position(45), lift, ("e7",) if b < 48 - HALF else ())]
    if b < 48 - HALF:
        it.append(("heir", glide(b), 0.0))
        w.pieces(it, (len(it) - 1, glide(b - HALF), glide(b + HALF)))
    else:
        w.pieces(it)
    w.q.set((0, 0, -50), 1.0, 0, lambda f: 0 * f - 1, lambda a: a)
    w.sky.default_value = 1.0
    w.ring.hide_render = bool(rr < .3 or live < .02)
    w.ring.location, w.ring.scale = (E7[0], E7[1], .004), (max(rr, .01), max(rr, .01), .20 + .55 * live)
    W.value("wave", 26 * live)
    a0, a1 = np.array([1.55, .22, 1.22]), np.array([0, TOP["y"], TOP["z"]])
    c = (1 - u) ** 2 * a0 + 2 * u * (1 - u) * np.array([1.3, -7.5, 6.5]) + u * u * a1
    g = (1 - u) * np.array([.34, 2.5, .80]) + u * np.array([0, TOP["y"], 0])
    w.straight(c, g, (0, u ** 1.5, 1 - u ** 1.5 + 1e-4 * (u < 1)), 47 + (TOP["fov"] - 47) * u, (E7[0], E7[1], .6 * (1 - u)), 2.2 + 14 * u)
    w.lamp("back", (3.0 - 3 * u, 9 + 10 * u, 6.5 + .5 * u), (0, 1.5, .3), 420 + 3300 * u)
    w.lamp("rl", (-6.5 - 3 * u, 6.0 - 5 * u, 2.4 + 3 * u), (0, 2 - 2 * u, .5), 190 + 1300 * u)
    w.lamp("rr", (7.5 + 2 * u, 7.0 - 7 * u, 2.4 + 3 * u), (0, 2 - 2 * u, .5), 150 + 1300 * u)
    w.lamp("top", (E7[0] - .3, E7[1] - .8, 6), (E7[0], E7[1], .2), 800, 15)
    w.lamp("fill", (-2, -6 - 6 * u, 6 + 3 * u), (0, -1.5 * u, .3), 22 + 2600 * u)      # low from White's side: the queen on a1 and the bishop on g1 stand in it
    w.lamp("abyss", (0, 2, -14), (0, 1, 0), 5200)
    w.lamp("spot2", (0, 0, 9), (0, 0, 0), 0)
    w.lamp("sun1", (5, -9, 4.2), (0, 0, 0), 0)
    w.lamp("sun2", (5, -9, 4.2), (0, 0, 0), 0)
    w.lamp("her", (E7[0], E7[1], .10), (0, 0, 0), 0)
    w.extra = dict(space=1.0, sky=(158., -44. * u + 2), pts=np.zeros((0, 3)), her=(*E7, .6), beat=b, ring=rr, live=live)


def scene(w, b):
    W.value("half", 0.0)
    w.ring.hide_render = True                           # only the mate shows it
    w.L["back"].visible_glossy = b < 47                 # from above it would burn in the polished squares
    (walk if b < 11 else last if b < 44 else bishop if b < 47 else mate)(w, b)


def compact(src, dst):
    """half floats, small: colour and alpha lossy (DWAA), depth lossless"""
    import OpenEXR
    c = {}
    for q in OpenEXR.File(str(src), separate_channels=True).parts:
        for n, v in q.channels.items():
            k = n.split(".")
            c[(k[-2] if len(k) > 1 else q.name().split(".")[-1]) + "." + k[-1]] = v.pixels
    z = next(v for k, v in c.items() if k.startswith("Depth."))
    rgba = np.stack([c["Combined." + q] for q in "RGBA"], -1).astype(np.float16)
    t = dst.with_suffix(".part")
    OpenEXR.File([OpenEXR.Part({"compression": OpenEXR.DWAA_COMPRESSION, "type": OpenEXR.scanlineimage}, {"RGBA": rgba}, "c"),
                  OpenEXR.Part({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, {"Z": np.minimum(z, 900).astype(np.float16)}, "d")]).write(str(t))
    t.rename(dst)
    src.unlink()


FREEZE = int(math.ceil(P.f_of(48) - .5)) + 1            # one picture stands for the frozen moment


def source(i):
    """film frame -> number of the rendered picture it uses, None = flat board"""
    b = P.b_of((i + .5) / P.FPS)
    if 11 <= b < 36 or b >= 53.25:
        return None
    return FREEZE if i > FREEZE and b < 50 else i


def beat(i):
    return P.b_of((i + .5) / P.FPS)


if __name__ == "__main__":
    if sys.argv[1] == "film":                           # film <threads> <spp> <first,last> ...: what is there already is left alone
        out = P.BUILD / "frames"
        out.mkdir(exist_ok=True)
        want = [i for r in sys.argv[4:] for i in range(*(int(v) for v in r.split(",")))]
        want = [i for i in dict.fromkeys(source(i) for i in want if i < P.NF) if i is not None and not (out / f"{i:04d}.exr").exists()]
        print(len(want), "pictures to do", flush=True)
        w = W.World(674, 1200, int(sys.argv[3]), int(sys.argv[2])) if want else None
        import bpy
        for n, i in enumerate(want):
            if (out / f"{i:04d}.exr").exists():
                continue
            t, c0 = time.time(), time.process_time()
            bpy.context.scene.cycles.seed = i
            scene(w, beat(i))
            tmp = out / f"tmp_{want[0]}.exr"
            w.shoot(tmp)
            (out / f"tmp_{want[0]}_cam.npz").rename(out / f"{i:04d}_cam.npz")
            compact(tmp, out / f"{i:04d}.exr")
            print("PIC", time.strftime("%H:%M:%S"), i, n + 1, "of", len(want), "%.0f s, %.0f s of one core" % (time.time() - t, time.process_time() - c0), flush=True)
        sys.exit()
    out, sc, spp = Path(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    w = W.World(round(P.W * sc / 2) * 2, round(P.H * sc / 2) * 2, spp, int((sys.argv + ["2"])[5]) if len(sys.argv) > 5 else 2)
    for q in sys.argv[4].split(","):
        t = time.time()
        b = float(q)
        scene(w, b)
        t1, c0 = time.time(), time.process_time()
        w.shoot(out / ("%06.2f.exr" % b))
        print("SHOT", q, "set %.1f s, render %.1f s, %.0f s of one core" % (t1 - t, time.time() - t1, time.process_time() - c0), flush=True)
