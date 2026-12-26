"""The threads: from the squares of the gifts and the bishop to his hands, and the long tails he drags. Everything is a function of the time."""
import numpy as np

from scipy.ndimage import gaussian_filter1d

import plan3d as P

K = 72                                                   # points a thread
HOLD = {-1: ("b5", "d7", "b8"), 1: ("g5", "e8", "d7")}   # what each hand holds
PIECES = [(q, .37) for q in "a7 f7 g7 h7 e6 e5 e4 a2 b2 c2 f2 g2 h2 c1 f8 h8".split()]
LET = dict(d7=(P.STEPS[-3] - .2, P.STEPS[-2] - .35), e8=(P.STEPS[-2], P.STEPS[-1] - .1))      # let go when he comes so near that they would curl
NT, NH = 32, 6                                           # tails a hand, threads a source
_r = np.random.default_rng(7)
_tail = {s: [dict(l=_r.uniform(3.2, 6.4), w=v + _r.normal(0, .05), a=_r.uniform(0, 6.3, 3), f=_r.uniform(.6, 1.5, 3), amp=_r.uniform(.05, .17), lum=_r.uniform(.35, 1.0) ** 1.4,
                  d=_r.uniform(.55, 1.5), g=_r.random(3), gold=i % 6 == 2, R=_r.uniform(.75, 1.25), fork=_r.uniform(-1, 1), br=np.radians(7 + 15.5 * (i % 7) + _r.normal(0, 1.6))) for i, v in enumerate(np.linspace(-1, 1, NT))] for s in (-1, 1)}
_held = {s: [[dict(o=_r.normal(0, .07, 2), a=_r.uniform(0, 6.3, 2), f=_r.uniform(1.5, 4, 2), amp=_r.uniform(.02, .07), lum=_r.uniform(.4, 1), gold=i % 6 == 1, sag=_r.uniform(1.5, 2.6)) for i in range(NH)]
             for _ in HOLD[s]] for s in (-1, 1)}


def _round(q, body=None, r0=.0):
    """threads lie round the pieces, not through them"""
    for n, r in PIECES:
        c = np.array(P.sq(n))
        d = q[:, :2] - c
        l = np.hypot(*d.T)
        m = l < r * 1.8
        if m.any():
            k = np.sqrt(l[m] ** 2 + r * r * np.exp(-(l[m] / r) ** 2))
            q[m, :2] = c + d[m] / np.maximum(1e-3, l[m])[:, None] * k[:, None]
    if body is not None:
        d = q[:, :2] - body
        l = np.hypot(*d.T)
        m = l < r0 * 2
        k = np.sqrt(l[m] ** 2 + r0 * r0 * np.exp(-(l[m] / r0) ** 2))
        q[m, :2] = body + d[m] / np.maximum(1e-3, l[m])[:, None] * k[:, None]
    return q


def grab(t, s):
    """where the bundle of the left (-1) or right side is held. In the spin on d8 it stays on its side of the board until the other hand arrives there"""
    a = float(P.span(t, P.TURN[0] - .03, P.TURN[0] + .13))
    b = float(P.span(t, P.TURN[1] - .15, P.TURN[1] + .03))
    g = P.world(t, P.arm(t, s)[0])
    if a == 0:
        return g
    side = np.array([-.5 + s * .60, 3.44, .62])
    return (g * (1 - a) + side * a) * (1 - b) + P.world(t, P.arm(t, -s)[0]) * b


def flare(t):
    """the kick of d8 runs through all threads"""
    d = t - P.STEPS[-1] + 1 / P.FPS
    return 0.0 if d < 0 else float(min(1, d * P.FPS) * np.exp(-max(0, d - .10) / .22))


def crown(c, th, r, dy=0.0):
    """a point in the crown behind him: angle from straight up, share of its size"""
    return c + np.array([np.sin(th) * r * 1.34, .50 + dy, .66 + np.cos(th) * r * 1.72 + .10 * r * np.sin(th) ** 2])


def _smooth(q, s=1.6):
    e = gaussian_filter1d(q, s, axis=0, mode="nearest")
    w = P.clamp(np.minimum(np.arange(K), np.arange(K)[::-1]) / 5)[:, None]
    return q * (1 - w) + e * w


_twig = [dict(i=_r.random(), r=_r.uniform(.50, .93), b=_r.choice([-1, 1]) * _r.uniform(.15, .62), l=_r.uniform(.16, .46), dy=_r.normal(0, .25), lum=_r.uniform(.3, .9), t=_r.uniform(0, .3), gold=i % 5 == 2) for i in range(190)]


def bez(p, u):
    """smooth curve through control points (B-spline like, ends fixed)"""
    from kit import spline
    q = spline(p, 16)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return np.stack([np.interp(u * d[-1], d, q[:, k]) for k in range(3)], 1)


def threads(t):
    """points (n, K, 3), radius (n, K), light (n, K) 0 = dead and grey, gold (n)"""
    X, R, L, G = [], [], [], []
    u = np.linspace(0, 1, K)
    grip = float(P.span(t, P.GRIP - .22, P.GRIP + .10))
    pull = float(P.span(t, P.GRIP - .10, P.GO + .5))
    tree = (t - P.SIT + .14) / .95                       # he has drawn the tails in; now they grow out behind him
    run = max(0.0, t - P.GRIP + .06) * 3.6               # how far the light has run from the hands
    beats = [P.GRIP] + P.STEPS + [P.SIT]
    M = P.frame(t)
    body = M[:2, 3]
    pulse = lambda d: sum(np.exp(-((d - 4.2 * (t - b)) / .32) ** 2) * np.exp(-(t - b) * 1.2) for b in beats if t > b)
    seat = np.array([*P.sq("d8"), 0.0])
    boughs = []
    for s in (-1, 1):
        hand = grab(t, s)
        low = np.array([hand[0], hand[1], .02])
        end = low * (1 - grip) + hand * grip
        # to the sources
        for n, fs in zip(HOLD[s], _held[s]):
            c = np.array(P.sq(n))
            for f in fs:
                a = np.array([*(c + f["o"]), .012])
                if n == "e8":
                    near = float(P.span(t, P.STEPS[-3], P.STEPS[-1]))      # he holds the king by his waist
                    a[2] = .03 + (.62 + 0.6 * f["o"][0]) * near
                    a[:2] = c + np.array([-.38 + .24 * near, -.05]) + f["o"] * .25
                q = a + (end - a) * u[:, None]
                flat = 9 - (9 - f["sag"]) * pull
                flat += (1.12 - flat) * pull * float(P.clamp(1.6 - np.hypot(*(end - a)[:2]) / 1.3))      # short ones are straight
                q[:, 2] = a[2] + (end[2] - a[2]) * u ** flat
                dv = (end - a)[:2]
                nn = np.array([-dv[1], dv[0]]) / max(1e-3, np.hypot(*dv))
                l = np.hypot(*dv)
                amp = f["amp"] * (2.3 - 1.9 * pull) * min(1.0, l / 2.5) ** 2
                w = amp * np.sin(np.pi * u) * (np.sin(u * l * f["f"][0] + f["a"][0]) + .6 * np.sin(u * l * f["f"][1] * 1.7 + f["a"][1]))
                q[:, :2] += w[:, None] * nn
                q = _smooth(_round(q))
                d = (1 - u) * l
                X.append(q)
                on = P.clamp((run - d) / .5)
                if n in LET:                             # he stands behind it at the end: let go
                    on = on * (1 - P.span(t, *LET[n]))
                L.append(on * f["lum"] * (.75 + 1.1 * pulse(d)))
                R.append((.0014 + .0018 * f["lum"]) * np.ones(K) * (1 if n not in LET else 1 - float(P.span(t, *LET[n]))))
                G.append(f["gold"])
        # the tails
        for f in _tail[s]:
            d = u * f["l"] * (1 - .985 * float(P.span(t, P.TURN[0], P.SIT - .04)))                               # distance from the hand along the thread
            k = P.clamp(d / f["d"])
            slack = 1.7 - 1.0 * pull
            y = end[1] - d * (1 - .10 * (1 - pull))
            wy = y * 1.0
            wave = sum(np.sin(wy * f["f"][j] * (1.2 + j) * 1.6 + f["a"][j]) / (1 + j) for j in range(3)) * f["amp"] * slack
            spread = f["w"] * (.10 + .62 * P.clamp(d / 3.2) ** 1.15 * (1 + .12 * d))
            x = end[0] + s * .10 * k + spread * P.ease(d / 1.6) + wave * k
            z = .012 + .010 * f["g"][0] + (end[2] - .012) * (1 - k) ** (2.2) + .03 * np.sin(np.pi * P.clamp(d / f["d"] / 1.6)) * f["g"][1] * pull
            q = np.stack([x, y, z], 1)
            q[:, :2] = np.where(k[:, None] > .5, _round(q.copy())[:, :2], q[:, :2])
            # board edge: the tails slide over it down to the table
            q[:, 2] += .020 * P.ease((-3.90 - q[:, 1]) / .08)      # over the raised frame, not through it
            q[:, 2] -= .19 * P.ease((-4.355 - q[:, 1]) / .16)
            e = 1.0
            if tree > 0:
                side = float(s)
                th = side * abs(f["br"])                 # each hand has its half of the crown
                r2 = .74 + .30 * f["g"][1]
                cp = [hand, hand + [-side * .12, .26, -.06], seat + [side * .17, .42, .50 + .06 * f["g"][2]], crown(seat, th * .9, .30, .0), crown(seat, th * .96, .52, .03 * f["fork"]), crown(seat, th + .05 * f["fork"], .70, .08 * f["fork"]),
                      crown(seat, th + .20 * f["fork"], r2, .18 * f["fork"])]
                T = bez(cp, u)
                gr = float(1 - (1 - P.clamp(tree)) ** 2.4) * u
                T = np.stack([np.interp(gr, u, T[:, k]) for k in range(3)], 1)
                boughs.append(T)
                T[:, 0] += .014 * np.sin(u * 9 * f["f"][0] + f["a"][0] + t * .9) * u ** 2
                T[:, 2] += .014 * np.sin(u * 8 * f["f"][1] + f["a"][1] + t * .7) * u ** 2
                q = T
            q = _smooth(q)
            X.append(q)
            on = P.clamp((run - d) / .5)
            fade = 1 - .85 * u ** 2.5
            L.append(on * f["lum"] * fade * (.80 + 1.2 * pulse(d)))
            R.append((.0011 + .0026 * f["lum"] ** 2) * (1 - .55 * u))
            G.append(f["gold"])
    # the twigs of the crown grow when he sits
    for f in _twig:
        g = float(P.span(t, P.SIT + .02 + f["t"] + .3 * f["r"], P.SIT + .67 + f["t"] + .3 * f["r"]))
        s = u * g
        if boughs and g > 0:                             # each one leaves a bough where it is, the way the bough runs, and bends off
            T = boughs[int(f["i"] * len(boughs))]
            k = int(f["r"] * (K - 2))
            d = T[k + 1] - T[k - 1]
            d = d / max(1e-6, np.linalg.norm(d))
            nrm = np.array([d[2], 0, -d[0]])
            q = T[k] + (d * np.sin(s * 1.1)[:, None] / 1.1 + nrm * (f["b"] * s ** 1.6 * 1.3)[:, None] + np.array([0, f["dy"], 0]) * s[:, None]) * f["l"]
        else:
            q = np.zeros((K, 3)) + [seat[0], seat[1], -9] + u[:, None] * .01
        X.append(q)
        L.append(f["lum"] * (1 - .75 * u ** 2) * min(1, g * 3) * np.ones(K))
        R.append((.0010 + .0012 * f["lum"]) * (1 - .6 * u))
        G.append(f["gold"])
        # a small light at its end: one of the many mates that could have been
        v = np.linspace(-1, 1, K)
        rb = (.0030 + .0065 * f["lum"] ** 3) * g
        X.append(q[-1] + v[:, None] * [0, 0, rb])
        R.append(rb * np.sqrt(np.maximum(0, 1 - v ** 2)) + 1e-5)
        L.append(np.full(K, (1.0 + .5 * f["lum"]) * P.ease((g - .8) / .2)))
        G.append(f["gold"] or f["lum"] > .72)
    return np.array(X), np.array(R), np.array(L) * (1 + .6 * flare(t)), np.array(G)
