"""Every word on the screen.  Type stands still on the screen from the moment it has slid in until it slides out: no camera moves it.

scene, first beat, last beat, beats to slide in, [(words, x, baseline, size, ink, side it comes from)]
"""
from functools import lru_cache

K, R = "black", "red"
CAPS = [
    ("hook", 360, 499, 0, [("\u201cthere are two kinds of", 60, 262, 86, K, 0), ("sacrifices:", 98, 452, 186, K, 0), ("correct ones,", 98, 640, 148, K, 0), ("and ", 98, 850, 174, K, 0), ("mine.\u201d", "after", 850, 174, R, 0),
                           ("mikhail tal, as reported", 98, 960, 60, K, 0)]),
    ("throne", 371.0, 499, .9, [("at 23 he was", 64, 204, 150, K, 1), ("world", 64, 372, 186, K, -1), ("champion.", 64, 544, 186, K, 1)]),
    ("throne", 375.0, 499, .5, [("for one year.", 64, 712, 150, K, 1)]),
    ("board", 380.7, 387.6, 1.0, [("varna, 1962.", 64, 292, 158, K, 1), ("he was 25.", 64, 500, 190, K, -1)]),
    ("board", 393.9, 400.9, 1.0, [("he gave", 64, 292, 220, K, 1), ("a pawn.", 64, 500, 220, K, -1)]),
    ("board", 403.9, 410.5, 1.0, [("he hid", 64, 292, 220, K, 1), ("his king.", 64, 500, 210, K, -1)]),
    ("board", 415.6, 424.0, .9, [("he gave", 64, 292, 220, K, 1), ("his queen.", 64, 500, 186, R, -1)]),
    ("dark", 425.3, 499, 0, [("take the bishop,", 64, 300, 124, "chalk", 0), ("lose the queen.", 64, 490, 128, "chalkred", 0)]),
    ("board", 437.9, 444.6, .8, [("he took", 64, 292, 220, K, 1), ("black\u2019s queen.", 64, 500, 140, K, -1)]),
    ("board", 445.7, 453.6, 1.0, [("he offered two", 64, 292, 138, K, 1), ("more pieces.", 64, 500, 156, K, -1)]),
    ("last", 456.3, 462.9, .4, [("23 moves later,", 70, 236, 118, K, 0)]),
    ("last", 457.9, 462.9, .3, [("black", 70, 430, 220, K, 0), ("resigned.", 70, 630, 200, K, 0)]),
    ("last", 462.9, 499, .35, [("30 years later", 70, 226, 116, K, 0), ("he beat", 70, 392, 176, K, 0), ("kasparov.", 70, 566, 176, K, 0), ("he never", 70, 702, 116, K, 0), ("stopped playing.", 70, 822, 116, K, 0)]),
    ("last", 458.5, 499, .6, [("CamefromXegave", 64, 1730, 36, "small", 0), ("tal \u2013 hecht, varna 1962", 64, 1780, 36, "small", 0), ("tal \u2013 kasparov, moscow blitz 1992", 64, 1830, 36, "small", 0)]),
]
OUT = .75                                               # beats to slide or fade out


def parts(m):
    import cv2
    return cv2.connectedComponents((m > .30).astype("uint8"))[0] - 1


@lru_cache(None)
def track(s, size):
    """the tightest letter spacing at which no two letters of this line touch"""
    from draw import line
    w = 640 if size < 70 else 800
    for t in (-.028, -.024, -.020, -.016, -.012, -.008, -.004, 0.0):
        if parts(line(s, size, w, t)[0]) == sum(parts(line(q, size, w, t)[0]) for q in s if q != " "):
            return t
    return .004


def place(lines):
    """x of every line in px ("after" = follows the line before it)"""
    from draw import width
    out, end = [], 0
    for s, x, y, size, ink, side in lines:
        if x == "after":
            x = end
        out.append((s, x, y, size, ink, side))
        end = x + width(s, size, track=track(s, size)) + (track(s, size) + (.07 if s.endswith(" ") else 0)) * size
    return out


def motion(b, b0, b1, come, side, far=1250.0):
    """offset in px and alpha at beat b; side 0 = fades instead of sliding"""
    u = min(1.0, max(0.0, (b - b0) / come)) if come else 1.0
    v = min(1.0, max(0.0, (b - b1 + OUT) / OUT))
    if side == 0:
        return 0.0, u * u * (3 - 2 * u) * (1 - v * v * (3 - 2 * v))
    return side * (far * (1 - u) ** 5 - far * v ** 3), 1.0


def speed(b, *a, d=.06):
    import plan as P
    return (motion(b + d, *a)[0] - motion(b - d, *a)[0]) / (2 * d) / P.T / P.FPS
