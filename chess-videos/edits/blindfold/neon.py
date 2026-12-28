"""The pieces as thin lines of light, traced from the very same solids as the photo pieces (photo_set/solids.py, compact set).
line drawing -> strokes (numpy polylines in board squares, foot at 0,0, y up)"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "photo_set"))
import solids as S                                      # noqa: E402

PITCH = math.radians(14)                                # the photo pieces are seen from 14 degrees above
CP, SP = math.cos(PITCH), math.sin(PITCH)
TEAL = np.array([38, 226, 200], np.float32)             # RGB, our own shade
YAW = math.radians(18)


def outline(p, y0, y1, n=60):
    """right silhouette of a turned part between two heights: radius as a function of height"""
    m = (p[:, 1] >= y0 - 1e-6) & (p[:, 1] <= y1 + 1e-6)
    return p[m]


def ellipse(r, y, a0=0.0, a1=2 * math.pi, n=48):
    t = np.linspace(a0, a1, n)
    return np.c_[r * np.cos(t), y * CP + r * np.sin(t) * SP]


def side(p):
    """both silhouettes of a profile piece, foot to top"""
    p = p[p[:, 1] > .012] if p[0, 1] < .012 else p
    q = np.c_[p[:, 0], p[:, 1] * CP]
    return [q, q * [-1, 1]]


def pieces():
    pr = S.profiles_compact()
    out = {}
    front = (math.pi, 2 * math.pi)                      # the visible front half of a ring
    ring = lambda r, y: ellipse(r, y, *front)
    # pawn
    p = pr[1]
    head = [np.c_[.152 * np.cos(t), .528 * CP + .152 * np.sin(t)] for t in [np.linspace(-1.05, math.pi + 1.05, 50)]]
    out[1] = side(outline(p, 0, .40)) + head + [ring(.29, .015), ring(.225, .148), ring(.19, .374)]
    # rook
    p = pr[4]
    body = side(outline(p, 0, .775))
    top = ellipse(.292, .775, 0, 2 * math.pi, 73)
    gaps = [ellipse(.292, .775, a - .20, a + .20, 5) for a in np.arange(6) * math.pi / 3 + .3]
    cren = []
    pts = []
    for k in range(6):                                  # battlements: up and down along the front rim
        a0, a1 = math.pi + k * math.pi / 6, math.pi + (k + 1) * math.pi / 6
        h = .775 if k % 2 == 0 else .690
        pts.append(ellipse(.292, h, a0, a1, 6))
    cren.append(np.vstack(pts))
    out[4] = side(outline(p, 0, .690)) + [np.array([[.292, .690 * CP], [.292, .775 * CP]]), np.array([[-.292, .690 * CP], [-.292, .775 * CP]])] + cren + \
        [ellipse(.292, .775, 0, math.pi, 30), ring(.335, .015), ring(.254, .148), ring(.272, .515)]
    # bishop
    p = pr[3]
    c, s = math.cos(.62), math.sin(.62)
    o = np.array([.085, .600 * CP])
    slit = np.array([o + np.array([c, s]) * u for u in np.linspace(-.02, .185, 8)])
    ball = np.c_[.053 * np.cos(np.linspace(0, 2 * math.pi, 24)), .862 * CP + .053 * np.sin(np.linspace(0, 2 * math.pi, 24))]
    out[3] = side(outline(p, 0, .826)) + [ball, slit, ring(.325, .015), ring(.246, .148), ring(.217, .382)]
    # queen: silhouette, points with beads
    p = pr[5]
    n, w = 8, 2 * math.pi / 8
    crown, beads = [], []
    ang = [a for k in range(-1, 9) for a in [math.pi - .17 + math.pi / n + k * w] if math.pi - .12 < a < 2 * math.pi + .12]
    row = []
    for a in ang:
        tip = np.array([.335 * math.cos(a), .850 * CP + .335 * math.sin(a) * SP])
        b = a + w / 2
        val = np.array([.30 * math.cos(b), .735 * CP + .30 * math.sin(b) * SP])
        row += [tip, val]
        t = np.linspace(0, 2 * math.pi, 16)
        beads.append(tip + .040 * np.c_[np.cos(t), np.sin(t)] + [0, .018])
    crown.append(np.vstack([[-.232, .665 * CP], np.array(row[:-1]), [.232, .665 * CP]]))
    t = np.linspace(0, 2 * math.pi, 20)
    out[5] = side(outline(p, 0, .70)) + crown + beads + [np.c_[.055 * np.cos(t), .905 * CP + .055 * np.sin(t)], ring(.355, .015), ring(.270, .148), ring(.255, .422)]
    # king: silhouette, dome, cross
    p = pr[6]
    y = .918 * CP
    q = .032
    cr = [(-q, -.095), (-.055, -.112), (.055, -.112), (q, -.03), (q + .004, -q), (.112, -.055), (.112, .055), (q, q), (.055, .112), (-.055, .112), (-q, q), (-.112, .055), (-.112, -.055), (-q, -q), (-q, -.095)]
    cr = [(-q, -.112), (-q, -q), (-.112, -.052), (-.112, .052), (-q, q), (-.052, .112), (.052, .112), (q, q), (.112, .052), (.112, -.052), (q, -q), (q, -.112)]
    dome = outline(p, .728, .82)
    out[6] = side(outline(p, 0, .728)) + [np.vstack([np.c_[dome[:, 0], dome[:, 1] * CP], (np.c_[dome[:, 0], dome[:, 1] * CP] * [-1, 1])[::-1]]), np.array(cr) + [0, y],
                                          ring(.355, .015), ring(.272, .148), ring(.262, .427), ring(.295, .722)]
    # knight: his outline and the carved strokes, foreshortened by the turn of 18 degrees
    g, y0 = S.FE[1, 2, 1], S.FE[1, 2, 0]
    f = lambda a: np.c_[np.asarray(a)[:, 0] * g * math.cos(YAW), ((np.asarray(a)[:, 1] - .27) * g + y0) * CP]
    k = f(S.knight_outline())
    eye = np.c_[-.172 + .044 * np.cos(t) * math.cos(.58) - .021 * np.sin(t) * math.sin(.58), .868 + .044 * np.cos(t) * math.sin(.58) + .021 * np.sin(t) * math.cos(.58)]
    mane = [f(S.smooth(a, 8)) for a, _, _ in S.GROOVES[1:2] + S.GROOVES[3:9]]
    nose = [f(np.array([[-.335, .655], [-.318, .668], [-.303, .655]])), f(S.smooth([(-.363, .601), (-.312, .592), (-.262, .612)], 8))]
    pb = pr[2]
    base = side(outline(pb, 0, .150))
    out[2] = [k] + base + [f(eye)] + nose + mane + [ring(.335, .015), ring(.262, .148)]
    return out


def resample(p, step=.012):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if d[-1] < 1e-6:
        return p, 0
    t = np.linspace(0, d[-1], max(2, int(d[-1] / step) + 1))
    return np.c_[np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])], d[-1]


_p = None


def strokes(kind):
    global _p
    if _p is None:
        _p = {k: [resample(np.asarray(a, float)) for a in v] for k, v in pieces().items()}
    return _p[kind]


def draw(kind, u, stage=1.0, w=2.4, size=1.30):
    """coverage maps at u px per square (square picture of `size` squares, foot at x centre, y = .86):
    line core, filled body.  stage 0..1: how much of the drawing exists already"""
    n = int(round(size * u))
    ox, oy = n / 2, n * .86
    line = np.zeros((n, n), np.uint8)
    st = strokes(kind)
    tips = []
    for i, (p, L) in enumerate(st):
        d = min(.30, .04 * i)                            # strokes start one after the other
        k = np.clip((stage - d) / (1 - d) * 1.0, 0, 1)
        m = int(round(k * (len(p) - 1)))
        if m < 1:
            continue
        q = np.c_[ox + p[:m + 1, 0] * u, oy - p[:m + 1, 1] * u]
        cv2.polylines(line, [np.round(q * 16).astype(np.int32)], False, 255, max(1, int(round(w))), cv2.LINE_AA, 4)
        if k < 1:
            tips.append(q[-1])
    body = np.zeros((n, n), np.uint8)
    if kind == 2:
        ps = [st[0][0], np.vstack([st[1][0], st[2][0][::-1]])]
    else:
        ps = [np.vstack([st[0][0], st[1][0][::-1]])]
        if kind == 1:
            ps.append(st[2][0])
        if kind == 6:
            ps += [st[2][0], st[3][0]]
        if kind == 5:
            ps.append(np.vstack([st[2][0], [[.12, .62], [-.12, .62]]]))
        if kind == 4:
            ps.append(np.vstack([st[4][0], [[.29, .6], [-.29, .6]]]))
    for q in ps:
        cv2.fillPoly(body, [np.round(np.c_[ox + q[:, 0] * u, oy - q[:, 1] * u] * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return line, body, tips


if __name__ == "__main__":
    u = 230
    rows = []
    for his in (True, False):
        r = []
        for k in (1, 2, 3, 4, 5, 6):
            l, b, _ = draw(k, u, 1.0 if his else 1.0, w=3.0)
            l, b = l / 255., b / 255.
            g = cv2.GaussianBlur(l, (0, 0), 5) * 2.2 + cv2.GaussianBlur(l, (0, 0), 16) * 2.6
            col = TEAL / 255 if his else np.array([.62, .68, .70])
            im = (g[..., None] * col * (.50 if his else .16) + b[..., None] * col * (.13 if his else .0) + l[..., None] * (col * .35 + .75 if his else col * 1.05))
            r.append(im)
        rows.append(np.hstack(r))
    cv2.imwrite("/tmp/claude-0/s/831845427474/scratchpad/blind/neon.png", (np.clip(np.vstack(rows), 0, 1)[..., ::-1] * 255).astype(np.uint8))
