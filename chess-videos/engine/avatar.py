"""Presenter avatar: parametric pixel art on a 64x64 grid (original character, CC0 by this project).

A frame is described by (expression, mouth level, eyes state, gaze):
  expression : neutral | happy | wink | surprised | thinking | wince | worried | smirk
  mouth      : 0 closed, 1 half open, 2 open (talking)
  eyes       : "open" | "blink"
  gaze       : "center" | "down" (looking at the board) | "up" (thinking)
Everything except eyes / brows / mouth is identical in every frame, so frames can
be cross-faded without the head moving. `frame_rgba()` returns the 64x64 art;
`tile()` upscales it with nearest neighbour (integer factor) onto the slate tile.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

N = 64

PAL = {
    ".": None,
    "O": (30, 22, 24),       # outline
    "s": (241, 192, 152),    # skin
    "S": (252, 216, 182),    # skin highlight
    "k": (222, 160, 120),    # skin shadow
    "K": (186, 122, 90),     # skin deep shadow
    "R": (238, 158, 136),    # blush
    "h": (124, 78, 42),      # hair
    "H": (162, 106, 58),     # hair light
    "L": (202, 148, 90),     # hair highlight
    "d": (90, 54, 28),       # hair dark
    "D": (60, 34, 18),       # hair darkest
    "b": (112, 70, 40),      # beard
    "B": (74, 44, 24),       # beard dark
    "n": (146, 98, 60),      # beard light
    "w": (250, 248, 242),    # eye white
    "v": (214, 206, 200),    # eye white shadow (under the lid)
    "g": (84, 148, 102),     # iris
    "q": (44, 94, 62),       # iris dark
    "p": (24, 18, 18),       # pupil / lash
    "W": (255, 255, 255),    # catch light
    "e": (64, 38, 22),       # eyebrow
    "m": (92, 28, 30),       # mouth inside
    "t": (248, 244, 236),    # teeth
    "u": (210, 204, 198),    # teeth shadow
    "r": (200, 104, 90),     # lip / tongue
    "c": (50, 56, 74),       # hoodie
    "C": (72, 80, 102),      # hoodie light
    "x": (34, 38, 52),       # hoodie dark
    "z": (216, 216, 222),    # drawstring
}

CX = 31.5          # face centre x
EYE_Y = 26         # top row of the eye whites
LEX, REX = 20, 37  # left x of each eye (7 px wide)


def _ell(cx, cy, rx, ry):
    y, x = np.mgrid[0:N, 0:N]
    return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0


def put(g, rows, x0, y0):
    for j, row in enumerate(rows):
        for i, ch in enumerate(row):
            if ch != "-" and 0 <= y0 + j < N and 0 <= x0 + i < N:
                g[y0 + j, x0 + i] = ch


def mirror(rows):
    return [r[::-1] for r in rows]


def _bez(p0, p1, p2, t):
    a, b, c = (1 - t) ** 2, 2 * (1 - t) * t, t * t
    return a * p0[0] + b * p1[0] + c * p2[0], a * p0[1] + b * p1[1] + c * p2[1]


# swept locks: root, control, tip, root width, tip width (back to front)
LOCKS = [
    ((16.5, 25.0), (12.5, 15.0), (17.0, 8.0), 4.2, 1.8),     # left side
    ((46.5, 25.0), (50.0, 15.0), (46.0, 8.5), 4.0, 1.8),     # right side
    ((20.0, 14.0), (16.0, 6.0), (26.5, 3.4), 5.6, 2.0),
    ((25.5, 13.0), (23.0, 4.5), (35.5, 2.4), 6.2, 2.0),
    ((32.0, 12.8), (32.5, 4.5), (43.5, 4.2), 6.2, 2.0),
    ((38.0, 13.6), (41.5, 7.0), (49.5, 8.2), 5.6, 1.8),
    ((42.5, 17.0), (48.0, 12.5), (51.0, 14.8), 4.4, 1.6),
    ((35.0, 7.5), (27.0, 9.5), (21.0, 14.6), 3.6, 1.4),     # fringe swoop over the forehead
]


def _locks(g):
    yy, xx = np.mgrid[0:N, 0:N]
    owner = np.full((N, N), -1)
    across = np.zeros((N, N))
    along = np.zeros((N, N))
    for li, (p0, p1, p2, w0, w1) in enumerate(LOCKS):
        ts = np.linspace(0, 1, 80)
        pts = np.array([_bez(p0, p1, p2, t) for t in ts])
        best = np.full((N, N), 1e9)
        bt = np.zeros((N, N))
        bs = np.zeros((N, N))
        for i, t in enumerate(ts):
            px, py = pts[i]
            tx, ty = pts[min(i + 1, len(ts) - 1)] - pts[max(i - 1, 0)]
            nrm = np.hypot(tx, ty) + 1e-9
            nx, ny = -ty / nrm, tx / nrm
            dx, dy = xx + 0.5 - px, yy + 0.5 - py
            w = (w0 + (w1 - w0) * t ** 1.3) / 2
            sd = np.hypot(dx, dy) / w
            upd = sd < best
            best[upd] = sd[upd]
            bt[upd] = t
            bs[upd] = (np.sign(dx * nx + dy * ny) * sd)[upd]
        m = best <= 1.0
        owner[m] = li
        across[m] = bs[m]
        along[m] = bt[m]
    hair = owner >= 0
    for (y, x) in zip(*np.nonzero(hair)):
        a, t = across[y, x], along[y, x]
        c = "h"
        if a > 0.5:
            c = "d"
        elif a < -0.45 and 0.12 < t < 0.88:
            c = "H"
        if -0.4 < a < 0.1 and 0.3 < t < 0.6:
            c = "L"
        g[y, x] = c
    for (y, x) in zip(*np.nonzero(hair)):
        for dy, dx in ((1, 0), (0, 1), (0, -1)):
            y2, x2 = y + dy, x + dx
            if 0 <= y2 < N and 0 <= x2 < N and 0 <= owner[y2, x2] < owner[y, x] and g[y2, x2] in ("h", "d"):
                g[y2, x2] = "D"


@lru_cache(maxsize=1)
def base() -> np.ndarray:
    g = np.full((N, N), ".", dtype="<U1")
    yy, xx = np.mgrid[0:N, 0:N]
    # hoodie
    torso = _ell(CX, 71.0, 31.5, 17.0) & (yy >= 53)
    g[torso] = "c"
    g[torso & ((xx <= 8) | (xx >= 55))] = "x"
    g[torso & (yy <= 57) & (xx >= 9) & (xx <= 17)] = "C"
    hood = (_ell(CX, 54.5, 15.5, 4.8) & ~_ell(CX, 55.4, 8.6, 3.2)) & (yy >= 51)
    g[hood] = "C"
    g[hood & (xx >= 38)] = "c"
    neck = (xx >= 27) & (xx <= 36) & (yy >= 45) & (yy <= 57) & ~hood
    g[neck] = "k"
    g[neck & (yy >= 53)] = "K"
    g[neck & (xx >= 35)] = "K"
    put(g, ["xxxxxxxxxx", "-xxxxxxxx-", "--xxxxxx--", "---xxxx---"], 27, 58)
    for y in range(58, 64):
        g[y, 25] = "z"
        g[y, 38] = "z"
    # ears
    for cx in (15.6, 47.4):
        g[_ell(cx, 31.5, 2.6, 4.2)] = "s"
    put(g, ["-k", "kK", "kK", "kK", "-k"], 14, 29)
    put(g, ["k-", "Kk", "Kk", "Kk", "k-"], 48, 29)
    # face
    face = _ell(CX, 31.5, 15.6, 17.0)
    g[face] = "s"
    g[face & (xx >= 41)] = "k"
    g[face & (xx >= 45)] = "K"
    g[face & (xx <= 19)] = "k"
    put(g, ["SSSSS", "-SSS"], 24, 16)                          # forehead shine
    put(g, ["RRR", "-R"], 19, 35)                              # blush
    put(g, ["RRR", "R-"], 42, 35)
    # beard
    def beard_top(x):
        d = abs(x - CX)
        if d >= 14.0:
            return 28
        if d >= 12.0:
            return 36
        if d >= 6.5:
            return 39
        return 40
    beard = np.zeros((N, N), bool)
    for x in range(N):
        for y in range(N):
            if face[y, x] and y >= beard_top(x):
                beard[y, x] = True
    beard |= _ell(CX, 46.0, 10.8, 4.6) & (yy >= 40)
    g[beard] = "b"
    # form shading: darker at the sides and bottom, lighter in the middle
    for (y, x) in zip(*np.nonzero(beard)):
        d = abs(x + 0.5 - CX - 1)
        if x >= 42 or y >= 49 or d >= 12:
            g[y, x] = "B"
        elif d <= 2.5 and 47 <= y <= 47:
            g[y, x] = "n"                                     # small lighter chin patch
        elif y <= 41 and d <= 10:
            g[y, x] = "n"                                     # light upper band (form)
    for (y, x) in zip(*np.nonzero(beard)):                     # outline against the skin
        for dy, dx in ((-1, 0), (0, -1), (0, 1)):
            y2, x2 = y + dy, x + dx
            if g[y2, x2] in ("s", "S", "k", "K", "R") and not beard[y2, x2]:
                g[y, x] = "B"
                break
    for x in range(19, 45):                                    # cheek shadow above the beard line
        y = beard_top(x) - 1
        if g[y, x] in ("s", "R"):
            g[y, x] = "k"
    # moustache
    put(g, ["----BBBBBBBB----",
            "--BBBbbbbbbBBB--",
            "-BB----------BB-"], 24, 39)
    # nose
    put(g, ["---k",
            "---k",
            "---kk",
            "---kk",
            "SS-kK",
            "-kkKK"], 29, 31)
    # hair: dark mass behind the locks, then the locks
    back = _ell(CX, 12.5, 16.5, 9.0) & ~(face & (yy >= 15))
    g[back] = "d"
    _locks(g)
    return g


# ------------------------------------------------------------------ features
def _brow(g, x0, y_out, y_in, left=True, thick=2, length=8):
    """Thick brow from the outer end to the inner end (linear slant)."""
    for i in range(length):
        f = i / (length - 1)
        x = x0 + i if left else x0 + length - 1 - i
        y = round(y_out + (y_in - y_out) * f)
        for k in range(thick):
            g[y + k, x] = "e"
    # taper the outer tip (only the upper row stays)
    xo = x0 if left else x0 + length - 1
    g[round(y_out) + thick - 1, xo] = "s"


BROWS = {  # (outer y, inner y) for left, right ; smaller y = higher
    "neutral": ((22, 22), (22, 22)),
    "raised": ((19, 19), (19, 19)),
    "thinking": ((23, 23), (19, 20)),        # left low/flat, right raised
    "wince": ((23, 20), (23, 20)),           # inner ends up and together
    "worried": ((24, 19), (24, 19)),
    "smirk": ((22, 22), (19, 20)),
    "happy": ((21, 20), (21, 20)),
}


def brows(g, kind):
    (lo, li), (ro, ri) = BROWS[kind]
    together = 1 if kind == "wince" else 0
    _brow(g, LEX - 1 + together, lo, li, left=True)
    _brow(g, REX + 0 - together, ro, ri, left=False)


def _eye(g, x0, kind, gaze, left):
    gx, gy = {"center": (0, 0), "down": (0, 1), "up": (1 if left else 1, -1), "side": (-1, 0)}[gaze]
    if kind in ("open", "wide", "half"):
        top = EYE_Y - (1 if kind == "wide" else 0)
        rows = 5 if kind == "wide" else 4
        # lash line
        put(g, ["-ppppp-"], x0, top - 1)
        g[top - 1, x0 + (6 if left else 0)] = "p"          # outer lash flick
        for r in range(rows):
            put(g, ["wwwwwww" if 0 < r < rows - 1 else "-wwwww-"], x0, top + r)
        g[top, x0 + 1:x0 + 6] = "v"                         # shadow under the upper lid
        # iris 3 wide (x) x 3-4 tall + pupil + catch light
        ix = x0 + 2 + gx
        iy = top + (0 if kind == "wide" else 0) + gy + (1 if kind == "wide" else 0)
        ih = 3 if kind != "half" else 2
        for r in range(ih):
            for c in range(3):
                g[iy + r, ix + c] = "q" if r == 0 else "g"
        g[iy + 1 if ih > 2 else iy, ix + 1] = "p"
        g[iy, ix + (2 if left else 0)] = "W"
        if kind == "half":                                   # heavy upper lid (smug / alert)
            put(g, ["ppppppp"], x0, top)
    elif kind == "blink":
        put(g, ["-kkkkk-", "-kkkkk-", "pppppp-" if left else "-pppppp"], x0, EYE_Y)
    elif kind == "happy":                                    # closed arcs ^ ^
        put(g, ["-------", "--ppp--", "-p---p-", "p-----p"], x0, EYE_Y)
    elif kind == "squeeze":                                  # wince > <
        rows = ["pp-----", "--ppp--", "pp-----"] if left else mirror(["pp-----", "--ppp--", "pp-----"])
        put(g, rows, x0, EYE_Y + 1)


EYES = {  # expression -> (left kind, right kind)
    "neutral": ("open", "open"),
    "surprised": ("wide", "wide"),
    "thinking": ("open", "open"),
    "wince": ("squeeze", "squeeze"),
    "worried": ("open", "open"),
    "smirk": ("half", "open"),
    "happy": ("happy", "happy"),
    "wink": ("open", "happy"),
}


def eyes(g, expr, state, gaze):
    lk, rk = EYES[expr]
    if state == "blink":
        lk = "blink" if lk in ("open", "wide", "half") else lk
        rk = "blink" if rk in ("open", "wide", "half") else rk
    _eye(g, LEX, lk, gaze, True)
    _eye(g, REX, rk, gaze, False)


# mouth shapes: family -> [closed, half, open]; centred under the nose
MOUTHS = {
    "neutral": [["--mmmmmmmmmm--", "---rrrrrrrr---"],
                ["--mmmmmmmmmm--", "--mttttttttm--", "---mmrrrrmm---", "----rrrrrr----"],
                ["--mmmmmmmmmm--", "-mttttttttttm-", "-mmmmmmmmmmmm-", "-mmmrrrrrrmmm-", "--mmmmmmmmmm--", "----rrrrrr----"]],
    "smile": [["m------------m", "-mmmmmmmmmmmm-", "---rrrrrrrr---"],
              ["mm----------mm", "-mttttttttttm-", "--mmmrrrrmmm--", "----rrrrrr----"],
              ["mm----------mm", "-mttttttttttm-", "-mmmmmmmmmmmm-", "--mmrrrrrrmm--", "----rrrrrr----"]],
    "grin": [["mm------------mm", "-mtttttttttttttm-"[:16], "--mmmmmmmmmmmm--", "---mmrrrrrrmm---", "-----rrrrrr-----"],
             ["mm------------mm", "-mttttttttttttm-", "-mmmmmmmmmmmmmm-", "--mmmrrrrrrmmm--", "----rrrrrrrr----"],
             ["mm------------mm", "-mttttttttttttm-", "-mmmmmmmmmmmmmm-", "-mmmmrrrrrrmmmm-", "--mmmmmmmmmmmm--", "----rrrrrrrr----"]],
    "smirk": [["-------------m", "--mmmmmmmmmmm-", "----rrrrrrr---"],
              ["-------------m", "--mmmmmmmmmmm-", "--mtttttttmm--", "---mmrrrrm----", "----rrrrr-----"],
              ["-------------m", "--mmmmmmmmmmm-", "--mttttttttm--", "--mmrrrrrmm---", "---mmmmmmm----", "----rrrrr-----"]],
    "o": [["---rrrr---", "--mmmmmm--", "--mmmmmm--", "--mmmmmm--", "---rrrr---"],
          ["---rrrr---", "-mmmmmmmm-", "-mmmmmmmm-", "-mmmmmmmm-", "-mmrrrrmm-", "---rrrr---"],
          ["---rrrr---", "-mmmmmmmm-", "-mmmmmmmm-", "-mmmmmmmm-", "-mmmmmmmm-", "-mmrrrrmm-", "---rrrr---"]],
    "pressed": [["----mmmmmmm---", "-----rrrrr----"],
                ["---mmmmmmmm---", "---mttttttm---", "----rrrrrr----"],
                ["---mmmmmmmm---", "---mttttttm---", "---mmrrrrmm---", "----rrrrrr----"]],
    "grimace": [["m--------------m", "-mttttttttttttm-", "-mutututututum-"[:16].ljust(16, "-"), "--mmmmmmmmmmmm--"],
                ["m--------------m", "-mttttttttttttm-", "-mutututututum--", "-mmmmmmmmmmmmmm-", "--rrrrrrrrrrrr--"],
                ["m--------------m", "-mttttttttttttm-", "-mmmmmmmmmmmmmm-", "-mutututututum--", "--rrrrrrrrrrrr--"]],
    "small": [["----mmmmmm----", "---m------m---", "----rrrrrr----"],
              ["----mmmmmm----", "---mmmmmmmm---", "----rrrrrr----"],
              ["----mmmmmm----", "---mmmmmmmm---", "---mmrrrrmm---", "----rrrrrr----"]],
}
MOUTH_OF = {
    "neutral": "neutral", "happy": "grin", "wink": "smile", "surprised": "o", "thinking": "pressed",
    "wince": "grimace", "worried": "small", "smirk": "smirk",
}
BROW_OF = {
    "neutral": "neutral", "happy": "happy", "wink": "neutral", "surprised": "raised", "thinking": "thinking",
    "wince": "wince", "worried": "worried", "smirk": "smirk",
}
EXPRESSIONS = tuple(MOUTH_OF)


def mouth(g, expr, level):
    rows = MOUTHS[MOUTH_OF[expr]][level]
    w = len(rows[0])
    x0 = int(round(CX + 0.5 - w / 2))
    put(g, rows, x0, 42)


def outline(g):
    filled = g != "."
    o = g.copy()
    ys, xs = np.nonzero(~filled)
    for y, x in zip(ys, xs):
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            y2, x2 = y + dy, x + dx
            if 0 <= y2 < N and 0 <= x2 < N and filled[y2, x2]:
                o[y, x] = "O"
                break
    return o


@lru_cache(maxsize=512)
def frame_rgba(expr: str = "neutral", level: int = 0, state: str = "open", gaze: str = "center") -> Image.Image:
    if expr not in MOUTH_OF:
        expr = "neutral"
    g = base().copy()
    brows(g, BROW_OF[expr])
    eyes(g, expr, state, gaze)
    mouth(g, expr, level)
    g = outline(g)
    img = np.zeros((N, N, 4), np.uint8)
    for k, col in PAL.items():
        if col is not None:
            img[g == k, :3] = col
            img[g == k, 3] = 255
    return Image.fromarray(img, "RGBA")


@lru_cache(maxsize=512)
def tile(expr="neutral", level=0, state="open", gaze="center", size=182, bg=(55, 64, 80), radius=16):
    """Opaque-cornered tile image (RGBA, rounded corners transparent)."""
    art = frame_rgba(expr, level, state, gaze)
    k = -(-size // N)
    big = art.resize((N * k, N * k), Image.NEAREST)
    off = (N * k - size) // 2
    big = big.crop((off, off, off + size, off + size))
    t = Image.new("RGBA", (size, size), bg + (255,))
    t = Image.alpha_composite(t, big)
    ss = 4
    m = Image.new("L", (size * ss, size * ss), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, size * ss - 1, size * ss - 1), radius=radius * ss, fill=255)
    t.putalpha(m.resize((size, size), Image.LANCZOS))
    return t
