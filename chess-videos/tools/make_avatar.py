#!/usr/bin/env python3
"""Author the presenter avatar as pixel art (original character, CC0 by this project).

The bust is built on a 48x48 palette-indexed grid:
  * hair = swept locks, each a tapered curved stroke with its own highlight /
    shadow clusters (gives an irregular, hand-drawn silhouette),
  * face / ears / neck / hoodie from simple shapes with 2-3 shade levels,
  * beard with a dark outline, lighter chin patch and moustache,
  * hand-placed eye / brow / mouth sprites per expression,
  * automatic 1-px dark outline.
All expression frames share the identical base so only eyes/brows/mouth change.

Outputs assets/avatar/<expression>[_talk_mid|_talk|_blink].png (192x192 = 48 px * 4,
transparent background) and build/avatar_candidates.png (sheet at 1x and at the
real on-screen size).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
N = 48
SCALE = 4

PAL = {
    ".": None,
    "O": (28, 20, 22),       # outline
    "s": (240, 190, 150),    # skin
    "S": (252, 214, 178),    # skin highlight
    "k": (218, 156, 116),    # skin shadow
    "K": (182, 118, 86),     # skin deep shadow
    "R": (236, 160, 140),    # cheek blush
    "h": (128, 80, 44),      # hair
    "H": (166, 110, 62),     # hair light
    "L": (204, 150, 92),     # hair highlight
    "d": (92, 56, 30),       # hair dark
    "D": (62, 36, 20),       # hair darkest
    "b": (110, 68, 38),      # beard
    "B": (70, 42, 24),       # beard dark / outline
    "n": (146, 98, 58),      # beard light (chin patch)
    "w": (248, 246, 240),    # eye white
    "W": (255, 255, 255),    # eye highlight
    "g": (86, 150, 104),     # iris
    "q": (46, 96, 64),       # iris dark
    "p": (26, 20, 20),       # pupil / lash line
    "e": (52, 30, 18),       # eyebrow
    "m": (96, 32, 32),       # mouth inside
    "t": (246, 240, 230),    # teeth
    "r": (196, 100, 86),     # lip / tongue
    "c": (48, 54, 70),       # hoodie
    "C": (68, 76, 96),       # hoodie light
    "x": (32, 36, 48),       # hoodie dark
    "z": (214, 214, 220),    # drawstring
}


def ell(cx, cy, rx, ry):
    y, x = np.mgrid[0:N, 0:N]
    return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0


def put(g, rows, x0, y0):
    for j, row in enumerate(rows):
        for i, ch in enumerate(row):
            if ch != "-" and 0 <= y0 + j < N and 0 <= x0 + i < N:
                g[y0 + j, x0 + i] = ch


def bez(p0, p1, p2, t):
    a = (1 - t) ** 2
    b = 2 * (1 - t) * t
    c = t * t
    return a * p0[0] + b * p1[0] + c * p2[0], a * p0[1] + b * p1[1] + c * p2[1]


# swept locks: (root, control, tip, root width, tip width) - drawn back to front
LOCKS = [
    ((12.5, 18.5), (10.0, 12.0), (13.5, 7.5), 3.2, 1.4),     # left side
    ((35.0, 18.5), (37.5, 12.0), (35.0, 7.5), 3.0, 1.4),     # right side
    ((15.0, 12.0), (12.5, 6.0), (20.0, 3.8), 4.4, 1.6),
    ((19.0, 11.5), (17.5, 5.0), (27.0, 3.2), 5.0, 1.6),
    ((24.0, 11.2), (24.5, 5.0), (32.5, 4.2), 5.0, 1.6),
    ((28.5, 11.8), (31.0, 6.5), (37.0, 6.8), 4.6, 1.5),
    ((32.0, 13.5), (36.0, 10.0), (38.5, 11.8), 3.4, 1.4),
    ((26.5, 7.0), (20.5, 9.0), (16.0, 12.8), 2.8, 1.3),      # front fringe swoop over the forehead
]


def draw_locks(g):
    yy, xx = np.mgrid[0:N, 0:N]
    owner = np.full((N, N), -1)
    across = np.zeros((N, N))
    along = np.zeros((N, N))
    for li, (p0, p1, p2, w0, w1) in enumerate(LOCKS):
        ts = np.linspace(0, 1, 60)
        pts = np.array([bez(p0, p1, p2, t) for t in ts])
        best = np.full((N, N), 1e9)
        bt = np.zeros((N, N))
        bs = np.zeros((N, N))
        for i, t in enumerate(ts):
            px, py = pts[i]
            j = min(i + 1, len(ts) - 1)
            k = max(i - 1, 0)
            tx, ty = pts[j] - pts[k]
            nrm = np.hypot(tx, ty) + 1e-9
            nx, ny = -ty / nrm, tx / nrm          # normal (points "up-left" for these strokes)
            dx, dy = xx + 0.5 - px, yy + 0.5 - py
            dist = np.hypot(dx, dy)
            w = (w0 + (w1 - w0) * t ** 1.3) / 2
            sd = dist / w
            upd = sd < best
            best[upd] = sd[upd]
            bt[upd] = t
            bs[upd] = np.sign(dx * nx + dy * ny)[upd] * sd[upd]
        m = best <= 1.0
        owner[m] = li
        across[m] = bs[m]
        along[m] = bt[m]
    hair = owner >= 0
    for (y, x) in zip(*np.nonzero(hair)):
        a, t = across[y, x], along[y, x]
        if a > 0.55:
            c = "d"
        elif a < -0.45 and 0.15 < t < 0.85:
            c = "H"
        else:
            c = "h"
        if -0.35 < a < 0.15 and 0.30 < t < 0.62:
            c = "L"
        g[y, x] = c
    # separate locks: where a lock meets a lock drawn behind it -> darkest line
    for (y, x) in zip(*np.nonzero(hair)):
        for dy, dx in ((1, 0), (0, 1), (0, -1)):
            yy2, xx2 = y + dy, x + dx
            if 0 <= yy2 < N and 0 <= xx2 < N and owner[yy2, xx2] >= 0 and owner[yy2, xx2] < owner[y, x] \
                    and g[y, x] not in ("L",):
                g[yy2, xx2] = "D" if g[yy2, xx2] in ("h", "d") else g[yy2, xx2]
    return hair


def base_grid() -> np.ndarray:
    g = np.full((N, N), ".", dtype="<U1")
    yy, xx = np.mgrid[0:N, 0:N]

    # --- hoodie / shoulders ---
    torso = ell(23.5, 53.0, 23.5, 13.0) & (yy >= 40)
    g[torso] = "c"
    g[torso & ((xx <= 6) | (xx >= 41))] = "x"
    g[torso & (yy <= 43) & (xx >= 7) & (xx <= 13)] = "C"        # light on left shoulder
    # hood: a thick rolled collar behind the neck
    hood = (ell(23.5, 41.0, 11.5, 3.8) & ~ell(23.5, 41.8, 6.0, 2.4)) & (yy >= 38)
    g[hood] = "C"
    g[hood & (xx >= 28)] = "c"
    # --- neck ---
    neck = (xx >= 20) & (xx <= 27) & (yy >= 34) & (yy <= 43) & ~hood
    g[neck] = "k"
    g[neck & (yy >= 40)] = "K"
    g[neck & (xx >= 26)] = "K"
    # inner hoodie (V) + strings
    put(g, ["xxxxxxxx", "-xxxxxx-", "--xxxx--"], 20, 44)
    for y in range(44, 48):
        g[y, 19] = "z"
        g[y, 28] = "z"

    # --- ears ---
    for cx in (11.4, 35.6):
        g[ell(cx, 23.5, 2.0, 3.0)] = "s"
    put(g, ["k", "Kk", "Kk", "k"], 10, 22)
    put(g, ["-k", "kK", "kK", "-k"], 36, 22)

    # --- face ---
    face = ell(23.5, 24.0, 11.8, 12.6)
    g[face] = "s"
    g[face & (xx >= 31)] = "k"
    g[face & (xx >= 34)] = "K"
    g[face & (xx <= 14)] = "k"
    put(g, ["SSSS", "-SS"], 17, 12)                  # forehead shine
    put(g, ["RR"], 15, 24)                           # cheek blush
    put(g, ["RR"], 30, 24)
    put(g, ["S"], 15, 23)

    # --- beard (clear outline, lighter chin patch) ---
    def beard_top(x):
        d = abs(x - 23.5)
        if d >= 10.5:
            return 20         # sideburns
        if d >= 9.0:
            return 26
        if d >= 5.0:
            return 28
        return 29
    beard = np.zeros((N, N), bool)
    for x in range(N):
        for y in range(N):
            if face[y, x] and y >= beard_top(x):
                beard[y, x] = True
    beard |= ell(23.5, 34.0, 8.2, 4.0) & (yy >= 30)
    g[beard] = "b"
    g[beard & (xx >= 31)] = "B"
    g[ell(23.5, 33.6, 2.4, 1.0) & beard] = "n"        # lighter chin patch under the lip
    # outline of the beard against skin
    for (y, x) in zip(*np.nonzero(beard)):
        for dy, dx in ((-1, 0), (0, -1), (0, 1)):
            y2, x2 = y + dy, x + dx
            if 0 <= y2 < N and 0 <= x2 < N and g[y2, x2] in ("s", "S", "k", "K", "R") and not beard[y2, x2]:
                g[y, x] = "B"
                break
    # a few strands
    for (y, x) in zip(*np.nonzero(beard)):
        if g[y, x] == "b" and y >= 36:
            g[y, x] = "B"
    # skin shadow just above the beard line (cheek volume)
    for x in range(14, 34):
        y = beard_top(x) - 1
        if g[y, x] in ("s", "R"):
            g[y, x] = "k"
    # moustache
    put(g, ["--bbbbbbbb--",
            "-bbnbbbbnbb-",
            "bbB------Bbb"], 18, 28)

    # --- nose ---
    put(g, ["--k",
            "--k",
            "--kk",
            "SkkK",
            "-KK"], 22, 21)

    # --- hair on top of everything above (dark mass behind the locks fills gaps) ---
    back = ell(24.0, 10.5, 12.0, 7.0) & ~(ell(23.5, 24.0, 11.8, 12.6) & (yy >= 12))
    g[back] = "d"
    draw_locks(g)
    return g


# ----------------------------------------------------------------- expressions
LX, RX = 15, 28          # left x of each eye (5 wide)
EY = 19                  # top row of the eyes


def brows(g, kind):
    L, R = LX + 1, RX      # brows are 4 px wide, kept clear of the side locks
    if kind == "normal":
        put(g, ["-eee", "eeee"], L, EY - 3)
        put(g, ["eee-", "eeee"], R, EY - 3)
    elif kind == "raised":
        put(g, ["-ee-", "eeee"], L, EY - 4)
        put(g, ["-ee-", "eeee"], R, EY - 4)
    elif kind == "happy":
        put(g, ["-eee", "e---"], L, EY - 4)
        put(g, ["eee-", "---e"], R, EY - 4)
    elif kind == "thinking":        # left brow low and flat, right brow raised
        put(g, ["eeee"], L, EY - 2)
        put(g, ["-ee-", "e--e"], R, EY - 4)


def eyes(g, kind):
    if kind == "open":
        put(g, ["-ppp-", "pwqWp", "-wgg-"], LX, EY)     # lash, iris+highlight, lower lid line
        put(g, ["-ppp-", "pWqwp", "-ggw-"], RX, EY)
        put(g, ["-k-"], LX + 1, EY + 3)
        put(g, ["-k-"], RX + 1, EY + 3)
    elif kind == "wide":
        put(g, ["-ppp-", "pwqWp", "pwggp", "-www-"], LX, EY - 1)
        put(g, ["-ppp-", "pWqwp", "pggwp", "-www-"], RX, EY - 1)
    elif kind == "up":               # looking up-right (thinking)
        put(g, ["-ppp-", "pwwqp", "-wwg-"], LX, EY)
        put(g, ["-ppp-", "pwwqp", "-wwg-"], RX, EY)
    elif kind == "blink":
        put(g, ["-----", "-----", "ppppp"], LX, EY)
        put(g, ["-----", "-----", "ppppp"], RX, EY)
    elif kind == "happy":
        put(g, ["-----", "-ppp-", "p---p"], LX, EY)
        put(g, ["-----", "-ppp-", "p---p"], RX, EY)
    elif kind == "wink":
        put(g, ["-ppp-", "pwqWp", "-wgg-"], LX, EY)
        put(g, ["-----", "-ppp-", "p---p"], RX, EY)


def mouth(g, kind):
    x0, y0 = 19, 30
    shapes = {
        "closed": ["-mmmmmmmm-",
                   "--rrrrrr--"],
        "mid": ["-mmmmmmmm-",
                "-mttttttm-",
                "--mrrrrm--",
                "---BBBB---"],
        "open": ["-mmmmmmmm-",
                 "-mttttttm-",
                 "-mmmmmmmm-",
                 "-mmrrrrmm-",
                 "--mmmmmm--"],
        "smile": ["m--------m",
                  "-mttttttm-",
                  "--mmmmmm--"],
        "smile_open": ["m--------m",
                       "-mttttttm-",
                       "-mmmmmmmm-",
                       "--mrrrrm--",
                       "---mmmm---"],
        "o": ["---bb---",
              "--mmmm--",
              "--mmmm--",
              "---rr---"],
        "o_mid": ["--mmmm--",
                  "-mmmmmm-",
                  "-mmrrmm-",
                  "--mmmm--"],
        "o_open": ["--mmmm--",
                   "-mmmmmm-",
                   "-mmmmmm-",
                   "-mmrrmm-",
                   "--mmmm--"],
        "side": ["------mmm-",
                 "----rrr---"],
    }
    rows = shapes[kind]
    off = (10 - len(rows[0])) // 2
    put(g, rows, x0 + off, y0)


# expression -> (brows, eyes, mouth closed, mouth mid, mouth open)
EXPR = {
    "neutral": ("normal", "open", "closed", "mid", "open"),
    "happy": ("happy", "happy", "smile", "smile_open", "smile_open"),
    "wink": ("normal", "wink", "smile", "smile_open", "smile_open"),
    "surprised": ("raised", "wide", "o", "o_mid", "o_open"),
    "thinking": ("thinking", "up", "side", "mid", "open"),
}


def frames():
    """name -> (brows, eyes, mouth)"""
    out = {}
    for e, (br, ey, mc, mm, mo) in EXPR.items():
        out[e] = (br, ey, mc)
        out[f"{e}_talk_mid"] = (br, ey, mm)
        out[f"{e}_talk"] = (br, ey, mo)
        blink_eyes = "blink" if ey in ("open", "wide", "up") else ey
        out[f"{e}_blink"] = (br, blink_eyes, mc)
    return out


def outline(g):
    filled = g != "."
    o = g.copy()
    for y in range(N):
        for x in range(N):
            if filled[y, x]:
                continue
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                y2, x2 = y + dy, x + dx
                if 0 <= y2 < N and 0 <= x2 < N and filled[y2, x2]:
                    o[y, x] = "O"
                    break
    return o


def build(name):
    br, ey, mo = frames()[name]
    g = base_grid()
    brows(g, br)
    eyes(g, ey)
    mouth(g, mo)
    return outline(g)


def to_image(g, scale=SCALE):
    img = np.zeros((N, N, 4), np.uint8)
    for k, col in PAL.items():
        if col is None:
            continue
        img[g == k, :3] = col
        img[g == k, 3] = 255
    return Image.fromarray(img, "RGBA").resize((N * scale, N * scale), Image.NEAREST)


def tile(img, size=182, bg=(55, 64, 80)):
    """Same compositing as the renderer (integer upscale + centre crop + rounded tile)."""
    k = -(-size // N)
    art = img.resize((N, N), Image.NEAREST).resize((N * k, N * k), Image.NEAREST)
    off = (N * k - size) // 2
    art = art.crop((off, off, off + size, off + size))
    t = Image.new("RGBA", (size, size), bg + (255,))
    t = Image.alpha_composite(t, art)
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, size - 1, size - 1), radius=16, fill=255)
    t.putalpha(m)
    return t


def main():
    out = ROOT / "assets" / "avatar"
    out.mkdir(parents=True, exist_ok=True)
    for name in frames():
        to_image(build(name)).save(out / f"{name}.png")
    show = ["neutral", "neutral_talk_mid", "neutral_talk", "neutral_blink", "happy", "wink",
            "surprised", "surprised_talk", "thinking"]
    W = 192 * len(show) + 20
    sheet = Image.new("RGB", (W, 520), (13, 17, 23))
    d = ImageDraw.Draw(sheet)
    d.text((10, 6), "hand-authored 48x48 pixel art (final) - " + " / ".join(show), fill="white")
    for i, n in enumerate(show):
        t = tile(to_image(build(n)), 182)
        sheet.paste(t, (10 + i * 192, 24), t)
    d.text((10, 216), "at on-screen size in a 1080x1920 frame (182 px) and in a phone-sized preview (x0.33):", fill="white")
    for i, n in enumerate(show):
        t = tile(to_image(build(n)), 182).resize((61, 61), Image.LANCZOS)
        sheet.paste(t, (10 + i * 192, 236), t)
    old = ROOT / "build" / "avatar_work" / "v1_neutral.png"
    if old.exists():
        o = Image.open(old).convert("RGBA")
        sheet.paste(o, (10, 320), o)
        d.text((10, 302), "previous version (v1, rejected)", fill="white")
    sheet.save(ROOT / "build" / "avatar_candidates.png")
    print("ok", len(frames()), "frames")


if __name__ == "__main__":
    main()
