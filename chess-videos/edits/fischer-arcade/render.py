"""Frame renderer: a 270x480 pixel-art canvas, then one CRT pass to 1080x1920.
render.py --frames 1.3,20 [--sheet name] | --draft | (full)"""
from __future__ import annotations
import argparse, math, subprocess, sys
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from art import (BAYER, BX, BY, H, SQ, W, blit, board, ctext, fan, ko, piece, rgb, stage, text)
import script as S
from script import FPS, NF, P, T, T0, VAL

cv2.setNumThreads(1)
ROOT = Path(__file__).resolve().parents[2]
G = S.game()
LT = [m["t"] for m in G]
beat = lambda t: (t - T0) / P
ease = lambda x: 1 - (1 - min(1, max(0, x))) ** 3
pos = lambda sq: (BX + (sq % 8) * SQ + SQ / 2, BY + (7 - sq // 8) * SQ + SQ)      # foot point of a square
STOP = {1: 2, 3: 3, 5: 5, 9: 8}                                                   # hit-stop in frames, by value of the piece hit


def stop_of(m):
    if m["mate"]:
        return 9 / FPS
    s = STOP[VAL[m["vic"][0]]] if m["vic"] else (3 if m["disc"] else 0)
    nxt = LT[m["n"]] - m["t"] if m["n"] < 82 else 9
    return min(s / FPS, nxt * .35)


def travel(i):
    gap = LT[i] - (LT[i - 1] if i else T(3))
    return .5 if i == 33 else min(.27, gap * .7)                                   # 17...Be6 glides in slower, to be seen


# ------------------------------------------------------------------ backgrounds
@lru_cache(None)
def bg(kind):
    return board(stage(kind))


@lru_cache(None)
def burst(kind, i):
    """Rotating sunburst for combos and cards; 8 steps repeat."""
    cols = {"combo": ["#3a0f7a", "#6a1aa8", "#c42ac0"], "hunt": ["#6a0f2e", "#b01a3a", "#ff5a2e"], "win": ["#c22a1a", "#ff7a1f", "#ffd21f"],
            "blue": ["#10307a", "#1c52c0", "#3f8cf0"], "red": ["#7a1026", "#c01a34", "#f04a3f"]}[kind]
    ys, xs = np.mgrid[:H, :W]; cy = {"combo": 236, "hunt": 236, "win": 190}.get(kind, 236)
    a = np.arctan2(ys - cy, xs - 135) / (2 * math.pi) * 16 + i / 8 * 2; r = np.hypot(ys - cy, xs - 135)
    d = (BAYER[ys % 4, xs % 4] - .5) * .9
    v = np.where((a % 2) < 1, 0, 1) + np.where(r / 260 + d * .35 > .78, 1, 0)
    return np.array([rgb(c) for c in cols], np.uint8)[np.clip(v, 0, 2)]


def world_bg(t):
    b = beat(t); base = bg("dusk")
    if 38 <= b < 48 or 80 <= b:
        k = burst("combo" if b < 50 else "hunt", int(t * 12) % 8); c = base.copy()
        c[:BY - 7] = k[:BY - 7]; c[BY - 7:396, :BX - 7] = k[BY - 7:396, :BX - 7]; c[BY - 7:396, BX + 247:] = k[BY - 7:396, BX + 247:]
        return c
    if 74 <= b < 80:                                                               # the song's dip: the lights go out
        q = min(1, (b - 74) / 1.6); ys, xs = np.mgrid[:H, :W]
        m = BAYER[ys % 4, xs % 4] < q; c = base.copy(); c[m] = bg("night")[m]
        out = np.ones((H, W), bool); out[BY - 7:396, BX - 7:BX + 247] = False
        c[~out] = base[~out]
        return c
    return base.copy()


# ------------------------------------------------------------------ effects
def spark(c, x, y, a, big, seed, col=("#ffffff", "#fff27a", "#ff9a1f", "#ff3d2e")):
    """Pixel hit star plus square debris; a = age in seconds."""
    if a < 0 or a > .5:
        return
    r = np.random.default_rng(seed); f = int(a * FPS)
    if f < 6:
        L = (6 + big * 3) * [.7, 1, 1.1, 1, .8, .5][f]
        for i in range(8):
            an = i * math.pi / 4 + (.2 if seed % 2 else 0); l = L * (1 if i % 2 == 0 else .6)
            p = [(x + math.cos(an) * l, y + math.sin(an) * l), (x + math.cos(an + .5) * l * .32, y + math.sin(an + .5) * l * .32),
                 (x + math.cos(an - .5) * l * .32, y + math.sin(an - .5) * l * .32)]
            cv2.fillPoly(c, [np.round(p).astype(np.int32)], rgb(col[1 + min(2, f // 2)]))
        cv2.circle(c, (int(x), int(y)), max(1, int(L * .42)), rgb(col[0]), -1)
    for i in range(6 + 4 * big):
        an, v = r.uniform(0, 2 * math.pi), r.uniform(40, 90 + 22 * big); s = 1 + int(r.integers(0, 3)) * (a < .3)
        px, py = x + math.cos(an) * v * a, y + math.sin(an) * v * a + 180 * a * a
        q = rgb(col[min(3, int(a * 9))]); cv2.rectangle(c, (int(px), int(py)), (int(px) + s, int(py) + s), q, -1)


def bolt(c, p, q, a, seed, cols):
    if a < 0 or a > .34:
        return
    r = np.random.default_rng(seed + int(a * 15)); n = 7
    pts = [(p[0] + (q[0] - p[0]) * i / n + (r.uniform(-5, 5) if 0 < i < n else 0), p[1] + (q[1] - p[1]) * i / n + (r.uniform(-5, 5) if 0 < i < n else 0)) for i in range(n + 1)]
    pts = [np.round(pts).astype(np.int32)]
    w = 5 if a < .12 else 3
    cv2.polylines(c, pts, False, rgb(cols[0]), w + 2); cv2.polylines(c, pts, False, rgb(cols[1]), w); cv2.polylines(c, pts, False, (255, 255, 255), max(1, w - 3))


def tint(c, sq, col, f):
    x, y = BX + (sq % 8) * SQ, BY + (7 - sq // 8) * SQ; r = c[y:y + SQ, x:x + SQ]
    r[:] = (r * (1 - f) + np.array(rgb(col)) * f).astype(np.uint8)


def frame_sq(c, sq, col, g=0):
    x, y = BX + (sq % 8) * SQ - g, BY + (7 - sq // 8) * SQ - g; cv2.rectangle(c, (x, y), (x + SQ - 1 + 2 * g, y + SQ - 1 + 2 * g), rgb(col), 2)


# ------------------------------------------------------------------ the stage during the game
def ply_at(t):
    i = -1
    for k, x in enumerate(LT):
        if x <= t + 1e-6:
            i = k
    return i


def draw_piece(c, sym, x, foot, fr, mode=None):
    s = piece(sym[0], sym[1], fr); blit(c, s, x - 14, foot - 34, mode)


def play(t):
    b = beat(t); i = ply_at(t); c = world_bg(t); cur = G[i] if i >= 0 else None; age = t - cur["t"] if cur else 9
    # bulbs around the stage run with the beat
    ph = int(b * 2); n = 0; night = 74.5 <= b < 80
    for x in range(BX - 4, BX + 246, 12):
        for y in (BY - 4, BY + 242):
            on = (n + ph) % 3 == 0 and not night; cv2.rectangle(c, (x, y), (x + 1, y + 1), rgb("#ffe07a" if on else "#6a55b8"), -1); n += 1
    for y in range(BY + 8, BY + 240, 12):
        for x in (BX - 5, BX + 242):
            on = (n + ph) % 3 == 0 and not night; cv2.rectangle(c, (x, y), (x + 1, y + 1), rgb("#ffe07a" if on else "#6a55b8"), -1); n += 1
    freeze = S.SAC <= b < 36
    # squares
    if cur:
        k = "#46c8ff" if cur["col"] == "w" else "#ff5a6a"
        tint(c, cur["a"], k, .30); tint(c, cur["b"], k, .48)
        if cur["king"] is not None:
            tint(c, cur["king"], "#ff1f3a", .8 if int(age * 10) % 2 == 0 or age > .5 else .35)
    if freeze:
        r = c[:396]; r[:] = (r * .58).astype(np.uint8)
        tint(c, 41, "#ffd21f", .55 + .25 * math.sin(b * 2 * math.pi)); tint(c, 44, "#ff5a6a", .5); tint(c, 34, "#46c8ff", .35)
    # pieces standing
    bd = cur["after"] if cur else G[0]["before"]; hold = {}; nxt = G[i + 1] if i + 1 < 82 else None
    q = 0.0
    if nxt:
        tr = travel(i + 1); q = (t - (nxt["t"] - tr)) / tr
    mov = nxt if nxt and q > 0 else None
    st = stop_of(cur) if cur else 0
    items = []
    fr = int(b * 2) % 2
    for sq, pc in bd.items():
        if mov and (sq == mov["a"] or (mov["castle"] and sq == mov["castle"][0])):
            continue
        x, y = pos(sq); sym = (pc.symbol().upper(), "w" if pc.color else "b"); mode = None
        bob = 1 if (b % 1) < .3 and (sq + sq // 8) % 2 == int(b) % 2 and not night and not freeze else 0
        y -= bob
        if cur and sq == cur["b"]:
            if cur["vic"] and age < st + .1:                                       # lunge, held during the hit-stop
                ax, ay = pos(cur["a"]); d = math.hypot(x - ax, y - ay) or 1; f = 1 - max(0, age - st) / .1
                x -= (x - ax) / d * 5 * f; y -= (y - ay) / d * 5 * f
            elif age < .12:
                y += 1
        if cur and sq == cur["king"]:
            if age < .4:
                x += (-1) ** int(age * 30) * 2
                mode = ("mix", (255, 80, 80), .5) if int(age * 15) % 2 == 0 else None
            if cur["mate"] and b >= S.KO:
                k = (b - S.KO) * P
                if k > .06:
                    s = np.rot90(piece("K", "w", 0)); bl = int(k * 12) % 2 == 0 or k > .35
                    if bl:
                        items.append((y, ("raw", s, x - 16, y - 27)))
                    continue
        if freeze and sq not in (41, 44, 34):
            mode = ("mul", .62)
        items.append((y, (sym, x, y, fr if (sq % 3) else 1 - fr, mode)))
    for a_ in items:
        pass
    # shadows
    for y, it in items:
        if it[0] != "raw":
            x, yy = it[1], it[2]; sh = c[int(yy) - 4:int(yy) - 1, int(x) - 11:int(x) + 12]; sh[:] = (sh * .62).astype(np.uint8)
    items.sort(key=lambda z: z[0])
    for y, it in items:
        if it[0] == "raw":
            blit(c, it[1], it[2], it[3])
        else:
            draw_piece(c, *it)
    # travelling piece with after-images
    if mov:
        legs = [(mov["a"], mov["b"], (mov["p"], mov["col"]))]
        if mov["castle"]:
            legs.append((*mov["castle"], ("R", mov["col"])))
        for a_, b_, sym in legs:
            (x0, y0), (x1, y1) = pos(a_), pos(b_)
            e = lambda z: (z ** 2.2 if mov["vic"] else z * z * (3 - 2 * z))
            lift = 11 if sym[0] == "N" else 4
            for back, f in ((.26, .55), (.13, .3)):
                z = q - back
                if z > 0:
                    z = e(z); col = rgb("#46c8ff" if sym[1] == "w" else "#ff3d4d")
                    s = piece(sym[0], sym[1], fr); xx, yy = x0 + (x1 - x0) * z, y0 + (y1 - y0) * z - math.sin(math.pi * z) * lift
                    m = s.copy(); hh, ww = np.mgrid[:s.shape[0], :s.shape[1]]
                    m[((hh + ww) % 2 == 0) | ((f > .5) & (hh % 2 == 0)), 3] = 0
                    blit(c, m, xx - 14, yy - 34, ("flat", col))
            z = e(min(1, q)); draw_piece(c, sym, x0 + (x1 - x0) * z, y0 + (y1 - y0) * z - math.sin(math.pi * z) * lift, fr)
    # hits: the victim is knocked off the stage
    late = []
    for k in range(max(0, i - 3), i + 1):
        m = G[k]; a = t - m["t"]
        x, y = pos(m["b"])
        if not m["vic"]:
            if a < .16 and not m["checkers"]:                                      # landing dust
                for s_ in (-1, 1):
                    f = int(a * 30); cv2.rectangle(c, (int(x + s_ * (9 + f * 2)), int(y - 4 - f // 2)), (int(x + s_ * (9 + f * 2)) + 2 - f // 2, int(y - 2 - f // 2)), (235, 235, 255), -1)
            continue
        v, vc, vs = m["vic"]; val = VAL[v]; st = stop_of(m); (ax, ay), (vx, vy) = pos(m["a"]), pos(vs)
        d = math.hypot(vx - ax, vy - ay) or 1; dx, dy = (vx - ax) / d, (vy - ay) / d
        s = piece(v, vc, 0)
        if a < st:
            blit(c, s, vx - 14 + dx * 5 + (-1) ** int(a * 30), vy - 34 + dy * 5, ("flat", (255, 255, 255)) if int(a * 30) < 2 or int(a * 30) % 3 else None)
            attack = piece(m["p"], m["col"], 0); blit(c, attack, x - 14 - dx * 5, y - 34 - dy * 5)
        else:
            u = a - st; life = .55 + .06 * val; sp = 90 + 9 * val
            if val == 9:                                                           # the queen: a big arc across the stage into the crowd
                if u < .88:
                    big = np.rot90(piece(v, vc, 0, 2), -int(u * 11) % 4); px, py = vx + 165 * u, vy - 20 - 150 * u + 470 * u * u
                    late.append((big, px - big.shape[1] / 2, py - big.shape[0] / 2))
                spark(c, vx, vy - 15, max(st * .5, a - st * .5), 5, 7 * k); continue
            if u < life and (u < life * .6 or int(u * 30) % 2):
                sx = dx if abs(dx) > .15 else (.6 if vx < 135 else -.6)
                px, py = vx + sx * sp * u, vy - 15 - (105 + 6 * val) * u + 330 * u * u + dy * 25 * u
                rr = np.rot90(s, int(u * 15) % 4 * (1 if sx < 0 else -1)); blit(c, rr, px - rr.shape[1] / 2, py - rr.shape[0] / 2)
        spark(c, vx, vy - 15, a if a < st * .5 else max(st * .5, a - st * .5), {1: 1, 3: 2, 5: 3, 9: 5}[val], 7 * k)
    # checks: a bolt from each checking piece to the king
    if cur and cur["checkers"]:
        kx, ky = pos(cur["king"])
        for s_ in cur["checkers"]:
            sx, sy = pos(s_); bolt(c, (sx, sy - 16), (kx, ky - 16), age, 31 * i, ("#1c5fe0", "#6af0ff") if cur["disc"] else ("#c2281a", "#ffd21f"))
    for z in late:
        blit(c, *z)
    for k in range(max(0, i - 3), i + 1):                                          # damage numbers on top of everything
        m = G[k]; a = t - m["t"]
        if m["vic"] and a < .85:
            val = VAL[m["vic"][0]]; vx, vy = pos(m["vic"][2]); kk = 2 if val < 5 else 3 if val < 9 else 5
            s = text(f"-{val}", kk, "red" if val > 1 else "white"); rise = 16 * ease(a / .3)
            if a < .6 or int(a * 30) % 2:
                blit(c, s, np.clip(vx - s.shape[1] / 2, 4, W - 4 - s.shape[1]), max(BY - 2, vy - 32 - rise))
    # screen shake
    amp = 0
    if cur:
        big = {1: 2, 3: 3, 5: 5, 9: 8}.get(VAL[cur["vic"][0]], 0) if cur["vic"] else 0
        big = max(big, 9 if cur["mate"] else 4 if cur["disc"] else 5 if cur["n"] == 70 else 3 if cur["run"] > 1 else 2 if cur["checkers"] else 5 if cur["n"] == 34 else 0)
        amp = big * max(0, 1 - age / .32)
    if S.KO <= b < S.WIN:
        amp = max(amp, 8 * max(0, 1 - (b - S.KO) * P / .35))
    f = int(t * FPS)
    if amp > .5:
        sx, sy = int(round(amp * (-1) ** f)), int(round(amp * .6 * (1 if f % 4 < 2 else -1)))
        c = cv2.copyMakeBorder(c, 12, 12, 12, 12, cv2.BORDER_REPLICATE)[12 + sy:12 + sy + H, 12 + sx:12 + sx + W].copy()
        if amp > 4:                                                                # colour planes slip on the hardest hits
            c[:, 1:, 0] = c[:, :-1, 0].copy(); c[:, :-1, 2] = c[:, 1:, 2].copy()
    crowd(c, t, cur, age, night)
    if freeze:
        cutin(c, b)
    ticker(c, cur, age)
    hud(c, t, i)
    band(c, t, b, cur, age)
    if S.KO <= b < S.WIN:
        k = (b - S.KO) * P * FPS; s = ko(); z = [2.4, 1.8, 1.3, .94, 1.04][int(k)] if k < 5 else 1
        if z != 1:
            s = cv2.resize(s, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        blit(c, s, 135 - s.shape[1] / 2, 178 - s.shape[0] / 2)
    if cur:                                                                        # one bright frame, only on the big four
        fl = {34: .4, 70: .35, 35: .5, 59: .35, 82: .6}.get(cur["n"], 0)
        k = int(round(age * FPS))
        if fl and k < 3:
            c = (c * (1 - fl * (1 - k / 3)) + 255 * fl * (1 - k / 3)).astype(np.uint8)
    return c


def crowd(c, t, cur, age, night):
    b = beat(t); up = bool(cur) and age < .42 and ((cur["vic"] and VAL[cur["vic"][0]] >= 3) or cur["run"] > 1 or cur["n"] in (34, 36, 70)) or b >= S.MATE
    for row, (y, off, n) in enumerate(((402, 0, 9), (424, -16, 10))):
        for j in range(n):
            k = j + row * 9; hop = 0 if night else 3 * abs(math.sin(math.pi * (b + (k % 2) * .5)))
            if up:
                hop = 6 * abs(math.sin(math.pi * (b * 2 + k * .37)))
            blit(c, fan(k, bool(up and k % 4 != 1)), off + j * 31, y - hop + (k * 7 % 5))


def ticker(c, cur, age):
    for f in range(8):
        ctext(c, "abcdefgh"[f], BX + f * SQ + 15, BY + 249, 1, "grey", shadow=0)
    if cur:
        s = f"{cur['move']}{'.' if cur['col'] == 'w' else '...'} {cur['san']}".replace("-", "-")
        ctext(c, s, 135, BY + 260 - (2 if age < .07 else 0), 2, "blue" if cur["col"] == "w" else "red")


def hud(c, t, i):
    hp = G[i]["hp"] if i >= 0 else (39, 39); old = G[i - 1]["hp"] if i >= 1 else (39, 39); a = t - G[i]["t"] if i >= 0 else 9
    st = stop_of(G[i]) if i >= 0 else 0
    if i >= 0 and G[i]["mate"]:
        d = min(1, max(0, (a - .3) / .7)); hp = (int(round(14 * (1 - d))), hp[1]); old = hp
    c[28:68] = (c[28:68] * .62).astype(np.uint8)
    for side in (0, 1):
        x0 = 4 if side == 0 else 149; hit = old[side] > hp[side] and a < .5
        y = 32 + ((-1) ** int(a * 30) if hit and a < .2 else 0)
        cv2.rectangle(c, (x0 - 1, y - 2), (x0 + 117, y + 15), rgb("#140a24"), -1); cv2.rectangle(c, (x0 - 1, y - 2), (x0 + 117, y + 15), rgb("#ffffff"), 1)
        trail = hp[side] + (old[side] - hp[side]) * (1 - ease((a - st - .12) / .4)) if a > st + .12 else old[side]
        for k in range(39):
            x = x0 + 116 - 3 * k - 2 if side == 0 else x0 + 3 * k            # both bars empty towards the outside
            if k < hp[side]:
                g = ("#ffb0a0", "#ff3d4d", "#b3122e") if hp[side] <= 14 else ("#e6ffb0", "#5fd636", "#1a9446")
            elif k < trail:
                g = ("#ffffff",) * 3 if a < st + .07 else ("#fff27a", "#ffd21f", "#ff8a00")
            else:
                g = ("#2e2450",) * 3
            for r, (u, v) in enumerate(((0, 3), (4, 9), (10, 13))):
                c[y + u:y + v + 1, x:x + 2] = rgb(g[r])
        n = text(str(hp[side]), 2, "white"); blit(c, n, 118 - n.shape[1] if side == 0 else 152, y - 1)
    s = text("BYRNE", 2, "blue"); blit(c, s, 4, 50); s = text("FISCHER", 2, "red"); blit(c, s, 266 - s.shape[1], 50)
    cv2.rectangle(c, (120, 29), (149, 62), rgb("#140a24"), -1); cv2.rectangle(c, (121, 30), (148, 61), rgb("#ffd21f"), 1)
    mv = G[i]["move"] if i >= 0 else 1
    ctext(c, "MOVE", 135, 32, 1, "white", shadow=0); ctext(c, str(mv), 135, 43, 2, "gold")


def plate(c):
    ys, xs = np.mgrid[69:109, :W]; f = np.ones((40, W)); f[2:-2] = .42; f[:2][(xs[:2] + ys[:2]) % 2 == 0] = .42; f[-2:][(xs[-2:] + ys[-2:]) % 2 == 0] = .42
    c[69:109] = (c[69:109] * f[..., None]).astype(np.uint8)


def band(c, t, b, cur, age):
    """The one text zone above the board: captions, or the check counter during a combo."""
    combo = cur and (38 <= b < 49.9 or 80 <= b)
    if combo:
        last = next(m for m in reversed(G[:cur["n"]]) if m["run"]); a = t - last["t"]; n = last["run"]
        plate(c)
        k = 5 if a < .07 else 4; s = text(str(n), k, "fire")
        if a < .1:
            s = s.copy(); s[s[..., 3] > 0, :3] = 255
        two = "CHECKMATE!" if last["mate"] else "WINDMILL!" if 46.9 <= b < 50 else "DISCOVERED!" if last["disc"] else None
        w = 28 + 8 + 154; x = 135 - w / 2
        blit(c, s, x + 14 - s.shape[1] / 2, 89 - s.shape[0] / 2)
        if two:
            blit(c, text("CHECK COMBO" if n > 1 else "CHECK", 2, "white"), x + 36, 72); blit(c, text(two, 2, "blue" if last["disc"] and two[0] == "D" else "gold"), x + 36, 90)
        else:
            blit(c, text("CHECK COMBO" if n > 1 else "CHECK", 2, "white"), x + 36, 81)
        return
    for b0, b1, l1, l2, c1, c2 in S.CAPS:
        if b0 <= b < b1:
            a = (b - b0) * P; o = int(60 * (1 - ease(a / .13))); plate(c)
            if l2:
                ctext(c, l1, 135 - o, 72, 2, c1); ctext(c, l2, 135 + o, 90, 2, c2)
            else:
                ctext(c, l1, 135 - o, 78, 3 if len(l1) <= 12 else 2, c1)


def cutin(c, b):
    """The special-move panel; it covers ranks 1-4 only, the hanging queen on b6 stays in view."""
    k = (b - 33.85) * P
    if k < 0 or b > 35.62:
        return
    out = max(0, (b - 35.28) * P); off = int(270 * (1 - ease(k / .16)) - 270 * min(1, out / .2) ** 2)
    y0, y1 = 240, 350; lay = np.zeros((y1 - y0, W, 3), np.uint8); ys, xs = np.mgrid[:y1 - y0, :W]
    r = np.random.default_rng(4); sp = r.integers(3, 9, 28)[ys // 4]; o = r.integers(0, 90, 28)[ys // 4]
    v = ((xs + (k * 60 * sp).astype(int) + o * 3) % 90) < 34
    lay[:] = rgb("#8a1030"); lay[v] = rgb("#c81c3c"); lay[v & (((xs + (k * 60 * sp).astype(int) + o * 3) % 90) < 10)] = rgb("#ff6a5a")
    lay[:3] = 255; lay[-3:] = 255; lay[3:5] = rgb("#140a24"); lay[-5:-3] = rgb("#140a24")
    q = piece("Q", "b", int(b * 4) % 2, 4); blit(lay, q, -26 + int(4 * k), -8)
    lay[:3] = 255; lay[-3:] = 255
    if k > .13:
        s = text("QUEEN", 4, "gold"); blit(lay, s, 118, 20)
    if k > .3:
        s = text("SACRIFICE", 3, "white"); blit(lay, s, 78, 62)
    if -270 < off < 270:
        d = c[y0:y1]
        if off >= 0:
            d[:, off:] = lay[:, :W - off]
        else:
            d[:, :W + off] = lay[:, -off:]


# ------------------------------------------------------------------ cards
def stripes(kind, t, flip):
    a = {"b": ("#0f2a6a", "#1c4cb0", "#3f8cf0"), "r": ("#5a0c22", "#a8162e", "#f04a3f")}[kind]; ys, xs = np.mgrid[:H, :W]
    r = np.random.default_rng(9); sp = r.integers(2, 7, H // 5 + 1)[ys // 5]; o = r.integers(0, 120, H // 5 + 1)[ys // 5]
    u = (xs * (-1 if flip else 1) + (t * 45 * sp).astype(int) + o * 2) % 120
    return np.array([rgb(x) for x in a], np.uint8)[np.where(u < 8, 2, np.where(u < 52, 1, 0))]


def vs(t, gap=0.0):
    """Attract screen / versus card; t may be negative (the loop back from the end card)."""
    b = beat(t); f = int(math.floor(b * 2)) % 2; p = b % 1; bob = 3 if p < .25 else 1 if p < .4 else 0
    c = stripes("b", t, False); low = stripes("r", t, True)
    ys, xs = np.mgrid[:H, :W]; line = 236 - (xs - 135) * .24; m = ys > line
    top = c
    blit(top, piece("K", "w", f, 5), -14, 56 - bob)
    ctext(top, "DONALD", 186, 70, 2, "white"); ctext(top, "BYRNE", 186, 90, 4, "blue"); ctext(top, "AGE 26", 186, 126, 2, "white")
    blit(low, piece("K", "b", f, 5, True), 142, 224 - bob)
    ctext(low, "BOBBY", 82, 282, 2, "white"); ctext(low, "FISCHER", 82, 301, 3, "red")
    pop = 1 <= b % 4 < 1.2
    s = text("AGE 13", 4 if pop else 3, "gold"); blit(low, s, 82 - s.shape[1] / 2, 340 - s.shape[0] / 2)
    c = np.where(m[..., None], low, top)
    e = np.abs(ys - line); c[e < 5] = rgb("#140a24"); c[e < 3] = 255
    r = np.random.default_rng(int(t * 12) + 99)                                        # crackle along the split
    x = np.arange(-10, 290, 14); y = 236 - (x - 135) * .24 + r.uniform(-9, 9, len(x))
    pts = [np.round(np.stack([x, y], 1)).astype(np.int32)]
    cv2.polylines(c, pts, False, rgb("#ff8a00"), 4); cv2.polylines(c, pts, False, rgb("#fff27a"), 2)
    s = text("VS", 8 if p < .1 else 5, "fire")
    if p < .1:
        s = cv2.resize(text("VS", 5, "fire"), None, fx=1.15, fy=1.15, interpolation=cv2.INTER_NEAREST)
    blit(c, s, 135 - s.shape[1] / 2, 236 - s.shape[0] / 2)
    c[366:400] = (c[366:400] * .35).astype(np.uint8)
    ctext(c, "NEW YORK 1956", 135, 34, 2, "white")
    if p < .62:
        ctext(c, "INSERT COIN", 135, 374, 2, "gold")
    return c


def split_open(t, k):
    """The two halves of the versus card slide apart and the stage is behind them."""
    c = play(t); v = vs(t); d = int(420 * k * k); ys, xs = np.mgrid[:H, :W]; line = 236 - (xs - 135) * .24
    u = ys < line - d
    c[u] = v[np.clip(ys + d, 0, H - 1), xs][u]; l = ys > line + d; c[l] = v[np.clip(ys - d, 0, H - 1), xs][l]
    e = (np.abs(ys - line + d) < 3) | (np.abs(ys - line - d) < 3); c[e] = 255
    return c


def confetti(c, t, n=60):
    r = np.random.default_rng(3); cols = ["#ff3d4d", "#ffd21f", "#46c8ff", "#7cf03c", "#ffffff", "#ff6ad0"]
    for i in range(n):
        x, v, y = r.uniform(0, W), r.uniform(60, 130), r.uniform(-480, 0); yy = (y + v * t * 2) % 500 - 10; xx = x + 6 * math.sin(t * 5 + i)
        w = 3 if int(t * 10 + i) % 2 else 1; cv2.rectangle(c, (int(xx), int(yy)), (int(xx) + w, int(yy) + 2), rgb(cols[i % 6]), -1)


def winner(t):
    b = beat(t); k = (b - S.WIN) * P; c = burst("win", int(t * 12) % 8).copy(); p = b % 1; bob = 4 if p < .25 else 1 if p < .4 else 0
    confetti(c, t)
    blit(c, piece("K", "b", int(b * 2) % 2, 6), 135 - 84, 86 - bob)
    c[278:352] = (c[278:352] * .3).astype(np.uint8); c[277:279] = 255; c[352:354] = 255
    z = 5; s = text("WINNER", z, "gold"); blit(c, s, 135 - s.shape[1] / 2, 40 - (3 if p < .15 else 0))
    if k > .12:
        ctext(c, "BOBBY FISCHER", 135, 286, 2, "white")
    if k > .3:
        ctext(c, "AGE 13", 135, 310, 5 if k < .38 else 4, "red")
    ctext(c, "WON IN 41 MOVES", 135, 362, 2, "white")
    blit(c, np.rot90(piece("K", "w", 0, 2)), 103, 388)
    return c


def score(t):
    b = beat(t); k = b - S.SCORE; c = np.zeros((H, W, 3), np.uint8); c[:] = rgb("#0c0824"); r = np.random.default_rng(1)
    for i in range(110):
        x, y, v = r.integers(0, W), r.uniform(0, H), r.integers(1, 4); yy = int((y + v * 14 * t) % H)
        c[yy:yy + (2 if v == 3 else 1), x:x + (2 if v == 3 else 1)] = rgb(["#4a3a90", "#8a74e0", "#e8dcff"][v - 1])
    for y0, y1, x0, x1 in ((364, 392, 28, 242), (328, 356, 70, 200), (34, 86, 60, 210), (228, 311, 12, 258)):
        c[y0:y1, x0:x1] = rgb("#0c0824")                                           # no stars between the letters
    on = b % 1 < .7
    ctext(c, "NEW", 135, 36, 3, "gold" if on else "fire"); ctext(c, "HIGH SCORE", 135, 62, 3, "gold" if on else "fire")
    hp = G[-1]["hp"]
    rows = [("BEST COMBO", str(max(m["run"] for m in G)), "fire"), ("DAMAGE DEALT", str(39 - hp[0]), "green"), ("DAMAGE TAKEN", str(39 - hp[1]), "red"), ("MOVES", str(G[-1]["move"]), "blue")]
    for i, (l, v, f) in enumerate(rows):
        if k > .3 + .5 * i:
            y = 108 + i * 27; blit(c, text(l, 2, "white"), 20, y); s = text(v, 3, f); blit(c, s, 250 - s.shape[1], y - 4)
            c[y + 19:y + 20, 20:250:2] = rgb("#4a3a90")
    if k > 2.3:
        cv2.rectangle(c, (10, 226), (259, 312), rgb("#ffd21f"), 1); cv2.rectangle(c, (12, 228), (257, 310), rgb("#8a4a1f"), 1)
        ctext(c, "THE GAME OF", 135, 240, 3, "white"); ctext(c, "THE CENTURY", 135, 272, 3, "gold")
    blit(c, piece("P", "b", int(b * 2) % 2, 1), 30, 326 - (2 if b % 1 < .3 else 0)); blit(c, piece("P", "b", int(b * 2) % 2, 1, True), 212, 326 - (2 if b % 1 < .3 else 0))
    ctext(c, "BYRNE - FISCHER", 135, 332, 1, "grey"); ctext(c, "NEW YORK 1956", 135, 344, 1, "grey")
    ctext(c, "CamefromXegave", 135, 370, 2, "pink")
    return c


def tiles(a, c, k, seed=0):
    """Block wipe between two pictures: 15 px tiles flip in a diagonal order."""
    ys, xs = np.mgrid[:H, :W]; o = (ys // 15 + xs // 15) / 50 + .15 * (BAYER[(ys // 15) % 4, (xs // 15) % 4])
    m = o < k * 1.2; return np.where(m[..., None], c, a)


def lowres(t):
    b = beat(t)
    if b < S.STAGE_IN:
        return vs(t)
    if b < S.STAGE_IN + .8:
        return split_open(t, (b - S.STAGE_IN) / .8)
    if b < S.WIN:
        return play(t)
    if b < S.WIN + .45:
        return tiles(play(t), winner(t), (b - S.WIN) / .45)
    if b < S.SCORE:
        return winner(t)
    if b < S.SCORE + .4:
        return tiles(winner(t), score(t), (b - S.SCORE) / .4)
    if b < S.ROLL:
        return score(t)
    k = (b - S.ROLL) / (S.END - S.ROLL); k = k * k * (3 - 2 * k)                    # the picture loses vertical hold and rolls to the attract screen
    v = vs(t - S.DUR); bar = np.zeros((14, W, 3), np.uint8); tall = np.concatenate([score(t), bar, v]); o = int(round(k * (H + 14)))
    c = tall[o:o + H].copy(); j = math.sin(math.pi * k); f = int(t * FPS)
    for y in range(0, H, 6):
        c[y:y + 6] = np.roll(c[y:y + 6], int(round(j * 9 * math.sin(y * .11 + f * 1.7))), 1)
    return c


# ------------------------------------------------------------------ CRT
@lru_cache(None)
def crt(ow, oh):
    ny, nx = np.mgrid[:oh, :ow].astype(np.float32); nx = (nx + .5) / ow * 2 - 1; ny = (ny + .5) / oh * 2 - 1
    sx, sy = nx * (1 + .022 * ny * ny), ny * (1 + .013 * nx * nx)
    u, v = (sx + 1) / 2 * W, (sy + 1) / 2 * H; k = ow / W
    sharp = lambda a: np.floor(a) + np.clip((a - np.floor(a) - .5) * k + .5, 0, 1) - .5
    scan = 1 - .17 * (.5 + .5 * np.cos(2 * np.pi * v))                              # darkest between two pixel rows
    vig = 1 - .20 * np.clip((np.hypot(nx * .8, ny * .8) - .55) / .6, 0, 1) ** 2
    ex, ey = (1 - np.abs(sx)) * ow / 2, (1 - np.abs(sy)) * oh / 2; r = 46 * ow / 1080
    qx, qy = np.maximum(r - ex, 0), np.maximum(r - ey, 0); edge = np.clip(r - np.hypot(qx, qy) + .5, 0, 1) * (ex > 0) * (ey > 0)
    g = (scan * vig * edge * 1.06).astype(np.float32)
    m1, m2 = cv2.convertMaps(sharp(u).astype(np.float32), sharp(v).astype(np.float32), cv2.CV_16SC2)
    b1, b2 = cv2.convertMaps(((u - .5) / 2).astype(np.float32), ((v - .5) / 2).astype(np.float32), cv2.CV_16SC2)
    return m1, m2, b1, b2, np.repeat(g[..., None], 3, 2)


def finish(c, ow=1080, oh=1920):
    m1, m2, b1, b2, g = crt(ow, oh); a = cv2.remap(c, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    h = cv2.resize(cv2.subtract(c, np.full_like(c, 120)), (W // 2, H // 2), interpolation=cv2.INTER_AREA); h = cv2.GaussianBlur(h, (0, 0), 3.2)
    bl = cv2.remap(h, b1, b2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.addWeighted(a, 1.0, bl, .24, 0)
    return cv2.multiply(a, g, dtype=cv2.CV_8U)


def one(a):
    n, ow, oh = a; return finish(lowres((n + .5) / FPS), ow, oh).tobytes()


def render(path, ow, oh, workers, crf=17, preset="slow"):
    import multiprocessing as mp
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ow}x{oh}", "-r", str(FPS), "-i", "-",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-profile:v", "high",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with mp.get_context("fork").Pool(workers) as pool:
        for n, f in enumerate(pool.imap(one, ((n, ow, oh) for n in range(NF)), 4)):
            p.stdin.write(f)
            if n % 300 == 0:
                print(n, NF, flush=True)
    p.stdin.close(); assert p.wait() == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--frames"); ap.add_argument("--beats"); ap.add_argument("--sheet", default="stills")
    ap.add_argument("--draft", action="store_true"); ap.add_argument("--workers", type=int, default=1); ap.add_argument("--cols", type=int, default=5); a = ap.parse_args()
    out = ROOT / "build/edits/fischer-arcade"
    if a.frames or a.beats:
        from PIL import Image
        ts = [float(x) for x in a.frames.split(",")] if a.frames else [T(float(x)) for x in a.beats.split(",")]
        ims = [finish(lowres(t)) for t in ts]
        for t, im in zip(ts, ims):
            Image.fromarray(im).save(out / f"{a.sheet}_{t:05.2f}.png")
        n = a.cols; w = 432; h = 768; sh = np.zeros((h * math.ceil(len(ims) / n), w * n, 3), np.uint8)
        for i, im in enumerate(ims):
            sh[i // n * h:i // n * h + h, i % n * w:i % n * w + w] = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        Image.fromarray(sh).save(out / f"{a.sheet}.jpg", quality=92); print(out / f"{a.sheet}.jpg")
    elif a.draft:
        render(out / "draft.mp4", 540, 960, a.workers, 22, "veryfast")
    else:
        render(out / "full.mp4", 1080, 1920, a.workers)
