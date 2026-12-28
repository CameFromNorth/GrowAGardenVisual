"""one-nil: all timing, cameras, words and the movement of every statue.  Pure numpy; used by film.py (render) and finish.py (light, type).

Time is counted in beats of the song: second = .18 + .5456 * beat.  The film runs from beat 10 to beat 62.
"""
import math
from pathlib import Path

import chess
import chess.pgn
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "build/edits/one-nil"
PGN = ROOT / "edits/games/morphy-opera-1858.pgn"
SONG = ROOT / "music_in/matushka-ultrafunk.mp3"
FPS, T0, BEAT, B0, B1 = 30, .18, .5456, 10, 62
FPB = BEAT * FPS                                          # 16.368 frames per beat
N = round((B1 - B0) * FPB)                                # 851
SZ, SXY = 1.36, 1.20
TOPZ = {k: v * SZ for k, v in dict(p=.68, n=.86, b=.915, r=.79, q=.955, k=1.163).items()}
RAD = {k: v * SXY for k, v in dict(p=.290, n=.335, b=.325, r=.335, q=.355, k=.355).items()}

fr = lambda b: int(round((b - B0) * FPB))                 # beat -> frame
bt = lambda f: B0 + f / FPB                               # frame -> beat
SEC = BEAT                                                # seconds per beat

LAND = {p: 11.0 + p for p in range(1, 31)} | {31: 44.0, 32: 45.0, 33: 48.0}      # ply -> beat of landing
LAND = {p: bt(fr(b)) for p, b in LAND.items()}            # exactly on a frame
DUR = {p: .55 for p in range(1, 31)} | {23: .62, 25: .62, 27: .95, 31: .62, 32: .62, 33: 2.0}

SHOTS = [("A", 10, 12.0), ("T", 12.0, 18.40), ("L", 18.40, 19.44), ("T", 19.44, 35.34), ("M", 35.34, 38.44), ("T", 38.44, 41.36), ("V", 41.36, 43.34),
         ("D", 43.34, 46.0), ("E", 46.0, 48.45), ("F", 48.45, 50.55), ("G", 50.55, 52.42), ("H", 52.42, 55.0), ("I", 55.0, 58.3), ("S", 58.3, 62.01)]


def shot(f):
    for i, (n, a, z) in enumerate(SHOTS):
        if fr(a) <= f < fr(z):
            return i, n, a, z
    return len(SHOTS) - 1, *SHOTS[-1]


def sq(s):
    s = chess.square_name(s) if isinstance(s, int) else s
    return np.array([ord(s[0]) - 97 - 3.5, int(s[1]) - 4.5])


clamp = lambda x, a=0.0, b=1.0: min(b, max(a, x))
smooth = lambda x: (lambda t: t * t * (3 - 2 * t))(clamp(x))
smoother = lambda x: (lambda t: t ** 3 * (t * (6 * t - 15) + 10))(clamp(x))


# ------------------------------------------------------------------------------------------------ the game
class Game:
    """follows every statue by the square it stood on at the start"""
    def __init__(s):
        g = chess.pgn.read_game(open(PGN))
        b = g.board()
        s.kind = {chess.square_name(q): b.piece_at(q).symbol() for q in chess.SQUARES if b.piece_at(q)}
        at = {q: chess.square_name(q) for q in chess.SQUARES if b.piece_at(q)}
        s.moves = {i: [] for i in s.kind}                 # id: [(ply, from, to)]
        s.dead = {}                                       # id: ply that takes it
        s.plies, s.san, s.fen = [], {}, {0: b.board_fen()}
        s.at = {0: {chess.square_name(q): i for q, i in at.items()}}
        for p, m in enumerate(g.mainline_moves(), 1):
            s.san[p] = b.san(m)
            if b.is_capture(m):
                s.dead[at[m.to_square]] = p
                at.pop(m.to_square)
            if b.is_castling(m):
                a, z = (chess.A1, chess.D1) if m.to_square == chess.C1 else (chess.H1, chess.F1)
                s.moves[at[a]].append((p, a, z))
                at[z] = at.pop(a)
            i = at.pop(m.from_square)
            s.moves[i].append((p, m.from_square, m.to_square))
            at[m.to_square] = i
            b.push(m)
            s.plies.append(m)
            s.fen[p] = b.board_fen()
            s.at[p] = {chess.square_name(q): i for q, i in at.items()}
        s.end = b
        s.hero = s.at[33]["d8"]                           # the rook that mates: it began on h1

    def yaw(s, i):
        k = s.kind[i]
        if k in "Nn":
            left = i[0] in "abcd"
            return math.radians((180 + 38 if k == "N" else 180 - 38) if left else (-38 if k == "N" else 38))
        if k in "Bb":
            return math.radians(-60 if k == "B" else 120)
        return 0.0


G = Game()
HERO = G.hero


def run(u):
    """a heavy statue slides: leans in, rushes, stands"""
    t = clamp(u)
    return t ** 2.1 * (1 + 1.35 * (1 - t))


def hero_run(u):
    return clamp(u) ** 2.35


def ply_state(b):
    """last ply that stands at beat b"""
    return max([p for p, l in LAND.items() if l <= b + 1e-6], default=0)


def moving(b):
    """statues that are not at rest at beat b (sliding, or lying in pieces)"""
    out = []
    for i in G.kind:
        for p, a, z in G.moves[i]:
            if LAND[p] - DUR[p] < b < LAND[p] - 1e-6:
                out.append(i)
        q = G.dead.get(i)
        if q and 0 < (b - LAND[q]) * SEC + .05 < SHARD:
            out.append(i)
    return out


SHARD = .52                                               # seconds until the fragments are gone


def pose(i, b):
    """statue i at beat b -> position (3), lean axis-angle (vector), seconds since it was hit (or None)"""
    k = G.kind[i].lower()
    x = np.array([*sq(i), 0.0])
    lean = np.zeros(3)
    for p, a, z in G.moves[i]:
        t1, d = LAND[p], DUR[p]
        A, Z = sq(a), sq(z)
        if b >= t1 - 1e-6:
            x[:2] = Z
            continue
        if b <= t1 - d:
            break
        u = (b - t1 + d) / d
        e = hero_run(u) if p == 33 else run(u)
        x[:2] = A + (Z - A) * e
        n = (Z - A) / np.linalg.norm(Z - A)
        hop = 1.15 if k == "n" else 1.55 if p == 23 and k == "r" else 0
        if hop:
            x[2] = hop * 4 * e * (1 - e)
        tilt = math.radians(9 if p != 33 else 10) * (math.sin(math.pi * clamp(u / .8)) if u < .8 else -.55 * math.sin(math.pi * (u - .8) / .2))
        lean = np.array([-n[1], n[0], 0]) * tilt          # turn about the horizontal axis across the path: head goes first
        break
    q = G.dead.get(i)
    hit = None
    if q is not None:
        t = (b - LAND[q]) * SEC + .05                     # it breaks a moment before the taker stands
        if t > 0:
            hit = t
    return x, lean, hit


KING, FALL0, FALL1 = "e8", 55.12, 56.9                    # the king topples
FALL = np.array([-.50, -.866])                            # in this direction: over the empty squares d7 and d6


def king_fall(b):
    """angle of the fall (radians), about the front edge of his foot"""
    if b <= FALL0:
        return 0.0
    u = (b - FALL0) / (FALL1 - FALL0)
    end = math.radians(94)
    if u < 1:
        return end * (.10 * smooth(u * 2.2) * (1 - u ** 3) + u ** 3.6)
    t = (b - FALL1) * SEC
    return end - .10 * abs(math.sin(t * 13)) * math.exp(-t * 7)


# ------------------------------------------------------------------------------------------------ the ball and slow motion
def world_time(b):
    """seconds after the goal, slowed down after the blow"""
    if b <= 48:
        return (b - 48) * SEC
    t, x = 0.0, 48.0
    n = max(1, int((b - 48) * 60))
    dt = (b - 48) / n
    for _ in range(n):
        x += dt
        sp = 1.0 - .885 * smooth((x - 48.16) / .26)
        t += sp * dt * SEC
    return t


BR = .185                                                 # radius of the ball
HIT = np.array([.50, 1.14])                                # x, z where the ball meets the net
SHOT = 47.42


def ball(b):
    """-> position, push of the net (units), roll angle"""
    A = np.array
    if b < 38.0:                                          # waits beside the pitch until his rook has arrived
        return A([4.95, -4.95, BR]), 0.0, 0.0
    if b < 46:
        return A([-.46, -2.70, BR]), 0.0, 0.0
    if b < SHOT:
        y0 = pose(HERO, b)[0][1]
        y = max(-2.70, y0 + .62 + .14 * math.sin((b - 46) * 9) ** 2 * clamp((b - 46.5) * 2))
        return A([-.46, y, BR + .05 * abs(math.sin((b - 46) * 7)) * clamp((b - 46.6) * 3)]), 0.0, -(y + 2.70) / BR
    p0, _, a0 = ball(SHOT - 1e-6)
    p1 = A([HIT[0], 4.72, HIT[1] - .05])
    if b < 48:
        u = (b - SHOT) / (48 - SHOT)
        e = u ** 1.15
        p = p0 + (p1 - p0) * e
        p[2] = p0[2] + (p1[2] - p0[2]) * (1 - (1 - e) ** 1.7)
        return p, 0.0, a0 - 14 * u
    if b >= 52.42:                                        # it lies in the net
        return A([HIT[0] + .05, 4.70, BR]), .10, a0 - 20
    t = world_time(b)
    push = .92 * math.sin(min(t / .105, 1) * math.pi / 2) if t < .105 else .92 * (.40 + .60 * math.exp(-(t - .105) * 5.0) * math.cos((t - .105) * 9))
    push = max(push, 0)
    fall = 0 if t < .12 else 4.9 * .55 * (t - .12) ** 2
    return A([p1[0], 4.72 + push * .78, max(BR, p1[2] + .05 * min(t / .1, 1) - fall)]), push, a0 - 14 - t * 9


# ------------------------------------------------------------------------------------------------ cameras
def spline(keys, b):
    """keys: [(beat, vector)], smooth, no overshoot"""
    T = np.array([k[0] for k in keys], float)
    P = np.array([k[1] for k in keys], float)
    if b <= T[0]:
        return P[0]
    if b >= T[-1]:
        return P[-1]
    i = int(np.searchsorted(T, b) - 1)
    m = np.zeros_like(P)
    for j in range(1, len(T) - 1):
        d0, d1 = (P[j] - P[j - 1]) / (T[j] - T[j - 1]), (P[j + 1] - P[j]) / (T[j + 1] - T[j])
        m[j] = np.where(d0 * d1 > 0, 2 * d0 * d1 / np.where(np.abs(d0 + d1) < 1e-9, 1, d0 + d1), 0)
    h = T[i + 1] - T[i]
    t = (b - T[i]) / h
    return (2 * t ** 3 - 3 * t ** 2 + 1) * P[i] + (t ** 3 - 2 * t ** 2 + t) * h * m[i] + (-2 * t ** 3 + 3 * t ** 2) * P[i + 1] + (t ** 3 - t ** 2) * h * m[i + 1]


TAC = dict(loc=(.22, -11.19, 15.54), target=(.22, 1.4, 0), hfov=31)
SCR = dict(loc=(0, -2.0, 5.1), target=(0, 15.2, 7.4), hfov=28)


def shake(b, seed, amp, freq=11.0):
    r = np.random.default_rng(seed)
    a, p, f = r.uniform(.5, 1, 9), r.uniform(0, 6.28, 9), r.uniform(.7, 1.6, 9) * freq * 6.28 * SEC
    v = a * np.sin(b * f + p)
    return np.array([v[:3].sum(), v[3:6].sum(), v[6:].sum()]) * amp / 2


def camera(f):
    """frame -> loc, target, hfov, roll, fstop, focus"""
    b = bt(f)
    _, n, a, z = shot(int(math.floor(f + .5)))
    u = (b - a) / (z - a)
    if n in "TH":
        return dict(TAC, roll=0.0, fstop=None, focus=None)
    if n == "S":
        return dict(SCR, roll=0.0, fstop=.28, focus=17.2)
    if n == "A":                                          # from the screen, over the pitch, up to the high camera
        e = smoother((b - 10.35) / 1.60)
        loc = np.array(SCR["loc"]) * (1 - e) + np.array(TAC["loc"]) * e + np.array([-1.6, -1.2, 1.2]) * math.sin(math.pi * e)
        d0 = np.array(SCR["target"], float) - SCR["loc"]
        d1 = np.array(TAC["target"], float) - TAC["loc"]
        d0, d1 = d0 / np.linalg.norm(d0), d1 / np.linalg.norm(d1)
        d = d0 * (1 - e) + d1 * e
        return dict(loc=tuple(loc), target=tuple(loc + d / np.linalg.norm(d) * 10), hfov=28 + 3 * e + 16 * math.sin(math.pi * e), roll=-5 * math.sin(math.pi * e), fstop=.28 + 6 * e, focus=17.2)
    if n == "L":                                          # the bishop takes the knight, seen from the grass
        loc = np.array([-.35, -2.05, .34]) + np.array([.28, .10, .03]) * u + shake(b, 1, .010 * math.exp(-max(0, b - 19) * 6) * (b >= 18.95))
        return dict(loc=tuple(loc), target=(1.85, -1.02, .52), hfov=48, roll=2.0, fstop=2.2, focus=(1.5, -1.5, .5))
    if n == "M":                                          # one low shot up the d-file: a rook takes, is taken, the blue rook steps in
        loc = spline([(35.34, (-.82, -5.7, 1.30)), (36.0, (-.72, -3.2, .98)), (37.08, (-.66, -2.0, .88)), (38.0, (-.96, -6.35, 1.45)), (38.44, (-.94, -6.25, 1.42))], b)
        loc = loc + shake(b, 2, .010 * (math.exp(-abs(b - 36) * 6) + math.exp(-abs(b - 37) * 6) + math.exp(-abs(b - 38) * 6)))
        return dict(loc=tuple(loc), target=(-.34, 2.4, .42), hfov=43, roll=0.0, fstop=2.6, focus=float(spline([(35.34, [4.5]), (36, [5.8]), (37.2, [5.0]), (37.8, [3.0]), (38.44, [2.9])], b)[0]))
    if n == "V":
        loc = np.array([-2.15, -8.2, 5.25]) + np.array([.35, .75, -.45]) * smooth(u)
        return dict(loc=tuple(loc), target=(-.62, 1.0, .35), hfov=43, roll=0.0, fstop=2.6, focus=(-.3, .5, .3))
    if n == "D":
        loc = spline([(43.34, (2.15, -3.75, 3.05)), (44.1, (1.55, -2.35, 2.80)), (45.2, (1.35, -2.05, 2.70)), (46, (1.15, -2.05, 2.60))], b)
        tgt = spline([(43.34, (-2.35, .30, .75)), (44.1, (-1.50, 3.3, 1.28)), (45.05, (-1.40, 3.3, 1.30)), (46, (-.65, 3.4, 1.25))], b)      # follows the queen, then finds the king alone
        loc = loc + shake(b, 3, .012 * (math.exp(-abs(b - 44) * 6) + math.exp(-abs(b - 45) * 6)))
        return dict(loc=tuple(loc), target=tuple(tgt), hfov=44, roll=0.0, fstop=2.8, focus=float(np.linalg.norm(tgt - loc)))
    if n in "EF":                                         # the run and, in the same shot, the goal; the camera comes to rest at 48.45
        b = min(b, 48.45)
        loc = spline([(46, (-.02, -6.0, 2.05)), (46.7, (-.04, -4.9, .85)), (47.35, (-.22, -2.3, .26)), (47.75, (-.48, -.30, .16)), (48.0, (-.65, .74, .125)), (48.45, (-.665, 1.03, .125))], b)
        tgt = spline([(46, (-.15, 1.5, .10)), (46.7, (-.12, 2.6, .30)), (47.35, (-.02, 3.4, .70)), (48.0, (.14, 4.0, 1.22)), (48.45, (.085, 4.0, 1.24))], b)
        h = float(spline([(46, [43]), (47.3, [47]), (47.9, [54]), (48.12, [49]), (48.45, [50])], b)[0])
        s = shake(b, 4, .020 * math.exp(-max(0, b - 48) * 3.2) * (b >= 48) * (1 - smooth((b - 48.15) / .30)) + .0035 * clamp(b - 46.6) * (b < 48), 13)
        foc = float(spline([(46, [3.0]), (48, [2.72]), (48.45, [2.55])], b)[0])
        return dict(loc=tuple(loc + s * [1, .4, .6]), target=tuple(tgt + s * 2), hfov=h, roll=-2.5 * clamp(b - 47) + s[0] * 60, fstop=3.2, focus=foc)
    if n == "G":                                          # behind the net
        loc = np.array([-1.02, 7.30, .90])
        return dict(loc=tuple(loc), target=(.18, 3.9, .78), hfov=43, roll=1.5, fstop=1.9, focus=(HIT[0], 5.0, .9))
    if n == "I":
        loc = np.array([-2.60, 1.25, 1.70])
        return dict(loc=tuple(loc), target=(.0, 2.76, .50), hfov=51, roll=-1.5, fstop=2.4, focus=(.0, 2.7, .5))


def frame_move(f):
    """movement of the finished picture where the 3-D camera stands still: zoom, centre x, centre y, shift x, shift y (parts of the width)"""
    b = bt(f)
    _, n, a, z = shot(f)
    u = (b - a) / (z - a)
    if n == "T":
        return 1 + .030 * (b - 12) / 29.4, .5, .57, 0, 0
    if n == "H":
        return 1 + .035 * smooth(u), .5, .57, 0, 0
    if n == "S":                                          # slowly back, so that the last picture is the first one
        return 1.06 - .06 * smooth(u), .5, .42, .006 * math.sin(math.pi * u), 0
    if n == "F":
        return 1 + .075 * u ** 1.5, .47, .56, 0, 0
    if n == "G":
        return 1.03 + .05 * u, .30 + .25 * u, .52, 0, 0
    if n == "I":
        s = shake(b, 6, .016 * math.exp(-max(0, b - FALL1) * 4) * (b >= FALL1 - 1e-6))
        return 1.035 + .05 * smooth(u), .45, .55, s[0], s[1]
    return None


REST = FALL1 + .70                                        # from here the fallen king does not move any more


# ------------------------------------------------------------------------------------------------ words: (from beat, to beat, rows, x, y, size); *word* is blue
WORDS = [(10.2, 11.7, ["paris, 1858."], 60, 330, 132),
         (14, 17.6, ["one player", "against *two.*"], 60, 385, 122),
         (30, 33.4, ["a knight", "for two pawns."], 60, 385, 122),
         (36, 38.44, ["a rook", "for a knight."], 60, 362, 116),
         (41.75, 43.34, ["he had already", "*seen* it."], 60, 300, 132),
         (44, 45.9, ["his queen", "for nothing."], 60, 362, 116),
         (52.6, 54.9, ["mate."], 60, 410, 170)]

if __name__ == "__main__":
    print(N, "frames,", round(N / FPS, 2), "s; hero", HERO, G.end.is_checkmate())
    for n, a, z in SHOTS[1:]:                             # no cut while a statue moves
        t = P_ = [p for p in LAND if fr(LAND[p] - DUR[p]) + 1 < fr(a) < fr(LAND[p])]
        assert not t, (n, a, t)
    for n, a, z in SHOTS:
        print(n, a, z, fr(a), fr(z), fr(z) - fr(a))
