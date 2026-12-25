"""block-money: all times (beats of the song), words, camera and the game itself.

beat k of the song = 0.3237 + 0.43491 k s. The bass plays 5 hits in 8 beats (0, 1.5, 3, 4.5, 6); it drops at beat 19 = 8.587 s."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build/edits/block-money"
PGN = ROOT / "edits/games/anderssen-kieseritzky-1851.pgn"
SONG = ROOT / "music_in/money-so-big.m4a"
W, H, FPS = 1080, 1920, 30
T0, TB = .3237, .434909
t_of = lambda b: T0 + TB * b
b_of = lambda t: (t - T0) / TB
DUR = t_of(59) + .30
N = int(round(DUR * FPS))
fr = lambda b: t_of(b) * FPS
bt = lambda f: b_of(f / FPS)
clamp = lambda u: min(1.0, max(0.0, u))
smooth = lambda u: clamp(u) ** 2 * (3 - 2 * clamp(u))
out3 = lambda u: 1 - (1 - clamp(u)) ** 3
out5 = lambda u: 1 - (1 - clamp(u)) ** 5

# ---- game ------------------------------------------------------------------------------------------------------------------
KEEP = {22: 9.0, 36: 12.5, 38: 15.5,                    # ply: beat on which it lands; the three losses, then everything from 20.Ke2 on
        39: 19.0, 40: 23.5, 41: 27.0, 42: 31.5, 43: 35.0, 44: 39.5, 45: 43.0}


def game():
    import chess
    import chess.pgn
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), []
    for i, m in enumerate(g.mainline_moves(), 1):
        assert m in b.legal_moves
        before = {chess.square_name(s): q.symbol() for s, q in b.piece_map().items()}
        san, cap, p = b.san(m), b.piece_at(m.to_square), b.piece_at(m.from_square).symbol()
        b.push(m)
        out.append(dict(ply=i, san=san, a=chess.square_name(m.from_square), b=chess.square_name(m.to_square), piece=p, cap=cap.symbol() if cap else None,
                        before=before, after={chess.square_name(s): q.symbol() for s, q in b.piece_map().items()}, land=KEEP.get(i)))
    return out, b


def sq(name):
    return np.array([ord(name[0]) - 97 - 3.5, int(name[1]) - 4.5, 0.0])



# ---- shots -----------------------------------------------------------------------------------------------------------------
# name: first beat, last beat, world, kind of picture.  real = every frame in 3D, keys = still scene: a few pictures, the frames between are
# projected from them with their depth, home = the board film: one plate per world and only the moving part again
SHOTS = dict(
    A=(-9, 4.5, "void", "keys"), B=(4.5, 7.5, "void", "keys"), C=(7.5, 11, "void", "real"), D=(11, 14, "void", "real"), E=(14, 17, "void", "real"), F=(17, 19, "void", "real"),
    M1=(19, 20.5, "meadow", "home"), H1=(20.5, 22, "meadow", "keys"), M2=(22, 27, "canyon", "home"), M3=(27, 28.5, "snow", "home"), H2=(28.5, 30, "snow", "keys"),
    M4=(30, 35, "moon", "home"), M5=(35, 36.5, "blossom", "home"), H3=(36.5, 38, "blossom", "keys"), M6=(38, 43, "void", "home"),
    X=(43, 46.6, "red", "real"), T=(46.6, 51, "red", "top"), Z=(51, 54.5, "red", "keys"), Y=(54.5, 99, "red", "keys"))


def shot(b):
    return next(k for k, v in SHOTS.items() if v[0] <= b < v[1])


def span(k):
    """frames of a shot"""
    a, b = SHOTS[k][:2]
    f = [f for f in range(N) if a <= bt(f) < b]
    return f[0], f[-1]


mixv = lambda a, b, u: np.asarray(a, float) * (1 - u) + np.asarray(b, float) * u
sway = lambda b: np.array([.018 * np.sin(b * 1.1), .012 * np.sin(b * .8 + 1), .012 * np.sin(b * 1.35 + 2)])


def cam(k, b):
    """-> place, aim, focal length in px, roll in degrees, point in focus (board frame)"""
    a0, a1 = SHOTS[k][:2]
    a0, a1 = max(a0, -.75), min(a1, 59.6)
    u = (b - a0) / (a1 - a0)
    if k == "A":                                         # along the queen on d1, from the glowing collar up to the crown
        e = smooth(u * .55 + .45) * .5 + u * .5
        return mixv((-1.55, -7.3, .55), (-1.95, -7.0, 1.75), e) + sway(b), mixv((-.62, -3.5, .75), (-.55, -3.5, 1.18), e), 2700, -4 + 5 * u, (-.5, -3.5, 1.1)
    if k == "B":                                         # the king on f1, the enemy glows far behind him
        e = out3(u)
        return mixv((2.35, -8.6, .85), (2.05, -8.0, 1.0), e) + sway(b), mixv((1.55, -3.5, 1.28), (1.5, -3.5, 1.32), e), 2150, 1.5 - 2 * u, (1.5, -3.5, 1.2)
    if k == "C":                                         # the pawn on c6 takes the bishop on b5; then the gold is followed to the heap
        e, g = out3(u * 1.8), smooth((b - 9.15) / 1.35)
        return mixv(mixv((-5.0, -2.9, 1.35), (-4.75, -2.55, 1.25), e), (-3.6, -1.3, 1.9), g) + sway(b), mixv((-2.15, .95, .55), (-1.0, 5.2, .75), g), 1750 + 60 * g, -2 + 2 * u, mixv((-2.4, .6, .5), (-1.0, 5.6, .5), g)
    if k == "D":                                         # the bishop comes down the long diagonal into the rook on g1
        e, g = out3(u * 1.8), smooth((b - 12.7) / 1.2)
        return mixv((5.2, -6.9, 1.15), (4.85, -6.5, 1.3), e) + sway(b) + [0, 0, .75 * g], mixv((2.15, -3.1, .75), (1.2, -.6, 1.15), g), 1750, 2 - 2 * u, mixv((2.4, -3.4, .6), (.3, 5.5, .6), g)
    if k == "E":                                         # over the shoulder of the king: the queen takes the rook on a1, check along the rank
        e = out3(u * 1.5)
        return mixv((5.1, -5.75, 1.75), (4.75, -5.6, 1.65), e) + sway(b), mixv((-1.6, -3.0, .78), (-1.5, -3.0, .88), e), 2250, -1.5 + 2 * u, (-3.4, -3.5, .7)
    if k == "F":                                         # his king, calm; then he steps out of the check, and the bass drops
        e, g = u ** 1.6, smooth((b - 17.9) / 1.1)
        return mixv((-.75, -7.45, .75), (-.35, -5.9, .95), e) + sway(b), mixv((1.40, -3.5, 1.32), (.60, -2.6, 1.40), g), 2000, 2 - 2 * u, mixv((1.5, -3.5, 1.2), (.5, -2.5, 1.2), g)
    if k == "H1":
        e = out5(u) * .8 + .2 * u
        return mixv((-2.6, -7.6, .75), (-1.35, -6.5, .95), e) + sway(b), mixv((.75, -2.5, 1.25), (.62, -2.5, 1.42), e), 1550, 3 * (1 - e), (.5, -2.5, 1.2)
    if k == "H2":                                        # the knight on g7, the black king in check behind him
        e = out5(u) * .8 + .2 * u
        return mixv((1.35, -1.75, .75), (1.62, -.95, .92), e) + sway(b) * .7, mixv((1.98, 2.7, 1.0), (1.92, 2.7, 1.10), e), 1720, -3 * (1 - e), (2.5, 2.3, .8)
    if k == "H3":                                        # the queen on f6, the king on d8
        e = out5(u) * .8 + .2 * u
        return mixv((2.35, -2.6, .62), (2.0, -1.75, .78), e) + sway(b) * .7, mixv((1.02, 1.8, 1.25), (.92, 1.8, 1.42), e), 1720, 3 * (1 - e), (1.5, 1.4, 1.1)
    if k == "X":                                         # the mate: low beside the bishop, then up over the board
        e, g = out3((b - 43) / 2.0), smooth((b - 44.9) / 1.7)
        lo = mixv((1.95, -.75, 1.45), (1.62, -.15, 1.62), e) + sway(b) * .7
        c, f = TOP[0], TOP[2]
        return mixv(lo, c, g) + np.array([0, -2.0, 0]) * np.sin(np.pi * g), mixv(mixv((-.02, 3.0, .92), (-.08, 3.0, .86), e), TOP[1], g), 1650 * (1 - g) + f * g, 0, mixv((.2, 2.9, .8), (0, 0, 0), g)
    if k == "T":
        return *map(np.array, TOP[:2]), TOP[2], 0, (0, 0, 0)
    if k == "Z":                                         # the rich king, alone
        e = out3(u) * .6 + .4 * u
        return mixv((-2.15, .75, .62), (-1.95, 1.1, .60), e) + sway(b) * .5, mixv((-.34, 3.72, 1.45), (-.34, 3.72, 1.72), e), 1750, 0, (-.5, 3.5, 1.0)
    if k == "Y":                                         # and the man who mated him
        e = out3(u) * .6 + .4 * u
        return mixv((1.75, -7.1, 1.05), (1.60, -6.6, 1.10), e) + sway(b) * .5, mixv((.28, 0, 1.75), (.28, 0, 1.95), e), 1700, 0, (.5, -2.5, 1.0)
    raise KeyError(k)


TOP = ((0, -1.55, 14.2), (0, .28, 0), 1760)              # the mate read from above
KEYS = dict(A=6, B=4, H1=4, H2=4, H3=4, Z=3, Y=4)        # pictures per "keys" shot
FLASH = (19, 22, 27, 30, 35, 38, 43, 51, 54.5)           # white, at most two frames full
WHIP = (4.5, 7.5, 11, 14, 17, 20.5, 28.5, 36.5)          # cuts with a whip of the camera
COVERED = ("c7", "e8", "e7")                             # flight squares of the king on d8 that White covers (c8, d7: his own pieces)

# ---- words: box, first beat of every word is given in seconds of the song (measured on the voice), end ------------------------
WORDS = [
    (((1.80, "yeah..."),), 2.27),
    (((2.35, "they"), (2.52, "say"), (2.70, "anderssen")), 2.94),
    (((2.97, "keeps"), (3.27, "losing.")), 3.56),
    (((4.08, "a"), (4.29, "bishop."), (4.74, "gone.")), 5.09),
    (((5.35, "a"), (5.47, "rook."), (5.77, "gone.")), 5.88),
    (((5.92, "black"), (6.12, "gets"), (6.29, "rich.")), 6.40),
    (((6.80, "both"), (7.06, "rooks."), (7.27, "gone.")), 7.57),
    (((7.60, "how"), (7.70, "he"), (7.80, "so"), (7.97, "calm")), 8.13),
    (((8.15, "with"), (8.32, "it?")), 8.57),
    (((17.72, "his"), (17.94, "queen"), (18.16, "too.")), 18.98),
]


if __name__ == "__main__":
    g, b = game()
    for m in g:
        print(m["ply"], m["san"], m["a"], m["b"], "x" + m["cap"] if m["cap"] else "", m["land"] or "", "%.2f" % t_of(m["land"]) if m["land"] else "")
    print(b, N, DUR)
    for p in (22, 36, 38):
        import chess
        print(p, g[p - 1]["san"], g[p - 1]["before"])
