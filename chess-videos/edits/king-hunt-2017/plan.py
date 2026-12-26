"""The film as data: measured beats of the song, game, story lines, camera.  One step = one beat; beat 0 = 16.Rxd8."""
from pathlib import Path

import numpy as np

SLUG = NAME = "king-hunt-2017"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/bai-ding-2017.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 117.0, 72.0, 600.0                         # board: square size, left and top edge on screen

# ======== the song: Night Dancer (slowed, "best part"), its last 29 seconds up to the real end of the file; 101.7 beats a minute ==============
# Seconds of the song, beats -2, -1, 0, ...: onsets found by beats.py (the last one is extrapolated; it lies after the end of the film).
# Bars have four beats: 2, 6, 10, ... are first beats.  Beat 22 (38.706 s) is the strongest stroke of the stretch, 30 and 38 are the next first beats of a phrase.
# The last strokes are beat 46 (52.875 s, "white resigned.") and 48 (54.059 s); from 54.2 s on the recording itself dies away, it ends at 54.75 s.
SONG = ROOT / "music_in/night-dancer-slowed-best-part.mp3"
BEATS = np.array([
24.544, 25.132, 25.727, 26.323, 26.907, 27.501, 28.082, 28.684, 29.267, 29.853, 30.441, 31.029, 31.622, 32.227, 32.806, 33.401, 33.984, 34.569, 35.168, 35.757,
36.345, 36.944, 37.528, 38.118, 38.706, 39.299, 39.885, 40.477, 41.068, 41.662, 42.251, 42.841, 43.431, 44.020, 44.610, 45.198, 45.794, 46.392, 46.974, 47.568,
48.155, 48.742, 49.334, 49.925, 50.516, 51.106, 51.696, 52.287, 52.875, 53.471, 54.059, 54.651, 55.242])
FIRST = -2
B0, B1, KB = -.25, 49.08, 0
SONG_IN = float(np.interp(B0 - FIRST, np.arange(len(BEATS)), BEATS))
T = BEAT = float(np.diff(BEATS).mean())      # mean length of a beat
_i = np.arange(len(BEATS)) + FIRST
t_of = lambda b: float(np.interp(b, _i, BEATS)) - SONG_IN                # seconds of the film
b_of = lambda t: float(np.interp(t + SONG_IN, BEATS, _i))
f_of = lambda b: t_of(b) * FPS
NF = round(t_of(B1) * FPS)
DUR = NF / FPS

# ======== the game: ply -> beat of its landing (ply 31 = 16.Rxd8) ==========================================================================
LAND = {31: 0, 32: 2, 33: 4, 34: 5, 35: 6, 36: 8, 37: 9, 38: 10, 39: 11,      # 16.Rxd8 cxb2+ 17.Ke2 Rxd8 18.Qxb2 Na4 19.Qc2 Nc3+ 20.Kf3
        40: 14, 41: 16, 42: 17, 43: 18, 44: 20, 45: 21, 46: 22,               # 20...Rd4 21.h3 h5 22.Bh2 g4+ 23.Kg3 Rd2
        47: 24, 48: 26, 49: 28, 50: 30, 51: 32, 52: 36,                       # 24.Qb3 Ne4+ 25.Kh4 Be7+ 26.Kxh5 Kg7
        61: 40, 62: 41, 63: 42, 64: 44}                                       # 31.Nxf7 Bg6+ 32.Kxg4 Ne5+
# 27.Bf4 Bf5 28.Bh6+ Kh7 29.Qxb7 Rxf2 30.Bg5 Rh8 are not shown: on this beat the board goes to the position after them, with a card that says so.  The white king stays on h5 in them.
JUMP = (61, 38)


def _frames(gap=18):
    """the frame of every landing: the one next to its beat, but never less than 18 frames (0.6 s) after the one before.  A beat is 17.7 frames: a landing moves by half a frame or so."""
    f = [t_of(b) * FPS for b in LAND.values()]
    best = {round(f[0]) + d: (abs(round(f[0]) + d - f[0]), [round(f[0]) + d]) for d in (0,)}
    for x in f[1:]:
        new = {}
        for k in range(round(x) - 1, round(x) + 2):
            c = [(max(v[0], abs(k - x)), v[1] + [k]) for q, v in best.items() if k - q >= gap]
            if c:
                new[k] = min(c, key=lambda v: (v[0], sum(abs(p - r) for p, r in zip(v[1], f))))
        best = new
    return dict(zip(LAND, min(best.values(), key=lambda v: v[0])[1]))


FRAME = _frames()
LOSER = "K"
_n = sorted(LAND)
KEY, KEY2, KEY3 = _n.index(31), _n.index(40), _n.index(52)       # the queen falls, the quiet rook move, the quiet king move
KEYS = (KEY, KEY2, KEY3)
BF, BL, MATE = LAND[40], LAND[52], LAND[64]             # MATE = the last check: both answers lose to a forced mate

# ======== the scenes: one board from the first to the last frame ===========================================================================
SC = 1                                                  # "why?"
# the light goes out but for two pieces: (from, to, beat of the lines, piece that will move, index of its ply, the king, lines)
HUSHES = [(11, BF - .02, 11, "d8", KEY2, "f3", [("no check this time.", 60, 352, 108, "k"), ("he offers a rook too.", 60, 494, 103, "r")]),
          (32, BL - .02, 32, "g8", KEY3, "h5", [("another quiet move.", 60, 352, 104, "k"), ("with his own king.", 60, 494, 116, "r")])]
hush = lambda b: next((h for h in HUSHES if h[0] <= b < h[1] + .02), None)
END = 46                                                # the last first beat of a bar: "white resigned."
RESIGN = END + .6                                       # his king hits the board

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("he let white", 58, 206, 160, "k"), ("take his queen.", 58, 344, 137, "k")]
WHY = [("why?", 50, 520, 214, "r")]
HOOK_OUT = 4
NAME_TAG = ("ding liren, 25 \u2013 china 2017", 70, 1590, 46, "k")
TAG_OUT = 7
CAPS = [                                                # first beat, last beat, lines
    (4, 8, [("watch", 58, 326, 226, "k"), ("the king.", 54, 522, 214, "r")]),
    (8, 11, [("a knight", 58, 330, 210, "k"), ("jumps in.", 54, 520, 212, "r")]),
    (16, 19, [("if white takes it,", 58, 330, 124, "k"), ("his queen falls.", 58, 490, 132, "r")]),
    (19, 22, [("the pawns", 58, 336, 178, "k"), ("push him on.", 54, 506, 164, "r")]),
    (22, 26, [("the same trap", 58, 330, 140, "k"), ("again.", 54, 522, 260, "r")]),
    (26, 30, [("the king can only", 58, 330, 120, "k"), ("go forward.", 54, 512, 180, "r")]),
    (30, 32, [("one square", 58, 336, 178, "k"), ("left.", 54, 520, 260, "r")]),
    (38, 41, [("four moves", 58, 336, 168, "k"), ("later.", 54, 520, 260, "r")]),
    (41, 44, [("six king moves.", 58, 330, 128, "k"), ("seven checks.", 58, 496, 142, "r")]),
    (44, END, [("two ways out.", 58, 330, 146, "k"), ("both end in mate.", 58, 490, 116, "r")])]
HELD = (END,)                                           # captions that are not thrown out
BLOW = [(BF, "20...Rd4!", 44, 430, 246, "r"), (BL, "26...Kg7!", 44, 430, 250, "r")]
BLOW_OUT = 2.0
RESIGNED = [("white", 52, 290, 256, "k"), ("resigned.", 50, 500, 236, "r")]
SIGN = ("CamefromXegave", 70, 1590, 44, "k")
SIGN_IN = END

# ======== red squares: (square, from beat, to beat, strength): the walk of the king, step by step =============================================
STEPS = [("e1", 2), ("e2", 4), ("f3", 11), ("g3", 21), ("h4", 28), ("h5", 32), ("g4", 42)]
RED = [("d8", KB, 2, 1)] + [(q, b, 99, .72) for q, b in STEPS] + [("g4", MATE, END - .1, 1)]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
D8 = ((3.7, 2.05), 1.75, .03, "hit")                    # the picture of the first frame, and of the last: they meet when the film loops
OPEN = (1.35, 2.0)                                      # the first close-up ends
EVENTS = [
    (B0 - 2, B0 - 1, *OPEN, *D8),                                        # 16.Rxd8
    (8, 8, 11, 11, (4.0, 0), 1.10, .0, "cut top"),                       # Na4 Qc2 Nc3+
    (BF - .8, BF, 15.3, 15.95, (4.5, 4.6), 1.60, -.03, "hit"),           # 20...Rd4
    (19, 19, 22, 22, (4.6, 0), 1.10, .0, "cut top"),                     # g4+ Kg3
    (30, 30, 32, 32, (4.75, 0), 1.10, .0, "cut top"),                    # Be7+
    (BL - .8, BL, 37.3, 37.95, (5.55, 2.6), 1.60, .03, "hit"),           # 26...Kg7
    (41, 41, 44, 44, (4.75, 0), 1.10, .0, "cut top"),                    # Bg6+ Kxg4
    (48.1, B1, 99, 99.5, *D8),
]
PUSH = [(B0, 8, .99, 1.02), (8, 11, .985, 1.015), (11, BF, .985, 1.05), (BF, 19, .985, 1.01), (19, 22, .985, 1.02), (22, 26, .985, 1.02), (26, 30, .985, 1.02),
        (30, 32, .985, 1.015), (32, BL, .985, 1.05), (BL, 38, .985, 1.0), (38, 41, .985, 1.015), (41, 44, .985, 1.015), (44, END, .985, 1.03), (END, 99, .985, 1.02)]
PUNCH = dict(move=.017, take=.036, key=.09)              # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., key=26.)                # the same in px


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {KB, BF, BL, JUMP[1], 22, 26, MATE, END} | {h[0] for h in HUSHES})


def game():
    """the plies on the board, in order; land = beat, t = second of the landing, on a whole frame (picture and sound)"""
    import chess
    import chess.pgn
    b, out = (g := chess.pgn.read_game(open(PGN))).board(), []
    for i, m in enumerate(g.mainline_moves(), 1):
        assert m in b.legal_moves
        p, cap, san = b.piece_at(m.from_square), m.to_square if b.is_capture(m) else None, b.san(m)
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        b.push(m)
        if i in LAND:
            out.append(dict(ply=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=None, before=before, var=False,
                            after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), king=b.king(b.turn), land=LAND[i], t=FRAME[i] / FPS))
    return out, b


if __name__ == "__main__":
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']} {m['t']:.2f} ({1000 * (m['t'] - t_of(m['land'])):+.0f} ms)" for m in game()[0]))
