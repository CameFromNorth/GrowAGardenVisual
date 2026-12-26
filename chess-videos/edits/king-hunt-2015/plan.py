"""The film as data: measured beats of the song, game, story lines, camera.  One step = one beat; beat 0 = 22.Rxf7."""
from pathlib import Path

import numpy as np

SLUG = NAME = "king-hunt-2015"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/weiyi-bruzon-2015.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 117.0, 72.0, 600.0                         # board: square size, left and top edge on screen

# ======== the song: Space Song (sped up), from the drum break to the end of the second chorus; 81.1 beats a minute ==========================
# Seconds of the song, beats -2, -1, 0, ...: onsets found by beats.py; no beat is more than 19 ms off a straight grid of 0.7395 s.
# Bars have four beats; the singing comes in on beat 10 (166.49 s).  The last sung word begins at 186.0 s, the last deep bass stroke of the chorus is beat 37 (186.46 s);
# word and chord ring until about 190 s, then the instrumental part begins (beat 42).  The film ends just before that.
SONG = ROOT / "music_in/space-song-sped-up.mp3"
BEATS = np.array([
157.616, 158.360, 159.103, 159.827, 160.574, 161.313, 162.054, 162.798, 163.532, 164.271, 165.008, 165.751, 166.494, 167.230, 167.970, 168.715,
169.459, 170.196, 170.933, 171.661, 172.406, 173.132, 173.885, 174.624, 175.363, 176.095, 176.838, 177.593, 178.334, 179.074, 179.816, 180.561,
181.279, 182.013, 182.756, 183.514, 184.237, 184.967, 185.716, 186.461, 187.197, 187.937, 188.674, 189.420, 190.149, 190.894, 191.631, 192.371])
FIRST = -2
B0, B1, KB = -.18, 41.7, 0
SONG_IN = float(np.interp(B0 - FIRST, np.arange(len(BEATS)), BEATS))
T = BEAT = float(np.diff(BEATS).mean())      # mean length of a beat
_i = np.arange(len(BEATS)) + FIRST
t_of = lambda b: float(np.interp(b, _i, BEATS)) - SONG_IN                # seconds of the film
b_of = lambda t: float(np.interp(t + SONG_IN, BEATS, _i))
f_of = lambda b: t_of(b) * FPS
NF = round(t_of(B1) * FPS)
DUR = NF / FPS

# ======== the game: ply -> beat of its landing (ply 43 = 22.Rxf7) ==========================================================================
LAND = {43: 0, 44: 1, 45: 2, 46: 3, 47: 4, 48: 5, 49: 6, 50: 7,               # 22.Rxf7 Kxf7 23.Qh7+ Ke6 24.exd5+ Kxd5 25.Be4+ Kxe4
        51: 10, 52: 12, 53: 13, 54: 14, 55: 15, 56: 16,                       # 26.Qf7 Bf6 27.Bd2+ Kd4 28.Be3+ Ke4
        57: 18, 58: 20, 59: 21, 60: 22,                                       # 29.Qb3 Kf5 30.Rf1+ Kg4
        67: 25, 68: 26, 69: 27, 70: 28, 71: 30}                               # 34.Qe2+ Kh4 35.Bf2+ Kh3 36.Be1
# 31.Qd3 Bxg2+ 32.Kxg2 Qa8+ 33.Kg1 Bg5 are not shown: on this beat the board goes to the position after them, with a card that says so.  The black king stays on g4 in them.
JUMP = (67, 23)
# a line that was not played, shown on the board after the last move and marked as such; (san, beat); the board goes back to the game on VAR[1]
LINE = [("e4", 33), ("Qg2#", 35)]
LINE_AT = 71
VAR = (32, 37)
LOSER = "k"
_n = sorted(LAND)
KEY, KEY2, KEY3, KEY4 = _n.index(43), _n.index(51), _n.index(71), len(_n) + 1   # the rook, the quiet queen move, the last move, the mate of the line
KEYS = (KEY, KEY2, KEY3, KEY4)
BF, BL, MATE = LAND[51], LAND[71], LINE[-1][1]

# ======== the scenes: one board from the first to the last frame ===========================================================================
SC = 1                                                  # "why?"
# the light goes out but for two pieces: (from, to, beat of the second line, piece that will move, index of its ply, the king, lines)
HUSHES = [(8, BF - .02, 9, "h7", KEY2, "e4", [("no check this time.", 60, 352, 108, "k"), ("just one quiet move.", 60, 494, 98, "r")])]
hush = lambda b: next((h for h in HUSHES if h[0] <= b < h[1] + .02), None)
END = 37                                                # the last deep stroke: back to the game, "black resigned."
RESIGN = END + .6                                       # his king hits the board

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("he gave a rook", 58, 206, 134, "k"), ("to open one door.", 58, 344, 117, "k")]
WHY = [("why?", 50, 520, 214, "r")]
HOOK_OUT = 3
NAME_TAG = ("wei yi, 16 – danzhou 2015", 70, 1590, 46, "k")
TAG_OUT = 5
CAPS = [                                                # first beat, last beat, lines
    (3, 6, [("watch", 58, 326, 226, "k"), ("the king.", 54, 522, 214, "r")]),
    (6, 8, [("then he gave", 58, 336, 150, "k"), ("a bishop.", 54, 518, 214, "r")]),
    (12, 15, [("the checks", 58, 336, 178, "k"), ("are back.", 54, 518, 212, "r")]),
    (15, 18, [("one square", 58, 336, 178, "k"), ("left.", 54, 520, 260, "r")]),
    (18, 21, [("quiet again.", 58, 330, 152, "k"), ("it threatens mate.", 58, 490, 113, "r")]),
    (21, 23, [("still", 58, 326, 226, "k"), ("walking.", 54, 518, 226, "r")]),
    (23, 25, [("three moves", 58, 336, 158, "k"), ("later.", 54, 520, 260, "r")]),
    (25, 27, [("his king is", 58, 336, 178, "k"), ("on the wrong side.", 58, 492, 110, "r")]),
    (27, 30, [("eight checks.", 58, 330, 148, "k"), ("ten king moves.", 58, 490, 127, "r")]),
    (32, END, [("whatever black plays,", 58, 330, 98, "k"), ("it is mate.", 54, 516, 208, "r")])]
HELD = (END,)                                           # captions that are not thrown out
TAG = [("not played", 118, 1500, 66, "r"), ("36...e4 37.Qg2#", 120, 1552, 48, "k"), ("the best defence lasts 6 moves", 120, 1598, 42, "k")]
BLOW = [(BF, "26.Qf7!", 44, 430, 270, "r"), (BL, "36.Be1!", 44, 430, 262, "r")]
BLOW_OUT = 2.0
RESIGNED = [("black", 52, 290, 256, "k"), ("resigned.", 50, 500, 236, "r")]
SIGN = ("CamefromXegave", 70, 1590, 44, "k")
SIGN_IN = 39

# ======== red squares: (square, from beat, to beat, strength): the walk of the king, step by step =============================================
STEPS = [("g8", 1), ("f7", 1), ("e6", 3), ("d5", 5), ("e4", 7), ("d4", 14), ("e4", 16), ("f5", 20), ("g4", 22), ("h4", 26), ("h3", 28)]
RED = [("f7", KB, 1, 1)] + [(q, b, 99, .72) for q, b in STEPS] + [("h3", MATE, END - .1, 1)]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
F7 = ((5.2, 2.05), 1.75, .03, "hit")                    # the picture of the first frame, and of the last: they meet when the film loops
OPEN = (1.35, 2.0)                                      # the first close-up ends
EVENTS = [
    (B0 - 2, B0 - 1, *OPEN, *F7),                                        # 22.Rxf7 Kxf7
    (5, 5, 8, 8, (4.0, 0), 1.10, .0, "cut top"),                         # Kxd5 Be4+ Kxe4
    (BF - .8, BF, 11.4, 12.0, (4.7, 2.6), 1.60, -.03, "hit"),            # 26.Qf7
    (18, 18, 21, 21, (3.7, 0), 1.10, .0, "cut top"),                     # Qb3 Kf5
    (25, 25, 28, 28, (4.75, 0), 1.10, .0, "cut top"),                    # Qe2+ Kh4 Bf2+
    (BL - .8, BL, 31.4, 31.95, (5.2, 5.6), 1.60, .03, "hit"),            # 36.Be1
    (32, 32, END, END, (4.0, 0), .80, .0, "cut top"),                    # the line that was not played: smaller, room for its label
    (40.7, B1, 99, 99.5, *F7),
]
PUSH = [(B0, 5, .99, 1.01), (5, 8, .985, 1.015), (8, BF, .985, 1.05), (BF, 15, .985, 1.01), (15, 18, .985, 1.02), (18, 21, .985, 1.02), (21, 23, .99, 1.02),
        (23, 25, .985, 1.015), (25, 28, .985, 1.015), (28, 32, .985, 1.0), (END, 99, .985, 1.02)]
PUNCH = dict(move=.017, take=.036, key=.09)              # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., key=26.)                # the same in px


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {KB, BF, BL, HUSHES[0][0], JUMP[1], *VAR})


def game():
    """the plies on the board, in order; the line that was not played stands in between with var=True"""
    import chess
    import chess.pgn

    def ply(b, m, i, land, var=False):
        assert m in b.legal_moves
        p, cap = b.piece_at(m.from_square), m.to_square if b.is_capture(m) else None
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san = b.san(m)
        b.push(m)
        return dict(ply=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=None, before=before, var=var,
                    after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), king=b.king(b.turn), land=land)
    b, out = (g := chess.pgn.read_game(open(PGN))).board(), []
    for i, m in enumerate(g.mainline_moves(), 1):
        q = ply(b, m, i, LAND.get(i))
        if i in LAND:
            out.append(q)
        if i == LINE_AT:
            v = b.copy()
            for n, (san, land) in enumerate(LINE, 1):
                out.append(ply(v, v.parse_san(san), i + n, land, True))
                assert out[-1]["san"] == san
            assert v.is_checkmate()
    return out, b


if __name__ == "__main__":
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']}{' (not played)' if m['var'] else ''} {t_of(m['land']):.2f}" for m in game()[0]))
