"""The second cut (b) as data: measured beats of the song, game, story lines, camera.  One step = one beat; beat 0 = first downbeat of the film, KB = 21...Qxf2+."""
from pathlib import Path

import numpy as np

SLUG = NAME = "king-hunt-2007-b"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/krasenkow-nakamura-2007.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 117.0, 72.0, 600.0                         # board: square size, left and top edge on screen

# ======== the song: Let Down (sped up), its end; about 123.5 bpm, played by hand, so the beats are a measured table and not a formula =========
# Seconds of the song, beats 0, 1, 2, ... as in plan.py; this cut starts 0.13 s before beat 34, with the queen in the air.  The bass drum lies on every even beat.
# 21...Qxf2+ is beat 34 (+10 dB in the bass), 28...Bc8 beat 68 (226.865 s, +16 dB out of a gap, the strongest blow of the stretch), "white resigned."
# beat 80 (232.757 s), the last blow of the band; its last chord rings and dies down, the film ends in it.
SONG = ROOT / "music_in/let-down-sped-up.mp3"
BEATS = np.array([
194.119, 194.610, 195.086, 195.576, 196.052, 196.519, 197.010, 197.489, 197.968, 198.444, 198.928, 199.416, 199.892, 200.356, 200.844, 201.314,
201.793, 202.266, 202.754, 203.247, 203.712, 204.191, 204.667, 205.163, 205.639, 206.112, 206.608, 207.090, 207.578, 208.036, 208.518, 208.994,
209.491, 209.972, 210.448, 210.936, 211.409, 211.882, 212.364, 212.840, 213.345, 213.812, 214.303, 214.785, 215.272, 215.763, 216.245, 216.718,
217.208, 217.684, 218.163, 218.639, 219.130, 219.615, 220.099, 220.584, 221.060, 221.548, 222.038, 222.529, 223.010, 223.486, 223.971, 224.456,
224.923, 225.402, 225.896, 226.383, 226.865, 227.361, 227.855, 228.339, 228.833, 229.300, 229.808, 230.299, 230.778, 231.280, 231.764, 232.246,
232.757, 233.253, 233.741, 234.229, 234.728, 235.221, 235.709, 236.202, 236.690, 237.183, 237.674, 238.182, 238.687, 239.180, 239.671, 240.161])
FIRST = 0
B0, B1, KB = 33.8, 87.1, 34
LEAD = .030
SONG_IN = float(np.interp(B0 - FIRST, np.arange(len(BEATS)), BEATS)) - LEAD
T = BEAT = float(np.diff(BEATS).mean())      # mean length of a beat
_i = np.arange(len(BEATS)) + FIRST
t_of = lambda b: float(np.interp(b, _i, BEATS)) - SONG_IN                # seconds of the film
b_of = lambda t: float(np.interp(t + SONG_IN, BEATS, _i))
f_of = lambda b: t_of(b) * FPS
NF = round(t_of(B1) * FPS)
DUR = NF / FPS

# ======== the game: ply -> beat of its landing (ply 42 = 21...Qxf2+).  Every landing on a beat, and that beat is a bass drum ===============
LAND = {42: KB, 43: 36, 44: 38, 45: 40, 46: 42, 47: 44, 48: 46, 49: 48,         # 21...Qxf2+ 22.Kxf2 Bc5+ 23.Kf3 Rxf6+ 24.Kg4 Ne5+ 25.Kg5
        50: 52, 51: 54, 52: 56, 53: 58, 54: 60, 55: 64, 56: 68}                 # 25...Rg6+ 26.Kh5 f6 27.Rxe5 Rxe5+ 28.Kh4 Bc8
# a line that was not played, shown on the board after the last move and marked as such; (san, beat); the board goes back to the game on VAR[1]
LINE = [("h3", 72), ("Rh6+", 74), ("Qh5", 76), ("Rexh5#", 78)]
LINE_AT = 56
VAR = (71, 80)
LOSER = "K"
_n = sorted(LAND)
KEY, KEY2, KEY3 = _n.index(42), _n.index(56), len(_n) + 3                       # the sacrifice, the quiet move, the mate of the line
KEYS = (KEY, KEY2, KEY3)
BF, MATE = LAND[56], LINE[-1][1]

# ======== the scenes: one board from the first to the last frame ===========================================================================
C1, C2, C3 = -1, -1, 999                                   # no 3D insert in this cut
SC = 36                                                 # "why?"
# the light goes out but for two pieces: (from, to, beat of the second line, piece that will move, index of its ply, the king, lines)
HUSHES = [(65, BF - .02, 66, "a6", KEY2, "h4", [("no check this time.", 60, 352, 108, "k"), ("just one quiet move.", 60, 494, 98, "r")])]
hush = lambda b: next((h for h in HUSHES if h[0] <= b < h[1] + .02), None)
END = 80                                                # the last blow of the band: back to the game, "white resigned."
RESIGN = 81                                             # his king hits the board
E1 = E2 = END

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("he gave his queen", 58, 206, 121, "k"), ("for one pawn.", 58, 352, 147, "k")]
WHY = [("why?", 50, 556, 250, "r")]
HOOK_OUT = 38
NAME_TAG = ("hikaru nakamura, 19 – barcelona 2007", 70, 1590, 46, "k")
TAG_OUT = 42
CAPS = [                                                # first beat, last beat, lines
    (38, 42, [("watch", 58, 326, 226, "k"), ("the king.", 54, 522, 214, "r")]),
    (42, 46, [("one legal move:", 58, 336, 134, "k"), ("forward.", 54, 518, 234, "r")]),
    (46, 52, [("the king", 58, 336, 216, "k"), ("kept walking.", 58, 508, 152, "r")]),
    (52, 56, [("five checks", 58, 336, 178, "k"), ("in a row.", 54, 516, 224, "r")]),
    (56, 60, [("a pawn", 58, 336, 232, "k"), ("shut the door.", 58, 508, 144, "r")]),
    (60, 65, [("one square", 58, 336, 178, "k"), ("left.", 54, 520, 260, "r")]),
    (71, END, [("whatever white plays,", 58, 330, 98, "k"), ("it is mate.", 54, 516, 208, "r")])]
HELD = (END,)                                           # captions that are not thrown out
TAG = [("not played", 118, 1500, 66, "r"), ("29.h3 Rh6+  30.Qh5 Rexh5#", 120, 1552, 48, "k"), ("the best defence lasts 6 moves", 120, 1598, 42, "k")]
BLOW = [(BF, "28...Bc8!", 44, 430, 238, "r")]
BLOW_OUT = 3.0
RESIGNED = [("white", 52, 290, 256, "k"), ("resigned.", 50, 500, 236, "r")]
SIGN = ("CamefromXegave", 70, 1590, 44, "k")
SIGN_IN = 83

# ======== red squares: (square, from beat, to beat, strength): the walk of the king, step by step =============================================
STEPS = [("g1", 36), ("f2", 36), ("f3", 40), ("g4", 44), ("g5", 48), ("h5", 54), ("h4", 64)]
RED = [("f2", KB, 36, 1)] + [(q, b, 70.9, .72) for q, b in STEPS] + [("h4", MATE, 79.9, 1)] + [(q, END, 99, .72) for q, _ in STEPS]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
F2 = ((5.2, 6.0), 1.75, .03, "hit")                     # the picture of the first frame, and of the last: they meet when the film loops
EVENTS = [
    (B0 - 2, B0 - 1, 36.5, 37.8, *F2),                                   # 21...Qxf2+ 22.Kxf2
    (46, 46, 52, 52, (4.75, 0), 1.15, .0, "cut top"),                    # Ne5+ Kg5
    (56, 56, 60, 60, (4.75, 0), 1.15, .0, "cut top"),                    # f6 Rxe5
    (BF - 1, BF, 69.4, 70.6, (3.0, 1.6), 1.65, -.03, "hit"),             # 28...Bc8
    (71, 71, END, END, (4.0, 0), .80, .0, "cut top"),                    # the line that was not played: smaller, room for its label
    (85.6, B1, 99, 99.5, *F2),
]
PUSH = [(B0, 46, .99, 1.01), (46, 52, .985, 1.015), (52, 56, .985, 1.02), (56, 65, .985, 1.015), (65, BF, .985, 1.05), (BF, 71, .985, 1.0), (END, 99, .985, 1.02)]
PUNCH = dict(move=.017, take=.036, key=.09)              # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., key=26.)                # the same in px


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {C1, C2, C3, KB, BF, 65, *VAR})


def game():
    """the plies on the board, in order; the line that was not played stands in between with var=True"""
    import chess
    import chess.pgn                                    # not in the environment that renders the 3D pictures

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
