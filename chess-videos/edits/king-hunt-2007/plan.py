"""The film as data: measured beats of the song, game, story lines, camera.  One step = one beat; beat 0 = first downbeat of the film, KB = 21...Qxf2+."""
from pathlib import Path

import numpy as np

SLUG = NAME = "king-hunt-2007"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/krasenkow-nakamura-2007.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 52.0, 612.0                         # board: square size, left and top edge on screen

# ======== the song: Let Down (sped up), its end; about 123.5 bpm, played by hand, so the beats are a measured table and not a formula =========
# Seconds of the song, film beats 0, 1, 2, ...  Bass drum and snare onsets joined by a beat tracker; see beats.py.  The bass drum lies on every even
# beat of the film.  Its strongest blow is beat 68 (226.865 s, +16 dB in the bass out of a gap); the strongest one of the first 27 s is beat 22 (+12 dB).
# Beat 80 (232.757 s) is the last blow of the band: from there nobody strikes again, the last chord rings and dies down by 11 dB in 5 s.  The film ends
# in it, just before the keyboard that plays the record out alone comes in (237.85 s).
SONG = ROOT / "music_in/let-down-sped-up.mp3"
BEATS = np.array([
194.119, 194.610, 195.086, 195.576, 196.052, 196.519, 197.010, 197.489, 197.968, 198.444, 198.928, 199.416, 199.892, 200.356, 200.844, 201.314,
201.793, 202.266, 202.754, 203.247, 203.712, 204.191, 204.667, 205.163, 205.639, 206.112, 206.608, 207.090, 207.578, 208.036, 208.518, 208.994,
209.491, 209.972, 210.448, 210.936, 211.409, 211.882, 212.364, 212.840, 213.345, 213.812, 214.303, 214.785, 215.272, 215.763, 216.245, 216.718,
217.208, 217.684, 218.163, 218.639, 219.130, 219.615, 220.099, 220.584, 221.060, 221.548, 222.038, 222.529, 223.010, 223.486, 223.971, 224.456,
224.923, 225.402, 225.896, 226.383, 226.865, 227.361, 227.855, 228.339, 228.833, 229.300, 229.808, 230.299, 230.778, 231.280, 231.764, 232.246,
232.757, 233.253, 233.741, 234.229, 234.728, 235.221, 235.709, 236.202, 236.690, 237.183, 237.674, 238.182, 238.687, 239.180, 239.671, 240.161])
FIRST = 0
B0, B1, KB = 0, 90.3, 22
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
SONG_IN = float(BEATS[B0 - FIRST]) - LEAD
T = BEAT = float(np.diff(BEATS).mean())      # mean length of a beat
_i = np.arange(len(BEATS)) + FIRST
t_of = lambda b: float(np.interp(b, _i, BEATS)) - SONG_IN                # seconds of the film
b_of = lambda t: float(np.interp(t + SONG_IN, BEATS, _i))
f_of = lambda b: t_of(b) * FPS
NF = round(t_of(B1) * FPS)
DUR = NF / FPS

# ======== the game: ply -> beat of its landing (ply 36 = 18...Qb6).  Every landing on a beat, and that beat is a bass drum =================
LAND = {36: 2, 37: 4,                                                           # 18...Qb6 19.Rb1
        38: 12, 39: 14, 40: 16, 41: 18, 42: KB,                                 # 19...dxc4 20.Nc6 Rxc6 21.Bxf6 Qxf2+
        43: 26, 44: 28, 45: 30, 46: 32, 47: 34, 48: 36, 49: 38, 50: 40,         # 22.Kxf2 Bc5+ 23.Kf3 Rxf6+ 24.Kg4 Ne5+ 25.Kg5 Rg6+
        51: 42, 52: 44, 53: 46, 54: 48, 55: 50, 56: 56}                         # 26.Kh5 f6 27.Rxe5 Rxe5+ 28.Kh4 Bc8
# a line that was not played, shown on the board after the last move and marked as such; (san, beat); the board goes back to the game on VAR[1]
LINE = [("h3", 60), ("Rh6+", 64), ("Qh5", 66), ("Rexh5#", 68)]
LINE_AT = 56
VAR = (59, 73)
LOSER = "K"
_n = sorted(LAND)
KEY, KEY2, KEY3 = _n.index(42), _n.index(56), len(_n) + 3                       # the sacrifice, the quiet move, the mate of the line
KEYS = (KEY, KEY2, KEY3)
BF, MATE = LAND[56], LINE[-1][1]

# ======== the scenes =======================================================================================================================
C1, C2 = 6, 10                                          # black queen and white king (3D insert)
SC = 8
C3 = 83                                                 # a black rook stands, the white king lies (3D insert) to the end
# the light goes out but for two pieces: (from, to, beat of the second line, piece that will move, index of its ply, the king, lines)
HUSHES = [(19, KB - .02, 20, "b6", KEY, "g1", [("his queen was attacked.", 60, 352, 92, "k"), ("he did not save it.", 60, 494, 112, "r")]),
          (51, BF - .02, 53, "a6", KEY2, "h4", [("no check this time.", 60, 352, 108, "k"), ("just one quiet move.", 60, 494, 98, "r")])]
hush = lambda b: next((h for h in HUSHES if h[0] <= b < h[1] + .02), None)
RESIGN = 80

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("hikaru gave away", 58, 206, 124, "k"), ("his queen.", 52, 400, 214, "r"), ("then he hunted the king.", 58, 530, 88, "k")]
KINGS = [("the queen goes first.", 60, 304, 107, "k")]
SCORE = ("the king follows.", 58, 460, 126, "r")
NAMES = [("hikaru nakamura", "19 years old"), ("michal krasenkow", "grandmaster")]
WHERE = ("barcelona, 2007", 64, 176, 46, "k")
CAPS = [                                                # first beat, last beat, lines
    (10, 18, [("first a pawn,", 58, 346, 156, "k"), ("then two knights.", 58, 512, 122, "r")]),
    (25, 29, [("a queen", 58, 346, 214, "k"), ("for one pawn.", 56, 520, 152, "r")]),
    (29, 32, [("the king", 58, 346, 216, "k"), ("came out.", 54, 526, 198, "r")]),
    (32, 36, [("one legal move:", 58, 346, 134, "k"), ("forward.", 54, 530, 234, "r")]),
    (36, 40, [("the king", 58, 346, 216, "k"), ("kept walking.", 58, 520, 152, "r")]),
    (40, 44, [("five checks", 58, 346, 178, "k"), ("in a row.", 54, 528, 224, "r")]),
    (44, 51, [("a pawn", 58, 346, 232, "k"), ("shut the door.", 58, 520, 144, "r")]),
    (59, 73, [("whatever white plays,", 58, 340, 98, "k"), ("it is mate.", 54, 528, 208, "r")]),
    (73, 80, [("the king had walked", 58, 340, 108, "k"), ("six steps.", 54, 526, 212, "r")])]
HELD = (73, 80)                                         # captions that are not thrown out
TAG = [("not played", 58, 1680, 80, "r"), ("29.h3 Rh6+  30.Qh5 Rexh5#", 62, 1748, 52, "k"), ("the best defence lasts 6 moves", 62, 1808, 46, "k")]
BLOW = [(KB, "21...Qxf2+!!", 44, 430, 196, "r"), (BF, "28...Bc8!", 44, 440, 238, "r")]
BLOW_OUT = 3.0
RESIGNED = [("white", 52, 298, 256, "k"), ("resigned.", 50, 512, 236, "r")]
END1 = [("one queen given.", 60, 236, 126, "k"), ("six steps walked.", 60, 380, 123, "k")]
END2 = [("no way home.", 56, 566, 158, "r")]
SMALL = ("krasenkow – nakamura, barcelona 2007", 62, 652, 50, "k")
SIGN = ("CamefromXegave", 64, 1800, 44, "k")
E1, E2 = 83, 86

# ======== red squares: (square, from beat, to beat, strength): the walk of the king, step by step =============================================
STEPS = [("g1", 26), ("f2", 26), ("f3", 30), ("g4", 34), ("g5", 38), ("h5", 42), ("h4", 50)]
RED = [("f2", KB, 26, 1)] + [(q, b, 58.9, .72) for q, b in STEPS] + [("h4", MATE, 72.9, 1)] + [(q, 73 + n, C3, .85) for n, (q, _) in enumerate(STEPS)]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
EVENTS = [
    (3.4, 4, 4.4, 5.9, (3.4, 0), 1.18, -.012, "hit top"),                # 19.Rb1
    (17.3, 18, 18.4, 19, (3.9, 0), 1.10, .012, "hit top"),             # 21.Bxf6
    (KB - 1, KB, 23.6, 24.9, (5.2, 6.0), 1.75, .03, "hit"),              # 21...Qxf2+
    (32, 32, 40, 40, (4.75, 0), 1.17, .0, "cut top"),                    # Rxf6+ Kg4 Ne5+ Kg5
    (44, 44, 51, 51, (4.75, 0), 1.17, .0, "cut top"),                    # f6 Rxe5 Rxe5+ Kh4
    (BF - 1, BF, 57.4, 58.6, (3.0, 1.6), 1.65, -.03, "hit"),             # 28...Bc8
]
PUSH = [(0, 6, .985, 1.015), (10, 19, .985, 1.01), (19, KB, .985, 1.05), (KB, 32, .985, 1.015), (32, 40, .985, 1.015), (40, 44, .985, 1.03), (44, 51, .985, 1.015),
        (51, BF, .985, 1.05), (BF, 59, .985, 1.0), (59, 73, .965, .985), (73, C3, .985, 1.03)]
PUNCH = dict(move=.017, take=.036, key=.09)              # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., key=26.)                # the same in px


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {C1, C2, C3, KB, BF, 19, 51, *VAR})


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
