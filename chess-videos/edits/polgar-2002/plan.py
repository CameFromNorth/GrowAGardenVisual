"""The film as data: measured beats of the song, game, story lines, camera.  One step = one beat; beat 0 = first downbeat of the film, KB = 39.Rcc7."""
from pathlib import Path

import numpy as np

SLUG = NAME = "polgar-2002"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/polgar-kasparov-2002.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 52.0, 612.0                         # board: square size, left and top edge on screen

# ======== the song: Let Down (sped up), its end; about 123.5 bpm, played by hand, so the beats are a measured table and not a formula =========
# Seconds of the song, film beats -2, -1, 0, 1, ...  Bass drum and snare onsets joined by a beat tracker; see beats.py.  The bass drum lies on every
# even beat of the film.  Its strongest blow is beat 58 (226.865 s, +16 dB in the bass out of a gap; the next best have +12).  Beat 70 (232.757 s) is the
# last blow of the band: from there nobody strikes again, the last chord rings and dies down by 11 dB in 5 s.  The film ends in it, just before the
# keyboard that plays the record out alone comes in (237.85 s).
SONG = ROOT / "music_in/let-down-sped-up.mp3"
BEATS = np.array([
197.968, 198.444, 198.928, 199.416, 199.892, 200.356, 200.844, 201.314, 201.793, 202.266, 202.754, 203.247, 203.712, 204.191, 204.667, 205.163,
205.639, 206.112, 206.608, 207.090, 207.578, 208.036, 208.518, 208.994, 209.491, 209.972, 210.448, 210.936, 211.409, 211.882, 212.364, 212.840,
213.345, 213.812, 214.303, 214.785, 215.272, 215.763, 216.245, 216.718, 217.208, 217.684, 218.163, 218.639, 219.130, 219.615, 220.099, 220.584,
221.060, 221.548, 222.038, 222.529, 223.010, 223.486, 223.971, 224.456, 224.923, 225.402, 225.896, 226.383, 226.865, 227.361, 227.855, 228.339,
228.833, 229.300, 229.808, 230.299, 230.778, 231.280, 231.764, 232.246, 232.757, 233.253, 233.741, 234.229, 234.728, 235.221, 235.709, 236.202,
236.690, 237.183, 237.674, 238.182, 238.687, 239.180])
FIRST = -2
B0, B1, KB = 0, 80.3, 46
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
SONG_IN = float(BEATS[B0 - FIRST]) - LEAD
T = BEAT = float(np.diff(BEATS).mean())      # mean length of a beat
_i = np.arange(len(BEATS)) + FIRST
t_of = lambda b: float(np.interp(b, _i, BEATS)) - SONG_IN                # seconds of the film
b_of = lambda t: float(np.interp(t + SONG_IN, BEATS, _i))
f_of = lambda b: t_of(b) * FPS
NF = round(t_of(B1) * FPS)
DUR = NF / FPS

# ======== the game: ply -> beat of its landing (ply 59 = 30.Re6).  Every landing on a beat, and that beat is a bass drum =====================
LAND = {59: 2, 60: 4,                                                           # 30.Re6 Rah8
        61: 12, 62: 14, 63: 16, 64: 18, 65: 20, 66: 22, 67: 24, 68: 26,         # 31.Rexd6+ Kc8 32.R2d5 Rh3+ 33.Kg2 Rh2+ 34.Kf3 R2h3+
        69: 28, 70: 30, 71: 32, 72: 34, 73: 36,                                 # 35.Ke4 b6 36.Rc6+ Kb8 37.Rd7
        74: 38, 75: 40, 76: 42, 77: KB,                                         # 37...Rh2 38.Ke3 Rf8 39.Rcc7
        78: 48, 79: 50, 80: 52, 81: 54, 82: 56, 83: 58,                         # 39...Rxf5 40.Rb7+ Kc8 41.Rdc7+ Kd8 42.Rxg7
        84: 68}                                                                 # 42...Kc8
# a line that was not played, shown on the board after 42.Rxg7 and marked as such; (san, beat); the board goes back to the game on VAR[1]
LINE = [("a5", 62), ("Rb8#", 64)]
LINE_AT = 83
VAR = (61, 67)
KEY = sorted(LAND).index(77)
KEY2 = sorted(LAND).index(73)
KEY3 = sorted(LAND).index(83)
KEYS = (KEY, KEY2, KEY3)
BF, BG = LAND[73], LAND[83]

# ======== the scenes =======================================================================================================================
C1, C2 = 6, 10                                          # white queen and black king (3D insert)
SC = 8                                                  # the zero
C3 = 73                                                 # the queen stands, the king lies (3D insert) to the end
HUSH = (42, KB - .02)                                   # the light goes out over everything but the rook and the 7th rank
HUSH2 = 44
RESIGN = 70

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("no woman had ever", 58, 216, 118, "k"), ("beaten the world", 58, 350, 134, "k"), ("number one.", 54, 522, 179, "r")]
KINGS = [("her wins against him:", 60, 304, 104, "k")]
SCORE = ("0", 395, 716, 480, "r")
NAMES = [("judit polgar", "26 years old"), ("garry kasparov", "world number one")]
WHERE = ("moscow, 2002", 64, 176, 46, "k")
CAPS = [                                                # first beat, last beat, lines
    (10, 16, [("the queens were off", 58, 346, 112, "k"), ("by move 8.", 56, 522, 194, "r")]),
    (17, 25, [("he gave check", 58, 346, 144, "k"), ("after check.", 56, 520, 172, "r")]),
    (25, 31, [("her king just", 58, 346, 156, "k"), ("walked forward.", 58, 512, 132, "r")]),
    (31, BF, [("then it was", 58, 346, 176, "k"), ("her turn.", 54, 530, 226, "r")]),
    (39, 42, [("his king had", 58, 346, 164, "k"), ("one square left.", 58, 514, 131, "r")]),
    (49, 54, [("two rooks.", 58, 346, 196, "k"), ("one rank.", 54, 530, 214, "r")]),
    (54, BG, [("his king could not", 58, 340, 118, "k"), ("leave the back rank.", 58, 500, 105, "r")]),
    (61, 67, [("if he saves his pawn,", 58, 340, 104, "k"), ("it is mate.", 54, 528, 208, "r")]),
    (67, 70, [("his king", 58, 346, 200, "k"), ("stepped aside.", 58, 518, 138, "r")])]
HELD = (BF, BG, 67, 70)                                         # captions that end in a blow and are not thrown out
TAG = [("not played", 58, 1690, 86, "r"), ("42...a5  43.Rb8#", 62, 1770, 58, "k")]
LEFT = [("one rook stood on the 7th.", 60, 352, 80, "k"), ("the other one followed.", 60, 484, 88, "r")]
BLOW = [(BF, "37.Rd7!", 44, 440, 282, "r"), (KB, "39.Rcc7!", 44, 440, 250, "r"), (BG, "42.Rxg7!", 44, 440, 244, "r")]
BLOW_OUT = 3.0
RESIGNED = [("kasparov", 52, 298, 224, "k"), ("resigned.", 50, 512, 236, "r")]
END1 = [("the first woman", 60, 218, 136, "k"), ("to beat the world", 60, 356, 125, "k"), ("number one:", 60, 502, 164, "k")]
END2 = [("judit polgar.", 56, 690, 172, "r")]
SMALL = ("in a competitive game", 62, 796, 56, "k")
SIGN = ("CamefromXegave", 64, 1800, 44, "k")
E1, E2 = 73, 76

# ======== red squares: (square, from beat, to beat, strength) ===============================================================================
RANK = [f + "7" for f in "abcdefgh"]
RED = [("d6", 12, 15.8, 1), ("e4", 28, 30.8, 1), ("b8", 34, BF, 1), ("a8", 39, 41.9, 1)] + [(q, BF, 42, .45) for q in RANK] +       [(q, 42, KB, .8) for q in RANK] + [(q, KB, 61, .62) for q in RANK] + [("d8", 64, 66.9, 1), ("c8", RESIGN, C3, 1)]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
EVENTS = [
    (3.4, 4, 4.4, 5.9, (4.6, 0), 1.18, -.012, "hit top"),                # 30...Rah8
    (11.3, 12, 13, 15, (3.6, 0), 1.24, .012, "hit top"),                 # 31.Rexd6+
    (17, 17, 25, 25, (4.6, 0), 1.16, .0, "cut top"),                     # the checks on the h-file
    (31, 31, 35.1, 35.1, (3.5, 0), 1.24, .0, "cut top"),                 # 36.Rc6+
    (BF - .8, BF, 36.9, 38.6, (2.9, 1.5), 1.7, .03, "hit"),                # 37.Rd7
    (42, 42, 44.9, 44.9, (3.68, 0), 1.20, .0, "cut top"),                # the light goes out
    (KB - 1, KB, 47.3, 48.6, (2.9, 1.5), 1.85, -.03, "hit"),             # 39.Rcc7
    (54, 54, 57, 57, (3.9, 0), 1.24, .0, "cut top"),                     # 41.Rdc7+ Kd8
    (BG - .8, BG, 59.6, 60.9, (4.9, 1.5), 1.6, .03, "hit"),               # 42.Rxg7
]
PUSH = [(0, 6, .985, 1.015), (10, 17, .985, 1.01), (17, 25, 1.0, 1.02), (25, 31, .985, 1.015), (31, 42, .985, 1.02), (42, KB, .985, 1.05),
        (KB, 54, .985, 1.015), (54, 61, .985, 1.015), (61, 67, .975, .99), (67, C3, .985, 1.03)]
PUNCH = dict(move=.017, take=.036, key=.09)              # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., key=26.)                # the same in px


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {C1, C2, C3, KB, BF, BG, *VAR})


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
