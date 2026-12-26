"""The film as data: measured beats of the song, game, story lines, camera.  One step = one beat; beat 0 = first downbeat of the film, KB = 26.Kd2."""
from pathlib import Path

import numpy as np

SLUG = NAME = "double-blunder-2014"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/carlsen-anand-2014-g6.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 52.0, 612.0                         # board: square size, left and top edge on screen

# ======== the song: All the Stars, its real end; 96.6 bpm =====================================================================================
# Seconds of the song, film beats -2, -1, 0, 1, ...; onsets joined by a beat tracker, see beats.py.  A bass drum lies on every beat, the bars start on
# every fourth beat of the film.  The bass drops out at 198.47 s (beat 19) and comes back on beat 20 (199.061 s): the strongest hit of the stretch.
# The last 16-beat phrase starts on beat 52, the band stops together on the bar line of beat 68 (228.82 s) and only the echo of the recording rings on.
SONG = ROOT / "music_in/all-the-stars.mp3"
BEATS = np.array([
185.428, 186.055, 186.662, 187.286, 187.907, 188.531, 189.143, 189.761, 190.388, 191.004, 191.622, 192.240, 192.864, 193.477,
194.104, 194.722, 195.340, 195.964, 196.579, 197.198, 197.819, 198.440, 199.061, 199.662, 200.298, 200.901, 201.534, 202.141,
202.779, 203.380, 204.016, 204.622, 205.258, 205.862, 206.494, 207.101, 207.740, 208.340, 208.976, 209.580, 210.218, 210.822,
211.455, 212.058, 212.697, 213.301, 213.936, 214.540, 215.173, 215.794, 216.409, 217.003, 217.654, 218.258, 218.891, 219.518,
220.130, 220.748, 221.370, 221.976, 222.609, 223.230, 223.848, 224.455, 225.088, 225.709, 226.330, 226.934, 227.569, 228.188,
228.800, 229.421, 230.042, 230.663, 231.285])
FIRST = -2
B0, B1, KB = 0, 69.6, 20
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
SONG_IN = float(BEATS[B0 - FIRST]) - LEAD
T = BEAT = float(np.diff(BEATS).mean())      # mean length of a beat
_i = np.arange(len(BEATS)) + FIRST
t_of = lambda b: float(np.interp(b, _i, BEATS)) - SONG_IN                # seconds of the film
b_of = lambda t: float(np.interp(t + SONG_IN, BEATS, _i))
f_of = lambda b: t_of(b) * FPS
NF = round(t_of(B1) * FPS)
DUR = NF / FPS

# ======== the game: ply -> beat of its landing (ply 47 = 24.Bd1).  Every landing on a beat ==================================================
LAND = {47: 2, 48: 4,                                                           # 24.Bd1 Rd8
        49: 12, 50: 14, 51: KB,                                                 # 25.Bc2 Rdg8 26.Kd2
        52: 40, 53: 42,                                                         # 26...a4 27.Ke2
        63: 46, 64: 47, 65: 48, 66: 49, 67: 50, 68: 51, 69: 52,                 # 32.Be4+ Bc6 33.Bxg6 fxg6 34.Rxg6 Ba4 35.Rxe6
        70: 53, 71: 54, 72: 55, 73: 56, 74: 57, 75: 58}                         # 35...Rd1 36.Bxa3 Ra1 37.Ke3 Bc2 38.Re7+
JUMP = 45                                               # from here the board stands before 32.Be4+; the words say "five moves later"
# a line that was not played, shown on the board after 26.Kd2 and marked as such; (san, beat); the board goes back to the game on VAR[1]
LINE = [("Nxe5", 24), ("Rxg8", 26), ("Nxc4+", 28), ("Kd3", 29), ("Nb2+", 30), ("Kd2", 31), ("Rxg8", 32)]
LINE_AT = 51
VAR = (23, 35)
KEY = 4                                                 # numbers in the list of all landings, the line included
KEY2 = KEY + len(LINE) + 1
KEY3 = KEY2 + 14
KEYS = (KEY, KEY2, KEY3)
BF, BG = LAND[52], LAND[75]

# ======== the scenes =======================================================================================================================
C1, C2 = 6, 10                                          # white king and black king (3D insert)
SC = 8                                                  # the score
C3 = 64                                                 # one king stands, one lies (3D insert) to the end
HUSH = (15, KB - .02)                                   # the light goes out over everything but the white king
HUSH2 = 17
RESIGN = 60

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("the world champion", 58, 186, 112, "k"), ("blundered.", 54, 372, 206, "r"), ("his rival had one move to see it.", 60, 500, 71, "k")]
KINGS = [("game 6 of 12. the score:", 60, 304, 92, "k")]
SCORE = ("2.5 – 2.5", 56, 580, 262, "r")
NAMES = [("carlsen", "world champion"), ("anand", "challenger")]
WHERE = ("sochi, 2014", 64, 176, 46, "k")
CAPS = [                                                # first beat, last beat, lines
    (10, 15, [("a quiet endgame,", 58, 340, 130, "k"), ("about equal.", 56, 520, 180, "r")]),
    (VAR[0], 28, [("black could take", 58, 330, 138, "k"), ("this pawn.", 56, 528, 212, "r")]),
    (28, 32, [("the point:", 58, 346, 160, "k"), ("a check comes first.", 58, 500, 111, "r")]),
    (32, 35, [("then the rook back.", 58, 336, 116, "k"), ("two pawns up.", 57, 500, 152, "r")]),
    (35, BF, [("carlsen had seen it.", 58, 336, 116, "k")]),
    (37, BF, [("anand had not.", 57, 500, 150, "r")]),
    (42, 45, [("one step of the king,", 58, 336, 110, "k"), ("the chance was gone.", 58, 480, 101, "r")]),
    (45, 48, [("five moves later,", 58, 336, 138, "k"), ("carlsen struck.", 57, 508, 150, "r")]),
    (48, 52, [("the knight he never used", 58, 336, 91, "k"), ("was taken.", 56, 520, 208, "r")]),
    (52, 56, [("then his pawns fell.", 58, 336, 117, "k"), ("even the one he pushed.", 58, 474, 91, "r")]),
    (56, RESIGN, [("twelve moves after", 58, 336, 118, "k"), ("his one chance:", 57, 500, 142, "r")])]
HELD = (BF, RESIGN)                                     # captions that end in a blow and are not thrown out
TAG = [("not played", 58, 1690, 86, "r"), ("26...Nxe5!  27.Rxg8 Nxc4+", 62, 1770, 58, "k")]
EVAL = [(21, VAR[0], "engine: +0.2  →  –2.2"), (42, 45, "engine: –2.2  →  +0.4")]
EVAL_AT = (62, 1700, 70, "k")
LEFT = [("carlsen took a minute,", 60, 346, 100, "k"), ("then moved his king.", 60, 484, 108, "r")]
BLOW = [(KB, "26.Kd2??", 48, 420, 230, "r"), (BF, "26...a4?", 46, 420, 262, "r")]
BLOW_END = {KB: VAR[0], BF: 42}
RESIGNED = [("anand", 48, 270, 300, "k"), ("resigned.", 50, 500, 236, "r")]
END1 = [("carlsen kept his title.", 60, 256, 110, "k")]
SMALL = ("he won the match 6.5 – 4.5.", 64, 334, 54, "k")
END2 = [("anand saw it, too.", 58, 560, 128, "k"), ("one move too late.", 58, 704, 124, "r")]
SIGN = ("CamefromXegave", 64, 1800, 44, "k")
E1, E2 = C3, 66

# ======== red squares: (square, from beat, to beat, strength) ===============================================================================
RED = [("c1", 17, KB, .5), ("d2", KB, VAR[0], 1), ("e5", VAR[0], 27.8, 1), ("c4", 28, 31.8, 1), ("d3", 28, 28.8, .6), ("b2", 30, 31.8, 1), ("g8", 32, 34.9, 1),
       ("e5", 35, 42, 1), ("a4", BF, 42, .55), ("g6", 48, 49.9, 1), ("g6", 50, 51.9, 1), ("e6", 52, 53.9, 1), ("a3", 54, 55.9, 1), ("b7", 58, C3, 1)]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
EVENTS = [
    (3.4, 4, 4.4, 5.9, (3.5, 0), 1.18, -.012, "hit top"),                # 24...Rd8
    (13.3, 14, 14.95, 15, (5.4, 0), 1.18, .012, "hit top"),              # 25...Rdg8
    (15, 15, 18.9, 18.9, (3.0, 0), 1.13, .0, "cut top"),                 # the light goes out
    (KB - 1, KB, 21.2, 22.6, (3.6, 6.0), 1.75, -.03, "hit"),             # 26.Kd2
    (35, 35, 38.9, 38.9, (3.6, 0), 1.15, .0, "cut top"),                 # one of them had seen it
    (BF - .8, BF, 40.9, 41.9, (2.2, 3.7), 1.6, .03, "hit"),              # 26...a4
    (47.3, 48, 48.5, 49.6, (5.2, 0), 1.2, -.012, "hit top"),             # 33.Bxg6
    (51.3, 52, 52.5, 53.4, (4.4, 0), 1.2, .012, "hit top"),              # 35.Rxe6
    (53.4, 54, 54.5, 55.6, (2.2, 0), 1.17, -.012, "hit top"),            # 36.Bxa3
    (57.2, 58, 58.7, 59.8, (3.0, 0), 1.24, .012, "hit top"),             # 38.Re7+
]
PUSH = [(0, 6, .985, 1.015), (10, 15, .985, 1.01), (15, KB, .985, 1.05), (KB, VAR[0], .985, 1.015), (VAR[0], 35, .975, 1.01), (35, BF, .985, 1.04),
        (BF, 45, .985, 1.015), (45, 52, .985, 1.015), (52, RESIGN, .985, 1.02), (RESIGN, C3, .985, 1.03)]
PUNCH = dict(move=.017, take=.036, key=.09)              # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., key=26.)                # the same in px


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {C1, C2, C3, KB, BF, BG, JUMP, *VAR})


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
    return out, b


if __name__ == "__main__":
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']}{' (not played)' if m['var'] else ''} {t_of(m['land']):.2f}" for m in game()[0]))
