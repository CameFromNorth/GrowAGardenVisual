"""The film as data: measured beats of the song, game, story lines, camera.  One step = one beat; KB = 47...Bh3."""
from pathlib import Path

import numpy as np

SLUG = NAME = "bishop-h3-1998"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/topalov-shirov-1998.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 117.0, 72.0, 600.0                         # board: square size, left and top edge on screen

# ======== the song: Another Love (sped up), its end; about 148 bpm, the beats are a measured table (beats.py) =================================
# 47...Bh3 is beat 8 (167.09 s), the hardest bass drum of its section; the band plays 64 beats = 16 bars from there to its last blow on beat 72
# (192.91 s, "white resigned."); 53...Kb3 is beat 50 (184.03 s), the hardest bass drum of the whole stretch.  After beat 72 only the last chord and one
# soft note ring, 18 dB down at 196.1 s, where the film ends; the next note (196.15 s) belongs to a quiet piano tail.
SONG = ROOT / "music_in/another-love-sped-up.mp3"
BEATS = np.array([
163.864, 164.259, 164.674, 165.072, 165.478, 165.882, 166.291, 166.686, 167.092, 167.492, 167.899, 168.302, 168.700, 169.109,
169.515, 169.913, 170.314, 170.723, 171.126, 171.530, 171.933, 172.340, 172.740, 173.141, 173.538, 173.942, 174.351, 174.757,
175.155, 175.550, 175.965, 176.371, 176.769, 177.175, 177.581, 177.976, 178.383, 178.786, 179.187, 179.596, 179.996, 180.397,
180.800, 181.201, 181.610, 182.005, 182.408, 182.818, 183.227, 183.630, 184.031, 184.434, 184.829, 185.224, 185.627, 186.036,
186.446, 186.843, 187.238, 187.647, 188.054, 188.446, 188.837, 189.247, 189.667, 190.068, 190.480, 190.881, 191.281, 191.693,
192.094, 192.500, 192.907, 193.316, 193.725, 194.132, 194.541, 194.950, 195.359, 195.769, 196.178, 196.587, 196.999])
FIRST = 0
B0, B1, KB = 7.68, 79.81, 8
LEAD = .030
SONG_IN = float(np.interp(B0 - FIRST, np.arange(len(BEATS)), BEATS)) - LEAD
T = BEAT = float(np.diff(BEATS).mean())      # mean length of a beat
_i = np.arange(len(BEATS)) + FIRST
t_of = lambda b: float(np.interp(b, _i, BEATS)) - SONG_IN                # seconds of the film
b_of = lambda t: float(np.interp(t + SONG_IN, BEATS, _i))
f_of = lambda b: t_of(b) * FPS
NF = round(t_of(B1) * FPS)
DUR = NF / FPS

# ======== the game: ply -> beat of its landing (ply 94 = 47...Bh3).  Every landing on an even beat ==========================================
LAND = {94: KB, 95: 10, 96: 14, 97: 18, 98: 20, 99: 24, 100: 28,         # 47...Bh3 48.gxh3 Kf5 49.Kf2 Ke4 50.Bxf6 d4
        101: 32, 102: 34, 103: 38, 104: 40, 105: 44, 106: 50}            # 51.Be7 Kd3 52.Bc5 Kc4 53.Be7 Kb3
# a line that was not played, shown on the board after the last move and marked as such; (san, beat); the board goes back to the game on VAR[1]
LINE = [("Bc5", 54), ("d3", 56), ("Ke3", 58), ("Kc2", 60), ("Ba3", 62), ("d2", 64), ("Ke2", 66), ("d1=Q+", 68)]
LINE_AT = 106
VAR = (53, 72)
LOSER = "K"
_n = sorted(LAND)
KEY, KEY2, KEY3 = _n.index(94), _n.index(106), len(_n) + len(LINE) - 1          # the sacrifice, the last move, the queen of the line
KEYS = (KEY, KEY2, KEY3)
BF, MATE = LAND[106], LINE[-1][1]

# ======== the scenes: one board from the first to the last frame ===========================================================================
SC = 12                                                 # "why?"
# the light goes out but for two pieces: (from, to, beat of the second line, piece that will move, index of its ply, the other piece, lines)
HUSHES = [(46, BF - .02, 48, "c4", KEY2, "a4", [("the last move of the game:", 60, 352, 78, "k"), ("one more step.", 58, 494, 132, "r")])]
hush = lambda b: next((h for h in HUSHES if h[0] <= b < h[1] + .02), None)
END = 72                                                # the last blow of the band: back to the game, "white resigned."
RESIGN = 74                                             # his king hits the board
E2 = END

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("he gave away", 58, 206, 150, "k"), ("his last piece.", 58, 352, 147, "k")]
WHY = [("why?", 50, 556, 250, "r")]
HOOK_OUT = 14
NAME_TAG = ("alexei shirov – linares 1998", 70, 1590, 46, "k")
TAG_OUT = 18
CAPS = [                                                # first beat, last beat, lines
    (14, 18, [("watch", 58, 326, 226, "k"), ("his king.", 54, 522, 230, "r")]),
    (18, 22, [("taking it", 58, 336, 226, "k"), ("cost a move.", 56, 512, 168, "r")]),
    (22, 28, [("white's king", 58, 336, 172, "k"), ("came too late.", 56, 508, 148, "r")]),
    (28, 34, [("any other move", 58, 336, 136, "k"), ("throws it away.", 56, 508, 140, "r")]),
    (34, 40, [("no pieces.", 58, 336, 198, "k"), ("just pawns.", 54, 512, 186, "r")]),
    (40, 46, [("he stepped aside", 58, 336, 124, "k"), ("for his pawn.", 56, 508, 160, "r")]),
    (53, 62, [("one bishop,", 58, 336, 180, "k"), ("two pawns.", 54, 512, 194, "r")]),
    (62, END, [("it can only", 58, 336, 200, "k"), ("stop one.", 54, 516, 224, "r")])]
HELD = (END,)                                           # captions that are not thrown out
TAG = [("not played", 118, 1500, 66, "r"), ("54.Bc5 d3  55.Ke3 Kc2  56.Ba3 d2  57.Ke2 d1=Q+", 120, 1552, 38, "k"), ("the bishop holds the a-pawn. the d-pawn queens.", 120, 1598, 38, "k")]
BLOW = [(BF, "53...Kb3", 44, 430, 250, "r")]
BLOW_OUT = 2.8
RESIGNED = [("white", 52, 290, 256, "k"), ("resigned.", 50, 500, 236, "r")]
SIGN = ("CamefromXegave", 70, 1590, 44, "k")
SIGN_IN = 75

# ======== red squares: (square, from beat, to beat, strength): the walk of the black king, step by step ======================================
STEPS = [("e6", 14), ("f5", 14), ("e4", 20), ("d3", 34), ("c4", 40), ("b3", BF)]
RED = [("g2", B0 - 1, 10, .72), ("h3", B0 - 1, 14, 1)] + [(q, b, 52.9, .72) for q, b in STEPS] + [("d1", MATE, 71.9, 1), ("a3", 62, 71.9, .72)] + [(q, END, 99, .72) for q, _ in STEPS]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
F2 = ((5.75, 5.95), 1.75, .03, "hit")                   # the picture of the first frame, and of the last: they meet when the film loops
OUT0, OUT1, BACK = 12.6, 13.9, 77.9                     # the camera leaves the first picture; it flies back to it
EVENTS = [
    (B0 - 2, B0 - 1, OUT0, OUT1, *F2),                                   # 47...Bh3 48.gxh3
    (20, 20, 28, 28, (4.6, 0), 1.30, .0, "cut top"),                     # Ke4 Bxf6
    (34, 34, 46, 46, (3.1, 0), 1.24, .0, "cut top"),                     # Kd3 Bc5 Kc4 Be7
    (BF - 1, BF, 51.6, 52.8, (2.4, 5.2), 1.65, -.03, "hit"),             # 53...Kb3
    (53, 53, END, END, (4.0, 0), .84, .0, "cut top"),                    # the line that was not played: smaller, room for its label
    (BACK, B1, 99, 99.5, *F2),
]
PUSH = [(B0, 20, .99, 1.02), (20, 28, .985, 1.03), (28, 34, .99, 1.05), (34, 40, .985, 1.02), (40, 46, 1.02, 1.05), (46, BF, .985, 1.05), (BF, 53, .985, 1.0), (END, 99, .985, 1.02)]
PUNCH = dict(move=.024, take=.040, key=.09)             # how hard the picture jumps on a landing
SHAKE = dict(move=6., take=11., key=26.)                # the same in px
FLASH = [(20, .30, .35), (28, .35, .35)]                # more light on the two steps that decide: 49...Ke4 and 50...d4


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {KB, BF, HUSHES[0][0], *VAR})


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
            assert v.queens & v.occupied_co[chess.BLACK]
    return out, b


if __name__ == "__main__":
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']}{' (not played)' if m['var'] else ''} {t_of(m['land']):.2f}" for m in game()[0]))
