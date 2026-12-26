"""The film as data: song grid, game, story lines, camera, strands.  One step = one pulse of the song; pulse 0 = the drop = the rook sets out (3D insert)."""
import bisect
import math
from pathlib import Path

SLUG = NAME = "road-to-mate"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/morphy-opera-1858.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 52.0, 612.0                         # board: square size, left and top edge on screen

# ======== the song: Snowman, 0.858 s a pulse, kick on the even ones, clap on the odd ones; the stretch ends with the song itself =============
# 116.518 s = the last chorus ("i want you to know"), 143.974 s = its last refrain ("my snowman and me"), 162.85 s = the last note, pulse 22
SONG, BEAT, HIT = ROOT / "music_in/snowman-sia.mp3", .858, 143.974
B0, B1 = -25, 23.7
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
T = BEAT
SONG_IN = HIT + B0 * BEAT - LEAD
NF = round((B1 - B0) * BEAT * FPS)
DUR = NF / FPS
# the played hits are not all exactly on the grid: seconds by which the film follows the drummer on these pulses
OFF = {-24: .015, -17: -.014, -15: -.030, -9: -.020, -3: -.026, 4: .012, 8: .008}
_P = list(range(B0 - 9, 40))
_S = [(b - B0) * BEAT + LEAD + OFF.get(b, 0) for b in _P]


def _line(x, X, Y):
    k = min(len(X) - 2, max(0, bisect.bisect_right(X, x) - 1))
    return Y[k] + (x - X[k]) * (Y[k + 1] - Y[k]) / (X[k + 1] - X[k])


t_of = lambda b: _line(b, _P, _S)                       # seconds of the film
b_of = lambda t: _line(t, _S, _P)
f_of = lambda b: t_of(b) * FPS
frame_of = lambda b: max(0, math.ceil(f_of(b) - .5))    # the first frame that belongs to pulse b

# ======== the 3D insert: 17.Rd8# as a walk =================================================================================================
INSERT_BEATS = 11                                       # the slot; the walk below follows insert3d/plan3d.py: he grips the strands on 0-1,
STEP1 = 2                                               # the foot lands on d2 on this pulse, on d3 one later, .. d8; then he turns and sits
INSERT_CLIP = ROOT / "build/edits/road-to-mate-3d/insert.mp4"                                      # e.g. ROOT / "build/edits/road-to-mate-3d/insert.mp4": 1080x1920, 30 fps, INSERT_FRAMES frames; None = 2D stand-in
STEPS_R, SIT, BACK = 7, 9, INSERT_BEATS
INSERT_FRAMES = (frame_of(0), frame_of(BACK))           # first frame of the slot, first frame after it

# ======== the game: ply -> pulse of its landing; every ply lands on a kick or a clap =======================================================
LAND = {n: n - 39 for n in range(15, 26)}                                # 8.Nc3 to 13.Rxd7; the film starts after 7...Qe7
LAND.update({n: n - 38 for n in range(26, 31)})                          # 13...Rxd7 to 15...Nxd7
LAND.update({31: -2, 32: -1, 33: STEP1 + STEPS_R - 1})                               # 16.Qb8+ (her walk), Nxb8 17.Rd8# (inside the insert)
KEY = sorted(LAND).index(31)
SACS = (19, 25)                                         # the smaller blows

# ======== the scenes =======================================================================================================================
HUSH = (-7.95, -7)                                      # the light goes out over everything but the queen
W0, STEPS = -7, 5                                       # her walk: b4 b5 b6 b7 b8, one square a pulse
GONE = (-1.45, -1.12)                                   # she dissolves as the knight comes down
DARK = -.6                                              # the board goes dark before the drop
TREE = (13, 14, 15)                                     # the branches: knight, rook, queen
LAST, NAME_AT, NOTE = 18, 20, 22                        # last line, channel name, last note of the song

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = green)
HOOK = [("she walks in.", 58, 300, 164, "k"), ("she won't walk out.", 56, 490, 111, "r")]
CAPS = [                                                # first beat, last beat, lines
    (-22, -20, [("paris, 1858.", 58, 350, 164, "k"), ("a box at the opera.", 58, 510, 108, "k")]),
    (-20, -17, [("a knight", 56, 356, 216, "r"), ("for two pawns.", 58, 524, 138, "k")]),
    (-17, -14, [("a duke and a count", 58, 350, 104, "k"), ("against one man.", 58, 508, 120, "k")]),
    (-14, -11, [("a rook", 56, 356, 230, "r"), ("for a knight.", 58, 530, 156, "k")]),
    (-11, -7.95, [("every piece he had left", 58, 350, 87, "k"), ("was in the game.", 58, 506, 118, "k")])]
LEFT = [("and then", 58, 330, 176, "k"), ("she walked in.", 58, 512, 144, "k")]
ROAD = [("the road", 58, 214, 160, "k"), ("to mate.", 56, 372, 178, "r")]             # during the insert the type stays in the top 22 %
AWAY = [("she never", 58, 292, 196, "k"), ("walked out.", 58, 474, 176, "r")]
MATED = [("mate.", 50, 348, 300, "r")]
MATED2 = [("in 17 moves.", 58, 508, 156, "k")]
GIFTS = [("a knight.", 58, 226, 138, "k"), ("a rook.", 58, 372, 138, "k"), ("the queen.", 58, 518, 138, "k")]
END = [("one road", 56, 300, 212, "k"), ("to mate.", 54, 498, 232, "r")]
SIGN = ("CamefromXegave", 64, 1850, 44, "k")

# ======== green squares: (square, from beat, to beat) ======================================================================================
RED = [("b5", -20, -18), ("d7", -14, -11), ("b3", -7.95, -7), ("d8", SIT, BACK), ("e8", BACK, 13), ("b5", 13, 99, .42), ("d7", 14, 99, .42), ("b8", 15, 99, .42), ("d8", 16, 99, .7)]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
EVENTS = [
    (-22, -22, -20, -20, (4.0, 0), 1.12, .0, "cut top"),                 # 9.Bg5 b5
    (-20, -20, -17, -17, (3.0, 0), 1.34, -.010, "cut top"),              # 10.Nxb5
    (-17, -17, -14, -14, (3.75, 0), 1.16, .0, "cut top"),                # 11...Nbd7 12.O-O-O Rd8
    (-14, -14, -11, -11, (3.7, 0), 1.30, .010, "cut top"),               # 13.Rxd7
    (0, 0, BACK, BACK, (3.9, 0), 1.10, .0, "cut top"),                   # the stand-in for the insert
    (BACK, BACK, 12.6, 14, (4.5, 0), 1.26, .0, "hit top"),               # the mate from above, then back to the whole board
]
WALK = (-8, 0)                                          # the camera goes with the queen
SPIRITS = [("N", "b5", "b5", 13), ("R", "d7", "d7", 14), ("Q", "b3", "b8", 15)]              # the three gifts come back for a moment
PUNCH = dict(move=.017, take=.036, sac=.06, key=.03, mate=.09)           # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., sac=17., key=5., mate=26.)               # the same in px

# ======== the strands: (squares from the source on, pulse at which the light starts to run) ================================================
# what she attacks from each square of her road, and the lines of the rook and the bishop behind her; check.py proves every one of them
RAYS = [("b3 c4 d5 e6", 0), ("b4 c5 d6 e7 f8", 1), ("b5 c6 d7", 2), ("b6 c6 d6 e6", 3), ("b8 c7 d6 e5", 5)]       # pulses after the start of her walk
LINES = [("d1 d2 d3 d4 d5 d6 d7", 3)]


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {-11, 0, BACK})


def game():
    import chess
    import chess.pgn
    b, out = (g := chess.pgn.read_game(open(PGN))).board(), []
    for i, m in enumerate(g.mainline_moves(), 1):
        assert m in b.legal_moves
        p, cap = b.piece_at(m.from_square), m.to_square if b.is_capture(m) else None
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san, rook = b.san(m), None
        if b.is_castling(m):
            r = chess.square_rank(m.from_square)
            rook = (chess.square(0, r), chess.square(3, r)) if b.is_queenside_castling(m) else (chess.square(7, r), chess.square(5, r))
        b.push(m)
        if i in LAND:
            out.append(dict(ply=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=rook, before=before,
                            after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), king=b.king(b.turn), land=LAND[i]))
    return out, b


if __name__ == "__main__":
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']} {t_of(m['land']):.2f}" for m in game()[0]))
