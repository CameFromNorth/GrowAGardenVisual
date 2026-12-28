"""The film as data: song grid, game, story lines, camera.  One step = one beat of the song (beat 0 of the film's count = beat 152 of the file); the kicks are on the even beats, every move lands on one."""
from pathlib import Path

SLUG = NAME = "spassky-applauds"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/fischer-spassky-1972-g6.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 52.0, 612.0                         # board: square size, left and top edge on screen

# ======== the song: Stress Relief (sped up), 154.5 bpm; film beat 276 opens a 16-bar section, the last chord rings out from 316, the file ends on 319.5 =====
SONG, BEAT, ZERO = ROOT / "music_in/stress-relief-sped-up.mp3", .38842, .056 + 152 * .38842
B0, B1 = 212, 320                                       # 27 bars of 4
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
T = BEAT
SONG_IN = ZERO + B0 * BEAT - LEAD
NF = round((B1 - B0) * BEAT * FPS)
DUR = NF / FPS
t_of = lambda b: (b - B0) * BEAT + LEAD                 # seconds of the film
b_of = lambda t: (t - LEAD) / BEAT + B0
f_of = lambda b: t_of(b) * FPS

# ======== the game: ply -> beat of its landing =============================================================================================
LAND = {53 + i: 214 + 2 * i for i in range(5)}          # 27.Rxf5 Nh7 28.Rcf1 Qd8 29.Qg3
LAND.update(zip(range(58, 75), [230, 232, 234, 236, 238, 240, 242, 244, 246,            # 29...Re7 30.h4 Rbb7 31.e6 Rbc7 32.Qe5 Qe8 33.a4 Qd8
                                252, 254, 260, 262, 264, 266, 268, 270]))               # 34.R1f2 Qe8 35.R2f3 Qd8 36.Bd3 Qe8 37.Qe4 Nf6; the drums rest on 248-251 and 256-259, so do the pieces
LAND.update({75: 276})                                  # 38.Rxf6
LAND.update({76 + i: 282 + 2 * i for i in range(6)})    # 38...gxf6 39.Rxf6 Kg8 40.Bc4 Kh8 41.Qf4 on 292
LAST = 81                                               # the last move that was played
GHOST = ["Qd8", "Rf8+", "Qxf8", "Qxf8+", "Kh7", "Bd3#"] # not played: the queen goes back once more
LAND.update({82 + i: 294 + 2 * i for i in range(6)})
KEY = sorted(LAND).index(75)
HIT, GHOST_ON, MATE, BACK, RESIGN = 276, 293, 304, 307, 308                      # mate in the line not played; the real position again; his king falls

# ======== the scenes =======================================================================================================================
C1, C2 = 223, 228                                       # the two kings (3D insert)
C3 = 312                                                # the two kings again, the black one bows (3D insert), to the end
HUSH = (272, 276)                                 # the light goes out over everything but the rook and the knight

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("the world champion", 58, 252, 107, "k"), ("applauded", 54, 406, 200, "r"), ("the man who beat him.", 58, 526, 96, "k")]
KINGS = [("game six.", 60, 318, 190, "k")]
WHERE = ("reykjavik, 1972. the match of the century.", 64, 392, 47, "k")
SCORE = ("2.5 – 2.5", 54, 616, 250, "r")
NAMES = [("fischer", "the challenger"), ("spassky", "the champion")]
CAPS = [                                                # first beat, last beat, lines
    (229, 236.0, [("fischer played", 60, 296, 146, "k"), ("the queen’s gambit.", 60, 428, 107, "k"), ("his first in a serious game.", 60, 540, 76, "r")]),
    (236.0, 242.0, [("the pawn on e6", 60, 356, 137, "k"), ("cut black in half.", 60, 522, 126, "r")]),
    (242.0, 248.0, [("every spassky move loses.", 60, 330, 84, "k")]),
    (248.0, 256.0, [("so he can only wait.", 60, 330, 108, "k")]),
    (256.0, 268.0, [("back and forth.", 60, 330, 142, "k")]),
    (268.0, 272.0, [("the queen", 60, 356, 196, "k"), ("turns to his king.", 60, 526, 126, "k")]),
    (280, 286, [("a rook", 60, 356, 230, "k"), ("for the last guard.", 60, 530, 119, "r")]),
    (286, 293, [("now his king", 60, 356, 168, "k"), ("has no cover.", 60, 530, 152, "r")]),
    (293, 304, [("if he waits again:", 60, 326, 124, "k")])]
TICK = [(b, q) for b, q in zip((242, 246, 254, 262, 266), ("e8.", "d8.", "e8.", "d8.", "e8."))]      # his queen, move by move
TICK_AT, TICK_SIZE, TICK_END = (60, 512), 128, 268
LEFT = [("one knight", 60, 366, 190, "k"), ("guards his king.", 60, 530, 134, "k")]
BLOW = ("38.Rxf6!", 44, 420, 252, "r")
NOT = ("not played", 60, 500, 196, "r")                 # stands over the whole line that was not played
MATED = ("mate.", 60, 326, 190, "k")
RESIGNED = [("spassky", 58, 306, 250, "k"), ("resigned.", 56, 520, 238, "k")]
END1 = [("the crowd applauded.", 60, 216, 104, "k")]
END2 = [("so did", 60, 380, 180, "r"), ("spassky.", 56, 590, 250, "r")]
SIGN = ("CamefromXegave", 64, 1800, 44, "k")
E1, E2 = 312.0, 316.0

# ======== red squares: (square, from beat, to beat) ========================================================================================
RED = [("e6", 236, 242)]
RED += [(q[:2], b, e) for (b, q), e in zip(TICK, (245.4, 253.4, 261.4, 265.4, 268))]
RED += [("f6", 272, 281), ("h7", 304, 307), ("h8", 308, 312)]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
EVENTS = [
    (217.45, 218, 222.95, 222.99, (5.05, 0), 1.18, -.010, "hit top"),        # both rooks on the f-file
    (235.45, 236, 240, 242, (4.6, 0), 1.24, .010, "hit top"),            # 31.e6
    (248, 248, 256, 256, (4.75, 0), 1.20, .0, "cut top"),                    # the queen on d8 and e8
    (256, 256, 268, 268, (4.95, 0), 1.22, .0, "cut top"),
    (275.45, 276, 279.2, 280, (5.5, 2.35), 2.05, .035, "hit"),             # 38.Rxf6
    (280, 280, 286, 286, (5.0, 0), 1.22, .0, "cut top"),
    (293, 293, 307, 307, (4.9, 0), 1.16, .0, "cut top"),                 # not played
    (307, 307, 312, 312, (4.95, 0), 1.24, .0, "cut top"),                    # his king falls
]
DRIFT = [(212, 223, .985, 1.015), (228, 236, .985, 1.01), (236, 248, .985, 1.015), (248, 268, .985, 1.02), (268, 276, .985, 1.05),
         (276, 293, .985, 1.015), (293, 312, .985, 1.02)]     # slow push of the whole picture: from, to, zoom, zoom
PUNCH = dict(move=.017, take=.036, key=.09)              # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., key=26.)                # the same in px


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {C1, C2, C3, 276})


def game():
    """the plies on screen, real ones and ghosts, and the position after the last real one"""
    import chess
    import chess.pgn                                    # not in the environment that renders the 3D pictures
    b, out = (g := chess.pgn.read_game(open(PGN))).board(), []
    real = list(g.mainline_moves())
    assert len(real) == LAST
    final = None
    for i in range(1, LAST + len(GHOST) + 1):
        m = real[i - 1] if i <= LAST else b.parse_san(GHOST[i - LAST - 1])
        assert m in b.legal_moves
        p, cap = b.piece_at(m.from_square), m.to_square if b.is_capture(m) else None
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san = b.san(m)
        b.push(m)
        if i == LAST:
            final = b.copy()
        if i in LAND:
            out.append(dict(ply=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=None, before=before, ghost=i > LAST,
                            after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), king=b.king(b.turn), land=LAND[i]))
    assert b.is_checkmate()
    return out, final


if __name__ == "__main__":
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']} {t_of(m['land']):.2f}" for m in game()[0]))
