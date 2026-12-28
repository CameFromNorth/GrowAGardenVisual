"""The film as data: song grid, game, story lines, camera.  One step = one beat of the song; beat 0 = first downbeat of the film, KB = 8.Nxe6."""
from pathlib import Path

SLUG = NAME = "the-machine-1997"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/deepblue-kasparov-1997-g6.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 52.0, 612.0                         # board: square size, left and top edge on screen

# ======== the song: Queen St. (sped up), 116.41 bpm =======================================================================================
# Every bar: bass drum on 0, clap on 1 and 3; beat 2 has only a hi-hat.  Every ply lands on one of the three drums, a whole number of beats
# after the one before; captures in a row follow each other from drum to drum.  8.Nxe6, 17.Bf5, 18.Rxe7, 19.c4 and the resignation: bass drum on 0.
SONG, BEAT = ROOT / "music_in/queen-st-sped-up.mp3", 60 / 116.41
BAR = 30                                                # the film starts on this bar of the song and ends with its last one, bar 51: the end of the recording
B0, B1, KB = 0, 88, 24
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
T = BEAT
SONG_IN = .034 + BAR * 4 * BEAT - LEAD
NV = round((B1 - B0) * BEAT * FPS)                      # frames of the picture
TAIL = 4                                                # the last frame stands until the last note has died away
NF = NV + TAIL
DUR = NF / FPS
t_of = lambda b: (b - B0) * BEAT + LEAD                 # seconds of the film
b_of = lambda t: (t - LEAD) / BEAT + B0
f_of = lambda b: t_of(b) * FPS

# ======== the game: ply -> beat of its landing (ply 9 = 5.Ng5) =============================================================================
LAND = {9: 1, 10: 4,                                                            # 5.Ng5 Ngf6
        11: 13, 12: 15, 13: 17, 14: 20, 15: KB,                                 # 6.Bd3 e6 7.N1f3 h6 8.Nxe6
        16: 27, 17: 29, 18: 31, 19: 33, 20: 35, 21: 37, 22: 39,                 # 8...Qe7 9.O-O fxe6 10.Bg6+ Kd8 11.Bf4 b5
        23: 41, 24: 43, 25: 45, 26: 47, 27: 49, 28: 51,                         # 12.a4 Bb7 13.Re1 Nd5 14.Bg3 Kc8
        29: 53, 30: 55, 31: 57, 32: 60, 33: 64,                                 # 15.axb5 cxb5 16.Qd3 Bc6 17.Bf5
        34: 67, 35: 68, 36: 69, 37: 72}                                         # 17...exf5 18.Rxe7 Bxe7 19.c4
KEY = sorted(LAND).index(15)
KEY2 = sorted(LAND).index(33)
BF = LAND[33]

# ======== the scenes =======================================================================================================================
C1, C2 = 7, 12                                          # the two kings (3D insert)
SC = 8                                                  # 2.5 - 2.5
C3 = 80                                                 # the fallen black king (3D insert) to the end
HUSH = (20.10, KB - .02)                                # the light goes out over everything but the knight
RESIGN = 76

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("the world champion", 58, 216, 117, "k"), ("lost to a machine", 58, 346, 129, "k"), ("in 19 moves.", 54, 522, 180, "r")]
KINGS = [("game 6 of 6.", 60, 304, 172, "k")]
SCORE = ("2.5 – 2.5", 54, 616, 250, "r")
NAMES = [("deep blue", "ibm’s computer"), ("kasparov", "world champion")]
WHERE = ("new york, may 1997", 64, 402, 46, "k")
CAPS = [                                                # first beat, last beat, lines
    (12, 20, [("win this game,", 58, 348, 144, "k"), ("win the match.", 58, 520, 148, "r")]),
    (27, 35, [("the machine gave", 58, 346, 122, "k"), ("a knight for a pawn.", 58, 502, 104, "r")]),
    (35, 41, [("his king could", 58, 346, 146, "k"), ("never castle.", 56, 524, 168, "r")]),
    (41, 48, [("his bishop", 58, 346, 192, "k"), ("could not move.", 58, 520, 134, "r")]),
    (48, 56, [("he was a knight up.", 58, 340, 108, "k"), ("it did not help.", 56, 508, 146, "r")]),
    (56, BF, [("only one pawn", 58, 346, 148, "k"), ("shielded his queen.", 58, 504, 111, "r")]),
    (67, 72, [("his queen fell", 58, 346, 148, "k"), ("on move 18.", 56, 526, 184, "r")]),
    (72, RESIGN, [("he had more pieces", 58, 340, 110, "k"), ("and no defence.", 58, 506, 138, "r")])]
HELD = (BF, RESIGN)                                     # captions that end in a blow and are not thrown out
LEFT = [("its knight was attacked.", 60, 352, 90, "k"), ("it did not step back.", 60, 494, 101, "r")]
BLOW = [(KB, "8.Nxe6!", 44, 440, 262, "r"), (BF, "17.Bf5!", 44, 440, 282, "r")]
BLOW_OUT = 3.0
RESIGNED = [("kasparov", 52, 298, 224, "k"), ("resigned.", 50, 512, 236, "r")]
END1 = [("for the first time,", 60, 196, 124, "k")]
END2 = [("a reigning", 60, 332, 128, "k"), ("world champion", 60, 462, 130, "k"), ("lost a match", 58, 612, 164, "r"), ("to a computer.", 60, 750, 146, "k")]
SMALL = ("under tournament conditions", 62, 838, 62, "k")
SIGN = ("CamefromXegave", 64, 1800, 44, "k")
E1, E2 = 80, 81

# ======== red squares: (square, from beat, to beat) ========================================================================================
RED = [("h6", 20, KB), ("e6", KB, 27.3), ("d8", 35, 40.9), ("f8", 41, 47.9), ("e6", 56, BF), ("e7", 56, BF), ("f5", BF, 67), ("e7", 68, 71.5), ("c8", RESIGN, C3)]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
EVENTS = [
    (3.45, 4, 4.4, 6.6, (4.2, 0), 1.18, -.012, "hit top"),               # 5...Ngf6
    (15, 15, 20, 20, (4.32, 0), 1.20, .0, "cut top"),                    # 6...e6 7.N1f3 h6
    (KB - .55, KB, 26.7, 27.9, (4.6, 2.5), 2.0, .035, "hit"),            # 8.Nxe6
    (34.5, 35, 35.8, 38.5, (3.6, 0), 1.24, .012, "hit top"),             # 10...Kd8
    (41, 41, 48, 48, (4.32, 0), 1.20, .0, "cut top"),                    # the bishop on f8
    (56, 56, 61, 61, (4.3, 0), 1.24, .0, "cut top"),                     # the queen behind the pawn
    (BF - .55, BF, 66.2, 67.4, (4.9, 3.1), 1.75, -.03, "hit"),           # 17.Bf5
    (67.55, 68, 69.5, 71.9, (4.2, 0), 1.24, .012, "hit top"),            # 18.Rxe7
    (72, 72, 76, 76, (3.68, 0), 1.20, .0, "cut top"),                    # 19.c4
]
PUSH = [(0, 7, .985, 1.015), (12, 20, .985, 1.01), (20, KB, 1.0, 1.06), (KB, 41, .985, 1.015), (41, 56, .985, 1.015), (56, BF, .985, 1.03), (BF, 80, .985, 1.02)]
PUNCH = dict(move=.017, take=.036, key=.09)              # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., key=26.)                # the same in px


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {C1, C2, C3, KB, BF})


def game():
    import chess
    import chess.pgn                                    # not in the environment that renders the 3D pictures
    b, out = (g := chess.pgn.read_game(open(PGN))).board(), []
    for i, m in enumerate(g.mainline_moves(), 1):
        assert m in b.legal_moves
        p, cap = b.piece_at(m.from_square), m.to_square if b.is_capture(m) else None
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san = b.san(m)
        rook = (chess.H1, chess.F1) if san == "O-O" and b.turn else None
        b.push(m)
        if i in LAND:
            out.append(dict(ply=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=rook, before=before,
                            after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), king=b.king(b.turn), land=LAND[i]))
    return out, b


if __name__ == "__main__":
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']} {t_of(m['land']):.2f}" for m in game()[0]))
