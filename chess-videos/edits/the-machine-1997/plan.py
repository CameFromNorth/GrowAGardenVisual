"""The film as data: song grid, game, story lines, camera.  One step = one beat of the song; beat 0 = first downbeat of the film, KB = 8.Nxe6."""
from pathlib import Path

SLUG = NAME = "the-machine-1997"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/deepblue-kasparov-1997-g6.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 52.0, 612.0                         # board: square size, left and top edge on screen

# ======== the song: Queen St. (sped up), 116.41 bpm =======================================================================================
# 4-bar figure of the bass: bars 1 | 2 | 3 | 4 of the film hit on 0 1.5 | 0 2.5 | 0 2.5 | 0; claps on 1 and 3.
# The blows on 2.5 of the second and third bar come out of a gap and are the strongest (+12 to +13 dB); 8.Nxe6 and 18.Rxe7 lie on such blows.
SONG, BEAT = ROOT / "music_in/queen-st-sped-up.mp3", 60 / 116.41
BAR = 21                                                # the film starts on this bar of the song
B0, B1, KB = 0, 80, 22.5
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
T = BEAT
SONG_IN = .034 + BAR * 4 * BEAT - LEAD
NF = round((B1 - B0) * BEAT * FPS)
DUR = NF / FPS
t_of = lambda b: (b - B0) * BEAT + LEAD                 # seconds of the film
b_of = lambda t: (t - LEAD) / BEAT + B0
f_of = lambda b: t_of(b) * FPS

# ======== the game: ply -> beat of its landing (ply 9 = 5.Ng5) =============================================================================
LAND = {9: 1.5, 10: 4,                                                          # 5.Ng5 Ngf6
        11: 13, 12: 14.5, 13: 16, 14: 18.5, 15: KB,                             # 6.Bd3 e6 7.N1f3 h6 8.Nxe6
        16: 25, 17: 26.5, 18: 28, 19: 30.5, 20: 32, 21: 33.5, 22: 35,           # 8...Qe7 9.O-O fxe6 10.Bg6+ Kd8 11.Bf4 b5
        23: 36.5, 24: 38.5, 25: 40, 26: 42.5, 27: 44, 28: 46.5,                 # 12.a4 Bb7 13.Re1 Nd5 14.Bg3 Kc8
        29: 48, 30: 49.5, 31: 51, 32: 52.5, 33: 54.5,                           # 15.axb5 cxb5 16.Qd3 Bc6 17.Bf5
        34: 56, 35: 58.5, 36: 60, 37: 64}                                       # 17...exf5 18.Rxe7 Bxe7 19.c4
KEY = sorted(LAND).index(15)
KEY2 = sorted(LAND).index(33)
BF = LAND[33]

# ======== the scenes =======================================================================================================================
C1, C2 = 6.5, 12                                        # the two kings (3D insert)
SC = 8                                                  # 2.5 - 2.5
C3 = 72                                                 # the fallen black king (3D insert) to the end
HUSH = (18.62, KB - .02)                                # the light goes out over everything but the knight
RESIGN = 68

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("the world champion", 58, 216, 117, "k"), ("lost to a machine", 58, 346, 129, "k"), ("in 19 moves.", 54, 522, 180, "r")]
KINGS = [("game 6 of 6.", 60, 304, 172, "k")]
SCORE = ("2.5 – 2.5", 54, 616, 250, "r")
NAMES = [("deep blue", "ibm’s computer"), ("kasparov", "world champion")]
WHERE = ("new york, may 1997", 64, 402, 46, "k")
CAPS = [                                                # first beat, last beat, lines
    (12.0, 18.5, [("win this game,", 58, 348, 144, "k"), ("win the match.", 58, 520, 148, "r")]),
    (26.0, 31.5, [("the machine gave", 58, 346, 122, "k"), ("a knight for a pawn.", 58, 502, 104, "r")]),
    (31.5, 36.0, [("his king could", 58, 346, 146, "k"), ("never castle.", 56, 524, 168, "r")]),
    (36.0, 41.5, [("his bishop", 58, 346, 192, "k"), ("could not move.", 58, 520, 134, "r")]),
    (41.5, 47.0, [("he was a knight up.", 58, 340, 108, "k"), ("it did not help.", 56, 508, 146, "r")]),
    (47.0, BF, [("only one pawn", 58, 346, 148, "k"), ("shielded his queen.", 58, 504, 111, "r")]),
    (57.7, 63.5, [("his queen fell", 58, 346, 148, "k"), ("on move 18.", 56, 526, 184, "r")]),
    (63.5, 68.0, [("he had more pieces", 58, 340, 110, "k"), ("and no defence.", 58, 506, 138, "r")])]
HELD = (BF, 68.0)                                     # captions that end in a blow and are not thrown out
LEFT = [("its knight was attacked.", 60, 352, 90, "k"), ("it did not step back.", 60, 494, 101, "r")]
BLOW = [(KB, "8.Nxe6!", 44, 440, 262, "r"), (BF, "17.Bf5!", 44, 440, 282, "r")]
BLOW_OUT = 3.1
RESIGNED = [("kasparov", 52, 298, 224, "k"), ("resigned.", 50, 512, 236, "r")]
END1 = [("for the first time,", 60, 196, 124, "k")]
END2 = [("a reigning", 60, 332, 128, "k"), ("world champion", 60, 462, 130, "k"), ("lost a match", 58, 612, 164, "r"), ("to a computer.", 60, 750, 146, "k")]
SMALL = ("under tournament conditions", 62, 838, 62, "k")
SIGN = ("CamefromXegave", 64, 1800, 44, "k")
E1, E2 = 72.0, 74.5

# ======== red squares: (square, from beat, to beat) ========================================================================================
RED = [("h6", 18.5, KB), ("e6", KB, 25.8), ("d8", 32, 35.9), ("f8", 36.2, 41.4), ("e6", 47.3, BF), ("e7", 47.3, BF), ("f5", BF, 56), ("e7", 58.5, 62.5), ("c8", RESIGN, C3)]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
EVENTS = [
    (3.45, 4, 4.4, 6.3, (4.2, 0), 1.18, -.012, "hit top"),               # 5...Ngf6
    (14.5, 14.5, 18.5, 18.5, (4.32, 0), 1.20, .0, "cut top"),             # 6...e6 7.N1f3 h6
    (KB - .55, KB, 24.9, 26.0, (4.6, 2.5), 2.0, .035, "hit"),            # 8.Nxe6
    (31.5, 32, 32.8, 35.2, (3.6, 0), 1.24, .012, "hit top"),             # 10...Kd8
    (36.0, 36.0, 41.5, 41.5, (4.32, 0), 1.20, .0, "cut top"),             # the bishop on f8
    (47.0, 47.0, 53.9, 53.9, (4.3, 0), 1.24, .0, "cut top"),             # the queen behind the pawn
    (BF - .55, BF, 56.6, 57.6, (4.9, 3.1), 1.75, -.03, "hit"),           # 17.Bf5
    (58.1, 58.5, 59.2, 62.5, (4.2, 0), 1.24, .012, "hit top"),           # 18.Rxe7
    (63.5, 63.5, 68, 68, (3.68, 0), 1.20, .0, "cut top"),                 # 19.c4
]
PUSH = [(0, 6.5, .985, 1.015), (12, 18.5, .985, 1.01), (18.5, KB, 1.0, 1.06), (KB, 36, .985, 1.015), (36, 47, .985, 1.015), (47, BF, .985, 1.03), (BF, 72, .985, 1.02)]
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
