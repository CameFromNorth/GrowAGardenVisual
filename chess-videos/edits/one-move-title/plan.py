"""The film as data: song grid, game, story lines, camera.  One step = one beat of the song; beat 0 = 55.Rf2."""
from pathlib import Path

SLUG = NAME = "one-move-title"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/ding-gukesh-2024-g14.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 52.0, 612.0                         # board: square size, left and top edge on screen

# ======== the song: After Dark, 140 bpm; the band stops on beat -4 (193.71 s) and is back at full force on beat 0 ==========================
SONG, BEAT, HIT = ROOT / "music_in/after-dark.mp3", 60 / 140, 195.465
B0, B1 = -24, 32                                        # 14 bars of 4
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
T = BEAT
SONG_IN = HIT + B0 * BEAT - LEAD
NF = round((B1 - B0) * BEAT * FPS)
DUR = NF / FPS
t_of = lambda b: (b - B0) * BEAT + LEAD                 # seconds of the film
b_of = lambda t: (t - LEAD) / BEAT + B0
f_of = lambda b: t_of(b) * FPS

# ======== the game: ply -> beat of its landing (ply 109 = 55.Rf2) ==========================================================================
LAND = {102: -22, 103: -20, 104: -18,                                    # 51...Be6 52.Ra4 Rb2
        105: -10, 106: -8, 107: -6, 108: -4, 109: 0,                     # 53.Ba8 Kf6 54.Rf4 Ke5 55.Rf2
        110: 6, 111: 8, 112: 10, 113: 12, 114: 14, 115: 16, 116: 18}     # 55...Rxf2 56.Kxf2 Bd5 57.Bxd5 Kxd5 58.Ke3 Ke5
KEY = sorted(LAND).index(109)

# ======== the scenes =======================================================================================================================
C1, C2 = -16, -11                                       # the two kings (3D insert)
C3 = 25                                                 # the fallen king (3D insert) to the end
HUSH = (-3.95, -.02)                                    # the light goes out over everything but the rook
RESIGN = 20

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("one move", 56, 278, 208, "r"), ("decided the world", 60, 408, 124, "k"), ("championship.", 58, 548, 152, "k")]
KINGS = [("game 14 of 14.", 60, 330, 146, "k")]
SCORE = ("6.5 – 6.5", 54, 616, 250, "r")
NAMES = [("ding liren", "the champion"), ("gukesh", "the challenger")]
WHERE = ("world championship, 2024", 64, 392, 46, "k")
CAPS = [                                                # first beat, last beat, lines
    (-11.0, -4.0, [("white was a pawn down.", 58, 372, 92, "k"), ("still a dead draw.", 58, 520, 124, "k")]),
    (4.4, 9.4, [("he offered", 60, 356, 186, "k"), ("a rook trade.", 60, 530, 164, "k")]),
    (9.4, 13.6, [("his bishop", 60, 356, 192, "k"), ("had no escape.", 60, 528, 144, "k")]),
    (13.6, 16.8, [("two pawns", 60, 356, 196, "k"), ("against one.", 60, 536, 172, "k")]),
    (16.8, 20.0, [("a lost", 60, 336, 206, "k"), ("pawn endgame.", 60, 520, 138, "k")])]
LEFT = [("the champion", 60, 372, 160, "k"), ("only had to hold.", 60, 520, 130, "k")]
BLOW = ("55.Rf2??", 44, 420, 252, "r")
RESIGNED = [("white", 58, 330, 250, "k"), ("resigned.", 56, 548, 238, "k")]
END1 = [("gukesh was 18.", 60, 270, 136, "k")]
END2 = [("the youngest", 60, 424, 156, "r"), ("undisputed", 60, 566, 160, "k"), ("world champion ever.", 60, 678, 97, "k")]
SIGN = ("CamefromXegave", 64, 1800, 44, "k")
E1, E2 = 25.0, 27.0

# ======== red squares: (square, from beat, to beat) ========================================================================================
RED = [("f4", -3.95, 0), ("f2", 0, 6), ("a8", 9.9, 11.5), ("f5", 14, 25), ("g4", 14, 25), ("e3", 20, 25)]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
EVENTS = [
    (-18.55, -18.0, -17.6, -15.4, (2.95, 0), 1.24, -.012, "hit top"),       # 52...Rb2
    (-8, -8, -4, -4, (4.75, 0), 1.24, .0, "cut top"),                    # 53...Kf6 54.Rf4 Ke5
    (-.55, 0, 3.6, 4.5, (5.5, 6.2), 2.05, .035, "hit"),                  # 55.Rf2
    (9.4, 9.4, 13.6, 13.6, (3.55, 0), 1.20, .0, "cut top"),              # the bishops
    (13.6, 13.6, 20, 20, (4.95, 0), 1.24, .0, "cut top"),                # the pawns and the kings
]
PUNCH = dict(move=.017, take=.036, key=.09)              # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., key=26.)                # the same in px


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {C1, C2, C3, 0})


def game():
    import chess
    import chess.pgn                                    # not in the environment that renders the 3D pictures
    b, out = (g := chess.pgn.read_game(open(PGN))).board(), []
    for i, m in enumerate(g.mainline_moves(), 1):
        assert m in b.legal_moves
        p, cap = b.piece_at(m.from_square), m.to_square if b.is_capture(m) else None
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san = b.san(m)
        b.push(m)
        if i in LAND:
            out.append(dict(ply=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=None, before=before,
                            after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), king=b.king(b.turn), land=LAND[i]))
    return out, b


if __name__ == "__main__":
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']} {t_of(m['land']):.2f}" for m in game()[0]))
