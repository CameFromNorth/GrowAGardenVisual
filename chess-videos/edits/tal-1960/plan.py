"""The film as data: song grid, game, story lines, camera.  One step = one beat of the song (144 bpm, beat 0 = .3075 s of the file)."""
from pathlib import Path

SLUG = NAME = "tal-1960"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/botvinnik-tal-1960-g6.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 52.0, 612.0                         # board: square size, left and top edge on screen

# ======== the song: My Jealousy (sped up), 144 bpm; the bass comes back on 96; it is silent on 125 and 126 and comes back on 127 with the strongest hit;
#          the band stops on 192 (the end of a 16-bar section), the last sound rings out, the file ends 45 ms after the film =====
SONG, BEAT, ZERO = ROOT / "music_in/my-jealousy-sped-up.mp3", 60 / 144, .3075
B0, B1 = 96, 196                                        # 25 bars of 4
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
T = BEAT
SONG_IN = ZERO + B0 * BEAT - LEAD
NF = round((B1 - B0) * BEAT * FPS)
DUR = NF / FPS
t_of = lambda b: (b - B0) * BEAT + LEAD                 # seconds of the film
b_of = lambda t: (t - LEAD) / BEAT + B0
f_of = lambda b: t_of(b) * FPS

# ======== the game: ply -> beat of its landing =============================================================================================
LAND = dict(zip(range(31, 35), (98, 100, 102, 104)))    # 16.Be3 Qb4 17.Qe2 Rc4
LAND.update(zip(range(35, 42), range(112, 126, 2)))     # 18.Rfc1 Rac8 19.Kh2 f5 20.exf5 Bxf5 21.Ra1
LAND.update({42: 127})                                  # 21...Nf4
LAND.update(zip(range(43, 49), range(130, 142, 2)))     # 22.gxf4 exf4 23.Bd2 Qxb2 24.Rab1 f3
LAND.update(zip(range(49, 59), range(150, 170, 2)))     # 25.Rxb2 fxe2 26.Rb3 Rd4 27.Be1 Be5+ 28.Kg1 Bf4 29.Nxe2 Rxc1
LAND.update({92: 172, 93: 174})                         # 46...Kd4 47.Rd7+
LAST = 93                                               # the last move that was played
GHOST, GHOST_AFTER, GHOST_LAND = "Bxf3", 48, 144        # not played: 25.Bxf3
KEY = 11                                                # number of 21...Nf4 in the film
HIT, GHOST_ON, BACK, JUMP, RESIGN = 127, 142, 148, 170, 176     # BACK: the real position again; JUMP: moves 30 to 46 are left out

# ======== the scenes =======================================================================================================================
C1, C2 = 105, 111                                       # the two kings (3D insert)
C3 = 182                                                # the black king stands, the white one lies (3D insert), to the end
LEFT_ON = 124
HUSH = (125, 127)                                       # the drums stop: the light goes out over everything but the knight

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("the crowd got", 58, 208, 118, "k"), ("so loud,", 54, 376, 214, "r"), ("they moved the game", 58, 482, 100, "k"), ("off the stage.", 58, 580, 100, "k")]
KINGS = [("game six.", 60, 318, 190, "k")]
WHERE = ("moscow, 1960. the world championship.", 64, 392, 52, "k")
SCORE = ("2 – 3", 54, 640, 270, "r")
NAMES = [("botvinnik", "the champion"), ("tal", "the challenger")]
CAPS = [                                                # first beat, last beat, lines
    (111, 118, [("they called him", 60, 326, 124, "k"), ("the magician", 60, 452, 146, "r"), ("from riga.", 60, 566, 110, "k")]),
    (118, 124, [("but the champion", 60, 356, 122, "k"), ("stood better.", 60, 522, 158, "k")]),
    (131, 138, [("a whole knight for", 60, 340, 112, "k")]),
    (138, 142, [("his queen is attacked.", 60, 340, 95, "k"), ("he pushes a pawn.", 60, 500, 111, "r")]),
    (142, 148, [("only one move won:", 60, 326, 106, "k")]),
    (148, 154, [("the champion", 60, 340, 151, "k"), ("took the queen.", 60, 500, 131, "r")]),
    (154, 160, [("a piece ahead.", 60, 340, 141, "k"), ("and lost.", 60, 520, 212, "r")]),
    (160, 164, [("the hall", 60, 340, 210, "k"), ("was too loud.", 60, 500, 146, "k")]),
    (164, 170, [("so they played on", 60, 340, 119, "k"), ("backstage.", 60, 520, 188, "r")]),
    (170, 176, [("he fought", 60, 340, 198, "k"), ("until move 47.", 60, 500, 139, "k")])]
HELD = (124, 142, 148)                                  # captions that are cut, not thrown out
TICK = [(132, "one pawn."), (136, "two.")]              # what he has got for the knight, pawn by pawn
TICK_AT, TICK_SIZE, TICK_END = (60, 512), 134, 138
LEFT = [("the knight", 60, 366, 190, "k"), ("should step back.", 60, 530, 115, "k")]
BLOW = ("21...Nf4!?", 44, 420, 212, "r")
NOT = ("not played", 60, 500, 196, "r")
RESIGNED = [("botvinnik", 58, 306, 214, "k"), ("resigned.", 56, 520, 238, "k")]
END1 = [("tal won the match.", 60, 240, 116, "k")]
SCORE2 = ("12.5 – 8.5", 54, 478, 224, "r")
END2 = [("the youngest champion", 60, 226, 91, "k"), ("the world had seen.", 60, 330, 104, "k")]
END3 = [("he was 23.", 54, 560, 205, "r")]
SIGN = ("CamefromXegave", 64, 1800, 44, "k")
E1, E1B, E2, E3 = 182, 184, 187, 191

# ======== red squares: (square, from beat, to beat) ========================================================================================
RED = [("f4", 126.5, 131), ("f4", 132, 138), ("b2", 136, 142), ("f3", 140, 142), ("f3", 142, 148), ("b2", 150, 154), ("e2", 152, 156), ("g3", 176, 182)]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
EVENTS = [
    (111, 111, 117.4, 118, (3.95, 0), 1.09, .0, "cut top"),
    (117.45, 118, 122.95, 122.99, (4.6, 0), 1.16, -.010, "hit top"),        # 19...f5
    (126.45, 127, 130.2, 131, (5.15, 4.40), 1.95, .035, "hit"),              # 21...Nf4
    (131, 131, 138, 138, (4.0, 0), 1.08, .0, "cut top"),
    (142, 142, 148, 148, (4.0, 0), 1.09, .0, "cut top"),                    # not played
    (154, 154, 160, 160, (4.0, 0), 1.08, .0, "cut top"),
    (164, 164, 170, 170, (4.0, 0), 1.09, .0, "cut top"),
    (176, 176, 182, 182, (4.35, 0), 1.16, .0, "cut top"),                   # his king falls
]
DRIFT = [(96, 105, .985, 1.015), (111, 118, .985, 1.01), (118, 127, .985, 1.03), (127, 138, .985, 1.015), (138, 142, .985, 1.015), (142, 148, .985, 1.02),
         (148, 154, .985, 1.015), (154, 160, .985, 1.015), (160, 170, .985, 1.02), (170, 182, .985, 1.02)]     # slow push of the whole picture: from, to, zoom, zoom
PUNCH = dict(move=.017, take=.036, key=.09)              # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., key=26.)                # the same in px
BLOWS = [(C1 + 3, 26, .30, .30), (HIT, 46, .95, .45), (GHOST_LAND, 22, .25, .30), (150, 24, .30, .30), (RESIGN, 26, .45, .30), (E1B, 20, .25, .30), (E3, 22, .35, .35)]    # beat, px, light, how long


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {C1, C2, C3, HIT, BACK, JUMP})


def game():
    """the plies on screen in the order of the film, the ghost at its place, and the position after the last real one.
    set = beat on which the board shows the position before this ply (after the ghost and after the jump); until = beat on which a ply is taken off"""
    import chess
    import chess.pgn                                    # not in the environment that renders the 3D pictures
    b, out = (g := chess.pgn.read_game(open(PGN))).board(), []
    real = list(g.mainline_moves())
    assert len(real) == LAST
    sym = lambda q: {s: p.symbol() for s, p in q.piece_map().items()}

    def add(b, m, ply, land, ghost, **kw):
        assert m in b.legal_moves
        n = b.copy()
        n.push(m)
        out.append(dict(ply=ply, san=b.san(m), a=m.from_square, b=m.to_square, piece=b.piece_at(m.from_square).symbol(), cap=m.to_square if b.is_capture(m) else None, rook=None,
                        before=sym(b), after=sym(n), ghost=ghost, check=n.is_check(), king=n.king(n.turn), land=land, **dict(dict(set=None, until=BACK if ghost else JUMP if ply < 92 else 1e9), **kw)))
    for i, m in enumerate(real, 1):
        if i in LAND:
            add(b, m, i, LAND[i], False, set=BACK if i == GHOST_AFTER + 1 else JUMP if i == 92 else None)
        b.push(m)
        if i == GHOST_AFTER:
            add(b, b.parse_san(GHOST), i + 1, GHOST_LAND, True)
    return out, b


if __name__ == "__main__":
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']} {t_of(m['land']):.2f}" for m in game()[0]))
