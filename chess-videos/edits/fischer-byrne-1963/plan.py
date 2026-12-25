"""One film as data: the song grid, the game and the line that was not played, the story, the camera, the light of the room.

The ruler is the song itself: beats of "Stress Relief (sped up)", counted from the entry after its last break (beat 0 = 160.085 s, 0.38842 s a beat)."""
from pathlib import Path

SLUG = NAME = "fischer-byrne-1963"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/fischer-byrne-1963"
PGN = ROOT / "edits/games/rbyrne-fischer-1963.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 40.0, 612.0                         # board: square size, left and top edge on screen

# ======== the song: loud from -48, hush -4..0, entry 0, kick on 4, loudest from 28, last blow of the drums 44 ==============================
SONG, BEAT, HIT = ROOT / "music_in/stress-relief-sped-up.mp3", .38842, .057 + 412 * .38842
B0, B1 = -40, 49.2
T, LEAD = BEAT, .030
SONG_IN = HIT + B0 * BEAT - LEAD
NF = round((B1 - B0) * BEAT * FPS)
DUR = NF / FPS


def t_of(b):
    return LEAD + (b - B0) * T


def b_of(t):
    return B0 + (t - LEAD) / T


def f_of(b):
    return t_of(b) * FPS


# ======== the game: from 12...e5 (ply 24), six plies before the knight goes, one move every beat and a half; 21...Qd7 opens the hush =================================================
LAND = {p: -5.5 - 1.5 * (41 - p) for p in range(24, 42)}
LAND[42] = -4
LINE = "Qf2 Qh3+ Kg1 Re1+ Rxe1 Bxd4 Qxd4 Qg2#".split()       # not played; Fischer's own line, with the capture that allows the mate
LAND.update(dict(zip(range(43, 51), (20, 22, 24, 28, 31, 34, 38, 44))))
_P = sorted(LAND)
LAST_REAL, MATE = _P.index(42), _P.index(50)
STRONG = {30: "key", 34: "take", 36: "take", 46: "key", 48: "check"}                        # plies that hit harder than their kind
RESIGN = 0                                              # his king falls on f1
KING_SQ, FALL_SQ, SPOT_SQ = 6, 5, 51                    # g1 mated, f1 resigns, d7
CROSSES = (5, 7, 13)                                    # f1 h1 f2; h2 is taken by his own pawn
REDS = [(5, RESIGN, 8)]                                 # square, from, to

# ======== scenes =============================================================================================================================
SCENES = [(-99, "hook"), (-32.2, "board"), (8, "next"), (15.4, "board"), (42, "mate"), (45.3, "board")]
SAY, TIP = -36.0, -34.0                                 # the second line of the hook; the king hits the floor
OUT, ON = -3.85, 0                                      # the light goes out, and on again
MARKS, STEP = 45.6, .08                                     # the crosses

# ======== the story ==========================================================================================================================
# a line: (words, x, baseline, size, ink: k = black on white / white on black, r = red)
# "he" and "him" are always Fischer, his opponent is "white"
HOOK = [[("the experts said", 60, 256, 130, "k"), ("fischer was", 60, 414, 180, "k"), ("losing.", 60, 600, 244, "k")],
        [("so why did white", 60, 330, 128, "k"), ("resign?", 60, 572, 286, "r")]]
CAPS = [                                                # first beat, last beat, lines, beats to slide in
    (-31.7, -23.2, [("next door,", 60, 250, 122, "k"), ("two grandmasters", 60, 372, 112, "k"), ("were watching.", 60, 488, 122, "k"), ("new york, 1963. move 12.", 60, 542, 44, "k")], 1.1),
    (-20.6, -14.0, [("he gave away", 60, 330, 150, "k"), ("a knight.", 60, 520, 206, "k")], 1.1),
    (-13.2, -4.5, [("they told", 60, 250, 124, "k"), ("everyone:", 60, 374, 124, "k"), ("he is losing.", 60, 514, 150, "k")], 1.1),
    (1.3, 8.0, [("white", 60, 262, 200, "k"), ("resigned.", 60, 484, 226, "r")], 1.2),
    (15.4, 27.3, [("this is why.", 60, 420, 190, "k")], 1.4)]
SPOT = [("one quiet", 60, 286, 176, "k"), ("queen move.", 60, 450, 164, "r")]
NEXT = [("next door", 60, 300, 176, "k"), ("they still thought", 60, 430, 122, "k"), ("he was losing.", 60, 562, 138, "k")]
STRUCK = [("a rook.", 28, 60, 300, 210), ("a bishop.", 34, 60, 500, 210)]                    # what he gives away, on the beat it is offered: words, beat, x, baseline, size
STRUCK_END = 42.2
TAG = ("not played", 15.6, 51.1, 752, 196, 60)          # words, from, to, x, y, size
MATE_WORD = ("mate.", 52, 496, 392)
SIGN = ("CamefromXegave", 62, 552, 42)                    # under the last word

# ======== the room: black with the light of a door ajar, or white =================================================================================
ROOM = [(-99, "k"), (-28, "w"), (-25, "k"), (-22, "w"), (-13, "k"), (0, "w"), (8, "k"), (28, "w"), (34, "k"), (45.3, "w")]
LOOKERS = -31.4                                           # from here on two shadows stand in the light of the door
GIANTS = []
# camera: (start, arrival, leave, back, [(beat, (file, rank) from Black's left, zoom)], tilt, kind).  hit = arrives with a blow, cut = hard cut in and out,
# ... top = only the board moves, wall and words stand still
EVENTS = [
    (-28, -28, -25, -25, [(-28, (4.0, 3.6), 1.36)], .012, "cut top"),                        # 13...Nxe5 14.Rfd1
    (-23.1, -22.0, -21.5, -20.4, [(-23.1, (2.5, 1.9), 2.15)], .034, "hit"),                  # 15...Nxf2
    (-17.0, -16.0, -15.7, -14.9, [(-17.0, (2.6, 2.2), 1.45)], -.020, "glide top"),           # 17...Nxe3
    (-10.6, -10.6, -7.6, -7.6, [(-10.6, (3.4, 2.4), 1.45)], .0, "cut top"),                  # 19...d4 20.Nxd4
    (0, 0, 8, 8, [(0, (2.5, .9), 1.75)], .0, "cut top"),                         # he resigns
    (27.0, 28.0, 28.7, 30.2, [(27.0, (2.78, 1.0), 1.50)], .0, "hit top"),                     # 23...Re1+
    (33.0, 34.0, 34.7, 36.0, [(33.0, (3.0, 2.6), 1.36)], .0, "hit top"),                     # 24...Bxd4
]
PUNCH = dict(move=.017, take=.032, check=.045, key=.085)                                     # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=9., check=15., key=22.)                                           # the same in px
SLIP = ((TIP, 26), (-22, 24), (0, 44), (28, 40), (44, 48))                                   # the whole picture jumps
FLASH = ((-22, .30, .5), (0, .70, .6), (28, .55, .6), (44, .55, .6))
# dives: (beat of the cut, beats before, beats after); the last one falls into the white king, who stands in the first picture
DIVES = [(-32.2, .7, 1.0), (42, 1.2, .8), (45.3, .4, .45), (49.2, .55, 0)]


def room(b):
    return [c for x, c in ROOM if x <= b][-1]


def scene(b):
    return [s for x, s in SCENES if x <= b][-1]


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({x for x, _ in ROOM} | {e[k] for e in EVENTS if e[6][:3] == "cut" for k in (0, 3)} | {x for x, _ in SCENES} | {8.0})


def game():
    import chess
    import chess.pgn                                    # not in the environment that renders the 3D pictures
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), []
    todo = [g_.san() for g_ in g.mainline()] + LINE
    for i, san in enumerate(todo, 1):
        m = b.parse_san(san)
        assert b.san(m) == san
        p, cap, rook = b.piece_at(m.from_square), m.to_square if b.is_capture(m) else None, None
        if b.is_castling(m):
            r = chess.square_rank(m.from_square)
            rook = (chess.square(7, r), chess.square(5, r)) if chess.square_file(m.to_square) == 6 else (chess.square(0, r), chess.square(3, r))
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        b.push(m)
        if i in LAND:
            out.append(dict(ply=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=rook, before=before, real=i <= 42,
                            after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), king=b.king(b.turn), land=LAND[i]))
    return out, b


if __name__ == "__main__":
    import json
    g, b = game()
    assert b.is_checkmate() and g[LAST_REAL]["san"] == "Qd7"
    json.dump(dict(mate={str(k): v for k, v in g[MATE]["before"].items()}), open(BUILD / "game.json", "w"))
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']} {t_of(m['land']):.2f}" for m in g))
