"""The film as data: measured beats of the song, game, story lines, camera.  One step = two beats of the song (0.777 s, the bass drum); step 0 = 15...Bc5."""
from pathlib import Path

SLUG = NAME = "three-gifts-2013"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/aronian-anand-2013.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 117.0, 72.0, 600.0                         # board: square size, left and top edge on screen

# ======== the song: Stress Relief (sped up), to the real end of the file; 154.5 beats a minute ==============================================
# beats.py: the bass drum of beat k of the song is at .057 + k * .38842 s (k even), no drift.  Step b of the film = beat 392 + 2 b.
# The band stops twice for four beats: steps 4 to 6 and 8 to 10; it is back on 6 and 10.  Last bass drum strokes on 34 and 36, the band stops on 38 and rings out; the file ends at 183.136 s.
SONG = ROOT / "music_in/stress-relief-sped-up.mp3"
SONG_BEAT, ZERO, K0 = .38842, .057, 392
T = BEAT = 2 * SONG_BEAT                                # length of a step
B0, B1, KB = -.18, 39.64, 0
SONG_IN = ZERO + (K0 + 2 * B0) * SONG_BEAT
t_of = lambda b: (b - B0) * T                           # seconds of the film
b_of = lambda t: t / T + B0
f_of = lambda b: t_of(b) * FPS
NF = round(t_of(B1) * FPS)
DUR = NF / FPS

# ======== the game: ply -> step of its landing (ply 30 = 15...Bc5) =========================================================================
LAND = {30: 0, 31: 2, 32: 6,                                                  # 15...Bc5 16.Be2 Nde5
        33: 10, 34: 11, 35: 12, 36: 13, 37: 14,                               # 17.Bxg4 Bxd4+ 18.Kh1 Nxg4 19.Nxf8
        38: 16, 39: 17, 40: 18, 41: 19, 42: 20,                               # 19...f5 20.Ng6 Qf6 21.h3 Qxg6
        43: 21, 44: 22, 45: 23, 46: 27}                                       # 22.Qe2 Qh5 23.Qd3 Be3
JUMP = (0, 99)                                          # nothing is left out
# a line that was not played, shown on the board after the last move and marked as such; (san, step); the board goes back to the game on VAR[1]
LINE = [("Bxe3", 31), ("Qxh3+", 32), ("Kg1", 33), ("Qh2#", 34)]
LINE_AT = 46
VAR = (30, 36)
LOSER = "K"
_n = sorted(LAND)
KEY, KEY2, KEY3, KEY4 = _n.index(30), _n.index(32), _n.index(46), len(_n) + 3    # first offer, second offer, last move, the mate of the line
KEYS = (KEY, KEY2, KEY3, KEY4)
BF, BL, MATE = LAND[32], LAND[46], LINE[-1][1]

# ======== the scenes: one board from the first to the last frame ===========================================================================
SC = .5                                                 # "why?"
# the light goes out but for two pieces: (from, to, step of the second line, piece that will move, index of its ply, the other square, lines)
HUSHES = [(4, BF - .02, 5, "d7", KEY2, "c5", [("white left it alone.", 60, 352, 108, "k"), ("so he offered a knight.", 60, 494, 88, "r")]),
          (25, BL - .02, 26, "d4", KEY3, "h1", [("he is behind on material.", 60, 352, 82, "k"), ("he offers one more.", 60, 494, 106, "r")])]
hush = lambda b: next((h for h in HUSHES if h[0] <= b < h[1] + .02), None)
COUNT = [("c5", 8), ("e5", 8.5), ("g4", 9), ("f8", 9.5)]    # four pieces that can be taken, lit one by one on the beat
END = 36                                                # back to the game, "white resigned."
RESIGN = 38                                             # his king hits the board as the band stops

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("he put a bishop", 58, 206, 126, "k"), ("where a pawn can take it.", 58, 332, 83, "k")]
WHY = [("why?", 50, 520, 214, "r")]
HOOK_OUT = 2.5
NAME_TAG = ("viswanathan anand – wijk aan zee 2013", 70, 1590, 46, "k")
TAG_OUT = 5
CAPS = [                                                # first step, last step, lines
    (2.5, 4, [("watch", 58, 326, 226, "k"), ("what he offers.", 58, 496, 134, "r")]),
    (8, 10, [("four black pieces", 58, 330, 118, "k"), ("can be taken.", 58, 494, 148, "r")]),
    (10, 12, [("white can take", 58, 330, 146, "k"), ("one at a time.", 58, 494, 146, "r")]),
    (12, 14, [("black took", 58, 336, 178, "k"), ("one back.", 54, 516, 206, "r")]),
    (14, 16, [("white took", 58, 336, 178, "k"), ("a rook too.", 54, 512, 184, "r")]),
    (16, 18, [("black did not", 58, 336, 158, "k"), ("take back.", 54, 516, 194, "r")]),
    (18, 20, [("he let it", 58, 330, 226, "k"), ("wait.", 54, 520, 260, "r")]),
    (20, 22, [("then he", 58, 330, 226, "k"), ("took it.", 54, 520, 260, "r")]),
    (22, 25, [("four black pieces", 58, 330, 118, "k"), ("aim at one king.", 58, 492, 124, "r")]),
    (29, 32, [("if white’s bishop", 58, 330, 128, "k"), ("takes it:", 54, 520, 232, "r")]),
    (32, 34, [("the g-pawn", 58, 336, 174, "k"), ("is pinned.", 54, 516, 204, "r")]),
    (34, END, [("mate.", 50, 480, 300, "r")])]
HELD = (END,)                                           # captions that are not thrown out
TAG = [("not played", 118, 1500, 66, "r"), ("24.Bxe3 Qxh3+ 25.Kg1 Qh2#", 120, 1552, 48, "k"), ("every other move loses too", 120, 1598, 42, "k")]
BLOW = [(BF, "16...Nde5!!", 44, 430, 190, "r"), (BL, "23...Be3!", 44, 430, 224, "r")]
BLOW_OUT = 2.0
RESIGNED = [("white", 52, 290, 256, "k"), ("resigned.", 50, 500, 236, "r")]
SIGN = ("CamefromXegave", 70, 1590, 44, "k")
SIGN_IN = 37

# ======== red squares: (square, from step, to step, strength) ===============================================================================
AIM = [("h3", 22), ("h2", 22.5), ("g1", 23), ("g2", 23.5)]      # queen h5, knight g4, bishop d4, bishop b7: the squares round the king they look at
PIN = ("b7", "c6", "d5", "e4", "f3", "g2")
RED = ([("c5", KB, 1, 1), ("c5", KB, 8, .72), ("e5", BF, 7, 1), ("e5", BF, 8.5, .72)] + [(q, b, 10, 1) for q, b in COUNT] + [(q, b, 22, .60) for q, b in COUNT]
       + [(q, b, 30, .72) for q, b in AIM] + [("e3", BL, 32, 1)] + [(q, 32, 34, .85) for q in PIN] + [("g1", MATE, END - .1, 1), ("h2", MATE, END - .1, .72)]
       + [(q, END, 38.7, .72) for q in ("c5", "e5", "e3")])     # the three offers
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
C5 = ((2.75, 3.35), 1.75, .03, "hit")                   # the picture of the first frame, and of the last: they meet when the film loops
OPEN = (1.0, 1.65)                                      # the first close-up ends
EVENTS = [
    (B0 - 2, B0 - 1, *OPEN, *C5),                                        # 15...Bc5
    (BF - .8, BF, 7.35, 7.95, (4.2, 3.3), 1.60, -.03, "hit"),            # 16...Nde5
    (12, 12, 16, 16, (4.3, 0), 1.10, .0, "cut top"),                     # Kh1 Nxg4 Nxf8
    (18, 18, 20, 20, (4.2, 0), 1.10, .0, "cut top"),                     # Qf6 h3
    (22, 22, 25, 25, (4.4, 0), 1.10, .0, "cut top"),                     # Qh5 Qd3
    (BL - .8, BL, 28.4, 28.95, (5.3, 5.5), 1.60, .03, "hit"),            # 23...Be3
    (*(VAR[0],) * 2, END, END, (4.0, 0), .80, .0, "cut top"),            # the line that was not played: smaller, room for its label
    (38.55, B1, 99, 99.5, *C5),
]
PUSH = [(B0, 4, .99, 1.01), (4, BF, .985, 1.05), (BF, 10, .985, 1.02), (10, 12, .985, 1.015), (12, 16, .985, 1.015), (16, 18, .985, 1.015), (18, 20, .985, 1.015),
        (20, 22, .985, 1.015), (22, 25, .985, 1.015), (25, BL, .985, 1.05), (BL, 30, .985, 1.0), (30, 34, .99, 1.01), (34, END, 1.0, 1.02), (END, 99, .985, 1.02)]
PUNCH = dict(move=.017, take=.036, key=.09)              # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., key=26.)                # the same in px


def cuts():
    """steps on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {KB, BF, BL, *[h[0] for h in HUSHES], *VAR})


def game():
    """the plies on the board, in order; the line that was not played stands in between with var=True"""
    import chess
    import chess.pgn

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
