"""The film as data: measured beats of the song, game, story lines, camera.  One step = one beat; beat 0 = 19.Qxf7."""
import subprocess
from pathlib import Path

import numpy as np

SLUG = NAME = "queen-f7-1959"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/tal-smyslov-1959.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 117.0, 72.0, 600.0                         # board: square size, left and top edge on screen

# ======== the song: Can You Feel My Heart (sped up), from the bass drum that opens the last section to the real end of the song ===============
# 79.45 beats a minute (beats.py): bass drum on the even beats, snare on the odd ones, bars of four beats on 0, 4, 8, ...
# Beat 0 (149.342 s) is the hardest bass drum of the section.  Beat 36 (176.529 s) is the last stroke of the band; after it the song only rings out.
SONG = ROOT / "music_in/can-you-feel-my-heart-sped-up.mp3"
T = BEAT = 60 / 79.45                                   # mean length of a beat
ZERO, SONG_IN, SONG_OUT = 149.342, 149.206, 180.106
t_of = lambda b: ZERO + b * T - SONG_IN                 # seconds of the film
b_of = lambda t: (t + SONG_IN - ZERO) / T
f_of = lambda b: t_of(b) * FPS
NF = round((SONG_OUT - SONG_IN) * FPS)
DUR = NF / FPS
B0, B1, KB = b_of(0), b_of(DUR), 0


def song(sr=48000):
    """the whole song, stereo (the file is AAC in an mp4 box, whatever its name says)"""
    q = subprocess.run(["ffmpeg", "-v", "error", "-i", str(SONG), "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(q, np.float32).reshape(-1, 2).astype(np.float64)


# ======== the game: ply -> beat of its landing (ply 37 = 19.Qxf7); every ply to the last one is shown ==========================================
LAND = {37: 0, 38: 10, 39: 11, 40: 13,                  # 19.Qxf7 Qa1+ 20.Kd2 Rxf7
        41: 16, 42: 17, 43: 18, 44: 20,                 # 21.Nxf7+ Kg8 22.Rxa1 Kxf7
        45: 22, 46: 23, 47: 24, 48: 26,                 # 23.Ne5+ Ke6 24.Nxc6 Ne4+
        49: 28, 50: 29, 51: 32}                         # 25.Ke3 Bb6+ 26.Bd4
JUMP = (999, 999)                                       # nothing is left out
# a line that was not played: why the rook could not take at once; (san, beat); the board goes back to the game on VAR[1]
LINE = [("Rxf7", 4), ("Rxd8+", 5), ("Ng8", 6), ("Nxf7#", 7)]
LINE_AT = 37
VAR = (3, 9)
LOSER = "k"
KEYS = KEY, KEY4, KEY2, KEY3 = 0, 4, 8, 18              # numbers of the plies in game(): the queen, the mate of the line, the knight, the last move
BF, BL, MATE = LAND[41], LAND[51], LINE[-1][1]

# ======== the scenes: one board from the first to the last frame ===========================================================================
SC = 1                                                  # "why?"
# the light goes out but for two pieces: (from, to, beat of the second line, piece that will move, index of its ply, the king, lines)
HUSHES = [(14, BF - .02, 15, "h6", KEY2, "h8", [("the queen is gone.", 60, 352, 118, "k"), ("the knight is not.", 60, 494, 124, "r")]),
          (30, BL - .02, 31, "c3", KEY3, "e6", [("this time he blocks.", 60, 352, 107, "k"), ("and strikes back.", 60, 494, 118, "r")])]
hush = lambda b: next((h for h in HUSHES if h[0] <= b < h[1] + .02), None)
END = 36                                                # the last stroke of the band: "smyslov resigned."
RESIGN = END + .6                                       # his king hits the board

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("he offered his queen", 58, 206, 102, "k"), ("to a former champion.", 58, 330, 97, "k")]
WHY = [("why?", 50, 520, 230, "r")]
HOOK_OUT = 3
NAME_TAG = ("mikhail tal, 22 – bled 1959", 70, 1590, 46, "k")
TAG_OUT = 3
NAME_TAG2 = ("vasily smyslov, world champion 1957–58", 70, 1590, 46, "k")
TAG2 = (9, 14)
CAPS = [                                                # first beat, last beat, lines
    (3, 7, [("take it", 58, 326, 226, "k"), ("and watch.", 54, 522, 196, "r")]),
    (9, 11, [("so smyslov", 58, 330, 176, "k"), ("checks first.", 54, 510, 160, "r")]),
    (11, 14, [("white’s king", 58, 330, 168, "k"), ("blocks his rook.", 56, 490, 128, "r")]),
    (18, 20, [("a queen", 58, 326, 226, "k"), ("for a queen.", 54, 506, 166, "r")]),
    (20, 22, [("a rook", 58, 326, 232, "k"), ("for a knight.", 54, 506, 160, "r")]),
    (22, 24, [("the other knight", 58, 330, 128, "k"), ("joins in.", 54, 522, 230, "r")]),
    (24, 26, [("and takes", 58, 326, 196, "k"), ("a pawn.", 54, 526, 250, "r")]),
    (26, 30, [("black checks.", 58, 330, 150, "k"), ("and checks again.", 58, 484, 113, "r")]),
    (34, END, [("two black pieces", 58, 330, 122, "k"), ("attacked.", 54, 516, 214, "r")])]
HELD = (7, END)                                         # captions that are not thrown out
TAG = [("not played", 118, 1500, 66, "r"), ("19...Rxf7 20.Rxd8+ Ng8 21.Nxf7#", 120, 1552, 46, "k"), ("every defence is mate by move 22", 120, 1598, 42, "k")]
BLOW = [(MATE, "mate.", 44, 430, 330, "r"), (BF, "21.Nxf7+", 44, 430, 220, "r"), (BL, "26.Bd4", 44, 430, 270, "r")]
BLOW_OUT = 2.0
RESIGNED = [("smyslov", 52, 296, 244, "k"), ("resigned.", 50, 500, 236, "r")]
SIGN = ("CamefromXegave", 70, 1590, 44, "k")
SIGN_IN = 38

# ======== red squares: (square, from beat, to beat, strength) ==================================================================================
RED = [("f7", KB, 3, 1),
       ("f7", 4, 9, .72), ("d8", 5, 9, .72), ("h8", MATE, 9, 1),       # the line: the rook leaves the back row, the king is shut in
       ("a1", 10, 13, 1), ("d1", 11, 14, .72), ("d2", 11, 14, 1), ("d8", 11, 14, .72),        # the king stands between the rook and d8
       ("f7", 13, BL, .72), ("a1", 18, 22, .72),          # where the two queens fell
       ("e5", 22, 24, .72), ("c6", 24, 26, 1), ("e4", 26, 28, .72), ("b6", 29, 30, .72),
       ("d4", BL, 34, 1), ("e4", 34, 99, 1), ("b6", 34, 99, 1)]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
F7 = ((5.55, 2.05), 1.75, .03, "hit")                   # the picture of the first frame, and of the last: they meet when the film loops
OPEN = (1.35, 2.0)                                      # the first close-up ends
EVENTS = [
    (B0 - 2, B0 - 1, *OPEN, *F7),                                        # 19.Qxf7
    (*VAR[:1] * 2, *VAR[1:] * 2, (4.0, 0), .80, .0, "cut top"),          # the line that was not played: smaller, room for its label
    (11, 11, 14, 14, (4.0, 0), .96, .0, "cut top"),                     # Kd2 Rxf7
    (BF - .8, BF, 17.4, 18, (5.2, 2.4), 1.60, -.03, "hit"),              # 21.Nxf7+ Kg8
    (22, 22, 24, 24, (4.3, 0), 1.08, .0, "cut top"),                     # Ne5+ Ke6
    (26, 26, 30, 30, (4.0, 0), 1.06, .0, "cut top"),                     # Ne4+ Ke3 Bb6+
    (BL - .8, BL, 33.4, 34, (3.9, 4.2), 1.60, .03, "hit"),               # 26.Bd4
    (39.6, B1, 99, 99.5, *F7),
]
PUSH = [(B0, 3, .99, 1.01), (3, 9, .985, 1.03), (9, 11, .985, 1.02), (11, 14, .985, 1.02), (14, BF, .985, 1.05), (BF, 18, .985, 1.0), (18, 20, .985, 1.015), (20, 22, .99, 1.02),
        (22, 24, .985, 1.015), (24, 26, .985, 1.02), (26, 30, .985, 1.03), (30, BL, .985, 1.05), (BL, 34, .985, 1.0), (34, END, .985, 1.02), (END, 99, .985, 1.02)]
PUNCH = dict(move=.017, take=.036, key=.09)              # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., key=26.)                # the same in px


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {KB, BF, BL, *VAR, *(h[0] for h in HUSHES)})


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
