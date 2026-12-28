"""The film as data: measured beats of the song, game, story lines, camera.  Built like king-hunt-2007-b.  Beats are eighths of the song (0.333 s); the main beat is every odd one."""
import subprocess
from pathlib import Path

import numpy as np

SLUG = NAME = "king-walk-1991"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/short-timman-1991.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 117.0, 72.0, 600.0                         # board: square size, left and top edge on screen

# ======== the song: High Hopes (sped up), its real end; about 180.4 eighths a minute, played by hand, so the beats are a measured table (beats.py) ===========
# Seconds of the song, beats 38, 39, ...   Odd beats are the main beat, 41 + 8n the first of a bar.  57-65: the bass drum is out; 65 (151.755 s) it comes back, the
# strongest blow of the stretch.  118 (169.363 s) is the last strong stroke, 121 (170.366 s) the last chord; it rings out and is gone at 172 s.
SONG = ROOT / "music_in/high-hopes-sped-up.mp3"         # (an AAC file in spite of its name)
FIRST = 38
BEATS = np.array([
    142.770, 143.094, 143.420, 143.756, 144.089, 144.425, 144.763, 145.106, 145.435, 145.760, 146.095, 146.425, 146.764, 147.107,
    147.434, 147.773, 148.095, 148.414, 148.744, 149.069, 149.416, 149.754, 150.095, 150.433, 150.750, 151.093, 151.432, 151.755,
    152.078, 152.415, 152.734, 153.061, 153.415, 153.759, 154.100, 154.425, 154.754, 155.082, 155.416, 155.741, 156.077, 156.415,
    156.742, 157.084, 157.420, 157.751, 158.072, 158.396, 158.739, 159.054, 159.367, 159.698, 160.058, 160.399, 160.734, 161.067,
    161.400, 161.729, 162.053, 162.397, 162.734, 163.077, 163.412, 163.743, 164.082, 164.401, 164.728, 165.059, 165.393, 165.727,
    166.054, 166.395, 166.719, 167.051, 167.384, 167.708, 168.048, 168.380, 168.705, 169.028, 169.363, 169.718, 170.042, 170.366])
BEATS = np.concatenate([BEATS, BEATS[-1] + .3328 * np.arange(1, 13)])      # only the clock of the last chord
B0, B1 = 40, 125.75
LEAD = .030
_i = np.arange(len(BEATS)) + FIRST
SONG_IN = float(np.interp(B0, _i, BEATS)) - LEAD
T = BEAT = .3328                                        # mean length of a beat
t_of = lambda b: float(np.interp(b, _i, BEATS)) - SONG_IN                # seconds of the film
b_of = lambda t: float(np.interp(t + SONG_IN, BEATS, _i))
f_of = lambda b: t_of(b) * FPS
NF = round(t_of(B1) * FPS)
DUR = NF / FPS


def song():
    """the whole song at 48 kHz, samples x 2"""
    q = subprocess.run(["ffmpeg", "-v", "error", "-i", str(SONG), "-ar", "48000", "-ac", "2", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(q, np.float32).reshape(-1, 2).astype(np.float64)


# ======== the game: ply -> beat of its landing (ply 61 = 31.Kh2) ===========================================================================
LAND = {61: 41, 62: 45, 63: 47, 64: 51, 65: 53, 66: 57, 67: 65}          # 31.Kh2 Rc8 32.Kg3 Rce8 33.Kf4 Bc8 34.Kg5
# (beat 93 is left out: no clear stroke there)
# two lines that were not played, shown from the final position and marked as such: (from beat, to beat, [(san, beat)], small print)
LINES = [
    (75, 87, [("Bxd7", 77), ("Kh6", 79), ("Qxf3", 81), ("Qg7#", 83)],
     [("not played", 118, 1500, 66, "r"), ("34...Bxd7 35.Kh6 Qxf3 36.Qg7#", 120, 1552, 48, "k")]),
    (87, 118, [("Kh7", 89), ("Rxf7+", 91), ("Rxf7", 95), ("Qxf7+", 97), ("Kh8", 99), ("Kh6", 101), ("Qd7", 105), ("Rxd7", 107), ("Bxd7", 109), ("Qg7#", 113)],
     [("not played", 118, 1500, 66, "r"), ("34...Kh7 35.Rxf7+ Rxf7 36.Qxf7+ Kh8", 120, 1550, 45, "k"), ("37.Kh6 Qd7 38.Rxd7 Bxd7 39.Qg7#", 120, 1596, 45, "k")])]
LINE_AT = 67
LOSER = "k"
KEY, KEY2 = 0, 6                                        # places in the list of moves: the first step, the last step; then the two mates
KEYS = (KEY, KEY2, 10, 20)
KB, BF, MATE1, MATE = LAND[61], LAND[67], 83, 113

# ======== the scenes: one board from the first to the last frame ===========================================================================
SC = 43                                                 # "why?"
# the light goes out but for two pieces: (from, to, beat of the second line, piece that will move, index of its ply, the other piece, lines)
HUSHES = [(59, BF - .02, 61, "f4", KEY2, "d7", [("he leaves it there.", 60, 352, 112, "k"), ("he takes one more step.", 60, 490, 91, "r")])]
hush = lambda b: next((h for h in HUSHES if h[0] <= b < h[1] + .02), None)
END = 118                                               # the last strong stroke: back to the game, "black resigned."
RESIGN = 121                                            # his king hits the board on the last chord

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, colour: k = white, r = red)
HOOK = [("his king", 58, 224, 140, "k"), ("left the castle.", 58, 362, 134, "k")]
WHY = [("why?", 50, 545, 226, "r")]
HOOK_OUT = 47
NAME_TAG = ("nigel short – tilburg 1991", 70, 1590, 46, "k")
TAG_OUT = 51
CAPS = [                                                # first beat, last beat, lines
    (47, 51, [("watch", 58, 326, 226, "k"), ("where he goes.", 58, 498, 138, "r")]),
    (51, 55, [("both queens", 58, 336, 164, "k"), ("are still on.", 56, 508, 166, "r")]),
    (55, 59, [("black attacks", 58, 336, 150, "k"), ("his rook.", 54, 520, 226, "r")]),
    (69, 75, [("he wants h6.", 58, 336, 160, "k"), ("then mate on g7.", 58, 498, 122, "r")]),
    (75, 87, [("take his rook?", 58, 330, 142, "k"), ("mate in two.", 56, 508, 166, "r")]),
    (87, 101, [("stand in his way?", 58, 330, 117, "k"), ("mate in five.", 56, 508, 162, "r")]),
    (101, 109, [("18 ways", 58, 336, 224, "k"), ("to answer Kg5.", 58, 502, 128, "r")]),
    (109, END, [("all of them", 58, 330, 182, "k"), ("end in mate.", 56, 508, 162, "r")])]
HELD = (END,)                                           # captions that are not thrown out
BLOW = [(BF, "34.Kg5!", 44, 430, 256, "r")]
BLOW_OUT = 3.95
RESIGNED = [("black", 52, 312, 256, "k"), ("resigned.", 50, 518, 236, "r")]
SIGN = ("CamefromXegave", 70, 1590, 44, "k")
SIGN_IN = 119

# ======== red squares: (square, from beat, to beat, strength): the walk of the king, step by step =============================================
STEPS = [("g1", 41), ("h2", 41), ("g3", 47), ("f4", 53), ("g5", 65)]
RED = [("h2", KB, 45, 1), ("g5", BF, 69, 1)] + [(q, b, 999, .72) for q, b in STEPS] + [
    ("h6", 71, 75, 1), ("g7", 73, 75, 1), ("h6", 79, 87, .72), ("g7", MATE1, 87, 1), ("h6", 101, END, .72), ("g7", MATE, END, 1)]
# ======== camera: (start, arrival, leave, back, (file, rank) from the top left, zoom, tilt, kind) ==========================================
#   hit = arrives with a blow; cut = hard cut in and out; top = only the board moves, wall and words stand still
H2 = ((5.9, 6.0), 1.70, .03, "hit")                     # the picture of the first frame, and of the last: they meet when the film loops
EVENTS = [
    (B0 - 3, B0 - 2, 43.2, 44.8, *H2),                                   # 31.Kh2
    (51, 51, 55, 55, (4.5, 0), 1.12, .0, "cut top"),                     # 32...Rce8 33.Kf4
    (BF - 1.4, BF, 68.6, 70.4, (4.7, 2.6), 1.50, -.03, "hit"),           # 34.Kg5
    (75, 75, 87, 87, (4.0, 0), .80, .0, "cut top"),                      # the lines that were not played: smaller, room for their labels
    (87, 87, END, END, (4.0, 0), .80, .0, "cut top"),
    (122.6, B1, 999, 999.5, *H2),
]
PUSH = [(B0, 51, .99, 1.01), (51, 55, .985, 1.015), (55, 59, .985, 1.015), (59, BF, .985, 1.05), (BF, 75, .985, 1.01), (END, 145, .985, 1.02)]
PUNCH = dict(move=.017, take=.036, key=.09)              # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=10., key=26.)                # the same in px


def cuts():
    """beats on which the picture jumps: no motion blur across them"""
    return sorted({e[k] for e in EVENTS if e[7][:3] == "cut" for k in (0, 3)} | {KB, BF, 59, END})


def game():
    """the plies on the board, in order; var = beat on which a line that was not played is taken back, None in the game"""
    import chess
    import chess.pgn

    def ply(b, m, i, land, var=None):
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
            for _, end, line, _ in LINES:
                v = b.copy()
                for n, (san, land) in enumerate(line, 1):
                    out.append(ply(v, v.parse_san(san), i + n, land, end))
                    assert out[-1]["san"] == san
                assert v.is_checkmate()
    return out, b


def label(m):
    return "%d%s%s%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"], " (not played)" if m["var"] else "")


if __name__ == "__main__":
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{label(m)} {t_of(m['land']):.2f}" for m in game()[0]))
