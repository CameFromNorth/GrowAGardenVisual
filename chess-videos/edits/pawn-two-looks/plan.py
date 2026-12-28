"""The film as data: song grid, game, story lines, camera, light.  Everything is timed in beats of the song (180.4 bpm); one ply every two beats."""
import math
from pathlib import Path

SLUG = NAME = "pawn-two-looks"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/pawn-two-looks"
PGN = ROOT / "edits/games/charousek-wollner-1893.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 120.0, 60.0, 632.0                         # board: square size, left and top edge on screen

# ---- song -----------------------------------------------------------------------------------------------------------------
SONG = ROOT / "music_in/high-hopes-sped-up.mp3"
BEAT, ZERO = 60 / 180.4, .073                           # beat k at ZERO + k * BEAT; the bass chorus enters on beat 96 (32.00 s)
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
B0, B1 = 15, 126                                        # first and last beat of the film
SONG_IN = ZERO + B0 * BEAT - LEAD
NF = round((B1 - B0) * BEAT * FPS)
DUR = NF / FPS
t_of = lambda b: ZERO + b * BEAT - SONG_IN
b_of = lambda t: (t + SONG_IN - ZERO) / BEAT
f_of = lambda b: t_of(b) * FPS

# ---- game: beat on which every ply lands --------------------------------------------------------------------------------------
LAND = {n: 24 + 2 * n for n in range(1, 33)}            # 1.e4 on 26 ... 16...Nc6 on 88
LAND.update({33: 90, 34: 93, 35: 96, 36: 103, 37: 108}) # the queen gives herself up | 18.fxe8=Q+ on the entry of the bass | she is taken | mate
PROMO, TAKEN, MATE = 34, 35, 36                         # places in the list of moves
C1, CROWN0, CROWN1, C4 = 23.4, 97.8, 102.2, 120.0       # hall -> board -> the golden queen -> board -> hall
TRACK = {"e2": 25.6, "e3": 26, "e4": 26, "e5": 62, "e6": 66, "f7": 70, "e8": 96}        # the squares he has crossed or stood on turn to gold

# ---- story: (from, to, [(words, size, baseline, gold?, beat on which they come)]) -------------------------------------------------
CAPS = [
    (14.9, 19, [("nobody looked", 134, 288, 0, 14.4), ("at him.", 134, 424, 0, 14.4)]),
    (19, 23.15, [("he was only", 134, 288, 0, 18.95), ("a pawn.", 134, 424, 0, 18.95)]),
    (26, 40, [("one move.", 128, 330, 1, 26), ("then he waited.", 112, 470, 0, 29)]),
    (44, 61.8, [("the others fought", 104, 330, 0, 44), ("and fell.", 128, 470, 0, 56.8)]),
    (62, 75, [("in three steps", 118, 330, 1, 62), ("he took a rook.", 118, 470, 0, 70)]),
    (77, 88.6, [("one step from the end,", 88, 330, 1, 77), ("he had to stop.", 118, 470, 0, 79)]),
    (90, 95.8, [("the queen gave her life", 86, 330, 0, 90), ("to let him through.", 100, 460, 1, 91)]),
    (97.9, 102.1, [("he became", 128, 290, 0, 97.8), ("a queen.", 168, 460, 0, 97.8)]),
    (103, 107.7, [("for one move.", 136, 420, 0, 103)]),
    (108, 118.8, [("mate.", 190, 316, 1, 108), ("through the door", 92, 430, 0, 111), ("he left open.", 92, 530, 0, 111.6)]),
]
SIGN = ("CamefromXegave", 46, 340, 120.6)

# ---- camera: (beat, world x, y, zoom, screen x, y).  y = BY on both sides: the upper edge of the board stands still, the words stay free ----------
_c = lambda s: (BX + (ord(s[0]) - 96.5) * SQ, BY + (8.5 - int(s[1])) * SQ)
FULL = (540, BY, 1.0, 540, BY)
CAM = [(23.4, *_c("e2"), 3.0, 540, 1130), (26, *FULL), (34, 540, BY, 1.03, 540, BY), (41.4, 540, BY, 1.03, 540, BY), (42, 560, BY, 1.20, 540, BY), (47.4, 560, BY, 1.24, 540, BY), (48, *FULL), (56, 550, BY, 1.03, 545, BY), (58, 600, BY, 1.10, 566, BY), (60.4, 600, BY, 1.10, 566, BY), (62, 600, BY, 1.34, 540, BY),
       (72, 612, BY, 1.42, 540, BY), (75, *FULL), (88.4, *FULL), (90, 640, BY, 1.36, 540, BY), (94, 640, BY, 1.42, 540, BY), (96, 610, BY, 1.60, 540, BY),
       (97, 610, BY, 1.64, 540, BY), (97.8, *_c("e8"), 8.0, 540, 960),
       (102.2, *_c("e8"), 4.0, 540, 1000), (103, 610, BY, 1.60, 540, BY), (104.6, 610, BY, 1.60, 540, BY), (107, *FULL), (109, *FULL), (118.6, 600, BY, 1.10, 552, BY), (120, *_c("f7"), 9.0, 540, 1130)]
PUNCH = dict(move=.010, take=.020, check=.026, key=.075, mate=.05)          # how hard the picture jumps on a landing
SHAKE = dict(move=2.5, take=6., check=8., key=24., mate=20.)

# ---- light: (beat, moon, his own light) -------------------------------------------------------------------------------------------
LIGHT = [(23.4, .20, .85), (25.2, .20, 1.0), (26, 1.0, 1.15), (29, .95, 1.0), (57, .95, 1.0), (61, .85, 1.15), (62, .95, 1.5), (72, .95, 1.5), (76, .95, 1.1), (88, .95, 1.1), (90, .88, 1.3), (93.2, .76, 1.4),
         (94.6, .17, 1.7), (95.9, .11, 2.0), (96, 1.0, 3.2), (97.8, .9, 2.4), (102.2, .70, 2.4), (103, .64, 2.0), (103.8, .64, .0), (107.6, .70, .0), (108, 1.12, .0), (120, .95, .0)]


def kind(m, i):
    return "key" if i == PROMO else "mate" if i == MATE else "check" if m["check"] else "take" if m["cap"] is not None else "move"


def at(keys, b, ease=lambda u: u):
    if b <= keys[0][0]:
        return keys[0][1:]
    for p, q in zip(keys, keys[1:]):
        if p[0] <= b < q[0]:
            u = ease((b - p[0]) / (q[0] - p[0]))
            return tuple(x + (y - x) * u for x, y in zip(p[1:], q[1:]))
    return keys[-1][1:]


def game():
    import chess
    import chess.pgn
    g = chess.pgn.read_game(open(PGN))
    b, out, him = g.board(), [], chess.E2
    for i, m in enumerate(g.mainline_moves(), 1):
        assert m in b.legal_moves
        cap = m.to_square if b.is_capture(m) else None
        rook = None
        if b.is_castling(m):
            r = chess.square_rank(m.from_square)
            rook = (chess.square(7, r), chess.square(5, r)) if chess.square_file(m.to_square) == 6 else (chess.square(0, r), chess.square(3, r))
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        p, san, h0 = b.piece_at(m.from_square), b.san(m), him
        b.push(m)
        him = m.to_square if m.from_square == him else None if m.to_square == him else him
        out.append(dict(ply=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=rook, before=before, after={s: q.symbol() for s, q in b.piece_map().items()},
                        check=b.is_check(), king=b.king(b.turn), land=LAND[i], him0=h0, him=him))
    return out, b


if __name__ == "__main__":
    g, b = game()
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']} {t_of(m['land']):.2f}" for m in g))
