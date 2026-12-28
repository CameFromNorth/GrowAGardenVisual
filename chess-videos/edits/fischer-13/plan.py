"""One film of the series as data: the song grid, the game, the story lines, the camera, the black and white of the rooms.

Everything is timed on a ruler of steps (one step is about one move); each entry of SONGS ties steps to beats of its song.  Choose with SONG=...
render.py, board.py, shots.py and sound.py read this file and know nothing about the game or the song."""
import bisect
import os
from pathlib import Path

SLUG = "fischer-13"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/fischer-13"
PGN = ROOT / "edits/games/byrne-fischer-1956.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 40.0, 612.0                         # board: square size, left and top edge on screen

# ======== the game: which plies are shown, and on which step they land =====================================================================
FIRST = dict(pg=1, lda=9, sr=10, dc=10)                               # first ply that is shown
LANDINGS = {1 + i: 68 + i for i in range(34)}           # ... 11...Na4 on 89 ... 17.Kf1 on 100, 17...Be6 on 101
LANDINGS.update({35 + i: 103 + i for i in range(12)})   # 18.Bxb6 on the entry of the band ... 23...axb6 on 114
LANDINGS.update({73 + i: 117 + i for i in range(9)})    # 37.Ke1 ... 41.Kc1 on 125
LANDINGS[82] = 127                                      # 41...Rc2 mate
KEY_PLY, HOME_PLY, MATE_PLY, JUMP = 35, 46, 82, 73      # queen taken, end of part one, mate, first ply after the jump
QUEEN_SQ, KING_SQ = 41, 2                               # b6, c1
CROSSES = (1, 3, 9, 11)                                 # b1 d1 b2 d2: where the king cannot go

# ======== the songs: step -> beat of the song =============================================================================================
#   pg    The Perfect Girl    129.02 bpm; no bass from beat -16, back on beat 0 (81.918 s), loudest from 16; after beat 31 the drums thin out: the mate
#   sr    Stress Relief (sped up)   154.47 bpm, the grid of edits/queen-for-king (attacks 28 ms before it), its last part: from beat 364 (first frame), where the drums are back;
#         hush of four beats from 408, entry on 412, kick on 416, loudest from 440, last blow of the drums on 456 (the mate)
#   dc    Discord (Eurobeat remix)    210 bpm, two beats a move, the grid of edits/puppet-king (which plays the first 45.8 s); starts on the entry after its first break
#         (beat 161 of the song), no drums from 219, full again on 225 (18.Bxb6), new part on 289 (the mate)
#   lda   Little Dark Age      97.48 bpm; break from beat -9, full band on beat 0 (224.417 s)
SONGS = dict(
    pg=dict(file="the-perfect-girl.mp3", beat=.46504, zero=81.918,
            grid={63: -43, 65: -41, 66: -39, 67.6: -37.9, 68: -37, 100: -5, 101: -4, 103: 0, 104: 4, 105: 5, 114: 14, 115: 16, 116: 17.6, 117: 19, 118: 20, 124: 26, 125: 28, 127: 31, 129.3: 33.2, 131.62: 37.4, 135: 42}),
    lda=dict(file="little-dark-age.mp3", beat=.61551, zero=224.417,
             grid={71: -33, 73: -31.5, 74: -30, 75.6: -28.9, 76: -28, 100: -4, 101: -3, 103: 0, 104: 2, 114: 12, 115: 13, 116: 13.8, 117: 15, 118: 16, 124: 22, 125: 23, 127: 26, 129.3: 27.6, 131.62: 31, 135: 34.5}),
    sr=dict(file="stress-relief-sped-up.mp3", beat=.38842, zero=.057 + 412 * .38842,
            grid={71: -48, 73: -45.5, 74: -44, 75.6: -41.4, 77: -40, 100: -5.5, 101: -4, 103: 0, 104: 4, 114: 19, 115: 22, 116: 24.5, 117: 27.5, 118: 29, 124: 38, 125: 40, 126: 42.5, 127: 44, 129.3: 46.2, 131.62: 51.2, 135: 57}),
    dc=dict(file="discord-remix-eurobeat-brony.mp3", beat=60 / 210, zero=-.141 + 225 * 60 / 210,
            grid={71: -64, 73: -60.5, 74: -58, 75.6: -55.3, 77: -54, 100: -8, 101: -6, 103: 0, 104: 4, 114: 24, 115: 28, 116: 33, 117: 38, 118: 40, 124: 52, 125: 55.5, 126: 59.8, 127: 64, 129.3: 67.2, 131.62: 74.2, 135: 82}))
V = os.environ.get("SONG", "lda")
S_ = SONGS[V]
SONG, BEAT, HIT = ROOT / "music_in" / S_["file"], S_["beat"], S_["zero"]
_X = sorted(S_["grid"])
_Y = [HIT + S_["grid"][x] * BEAT for x in _X]
B0, B1 = _X[0], _X[-1]
T = (_Y[-1] - _Y[0]) / (B1 - B0)                        # length of a step, roughly
LEAD = .030                                             # the cut starts 30 ms before the beat, so its attack is whole
SONG_IN = _Y[0] - LEAD
NF = round((_Y[-1] - _Y[0]) * FPS)
DUR = NF / FPS


def _lerp(x, X, Y):
    k = min(max(bisect.bisect_right(X, x) - 1, 0), len(X) - 2)
    return Y[k] + (x - X[k]) * (Y[k + 1] - Y[k]) / (X[k + 1] - X[k])


def t_of(b):
    return _lerp(b, _X, _Y) - SONG_IN


def b_of(t):
    return _lerp(t + SONG_IN, _Y, _X)


def f_of(b):
    return t_of(b) * FPS


NAME = SLUG + dict(lda="").get(V, "-" + V)               # name of the finished files
LAND = {p: b for p, b in LANDINGS.items() if p >= FIRST[V]}
_P = sorted(LAND)
TAKEN, HOME, MATE = _P.index(KEY_PLY), _P.index(HOME_PLY), _P.index(MATE_PLY)            # places in the list of shown moves
C1 = _X[3]                                              # first pictures -> board -> mate in 3D -> board -> last picture -> (loop)
SAY, CRASH = _X[1], _X[2]                               # the second line of the hook; the queen hits the floor
C2, C3, C4 = 126.0, 129.3, 131.62
OUT, ON = 101.12, 103                                   # the light goes out, and on again
CARD = (115, 116)                                       # "13 moves later": black, then the board again

# ======== the story ========================================================================================================================
# a line: (words, x, baseline, size, ink: k = black on white / white on black, r = red)
HOOK = [[("he was", 60, 346, 220, "k"), ("13.", 50, 690, 420, "k")], [("he gave away", 60, 338, 168, "k"), ("his queen.", 60, 552, 218, "r")]]
HOOK_B = [("why would a", 66, 256, 166, "k"), ("13-year-old", 66, 410, 166, "k"), ("give up", 66, 566, 166, "k"), ("his queen?", 66, 736, 192, "r")]
WHERE = "new york, 1956" if FIRST[V] == 1 else "new york, 1956. move %d." % ((FIRST[V] + 1) // 2)
CAPS = [                                                # first step, last step, lines, steps to slide in
    (C1 + 1.0, C1 + 9.0, [("the man across", 60, 322, 146, "k"), ("was twice his age.", 60, 456, 124, "k"), (WHERE, 60, 532, 50, "k")], .9),
    (118.05, 125.75, [("a queen for", 60, 296, 176, "k"), ("a rook, two bishops", 60, 416, 110, "k"), ("and a pawn.", 60, 522, 130, "k")], .9)]
LEFT = [("he left", 60, 286, 176, "k"), ("his queen", 60, 436, 176, "r"), ("right here.", 60, 536, 106, "k")]
STRUCK = [(104, 60, 262), (106, 560, 262), (108, 60, 396), (110, 560, 396), (112, 60, 530)]                  # one word per check: step, x, baseline
STRUCK_WORD, STRUCK_SIZE, STRUCK_END = "check.", 154, 113.85
LATER = [("13", 60, 390, 320, "k"), ("moves later", 60, 534, 160, "k")]
MATE_WORD = ("mate.", 52, 496, 392)
END = [("they called it", 60, 330, 138, "k"), ("the game", 60, 520, 210, "k"), ("of the century.", 60, 678, 146, "k")]
SIGN = [("CamefromXegave", 64, 768, 46, "k")]

# ======== the room: white or black, changed on the beat =====================================================================================
ROOM = [(0, "w"), (77 if V == "pg" else 85, "k"), (83 if V == "pg" else 89, "w"), (89 if V == "pg" else 90.9, "k"), (93, "w"), (97, "k"), (103, "w"),
        (104, "k"), (106, "w"), (108, "k"), (110, "w"), (112, "k"), (114, "w"), (115, "k")]
if V != "pg":
    ROOM = [(0, "w"), (85, "k"), (89, "w"), (93, "k"), (97, "w"), (99, "k")] + ROOM[6:]
# giants behind the board: (kind, colour, rises from step, sinks back on step, x, px per unit)
GIANTS = [("queen", "white", 80.6, 82.6, 860, 288), ("knight", "black", 86.9, 88.2, 850, 430), ("queen", "black", 94.1, 95.8, 872, 288)]
if V != "pg":
    GIANTS = [("queen", "white", 86.65, 87.9, 860, 288), ("queen", "white", 94.6, 95.9, 860, 288)]
# camera: (start, arrival, leave, back, [(step, (file, rank) from Black's left, zoom)], tilt, kind).  hit = arrives with a blow, cut = hard cut in and out,
# ... top = only the board moves, wall and words stand still
EVENTS = [
    (77, 77, 81, 81, [(77, (4.9, 3.5), 1.42)], .012, "cut"),                                 # 5...d5 6.Qb3 dxc4 7.Qxc4
    (84.6, 84.6, 86.6, 86.6, [(84.6, (5.2, 4.4), 1.50)], -.014, "cut"),                      # 9...Nb6 10.Qc5
    (88.3, 89.0, 89.45, 90.0, [(88.3, (6.5, 3.35), 2.20)], -.030, "hit"),                    # 11...Na4
    (90.5, 90.5, 92.55, 92.55, [(90.5, (5.75, 2.5), 1.75)], .016, "cut"),                    # 12.Qa3 Nxc3 13.bxc3
    (92.55, 93.0, 93.3, 93.9, [(92.55, (3.5, 3.3), 1.80)], .026, "hit"),                     # 13...Nxe4
    (96.4, 97.0, 97.3, 97.95, [(96.4, (5.4, 2.4), 1.90)], -.026, "hit"),                     # 15...Nxc3
    (102.5, 103.0, 103.3, 103.85, [(102.5, (6.3, 5.0), 2.05)], .040, "hit"),                 # 18.Bxb6: she is gone
    (106, 106, 108, 108, [(106, (3.05, 1.2), 1.32)], .0, "cut top"),
    (110, 110, 112, 112, [(110, (3.05, 1.2), 1.32)], .0, "cut top"),
    (113.4, 114.0, 114.25, 114.8, [(113.4, (6.4, 5.4), 1.55)], -.030, "hit"),                # 23...axb6
    (120, 120, 124, 124, [(120, (4.75, 1.2), 1.26)], .0, "cut top"),                         # the king hunt
]
if V != "pg":
    EVENTS = [e for e in EVENTS if e[0] > 84]
PUNCH = dict(move=.017, take=.032, check=.045, key=.085)                                     # how hard the picture jumps on a landing
SHAKE = dict(move=5., take=9., check=15., key=22.)                                           # the same in px


def room(b):
    return [c for x, c in ROOM if x <= b][-1]


def cuts():
    """steps on which the picture jumps: no motion blur across them"""
    return sorted({x for x, _ in ROOM} | {e[k] for e in EVENTS if e[6][:3] == "cut" for k in (0, 3)} | {C1, C2, C3, C4})


def game():
    import chess
    import chess.pgn                                    # not in the environment that renders the 3D pictures
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), []
    for i, m in enumerate(g.mainline_moves(), 1):
        assert m in b.legal_moves
        p, cap, rook = b.piece_at(m.from_square), None, None
        if b.is_en_passant(m):
            cap = chess.square(chess.square_file(m.to_square), chess.square_rank(m.from_square))
        elif b.is_capture(m):
            cap = m.to_square
        if b.is_castling(m):
            r = chess.square_rank(m.from_square)
            rook = (chess.square(7, r), chess.square(5, r)) if chess.square_file(m.to_square) == 6 else (chess.square(0, r), chess.square(3, r))
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san = b.san(m)
        b.push(m)
        if i == JUMP - 1:
            jump = (m.from_square, m.to_square)         # the last move that was skipped
        if i in LAND:
            out.append(dict(ply=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=rook, before=before,
                            after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), king=b.king(b.turn), land=LAND[i], jump=jump if i == JUMP else None))
    return out, b


if __name__ == "__main__":
    import json
    g, b = game()
    assert [g[k]["ply"] for k in (TAKEN, HOME, MATE)] == [KEY_PLY, HOME_PLY, MATE_PLY]
    json.dump(dict(mate={str(k): v for k, v in g[MATE]["before"].items()}), open(BUILD / "game.json", "w"))
    print("%s: %.3f s, %d frames, song from %.3f to %.3f" % (V, DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']} {t_of(m['land']):.2f}" for m in g))
