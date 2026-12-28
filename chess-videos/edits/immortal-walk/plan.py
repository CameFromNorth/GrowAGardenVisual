"""The film as data.  One step = one beat of the song (0.85813 s, measured with beats.py); beat 0 = the first beat of the first chorus = frame 1."""
from pathlib import Path

SLUG = NAME = "immortal-walk"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits" / SLUG
PGN = ROOT / "edits/games/anderssen-kieseritzky-1851.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 122.0, 52.0, 612.0                         # flat board: square size, left and top edge

# ======== the song: Snowman, first chorus, 40.970 to 87.970 s ================================================================================
# kick on the even beats, clap on the odd ones, no drift: 54 measured hits fit 41.000 + 0.85813 n with at most 16 ms error (two kicks are syncopated).
#   beat  0  41.00  the chorus comes in                       beat 16  54.7   second half of the chorus ("below zero")
#   beat 36  71.9   the voice stops, the drums thin out       beat 40  75.33  the voice comes back
#   beat 48  82.20  last sung word is over; one full hit, then only single hits that ring out (49, 50, 51, 52, 53, 54)
#   beat 54  87.35  the last hit; it rings down to -32 dB; the next verse begins with a bass note at 88.00, the voice follows at 88.14
SONG, BEAT, HIT, LEAD = ROOT / "music_in/snowman-sia.mp3", .85813, 41.000, .030
SONG_IN, SONG_OUT = HIT - LEAD, 87.970                 # a bass note of the next verse starts at 88.00
NF = round((SONG_OUT - SONG_IN) * FPS)
DUR = NF / FPS
B0, B1 = -LEAD / BEAT, (DUR - LEAD) / BEAT
t_of = lambda b: b * BEAT + LEAD
b_of = lambda t: (t - LEAD) / BEAT
f_of = lambda b: t_of(b) * FPS

# ======== the game: ply -> beat of its landing: 10.g4 to 21...Kd8 without a gap, one move a beat ============================================
LAND = {n: n - 7 for n in range(19, 43)}                # 12 .. 35
EARLY = {8: -.075, 42: -.073}                           # seconds: these two kicks are played ahead of the beat in the song itself (beats.py)
HITB = lambda b: b + EARLY.get(b, 0) / BEAT             # the beat as it is played
LAND.update({43: 40, 44: HITB(42), 45: 48})                   # 22.Qf6+ (her three steps land on 38, 39, 40), 22...Nxf6, 23.Be7#
GIVEN = {22: "a bishop.", 36: "a rook.", 38: "the other rook.", 44: "the queen."}       # the ply on which White's piece is taken
BRILLIANT = {35: "d6"}                                  # 18.Bd6: he leaves both rooks to be taken

# ======== the shots ==========================================================================================================================
SHOTS = [   # name, from beat, to beat, kind, what
    ("walk", 0, 11, "3D", "the queen alone, from the front and slightly below; one square a beat, eleven steps. 0-3 dark room, plain marble. 3-7 squares sink and rise, the "
     "dark behind her opens into space. 5-11 her shell breaks off from the crown down and drifts back; gold threads and green light inside"),
    ("game", 11, 36, "2D", "cut to the flat board with the position before 10.g4; 24 plies on 12..35. The bishop, the rook, the other rook leave a thread of light on their squares"),
    ("hush", 36, 37.4, "3D", "she stands on f3 of the real position (after 21...Kd8), everything else dark"),
    ("last steps", 37.4, 42, "3D", "she comes towards us; cut on 39 to the side of the black king: f4 on 38, f5 on 39, f6 on 40 (the voice comes back); check"),
    ("taken", 42, 44, "3D", "the knight from g8 lands on f6 on 42; her shell bursts into sparks that stay in the air"),
    ("the bishop", 44, 47, "3D", "low beside the white bishop on d6, the sparks sink into it and gold lines grow on it; the king behind"),
    ("mate", 47, 50, "3D", "it glides to e7 and lands on 48: the picture freezes (sparks hang still), e7 burns, the king stands behind it"),
    ("wave", 50, 52.6, "3D", "the shockwave runs over the squares and out into space; the camera rises until it looks straight down"),
    ("final", 52.6, B1, "2D", "the board becomes the flat board of the game with the true final position; the four gifts run to e7; the last hit (54) rings out"),
]

# squares lit green on the flat board: (square, from beat, to beat, strength)
LIT = [("b5", 15, 17.6, .8), ("d6", 28, 29.8, .8), ("g1", 29, 31, .8), ("a1", 31, 33.5, .8), ("e7", 48, 999, 1.0), ("d8", 48, 999, .45)]
# threads of light: what was given runs to the queen: (square, from beat)
THREADS = [("b5", 15), ("g1", 29), ("a1", 31)]
# camera of the flat board: (from beat, to beat, (file, rank from the top) kept in the middle, zoom)
VIEWS = [(11, 14.6, (4.6, 4.4), 1.14), (14.6, 18, (2.9, 3.6), 1.22), (18, 23.6, (4.0, 4.6), 1.04), (23.6, 27.6, (3.8, 4.4), 1.10), (27.6, 28.6, (3.4, 2.9), 1.40), (28.6, 30.4, (4.6, 5.0), 1.18),
         (30.4, 32.4, (2.9, 5.2), 1.24), (32.4, 36, (4.0, 4.0), 1.02)]

# ======== the words: (from beat, to beat, lines); a line = (words, x, baseline, size, colour k white / g green) ================================
HOOK = [("she is walking", 58, 318, 143, "k"), ("to her death.", 57, 480, 164, "g")]
CAPS = [
    (0, 4, HOOK),
    (6, 10.6, [("london, 1851.", 58, 318, 150, "k"), ("the immortal game.", 58, 462, 110, "k")]),
    (15, 18, [("a bishop.", 58, 440, 210, "k")]),
    (29, 31, [("a rook.", 58, 440, 230, "k")]),
    (31, 35.5, [("the other rook.", 58, 440, 138, "k")]),
    (36, 40, [("and now", 58, 318, 150, "k"), ("the queen.", 58, 484, 176, "g")]),
    (HITB(42), 45, [("a queen", 58, 318, 164, "k"), ("can be sacrificed.", 58, 462, 116, "k")]),
    (45, 48, [("a king", 58, 318, 164, "k"), ("can be cornered.", 58, 462, 122, "k")]),
    (48, 50.9, [("mate.", 50, 440, 320, "g")]),
    (52, 99, [("but greatness", 58, 300, 136, "k"), ("is remembered", 58, 436, 136, "k"), ("forever.", 56, 600, 196, "g")]),
]
SIGN = ("CamefromXegave", 64, 1850, 44, "k")            # from beat 53


def game():
    import chess
    import chess.pgn
    b, out = (g := chess.pgn.read_game(open(PGN))).board(), []
    for i, m in enumerate(g.mainline_moves(), 1):
        assert m in b.legal_moves
        p, cap = b.piece_at(m.from_square), m.to_square if b.is_capture(m) else None
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san = b.san(m)
        b.push(m)
        if i in LAND:
            out.append(dict(ply=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=None, before=before,
                            after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.is_check(), land=LAND[i]))
    return out, b


if __name__ == "__main__":
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    for n, a, b, k, w in SHOTS:
        print("%-11s %5.1f-%5.1f  %5.2f-%5.2f s  %s  %s" % (n, a, b, t_of(a), t_of(b), k, w))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']} {t_of(m['land']):.2f}" for m in game()[0]))
    for a, b, q in CAPS:
        print("%5.2f s  %s" % (t_of(a), " / ".join(x[0] for x in q)))
