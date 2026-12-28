"""The long cut (CUT=long): 46.fxg4 to 58...Ke5, and two short variations marked "not played".  Replaces names of plan.py.

Every landing is on an even beat: those are the strong ones in this song (measured, see check.py); every cut and change of words is on a whole beat."""
B0, B1 = -50, 52
HIT = 195.465 + 80 * 60 / 140                           # 229.751 s: the start of one of the 16-beat phrases of the last section, chosen so that the film ends with the song:
#                                                         its last phrase ends on film beat 48, the last chord dies away (in the recording) until beat 52

LAND = {91: -48, 92: -46, 93: -44, 94: -42,                              # 46.fxg4 hxg4 47.Rb4 Bf7
        **{95 + i: -32 + 2 * i for i in range(14)},                      # 48.Kf2 ... 54...Ke5 on -6, the last beat pair before the band stops
        109: 0,                                                          # 55.Rf2
        110: 14, 111: 16, 112: 18, 113: 20, 114: 22, 115: 24, 116: 26}   # 55...Rxf2 ... 58...Ke5
NOT_PLAYED = [(4, 12, 109, [("Ra4", 6), ("Kf6", 8), ("Bg2", 10)]),
              (28, 38, 117, [("Kd3", 30), ("f4", 32), ("gxf4+", 34), ("Kxf4", 36)])]

C1, C2, C3 = -40, -33, 44
HUSH = (-4, -.02)
RESIGN, E2 = 40, 46
OPEN, PLATES, KINGS_F1 = .11, "plates_long", 102
BLOW_END = 4.0
DRIFT = [(-50, -39, .985, 1.015), (-33.5, -24, .985, 1.02), (-24, -14, .985, 1.02), (-14, -4, .985, 1.02), (-4, 0, 1.0, 1.05), (0, 12, .985, 1.02),
         (12, 21, .985, 1.02), (21, 28, .985, 1.015), (28, 38, .985, 1.02), (38, 46, .985, 1.02)]

KINGS = [("game 14 of 14.", 60, 266, 146, "k")]
WHERE = ("world championship, 2024", 64, 330, 46, "k")
SCORE = ("6.5 – 6.5", 54, 628, 240, "r")
STRIKES = [(-38, [("two wins each. nine draws.", 60, 424, 80, "k")]), (-36, [SCORE])]
CAPS = [
    (-33, -24, [("a pawn down", 60, 356, 160, "k"), ("since move 29.", 60, 522, 142, "k")]),
    (-24, -14, [("still", 60, 340, 200, "k"), ("a dead draw.", 60, 520, 164, "k")]),
    (-14, -4, [("a draw meant", 60, 356, 150, "k"), ("rapid tiebreaks.", 60, 520, 138, "k")]),
    (4, 12, [("not played. stockfish: –0.1", 62, 200, 72, "r"), ("55.Ra4 holds.", 60, 370, 150, "k"), ("the rooks stay on.", 60, 520, 118, "k")]),
    (12, 17, [("he offered", 60, 356, 186, "k"), ("a rook trade.", 60, 530, 164, "k")]),
    (17, 21, [("his bishop", 60, 356, 192, "k"), ("had no escape.", 60, 528, 144, "k")]),
    (21, 28, [("two pawns", 60, 356, 196, "k"), ("against one.", 60, 536, 172, "k")]),
    (28, 38, [("not played", 62, 200, 78, "r")]),
    (28, 33, [("if he plays on,", 60, 366, 150, "k"), ("the f-pawn runs.", 60, 520, 132, "k")]),
    (33, 38, [("trade a pawn,", 60, 366, 152, "k"), ("the other queens.", 60, 520, 124, "k")])]
HOLD = (-4, 38)

RED = [("f2", -30, -28.6), ("f6", -24, -22.6),                           # the two checks
       ("f4", -4, 0), ("f2", 0, 4), ("f2", 12, 14), ("a8", 18, 19.5), ("f5", 22, 28), ("g4", 22, 28), ("g4", 36, 38),
       ("f5", 38, 44), ("g4", 38, 44), ("e3", 40, 44)]
# the close views always hold every piece: files a-g, b-g or b-h
AG, BG, BH = (3.50, 0), (4.0, 0), (4.45, 0)
EVENTS = [
    (-28, -28, -24, -24, BG, 1.22, .0, "cut top"),
    (-18, -18, -14, -14, AG, 1.12, .0, "cut top"),
    (-10, -10, -4, -4, AG, 1.12, .0, "cut top"),
    (-.55, 0, 3.1, 4, (5.5, 6.2), 2.05, .035, "hit"),
    (17, 17, 21, 21, AG, 1.18, .0, "cut top"),
    (21, 21, 28, 28, BH, 1.18, .0, "cut top"),
    (33, 33, 38, 38, BH, 1.18, .0, "cut top"),
]
