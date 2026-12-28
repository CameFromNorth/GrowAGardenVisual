"""merry-chessmas: every time in the film, in beats of the song, the words, the camera and the game itself.

Beat k of the song is at -0.02 + 0.46125 k s (checked: the attacks of beats 1-49 sit 0 to +12 ms behind the grid; the bass enters at 9.667 s = beat 21)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/merry-chessmas"
PGN = ROOT / "edits/games/reinisch-traxler-1890.pgn"
SONG = ROOT / "music_in/reel-audio-46729.mp3"
SONG_S = 23.980375
FPS, W, H = 30, 1080, 1920
NF = 720                                                # the whole song, rounded up to the next frame
DUR = NF / FPS
t_of = lambda b: -.02 + .46125 * b
b_of = lambda t: (t + .02) / .46125

LAND = [*range(1, 17), 21, *range(22, 38), 40]          # beat on which every ply lands
WRAP = (16.35, 17.55)                                   # the queen is wrapped
RISE, HANG, STRIKE = 17.2, 19.0, 20.70                  # the knight leaves f7, hangs over d8, comes down
BASS, GLOW, MATE, TITLE = 21, 38, 40, 45
LOOP = (50.75, 51.95)                                   # back into the first frame

# camera: beat, point of the board (squares, h1 = 0,0 top left), px a square, where that point is on screen, way to get there
HOME = (4.0, 4.0, 112, 540, 1150)
CAM = [
    (0.0, *HOME, "io"),
    (6.0, 4.0, 4.0, 121, 540, 1120, "io"),
    (8.1, 3.6, 4.3, 134, 540, 990, "io"),
    (9.0, 2.55, 5.75, 214, 540, 960, "in"),
    (9.40, 2.60, 5.70, 208, 540, 960, "out"),
    (10.0, 3.6, 3.6, 138, 540, 930, "io"),
    (11.2, 3.7, 3.6, 136, 540, 930, "io"),
    (12.0, 3.75, 2.75, 212, 540, 940, "in"),
    (12.40, 3.78, 2.80, 206, 540, 940, "out"),
    (13.1, 4.0, 4.0, 132, 540, 980, "io"),
    (16.0, 4.0, 4.3, 136, 540, 990, "io"),
    (17.7, 4.15, 6.45, 232, 540, 1030, "io"),
    (20.6, 4.35, 6.60, 268, 540, 1030, "io"),
    (21.0, 4.42, 6.75, 284, 540, 1050, "in"),
    (21.06, 4.42, 6.75, 284, 540, 1050, "io"),
    (22.0, 5.25, 3.7, 156, 540, 1110, "q"),
    (24.0, 5.45, 3.35, 163, 540, 1100, "io"),
    (29.0, 5.50, 3.40, 166, 540, 1104, "io"),
    (31.0, 5.55, 3.70, 170, 540, 1010, "io"),
    (37.0, 5.58, 3.75, 176, 540, 990, "io"),
    (39.25, 5.72, 4.45, 198, 540, 1010, "io"),
    (40.0, 5.56, 4.0, 176, 540, 1196, "io"),            # the board under the word
    (44.8, 5.52, 4.0, 172, 540, 1190, "io"),
    (47.2, *HOME, "io"),
    (53.0, *HOME, "io"),
]
# words: in, out, list of lines; a line is a list of (word, beat, colour); size, baseline of the first line, leading, how dark the sky behind them gets
TEXT = [
    (1, 6.3, [[("white", 1, "w"), ("got", 1.5, "w"), ("a", 2, "w"), ("queen", 2.5, "g")], [("for", 3.5, "w"), ("christmas.", 4, "w")]], 124, 318, 124, .16),
    (17.5, 20.55, [[("he", 17.5, "w"), ("opened", 18, "g"), ("it.", 18.5, "w")]], 150, 340, 0, .72),
    (24, 29.1, [[("he", 24, "w"), ("should", 24.5, "w"), ("have", 25, "w")], [("waited.", 26, "g")]], 124, 246, 122, .60),
    (40, 44.6, [[("mate.", 40, "r")]], 214, 312, 0, .10),
]
# the way of the white king as a string of lights: beat of landing, point on the board
KPATH = [(None, 4.50, 2.70), (23, 5.50, 2.70), (27, 6.26, 3.58), (29, 6.44, 4.64), (31, 7.50, 4.70), (33, 6.76, 3.60), (35, 7.54, 3.52), (37, 6.52, 3.86)]
CROSS = ["a3", "c3", "a4", "c4", "a5", "b5"]            # empty squares round the king, all attacked (check.py proves it)


def game():
    import chess
    import chess.pgn
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), []
    for i, m in enumerate(g.mainline_moves()):
        assert m in b.legal_moves and not b.is_castling(m) and not b.is_en_passant(m)
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        san, cap, p = b.san(m), b.is_capture(m), b.piece_at(m.from_square).symbol()
        b.push(m)
        out.append(dict(i=i, san=san, a=m.from_square, b=m.to_square, piece=p, cap=cap, before=before, after={s: q.symbol() for s, q in b.piece_map().items()},
                        king=b.king(b.turn) if b.is_check() else None, checkers=list(b.checkers()), land=LAND[i], t=t_of(LAND[i])))
    return out, b


if __name__ == "__main__":
    g, b = game()
    assert len(g) == len(LAND) == 34 and b.is_checkmate()
    for m in g:
        print(m["i"] + 1, m["san"], m["land"], "%.2f s" % m["t"], "frame %.1f" % (m["t"] * FPS))
