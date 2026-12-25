"""snow-king: every second of the film, the moves, the words, the warmth.

Measured on the song (50.505 s, used whole, second 0 = second 0 of the film):
  muffled part, kicks at 1.252 + 1.7167 n (139.8 bpm); riser from 14.4, the sound opens at 15.04 (the real drop);
  from there kicks at 18.51 + 1.7655 n (135.9 bpm); a falling sub at 29.10; from 43.2 on everything is low-passed, as if behind a wall."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/snow-king"
PGN = ROOT / "edits/games/edlasker-thomas-1912.pgn"
SONG = ROOT / "music_in/audio-6b2e3f.mp3"
FPS, W, H = 30, 1080, 1920
NF = 1515
DUR = NF / FPS
KICK = lambda n: 18.51 + 1.7655 * n                      # n = 0: 11.Qxh7+, n = 14: mate
OPEN, SAC, FALL, MATE = 15.04, KICK(0), KICK(6), KICK(14)
# the opening runs at .53 s a move, castling falls on the drop, from the sacrifice on one ply a kick
LAND = [OPEN - .529 * (16 - n) for n in range(1, 17)] + [OPEN + (SAC - OPEN) / 5 * k for k in range(1, 5)] + [KICK(n) for n in range(15)]

# all clocks run in seconds of the song; the film is the stretch FILM0 ... FILM1 of it, uncut
FILM0, FILM1 = 141, 1491                                # frames: 4.700 ... 49.700 s
HOOK3, FALL3, MELT3 = (4.70, 6.40), (20.55, 21.62), (44.96, 49.70)               # the only stretches in 3D: puddle, her coronet, he melts
LIFT, TOPT = 1.9, 2.76                                  # (3D scene of the hook has its own clock: song - 4.70)
WORDS = [                                               # from, to, lines
    (4.70, 6.40, ("who melted", "the king?")),
    (6.95, 9.55, ("he was a king", "made of snow.")),
    (10.25, 13.25, ("all winter long", "nobody could reach him.")),
    (14.85, 17.45, ("he was safe", "in the cold.")),
    (18.30, 20.55, ("she gave herself", "to bring him down.")),
    (27.25, 30.75, ("every check", "was a step to the fire.")),
    (37.95, 41.20, ("no way back up.",)),
    (43.50, 44.96, ("mate.",)),
    (47.40, 49.80, ("he melted", "for a queen.")),
]
B_WORDS = [(4.70, 6.40, ("he should have", "stayed in the cold."))] + WORDS[1:]
SHORT0 = 529 / FPS                                      # the short one starts here, its first line stands from the first frame on
S_WORDS = [(SHORT0, 20.55, ("she gave herself", "to bring him down."))] + WORDS[5:]
VERSIONS = dict(a=(FILM0, FILM1, WORDS, "a"), b=(FILM0, FILM1, B_WORDS, "b"), short=(529, FILM1, S_WORDS, "a"))       # first, last frame, words, first picture
DEGREES = [9, 3, -2, -7, -12, -18, -24, -30]             # rank 1 ... rank 8


def game():
    """the 35 plies"""
    import chess
    import chess.pgn
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), []
    ms = list(g.mainline_moves())
    assert len(ms) == len(LAND) == 35
    for i, m in enumerate(ms):
        before = {s: q.symbol() for s, q in b.piece_map().items()}
        rook = None
        if b.is_castling(m):
            k, r = chess.square_file(m.to_square) > 4, chess.square_rank(m.to_square)
            rook = (chess.square(7 if k else 0, r), chess.square(5 if k else 3, r))
        d = dict(i=i, san=b.san(m), a=m.from_square, b=m.to_square, piece=b.piece_at(m.from_square).symbol(), cap=b.is_capture(m), rook=rook, before=before, t=LAND[i])
        b.push(m)
        d.update(after={s: q.symbol() for s, q in b.piece_map().items()}, check=b.king(b.turn) if b.is_check() else None)
        out.append(d)
    return out, b


if __name__ == "__main__":
    g, b = game()
    for m, q in zip(g, [None] + g):
        print(m["i"] + 1, m["san"], "%.2f s" % m["t"], "%.2f" % (m["t"] - q["t"]) if q else "")
    assert b.is_checkmate()
