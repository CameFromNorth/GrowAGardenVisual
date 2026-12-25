"""the-deep: every second of the film, the moves, the words, the depth.

Measured on the song (50.505 s, used whole, second 0 = second 0 of the film):
  muffled part, kicks at 1.252 + 1.7167 n (139.8 bpm); riser from 14.4, the sound opens at 15.04 (the real drop);
  from there kicks at 18.51 + 1.7655 n (135.9 bpm); a falling sub at 29.10; from 43.2 on everything is low-passed, as if under water."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/the-deep"
PGN = ROOT / "edits/games/edlasker-thomas-1912.pgn"
SONG = ROOT / "music_in/audio-6b2e3f.mp3"
FPS, W, H = 30, 1080, 1920
NF = 1515
DUR = NF / FPS
KICK = lambda n: 18.51 + 1.7655 * n                      # n = 0: 11.Qxh7+, n = 14: mate
OPEN, SAC, FALL, MATE = 15.04, KICK(0), KICK(6), KICK(14)
LAND = [9.834 - .748 * (10 - n) for n in range(1, 11)] + [9.834 + (OPEN - 9.834) / 7 * (n - 10) for n in range(11, 17)] + [OPEN + (SAC - OPEN) / 4 * k for k in range(4)] + [KICK(n) for n in range(15)]

LIFT = 1.252                                            # the light leaves the bottom on the first kick
TOPT = 2.76                                             # and is at the surface
WORDS = [                                               # from, to, lines
    (0.0, 1.62, ("how did he get", "down here?")),
    (14.10, 17.15, ("he was safe", "at the surface.")),
    (18.30, 21.70, ("she gave herself", "to pull him under.")),
    (27.25, 30.75, ("every check", "pulled him deeper.")),
    (37.85, 41.10, ("no way up.",)),
    (43.85, 45.95, ("mate.",)),
    (47.00, 50.6, ("he reached", "the bottom.")),
]
# three versions of the same material: only the start (and for the short one the end) differ. The song is always one uncut stretch of the file:
#   name: first and last second of the film = of the song; words that replace the ones above; first picture
B_WORDS = [(0.0, 1.62, ("she sank first.", "why?"))] + WORDS[1:]
SHORT0, SHORT1 = 529 / FPS, 1483 / FPS                  # 17.633 (just before the sacrifice: the queen still stands on h5) ... 49.433: king and queen together for 2 s
S_WORDS = [(SHORT0, 21.70, ("she gave herself", "to pull him under."))] + [w for w in WORDS if w[0] > 22]
VERSIONS = dict(a=(0, NF, WORDS, "a"), b=(0, NF, B_WORDS, "b"), short=(529, 1483, S_WORDS, "a"))
METRES = [10935, 4000, 1500, 600, 200, 80, 25, 5]        # rank 1 ... rank 8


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
