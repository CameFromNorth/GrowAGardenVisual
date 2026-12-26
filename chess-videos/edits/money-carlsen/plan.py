"""money-carlsen: all times (beats of the song), the game, the 3D pictures.

beat k of the song = 0.3237 + 0.434909 k s.  The 808 plays 5 hits in 8 beats (0, 1.5, 3, 4.5, 6) from beat 3 on, the clap sits on 21, 25, 29 ...;
the bass drops at beat 19 = 8.587 s."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/money-carlsen"
SPR = ROOT / "build/edits/queen-for-king/sprites"       # flat board pieces of the shared set (read only)
MESH = ROOT / "build/edits/photo_set/mesh"
PGN = ROOT / "edits/games/carlsen-karjakin-2016-g4.pgn"
SONG = ROOT / "music_in/money-so-big.m4a"
W, H, FPS = 1080, 1920, 30
T0, TB = .3237, .434909
t_of = lambda b: T0 + TB * b
b_of = lambda t: (t - T0) / TB
NF = 770                                                # ends on beat 58.27: beat -0.74 of the first frame follows on the same grid
DUR = NF / FPS
B0 = 144                                                # version b starts on this frame = 4.8 s of the song (same place in the beat as the last frame)
fr = lambda b: t_of(b) * FPS

# last nine plies before the end, and the end: ply -> beat on which it lands
LAND = {90: 1, 91: 3, 92: 4.5, 93: 6, 94: 7.5, 95: 9, 96: 11, 97: 14, 98: 15.5, 99: 19}
KXH6, RH8, GXH6, RXF7 = 27, 28.5, 36.5, 38              # the two lines that were not played

# the sung words: (word, second of the song on which it is fully there, line 0-2); two groups, the second replaces the first
TEXT_OFFSET = 0.0                                       # seconds added to all of them: + later, - earlier
SUNG = [("yeah", .06, 1, 0), ("they", .79, 0, 1), ("say", 1.19, 0, 1), ("magnus", 1.42, 1, 1), ("keep", 1.68, 2, 1), ("evolving", 2.00, 2, 1),
        ("how", 3.17, 0, 2), ("you", 3.42, 0, 2), ("steady", 3.60, 1, 2), ("with", 3.95, 2, 2), ("it", 4.22, 2, 2)]
STRESS = 3.80                                           # "steady" gets its accent here
SUNG_END = 4.55                                         # no words from here to the drop
wf = lambda t: int(round((t + TEXT_OFFSET) * FPS))      # frame of a word


def game():
    import chess
    import chess.pgn
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), {}

    def put(key, m, b):
        assert m in b.legal_moves, m
        d = dict(a=m.from_square, b=m.to_square, piece=b.piece_at(m.from_square).symbol(), cap=b.piece_at(m.to_square).symbol() if b.piece_at(m.to_square) else None,
                 before={s: p.symbol() for s, p in b.piece_map().items()}, san=b.san(m))
        b.push(m)
        d["after"] = {s: p.symbol() for s, p in b.piece_map().items()}
        d["mate"] = b.is_checkmate()
        out[key] = d
    for i, m in enumerate(g.mainline_moves(), 1):
        put(i, m, b)
    for a, c in (("Kxh6", "Rh8"), ("gxh6", "Rxf7")):
        q = b.copy()
        for s in (a, c):
            put(s, q.parse_san(s), q)
        assert q.is_checkmate()
    return out


if __name__ == "__main__":
    g = game()
    BUILD.mkdir(parents=True, exist_ok=True)
    json.dump({str(k): v for k, v in g.items()}, open(BUILD / "game.json", "w"))
    print({k: (v["san"], round(t_of(LAND[k]), 3) if k in LAND else "", v["mate"]) for k, v in g.items() if k in LAND or isinstance(k, str)})
    print("frames", NF, "end beat", b_of(DUR))
