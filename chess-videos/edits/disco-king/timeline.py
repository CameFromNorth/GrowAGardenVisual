"""Disco King: every time in the edit. The PGN gives the moves, the song gives the beats."""
from __future__ import annotations

import math
from pathlib import Path

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parents[2]
PGN = ROOT / "edits/games/hamppe-meitner-1872.pgn"
SONG = ROOT / "music_in/i-will-survive.mp3"
FPS = 30

SONG_START = 16.800          # a gap of the voice, 60 ms before the sung line that leads to the drums
DROP = 21.537 - SONG_START   # first kick drum of the song
BEAT = 60 / 122               # measured on the kicks: constant 122 bpm from the first one on


def b(n):
    return DROP + n * BEAT


END = b(64)
FRAMES = int(round(END * FPS))
DUR = FRAMES / FPS

# before the drums the singer is free in time: these are note onsets, not a grid
PRE = [2.03, 2.69, 3.25, 3.75, 4.25]
POST = {5: 0, 6: 2, 7: 3, 8: 4, 9: 5, 10: 6, 11: 8, 12: 9, 13: 10, 14: 11, 15: 12, 16: 13, 17: 16, 18: 18, 19: 20, 20: 21,
        21: 22, 22: 24, 23: 26, 24: 28, 25: 29, 26: 32, 27: 34, 28: 36, 29: 37, 30: 38, 31: 40, 32: 42, 33: 45, 34: 46, 35: 48}
SPIN = {6: 1, 18: 1, 22: 1, 28: -1, 30: 1, 32: -2, 34: 1}      # full turns of the king on that ply


class Ply:
    pass


def load():
    game = chess.pgn.read_game(open(PGN))
    bd = game.board()
    out, checks = [], 0
    for i, mv in enumerate(game.mainline_moves()):
        p = Ply()
        p.i, p.move, p.san, p.white = i, mv, bd.san(mv), bd.turn
        p.t = PRE[i] if i < 5 else b(POST[i])
        p.piece = bd.piece_at(mv.from_square)
        p.capture = bd.piece_at(mv.to_square)
        assert not bd.is_en_passant(mv) and not bd.is_castling(mv) and not mv.promotion
        bd.push(mv)
        p.check = bd.is_check()
        p.on_white = p.check and not p.white
        checks += p.on_white
        p.checks = checks
        p.dur = min(.30 if p.piece.piece_type != chess.KING else .36, (p.t - (out[-1].t if out else 0)) * .85)
        p.fen = bd.fen()
        out.append(p)
    return out, bd


PLIES, FINAL = load()
CHECKS = PLIES[-1].checks
KING = [(p.t, p.dur, p.move.from_square, p.move.to_square, p.i) for p in PLIES if p.white and p.piece.piece_type == chess.KING]

# after the game: the lights go down and the king moonwalks along his own footsteps back to e1 (nothing else is on the floor)
WALK = [chess.E1] + [k[3] for k in KING]
_path = [chess.C6, chess.B5, chess.C5, chess.B4, chess.A4, chess.B3, chess.C3, chess.D3, chess.E3, chess.F2, chess.E1]
BACK = [(b(58.5 + .4 * (i + 1)), .4 * BEAT, _path[i], _path[i + 1], -1) for i in range(len(_path) - 1)]
CLEAR = b(56.8)              # the other pieces have left

# (start, end, slot, lines, size)
CAPS = [
    (-1.0, 1.72, "hook", ("One King.", "Ten Checks."), 138),
    (2.15, 4.45, "low", ("Vienna, 1872",), 96),
    (b(0) + .05, b(3.7), "low", ("Bishop Sacrifice!",), 104),
    (b(6), b(10.6), "low", ("The king gets", "dragged out"), 76),
    (b(16) + .05, b(19.7), "low", ("Queen Sacrifice!",), 108),
    (b(24), b(28.6), "low", ("A queen up,", "still hunted"), 78),
    (b(32) + .05, b(35.7), "low", ("The Only Move!",), 112),
    (b(42) + .05, b(45.7), "low", ("Taking the bishop", "is mate in 4"), 78),
    (b(48.3), b(51.3), "low", ("This dance", "never ends"), 80),
]
CARD = (b(51.5), b(58.2))

SFX = [(p.t, "capture" if p.capture else "move", dict(check=p.check)) for p in PLIES]


class TL:
    duration, sfx = DUR, SFX


if __name__ == "__main__":
    for p in PLIES:
        n = "" if p.i < 5 else POST[p.i]
        print(f"{p.i:2d} {p.i // 2 + 1:2d}{'.' if p.white else '...'}{p.san:6s} t={p.t:6.3f} beat {n} checks {p.checks}")
    print("drop", DROP, "end", DUR, "walk", [chess.square_name(s) for s in WALK], "checks", CHECKS)
