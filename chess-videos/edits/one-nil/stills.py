"""render test stills to EXR:  python stills.py tactical|vision|goal [scale] [spp] [threads]"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chess
import chess.pgn
import numpy as np
import shots
import world as W
from world import bpy, math

which, scale, spp, th = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 2
g = chess.pgn.read_game(open(W.ROOT / "edits/games/morphy-opera-1858.pgn"))
mv = list(g.mainline_moves())


def fen(ply):
    b = chess.Board()
    for m in mv[:ply]:
        b.push(m)
    return b.board_fen()


t0 = time.time()
sc = W.setup(int(1080 * scale), int(1920 * scale), spp, th)
lib, ball = W.build()
print("built", round(time.time() - t0, 1), flush=True)
P = W.place(lib, fen(shots.PLY[which]), shots.HERO[which])
ball.location = shots.BALL[which]
ball.rotation_euler = (.5, .3, .9)
W.camera(**shots.CAM[which])
W.mood(which)
if which == "goal":
    W.set_net((.46, .98), .80)
if which == "vision":
    W.hanging_drops()
W.render(W.OUT / f"{which}.exr")
print("done", round(time.time() - t0, 1), flush=True)
