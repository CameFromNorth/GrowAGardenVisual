"""contact sheet of the set -> build/edits/photo_set/sample.png   (run with the project's .venv)"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from photo_set import BUILD, KINDS, cutout, sticker      # noqa: E402

S = 520


def cell(im, bg=52):
    im = cv2.resize(im, (int(S * .8), S), interpolation=cv2.INTER_AREA)
    a = im[..., 3:] / 255.
    return (im[..., :3] * a + bg * (1 - a)).astype(np.uint8)


t = time.time()
rows = [np.hstack([cell(cutout(k, c, yaw=20 if k == "knight" else 0, light="studio", size=900)) for k in KINDS]) for c in ("white", "black")]
rows.append(np.hstack([cell(cutout(k, c, yaw=y, pitch=p, lens=l, light=li, size=900, aim=a, view=v), 10) for k, c, y, p, l, li, a, v in (
    ("king", "black", 0, -18, 28, "rim", 1.35, 1.5), ("knight", "white", 15, 0, 60, "side", .85, .75), ("rook", "black", 10, -20, 24, "studio", .75, 1.1),
    ("king", "white", 25, 5, 85, "top", 1.5, 1.1), ("queen", "black", 0, 25, 40, "studio", 1.35, .9), ("knight", "black", 35, -8, 50, "rim", .85, .8))]))
rows.append(np.hstack([cell(sticker(cutout(k, c, yaw=20 if k == "knight" else 0, pitch=12, lens=200, light="flat", size=900), 16) if c == "black" else cutout(k, c, yaw=20 if k == "knight" else 0, pitch=12, lens=200, light="flat", size=900), 128)
                       for k, c in (("king", "white"), ("queen", "black"), ("rook", "white"), ("bishop", "black"), ("knight", "white"), ("pawn", "black"))]))
cv2.imwrite(str(BUILD / "sample.png"), np.vstack(rows)[..., ::-1])
print("24 pictures in %.1f s" % (time.time() - t))
