"""the pieces of the flat board: our own photo set (edits/photo_set), short board versions from the front -> build/.../flat/pieces.npz"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "edits"))
import os                                               # noqa: E402

os.environ["PHOTO_THREADS"] = "2"                       # with one thread the renderer waits for itself for ever
import numpy as np                                      # noqa: E402
from photo_set import cutout                            # noqa: E402

out = {}
for k, n in dict(p="pawn", n="knight", b="bishop", r="rook", q="queen", k="king").items():
    for c, col in (("w", "white"), ("b", "black")):
        im, m = cutout(n, col, yaw=20 if k == "n" else 0, pitch=6, lens=140, light="studio" if c == "w" else "rim", size=560, compact=True, meta=True)
        out[c + k] = im
        out[c + k + "_m"] = np.array([m["base"][0], m["base"][1], m["unit"], m["top"][1]], float)
        print(c + k, im.shape, m, flush=True)
(ROOT / "build/edits/glass-heart/flat").mkdir(exist_ok=True)
np.savez_compressed(ROOT / "build/edits/glass-heart/flat/pieces.npz", **out)
