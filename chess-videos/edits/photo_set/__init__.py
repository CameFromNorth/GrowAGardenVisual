"""Photo-real black-and-white chess pieces as cut-outs.

    from edits.photo_set import cutout                 # or: sys.path.insert(0, "edits"); from photo_set import cutout
    im = cutout("knight", "black", yaw=25, pitch=5, lens=50, light="rim", size=1200)      # uint8 RGBA, straight alpha

Works from the project's normal .venv: rendering runs in a helper process, every picture is cached on disk.
First run edits/photo_set/setup.sh once (environment + meshes, about half a minute).
"""
import atexit
import hashlib
import json
import os
import subprocess
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent.parent / "build/edits/photo_set"
CACHE = BUILD / "cache"
KINDS = ("pawn", "knight", "bishop", "rook", "queen", "king")
LIGHTS = ("studio", "rim", "flat", "top", "under", "side")
VERSION = 5                                            # bump when the look changes: old cache entries are then ignored
_w = None


def _worker():
    global _w
    if _w is None or _w.poll() is not None:
        py = BUILD / "venv/bin/python"
        if not py.exists():                            # Windows layout
            py = BUILD / "venv/Scripts/python.exe"
        if not py.exists() or not (BUILD / "mesh/king_c.ply").exists():
            raise RuntimeError("photo set not built yet: run edits/photo_set/setup.sh")
        _w = subprocess.Popen([str(py), str(HERE / "render.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=dict(os.environ))
        atexit.register(_w.kill)
    return _w


def cutout(kind, colour="white", yaw=0.0, pitch=8.0, roll=0.0, lens=85.0, light="studio", size=900, aspect=.8, aim=None, view=None, spp=64,
           contrast=.55, gain=1.0, denoise=True, meta=False, compact=False):
    """One piece on a transparent background.

    kind     pawn knight bishop rook queen king            colour  white | black
    yaw      turn the piece (degrees).  0: the knight looks left, the king's cross faces us
    pitch    camera height: 0 eye level, 20 looking down, -20 looking up at it
    roll     tilt of the picture           lens  24 wide and dramatic ... 85 normal ... 200 flat
    light    studio | rim (edges only) | flat (even, for a board) | top | under | side
    size     picture height in px, aspect = width / height
    aim, view   what the picture shows: height of its centre and its height, in board squares (default: the whole piece).
                Close-up of a king's head: aim=1.5, view=1.1.   Heights: pawn .94 knight 1.17 bishop 1.44 rook 1.12 queen 1.69 king 1.95
    compact  short, wide version for a flat board (king 1.03 squares high instead of 1.95)
    meta     also return dict(base=[x, y], top=[x, y], unit=px per board square): use it to stand the piece on a point
    """
    assert kind in KINDS and colour in ("white", "black") and light in LIGHTS
    q = dict(kind=kind, colour=colour, yaw=round(float(yaw), 3), pitch=round(float(pitch), 3), roll=round(float(roll), 3), lens=float(lens), light=light, size=int(size),
             aspect=round(float(aspect), 4), aim=aim, view=view, spp=int(spp), contrast=float(contrast), gain=float(gain), denoise=bool(denoise))
    if compact:
        q["compact"] = True
    h = hashlib.md5(json.dumps([VERSION, q], sort_keys=True).encode()).hexdigest()
    png, js = CACHE / f"{h}.png", CACHE / f"{h}.json"
    if not (png.exists() and js.exists()):
        CACHE.mkdir(parents=True, exist_ok=True)
        w = _worker()
        w.stdin.write(json.dumps(dict(q, out=str(png))) + "\n")
        w.stdin.flush()
        while True:
            s = w.stdout.readline()
            if not s:
                raise RuntimeError("photo set worker stopped")
            if s.startswith("@"):
                break
        a = json.loads(s[1:])
        if not a["ok"]:
            raise RuntimeError(a["error"])
    im = cv2.cvtColor(cv2.imread(str(png), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    return (im, json.load(open(js))) if meta else im


def sticker(im, width=10, colour=(255, 255, 255), soft=.8):
    """thick outline around a cut-out (width in px); the picture grows by ceil(width) + 3 px on every side"""
    import numpy as np
    m = int(np.ceil(width)) + 3
    a = cv2.copyMakeBorder(im[..., 3], m, m, m, m, cv2.BORDER_CONSTANT, value=0)
    c = cv2.copyMakeBorder(im[..., :3], m, m, m, m, cv2.BORDER_REPLICATE)
    d = cv2.distanceTransform((a < 128).astype(np.uint8), cv2.DIST_L2, 5)
    o = np.clip((width - d) / max(soft, .01) + .5, 0, 1)
    k = a.astype(np.float32) / 255
    out = np.empty(c.shape[:2] + (4,), np.uint8)
    al = np.maximum(k, o)
    for i in range(3):
        out[..., i] = np.round((c[..., i] * k + colour[i] * (1 - k)))
    out[..., 3] = np.round(al * 255)
    return out
