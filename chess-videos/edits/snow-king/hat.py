"""The black king's top hat with the golden cross, for the flat board: one picture with alpha. hat.py"""
import bpy
import cv2
import numpy as np

import plan as P
import world as W

s = W.reset(640, 640, 64)
s.render.film_transparent = True
W.water_sky().default_value = .5
W.MAT["water"] = W.MAT["pool"] = W.MAT["coal"]
W.piece("k", "k")
K = W.King.one
K.set(0, 0, -1)
for o in K.o.children_recursive:
    o.hide_render = o.name != "k_hat"
K.hat.matrix_local = W.Matrix()
W.light("a", "AREA", (1.0, .95, .88), 260, (-2.2, -2.6, 2.6), (0, 0, .3), 1.6)
W.light("b", "AREA", (.45, .65, 1.0), 420, (2.4, 1.6, 1.8), (0, 0, .3), 1.2)
W.light("c", "AREA", (1.0, .45, .14), 90, (0, -2.0, -1.6), (0, 0, .2), 1.4)
c = W.camera()
c.data.type, c.data.ortho_scale = "ORTHO", 1.0
W.point_at(c, (0, -4, 1.55), (0, 0, .34))
W.shoot(P.BUILD / "tex/hat")
import OpenEXR
k = {n.split(".", 1)[-1]: v.pixels for q in OpenEXR.File(str(P.BUILD / "tex/hat.exr"), separate_channels=True).parts for n, v in q.channels.items()}
np.save(P.BUILD / "tex/hat.npy", np.stack([k["Combined." + q] for q in "RGBA"], -1).astype(np.float16))
