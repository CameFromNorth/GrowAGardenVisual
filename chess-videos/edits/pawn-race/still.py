"""stills: still.py 112 121 ... (song beats) -> build/edits/pawn-race/s_<beat>.png + contact sheet"""
import sys, time
import cv2, numpy as np
import game as G, scene
R = 1.0
bs = [float(x) for x in sys.argv[1:]]
S = scene.Scene(R); out = []
for b in bs:
    t0 = time.time(); f = S.frame(min(G.NF - 1, round(G.T(b) * 30))); print(b, "%.2fs" % (time.time() - t0))
    cv2.imwrite(str(G.ROOT / f"build/edits/pawn-race/s_{b:g}.png"), f[..., ::-1]); out.append(cv2.resize(f, (450, 800), interpolation=cv2.INTER_AREA))
n = 4
while len(out) % n: out.append(np.zeros_like(out[0]))
cv2.imwrite(str(G.ROOT / "build/edits/pawn-race/sheet.png"), np.vstack([np.hstack(out[i:i + n]) for i in range(0, len(out), n)])[..., ::-1])
