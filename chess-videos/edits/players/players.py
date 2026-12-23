"""Chess pieces as football players: skeleton, bodies, heads, kit, boots.      from players import Player, JOINTS, PARENT, REST

Convention (agreed with stoppage-time): metres, z up, facing +y, left = -x, floor z = 0.  Rest pose = A-pose, every joint frame = world frame.
G[j] = G[parent] @ R[j];  p[j] = p[parent] + G[parent] @ (rest[j] - rest[parent]);  root = place of the Hips joint;  skin: x' = G[j] @ (x - rest[j]) + p[j]"""
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import body as B                                        # noqa: E402
import cloth as CL                                      # noqa: E402
import raster as RA                                     # noqa: E402
import skin as SK                                       # noqa: E402
from body import JOINTS, KINDS, PARENT, J               # noqa: E402,F401


@lru_cache(None)
def assets(name):
    f = B.BUILD / f"{name}.npz"
    if not f.exists():                                  # built once, in the environment that has the mesh tools
        subprocess.run([str(B.BUILD / "venv/bin/python"), str(Path(__file__).with_name("assets.py")), name.replace("_gk", "")], check=True)
    return dict(np.load(f))


class _Rest(dict):
    def __missing__(self, kind):
        f = B.BUILD / f"rest_{kind}.npy"
        if not f.exists():
            B.BUILD.mkdir(parents=True, exist_ok=True)
            np.save(f, B.build(kind)["REST"])
        self[kind] = np.load(f)
        return self[kind]


REST = _Rest()                                          # REST["rook"], REST["queen"], ...: 31 x 3, heads of the bones, metres
HEIGHT = dict(rook=2.02, queen=2.13, king=2.24, pawn=1.78, bishop=2.16, knight=2.08)     # with head, standing on the studs


def fk(rest, R, root, par=PARENT):
    """global rotations and places of the joints; rest = REST[kind] or the kind itself"""
    r = REST[rest] if isinstance(rest, str) else rest
    n = len(r)
    G, p = np.empty((n, 3, 3)), np.empty((n, 3))
    for j in range(n):
        q = par[j]
        if q < 0:
            G[j], p[j] = R[j], root
        else:
            G[j], p[j] = G[q] @ R[j], p[q] + G[q] @ (r[j] - r[q])
    return G, p


class Player:
    loose, stiff = (1.055, 1.045), 4e-7                # more cloth than the body needs, and how easily it folds (smaller = stiffer)

    def __init__(self, kind, side, square, keeper=None):
        self.kind, self.side, self.square = kind, side, square
        self.keeper = (kind == "king") if keeper is None else keeper
        self.a = assets(kind + "_gk" * self.keeper)
        self.rest = self.a["REST"]
        self.fing = SK.Fingers(self.a["JREST"], self.a["TIPS"], (J["LeftHand"], J["RightHand"]))

    def duals(self, R, root, hands=("relaxed", "relaxed")):
        full = np.concatenate([R, self.fing.turns(hands)])
        G, p = fk(self.a["JREST"], full, root, self.a["JPAR"])
        return SK.duals(G, p, self.a["JREST"])

    def part(self, name, Q):
        a, k = self.a, name + "_" if name else ""
        return SK.dqs(a[k + "V"], a[k + "i4"], a[k + "w4"], Q)

    # ---- cloth ------------------------------------------------------------------------------------------------------------------------
    def garments(self):
        if not hasattr(self, "_g"):
            a, r = self.a, self.rest
            V = a["shirt_V"].astype(float)
            c = r[J["Neck"]] + np.array([0, -.01, -.02])
            d = np.linalg.norm((V - c) * [1, 1, 1.0], axis=1)
            ramp = lambda x, p, q: (lambda t: t * t * (3 - 2 * t))(np.clip((x - p) / (q - p), 0, 1))
            pin = np.maximum(1.0 * (d < .155) * (a["shirt_e"] < .006), .30 * (1 - ramp(d, .125, .175)))
            top = r[J["LowerBack"], 2]
            gap = .0055 + .0125 * (1 - ramp(V[:, 2], top - .03, top + .11))
            self._g = dict(shirt=CL.Cloth(V, a["shirt_F"], pin, gap, a["body_F"], a["body_V"], loose=self.loose[0], cb=self.stiff))
            hem = V[:, 2].min()
            V = a["shorts_V"].astype(float)
            z = V[:, 2].max() - V[:, 2]
            pin = 1.0 * (z < .028) + .15 * (z >= .028) * (1 - ramp(z, .028, .055))
            self._g["shorts"] = CL.Cloth(V, a["shorts_F"], pin, np.full(len(V), .0050), a["body_F"], a["body_V"], far=np.where(V[:, 2] > hem - .012, .0135, np.where(V[:, 2] > hem - .05, .0135 + (hem - .012 - V[:, 2]) * 2.2, 9.0)), loose=self.loose[1], cb=self.stiff)
        return self._g

    def bake(self, R, root, fps=30, hands=("relaxed", "relaxed"), wind=(0, 0, 0), gust=.25, roll=26, hold=14, n=14):
        """R[f, 31, 3, 3], root[f, 3] -> Baked: motion and falling cloth.  roll: frames from the rest pose into the first one, hold: frames to settle in it
        wind: metres per second, one vector or a function of the frame (a runner whose root really moves needs none)"""
        from scipy.spatial.transform import Rotation, Slerp
        R, root = np.asarray(R, float), np.asarray(root, float)
        if R.ndim == 3:
            R, root = R[None], root[None]
        v0 = (root[1] - root[0]) if len(root) > 1 else np.zeros(3)
        seq = []
        sl = [Slerp([0, 1], Rotation.from_matrix(np.stack([np.eye(3), R[0, j]]))) for j in range(31)]
        for i in range(roll + hold):
            k = min(1.0, i / max(1, roll))
            k = k * k * (3 - 2 * k)
            seq.append((np.stack([s([k]).as_matrix()[0] for s in sl]), root[0] - v0 * (roll + hold - i)))
        seq += [(R[f], root[f]) for f in range(len(R))]
        Q = [self.duals(r_, p_, hands(max(0, i - roll - hold)) if callable(hands) else hands) for i, (r_, p_) in enumerate(seq)]
        body = [self.part("body", q) for q in Q]
        nor = [RA.normals(b, self.a["body_F"]) for b in body]
        W = wind if callable(wind) else (lambda f: wind)
        out = {}
        for g, c in self.garments().items():
            out[g] = np.stack(c.run(((self.part(g, q), b, m) for q, b, m in zip(Q, body, nor)), fps, lambda i: W(max(0, i - roll - hold)), gust, n, settle=roll + hold))
        return Baked(self, R, root, fps, Q[roll + hold:], out, hands)


class Baked:
    """a played motion: at(i) gives the places of all points in frame i (i may lie between two frames)"""

    def __init__(self, player, R, root, fps, Q, cloth, hands):
        self.player, self.R, self.root, self.fps, self.Q, self.cloth, self.hands = player, R, root, fps, Q, cloth, hands
        self.n = len(R)
        self.move = np.zeros(3)                         # the whole figure, moved in the world

    def quats(self, i):
        if isinstance(i, tuple):                        # an explicit (R, root)
            return self.player.duals(*i[:2], *(i[2:] or [self.hands(0) if callable(self.hands) else self.hands]))
        i = min(max(float(i), 0.0), self.n - 1.0)
        a = int(i)
        k = i - a
        if k < 1e-6:
            return self.Q[a]
        p, q = self.Q[a], self.Q[a + 1]
        s = np.where((p[:, :4] * q[:, :4]).sum(1, keepdims=True) < 0, -1.0, 1.0)
        m = (1 - k) * p + k * s * q
        return m / np.linalg.norm(m[:, :4], axis=1, keepdims=True)

    def at(self, i, near=None):
        """-> dict(skin=..., shirt=..., shorts=...) of points in metres"""
        Q, a = self.quats(i), self.player.a
        out = dict(skin=self.player.part("", Q))
        f = near if near is not None else (0 if isinstance(i, tuple) else i)
        f = min(max(float(f), 0.0), self.n - 1.0)
        j, k = int(f), f - int(f)
        for g, c in self.cloth.items():
            if isinstance(i, tuple):                    # carry the folds of the nearest frame over to the new pose
                q = self.player.part(g, self.Q[j])
                d = SK.rotate(c[j] - q, a[g + "_i4"], a[g + "_w4"], self.Q[j], True)
                out[g] = self.player.part(g, Q) + SK.rotate(d, a[g + "_i4"], a[g + "_w4"], Q)
            else:
                out[g] = c[j] if k < 1e-6 or j + 1 >= self.n else (1 - k) * c[j] + k * c[j + 1]
        return {k: v + self.move.astype(np.float32) for k, v in out.items()} if self.move.any() else out
