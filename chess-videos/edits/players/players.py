"""Chess pieces as football players: skeleton, bodies, heads, kit, boots.      from players import Player, JOINTS, PARENT, REST

Convention (agreed with stoppage-time): metres, z up, facing +y, left = -x, floor z = 0.  Rest pose = A-pose, every joint frame = world frame.
G[j] = G[parent] @ R[j];  p[j] = p[parent] + G[parent] @ (rest[j] - rest[parent]);  root = place of the Hips joint;  skin: x' = G[j] @ (x - rest[j]) + p[j]"""
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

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
        subprocess.run([str(B.BUILD / "venv/bin/python"), str(Path(__file__).with_name("assets.py")), name], check=True)
    return dict(np.load(f))


class _Rest(dict):
    def __missing__(self, kind):
        self[kind] = assets(kind)["REST"]
        return self[kind]


REST = _Rest()                                          # REST["rook"], REST["queen"], REST["pawn_tall"], ...: 31 x 3, heads of the bones, metres;  or player.rest
HEIGHT = dict(rook=2.00, queen=2.08, king=2.20, pawn=1.77, bishop=2.13, knight=2.04, pawn_tall=1.91, pawn_barrel=1.74, pawn_small=1.65, pawn_bull=1.83, pawn_lank=1.83)     # with head, standing on the studs; or player.height
KIDS = {j: [k for k in range(31) if j in (lambda q: [q] + [q := PARENT[q] for _ in range(12) if q >= 0])(k)] for j in range(31)}                                               # every joint with all that hangs on it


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
    loose, stiff = (1.09, 1.07), 1.8e-6                # more cloth than the body needs, and how easily it folds (smaller = stiffer)

    def __init__(self, kind, side, square, keeper=None, build=None):
        """kind: one of the six pieces;  square: on his back;  build: which body (pawns get theirs from the file of the square, see body.PAWNS)"""
        self.kind, self.side, self.square = kind, side, square
        self.build = build or (B.PAWNS[square[0]] if kind == "pawn" else kind)
        self.keeper = (kind == "king") if keeper is None else keeper
        self.a = assets(self.build + "_gk" * self.keeper)
        self.height = float(self.a["V"][:, 2].max())    # with head, standing on the studs
        self.rest = self.a["REST"]
        self.fing = SK.Fingers(self.a["JREST"], self.a["TIPS"], (J["LeftHand"], J["RightHand"]))

    def duals(self, R, root, hands=("relaxed", "relaxed")):
        full = np.concatenate([R, self.fing.turns(hands), (R[J["Neck1"]] @ R[J["Head"]])[None]])
        G, p = fk(self.a["JREST"], full, root, self.a["JPAR"])
        return SK.duals(G, p, self.a["JREST"])

    def hidden(self, joints):
        """what is left out when these joints (names) and all that hangs on them are not drawn -> masks for the points of skin + shirt + shorts and of the pen lines"""
        js = {k for n in ([joints] if isinstance(joints, str) else joints) for k in KIDS[J[n]]}
        kids = set(js)
        for k in range(31, len(self.a["JPAR"])):        # fingers
            if int(self.a["JPAR"][k]) in kids:
                kids.add(k)
        kids = np.array(sorted(kids))
        m = [(self.a[g + "w4"] * np.isin(self.a[g + "i4"], kids)).sum(1) > .5 for g in ("", "shirt_", "shorts_", "ink_")]
        return np.concatenate(m[:3]), m[3]

    def part(self, name, Q):
        a, k = self.a, name + "_" if name else ""
        return SK.dqs(a[k + "V"], a[k + "i4"], a[k + "w4"], Q)

    # ---- cloth ------------------------------------------------------------------------------------------------------------------------
    def garments(self):
        if not hasattr(self, "_g"):
            a, r = self.a, self.rest
            V = a["shirt_V"].astype(float)
            ramp = lambda x, p, q: (lambda t: t * t * (3 - 2 * t))(np.clip((x - p) / (q - p), 0, 1))
            # the collar is held, the cloth round it a little
            col = (a["shirt_e"] < 1e-4) & (V[:, 2] > r[J["Spine1"], 2] + .06) & (np.abs(V[:, 0]) < abs(r[J["LeftArm"], 0]) * .95)
            d = cKDTree(V[col]).query(V)[0]
            pin = np.where(d < .003, 1.0, .35 * (1 - ramp(d, .008, .050)))
            top = r[J["LowerBack"], 2]
            gap = .0055 + .0045 * (1 - ramp(V[:, 2], top - .03, top + .11))
            # shoulders and sleeves lie close, the printed square on the back stays flat
            arm = (a["shirt_w4"] * np.isin(a["shirt_i4"], [J[k] for k in JOINTS if "Arm" in k])).sum(1)
            z1 = r[J["Spine1"], 2]
            far = np.where(arm > .3, .017, np.where(V[:, 2] > r[J["LeftArm"], 2] - .02, .014, 9.0))
            back = (V[:, 1] < -.02) & (np.abs(V[:, 0]) < .125) & (V[:, 2] > z1 - .10) & (V[:, 2] < z1 + .17)
            far = np.where(back, .015, far)
            far = np.minimum(far, .034 + 1.2 * np.maximum(0, V[:, 2] - V[:, 2].min() - .06))                 # the hem flutters, but it is no skirt
            pin = np.maximum(pin, .045 * back)
            ax = lambda i, j: (r[J[i]] - r[J[j]]) / np.linalg.norm(r[J[i]] - r[J[j]])
            up = np.where(arm[:, None] > .5, np.where(V[:, :1] < 0, ax("LeftArm", "LeftForeArm"), ax("RightArm", "RightForeArm")), [0, 0, 1.0])
            self._g = dict(shirt=CL.Cloth(V, a["shirt_F"], pin, gap, a["body_F"], a["body_V"], far=far, up=up, loose=self.loose[0], cb=self.stiff, drag=1.15))
            hem = V[:, 2].min()
            V = a["shorts_V"].astype(float)
            z = V[:, 2].max() - V[:, 2]
            pin = 1.0 * (z < .028) + .15 * (z >= .028) * (1 - ramp(z, .028, .055))
            up = np.where(z[:, None] > .16, np.where(V[:, :1] < 0, ax("LeftUpLeg", "LeftLeg"), ax("RightUpLeg", "RightLeg")), [0, 0, 1.0])
            self._g["shorts"] = CL.Cloth(V, a["shorts_F"], pin, np.full(len(V), .0050), a["body_F"], a["body_V"], up=up, far=np.where(V[:, 2] > hem - .012, .0135, np.where(V[:, 2] > hem - .05, .0135 + (hem - .012 - V[:, 2]) * 2.2, 9.0)), loose=self.loose[1], cb=self.stiff)
        return self._g

    def bake(self, R, root, fps=30, hands=("relaxed", "relaxed"), wind=(0, 0, 0), gust=.25, roll=26, hold=14, n=14, floor=.004):
        """R[f, 31, 3, 3], root[f, 3] -> Baked: motion and falling cloth.  roll: frames from the rest pose into the first one, hold: frames to settle in it
        floor: height of the ground, for the cloth of a man who lies on it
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
            seq.append((np.stack([s([k]).as_matrix()[0] for s in sl]), root[0] - v0 * (roll + hold - i) + [0, 0, max(0.0, self.rest[0, 2] - root[0, 2]) * (1 - k)]))
        seq += [(R[f], root[f]) for f in range(len(R))]
        Q = [self.duals(r_, p_, hands(max(0, i - roll - hold)) if callable(hands) else hands) for i, (r_, p_) in enumerate(seq)]
        body = [self.part("body", q) for q in Q]
        nor = [RA.normals(b, self.a["body_F"]) for b in body]
        W = wind if callable(wind) else (lambda f: wind)
        out, under = {}, []
        for g in ("shorts", "shirt"):
            c = self.garments()[g]
            out[g] = np.stack(c.run(((self.part(g, q), b, m) for q, b, m in zip(Q, body, nor)), fps, lambda i: W(max(0, i - roll - hold)), gust, n, settle=roll + hold, heights=under, floor=lambda i: floor if i >= roll else -9.0))
        return Baked(self, R, root, fps, Q[roll + hold:], out, hands)


class Baked:
    """a played motion: at(i) gives the places of all points in frame i (i may lie between two frames)"""

    def __init__(self, player, R, root, fps, Q, cloth, hands):
        self.player, self.R, self.root, self.fps, self.Q, self.cloth, self.hands = player, R, root, fps, Q, cloth, hands
        self.n = len(R)
        self.move = np.zeros(3)                         # the whole figure, moved in the world

    def before(self, i):
        return i if isinstance(i, tuple) else max(0, i - 1)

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
        """-> dict(skin=..., shirt=..., shorts=..., ink=..., inkn=...) of points in metres (ink: the pen lines on the body, inkn: their normals)"""
        Q, a = self.quats(i), self.player.a
        out = dict(skin=self.player.part("", Q), ink=self.player.part("ink", Q))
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
        if self.move.any():
            out = {k: v + self.move.astype(np.float32) for k, v in out.items()}
        out["inkn"] = SK.rotate(a["ink_N"], a["ink_i4"], a["ink_w4"], Q)
        return out
