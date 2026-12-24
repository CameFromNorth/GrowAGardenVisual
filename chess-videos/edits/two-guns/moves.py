"""Motion for the football scenes: takes of real athletes (CMU motion capture, free to use) on the skeleton of the players.
A motion is (R[f, 31, 3, 3], root[f, 3]): local rotations against the rest pose, every joint frame aligned with the world there; metres, z up, the rest pose faces +y.
The raw data stays outside the project; the pieces used by the film are baked into build/."""
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = Path("/home/user/una-dinosauria/cmu-mocap/data")
RIG = Path("/home/user/makehumancommunity/mpfb2/src/mpfb/data/rigs/standard/rig.cmu_mb.json")

JOINTS = ("Hips LHipJoint LeftUpLeg LeftLeg LeftFoot LeftToeBase RHipJoint RightUpLeg RightLeg RightFoot RightToeBase LowerBack Spine Spine1 Neck Neck1 Head "
          "LeftShoulder LeftArm LeftForeArm LeftHand LeftFingerBase LeftHandFinger1 LThumb RightShoulder RightArm RightForeArm RightHand RightFingerBase RightHandFinger1 RThumb").split()
J = {n: i for i, n in enumerate(JOINTS)}
N = len(JOINTS)


def _rig():
    d = json.load(open(RIG))
    P = [J[d[n]["parent"]] if d[n].get("parent") else -1 for n in JOINTS]
    f = lambda v: np.array([-v[0], -v[1], v[2]])            # turned round: faces +y, left is -x
    H = np.array([f(d[n]["head"]["default_position"]) for n in JOINTS])
    T = np.array([f(d[n]["tail"]["default_position"]) for n in JOINTS])
    return P, H, T


PARENT, REST, TAIL = _rig()                             # the rig as it comes; the bodies of the players have their own bones
sys.path.insert(0, str(ROOT / "build/edits/two-guns/players"))                     # a copy that does not change under the film, see squad.py
import body                                             # noqa: E402

body.BUILD = ROOT / "build/edits/two-guns/players"
import players                                          # noqa: E402

assert list(players.JOINTS) == JOINTS and list(players.PARENT) == PARENT


@lru_cache(None)
def bones(kind):
    """rest places of the joints of this player (metres, studs on z = 0)"""
    return np.asarray(players.REST[kind], float)


@lru_cache(None)
def leg(kind):
    r = bones(kind)
    return float(np.linalg.norm(r[J["LeftLeg"]] - r[J["LeftUpLeg"]]) + np.linalg.norm(r[J["LeftFoot"]] - r[J["LeftLeg"]]))


# ------------------------------------------------------------------ rotations
def rx(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def between(a, b):
    """shortest turn from a to b"""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -.99999:
        o = np.cross(a, [1, 0, 0]) if abs(a[0]) < .9 else np.cross(a, [0, 1, 0])
        return axis(o, 180)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def axis(n, deg):
    n = np.asarray(n, float) / np.linalg.norm(n)
    a = math.radians(deg)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def quat(R):
    """rotation matrices (..., 3, 3) -> unit quaternions (w, x, y, z)"""
    R = np.asarray(R)
    m = R.reshape(-1, 3, 3)
    q = np.empty((len(m), 4))
    t = np.stack([1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2], 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], 1)
    k = t.argmax(1)
    s = .5 / np.sqrt(np.maximum(t[np.arange(len(m)), k], 1e-12))
    a = np.stack([m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], 1)
    b = np.stack([m[:, 1, 0] + m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 2, 1] + m[:, 1, 2]], 1)
    for i, (c, f) in enumerate(((0, lambda n: (t[n, 0], a[n, 0], a[n, 1], a[n, 2])), (1, lambda n: (a[n, 0], t[n, 1], b[n, 0], b[n, 1])), (2, lambda n: (a[n, 1], b[n, 0], t[n, 2], b[n, 2])), (3, lambda n: (a[n, 2], b[n, 1], b[n, 2], t[n, 3])))):
        n = np.flatnonzero(k == c)
        if len(n):
            q[n] = np.stack(f(n), 1) * s[n, None]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q.reshape(R.shape[:-2] + (4,))


def mat(q):
    q = np.asarray(q)
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def slerp(A, B, k):
    """between two sets of rotations; k scalar or broadcastable to A.shape[:-2]"""
    a, b = quat(A), quat(B)
    d = (a * b).sum(-1, keepdims=True)
    b = np.where(d < 0, -b, b)
    d = np.clip(np.abs(d), 0, 1)
    k = np.asarray(k, float)
    k = np.broadcast_to(k, a.shape[:-1])[..., None]
    t = np.arccos(d)
    s = np.sin(t)
    near = s < 1e-4
    wa = np.where(near, 1 - k, np.sin((1 - k) * t) / np.where(near, 1, s))
    wb = np.where(near, k, np.sin(k * t) / np.where(near, 1, s))
    return mat(wa * a + wb * b)


# ------------------------------------------------------------------ takes
C = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])      # BVH (y up, faces +z, left +x) -> ours
UNIT = .0254 / .45                                          # length unit of the CMU files


def read(path):
    """BVH -> names, parents, offsets, frames of (channels)"""
    names, par, off, chan, stack, end = [], [], [], [], [], False
    it = iter(open(path))
    for l in it:
        w = l.split()
        if not w:
            continue
        if w[0] in ("ROOT", "JOINT"):
            names.append(w[1])
            par.append(stack[-1] if stack else -1)
            cur = len(names) - 1
        elif w[0] == "End":
            end = True
        elif w[0] == "{":
            stack.append(-2 if end else cur)
        elif w[0] == "}":
            stack.pop()
            end = False
        elif w[0] == "OFFSET" and not end:
            off.append([float(x) for x in w[1:4]])
        elif w[0] == "CHANNELS":
            chan.append(w[2:])
        elif w[0] == "Frames:":
            next(it)
            break
    a = np.array([[float(x) for x in l.split()] for l in it if l.strip()], np.float32)
    return names, par, np.array(off), chan, a


@lru_cache(maxsize=96)
def take(name, fps=60, kind="rook"):
    """'75_16' -> (R, root) on our skeleton, resampled to fps (120 in the files); the way is scaled to the legs of this player"""
    names, par, off, chan, a = read(DATA / f"{int(name.split('_')[0]):03d}" / f"{name}.bvh")
    a = a[1:][:: 120 // fps].astype(float)                  # the first frame is a T-pose
    n = len(a)
    loc = np.zeros((n, len(names), 3, 3))
    c = 0
    root = None
    for j, ch in enumerate(chan):
        v = a[:, c:c + len(ch)]
        c += len(ch)
        if len(ch) == 6:
            root = v[:, :3]
            v = v[:, 3:]
        z, y, x = np.radians(v[:, 0]), np.radians(v[:, 1]), np.radians(v[:, 2])       # Zrotation Yrotation Xrotation
        cz, sz, cy, sy, cx, sx = np.cos(z), np.sin(z), np.cos(y), np.sin(y), np.cos(x), np.sin(x)
        loc[:, j] = np.stack([cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx, sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx, -sy, cy * sx, cy * cx], -1).reshape(n, 3, 3)
    G = np.zeros_like(loc)
    for j, p in enumerate(par):
        G[:, j] = loc[:, j] if p < 0 else G[:, p] @ loc[:, j]
    G = C @ G @ C.T
    src = {("LeftHandFinger1" if k == "LeftHandIndex1" else "RightHandFinger1" if k == "RightHandIndex1" else k): i for i, k in enumerate(names)}
    # rest directions differ (legs apart, arms sideways there): turn our rest limbs onto theirs
    kid = dict(LeftUpLeg="LeftLeg", LeftLeg="LeftFoot", RightUpLeg="RightLeg", RightLeg="RightFoot", LeftArm="LeftForeArm", LeftForeArm="LeftHand", RightArm="RightForeArm", RightForeArm="RightHand")
    A = {k: np.eye(3) for k in JOINTS}
    for k, m in kid.items():
        A[k] = between(REST[J[m]] - REST[J[k]], C @ off[src[m]])
    for s in ("Left", "Right"):
        for k in (f"{s}Hand", f"{s}FingerBase", f"{s}HandFinger1", f"{s[0]}Thumb"):
            A[k] = A[f"{s}ForeArm"]
    T = np.stack([G[:, src[k]] @ A[k] for k in JOINTS], 1)
    R = np.empty_like(T)
    for j, p in enumerate(PARENT):
        R[:, j] = T[:, j] if p < 0 else np.swapaxes(T[:, p], -1, -2) @ T[:, j]
    src_leg = lambda s: np.linalg.norm(off[src[f"{s}Leg"]]) + np.linalg.norm(off[src[f"{s}Foot"]])
    k = leg(kind) / (.5 * (src_leg("Left") + src_leg("Right")))
    root = (C @ (root * k).T).T
    P, _ = fk(R, root, kind)
    lo = np.minimum(P[:, J["LeftToeBase"], 2], P[:, J["RightToeBase"], 2])
    root[:, 2] -= np.percentile(lo, 12) - bones(kind)[J["LeftToeBase"], 2]          # feet on the floor
    return R, root


def fk(R, root, kind="rook"):
    """-> joint positions (f, 31, 3), global rotations"""
    R, root, REST = np.asarray(R), np.asarray(root), bones(kind)
    G, P = np.empty_like(R), np.empty(R.shape[:-2] + (3,))
    for j, p in enumerate(PARENT):
        if p < 0:
            G[..., j, :, :], P[..., j, :] = R[..., j, :, :], root
        else:
            G[..., j, :, :] = G[..., p, :, :] @ R[..., j, :, :]
            P[..., j, :] = P[..., p, :] + (G[..., p, :, :] @ (REST[j] - REST[p])[:, None])[..., 0]
    return P, G


# ------------------------------------------------------------------ working with takes
def sample(m, t, fps=60):
    """pose of a motion at time t (seconds): (R, root)"""
    R, r = m
    x = min(max(t * fps, 0), len(R) - 1.001)
    i = int(x)
    k = x - i
    return slerp(R[i], R[i + 1], k), r[i] * (1 - k) + r[i + 1] * k


def turned(pose, yaw, about=None):
    """a pose turned round the vertical through `about` (default: its own hips)"""
    R, r = pose
    R = R.copy()
    Z = rz(yaw)
    R[0] = Z @ R[0]
    c = np.asarray(r if about is None else about, float)
    return R, c * [1, 1, 0] + Z @ (r - c * [1, 1, 0])


def heading(m, t0, t1, fps=60):
    """yaw of the way between two times (0 = +y, left positive)"""
    a, b = m[1][int(t0 * fps)], m[1][min(len(m[1]) - 1, int(t1 * fps))]
    return -math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))


SWAP = np.array([J[n.replace("Left", "@").replace("Right", "Left").replace("@", "Right")] if n[:4] in ("Left", "Righ") else J[("R" if n[0] == "L" else "L") + n[1:]] if n in ("LHipJoint", "RHipJoint", "LThumb", "RThumb") else J[n] for n in JOINTS])


def mirror(m):
    """left and right change places"""
    R, r = m
    F = np.diag([-1.0, 1, 1])
    return F @ R[..., SWAP, :, :] @ F, r * [-1, 1, 1]


def mix(a, b, k):
    """between two poses; k may be an array over the joints"""
    kr = float(np.mean(k)) if np.ndim(k) else k
    return slerp(a[0], b[0], k), a[1] * (1 - kr) + b[1] * kr


def group(**w):
    """weights over the joints: group(arms=1, legs=.5, spine=0, head=0)"""
    k = np.zeros(N)
    for i, n in enumerate(JOINTS):
        g = "head" if n in ("Neck", "Neck1", "Head") else "arms" if any(x in n for x in ("Shoulder", "Arm", "Hand", "Finger", "Thumb")) else "spine" if n in ("LowerBack", "Spine", "Spine1") else "hips" if n == "Hips" else "legs"
        side = n.replace("LHip", "Left").replace("RHip", "Right").replace("LThumb", "Left").replace("RThumb", "Right")
        k[i] = w.get(("left" if side.startswith("Left") else "right" if side.startswith("Right") else "") + "_" + g, w.get(g, 0))
    return k


def bend(pose, joint, pitch=0.0, roll=0.0, twist=0.0):
    """turn one joint further, in the frame of the hips' heading: pitch forward, roll to his right, twist to his left"""
    R, r = pose
    R = R.copy()
    for n, q in (joint.items() if isinstance(joint, dict) else ((joint, 1.0),)):
        R[J[n]] = rz(twist * q) @ rx(-pitch * q) @ ry(roll * q) @ R[J[n]]
    return R, r


SPINE = dict(LowerBack=.3, Spine=.35, Spine1=.35)
NECK = dict(Neck=.35, Neck1=.3, Head=.35)


def lean(pose, pitch=0.0, roll=0.0, foot=True, kind="rook"):
    """the whole body leans (in its own heading), standing on its lowest foot"""
    R, r = pose
    h = R[0]
    f = h @ np.array([0, 1.0, 0])
    a = -math.degrees(math.atan2(f[0], f[1]))
    T = rz(a) @ rx(-pitch) @ ry(roll) @ rz(-a)
    P, _ = fk(R, r, kind)
    c = P[J["LeftToeBase"]] if P[J["LeftToeBase"], 2] < P[J["RightToeBase"], 2] else P[J["RightToeBase"]]
    c = c * [1, 1, 0] if foot else r
    R = R.copy()
    R[0] = T @ R[0]
    return R, c + T @ (r - c)


def stretch(pose, k, joints=None, ref=None):
    """push a pose away from standing: k > 1 = stronger"""
    R, r = pose
    base = STAND if ref is None else ref
    w = np.full(N, float(k)) if np.ndim(k) == 0 else np.asarray(k, float)
    w[0] = 1.0
    a, b = quat(base), quat(R)
    d = (a * b).sum(-1, keepdims=True)
    b = np.where(d < 0, -b, b)
    t = np.arccos(np.clip(np.abs(d), 0, 1))
    s_ = np.sin(t)
    ok = s_ > 1e-4
    kk = w[:, None]
    q = np.where(ok, (np.sin((1 - kk) * t) * a + np.sin(kk * t) * b) / np.where(ok, s_, 1), b)
    return mat(q), r


def on_ground(pose, z=0.0, kind="rook"):
    """lowest point of the feet, hands, knees and seat on the floor"""
    R, r = pose
    P, G = fk(R, r, kind)
    b = bones(kind)
    sole = np.array([0, 0, -1.0])
    low = []
    for n in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"):              # the sole under ankle and ball of the foot, wherever the foot points
        low.append(P[J[n], 2] + min(-.045, (G[J[n]] @ (sole * b[J[n], 2]))[2]))
    for n, rad in (("LeftLeg", .065), ("RightLeg", .065), ("Hips", .13), ("LeftHand", .04), ("RightHand", .04), ("Spine1", .13), ("LeftForeArm", .045), ("RightForeArm", .045), ("Head", .02)):
        low.append(P[J[n], 2] - rad)
    r = r.copy()
    r[2] += z - min(low)
    return R, r


# ------------------------------------------------------------------ poses by hand
DOWN = np.array([0, 0, -1.0])
A_ = {}
for _s in ("Left", "Right"):
    for _a, _b in (("UpLeg", "Leg"), ("Leg", "Foot"), ("Arm", "ForeArm"), ("ForeArm", "Hand")):
        A_[_s + _a] = between(REST[J[_s + _b]] - REST[J[_s + _a]], DOWN)

ZERO = dict(yaw=0, pitch=0, roll=0, sp=0, sr=0, st=0, hp=0, hy=0, hr=0,
            lf=0, la=4, lr=0, lk=4, lp=0, rf=0, ra=4, rr=0, rk=4, rp=0,
            Lf=0, La=10, Lt=0, Le=12, Lw=0, Rf=0, Ra=10, Rt=0, Re=12, Rw=0, fist=30, x=0, y=0, z=None)


def posed(**kw):
    """a pose from angles (degrees).  Hips: yaw (left +), pitch (forward +), roll (to his right +).  Spine sp sr st, head hp hy hr the same way, on top.
    Legs l*/r*: f forward, a apart, r turned out, k knee, p toes down.  Arms L*/R*: f forward, a sideways, t turned in, e elbow, w wrist.  x y z: hips (z None = stand on the floor)"""
    p = dict(ZERO, **kw)
    G = [None] * N
    H = rz(p["yaw"]) @ rx(-p["pitch"]) @ ry(p["roll"])
    G[0] = G[J["LHipJoint"]] = G[J["RHipJoint"]] = H
    g = H
    for n, w in SPINE.items():
        g = g @ rz(p["st"] * w) @ rx(-p["sp"] * w) @ ry(p["sr"] * w)
        G[J[n]] = g
    chest = g
    for n, w in NECK.items():
        g = g @ rz(p["hy"] * w) @ rx(-p["hp"] * w) @ ry(p["hr"] * w)
        G[J[n]] = g
    for s_, c, q in (("Left", "l", 1), ("Right", "r", -1)):
        T = H @ rx(p[c + "f"]) @ ry(q * p[c + "a"]) @ rz(q * p[c + "r"])
        G[J[s_ + "UpLeg"]] = T @ A_[s_ + "UpLeg"]
        T = T @ rx(-p[c + "k"])
        G[J[s_ + "Leg"]] = T @ A_[s_ + "Leg"]
        T = T @ rx(-p[c + "p"])
        G[J[s_ + "Foot"]] = T
        G[J[s_ + "ToeBase"]] = T @ rx(min(35, max(0, p[c + "p"] - 20) * .3))
    for s_, c, q in (("Left", "L", 1), ("Right", "R", -1)):
        el = math.degrees(math.acos(max(-1, min(1, math.cos(math.radians(p[c + "f"])) * math.cos(math.radians(p[c + "a"]))))))
        up = .28 * max(0, el - 40)
        S = chest @ ry(q * up * abs(math.sin(math.radians(min(90, abs(p[c + "a"])))))) @ rx(.3 * up * math.sin(math.radians(max(-90, min(90, p[c + "f"])))))
        G[J[s_ + "Shoulder"]] = S
        T = chest @ rx(p[c + "f"]) @ ry(q * p[c + "a"]) @ rz(-q * p[c + "t"])
        G[J[s_ + "Arm"]] = T @ A_[s_ + "Arm"]
        T = T @ rx(p[c + "e"])
        G[J[s_ + "ForeArm"]] = T @ A_[s_ + "ForeArm"]
        W_ = T @ rx(p[c + "w"]) @ A_[s_ + "ForeArm"]
        G[J[s_ + "Hand"]] = G[J[f"{s_[0]}Thumb"]] = W_
        G[J[s_ + "FingerBase"]] = W_ @ axis([1, 0, 0], p["fist"] * .5)
        G[J[s_ + "HandFinger1"]] = W_ @ axis([1, 0, 0], p["fist"])
    R = np.stack([G[j] if q < 0 else G[q].T @ G[j] for j, q in enumerate(PARENT)])
    r = np.array([p["x"], p["y"], 0.0 if p["z"] is None else p["z"]], float)
    return on_ground((R, r), kind=p.get("kind", "rook")) if p["z"] is None else (R, r)


STAND = posed()[0]
_k = {}


def keyed(name, b, keys, **const):
    """a hand-made motion: keys = [(beat, dict(...)), ...]; every value runs smoothly through its own keys and never swings over"""
    from scipy.interpolate import PchipInterpolator
    if name not in _k:
        tr = {}
        for t, d in keys:
            for n, v in d.items():
                tr.setdefault(n, []).append((t, v))
        _k[name] = {n: (PchipInterpolator([a for a, _ in v], [q for _, q in v], extrapolate=False) if len(v) > 1 else None, v[0], v[-1]) for n, v in tr.items()}
    out = {}
    for n, (f, a, z) in _k[name].items():
        out[n] = a[1] if b <= a[0] or f is None else z[1] if b >= z[0] else float(f(b))
    return posed(**dict(out, **const))


def reach(pose, limb, target, pole=None, k=1.0, kind="rook"):
    """two-bone IK: limb "LeftFoot", "RightFoot", "LeftHand", "RightHand" goes to a place in the world; pole: direction in which the knee or elbow points"""
    R, r = pose
    P, G = fk(R, r, kind)
    a, b = (limb.replace("Foot", "UpLeg"), limb.replace("Foot", "Leg")) if limb.endswith("Foot") else (limb.replace("Hand", "Arm"), limb.replace("Hand", "ForeArm"))
    A, B, E = P[J[a]], P[J[b]], P[J[limb]]
    t = E + (np.asarray(target, float) - E) * k
    l1, l2 = np.linalg.norm(B - A), np.linalg.norm(E - B)
    d = t - A
    L = min(np.linalg.norm(d), (l1 + l2) * .999)
    u = d / np.linalg.norm(d)
    p = (np.asarray(pole, float) if pole is not None else B - A)
    p = p - u * (p @ u)
    if np.linalg.norm(p) < 1e-4:
        p = np.cross(u, [1, 0, 0])
    p /= np.linalg.norm(p)
    c = (l1 * l1 + L * L - l2 * l2) / (2 * l1 * L)
    m = A + u * l1 * c + p * l1 * math.sqrt(max(0, 1 - c * c))
    G = G.copy()
    G1 = between(B - A, m - A) @ G[J[a]]
    G2 = between(E - B, A + u * L - m) @ G[J[b]]
    R = R.copy()
    R[J[a]] = G[PARENT[J[a]]].T @ G1
    R[J[b]] = G1.T @ G2
    R[J[limb]] = G2.T @ G[J[limb]]
    return R, r


if __name__ == "__main__":
    import sys
    for n in sys.argv[1:]:
        R, r = take(n)
        v = np.linalg.norm(np.diff(r, axis=0), axis=1) * 60
        print(n, len(R), "frames at 60, %.1f s" % (len(R) / 60), "speed max %.1f m/s, hips %.2f..%.2f m" % (np.percentile(v, 98), r[:, 2].min(), r[:, 2].max()))
