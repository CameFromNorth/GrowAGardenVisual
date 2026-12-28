"""The athletes' bodies: MPFB base mesh + morph targets (CC0 assets, read from the clone, never copied into the repository) -> build/edits/players/<kind>.npz

Metres, z up, facing +y (left = -x), studs of the boots on z = 0.  Rest pose = the A-pose of the mesh.  In the rest pose every joint frame is the world frame."""
import gzip
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(os.environ.get("PLAYERS_BUILD", ROOT / "build/edits/players"))
DATA = Path(os.environ.get("MPFB_DATA", "/home/user/makehumancommunity/mpfb2/src/mpfb/data"))

JOINTS = ["Hips", "LHipJoint", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "RHipJoint", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase", "LowerBack", "Spine", "Spine1",
          "Neck", "Neck1", "Head", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftFingerBase", "LeftHandFinger1", "LThumb",
          "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightFingerBase", "RightHandFinger1", "RThumb"]
PARENT = [-1, 0, 1, 2, 3, 4, 0, 6, 7, 8, 9, 0, 11, 12, 13, 14, 15, 13, 17, 18, 19, 20, 21, 20, 13, 24, 25, 26, 27, 28, 27]
J = {n: i for i, n in enumerate(JOINTS)}
PAWNS = dict(a="pawn_tall", b="pawn_lank", c="pawn_barrel", d="pawn", e="pawn_bull", f="pawn_small", g="pawn_bull", h="pawn_lank")      # file -> build: one family, every one another man
KINDS = ("rook", "queen", "king", "pawn", "bishop", "knight", "pawn_tall", "pawn_barrel", "pawn_small", "pawn_bull", "pawn_lank")
SOLE = .025                                             # the bare foot stands this high: sole and studs

# muscle 0..1, weight 0..1 (.5 = average), ideal proportions 0..1, height of the figure up to the crown of a human head in metres, extra targets
MAKE = dict(
    rook=dict(muscle=.86, weight=.44, ideal=1.0, tall=1.87, t={"torso/torso-vshape-incr": .50, "torso/measure-waist-circ-decr": .22, "torso/measure-shoulder-dist-incr": .45}),
    queen=dict(muscle=.74, weight=.36, ideal=1.0, tall=1.92, t={"torso/torso-vshape-incr": .45, "torso/measure-waist-circ-decr": .75, "torso/measure-shoulder-dist-incr": .30, "arms/measure-upperarm-length-incr": .20}),
    king=dict(muscle=.90, weight=.52, ideal=.9, tall=1.96, t={"torso/torso-vshape-incr": .50, "torso/measure-waist-circ-decr": .25, "torso/measure-shoulder-dist-incr": .55, "arms/measure-upperarm-length-incr": .35, "arms/measure-lowerarm-length-incr": .35}),
    pawn=dict(muscle=.92, weight=.62, ideal=.35, tall=1.64, t={"torso/torso-vshape-incr": .35, "torso/measure-shoulder-dist-incr": .30, "legs/measure-thigh-circ-incr": .35, "legs/measure-calf-circ-incr": .35}),
    pawn_tall=dict(muscle=.62, weight=.20, ideal=.85, tall=1.80, t={"torso/measure-waist-circ-decr": .30, "arms/measure-upperarm-length-incr": .25, "arms/measure-lowerarm-length-incr": .25}),
    pawn_barrel=dict(muscle=.72, weight=1.0, ideal=.10, tall=1.60, t={"torso/torso-scale-depth-incr": .45, "torso/measure-waist-circ-incr": .75, "torso/torso-scale-horiz-incr": .45, "stomach/stomach-pregnant-incr": .42, "legs/measure-thigh-circ-incr": .5, "legs/measure-calf-circ-incr": .5}),
    pawn_small=dict(muscle=.84, weight=.46, ideal=.25, tall=1.49, t={"torso/torso-vshape-incr": .30, "legs/measure-calf-circ-incr": .30}),
    pawn_bull=dict(muscle=1.0, weight=.64, ideal=.55, tall=1.71, t={"torso/torso-vshape-incr": .80, "torso/measure-shoulder-dist-incr": .85, "torso/torso-muscle-pectoral-incr": .8, "torso/torso-muscle-dorsi-incr": .6, "legs/measure-thigh-circ-incr": .3}),
    pawn_lank=dict(muscle=.74, weight=.34, ideal=1.0, tall=1.71, t={"torso/torso-vshape-incr": .35, "torso/measure-waist-circ-decr": .45, "torso/torso-scale-vert-decr": .35, "arms/measure-lowerarm-length-incr": .35}),
    bishop=dict(muscle=.62, weight=.22, ideal=1.0, tall=1.95, t={"torso/torso-vshape-incr": .30, "torso/measure-waist-circ-decr": .55, "arms/measure-upperarm-length-incr": .25, "arms/measure-lowerarm-length-incr": .25}),
    knight=dict(muscle=1.0, weight=.55, ideal=.9, tall=1.90, t={"torso/torso-vshape-incr": .65, "torso/measure-waist-circ-decr": .20, "torso/measure-shoulder-dist-incr": .60, "neck/measure-neck-circ-incr": .8, "torso/torso-muscle-pectoral-incr": .6}),
)
ALL = {"legs/measure-upperleg-height-incr": .62, "legs/measure-lowerleg-height-incr": .74, "legs/l-lowerleg-muscle-incr": .55, "legs/r-lowerleg-muscle-incr": .55, "legs/l-upperleg-muscle-incr": .45,
       "legs/r-upperleg-muscle-incr": .45, "hands/l-hand-scale-incr": .45, "hands/r-hand-scale-incr": .45, "feet/l-foot-scale-incr": .30, "feet/r-foot-scale-incr": .30, "arms/l-upperarm-shoulder-muscle-incr": .60,
       "arms/r-upperarm-shoulder-muscle-incr": .60, "arms/l-lowerarm-muscle-incr": .75, "arms/r-lowerarm-muscle-incr": .75, "arms/l-upperarm-muscle-incr": .65, "arms/r-upperarm-muscle-incr": .65, "hip/hip-scale-horiz-decr": .25}


@lru_cache(1)
def base():
    """vertices (decimetres, y up), quads of the body, groups"""
    v, groups, g = [], {}, None
    for l in open(DATA / "3dobjs/base.obj"):
        if l.startswith("v "):
            v.append([float(x) for x in l.split()[1:4]])
        elif l.startswith("g "):
            g = l.split()[1]
        elif l.startswith("f "):
            groups.setdefault(g, []).append([int(q.split("/")[0]) - 1 for q in l.split()[1:]])
    return np.array(v), {k: np.array(f, np.int32) for k, f in groups.items()}


@lru_cache(None)
def target(name):
    i, d = [], []
    for l in gzip.open(DATA / f"targets/{name}.target.gz", "rt"):
        q = l.split()
        if len(q) == 4 and q[0][0] != "#":
            i.append(int(q[0]))
            d.append([float(x) for x in q[1:]])
    return np.array(i, np.int64), np.array(d).reshape(-1, 3)


def morph(kind):
    m = MAKE[kind]
    v = base()[0].copy()

    def add(name, w):
        if abs(w) > 1e-6:
            i, d = target(name)
            v[i] += w * d
    for r in ("african", "asian", "caucasian"):
        add(f"macrodetails/{r}-male-young", 1 / 3)
    mu = [("averagemuscle", 2 * (1 - m["muscle"])), ("maxmuscle", 2 * m["muscle"] - 1)] if m["muscle"] >= .5 else [("minmuscle", 1 - 2 * m["muscle"]), ("averagemuscle", 2 * m["muscle"])]
    we = [("averageweight", 2 * (1 - m["weight"])), ("maxweight", 2 * m["weight"] - 1)] if m["weight"] >= .5 else [("minweight", 1 - 2 * m["weight"]), ("averageweight", 2 * m["weight"])]
    for a, x in mu:
        for b, y in we:
            add(f"macrodetails/universal-male-young-{a}-{b}", x * y)
            add(f"macrodetails/proportions/male-young-{a}-{b}-idealproportions", x * y * m["ideal"])
    for k, w in {**ALL, **m["t"]}.items():
        if k not in m.get("without", ()):
            add(k, w)
    return v


def turn(v, s):
    """decimetres, y up, facing +z -> metres, z up, facing +y"""
    return np.stack([-v[:, 0], v[:, 2], v[:, 1]], 1) * s


def bones_of(name):
    r = json.load(open(DATA / f"rigs/standard/rig.{name}.json"))
    return r.get("bones", r)


def rig():
    return bones_of("cmu_mb")


def weights(name, bones, n):
    w = json.load(open(DATA / f"rigs/standard/weights.{name}.json"))["weights"]
    W = np.zeros((n, len(bones)))
    for j, b in enumerate(bones):
        a = w.get(b)
        if a:
            a = np.array(a)
            W[a[:, 0].astype(int), j] = a[:, 1]
    return W


def heads(v, bones):
    """head of every bone in the units of v"""
    _, g = base()
    r = rig()
    out = []
    for b in bones:
        h = r[b]["head"]
        if h["strategy"] == "CUBE":
            out.append(v[np.unique(g[h["cube_name"]])].mean(0))
        else:
            out.append(v[h.get("vertex_indices") or [h["vertex_index"]]].mean(0))
    return np.array(out)


def catmull_clark(quads, n):
    """one step of subdivision of a quad mesh as a sparse matrix (new vertices x old) and the new quads"""
    from scipy.sparse import coo_matrix, csr_matrix, vstack
    nf = len(quads)
    e = np.sort(np.stack([quads, np.roll(quads, -1, 1)], 2).reshape(-1, 2), 1)
    ue, inv = np.unique(e, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    ne = len(ue)
    Fm = csr_matrix((np.full(4 * nf, .25), (np.repeat(np.arange(nf), 4), quads.ravel())), (nf, n))
    fcount = np.bincount(inv, minlength=ne)
    EF = csr_matrix((np.ones(4 * nf), (inv, np.repeat(np.arange(nf), 4))), (ne, nf))
    mid = csr_matrix((np.full(2 * ne, .5), (np.repeat(np.arange(ne), 2), ue.ravel())), (ne, n))
    inner = fcount == 2
    D = lambda a: csr_matrix((a, (np.arange(len(a)), np.arange(len(a)))), (len(a), len(a)))
    Em = D(np.where(inner, .5, 1.0)) @ mid + D(np.where(inner, .25, 0.0)) @ EF @ Fm
    # vertices
    val = np.bincount(ue.ravel(), minlength=n).astype(float)
    bval = np.bincount(ue[~inner].ravel(), minlength=n)
    used = np.bincount(quads.ravel(), minlength=n) > 0
    VF = csr_matrix((np.ones(4 * nf), (quads.ravel(), np.repeat(np.arange(nf), 4))), (n, nf))
    VE = csr_matrix((np.ones(2 * ne), (ue.ravel(), np.repeat(np.arange(ne), 2))), (n, ne))
    q = np.maximum(val, 1)
    A = D(1 / (q * q)) @ VF @ Fm * 1.0 + D(2 / (q * q)) @ VE @ mid + D((q - 3) / q)
    bE = csr_matrix((np.ones(2 * (~inner).sum()), (ue[~inner].ravel(), np.repeat(np.where(~inner)[0], 2))), (n, ne))
    B = D(np.full(n, .5)) + D(np.full(n, .25)) @ bE @ mid
    isb = bval > 0
    Vm = D((used & ~isb).astype(float)) @ A + D((used & isb).astype(float)) @ B
    S = vstack([Vm, Em, Fm]).tocsr()
    E4 = inv.reshape(nf, 4)
    f = np.arange(nf) + n + ne
    new = np.stack([np.stack([quads[:, k], n + E4[:, k], f, n + E4[:, (k + 3) % 4]], 1) for k in range(4)], 1).reshape(-1, 4)
    return S, new.astype(np.int32)


def build(kind):
    """morphed body: rest joints, the coarse quads (for the clothes) and the smooth mesh with skin weights"""
    v = morph(kind)
    _, g = base()
    q = g["body"]
    n = int(q.max()) + 1
    top, low = v[:n, 1].max(), v[:n, 1].min()
    s = MAKE[kind]["tall"] / (top - low)
    x = turn(v, s)
    x[:, 2] += SOLE - low * s
    rest = heads(x, JOINTS)
    W = weights("cmu_mb", JOINTS, len(x))[:n]
    fb = [b for b in bones_of("default") if b.startswith("finger")]
    return dict(kind=kind, V=x[:n], Q=q, W=W, REST=rest, scale=s, all=x, groups=g, fingers=fb)


if __name__ == "__main__":
    for k in KINDS:
        b = build(k)
        w = b["W"].sum(1)
        print("%-7s scale %.4f shoulder width %.2f hip height %.2f knee %.2f neck %.2f weights %.2f-%.2f" % (k, b["scale"], abs(b["REST"][J["LeftArm"], 0] * 2), b["REST"][J["LeftUpLeg"], 2], b["REST"][J["LeftLeg"], 2], b["REST"][J["Neck"], 2], w.min(), w.max()))
    print(b["fingers"][:20])
