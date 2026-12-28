"""Lighter copies of the shared piece meshes (60 000 faces), so that a 3D frame takes seconds.   Runs in the photo_set environment."""
import sys
from pathlib import Path

import fast_simplification as fs
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P                                        # noqa: E402

out = P.BUILD / "mesh"
out.mkdir(parents=True, exist_ok=True)
for k in ("pawn", "knight", "bishop", "rook", "queen", "king"):
    f = open(P.MESH / f"{k}.ply", "rb")
    nv = nf = 0
    head = []
    while True:
        s = f.readline().decode().strip()
        head.append(s)
        if s.startswith("element vertex"):
            nv = int(s.split()[-1])
        if s.startswith("element face"):
            nf = int(s.split()[-1])
        if s == "end_header":
            break
    v = np.frombuffer(f.read(nv * 24), "<f4").reshape(nv, 6)[:, :3].copy()
    t = np.frombuffer(f.read(nf * 13), np.dtype([("n", "u1"), ("i", "<i4", 3)]))["i"].copy()
    # weld equal points first
    _, i, inv = np.unique(np.round(v, 5), axis=0, return_index=True, return_inverse=True)
    v, t = v[i], inv.reshape(-1)[t]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    v2, t2 = fs.simplify(v.astype(np.float32), t.astype(np.int32), target_count=60000)
    n = np.cross(v2[t2[:, 1]] - v2[t2[:, 0]], v2[t2[:, 2]] - v2[t2[:, 0]])
    vn = np.zeros_like(v2)
    for j in range(3):
        np.add.at(vn, t2[:, j], n)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    g = open(out / f"{k}.ply", "wb")
    g.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(v2) + "".join(f"property float {c}\n" for c in ("x", "y", "z", "nx", "ny", "nz")) +
             "element face %d\nproperty list uchar int vertex_indices\nend_header\n" % len(t2)).encode())
    g.write(np.hstack([v2, vn]).astype("<f4").tobytes())
    q = np.zeros(len(t2), np.dtype([("n", "u1"), ("i", "<i4", 3)]))
    q["n"], q["i"] = 3, t2
    g.write(q.tobytes())
    print(k, nv, nf, "->", len(v2), len(t2), head[2:12] if k == "pawn" else "")
