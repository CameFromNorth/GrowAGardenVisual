"""Light versions of the photo_set pieces for stage3d.py: a few thousand triangles instead of a million, so that every picture can be the mean of many moments.
Once: build/edits/photo_set/venv/bin/pip install fast-simplification, then $V meshes.py  ->  build/edits/stoppage-time/m3d/<piece>.npz, .ply"""
from pathlib import Path

import fast_simplification as fs
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SRC, OUT = ROOT / "build/edits/photo_set/mesh", ROOT / "build/edits/stoppage-time/m3d"
SIZE = dict(rook=26000, king=26000, queen=26000, pawn=12000, knight=26000, bishop=16000)


def read(p):
    b = open(p, "rb").read()
    h = b.index(b"end_header") + len(b"end_header\n")
    n = lambda k: int(b[:h].decode().split(f"element {k} ")[1].split()[0])
    v = np.frombuffer(b, "<f4", n("vertex") * 6, h).reshape(-1, 6)
    f = np.frombuffer(b, np.dtype([("n", "u1"), ("i", "<i4", 3)]), n("face"), h + n("vertex") * 24)["i"]
    return v[:, :3].copy(), f.copy()


def write(p, v, f):
    n = np.zeros_like(v)
    a = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for i in range(3):
        np.add.at(n, f[:, i], a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    with open(p, "wb") as o:
        o.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(v) + "".join(f"property float {c}\n" for c in ("x", "y", "z", "nx", "ny", "nz"))
                 + "element face %d\nproperty list uchar int vertex_indices\nend_header\n" % len(f)).encode())
        o.write(np.hstack([v, n]).astype("<f4").tobytes())
        r = np.zeros(len(f), np.dtype([("n", "u1"), ("i", "<i4", 3)]))
        r["n"], r["i"] = 3, f
        o.write(r.tobytes())


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    out.mkdir(parents=True, exist_ok=True)
    for k, t in SIZE.items():
        v, f = read(SRC / f"{k}.ply")
        v2, f2 = fs.simplify(v.astype(np.float32), f.astype(np.int32), target_reduction=1 - t / len(f), agg=4)
        np.savez(out / f"{k}.npz", v=v2.astype(np.float32), f=f2.astype(np.uint32))
        write(out / f"{k}.ply", v2.astype(np.float32), f2.astype(np.int32))
        print(k, len(f), "->", len(f2))
