"""render3d.py still NAME t [scale spp] [cam: ex,ey,ez,tx,ty,tz,fov,focus]    light of one picture; comp3d.py makes the picture (cv2 and bpy in one process hang)
render3d.py film scale spp [from to]                                         frames to build/.../exr, resumable"""
import json
import os
import sys
import time

import plan3d as P
import world3d as W

def thin(f):
    """keep only the picture and the depth, half floats"""
    import OpenEXR
    c = {}
    for q in OpenEXR.File(str(f), separate_channels=True).parts:
        c.update({".".join(n.split(".")[-2:]): v.pixels for n, v in q.channels.items()})
    z = next(v for n, v in c.items() if n.startswith("Depth"))
    h = {"compression": OpenEXR.DWAA_COMPRESSION, "type": OpenEXR.scanlineimage}
    P.np.seterr(all="ignore")
    ch = {"Combined." + k: c["Combined." + k].astype("float16") for k in "RGB"}
    ch["Depth.V"] = P.np.minimum(z, 60).astype("float16")
    OpenEXR.File(h, ch).write(str(f))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "still":
        sc, spp = float(a[3]), int(a[4])
        st = W.Stage(round(P.W * sc / 2) * 2, round(P.H * sc / 2) * 2, spp)
        for name, t, *cam in [q.split(":") for q in a[2].split(";")]:
            t = float(t)
            cm = None
            if cam:
                v = [float(q) for q in cam[0].split(",")]
                cm = (P.np.array(v[:3]), P.np.array(v[3:6]), v[6], v[7])
            t0 = time.time()
            st.set(t, cm)
            t1 = time.time()
            f = P.BUILD / "tmp" / name
            f.parent.mkdir(parents=True, exist_ok=True)
            st.shoot(f)
            t2 = time.time()
            f.with_suffix(".json").write_text(json.dumps(dict(t=t, cam=[*map(float, cm[0]), *map(float, cm[1]), cm[2], cm[3]] if cm else None)))
            print("STILL", name, "set %.1f render %.1f s" % (t1 - t0, t2 - t1), flush=True)
    else:
        sc, spp = float(a[2]), int(a[3])
        f0, f1 = (int(a[4]), int(a[5])) if len(a) > 5 else (0, P.NF)
        out = P.BUILD / os.environ.get("SET", "exr")
        out.mkdir(exist_ok=True)
        todo = [i for i in range(f0, f1, int(os.environ.get("STEP", "1"))) if not (out / f"{i:04d}.exr").exists()]
        st, t0 = W.Stage(round(P.W * sc / 2) * 2, round(P.H * sc / 2) * 2, spp), time.time()
        for n, i in enumerate(todo):
            st.set(i / P.FPS)
            st.shoot(out / f"part{f0}")
            thin(out / f"part{f0}.exr")
            (out / f"part{f0}.exr").rename(out / f"{i:04d}.exr")
            print("PIC", i, n + 1, "of", len(todo), "%.1f s each" % ((time.time() - t0) / (n + 1)), flush=True)
