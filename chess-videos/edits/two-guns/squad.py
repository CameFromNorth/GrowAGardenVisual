"""The players of edits/players in the acting of match.py: one baked motion (body and falling cloth) for every man and scene, kept in build/edits/two-guns/squad.
The players are still being worked on, so the pictures use a copy that does not change under them.
python squad.py sync            takes over the present version of edits/players
python squad.py [scene ...]     bakes what has changed (4 at a time)"""
import hashlib
import pickle
import shutil
import sys

import numpy as np

import moves as M

DIR = M.ROOT / "build/edits/two-guns/squad"
COPY = M.ROOT / "build/edits/two-guns/players"


def sync():
    src, bld = M.ROOT / "edits/players", M.ROOT / "build/edits/players"
    COPY.mkdir(parents=True, exist_ok=True)
    (COPY / "fonts").mkdir(exist_ok=True)
    for f in [*src.glob("*.py"), *bld.glob("*.npz"), *src.glob("fonts/*")]:
        shutil.copy2(f, COPY / ("fonts" if f.parent.name == "fonts" else "") / f.name)


if __name__ == "__main__" and sys.argv[1:2] == ["sync"]:
    sync()
    print("copied", len(list(COPY.glob("*"))), "files")
    sys.exit()

import match as A                                       # noqa: E402
import plan as P                                        # noqa: E402
import players as PL                                    # noqa: E402

_p, _b, _m = {}, {}, {}


def player(name):
    if name not in _p:
        k, w = A.KIND[name]
        _p[name] = PL.Player(k.split("_")[0], "w" if w else "b", A.SQUARE[name], keeper=name == "king", build=k)
    return _p[name]


def mesh(name):
    p = player(name)
    f = f"{p.build}{'_gk' * p.keeper}.npz"
    if f not in _m:
        _m[f] = hashlib.md5((COPY / f).read_bytes()).hexdigest()[:10] + hashlib.md5((COPY / "cloth.py").read_bytes()).hexdigest()[:6]
    return _m[f]


def times(shot):
    """(first picture, beats of all pictures); the end of the film runs into its beginning, so both are one piece"""
    if shot in ("hook", "away"):
        a = A.frame(A.span("away")[0]) - P.NF
        return a, [A.beat(i) for i in range(a, A.frame(78) + 1)]
    a, z = A.span(shot)
    return A.frame(a), [min(max(A.beat(i), a + 1e-4), z - 1e-4) for i in range(A.frame(a), A.frame(z) + 1)]


def baked(name, shot, i=None, make=True):
    """-> (Baked, first picture)"""
    key = "hook" if shot == "away" else shot
    f0, bs = times(shot)
    if (name, key) in _b:
        return _b[name, key], f0
    m = [A.CASTS[key][name](b) for b in bs]
    R, r = np.stack([q[0] for q in m]), np.stack([q[1] for q in m])
    hd, slow, wind = A.hands(name, key), A.SLOW.get(key, 1.0), A.WIND.get(key, (0, 0, 0))
    h = hashlib.md5(R.astype(np.float32).tobytes() + r.astype(np.float32).tobytes() + repr((slow, hd, wind, A.SQUARE[name], mesh(name))).encode()).hexdigest()[:10]
    p = DIR / f"{key}_{name}.pkl"
    if p.exists():
        q = pickle.load(open(p, "rb"))
        if q["h"] == h:
            _b[name, key] = PL.Baked(player(name), R, r, 30, q["Q"], q["cloth"], hd)
            return _b[name, key], f0
    assert make, f"not baked: {p.name}"
    b = player(name).bake(R, r, 30 * slow, hands=hd, wind=wind, **(dict(hold=26) if key == "above" else {}))
    DIR.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(h=h, Q=[np.asarray(x, np.float32) for x in b.Q], cloth={k: np.asarray(v, np.float32) for k, v in b.cloth.items()}), open(p, "wb"))
    _b[name, key] = b
    return b, f0


def still(name):
    """a man standing: for quick pictures the cloth of this pose is carried over to any other"""
    if ("still", name) not in _b:
        p, h = DIR / f"still_{name}.pkl", mesh(name)
        R, r = M.posed(kind=A.KIND[name][0], La=24, Ra=24, la=8, ra=8)
        q = pickle.load(open(p, "rb")) if p.exists() else dict(h=None)
        if q["h"] != h:
            b = player(name).bake(R, r, 30)
            q = dict(h=h, Q=[np.asarray(x, np.float32) for x in b.Q], cloth={k: np.asarray(v, np.float32) for k, v in b.cloth.items()})
            DIR.mkdir(parents=True, exist_ok=True)
            pickle.dump(q, open(p, "wb"))
        _b["still", name] = PL.Baked(player(name), R[None], r[None], 30, q["Q"], q["cloth"], ("relaxed", "relaxed"))
    return _b["still", name]


def job(a):
    baked(*a)
    _b.clear()
    return a


if __name__ == "__main__":
    import multiprocessing as mp
    import time
    t = time.time()
    J_ = [(n, s) for s, _, _ in A.SHOTS if s != "away" and (len(sys.argv) < 2 or s in sys.argv[1:]) for n in A.CASTS[s]]
    with mp.get_context("spawn").Pool(4) as pool:
        for k, a in enumerate(pool.imap_unordered(job, J_)):
            if k % 20 == 19 or k == len(J_) - 1:
                print(k + 1, "of", len(J_), "%.0f s" % (time.time() - t), flush=True)
