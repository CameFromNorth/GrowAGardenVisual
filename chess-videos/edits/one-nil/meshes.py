"""our Staunton set (edits/photo_set/solids.py) with two changes for the high camera: a tall clear cross on the king, a deep cut in the bishop

  python meshes.py      -> build/edits/one-nil/mesh/*.ply
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "photo_set"))
import solids as S

S.MESH = HERE.parent.parent / "build/edits/one-nil/mesh"
S.FE[1, 6] = (.985, .178, .155, .034, .040, .24)          # cross: centre height, half height, half width, arm, half depth, flare
S.FE[1, 3] = (.055, .610, .230, .040, 0, 0)               # mitre: the cut goes past the middle and is twice as wide
S.TOPC.update(king=1.165)
S.profiles = lambda: S.profiles_compact()                 # only the compact set is needed
S.TOP = dict(S.TOPC)
if __name__ == "__main__":
    pr = S.profiles_compact()
    if len(sys.argv) > 1:                                 # only one kind
        S.KIND = {sys.argv[1]: S.KIND[sys.argv[1]]}
    S.build(300)
    for f in S.MESH.glob("*.ply"):
        if not f.stem.endswith("_c"):
            f.unlink()
