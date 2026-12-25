#!/usr/bin/env bash
# our own Staunton set once more, tall version only, 270 000 instead of 900 000 triangles a piece: 49 renders of a full board fit into memory
set -e
cd "$(dirname "$0")/../.."
mkdir -p build/edits/two-queens/mesh
NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 build/edits/photo_set/venv/bin/python -B - <<'P'
import sys
from pathlib import Path
sys.path.insert(0, "edits/photo_set")
import solids
solids.MESH = Path("build/edits/two-queens/mesh").resolve()
solids.profiles_compact = dict                          # no compact versions
import numpy as np
old = solids.profiles


def profiles():
    """the queen's crown opens wider: seen from above it has to be a crown at once"""
    p, s = old(), solids
    p[5] = np.vstack(s.base(.415) + [s.smooth([(.315, .21), (.225, .38), (.160, .68), (.135, .98)]), s.ring(.135, .985, 1.045, .125), s.ring(.13, 1.05, 1.09, .07),
                                     s.smooth([(.13, 1.095), (.155, 1.22), (.215, 1.36), (.325, 1.50)]), np.array([[.334, 1.53], [.300, 1.537]]),
                                     s.smooth([(.262, 1.475), (.17, 1.515), (.075, 1.555)]), s.ball(1.615, .072, .055)])
    return p


solids.profiles = profiles
solids.FE[0, 5] = (1.560, .088, 8, .046, 0, 0)          # eight points with a pearl on each
solids.FE[0, 6] = (1.900, .200, .185, .046, .048, .30)  # a tall cross
solids.TOP["king"] = 2.12
try:
    solids.build(165)
except KeyError:
    pass
P
