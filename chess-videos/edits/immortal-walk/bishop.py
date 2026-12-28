"""The film's own bishop: a slim mitre with a fine saw cut, on the base and collar of the set (edits/photo_set/solids.py makes the solid).
bishop.py [cells per square]   run with a Python that has numba, scipy, skimage"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edits.photo_set import solids as S                 # noqa: E402

S.MESH = ROOT / "build/edits/immortal-walk/mesh"
pr = S.profiles_compact()
pr[3] = np.vstack(S.cbase(.325) + [S.smooth([(.246, .148), (.170, .225), (.126, .315), (.114, .355)]), S.ring(.114, .358, .400, .090), S.ring(.104, .408, .432, .042),
                                   S.smooth([(.094, .436), (.112, .485), (.150, .560), (.158, .620), (.140, .695), (.096, .775), (.042, .836)]), S.ball(.872, .043, .028)])
S.profiles_compact = lambda: pr
S.profiles = lambda: {3: pr[3]}
S.KIND = dict(bishop=3)
S.TOPC["bishop"] = S.TOP["bishop"] = .92
S.FE[:, 3] = (.072, .640, .150, .0095, 0, 0)
S.build(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
