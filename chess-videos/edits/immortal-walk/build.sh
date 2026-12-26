#!/bin/sh
# Everything in order.  Needs the meshes of edits/photo_set, the sprites of edits/queen-for-king and build/edits/one-nil/venv (Blender as a module, numba, OpenEXR)
set -e
cd "$(dirname "$0")/../.."
B=build/edits/immortal-walk; E=edits/immortal-walk; BPY=build/edits/one-nil/venv/bin/python; PY=.venv/bin/python
mkdir -p $B/stills $B/mesh $B/sprites
$BPY $E/bishop.py && rm -f $B/mesh/bishop.ply           # this film's bishop
cp build/edits/queen-for-king/sprites/* $B/sprites/
build/edits/photo_set/venv/bin/python $E/sprites.py     # the same bishop for the flat board
$BPY $E/space.py                                        # the painted space (cached)
$BPY $E/check.py
$E/job.sh 2 10 1040,1372 928,1040 0,284                 # 3D pictures, 5 hours on two cores; what is there is skipped
$BPY $E/render.py --workers ${1:-2}
$PY $E/sound.py finals
$PY $E/check.py final
