#!/bin/sh
# The film of fischer-story.   build.sh [workers]          first: setup.sh, edits/photo_set/setup.sh, and A's timeline.json and mix.wav
set -e
cd "$(dirname "$0")/../.."
B=build/edits/fischer-story; PY=.venv/bin/python; E=edits/fischer-story; Q=build/edits/queen-for-king; V=build/edits/photo_set/venv/bin
$PY -c "import numba, cv2" 2>/dev/null || $PY -m pip install -q numba opencv-python-headless
# meshes and board sprites of the sister edits
mkdir -p $B/stills $Q/mesh edits/private
[ -f $Q/mesh/king_c.ply ] || cp build/edits/photo_set/mesh/*.ply $Q/mesh/
[ -f $Q/sprites/r_king_c.png ] || $V/python edits/queen-for-king/photo.py sprites
if [ ! -f build/edits/money-carlsen/mesh/king.ply ]; then
  $V/python -c "import fast_simplification" 2>/dev/null || $V/python -m pip install -q fast-simplification
  $V/python edits/money-carlsen/lite.py
fi
ln -sfn ../queen-for-king/mesh $B/mesh; ln -sfn ../queen-for-king/sprites $B/sprites; ln -sfn ../money-carlsen/mesh $B/lite
# the five 3D pictures (185 frames, kept between runs)
PHOTO_THREADS=${1:-4} $V/python $E/photo.py all --spp 14
$PY $E/check.py
$PY $E/render.py --workers ${1:-4} --dst edits/private/fischer-story.mp4
$PY $E/check.py --film edits/private/fischer-story.mp4
