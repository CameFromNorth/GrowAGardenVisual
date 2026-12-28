#!/bin/sh
# first: edits/photo_set/setup.sh, the meshes and sprites of edits/queen-for-king and edits/money-carlsen/lite.py
set -e
cd "$(dirname "$0")/../.."
B=build/edits/fischer-byrne-1963; PY=.venv/bin/python; E=edits/fischer-byrne-1963
mkdir -p $B/stills
ln -sfn ../queen-for-king/mesh $B/mesh; ln -sfn ../queen-for-king/sprites $B/sprites; ln -sfn ../money-carlsen/mesh $B/lite
$PY $E/plan.py
for s in Hook Next Mate; do build/edits/photo_set/venv/bin/python $E/photo.py $s --spp 16; done
$PY $E/check.py
$PY $E/render.py --dst film.mp4 --workers ${1:-2}
$PY $E/sound.py finals
$PY $E/check.py final
