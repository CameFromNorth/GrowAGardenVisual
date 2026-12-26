#!/bin/sh
# first: edits/photo_set/setup.sh, the sprites of edits/queen-for-king and edits/money-carlsen/lite.py
set -e
cd "$(dirname "$0")/../.."
B=build/edits/double-blunder-2014; PY=.venv/bin/python; E=edits/double-blunder-2014
mkdir -p $B/stills
ln -sfn ../queen-for-king/mesh $B/mesh; ln -sfn ../queen-for-king/sprites $B/sprites; ln -sfn ../money-carlsen/mesh $B/lite
for s in Kings End; do build/edits/photo_set/venv/bin/python $E/photo.py $s --spp 14; done
$PY $E/check.py
$PY $E/render.py --workers ${1:-1}
$PY $E/sound.py finals
$PY $E/check.py final
