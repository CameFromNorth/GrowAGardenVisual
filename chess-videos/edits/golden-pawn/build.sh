#!/bin/sh
# first: edits/photo_set/setup.sh, the meshes and sprites of edits/queen-for-king and edits/money-carlsen/lite.py
set -e
cd "$(dirname "$0")/../.."
E=edits/golden-pawn; PH="build/edits/photo_set/venv/bin/python $E/photo.py"; PY=.venv/bin/python
mkdir -p build/edits/golden-pawn/sprites build/edits/golden-pawn/tex build/edits/golden-pawn/stills
[ -f build/edits/golden-pawn/sprites/g_knight.npy ] || $PH sprites
$PH Hall
$PH Crown
$PY $E/check.py
$PY $E/render.py --workers ${1:-2}
$PY $E/sound.py finals
$PY $E/check.py final
