#!/bin/sh
# first: edits/photo_set/setup.sh and the sprites of edits/queen-for-king
set -e
cd "$(dirname "$0")/../.."
E=edits/golden-pawn-paper; PY=.venv/bin/python
mkdir -p build/edits/golden-pawn-paper/bake build/edits/golden-pawn-paper/stills
$PY $E/check.py
$PY $E/render.py --workers ${1:-2}
$PY $E/sound.py finals
$PY $E/check.py final
