#!/bin/sh
# meshes and environment first: edits/photo_set/setup.sh
set -e
cd "$(dirname "$0")/../.."
B=build/edits/queen-for-king; PH="build/edits/photo_set/venv/bin/python edits/queen-for-king/photo.py"
mkdir -p $B/mesh; [ -f $B/mesh/king_c.ply ] || cp build/edits/photo_set/mesh/*.ply $B/mesh/
[ -f $B/sprites/r_king_c.png ] || $PH sprites
for s in Hook Mother Queen; do $PH $s --spp 12; done
$PH Last --spp 10
.venv/bin/python edits/queen-for-king/check.py
.venv/bin/python edits/queen-for-king/render.py --workers ${1:-4}
.venv/bin/python edits/queen-for-king/sound.py finals
.venv/bin/python edits/queen-for-king/check.py final
