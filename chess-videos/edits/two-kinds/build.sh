#!/bin/sh
# meshes and environment first: edits/photo_set/setup.sh
set -e
cd "$(dirname "$0")/../.."
B=build/edits/two-kinds; PH="build/edits/photo_set/venv/bin/python edits/two-kinds/photo.py"
mkdir -p $B; [ -e $B/mesh ] || ln -s ../photo_set/mesh $B/mesh
[ -f $B/sprites/r_king_c.png ] || $PH sprites
for s in Hook Throne Last; do $PH $s --spp 10 --size 810x1440; done
.venv/bin/python edits/two-kinds/check.py
.venv/bin/python edits/two-kinds/render.py --workers ${1:-2}
.venv/bin/python edits/two-kinds/sound.py finals
.venv/bin/python edits/two-kinds/check.py final
