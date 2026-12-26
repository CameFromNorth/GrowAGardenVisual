#!/bin/sh
# meshes and environment first: edits/photo_set/setup.sh; sprites: edits/queen-for-king/build.sh
set -e
cd "$(dirname "$0")/../.."
B=build/edits/five-months; PH="build/edits/photo_set/venv/bin/python edits/five-months/photo.py"
mkdir -p $B; for d in mesh sprites; do [ -e $B/$d ] || ln -s ../queen-for-king/$d $B/$d; done
$PH Score --spp 10; $PH Hook --spp 10; $PH Fall --spp 12 --size 810x1440; $PH Last --spp 12 --size 810x1440
.venv/bin/python edits/five-months/check.py
.venv/bin/python edits/five-months/render.py --workers ${1:-2}
.venv/bin/python edits/five-months/sound.py finals
.venv/bin/python edits/five-months/check.py final
