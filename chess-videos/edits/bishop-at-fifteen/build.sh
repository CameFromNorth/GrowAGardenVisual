#!/bin/sh
# needs the meshes and sprites of edits/queen-for-king (its build.sh) and edits/photo_set/setup.sh
set -e
cd "$(dirname "$0")/../.."
B=build/edits/bishop-at-fifteen; PH="build/edits/photo_set/venv/bin/python edits/bishop-at-fifteen/photo.py"
mkdir -p $B/mesh $B/stills
for k in pawn knight bishop rook queen king; do ln -sfn ../../queen-for-king/mesh/$k.ply $B/mesh/$k.ply; done
ln -sfn ../queen-for-king/sprites $B/sprites
$PH Hook --spp 12 --size 720x1280
$PH King --spp 10 --size 720x1280
$PH Alone --spp 12 --size 720x1280
.venv/bin/python edits/bishop-at-fifteen/check.py
edits/bishop-at-fifteen/full.sh ${1:-2}
.venv/bin/python edits/bishop-at-fifteen/sound.py finals
.venv/bin/python edits/bishop-at-fifteen/check.py final
