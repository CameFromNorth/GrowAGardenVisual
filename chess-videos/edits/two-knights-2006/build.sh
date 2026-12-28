#!/bin/sh
# needs the meshes, sprites of edits/queen-for-king (its build.sh) and edits/photo_set/setup.sh
set -e
cd "$(dirname "$0")/../.."
B=build/edits/two-knights-2006; PH="build/edits/photo_set/venv/bin/python edits/two-knights-2006/photo.py"
mkdir -p $B/mesh $B/stills
for k in pawn knight bishop rook queen king; do [ -e $B/mesh/$k.ply ] || ln -s ../../queen-for-king/mesh/$k.ply $B/mesh/$k.ply; done
[ -e $B/sprites ] || ln -s ../queen-for-king/sprites $B/sprites
$PH Mother --spp 12 --size 720x1280
$PH Last --spp 10 --size 720x1280
$PH Hook --spp 12 --size 720x1280
.venv/bin/python edits/two-knights-2006/check.py
edits/two-knights-2006/full.sh ${1:-2}
.venv/bin/python edits/two-knights-2006/sound.py finals
.venv/bin/python edits/two-knights-2006/check.py final
