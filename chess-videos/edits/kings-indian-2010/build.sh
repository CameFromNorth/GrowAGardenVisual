#!/bin/sh
# needs the meshes and sprites of edits/queen-for-king (its build.sh) and edits/photo_set/setup.sh
set -e
cd "$(dirname "$0")/../.."
B=build/edits/kings-indian-2010; PH="build/edits/photo_set/venv/bin/python edits/kings-indian-2010/photo.py"
mkdir -p $B/mesh $B/stills
for k in pawn knight bishop rook queen king; do [ -e $B/mesh/$k.ply ] || ln -s ../../queen-for-king/mesh/$k.ply $B/mesh/$k.ply; done
[ -e $B/sprites ] || ln -s ../queen-for-king/sprites $B/sprites
$PH Hook --spp 12 --size 720x1280
$PH Team --spp 12 --size 720x1280
$PH Last --spp 10 --size 720x1280
.venv/bin/python edits/kings-indian-2010/check.py
edits/kings-indian-2010/full.sh ${1:-2}
.venv/bin/python edits/kings-indian-2010/sound.py finals
.venv/bin/python edits/kings-indian-2010/check.py final
