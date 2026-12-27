#!/bin/sh
# needs the meshes and sprites of edits/queen-for-king (its build.sh) and edits/photo_set/setup.sh
set -e
cd "$(dirname "$0")/../.."
B=build/edits/birthday-queen; PH="build/edits/photo_set/venv/bin/python edits/birthday-queen/photo.py"
mkdir -p $B/mesh $B/stills
for k in pawn knight bishop rook queen king; do [ -e $B/mesh/$k.ply ] || ln -s ../../queen-for-king/mesh/$k.ply $B/mesh/$k.ply; done
cp edits/birthday-queen/flame.ply $B/mesh/flame.ply
[ -e $B/sprites ] || ln -s ../queen-for-king/sprites $B/sprites
for s in Hook Sister Last; do $PH $s --spp 12 --size 720x1280; done
.venv/bin/python edits/birthday-queen/check.py
edits/birthday-queen/full.sh ${1:-2}
.venv/bin/python edits/birthday-queen/sound.py finals
.venv/bin/python edits/birthday-queen/check.py final
