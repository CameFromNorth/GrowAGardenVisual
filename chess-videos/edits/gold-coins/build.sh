#!/bin/sh
# needs the meshes and sprites of edits/queen-for-king (its build.sh) and edits/photo_set/setup.sh
set -e
cd "$(dirname "$0")/../.."
B=build/edits/gold-coins
mkdir -p $B/mesh $B/stills $B/tex
for k in pawn knight bishop rook queen king; do [ -e $B/mesh/$k.ply ] || ln -s ../../queen-for-king/mesh/$k.ply $B/mesh/$k.ply; done
[ -e $B/sprites ] || ln -s ../queen-for-king/sprites $B/sprites
edits/gold-coins/plates.sh
.venv/bin/python edits/gold-coins/check.py
edits/gold-coins/full.sh ${1:-2}
.venv/bin/python edits/gold-coins/sound.py finals
.venv/bin/python edits/gold-coins/check.py final
