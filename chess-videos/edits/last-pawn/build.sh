#!/bin/sh
# build.sh pictures | film     (full renders: take the shared render lock first)
set -e
cd "$(dirname "$0")/../.."
PY=build/edits/photo_set/venv/bin/python
B=build/edits/last-pawn
if [ "$1" = pictures ]; then
  mkdir -p $B/mesh $B/sprites
  cp build/edits/photo_set/mesh/*.ply $B/mesh/
  $PY edits/last-pawn/photo.py sprites
  $PY edits/last-pawn/photo.py shadows
  $PY edits/last-pawn/photo.py Solo --size 1080x1920 --spp 20
  for s in Rook Bishop Brother; do $PY edits/last-pawn/photo.py $s --size 864x1536 --spp 10; done
else
  .venv/bin/python edits/last-pawn/render.py --workers 4
  .venv/bin/python edits/last-pawn/sound.py finals
  .venv/bin/python edits/last-pawn/check.py final
fi
