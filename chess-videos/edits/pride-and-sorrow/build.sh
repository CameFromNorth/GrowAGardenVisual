#!/bin/sh
# needs the photo set (edits/photo_set/setup.sh) and the sprites, meshes and "Queen" pictures of edits/queen-for-king (its build.sh)
set -e
cd "$(dirname "$0")/../.."
for s in Hook Office Last; do build/edits/photo_set/venv/bin/python edits/pride-and-sorrow/photo.py $s --spp 10; done
.venv/bin/python edits/pride-and-sorrow/check.py
.venv/bin/python edits/pride-and-sorrow/render.py --workers ${1:-2}
.venv/bin/python edits/pride-and-sorrow/sound.py finals
.venv/bin/python edits/pride-and-sorrow/check.py final
