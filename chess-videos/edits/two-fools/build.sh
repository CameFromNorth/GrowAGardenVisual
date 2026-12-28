#!/bin/sh
# meshes and environment first: edits/photo_set/setup.sh ; the song: music_in/fools-on-parade.mp3
set -e
cd "$(dirname "$0")/../.."
B=build/edits/two-fools; PH="build/edits/photo_set/venv/bin/python edits/two-fools/photo.py"
[ -f $B/sprites/b_king.npy ] || $PH sprites
$PH duo --spp 12
.venv/bin/python edits/two-fools/check.py
.venv/bin/python edits/two-fools/render.py --workers ${1:-2}
.venv/bin/python edits/two-fools/sound.py finals
.venv/bin/python edits/two-fools/check.py final
