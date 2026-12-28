#!/usr/bin/env bash
# everything in order (about 20 min on 4 cores); needs edits/photo_set/setup.sh once and the song in music_in/
set -e
cd "$(dirname "$0")"
M=../../build/edits/photo_set/venv/bin/python; P=../../.venv/bin/python
$M bake.py pieces; $M bake.py box; $M bake.py lid; $M bake.py extras; $M bake.py trees; $M bake.py plates ab
$P scene.py
$P check.py
$P render.py full
$P sound.py finals
$P check.py final
