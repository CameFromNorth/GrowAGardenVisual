#!/bin/sh
# needs the sprites of edits/queen-for-king (build/edits/queen-for-king/sprites)
set -e
cd "$(dirname "$0")/../.."
B=build/edits/road-to-mate; PY=.venv/bin/python; E=edits/road-to-mate
mkdir -p $B/stills
ln -sfn ../queen-for-king/sprites $B/sprites
$PY $E/check.py
$PY $E/render.py --part all --workers ${1:-2}
$PY $E/sound.py finals
$PY $E/check.py final
