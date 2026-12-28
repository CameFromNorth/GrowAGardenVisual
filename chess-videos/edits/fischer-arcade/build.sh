#!/bin/bash
# full render -> three deliverables (run from anywhere)
set -e; cd "$(dirname "$0")"; R=../..; B=$R/build/edits/fischer-arcade; PY=$R/.venv/bin/python
[ "$1" = audio ] || flock /tmp/claude-0/s/831845427474/scratchpad/render.lock $PY render.py --workers 4
$PY audio.py
A="-c:v copy -c:a aac -b:a 256k -movflags +faststart -shortest"
ffmpeg -y -v error -i $B/full.mp4 -i $B/song.wav -map 0:v -map 1:a $A $R/edits/private/fischer-arcade.mp4
ffmpeg -y -v error -i $B/full.mp4 -i $B/sfx.wav -map 0:v -map 1:a $A $R/edits/out/fischer-arcade_sfx.mp4
ffmpeg -y -v error -i $B/full.mp4 -c copy -movflags +faststart $R/edits/out/fischer-arcade_silent.mp4
$PY check.py files
