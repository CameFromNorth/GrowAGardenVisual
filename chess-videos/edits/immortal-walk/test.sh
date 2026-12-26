#!/bin/sh
# test.sh <beats> [scale] [spp]: single pictures, half size, two threads -> scratch folder $IW
cd "$(dirname "$0")/../.."
S=${IW:-build/edits/immortal-walk/test}; mkdir -p $S
nice -n 10 build/edits/one-nil/venv/bin/python edits/immortal-walk/shots.py $S ${2:-.33} ${3:-24} $1 3 2>&1 | grep -a --line-buffered "SHOT\|Error\|error\|line \|WARN.*denois"
for b in $(echo $1 | tr , ' '); do build/edits/one-nil/venv/bin/python edits/immortal-walk/grade.py $S $S/$(printf %06.2f $b).exr 2>&1 | tail -4; done
