#!/bin/bash
# the full picture in parts (each one stays if the machine stops), then joined without re-encoding.   full.sh [workers]
cd "$(dirname "$0")/../.."
B=build/edits/bishop-at-fifteen; N=$(.venv/bin/python -c "import sys; sys.path.insert(0, 'edits/bishop-at-fifteen'); import plan; print(plan.NF)"); : > $B/parts.txt
for a in 0 240 480 720 960 1200; do
    b=$((a + 240 < N ? a + 240 : N)); f=$B/part_$a.mp4
    if ! ffprobe -v error $f > /dev/null 2>&1; then .venv/bin/python edits/bishop-at-fifteen/render.py --range $a,$b --dst part_$a.mp4 --workers ${1:-2} || exit 1; fi
    echo "file part_$a.mp4" >> $B/parts.txt
done
ffmpeg -v error -y -f concat -safe 0 -i $B/parts.txt -c copy -movflags +faststart $B/full_v.mp4 && echo ALLDONE
