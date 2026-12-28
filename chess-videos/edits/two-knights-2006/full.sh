#!/bin/bash
# the full picture in parts (each one stays if the machine stops), then joined without re-encoding.   full.sh [workers]
cd "$(dirname "$0")/../.."
B=build/edits/two-knights-2006; N=$(.venv/bin/python -c "import sys; sys.path.insert(0, 'edits/two-knights-2006'); import plan; print(plan.NF)"); : > $B/parts.txt
for a in 0 230 460 690 920 1150; do
    b=$((a + 230 < N ? a + 230 : N)); f=$B/part_$a.mp4
    if ! ffprobe -v error $f > /dev/null 2>&1; then .venv/bin/python edits/two-knights-2006/render.py --range $a,$b --dst part_$a.mp4 --workers ${1:-2} || exit 1; fi
    echo "file part_$a.mp4" >> $B/parts.txt
done
ffmpeg -v error -y -f concat -safe 0 -i $B/parts.txt -c copy -movflags +faststart $B/full_v.mp4 && echo ALLDONE
