#!/bin/sh
# the film in pieces of 100 pictures, so that others get their turn:  render.sh [first picture] [last picture]   (pieces in the range are made anew)
cd "$(dirname "$0")/../.."
B=build/edits/eight-in-a-row; mkdir -p $B/parts
L=/tmp/claude-0/s/831845427474/scratchpad/render.lock; [ -d "$(dirname $L)" ] || L=/tmp/render.lock
N=$(.venv/bin/python -c "import sys; sys.path.insert(0,'edits/eight-in-a-row'); import plan; print(plan.NF)")
A=${1:-0}; Z=${2:-$N}
k=0; JOB=""
turn() { [ -n "$JOB" ] && flock $L sh -c "$JOB"; JOB=""; }
while [ $k -lt $N ]; do
  e=$((k+100)); [ $e -gt $N ] && e=$N
  if [ $e -gt $A ] && [ $k -lt $Z ]; then
    JOB="$JOB .venv/bin/python edits/eight-in-a-row/render.py --range $k,$e --workers ${WORKERS:-2} --dst parts/$(printf "%04d" $k).mp4 2>&1 | tail -1;"
    n=$((n+1)); [ $((n%3)) -eq 0 ] && turn
  fi
  k=$e
done
turn
ls $B/parts/*.mp4 | sed "s|.*/|file 'parts/|; s|$|'|" > $B/parts.txt
ffmpeg -v error -y -f concat -safe 0 -i $B/parts.txt -c copy -movflags +faststart $B/full_v.mp4 && echo film done
