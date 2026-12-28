#!/bin/sh
# the three photographs, a few pictures at a time so that others get their turn:  plates.sh [threads] [spp]
cd "$(dirname "$0")/../.."
L=/tmp/claude-0/s/831845427474/scratchpad/render.lock; [ -d "$(dirname $L)" ] || L=/tmp/render.lock
for s in Hook Row End; do
  .venv/bin/python -c "
import sys; sys.path.insert(0,'edits/eight-in-a-row')
import shots as S; k=S.keys(S.$s); [print(','.join(map(str,k[i:i+15]))) for i in range(0,len(k),15)]" | while read f; do
    PHOTO_THREADS=${1:-4} flock $L build/edits/photo_set/venv/bin/python edits/eight-in-a-row/photo.py $s --frames $f --spp ${2:-12} 2>&1 | grep -v -i warn | tail -1
  done
done
echo plates done
