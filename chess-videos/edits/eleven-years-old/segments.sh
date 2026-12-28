#!/bin/sh
# the full picture in ten pieces, two at a time; a piece that exists is kept, one that dies is made again
cd "$(dirname "$0")/../.."
B=build/edits/eleven-years-old
lane() {
  for k in $1; do
    f=$B/seg$k.mp4; a=$((k * 140)); b=$((a + 140)); [ $b -gt 1395 ] && b=1395
    for try in 1 2 3 4; do
      [ -f $f ] && break
      .venv/bin/python edits/eleven-years-old/render.py --range $a,$b --dst tmp$k.mp4 && mv $B/tmp$k.mp4 $f
    done
  done
}
lane "0 2 4 6 8" & lane "1 3 5 7 9" & wait
for k in 0 1 2 3 4 5 6 7 8 9; do echo "file 'seg$k.mp4'"; done > $B/list.txt
ffmpeg -v error -y -f concat -safe 0 -i $B/list.txt -c copy -movflags +faststart $B/full_v.mp4 && echo ALLDONE
