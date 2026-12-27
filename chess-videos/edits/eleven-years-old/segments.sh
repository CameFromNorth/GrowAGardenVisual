#!/bin/sh
# the full picture in ten pieces, two at a time; a piece that exists is kept, one that dies is made again
cd "$(dirname "$0")/../.."
B=build/edits/eleven-years-old
lane() {
  for k in $1; do
    f=$B/seg$k.mp4; a=$((k * 132)); b=$((a + 132)); [ $b -gt 1315 ] && b=1315
    for try in 1 2 3 4; do
      [ -f $f ] && break
      .venv/bin/python edits/eleven-years-old/render.py --range $a,$b --dst tmp$k.mp4 && mv $B/tmp$k.mp4 $f
    done
  done
}
lane "0 2 4 6 8" & lane "1 3 5 7 9" & wait
for k in 0 1 2 3 4 5 6 7 8 9; do echo "file 'seg$k.mp4'"; done > $B/list.txt
ffmpeg -v error -y -f concat -safe 0 -i $B/list.txt -c copy -movflags +faststart $B/full_v.mp4 && echo ALLDONE
# under 60 MB: the pieces together are 64 MB
cd $B
for p in 1 2; do
  ffmpeg -v error -y -i full_v.mp4 -c:v libx264 -preset medium -threads 2 -b:v 10M -maxrate 15M -bufsize 30M -pass $p -passlogfile x264 -x264-params keyint=150 -pix_fmt yuv420p \
    -colorspace bt709 -color_primaries bt709 -color_trc bt709 -an -movflags +faststart $([ $p = 1 ] && echo "-f null /dev/null" || echo final_v.mp4)
done
rm -f x264*
