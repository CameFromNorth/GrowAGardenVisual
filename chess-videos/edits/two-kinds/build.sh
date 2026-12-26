#!/bin/sh
# meshes and environment first: edits/photo_set/setup.sh
set -e
cd "$(dirname "$0")/../.."
B=build/edits/two-kinds; PH="build/edits/photo_set/venv/bin/python edits/two-kinds/photo.py"
mkdir -p $B; [ -e $B/mesh ] || ln -s ../photo_set/mesh $B/mesh
[ -f $B/sprites/r_king_c.png ] || $PH sprites
for s in Hook Throne Last; do $PH $s --spp 10 --size 810x1440; done
.venv/bin/python edits/two-kinds/check.py
.venv/bin/python edits/two-kinds/render.py --workers ${1:-2}
# the master is about 75 MB: two passes to stay under 60 MB
O="-c:v libx264 -preset medium -threads 2 -b:v 10700k -maxrate 16M -bufsize 32M -pix_fmt yuv420p -x264-params keyint=150:scenecut=0 -colorspace bt709 -color_primaries bt709 -color_trc bt709"
mv $B/full_v.mp4 $B/master.mp4
ffmpeg -v error -y -i $B/master.mp4 $O -pass 1 -passlogfile $B/p -an -f null -
ffmpeg -v error -y -i $B/master.mp4 $O -pass 2 -passlogfile $B/p -an -movflags +faststart $B/full_v.mp4
rm -f $B/master.mp4 $B/p-0*
.venv/bin/python edits/two-kinds/sound.py finals
.venv/bin/python edits/two-kinds/check.py final
