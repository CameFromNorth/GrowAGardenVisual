#!/bin/bash
# everything in order; needs build/edits/photo_set (edits/photo_set/setup.sh) and the board sprites of edits/queen-for-king
set -e
cd "$(dirname "$0")/../.."
V=build/edits/photo_set/venv/bin/python
export PHOTO_THREADS=${PHOTO_THREADS:-2}
.venv/bin/python edits/money-carlsen/plan.py
$V edits/money-carlsen/lite.py
$V edits/money-carlsen/scene3d.py Z,Q0,L --spp 32
$V edits/money-carlsen/scene3d.py A,B,C,M1,M2,K --s .66 --spp 9
B=build/edits/money-carlsen
R=".venv/bin/python edits/money-carlsen/render.py"
$R --range 0,17 --video $B/s1.mp4                       # opening of a
$R --range 17,186 --video $B/s2.mp4
$R --range 186,770 --video $B/s3.mp4                    # the same in all three
$R --variant b --range 144,186 --video $B/b1.mp4        # opening of b
$R --variant c --range 0,17 --video $B/c1.mp4           # opening of c
join() { o=$1; shift; printf "file '%s.mp4'\n" "$@" > $B/l.txt; ffmpeg -v error -y -f concat -i $B/l.txt -c copy $B/$o; }
join full_v.mp4 s1 s2 s3
join full_b.mp4 b1 s3
join full_c.mp4 c1 s2 s3
.venv/bin/python edits/money-carlsen/sound.py finals
.venv/bin/python edits/money-carlsen/check.py final
