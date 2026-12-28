#!/bin/sh
# first: edits/photo_set/setup.sh, the sprites of edits/queen-for-king and edits/money-carlsen/lite.py
set -e
cd "$(dirname "$0")/../.."
B=build/edits/kasparov-1999-short; PY=.venv/bin/python; E=edits/kasparov-1999-short
mkdir -p $B/stills $B/tex
ln -sfn ../queen-for-king/mesh $B/mesh; ln -sfn ../queen-for-king/sprites $B/sprites; ln -sfn ../money-carlsen/mesh $B/lite
$PY $E/plan.py
for s in Hook End; do PHOTO_THREADS=${PHOTO_THREADS:-2} build/edits/photo_set/venv/bin/python $E/photo.py $s --spp 11 --size 810x1440; done
$PY $E/check.py
$PY $E/render.py --dst part.mp4 --workers ${1:-1}
printf "file 'part.mp4'\\n" > $B/a.txt
sh $E/small.sh $B/a.txt $B/film.mp4
$PY $E/sound.py finals
$PY $E/check.py final
