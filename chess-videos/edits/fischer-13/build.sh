#!/bin/sh
# first: edits/photo_set/setup.sh, the sprites of edits/queen-for-king and edits/money-carlsen/lite.py
set -e
cd "$(dirname "$0")/../.."
B=build/edits/fischer-13; PY=.venv/bin/python; E=edits/fischer-13
mkdir -p $B/stills
ln -sfn ../queen-for-king/mesh $B/mesh; ln -sfn ../queen-for-king/sprites $B/sprites; ln -sfn ../money-carlsen/mesh $B/lite
$PY $E/plan.py
for s in Hook Mate End HookB; do build/edits/photo_set/venv/bin/python $E/photo.py $s --spp 12; done
$PY $E/check.py
F=$($PY -c "import sys; sys.path.insert(0, '$E'); import plan as P; print(int(P.f_of(P.C1) + .5))")
N=$($PY -c "import sys; sys.path.insert(0, '$E'); import plan as P; print(P.NF)")
$PY $E/render.py --range 0,$F --dst part_a.mp4 --workers ${1:-2}
$PY $E/render.py --range 0,$F --dst part_b.mp4 --workers ${1:-2} --alt
$PY $E/render.py --range $F,$N --dst part_rest.mp4 --workers ${1:-2}
for v in a b; do printf "file 'part_$v.mp4'\nfile 'part_rest.mp4'\n" > $B/$v.txt; done
ffmpeg -v error -y -f concat -i $B/a.txt -c copy -movflags +faststart $B/film.mp4
ffmpeg -v error -y -f concat -i $B/b.txt -c copy -movflags +faststart $B/film_b.mp4
$PY $E/sound.py finals alt
$PY $E/check.py final
