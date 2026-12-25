#!/bin/sh
# first: edits/photo_set/setup.sh, the sprites of edits/queen-for-king and edits/money-carlsen/lite.py
set -e
cd "$(dirname "$0")/../.."
B=build/edits/tate-1997; PY=.venv/bin/python; E=edits/tate-1997
mkdir -p $B/stills $B/tex
ln -sfn ../queen-for-king/mesh $B/mesh; ln -sfn ../queen-for-king/sprites $B/sprites; ln -sfn ../money-carlsen/mesh $B/lite
$PY $E/plan.py
for s in Hook Fall Mate End HookB; do PHOTO_THREADS=${PHOTO_THREADS:-2} build/edits/photo_set/venv/bin/python $E/photo.py $s --spp 14 --size 864x1536; done
$PY $E/check.py
F=$($PY -c "import sys; sys.path.insert(0, '$E'); import plan as P; print(int(P.f_of(P.C1 + 1)))")
N=$($PY -c "import sys; sys.path.insert(0, '$E'); import plan as P; print(P.NF)")
$PY $E/render.py --range 0,$F --dst part_a.mp4 --workers ${1:-1}
$PY $E/render.py --range 0,$F --dst part_b.mp4 --workers ${1:-1} --alt
$PY $E/render.py --range $F,$N --dst part_rest.mp4 --workers ${1:-1}
for v in a b; do printf "file 'part_$v.mp4'\nfile 'part_rest.mp4'\n" > $B/$v.txt; done
sh $E/small.sh $B/a.txt $B/film.mp4
sh $E/small.sh $B/b.txt $B/film_b.mp4
$PY $E/sound.py finals
$PY $E/check.py final
