#!/usr/bin/env bash
# everything in order; every step keeps what is already there. Needs edits/photo_set/setup.sh, the song, and once:
#   python3.13 -m venv build/edits/two-queens/venv && .../pip install bpy==5.3.1 opencv-python-headless OpenEXR numba scipy chess skia-python fonttools
set -e
cd "$(dirname "$0")"
V=../../build/edits/two-queens/venv/bin/python; S=../../.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
./meshes.sh; $V tex.py; $V check.py
$V bake.py empty; $V bake.py poses 30; $V bake.py petals
for k in A B C; do $V shots.py $k film .75 12; done
$V film.py final 0 477 & $V film.py final 477 954 & $V film.py final 954 1431 & wait
$V film.py final; $V film.py encode final
$S sound.py; $S sound.py finals; $S check.py final
