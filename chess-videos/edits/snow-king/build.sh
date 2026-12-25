#!/usr/bin/env bash
# everything in order; every step keeps what is already there. Needs the song, the venv and the meshes of edits/two-queens (its build.sh), .venv
set -e
cd "$(dirname "$0")"
V=../../build/edits/two-queens/venv/bin/python; S=../../.venv/bin/python
export TD_THREADS=${TD_THREADS:-3} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
[ -f ../../build/edits/snow-king/tex/stairs.png ] || $V bake.py
$S check.py
[ -f ../../build/edits/snow-king/tex/hat.npy ] || $V hat.py
TD_MELT=1 $V render.py film a .7 6; $V render.py film b .7 6
for v in a short b; do for i in 1 2 3; do $V comp.py final $v $i/3 & done; wait; $V comp.py encode $v final; done
$S sound.py; $S sound.py mux final; $S check.py final
