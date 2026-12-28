#!/usr/bin/env bash
# everything in order; every step keeps what is already there. Needs the song, the venv and the meshes of edits/two-queens (its build.sh), .venv
set -e
cd "$(dirname "$0")"
V=../../build/edits/two-queens/venv/bin/python; S=../../.venv/bin/python
export TD_THREADS=${TD_THREADS:-3} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
[ -f ../../build/edits/the-deep/tex/stairs.png ] || $V bake.py
$V check.py
$V render.py film a .7 5; $V render.py film b .7 5
for v in a b short; do for i in 1 2 3; do $V comp.py final $v $i/3 & done; wait; $V comp.py encode $v final; done
$S sound.py; $S sound.py mux final; $S check.py final
