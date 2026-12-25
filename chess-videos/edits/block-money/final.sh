#!/usr/bin/env bash
# the 3D pictures of the film, about 5 CPU hours; every file that exists is kept.  final.sh [threads] [shots...]
cd "$(dirname "$0")"; export OPENCV_IO_ENABLE_OPENEXR=1
V=../../build/edits/block-money/venv/bin/python; T=${1:-1}; shift
for k in ${@:-C E D F A B M6 X T Z Y M1 H1 M2 M3 H2 M4 M5 H3}; do
  case $k in
    C|D|E|F|X) $V film.py fin shots=$k scale=.75 spp=10 threads=$T ;;
    T) $V film.py fin shots=$k scale=1 spp=36 threads=$T ;;
    M*) $V film.py fin shots=$k scale=1 plate=16 spp=10 threads=$T ;;
    *) $V film.py fin shots=$k scale=1 spp=16 threads=$T ;;
  esac
done
echo finished
