#!/bin/bash
# job.sh <threads> <spp> <first,last> ..: renders what is missing of the film's 3D pictures; starts again if the machine kills it
cd "$(dirname "$0")/../.."
L=build/edits/immortal-walk/job.log
for n in 1 2 3 4 5 6 7 8; do
  echo "== $(date +%H:%M:%S) $*" >> $L
  nice -n 10 build/edits/one-nil/venv/bin/python -u edits/immortal-walk/shots.py film "$@" 2>&1 | grep -a --line-buffered "PIC\|pictures\|Error\|error\|line " >> $L
  r=${PIPESTATUS[0]}
  [ "$r" = 0 ] && { echo "== done $(date +%H:%M:%S)" >> $L; exit 0; }
  echo "== stopped with $r" >> $L; sleep 10
done
