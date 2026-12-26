#!/usr/bin/env bash
# job.sh <film.py arguments>: one render job, lowest priority; starts again where it stopped if the machine runs out of memory
cd "$(dirname "$0")/../.."
mkdir -p build/edits/glass-heart
L=build/edits/glass-heart/job.log
echo "${GH_WEIGHT:-10}" > /proc/self/autogroup 2>/dev/null          # sessions are weighed against each other here, nice alone does nothing
echo 400 > /proc/self/oom_score_adj 2>/dev/null
for i in 1 2 3 4 5 6 7 8; do
  echo "== $(date +%H:%M:%S) $*" >> $L
  nice -n 19 build/edits/glass-heart/venv/bin/python -u edits/glass-heart/film.py "$@" 2>&1 | grep --line-buffered -v "^Fra:\|Saved:\|^$" >> $L
  r=${PIPESTATUS[0]}
  [ "$r" = 0 ] && { echo "== done $(date +%H:%M:%S)" >> $L; exit 0; }
  echo "== stopped with $r" >> $L
  [ "$r" = 137 ] || exit $r
  sleep 20
done
