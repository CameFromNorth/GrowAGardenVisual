#!/bin/bash
# the whole final, in chunks that give way to other renders on this machine; can be stopped and started again at any time
cd "$(dirname "$0")/../.." || exit 1
P=build/edits/one-nil/venv/bin/python
L=build/edits/one-nil/final.log
bad=0
while [ $bad -lt 4 ]; do
  $P edits/one-nil/polite.py
  echo "== start $(date -u +%H:%M:%S)" >> $L
  nice -n 5 $P edits/one-nil/film.py final scale=.75 spp=8 spt=14 plate=30 threads=4 polite=1 "$@" >> $L 2>&1
  c=$?
  echo "== stop $c $(date -u +%H:%M:%S)" >> $L
  [ $c -eq 0 ] && break
  if [ $c -ne 3 ]; then bad=$((bad+1)); sleep 20; fi
done
[ $c -eq 0 ] && echo "ALL RENDERED $(date -u +%H:%M:%S)" >> $L
