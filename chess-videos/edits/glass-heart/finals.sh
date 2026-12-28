#!/usr/bin/env bash
# the four finished films with sound, silent versions and checks; can be stopped and started again. About 15 to 30 minutes.
set -e
cd "$(dirname "$0")/../.."
P=build/edits/glass-heart/venv/bin/python
export GH_THREADS=${GH_THREADS:-2}
for films in "glass-heart glass-heart-short" "glass-heart-b glass-heart-short-b"; do         # the two main films are finished first
  $P -u edits/glass-heart/make.py final $films
  .venv/bin/python edits/glass-heart/sound.py finals
  .venv/bin/python edits/glass-heart/check.py final
done
rm -rf build/edits/glass-heart/seg_final build/edits/glass-heart/*_final_v.mp4
echo "ALL DONE"
