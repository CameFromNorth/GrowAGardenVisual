#!/bin/sh
# everything in order; needs the sprites of edits/queen-for-king in build/edits/queen-for-king/sprites
set -e
cd "$(dirname "$0")"
B=../../build/edits/shrink-chess
mkdir -p $B
ln -sfn ../queen-for-king/sprites $B/sprites
g++ -O3 -march=native -o $B/search search.cpp
../../.venv/bin/python check.py
../../.venv/bin/python render.py full
../../.venv/bin/python sound.py finals
../../.venv/bin/python check.py final
