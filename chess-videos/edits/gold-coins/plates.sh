#!/bin/sh
# the photographs; a finished picture is skipped, so it can be started again at any time
cd "$(dirname "$0")/../.."
PH="build/edits/photo_set/venv/bin/python edits/gold-coins/photo.py"
$PH Hook --spp 12 --size 720x1280 && $PH Father --spp 12 --size 720x1280 && $PH Last --spp 10 --size 720x1280 && echo PLATESDONE
