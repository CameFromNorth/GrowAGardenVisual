#!/bin/sh
# needs build/edits/queen-for-king (mesh, sprites) and edits/photo_set/setup.sh
set -e
cd "$(dirname "$0")/../.."
E=edits/eleven-years-old; PH="build/edits/photo_set/venv/bin/python $E/photo.py"
$PH Hook --spp 10; $PH Tally --spp 10; $PH Last --spp 10 --size 810x1440; $PH Queen --spp 10 --size 810x1440
.venv/bin/python $E/check.py
sh $E/segments.sh
.venv/bin/python $E/sound.py finals
.venv/bin/python $E/check.py final
