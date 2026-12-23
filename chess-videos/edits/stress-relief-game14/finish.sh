#!/bin/sh
# song and pencil sounds, then the three files
set -e
cd "$(dirname "$0")/../.."
B=build/edits/stress-relief-game14; S=stress-relief-game14
[ -f $B/song.wav ] || ffmpeg -v error -y -i music_in/stress-relief-sped-up.mp3 -vn -ar 48000 $B/song.wav
.venv/bin/python edits/$S/sound.py
# the drawings change ten times a second, so the master is big (100 MB): deliver a smaller copy of the same picture
[ $B/small_v.mp4 -nt $B/full_v.mp4 ] || ffmpeg -v error -y -i $B/full_v.mp4 -c:v libx264 -preset medium -crf 21.5 -threads 2 -pix_fmt yuv420p \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart $B/small_v.mp4
cp $B/small_v.mp4 edits/out/${S}_silent.mp4
for x in "mix.wav edits/private/$S.mp4" "sfx.wav edits/out/${S}_sfx.mp4"; do set -- $x
  ffmpeg -v error -y -i $B/small_v.mp4 -i $B/$1 -map 0:v -map 1:a -c:v copy -c:a aac -b:a 256k -movflags +faststart $2; done
ls -la edits/private/$S.mp4 edits/out/${S}_*.mp4
