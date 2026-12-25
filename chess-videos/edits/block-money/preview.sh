# half-size preview: every second picture of what moves; one process, one thread
export OPENCV_IO_ENABLE_OPENEXR=1; V="../../build/edits/block-money/venv/bin/python"
for k in C D E A B F M6 H1 M1 X T Z Y M3 M5 M4 M2 H2 H3; do $V film.py prev shots=$k scale=.36 spp=6 plate=8 step=2; done
echo finished
